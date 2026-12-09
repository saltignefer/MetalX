//! W12-172 `VICTORY_METAL_PURE_WRITE_FAST`: the pure pass's rewrite of a
//! pool slot in one step (`metal::pure_slots`, `pure_pass`).
//!
//! A slot the pass wrote with a pool buffer entry before (a range in
//! [`PoolRanges`] and its bit in `pool_marked`) and writes again takes the
//! pool rewrite: the kept check (`pure_kept`, with
//! `VICTORY_METAL_PURE_SLOT_FAST_GEN`), else the stamp withdrawal, the range,
//! the view table words and the entry ([`rewrite`]). Off, the pass reads the
//! slot's range, bit, entry and table words twice (once to ask whether it is
//! kept, once to write it) and a sampled slot takes five more clock reads
//! for the write's parts; under Wine and Rosetta a clock read costs some
//! 0.2 to 0.4 us (an empty part measured 0.40 us, `write_gpu_us`).
//!
//! - `1` ([`rewrite_fused`]): the slot is read once ([`plan`]) and the
//!   same writes follow ([`apply`]); a sampled slot times the write whole.
//! - `shadow`: the pass writes as off; each pool rewrite is planned first
//!   and what the plan says is checked against what the write did and left
//!   ([`check`]): kept or not, written or not, a live entry write or not, a
//!   page list push or not, and after a write the range and its key, the
//!   bit, the table words, the entry, both stamps withdrawn, and that a
//!   question for the new range ([`PoolRanges::affected`], what a remap or
//!   retirement of it asks) names the slot. A mismatch warns once.
//!
//! The writes and their order are the off path's: the stamps go before the
//! entry changes, the caller publishes after (`SlotStamp::invalidate` keeps
//! its revision bump; `scripts/formal/pure_write_fast/check.py`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

#[cfg(windows)]
use victory_metal::ir::DescriptorEntry;
#[cfg(not(windows))]
use host::DescriptorEntry;

use super::metal_memory::ViewTables;
use super::metal_pure_slots::{FastWriteTotals, PoolRanges, PoolSetOutcome, SlotBits};
use crate::descriptor::{SlotMemory, SlotStampRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

/// `1`, `on` or `true`: on; `shadow`: shadow; else off.
pub(crate) fn mode_for(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "on" | "true") => Mode::On,
        Some(v) if v == "shadow" => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// The clocks a pure pass's slot write reads: whether it times the write
/// (`census || sample`) and whether it splits a sampled write into laps (all
/// but `On`, which times a sampled write whole). `sample` is already off
/// under `VICTORY_METAL_CLOCK_DIET=1`, so the diet leaves only the census.
pub(crate) fn write_clocks(census: bool, sample: bool, mode: Mode) -> (bool, bool) {
    (census || sample, sample && mode != Mode::On)
}

const UNREAD: u8 = 0xff;
static MODE: AtomicU8 = AtomicU8::new(UNREAD);

/// `VICTORY_METAL_PURE_WRITE_FAST`, read once.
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
    let mode = mode_for(std::env::var("VICTORY_METAL_PURE_WRITE_FAST").ok().as_deref());
    let code = match mode { Mode::Off => 0, Mode::Shadow => 1, Mode::On => 2 };
    if MODE.compare_exchange(UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        match mode {
            Mode::On => tracing::info!("Metal: the pure pass rewrites a pool slot in one step and times a sampled write whole (VICTORY_METAL_PURE_WRITE_FAST=1)"),
            Mode::Shadow => tracing::info!("Metal: the pure pass plans each pool rewrite and checks the plan against the write (VICTORY_METAL_PURE_WRITE_FAST=shadow)"),
            Mode::Off => {}
        }
    }
    mode
}

/// Writes `entry` over a heap slot the GPU may be reading (the directory
/// already names it): bounds 0 first, then the address, then the bounds, so
/// a torn read sees either entry or bounds 0, never an address with the
/// other entry's bounds.
///
/// # Safety
/// `dst` is a live heap slot; CPU writes to it are serialized.
pub(crate) unsafe fn write_live_entry(dst: *mut DescriptorEntry, entry: DescriptorEntry) {
    use std::sync::atomic::fence;
    // SAFETY: as the caller promises.
    unsafe {
        std::ptr::addr_of_mut!((*dst).metadata).write_volatile(0);
        fence(Ordering::Release);
        std::ptr::addr_of_mut!((*dst).gpu_va).write_volatile(entry.gpu_va);
        std::ptr::addr_of_mut!((*dst).texture_view_id).write_volatile(entry.texture_view_id);
        fence(Ordering::Release);
        std::ptr::addr_of_mut!((*dst).metadata).write_volatile(entry.metadata);
    }
}

/// The parts of a heap a pool slot's rewrite reads and writes.
pub(crate) struct Parts<'a> {
    pub(crate) ranges: &'a mut PoolRanges,
    pub(crate) marked: &'a SlotBits,
    pub(crate) tables: Option<&'a mut ViewTables>,
    /// The slot's entry (CPU writes to it hold the heaps lock).
    pub(crate) entry: *mut DescriptorEntry,
    /// The slot's stamp and its shadow stamp, where their pages are made.
    pub(crate) stamp: Option<SlotStampRef<'a>>,
    pub(crate) shadow: Option<SlotStampRef<'a>>,
    /// W12-276 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): authoritative
    /// `slot_meta.is_clean_pool(index)` when V5 is On (`Some(true)` skips
    /// `marked.contains`; `Some(false)` forces the slow cleanup path without
    /// falling through to `ranges + marked`). `None` when V5 is off.
    pub(crate) flat_v5_clean: Option<bool>,
}

/// The answer the pass writes into a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Answer {
    pub(crate) key: [u32; 2],
    pub(crate) va: u64,
    pub(crate) bytes: u64,
    pub(crate) entry: DescriptorEntry,
    /// The view's table entry, asked only for a heap with tables.
    pub(crate) table: (u64, u32),
    /// The pool memory the stamp will be published with.
    pub(crate) memory: SlotMemory,
}

/// What a pool rewrite will do, read before it writes anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Everything already stands (`pure_kept`): no write, no publication.
    pub(crate) kept: bool,
    /// The entry before.
    pub(crate) old: DescriptorEntry,
    /// The range moves to another page list (a push).
    pub(crate) push: bool,
}

impl Plan {
    pub(crate) fn written(&self, answer: &Answer) -> bool {
        !self.kept && self.old != answer.entry
    }

    /// A write over an entry a submission may read.
    pub(crate) fn live(&self, answer: &Answer) -> bool {
        self.written(answer) && self.old != DescriptorEntry::NULL
    }
}

/// What [`rewrite_fused`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Kept,
    Wrote(bool),
    /// Planned kept, but a stamp was withdrawn (a title write) after the
    /// plan read it: rewritten as the off path does when `pure_kept` refuses
    /// (the entry already stood, so not written); the caller publishes.
    Rewritten,
}

/// The plan for rewriting `index` with `answer`; `None` when it is not a
/// pool rewrite (no pool range or no bit: the general write takes it).
/// `keep`: the kept check runs (`VICTORY_METAL_PURE_SLOT_FAST_GEN`).
///
/// # Safety
/// `parts.entry` is slot `index`'s entry; the caller holds the heaps lock.
pub(crate) unsafe fn plan(parts: &Parts<'_>, index: u32, answer: &Answer, keep: bool) -> Option<Plan> {
    let old_range = match parts.flat_v5_clean {
        Some(false) => return None,
        Some(true) => parts.ranges.get(index)?,
        None => {
            let r = parts.ranges.get(index)?;
            if !parts.marked.contains(index) { return None; }
            r
        }
    };
    // SAFETY: as the caller promises.
    let old = unsafe { parts.entry.read() };
    let new_range = (answer.va, answer.va.wrapping_add(answer.bytes));
    let kept = keep
        && old == answer.entry
        && answer.bytes != 0
        && old_range == new_range
        && parts.ranges.key(index) == Some(answer.key)
        && parts.tables.as_ref().is_none_or(|tables| tables.get(index) == answer.table)
        && stamps_stand(parts, answer);
    Some(Plan { kept, old, push: !kept && pushes(old_range, new_range) })
}

/// Whether the stamps already stand as the publication would leave them,
/// read only (`SlotStamp::keep_pool_publications` without its mark clear).
pub(crate) fn stamps_stand(parts: &Parts<'_>, answer: &Answer) -> bool {
    let same = |stamp: SlotStampRef<'_>| stamp.is_pool_publication(answer.key, answer.va, answer.bytes, answer.memory);
    parts.stamp.is_some_and(same) && parts.shadow.is_none_or(same)
}

/// Whether [`PoolRanges::set_pool_fast_memo`] from `old` (a range) to `new`
/// pushes to a page list.
fn pushes(old: (u64, u64), new: (u64, u64)) -> bool {
    use super::metal_pure_slots::POOL_RANGE_PAGE as PAGE;
    if new.0 >= new.1 || old == new { return false; }
    let short = |r: (u64, u64)| r.1 - r.0 <= PAGE;
    short(new) && !(short(old) && old.0 / PAGE == new.0 / PAGE)
}

/// Carries out `plan`: as the off path's pool rewrite, without reading
/// the slot again.
///
/// # Safety
/// As [`plan`], with `plan` made for this slot and answer under the same lock hold.
pub(crate) unsafe fn apply(parts: Parts<'_>, index: u32, answer: &Answer, plan: Plan, memo: bool,
    counts: &mut FastWriteTotals) -> Step {
    counts.pure_was_pool += 1;
    counts.pure_fast_safe += 1;
    // What the publication would change in them, the revision aside. A
    // title write may have withdrawn a stamp since the plan read it: then,
    // as `pure_kept` refusing, the slot is rewritten and published.
    if plan.kept && SlotStampRef::keep_pool_publications(parts.stamp, parts.shadow, answer.key, answer.va, answer.bytes, answer.memory) {
        return Step::Kept;
    }
    withdraw(parts.stamp);
    withdraw(parts.shadow);
    let outcome = parts.ranges.set_pool_fast_memo(index, answer.va, answer.va + answer.bytes, answer.key, memo);
    count_outcome(counts, outcome);
    if let Some(tables) = parts.tables {
        tables.set_if_changed(index, answer.table.0, answer.table.1);
    }
    // SAFETY: as the caller promises.
    let written = unsafe { write_entry(parts.entry, plan.old, answer.entry, counts) };
    if plan.kept { Step::Rewritten } else { Step::Wrote(written) }
}

/// `VICTORY_METAL_PURE_WRITE_FAST=1`: [`plan`] then [`apply`].
///
/// # Safety
/// As [`plan`].
pub(crate) unsafe fn rewrite_fused(parts: Parts<'_>, index: u32, answer: &Answer, keep: bool, memo: bool,
    counts: &mut FastWriteTotals) -> Option<Step> {
    // SAFETY: as the caller promises.
    let plan = unsafe { plan(&parts, index, answer, keep) }?;
    // SAFETY: the plan of this slot, under this lock hold.
    Some(unsafe { apply(parts, index, answer, plan, memo, counts) })
}

/// The off path's pool rewrite (`MetalBackend::pure_write` once the slot
/// is a pool slot with its bit): the stamps, the range, the table words,
/// the entry. `note(i)`: the end of part `i` (the lean pass's laps).
/// Returns whether the entry changed.
///
/// # Safety
/// As [`plan`].
#[allow(clippy::too_many_arguments)] // the slot, its answer's parts, the batch memo, the counts and laps
pub(crate) unsafe fn rewrite(parts: Parts<'_>, index: u32, key: [u32; 2], (lo, hi): (u64, u64),
    table: impl FnOnce() -> (u64, u32), entry: DescriptorEntry, memo: bool, counts: &mut FastWriteTotals,
    mut note: impl FnMut(usize)) -> bool {
    counts.pure_was_pool += 1;
    counts.pure_fast_safe += 1;
    withdraw(parts.stamp);
    withdraw(parts.shadow);
    note(0);
    let outcome = parts.ranges.set_pool_fast_memo(index, lo, hi, key, memo);
    count_outcome(counts, outcome);
    note(1);
    // `pool_marked` is already set (the caller checked it).
    note(2);
    if let Some(tables) = parts.tables {
        let (address, stride) = table();
        tables.set_if_changed(index, address, stride);
    }
    note(3);
    // SAFETY: as the caller promises.
    let written = unsafe {
        let old = parts.entry.read();
        write_entry(parts.entry, old, entry, counts)
    };
    note(4);
    written
}

/// `MetalSlotCache::invalidate_if_published` of one stamp.
fn withdraw(stamp: Option<SlotStampRef<'_>>) {
    if let Some(stamp) = stamp && stamp.is_published() {
        stamp.invalidate_locked();
    }
}

fn count_outcome(counts: &mut FastWriteTotals, outcome: PoolSetOutcome) {
    if outcome.pushed { counts.pool_page_pushes += 1; }
    if outcome.compacted { counts.pool_page_compacts += 1; }
    if outcome.memo_hit { counts.pool_page_memo_hits += 1; }
}

/// # Safety
/// `dst` is a slot entry of a live heap holding `old`; the caller holds the heaps lock.
unsafe fn write_entry(dst: *mut DescriptorEntry, old: DescriptorEntry, entry: DescriptorEntry, counts: &mut FastWriteTotals) -> bool {
    if old == entry { return false; }
    // A slot that held a view may be read by a submission in flight.
    // SAFETY: as the caller promises.
    unsafe {
        if old == DescriptorEntry::NULL {
            dst.write(entry);
        } else {
            counts.pure_live_fences += 1;
            write_live_entry(dst, entry);
        }
    }
    true
}

/// What the off path did with a slot [`plan`] was asked about, for [`check`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Done {
    /// The off path took the pool rewrite (kept, or the fast write).
    pub(crate) pool: bool,
    pub(crate) kept: bool,
    pub(crate) written: bool,
    /// Its count deltas: live entry writes and page list pushes.
    pub(crate) live: u64,
    pub(crate) pushed: u64,
    /// Planned kept, the off path not, and the stamps no longer stood when
    /// its kept check refused ([`stamps_stand`] read right after it): a
    /// title write withdrew one between the plan and the write, as
    /// [`apply`] meets it ([`Step::Rewritten`]), not a mismatch.
    pub(crate) withdrawn: bool,
}

/// Shadow: whether `plan` (made before the off path wrote) says what the
/// off path did (`done`) and left in `parts`, before the caller publishes.
/// Returns the first difference.
///
/// # Safety
/// As [`plan`].
pub(crate) unsafe fn check(parts: &Parts<'_>, index: u32, answer: &Answer, plan: Option<Plan>, done: Done)
    -> Result<(), &'static str> {
    let Some(plan) = plan else {
        return if done.pool { Err("eligible") } else { Ok(()) };
    };
    if !done.pool { return Err("eligible"); }
    let plan = if plan.kept && !done.kept && done.withdrawn { Plan { kept: false, ..plan } } else { plan };
    if plan.kept != done.kept { return Err("kept"); }
    if plan.written(answer) != done.written { return Err("written"); }
    if u64::from(plan.live(answer)) != done.live { return Err("live"); }
    if !plan.kept && u64::from(plan.push) != done.pushed { return Err("push"); }
    // A kept slot is still found by a question for its range (`affected`).
    let reached = |parts: &Parts<'_>| parts.ranges.affected(&[(answer.va, answer.bytes)]).binary_search(&index).is_ok();
    if plan.kept { return if reached(parts) { Ok(()) } else { Err("index") }; }
    // An empty answer leaves no range (`PoolRanges::set_counted` of none).
    let range = (answer.bytes != 0).then_some((answer.va, answer.va + answer.bytes));
    if parts.ranges.get(index) != range || range.is_some() && parts.ranges.key(index) != Some(answer.key) { return Err("range"); }
    if !parts.marked.contains(index) { return Err("bit"); }
    // What the table stores: past `SLOT_STRIDES_COUNT` an address and no stride.
    if let Some(tables) = parts.tables.as_ref() {
        let (address, stride, _) = tables.expected(index, answer.table.0, answer.table.1, 0.0);
        if tables.get(index) != (address, stride) { return Err("table"); }
    }
    // SAFETY: as the caller promises.
    if unsafe { parts.entry.read() } != answer.entry { return Err("entry"); }
    if parts.stamp.is_some_and(SlotStampRef::is_published) || parts.shadow.is_some_and(SlotStampRef::is_published) {
        return Err("stamp");
    }
    if range.is_some() && !reached(parts) { return Err("index"); }
    Ok(())
}

/// The lever's counts since the last line.
pub(crate) struct Counts {
    fused_kept: AtomicU64,
    fused_wrote: AtomicU64,
    fused_general: AtomicU64,
    withdrawn: AtomicU64,
    checked: AtomicU64,
    mismatch: AtomicU64,
}

pub(crate) static COUNTS: Counts = Counts {
    fused_kept: AtomicU64::new(0),
    fused_wrote: AtomicU64::new(0),
    fused_general: AtomicU64::new(0),
    withdrawn: AtomicU64::new(0),
    checked: AtomicU64::new(0),
    mismatch: AtomicU64::new(0),
};

/// A pass's counts, added once after its loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) fused_kept: u64,
    pub(crate) fused_wrote: u64,
    /// Asked, not a pool rewrite: the general write took it.
    pub(crate) fused_general: u64,
    /// A stamp withdrawn between the plan and the write ([`Step::Rewritten`],
    /// or shadow's [`Done::withdrawn`]).
    pub(crate) withdrawn: u64,
    pub(crate) checked: u64,
    pub(crate) mismatch: u64,
}

impl Tally {
    pub(crate) fn step(&mut self, step: Option<Step>) {
        match step {
            Some(Step::Kept) => self.fused_kept += 1,
            Some(Step::Wrote(_)) => self.fused_wrote += 1,
            Some(Step::Rewritten) => { self.fused_wrote += 1; self.withdrawn += 1; }
            None => self.fused_general += 1,
        }
    }

    /// Shadow: one check's result; the first mismatch warns (with INFO off too).
    pub(crate) fn checked(&mut self, index: u32, result: Result<(), &'static str>) {
        self.checked += 1;
        if let Err(what) = result {
            self.mismatch += 1;
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(slot = index, what,
                "Metal: the pool rewrite's plan differs from the write (VICTORY_METAL_PURE_WRITE_FAST=shadow; first mismatch, counted as write_fast_mismatch)"));
        }
    }

    pub(crate) fn flush(self) {
        if self == Self::default() { return; }
        let add = |c: &AtomicU64, v: u64| if v != 0 { c.fetch_add(v, Ordering::Relaxed); };
        add(&COUNTS.fused_kept, self.fused_kept);
        add(&COUNTS.fused_wrote, self.fused_wrote);
        add(&COUNTS.fused_general, self.fused_general);
        add(&COUNTS.withdrawn, self.withdrawn);
        add(&COUNTS.checked, self.checked);
        add(&COUNTS.mismatch, self.mismatch);
    }
}

/// The per-present line's fields, reset.
pub(crate) fn take_fields() -> String {
    let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
    let c = &COUNTS;
    format!("write_fast_kept={} write_fast_wrote={} write_fast_general={} write_fast_withdrawn={} write_fast_checked={} write_fast_mismatch={}",
        take(&c.fused_kept), take(&c.fused_wrote), take(&c.fused_general), take(&c.withdrawn), take(&c.checked),
        take(&c.mismatch))
}

/// The host tests' stand-in for `victory_metal::ir::DescriptorEntry`
/// (Windows only), with its layout and the constructors they use.
#[cfg(not(windows))]
pub(crate) mod host {
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct DescriptorEntry {
        pub(crate) gpu_va: u64,
        pub(crate) texture_view_id: u64,
        pub(crate) metadata: u64,
    }

    impl DescriptorEntry {
        pub(crate) const NULL: Self = Self { gpu_va: 0, texture_view_id: 0, metadata: 0 };

        pub(crate) fn buffer(gpu_va: u64, size: u64) -> Self {
            Self { gpu_va, texture_view_id: 0, metadata: size.min(0xffff_ffff) }
        }
    }
}

#[cfg(test)]
#[path = "metal_pure_write_fast_tests.rs"]
mod tests;
