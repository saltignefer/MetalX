//! W12-39 `VICTORY_METAL_CBV_WRITE_THROUGH=1` (off by default): pool
//! constant buffer views resolved on the title's threads when it writes
//! them (`create_cbv`, and `copy_simple` of a CBV record), with no lock the
//! submit thread takes; the boundary takes the answer instead of resolving.
//!
//! Where the slot's answer goes and how the boundary checks it is
//! `VICTORY_METAL_RECORD_PREP2`'s (`metal_record_prep2`): the slot's
//! `PrepCell`, read at the boundary under the heaps lock and taken only
//! while its record key is the slot's key now, no pool section began
//! retiring since it resolved ([`victory_metal::pool::section_retires`],
//! read before), and the range's `SlotMemory::for_pool_range` is the one
//! read before it resolved (any remap or registry change over the range
//! moves it). A taken answer is written by the pure pass's own
//! `pure_write` and published with the same Pool stamp, so every index a
//! later retirement, remap or texture eviction asks is kept exactly as the
//! pass keeps it; only the view read and the resolve are skipped. It is
//! taken by the deferred pure pass and by the boundary's pending drain
//! (`hs_pending`), where it replaces the general path's write.
//!
//! The Metal heap entry itself is not written from the title's thread:
//! the heap's side indexes (texture keys and cells, pool ranges, the pool
//! set, view tables, aliases) are kept from the entry they replace, under
//! the heaps lock, and a write beside a locked writer of the same slot
//! would leave them naming the wrong entry. The answer costs the boundary
//! a cell read and three checks.
//!
//! What resolves a slot here:
//! - inline constant records (`descriptor::record_is_constant`), as the
//!   pure pass would resolve them (`pure_entry_named`); with `=1` (W12-58,
//!   [`Scope::Table`]; `=const` keeps W12-39's constant scope) also live
//!   table records of buffer views (shader and unordered views of a buffer,
//!   constant buffer views that did not fit their record: [`takes_view`]),
//!   read under the views lock taken without waiting
//!   (`descriptor::try_table_view_with`; held by another thread: left to
//!   the boundary, `views_busy`). The lock is taken by no other lock's
//!   holder here (`descriptor::mirror_slots` holds none), so it adds no
//!   order; a release (`descriptor::forget`) waits for the read, so the
//!   buffer the view names is read while it is alive. Their answers are
//!   taken by the deferred pure pass, as `VICTORY_METAL_RECORD_PREP2`'s
//!   (live key, retire count, pool memory); the pending drain takes
//!   constant records' only;
//! - the title address's alias page from a per-thread page, kept while the
//!   title memory registry's generation is the one read with it (read after
//!   the slot memory, as the lean pass does);
//! - the alias address's pool section from [`SECTIONS`], a table every
//!   title thread reads with no lock (a sequence count), filled from
//!   `pool::section_at` on a miss and emptied as a whole when
//!   `section_retires` moves: a section that began retiring is never
//!   answered from it.
//!
//! Anything else (no alias page, not in the pool, past a section's end, a
//! table being written, a cell another thread writes) leaves the slot to
//! the boundary as before. One taken answer in [`VERIFY_EVERY`] at the
//! pending drain is resolved again and compared (`verify_mismatch` must
//! be 0; the general path writes the slot then).
//!
//! `VICTORY_METAL_STAMP_CARRY=1` ([`carry_enabled`], off by default, with
//! the lever on): a slot whose new record's answer is exactly what it holds
//! (entry, pool range, pool set, view table: [`carry`]) gets that record's
//! Pool stamp on the title's thread, under a `try_lock` of the heaps lock
//! (busy: `carry_busy`, left to the boundary), so the boundary finds it
//! fresh and resolves nothing.
//!
//! With the lever on the shader-visible heap lookup of each descriptor write
//! (`descriptor::shader_slot`) also reads [`SHADER_HEAP_RANGES`], a copy
//! of the registered heaps and their descriptions under a sequence count,
//! instead of the heaps mutex; the lookup reads no heap. One `MetalCbvWriteThrough` line per present.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

use super::metal_record_prep2 as prep2;
use crate::descriptor::SlotMemory;

/// Which records the title's threads resolve when they write them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    Off,
    /// `const`: inline constant records only (W12-39 as it was).
    Constant,
    /// `1`: those, and live table records of buffer views (W12-58).
    Table,
}

/// `VICTORY_METAL_CBV_WRITE_THROUGH`'s value: `1` the table scope, `const`
/// the constant one, anything else off.
pub(crate) fn parse_scope(value: Option<&str>) -> Scope {
    match value.map(str::trim) {
        Some("1") => Scope::Table,
        Some("const") => Scope::Constant,
        _ => Scope::Off,
    }
}

/// Whether `value` turns the lever on (`1` or `const`).
#[cfg(test)]
pub(crate) fn parse(value: Option<&str>) -> bool {
    parse_scope(value) != Scope::Off
}

/// `VICTORY_METAL_CBV_WRITE_THROUGH`, read once.
pub(crate) fn scope() -> Scope {
    static SCOPE: AtomicU8 = AtomicU8::new(0);
    match SCOPE.load(Ordering::Relaxed) {
        1 => Scope::Off,
        2 => Scope::Constant,
        3 => Scope::Table,
        _ => {
            let scope = parse_scope(std::env::var("VICTORY_METAL_CBV_WRITE_THROUGH").ok().as_deref());
            SCOPE.store(match scope { Scope::Off => 1, Scope::Constant => 2, Scope::Table => 3 }, Ordering::Relaxed);
            match scope {
                Scope::Off => {}
                Scope::Constant => tracing::info!(
                    "Metal: pool constant buffer views resolve when the title writes them (VICTORY_METAL_CBV_WRITE_THROUGH=const)"),
                Scope::Table => tracing::info!(
                    "Metal: pool constant buffer views and table buffer views resolve when the title writes them (VICTORY_METAL_CBV_WRITE_THROUGH=1)"),
            }
            scope
        }
    }
}

/// `VICTORY_METAL_CBV_WRITE_THROUGH` on (either scope).
pub(crate) fn enabled() -> bool {
    scope() != Scope::Off
}

/// How a slot's record is offered ([`offer`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Offer {
    /// Decoded from its words, no lock.
    Constant,
    /// A table entry, read under the views lock taken without waiting.
    Table,
    /// Left to the boundary (`not_constant`).
    No,
}

/// Whether the title's thread resolves record `key` under `scope`: inline
/// constant records in either scope, table records in the table scope only;
/// placed records never.
pub(crate) fn offer(scope: Scope, key: [u32; 2]) -> Offer {
    use crate::descriptor::{record_is_constant, record_is_table};
    match scope {
        Scope::Off => Offer::No,
        _ if record_is_constant(key) => Offer::Constant,
        Scope::Table if record_is_table(key) => Offer::Table,
        _ => Offer::No,
    }
}

/// Whether a view an offered record names is resolved here: a constant
/// buffer view (whole, or a table entry that did not fit its record), or in
/// a table record a shader or unordered view of a buffer (`named`, read
/// with the view under the views lock). Textures, samplers and placed views
/// are the boundary's; typed buffer views are refused by the pass's own
/// answer (`pure_entry_named`).
pub(crate) fn takes_view(offer: Offer, view: &crate::descriptor::View, named: Option<(u64, u64)>) -> bool {
    use crate::descriptor::View;
    match (offer, view) {
        (Offer::Constant | Offer::Table, View::Constant(..)) => true,
        (Offer::Table, View::Shader(..) | View::Unordered(..)) => named.is_some(),
        _ => false,
    }
}

/// Returns `true` iff `view` is a GPU-writable buffer/image UAV (`View::Unordered`
/// or `View::Placed(true, ..)`).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
#[inline]
pub(crate) fn is_uav_view(view: &crate::descriptor::View) -> bool {
    matches!(
        view,
        crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
    )
}

/// Resolves a `cbv_wt` offered view through `pure_entry_named`, invoking
/// `on_uav(va, bytes, gpu)` whenever `view` is a GPU-writable buffer UAV
/// (`View::Unordered` or `View::Placed(true, ..)`).
#[cfg(windows)]
pub(crate) fn resolve_offered_entry(
    view: &crate::descriptor::View,
    named: Option<(u64, u64)>,
    mut pool_gpu: impl FnMut(u64, u64) -> Result<u64, super::metal_pure_slots::Fallback>,
    mut on_uav: impl FnMut(u64, u64, u64),
) -> Result<super::metal_pure_slots::Pure, super::metal_pure_slots::Fallback> {
    let uav = is_uav_view(view);
    super::metal_pure_slots::pure_entry_named(view, named, |va, bytes| {
        let gpu = pool_gpu(va, bytes)?;
        if uav {
            on_uav(va, bytes, gpu);
        }
        Ok(gpu)
    })
}

/// W12-58 `VICTORY_METAL_STAMP_CARRY=1` (off by default; acts only with
/// the write-through on): a slot the title rewrote with another record
/// whose answer is the one the slot already holds keeps its entry, and its
/// Pool stamp is published for the new record on the title's thread, under
/// a `try_lock` of the heaps lock (as W1 writes), so the boundary finds it
/// fresh. Read once.
pub(crate) fn carry_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = parse_carry(std::env::var("VICTORY_METAL_STAMP_CARRY").ok().as_deref());
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            if on {
                tracing::info!("Metal: a slot rewritten with the answer it holds keeps it and its stamp (VICTORY_METAL_STAMP_CARRY=1)");
            }
            on
        }
    }
}

/// Whether `value` turns the carry on (`1` only).
pub(crate) fn parse_carry(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// What a slot holds now, read under the heaps lock, for [`carry`]: its
/// entry words, its pool range (`[va, end)`) and whether the pool set
/// names it, and its view table words (`None`: the heap has no tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) entry: [u64; 3],
    pub(crate) pool_range: Option<(u64, u64)>,
    pub(crate) pool_marked: bool,
    pub(crate) table: Option<(u64, u32)>,
}

/// Why a rewritten slot's stamp was or was not carried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Carry {
    /// The slot already holds the answer: publish the new record's stamp.
    Carried,
    /// The answer differs (address, size, format or kind of entry, view
    /// table): the boundary writes the slot.
    Differs,
    /// Not a pool slot the pass's fast path keeps (no pool range, not in
    /// the pool set, a sampled alias address, no bytes).
    NotPool,
    /// A section began retiring, or the range was remapped, since it resolved.
    Stale,
}

/// Whether `answer` (the new record's, resolved on the title's thread) is
/// exactly what the slot holds (`held`), so publishing its Pool stamp
/// leaves the slot as the boundary's write would: the pool fast path's
/// writes would all be no-ops (`metal::pure_slots::pure_kept`), the entry
/// included. `retires` is the count now; `memory` is asked last, only for
/// an answer that matches (as [`judge`]).
pub(crate) fn carry(answer: &prep2::Prepared, held: Held, retires: u64, memory: impl FnOnce(u64, u64) -> SlotMemory) -> Carry {
    if answer.bytes == 0 || answer.sampled.is_some() || !held.pool_marked { return Carry::NotPool; }
    let Some(end) = answer.va.checked_add(answer.bytes) else { return Carry::NotPool };
    let Some(range) = held.pool_range else { return Carry::NotPool };
    if range != (answer.va, end) || held.entry != answer.entry || held.table.is_some_and(|table| table != answer.table) {
        return Carry::Differs;
    }
    match judge(Some(Ok(*answer)), retires, memory) {
        (Some(_), _) => Carry::Carried,
        _ => Carry::Stale,
    }
}

/// How the boundary's pure pass treats prepared answers: as
/// `VICTORY_METAL_RECORD_PREP2` says, or taken (`On`) when only this
/// lever is on. Off with both off.
pub(crate) fn boundary_prep_mode(prep: prep2::Mode, write_through: bool) -> prep2::Mode {
    if prep == prep2::Mode::Off && write_through { prep2::Mode::On } else { prep }
}

/// One taken answer in this many at the pending drain is resolved again.
pub(crate) const VERIFY_EVERY: u64 = 64;

/// Whether the next taken answer is verified ([`VERIFY_EVERY`]).
pub(crate) fn verify_due() -> bool {
    static TAKEN: AtomicU64 = AtomicU64::new(0);
    TAKEN.fetch_add(1, Ordering::Relaxed).is_multiple_of(VERIFY_EVERY)
}

/// Where alias address `at` (`bytes` long) lies in section `[start, end)`:
/// its offset, `Err` past the end, `None` outside the section (as
/// `metal_pure_slots::section_offset`). Overflow-safe.
pub(crate) fn section_offset(start: u64, end: u64, at: u64, bytes: u64) -> Option<Result<u64, ()>> {
    if at < start || at >= end { return None; }
    let last = at.checked_add(bytes.max(1))?;
    Some(if last <= end { Ok(at - start) } else { Err(()) })
}

/// Pool sections [`SectionTable`] keeps (the pool has a few).
pub(crate) const TABLE_SLOTS: usize = 16;

/// One kept section: alias start and end (`end == 0`: empty), and the
/// GPU address of its buffer.
struct Section {
    start: AtomicU64,
    end: AtomicU64,
    gpu: AtomicU64,
}

impl Section {
    const fn new() -> Self {
        Self { start: AtomicU64::new(0), end: AtomicU64::new(0), gpu: AtomicU64::new(0) }
    }
}

/// What [`SectionTable::lookup`] found for an alias range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lookup {
    /// The GPU address of the range.
    Hit(u64),
    /// A kept section holds its start but not its end.
    Past,
    /// Not kept, kept under another retire count, or being written.
    Miss,
}

/// The live pool sections the title's threads met, under a sequence count
/// (odd while one writer writes; writers take [`Self::writer`]'s
/// `try_lock` and skip when busy), with the `section_retires` count they
/// were all read under. Readers take no lock.
pub(crate) struct SectionTable {
    seq: AtomicU64,
    /// `section_retires` the kept sections were found live under.
    retires: AtomicU64,
    /// Moved by every change (tests).
    #[cfg(test)]
    generation: AtomicU64,
    sections: [Section; TABLE_SLOTS],
    /// The next slot to replace when all are taken.
    writer: Mutex<usize>,
}

impl SectionTable {
    pub(crate) const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            retires: AtomicU64::new(0),
            #[cfg(test)]
            generation: AtomicU64::new(0),
            sections: [const { Section::new() }; TABLE_SLOTS],
            writer: Mutex::new(0),
        }
    }

    /// The GPU address of alias range `[at, at+bytes)` if a section kept
    /// under retire count `retires` (the count now) holds it.
    pub(crate) fn lookup(&self, at: u64, bytes: u64, retires: u64) -> Lookup {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & 1 == 1 { return Lookup::Miss; }
        let kept = self.retires.load(Ordering::Relaxed);
        let mut found = Lookup::Miss;
        if kept == retires {
            for section in &self.sections {
                let end = section.end.load(Ordering::Relaxed);
                if end == 0 { continue; }
                let start = section.start.load(Ordering::Relaxed);
                let gpu = section.gpu.load(Ordering::Relaxed);
                match section_offset(start, end, at, bytes) {
                    None => continue,
                    Some(Ok(offset)) => found = gpu.checked_add(offset).map_or(Lookup::Miss, Lookup::Hit),
                    Some(Err(())) => found = Lookup::Past,
                }
                break;
            }
        }
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq { return Lookup::Miss; }
        found
    }

    /// Keeps section `[start, end)` at GPU address `gpu`, found live with
    /// `retires` read before it was asked for. A newer count empties the
    /// table first; an older one is not kept. False when nothing was kept
    /// (another writer, a stale count, an empty range).
    pub(crate) fn fill(&self, retires: u64, start: u64, end: u64, gpu: u64) -> bool {
        if end <= start { return false; }
        let Ok(mut cursor) = self.writer.try_lock() else { return false };
        let kept = self.retires.load(Ordering::Relaxed);
        if retires < kept { return false; }
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        if retires != kept {
            for section in &self.sections { section.end.store(0, Ordering::Relaxed); }
            self.retires.store(retires, Ordering::Relaxed);
        }
        let slot = self.sections.iter().position(|s| s.end.load(Ordering::Relaxed) != 0 && s.start.load(Ordering::Relaxed) == start)
            .or_else(|| self.sections.iter().position(|s| s.end.load(Ordering::Relaxed) == 0))
            .unwrap_or_else(|| {
                let slot = *cursor % TABLE_SLOTS;
                *cursor = slot + 1;
                slot
            });
        let section = &self.sections[slot];
        section.start.store(start, Ordering::Relaxed);
        section.gpu.store(gpu, Ordering::Relaxed);
        section.end.store(end, Ordering::Relaxed);
        #[cfg(test)]
        self.generation.fetch_add(1, Ordering::Relaxed);
        self.seq.store(seq + 2, Ordering::Release);
        true
    }

    /// Moved by every [`Self::fill`] that kept something.
    #[cfg(test)]
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }
}

/// The pool sections the title's threads share.
pub(crate) static SECTIONS: SectionTable = SectionTable::new();

/// Why a prepared answer was or was not taken at a boundary (as
/// `metal_record_prep2::Count`'s boundary counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Ready,
    Empty,
    StaleKey,
    StaleRetire,
    StaleMemory,
}

impl Verdict {
    pub(crate) fn count(self) -> prep2::Count {
        match self {
            Self::Ready => prep2::Count::Ready,
            Self::Empty => prep2::Count::Empty,
            Self::StaleKey => prep2::Count::StaleKey,
            Self::StaleRetire => prep2::Count::StaleRetire,
            Self::StaleMemory => prep2::Count::StaleMemory,
        }
    }
}

/// Whether a cell's read (`None`: no cell) stands now: no section began
/// retiring since (`retires`, the count now) and the range's pool memory
/// (`memory`, asked last) is the one read before it resolved.
pub(crate) fn judge(read: Option<Result<prep2::Prepared, prep2::Miss>>, retires: u64,
    memory: impl FnOnce(u64, u64) -> SlotMemory) -> (Option<prep2::Prepared>, Verdict) {
    match read {
        None | Some(Err(prep2::Miss::Empty)) => (None, Verdict::Empty),
        Some(Err(prep2::Miss::Key)) => (None, Verdict::StaleKey),
        Some(Ok(answer)) if answer.retires != retires => (None, Verdict::StaleRetire),
        Some(Ok(answer)) if memory(answer.va, answer.bytes) != answer.pool_memory => (None, Verdict::StaleMemory),
        Some(Ok(answer)) => (Some(answer), Verdict::Ready),
    }
}

/// Registered shader-visible heaps the most [`HeapRanges`] copies.
pub(crate) const HEAP_RANGES: usize = 64;

/// A registered shader-visible heap as [`HeapRanges`] keeps it: its
/// handle range, its address, and the description its slot lookups read,
/// taken when the heap registers, so neither the heaps list nor a reader
/// of the copy ever reads the heap itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapAt {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) heap: usize,
    pub(crate) kind: u32,
    pub(crate) count: u32,
    /// Bytes per descriptor (`descriptor::increment(kind)`, 0 when none).
    pub(crate) step: u32,
}

impl HeapAt {
    /// The descriptor index of `handle`, as `descriptor::Heap::index`.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        if self.step == 0 { return None; }
        let index = handle.checked_sub(self.start)? / u64::from(self.step);
        (index < u64::from(self.count)).then_some(index as u32)
    }

    /// The handle of descriptor `index`, as `descriptor::Heap::handle`.
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        (self.step != 0 && index < self.count).then(|| self.start + u64::from(index) * u64::from(self.step))
    }
}

struct HeapRange {
    start: AtomicU64,
    end: AtomicU64,
    heap: AtomicUsize,
    kind: AtomicU32,
    count: AtomicU32,
    step: AtomicU32,
}

impl HeapRange {
    const fn new() -> Self {
        Self {
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
            heap: AtomicUsize::new(0),
            kind: AtomicU32::new(0),
            count: AtomicU32::new(0),
            step: AtomicU32::new(0),
        }
    }
}

/// What [`HeapRanges::find`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    /// The first registered heap picked.
    Heap(HeapAt),
    /// No registered heap is picked.
    None,
    /// Being written, or more heaps than kept: ask the heaps mutex.
    Unknown,
}

/// A copy of the registered shader-visible heaps (`descriptor`'s
/// `SHADER_HEAPS`), in order, under a sequence count. Written only by the
/// holder of that mutex, after each change and before a dropped heap is
/// freed; read with no lock.
pub(crate) struct HeapRanges {
    seq: AtomicU64,
    len: AtomicUsize,
    overflow: AtomicBool,
    ranges: [HeapRange; HEAP_RANGES],
}

impl HeapRanges {
    pub(crate) const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            overflow: AtomicBool::new(false),
            ranges: [const { HeapRange::new() }; HEAP_RANGES],
        }
    }

    /// Copies `heaps`. The caller holds the mutex that serializes every
    /// change of them; no listed heap is read.
    pub(crate) fn store(&self, heaps: &[HeapAt]) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        let overflow = heaps.len() > HEAP_RANGES;
        self.overflow.store(overflow, Ordering::Relaxed);
        let kept = if overflow { &[][..] } else { heaps };
        for (range, at) in self.ranges.iter().zip(kept) {
            range.start.store(at.start, Ordering::Relaxed);
            range.end.store(at.end, Ordering::Relaxed);
            range.heap.store(at.heap, Ordering::Relaxed);
            range.kind.store(at.kind, Ordering::Relaxed);
            range.count.store(at.count, Ordering::Relaxed);
            range.step.store(at.step, Ordering::Relaxed);
        }
        self.len.store(kept.len(), Ordering::Relaxed);
        self.seq.store(seq + 2, Ordering::Release);
    }

    /// The first heap whose `(start, end)` `pick` takes, as a scan of the
    /// mutex's list at one moment would answer.
    pub(crate) fn find(&self, pick: impl Fn(u64, u64) -> bool) -> Found {
        let seq = self.seq.load(Ordering::Acquire);
        if seq & 1 == 1 { return Found::Unknown; }
        let mut found = Found::None;
        if self.overflow.load(Ordering::Relaxed) {
            found = Found::Unknown;
        } else {
            let len = self.len.load(Ordering::Relaxed).min(HEAP_RANGES);
            for range in &self.ranges[..len] {
                let (start, end) = (range.start.load(Ordering::Relaxed), range.end.load(Ordering::Relaxed));
                if pick(start, end) {
                    found = Found::Heap(HeapAt {
                        start,
                        end,
                        heap: range.heap.load(Ordering::Relaxed),
                        kind: range.kind.load(Ordering::Relaxed),
                        count: range.count.load(Ordering::Relaxed),
                        step: range.step.load(Ordering::Relaxed),
                    });
                    break;
                }
            }
        }
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq { return Found::Unknown; }
        found
    }
}

/// The registered shader-visible heaps, read with the lever on.
pub(crate) static SHADER_HEAP_RANGES: HeapRanges = HeapRanges::new();

/// What is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Title threads: slots offered, their time (ns, whole), answers
    /// written, and why others were not.
    Offered,
    OfferNs,
    Prepared,
    Same,
    Held,
    NotConstant,
    NoCell,
    NoPage,
    NotPool,
    Past,
    Retiring,
    Busy,
    /// Section table: hits, misses filled from the pool, fills kept.
    TableHits,
    TableAsked,
    TableKept,
    /// Pending drain: answers looked for, taken, verified, differing.
    PendLooked,
    PendTaken,
    PendVerified,
    PendVerifyMismatch,
    /// W12-58: table records offered, and those whose views lock was held.
    TableOffered,
    ViewsBusy,
    /// `VICTORY_METAL_STAMP_CARRY`: stamps carried, and why others were not.
    Carried,
    CarryDiffers,
    CarryNotPool,
    CarryStale,
    CarryMoved,
    CarryBusy,
}

const COUNTS: usize = 27;
const NAMES: [&str; COUNTS] = [
    "offered", "offer_us", "prepared", "same", "held", "not_constant", "no_cell", "no_page", "not_pool", "past",
    "retiring", "busy", "table_hits", "table_asked", "table_kept", "pend_looked", "pend_taken", "pend_verified",
    "verify_mismatch", "table_offered", "views_busy", "carried", "carry_differs", "carry_not_pool", "carry_stale",
    "carry_moved", "carry_busy",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

/// One call on a title thread in this many is timed (`offer_us` is that
/// time times this: a clock read costs some 0.1 us under Wine).
pub(crate) const OFFER_SAMPLE: u64 = 16;
/// A title thread adds its counts to the shared ones every this many calls.
const FLUSH_EVERY: u64 = 256;

/// A title thread's counts, added to the shared ones in batches (a few
/// thousand calls a frame on ten threads would contend on them).
#[derive(Default)]
pub(crate) struct Tally {
    counts: [u64; COUNTS],
    calls: u64,
}

impl Tally {
    pub(crate) fn add(&mut self, what: Count) {
        self.counts[what as usize] += 1;
    }

    pub(crate) fn add_n(&mut self, what: Count, n: u64) {
        self.counts[what as usize] += n;
    }

    /// Whether this call is timed ([`OFFER_SAMPLE`]).
    pub(crate) fn timed(&self) -> bool {
        self.calls.is_multiple_of(OFFER_SAMPLE)
    }

    /// One call done: every [`FLUSH_EVERY`] calls the counts are added.
    pub(crate) fn call_done(&mut self) {
        self.calls += 1;
        if self.calls.is_multiple_of(FLUSH_EVERY) { self.flush(); }
    }

    fn flush(&mut self) {
        for (i, n) in self.counts.iter_mut().enumerate() {
            if *n != 0 { COUNTERS[i].fetch_add(std::mem::take(n), Ordering::Relaxed); }
        }
    }
}

thread_local! {
    /// This title thread's counts.
    pub(crate) static TALLY: std::cell::RefCell<Tally> = std::cell::RefCell::default();
}

fn fields(mut counts: [u64; COUNTS]) -> String {
    counts[Count::OfferNs as usize] /= 1000;
    NAMES.iter().zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}

/// The present line, when anything was counted since the last one.
pub(crate) fn log_present(frame: u64) {
    let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    if counts.iter().all(|&n| n == 0) { return; }
    tracing::info!("MetalCbvWriteThrough frame={frame} {}", fields(counts));
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    const RETIRES: u64 = 5;

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert!(!parse(None));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("shadow")));
        assert!(!parse(Some("true")));
        assert!(parse(Some("1")));
        assert!(parse(Some(" 1 ")));
    }

    #[test]
    fn one_resolves_table_records_and_const_keeps_the_constant_scope() {
        assert_eq!(parse_scope(None), Scope::Off);
        assert_eq!(parse_scope(Some("0")), Scope::Off);
        assert_eq!(parse_scope(Some("true")), Scope::Off);
        assert_eq!(parse_scope(Some("2")), Scope::Off);
        assert_eq!(parse_scope(Some("1")), Scope::Table);
        assert_eq!(parse_scope(Some(" 1 ")), Scope::Table);
        assert_eq!(parse_scope(Some("const")), Scope::Constant);
        assert!(parse(Some("const")));
    }

    #[test]
    fn records_are_offered_by_scope() {
        let constant = crate::descriptor::test_constant_record(0x2_0000_0040, 256);
        assert_eq!(constant[1] >> 30, 1, "a CBV that fits is named whole");
        let table = [0x1234, 7];
        let placed = [0x1234, 2 << 30];
        let wide = [0x1234, 3 << 30];
        // Off: nothing, as before the lever.
        for key in [constant, table, placed, wide] {
            assert_eq!(offer(Scope::Off, key), Offer::No);
        }
        // `const`: W12-39 exactly, inline constants only.
        assert_eq!(offer(Scope::Constant, constant), Offer::Constant);
        assert_eq!(offer(Scope::Constant, table), Offer::No);
        assert_eq!(offer(Scope::Constant, placed), Offer::No);
        // `1`: table records too; placed records stay the boundary's.
        assert_eq!(offer(Scope::Table, constant), Offer::Constant);
        assert_eq!(offer(Scope::Table, table), Offer::Table);
        assert_eq!(offer(Scope::Table, placed), Offer::No);
        assert_eq!(offer(Scope::Table, wide), Offer::No);
    }

    #[test]
    fn table_buffer_views_are_taken_and_textures_samplers_placed_are_not() {
        use crate::descriptor::View;
        let buffer = Some((0x2_0000_0000, 0x1000));
        let cbv = View::Constant(0x2_0000_0040, 256);
        let srv = View::Shader(0x7000, Some([0; 10]));
        let uav = View::Unordered(0x7000, 0x7100, Some([0; 10]));
        assert!(takes_view(Offer::Constant, &cbv, None));
        assert!(takes_view(Offer::Table, &cbv, None), "a CBV that did not fit its record");
        assert!(takes_view(Offer::Table, &srv, buffer));
        assert!(takes_view(Offer::Table, &uav, buffer));
        // No buffer named: a texture (or no resource).
        assert!(!takes_view(Offer::Table, &srv, None));
        assert!(!takes_view(Offer::Table, &uav, None));
        // Only a table offer reads views beside a constant one.
        assert!(!takes_view(Offer::Constant, &srv, buffer));
        assert!(!takes_view(Offer::No, &cbv, None));
        assert!(!takes_view(Offer::Table, &View::Sampler([0; 13]), None));
        assert!(!takes_view(Offer::Table, &View::Placed(false, [0; 14], [0; 16]), buffer));
    }

    #[test]
    fn the_carry_is_off_unless_asked() {
        assert!(!parse_carry(None));
        assert!(!parse_carry(Some("0")));
        assert!(!parse_carry(Some("true")));
        assert!(parse_carry(Some("1")));
        assert!(parse_carry(Some(" 1 ")));
    }

    /// The slot as the pool pass left it for [`answer`].
    fn held_for(a: &prep2::Prepared) -> Held {
        Held { entry: a.entry, pool_range: Some((a.va, a.va + a.bytes)), pool_marked: true, table: Some(a.table) }
    }

    #[test]
    fn an_identical_rewrite_carries_the_stamp() {
        let same = |_: u64, _: u64| SlotMemory { title: 11, wrappers: 12 };
        // The title wrote another record (another key) whose answer is the one held.
        let new = answer([9, 7]);
        assert_eq!(carry(&new, held_for(&answer([7, 1 << 30])), RETIRES, same), Carry::Carried);
        // A heap without view tables compares no table.
        assert_eq!(carry(&new, Held { table: None, ..held_for(&new) }, RETIRES, same), Carry::Carried);
        // The memory is asked of the answer's own range.
        let asked = std::cell::Cell::new((0, 0));
        let _ = carry(&new, held_for(&new), RETIRES, |va, bytes| { asked.set((va, bytes)); same(va, bytes) });
        assert_eq!(asked.get(), (new.va, new.bytes));
    }

    #[test]
    fn a_changed_address_size_format_kind_or_table_is_never_carried() {
        let same = |_: u64, _: u64| SlotMemory { title: 11, wrappers: 12 };
        let held = held_for(&answer([7, 1 << 30]));
        let new = answer([9, 7]);
        let moved = prep2::Prepared { va: new.va + 0x100, entry: [new.entry[0] + 0x100, 0, new.entry[2]], ..new };
        assert_eq!(carry(&moved, held, RETIRES, same), Carry::Differs, "another address");
        let longer = prep2::Prepared { bytes: 0x200, entry: [new.entry[0], 0, 0x200], ..new };
        assert_eq!(carry(&longer, held, RETIRES, same), Carry::Differs, "another size");
        let format = prep2::Prepared { entry: [new.entry[0], 0, new.entry[2] | 1 << 40], ..new };
        assert_eq!(carry(&format, held, RETIRES, same), Carry::Differs, "another format (metadata)");
        let kind = prep2::Prepared { entry: [new.entry[0], 5, new.entry[2]], ..new };
        assert_eq!(carry(&kind, held, RETIRES, same), Carry::Differs, "another kind of entry (a view id)");
        let table = prep2::Prepared { table: (new.table.0, 16), ..new };
        assert_eq!(carry(&table, held, RETIRES, same), Carry::Differs, "another view table stride");
        // The slot's own entry moved (another writer) while its range did not.
        assert_eq!(carry(&new, Held { entry: [1, 0, 0x100], ..held }, RETIRES, same), Carry::Differs);
        // The memory is never asked for an answer that differs.
        assert_eq!(carry(&moved, held, RETIRES, |_, _| panic!("asked for a differing answer")), Carry::Differs);
    }

    #[test]
    fn a_retire_a_remap_or_a_non_pool_slot_is_never_carried() {
        let same = |_: u64, _: u64| SlotMemory { title: 11, wrappers: 12 };
        let new = answer([9, 7]);
        let held = held_for(&new);
        assert_eq!(carry(&new, held, RETIRES + 1, same), Carry::Stale, "a section began retiring");
        assert_eq!(carry(&new, held, RETIRES, |_, _| SlotMemory { title: 11, wrappers: 13 }), Carry::Stale, "remapped");
        assert_eq!(carry(&new, held, RETIRES, |_, _| SlotMemory { title: 12, wrappers: 12 }), Carry::Stale, "re-registered");
        assert_eq!(carry(&new, Held { pool_marked: false, ..held }, RETIRES, same), Carry::NotPool);
        assert_eq!(carry(&new, Held { pool_range: None, ..held }, RETIRES, same), Carry::NotPool);
        let sampled = prep2::Prepared { sampled: Some(0x3_0000_0000), ..new };
        assert_eq!(carry(&sampled, held, RETIRES, same), Carry::NotPool);
        let empty = prep2::Prepared { bytes: 0, ..new };
        assert_eq!(carry(&empty, held, RETIRES, same), Carry::NotPool);
        let past = prep2::Prepared { va: u64::MAX - 8, ..new };
        assert_eq!(carry(&past, held, RETIRES, same), Carry::NotPool);
    }

    #[test]
    fn off_leaves_the_boundary_as_record_prep2_says() {
        use prep2::Mode;
        for prep in [Mode::Off, Mode::Shadow, Mode::On] {
            assert_eq!(boundary_prep_mode(prep, false), prep, "flag off: prep2's own mode");
        }
        assert_eq!(boundary_prep_mode(Mode::Off, true), Mode::On);
        assert_eq!(boundary_prep_mode(Mode::Shadow, true), Mode::Shadow, "shadow still only compares");
        assert_eq!(boundary_prep_mode(Mode::On, true), Mode::On);
        // Off (prep2 off too): no cells are made for a heap (`MetalSlotCache`
        // asks prep2's page count with `can_run() || enabled()`).
        assert_eq!(prep2::prep_pages(parse(None), 1 << 20, 1024), 0);
        assert_eq!(prep2::prep_pages(parse(Some("1")), 1 << 20, 1024), 1024);
    }

    #[test]
    fn only_inline_constant_records_are_offered() {
        use crate::descriptor::record_is_constant;
        // Kind bits 30..32: 0 a table entry (SRV, UAV, sampler, a CBV that
        // did not fit), 1 a constant buffer view whole, 2 and 3 placed views.
        assert!(record_is_constant([0x1234, 1 << 30]));
        assert!(record_is_constant([0, (1 << 30) | 0x3fff_ffff]));
        assert!(!record_is_constant([0x1234, 7]));
        assert!(!record_is_constant([0x1234, 2 << 30]));
        assert!(!record_is_constant([0x1234, 3 << 30]));
        let key = crate::descriptor::test_constant_record(0x2_0000_0040, 256);
        if key[1] >> 30 != 0 {
            assert!(record_is_constant(key), "a CBV named whole is offered");
        }
    }

    #[test]
    fn section_offsets_are_overflow_safe() {
        assert_eq!(section_offset(0x1000, 0x2000, 0x1000, 0x100), Some(Ok(0)));
        assert_eq!(section_offset(0x1000, 0x2000, 0x1f00, 0x100), Some(Ok(0xf00)));
        assert_eq!(section_offset(0x1000, 0x2000, 0x1f00, 0x101), Some(Err(())));
        assert_eq!(section_offset(0x1000, 0x2000, 0x0fff, 0x10), None);
        assert_eq!(section_offset(0x1000, 0x2000, 0x2000, 0x10), None);
        // A zero length is one byte, as the pool answers it.
        assert_eq!(section_offset(0x1000, 0x2000, 0x1fff, 0), Some(Ok(0xfff)));
        // `at + bytes` past u64: not answered.
        assert_eq!(section_offset(0x1000, u64::MAX, u64::MAX - 1, 2), None);
        assert_eq!(section_offset(0x1000, u64::MAX, u64::MAX - 2, 1), Some(Ok(u64::MAX - 2 - 0x1000)));
    }

    #[test]
    fn a_kept_section_answers_its_ranges_only() {
        let table = SectionTable::new();
        assert_eq!(table.lookup(0x1_0000, 16, RETIRES), Lookup::Miss);
        assert!(table.fill(RETIRES, 0x1_0000, 0x2_0000, 0xA000_0000));
        assert!(table.fill(RETIRES, 0x4_0000, 0x5_0000, 0xB000_0000));
        assert_eq!(table.lookup(0x1_0040, 256, RETIRES), Lookup::Hit(0xA000_0040));
        assert_eq!(table.lookup(0x4_0000, 0x1_0000, RETIRES), Lookup::Hit(0xB000_0000));
        assert_eq!(table.lookup(0x1_ff00, 0x200, RETIRES), Lookup::Past);
        assert_eq!(table.lookup(0x3_0000, 16, RETIRES), Lookup::Miss);
        assert_eq!(table.lookup(u64::MAX - 8, 16, RETIRES), Lookup::Miss);
        // GPU address overflow is no answer.
        assert!(table.fill(RETIRES, 0x8_0000, 0x9_0000, u64::MAX - 4));
        assert_eq!(table.lookup(0x8_0010, 4, RETIRES), Lookup::Miss);
    }

    #[test]
    fn a_retire_empties_the_table_and_an_older_count_keeps_nothing() {
        let table = SectionTable::new();
        assert!(table.fill(RETIRES, 0x1_0000, 0x2_0000, 0xA000_0000));
        let before = table.generation();
        // Any section that began retiring since moves the count: every answer misses.
        assert_eq!(table.lookup(0x1_0000, 16, RETIRES + 1), Lookup::Miss);
        // A thread that read the count before the retire keeps nothing.
        assert!(!table.fill(RETIRES - 1, 0x1_0000, 0x2_0000, 0xA000_0000));
        assert_eq!(table.generation(), before);
        // The newer count empties the table, then keeps the new section only.
        assert!(table.fill(RETIRES + 1, 0x4_0000, 0x5_0000, 0xB000_0000));
        assert!(table.generation() > before);
        assert_eq!(table.lookup(0x1_0000, 16, RETIRES + 1), Lookup::Miss);
        assert_eq!(table.lookup(0x4_0000, 16, RETIRES + 1), Lookup::Hit(0xB000_0000));
        assert_eq!(table.lookup(0x4_0000, 16, RETIRES), Lookup::Miss);
    }

    #[test]
    fn a_full_table_replaces_in_turn_and_a_section_kept_again_is_rewritten() {
        let table = SectionTable::new();
        for i in 0..TABLE_SLOTS as u64 {
            assert!(table.fill(RETIRES, (i + 1) << 20, ((i + 1) << 20) + 0x1000, 0x1_0000_0000 * (i + 1)));
        }
        assert!(!table.fill(RETIRES, 0x10, 0x10, 1), "an empty range is not kept");
        let extra = (TABLE_SLOTS as u64 + 1) << 20;
        assert!(table.fill(RETIRES, extra, extra + 0x1000, 0x99_0000_0000));
        assert_eq!(table.lookup(extra + 8, 8, RETIRES), Lookup::Hit(0x99_0000_0008));
        assert_eq!(table.lookup(1 << 20, 8, RETIRES), Lookup::Miss, "the first slot went first");
        assert_eq!(table.lookup(2 << 20, 8, RETIRES), Lookup::Hit(0x2_0000_0000));
        // Same start again: rewritten in place, not a second entry.
        assert!(table.fill(RETIRES, 2 << 20, (2 << 20) + 0x2000, 0x7_0000_0000));
        assert_eq!(table.lookup((2 << 20) + 0x1800, 8, RETIRES), Lookup::Hit(0x7_0000_1800));
    }

    #[test]
    fn a_table_being_written_answers_nothing() {
        let table = SectionTable::new();
        assert!(table.fill(RETIRES, 0x1_0000, 0x2_0000, 0xA000_0000));
        table.seq.fetch_add(1, Ordering::AcqRel);
        assert_eq!(table.lookup(0x1_0000, 16, RETIRES), Lookup::Miss);
        let _writer = table.writer.lock().unwrap();
        table.seq.fetch_add(1, Ordering::AcqRel);
        assert!(!table.fill(RETIRES, 0x4_0000, 0x5_0000, 1), "a second writer skips");
        assert_eq!(table.lookup(0x1_0000, 16, RETIRES), Lookup::Hit(0xA000_0000));
    }

    #[test]
    fn concurrent_fills_never_tear_a_section() {
        // Each section's GPU address is its start times 16 and its length
        // 64 KiB: a torn read would answer another address.
        let table = Arc::new(SectionTable::new());
        let writers: Vec<_> = (0..4u64).map(|w| {
            let table = table.clone();
            std::thread::spawn(move || for i in 0..20_000u64 {
                let start = ((w * 20_000 + i) % 40 + 1) << 16;
                table.fill(RETIRES + (i / 5_000), start, start + 0x1_0000, start * 16);
            })
        }).collect();
        for n in 0..200_000u64 {
            let start = (n % 40 + 1) << 16;
            for retires in RETIRES..RETIRES + 4 {
                if let Lookup::Hit(gpu) = table.lookup(start + 0x80, 0x40, retires) {
                    assert_eq!(gpu, start * 16 + 0x80);
                }
            }
        }
        for writer in writers { writer.join().unwrap(); }
    }

    fn answer(key: [u32; 2]) -> prep2::Prepared {
        prep2::Prepared {
            key,
            entry: [0xA000_0040, 0, 0x100],
            va: 0x2_0000_0040,
            bytes: 0x100,
            pool_memory: SlotMemory { title: 11, wrappers: 12 },
            retires: RETIRES,
            table: (0x2_0000_0040, 0x100),
            sampled: None,
        }
    }

    #[test]
    fn a_ready_answer_is_taken_while_key_retires_and_memory_stand() {
        let cell = prep2::PrepCell::default();
        let a = answer([7, 1 << 30]);
        assert!(cell.write(&a));
        let same = |_: u64, _: u64| SlotMemory { title: 11, wrappers: 12 };
        assert_eq!(judge(Some(cell.read(a.key)), RETIRES, same), (Some(a), Verdict::Ready));
        // The boundary's write is the pass's: the entry as resolved.
        assert_eq!(judge(Some(cell.read(a.key)), RETIRES, same).0.map(|a| a.entry), Some([0xA000_0040, 0, 0x100]));
    }

    #[test]
    fn a_changed_key_a_retire_or_a_remap_is_never_taken() {
        let cell = prep2::PrepCell::default();
        let a = answer([7, 1 << 30]);
        assert!(cell.write(&a));
        let same = |_: u64, _: u64| SlotMemory { title: 11, wrappers: 12 };
        // The title wrote another record over the slot (another CBV, or any
        // non-CBV view: its key differs).
        assert_eq!(judge(Some(cell.read([8, 1 << 30])), RETIRES, same), (None, Verdict::StaleKey));
        assert_eq!(judge(Some(cell.read([7, 0x10])), RETIRES, same), (None, Verdict::StaleKey));
        // A pool section began retiring (freed or evicted) since it resolved.
        assert_eq!(judge(Some(cell.read(a.key)), RETIRES + 1, same), (None, Verdict::StaleRetire));
        // The range was remapped, or the registry over it changed.
        let remapped = |_: u64, _: u64| SlotMemory { title: 11, wrappers: 13 };
        assert_eq!(judge(Some(cell.read(a.key)), RETIRES, remapped), (None, Verdict::StaleMemory));
        let moved = |_: u64, _: u64| SlotMemory { title: 12, wrappers: 12 };
        assert_eq!(judge(Some(cell.read(a.key)), RETIRES, moved), (None, Verdict::StaleMemory));
        // The range asked is the answer's own.
        let asked = std::cell::Cell::new((0, 0));
        let _ = judge(Some(cell.read(a.key)), RETIRES, |va, bytes| { asked.set((va, bytes)); same(va, bytes) });
        assert_eq!(asked.get(), (a.va, a.bytes));
        // No cell, or one being written.
        assert_eq!(judge(None, RETIRES, same), (None, Verdict::Empty));
        assert_eq!(judge(Some(prep2::PrepCell::default().read(a.key)), RETIRES, same), (None, Verdict::Empty));
        // The memory is asked only once key and retires stand.
        let judged = judge(Some(cell.read(a.key)), RETIRES + 1, |_, _| panic!("asked after a retire"));
        assert_eq!(judged.1, Verdict::StaleRetire);
    }

    #[test]
    fn verdicts_count_as_record_prep2_counts_them() {
        assert_eq!(Verdict::Ready.count(), prep2::Count::Ready);
        assert_eq!(Verdict::Empty.count(), prep2::Count::Empty);
        assert_eq!(Verdict::StaleKey.count(), prep2::Count::StaleKey);
        assert_eq!(Verdict::StaleRetire.count(), prep2::Count::StaleRetire);
        assert_eq!(Verdict::StaleMemory.count(), prep2::Count::StaleMemory);
    }

    /// A view heap (32-byte descriptors) of `count` slots at `start`.
    fn views(start: u64, count: u32, heap: usize) -> HeapAt {
        HeapAt { start, end: start + u64::from(count) * 32, heap, kind: 0, count, step: 32 }
    }

    #[test]
    fn heap_ranges_answer_as_the_mutex_list_would() {
        let ranges = HeapRanges::new();
        assert_eq!(ranges.find(|_, _| true), Found::None);
        let list = [views(0x1000, 0x80, 1), views(0x3000, 0x80, 2), views(0x1800, 0x1C0, 3)];
        ranges.store(&list);
        let at = |handle: u64| ranges.find(|start, end| (start..end).contains(&handle));
        assert_eq!(at(0x1000), Found::Heap(list[0]));
        assert_eq!(at(0x1900), Found::Heap(list[0]), "the first in order, as the scan");
        assert_eq!(at(0x4800), Found::Heap(list[2]));
        assert_eq!(at(0x5000), Found::None);
        // A dropped heap is gone before it is freed.
        ranges.store(&list[1..]);
        assert_eq!(at(0x1000), Found::None);
        assert_eq!(at(0x1900), Found::Heap(list[2]));
        // More heaps than kept: ask the mutex.
        let many: Vec<_> = (0..=HEAP_RANGES as u64).map(|i| views(i << 20, 8, i as usize)).collect();
        ranges.store(&many);
        assert_eq!(at(0), Found::Unknown);
        ranges.store(&many[..HEAP_RANGES]);
        assert_eq!(at(5 << 20), Found::Heap(many[5]));
        // Being written: ask the mutex.
        ranges.seq.fetch_add(1, Ordering::AcqRel);
        assert_eq!(at(5 << 20), Found::Unknown);
    }

    #[test]
    fn heap_ranges_carry_the_description_slot_lookups_read() {
        let ranges = HeapRanges::new();
        let samplers = HeapAt { start: 0x9000, end: 0x9000 + 4 * 16, heap: 7, kind: 1, count: 4, step: 16 };
        ranges.store(&[views(0x1000, 0x80, 1), samplers]);
        let Found::Heap(found) = ranges.find(|start, end| (start..end).contains(&0x9010)) else { panic!("kept") };
        assert_eq!((found.heap, found.kind, found.count, found.step), (7, 1, 4, 16));
        // Index and handle as `Heap::index` / `Heap::handle` answer them.
        assert_eq!(found.index(0x9000), Some(0));
        assert_eq!(found.index(0x901F), Some(1), "inside a descriptor: its slot");
        assert_eq!(found.index(0x9040), None, "past the last descriptor");
        assert_eq!(found.index(0x8FF0), None, "before the heap");
        assert_eq!(found.handle(3), Some(0x9030));
        assert_eq!(found.handle(4), None);
        assert_eq!(found.index(u64::MAX), None);
        // No descriptor size (an unknown kind): no slot.
        let unknown = HeapAt { step: 0, ..found };
        assert_eq!((unknown.index(0x9000), unknown.handle(0)), (None, None));
        // A rewritten list carries the new heap's description, not the old.
        let bigger = HeapAt { start: 0x9000, end: 0x9000 + 8 * 32, heap: 8, kind: 0, count: 8, step: 32 };
        ranges.store(&[bigger]);
        assert_eq!(ranges.find(|start, end| (start..end).contains(&0x9010)), Found::Heap(bigger));
    }

    #[test]
    fn concurrent_heap_stores_never_tear_a_range() {
        let ranges = Arc::new(HeapRanges::new());
        let writer = {
            let ranges = ranges.clone();
            std::thread::spawn(move || for i in 0..20_000u64 {
                let n = (i % 8 + 1) as usize;
                let list: Vec<_> = (0..n as u64).map(|j| {
                    let k = i + j;
                    HeapAt { start: k << 16, end: (k << 16) + 0x100, heap: (k * 3) as usize,
                        kind: (k % 4) as u32, count: (k as u32) | 1, step: ((k % 4) as u32 + 1) * 16 }
                }).collect();
                ranges.store(&list);
            })
        };
        for _ in 0..200_000 {
            if let Found::Heap(at) = ranges.find(|_, _| true) {
                let k = at.start >> 16;
                assert_eq!(at.end, at.start + 0x100);
                assert_eq!(at.heap as u64, k * 3);
                assert_eq!((at.kind, at.count, at.step), ((k % 4) as u32, (k as u32) | 1, ((k % 4) as u32 + 1) * 16));
            }
        }
        writer.join().unwrap();
    }

    #[test]
    fn a_thread_adds_its_counts_in_batches() {
        let mut tally = Tally::default();
        assert!(tally.timed(), "the first call is timed");
        tally.add(Count::Busy);
        tally.add_n(Count::TableKept, 3);
        let shared = |what: Count| COUNTERS[what as usize].load(Ordering::Relaxed);
        let (busy, kept) = (shared(Count::Busy), shared(Count::TableKept));
        tally.call_done();
        assert!(!tally.timed());
        for _ in 1..FLUSH_EVERY - 1 { tally.call_done(); }
        assert_eq!((shared(Count::Busy), shared(Count::TableKept)), (busy, kept));
        tally.call_done();
        assert_eq!((shared(Count::Busy) - busy, shared(Count::TableKept) - kept), (1, 3));
        assert!(tally.counts.iter().all(|&n| n == 0));
    }

    #[test]
    fn the_present_line_names_every_count() {
        let mut counts = [0; COUNTS];
        counts[Count::OfferNs as usize] = 2500;
        counts[Count::PendVerifyMismatch as usize] = 1;
        counts[Count::CarryBusy as usize] = 3;
        assert_eq!(fields(counts), "offered=0 offer_us=2 prepared=0 same=0 held=0 not_constant=0 no_cell=0 no_page=0 \
            not_pool=0 past=0 retiring=0 busy=0 table_hits=0 table_asked=0 table_kept=0 pend_looked=0 pend_taken=0 \
            pend_verified=0 verify_mismatch=1 table_offered=0 views_busy=0 carried=0 carry_differs=0 carry_not_pool=0 \
            carry_stale=0 carry_moved=0 carry_busy=3");
    }
}
