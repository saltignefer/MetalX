//! U3 of bet A (`six-bets/a-guest-memory`, `DECISION.md` §6): buffer
//! descriptor slots whose title range is an alias answered by a pool
//! section's heap buffer, written as arithmetic before the general path
//! (whenever U2 is active; `VICTORY_METAL_PURE_SLOTS=shadow` computes and compares only).
//!
//! The general path resolves such a slot through the view's encoder, the
//! title window, the fast windows or the chunks lock, and answers with the
//! pool buffer U2 registers (`victory_metal::pool::buffer_for`). The pure
//! pass asks the same two questions directly: the title range's provenance
//! (`title_memory_resolve`) and the section's buffer at the alias address.
//! Its entry is the one the general path writes: `DescriptorEntry::buffer`
//! of the pool buffer's GPU address plus the alias offset, and the view's
//! byte count. Everything that is not that (textures, samplers, typed
//! views, empty views, Direct, Guest, Remappable and Host ranges, anonymous
//! sections, ranges past a section's end, retiring sections, a title memory
//! change while the slot resolved) goes to the general path, counted by
//! reason.
//!
//! Here: the switch, the decision for one view (no device; tested below)
//! and the counters printed on the guest memory line
//! (`metal_pool::log_present`). The pass over a boundary's slots, which
//! keeps the slot indexes as the general path does, is `metal::pure_slots`.
//!
//! W1 (`VICTORY_METAL_SLOT_WRITE_AHEAD=1`, `submit-parallel/DESIGN.md` §W1,
//! needs the pass active): the same entry is written on the title's thread
//! when the title writes the slot (`descriptor::mirror_slots`), and its
//! `SlotScope::Pool` stamp published, so the pass at the next boundary
//! finds the slot holding and has no work. Here: its switch, its per-frame
//! budget, and the ledger that counts what became of each slot written
//! ahead; the write is `metal::pure_slots::write_ahead`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

#[cfg(windows)]
use victory_metal::ir::DescriptorEntry;

#[cfg(windows)]
use crate::descriptor::View;

/// What the pass does at a boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// U2 not active: the pass never runs.
    Off,
    /// Computes each slot's entry, lets the general path write it, then
    /// compares (`pure_mismatch`).
    Shadow,
    /// Writes the entries it has; the general path gets the rest.
    Active,
}

static MODE: AtomicU8 = AtomicU8::new(0);

/// The mode `VICTORY_METAL_PURE_SLOTS` asks for (`shadow`, else active),
/// granted only with U2 active (the Metal page
/// pool and pool alias, both on by default); and whether an explicit request
/// was refused.
pub(crate) fn mode_for(requested: Option<&str>, alias_active: bool) -> (Mode, bool) {
    let asked = if requested == Some("shadow") { Mode::Shadow } else { Mode::Active };
    if !alias_active { (Mode::Off, requested.is_some()) } else { (asked, false) }
}

/// Settles the switch once, where U2 is settled (`metal_pool::decide`).
pub(crate) fn decide(alias_active: bool) -> Mode {
    let requested = std::env::var("VICTORY_METAL_PURE_SLOTS").ok();
    let (mode, refused) = mode_for(requested.as_deref(), alias_active);
    MODE.store(mode as u8, Ordering::Release);
    match mode {
        Mode::Active => tracing::info!("Metal: pool alias buffer slots are written as arithmetic before the general path"),
        Mode::Shadow => tracing::info!("Metal: pool alias buffer slots are computed as arithmetic and compared with the general path (VICTORY_METAL_PURE_SLOTS=shadow)"),
        Mode::Off if refused => tracing::warn!(
            "Metal: VICTORY_METAL_PURE_SLOTS has no effect without the Metal page pool and pool alias granted; slots go through the general path"),
        Mode::Off => {}
    }
    decide_ahead(mode);
    decide_lean(mode);
    decide_index(mode);
    mode
}

/// The lean pass (`VICTORY_METAL_PURE_LEAN`, `goal-33ms/PURE-LEAN.md`): the
/// same slots, entries, stamps and indexes as the pass, its questions
/// asked once per run of slots instead of once per slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lean {
    /// The pass not active.
    Off,
    /// The pass as it was, and the lean answer computed beside each of its
    /// own and compared (`lean_mismatch_*`).
    Shadow,
    /// The lean answer is the one written; the ledger is kept only for W1.
    /// The default since pure-lean (2026-12-01).
    On,
}

static LEAN: AtomicU8 = AtomicU8::new(0);

/// The lean mode `VICTORY_METAL_PURE_LEAN` asks for (`shadow`, else on),
/// granted only with the pass active; and whether an explicit request was refused.
pub(crate) fn lean_for(requested: Option<&str>, pass: Mode) -> (Lean, bool) {
    let asked = if requested == Some("shadow") { Lean::Shadow } else { Lean::On };
    if pass != Mode::Active { (Lean::Off, requested.is_some()) } else { (asked, false) }
}

fn decide_lean(pass: Mode) -> Lean {
    let requested = std::env::var("VICTORY_METAL_PURE_LEAN").ok();
    let (lean, refused) = lean_for(requested.as_deref(), pass);
    LEAN.store(lean as u8, Ordering::Release);
    match lean {
        Lean::On => tracing::info!("Metal: the pure slot pass answers runs of slots from one alias page and section"),
        Lean::Shadow => tracing::info!("Metal: the pure slot pass computes the lean answer beside its own and compares (VICTORY_METAL_PURE_LEAN=shadow)"),
        Lean::Off if refused => tracing::warn!("Metal: VICTORY_METAL_PURE_LEAN has no effect without the pure slot pass active"),
        Lean::Off => {}
    }
    lean
}

pub(crate) fn lean() -> Lean {
    match LEAN.load(Ordering::Acquire) {
        1 => Lean::Shadow,
        2 => Lean::On,
        _ => Lean::Off,
    }
}

/// Where the pure pass keeps its slots for section retirement, and how
/// the lean pass caches title pages (`VICTORY_METAL_PURE_INDEX`,
/// `goal-33ms/PURE-LEAN-2.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Index {
    /// The pass not active (or W1's writes): each slot in `gpu_slots` by
    /// its GPU address, the lean pass's one-page cache.
    Off,
    /// Both: `gpu_slots` as before and the heap's pool bit set; a section
    /// retirement and every [`INDEX_CHECK_PASSES`] passes compare the two
    /// answers (`index_*` counters); the lean pass's page cache.
    Shadow,
    /// The slot's bit in the heap's pool set ([`SlotBits`]) in place of a
    /// `gpu_slots` record: a pool section's retirement finds its slots by
    /// their entries among the set; and the slot's title range in the
    /// heap's [`PoolRanges`] in place of a `guest_slots` record (S3 on the
    /// CPU): the remap re-encode asks both. The lean pass's page cache.
    Full,
}

impl Index {
    /// Pool slots in the pool set instead of `gpu_slots`.
    pub(crate) fn gpu_pool(self) -> bool {
        self == Self::Full
    }

    /// Pool slots in [`PoolRanges`] instead of `guest_slots`.
    pub(crate) fn guest_pool(self) -> bool {
        self == Self::Full
    }

    /// Pool slots kept both ways (the shadow compares the answers).
    pub(crate) fn both(self) -> bool {
        self == Self::Shadow
    }
}

static INDEX: AtomicU8 = AtomicU8::new(0);

/// The index mode `VICTORY_METAL_PURE_INDEX` asks for (`shadow`, else
/// full), granted only with the pass active; and whether an explicit request was refused.
pub(crate) fn index_for(requested: Option<&str>, pass: Mode) -> (Index, bool) {
    let asked = if requested == Some("shadow") { Index::Shadow } else { Index::Full };
    if pass == Mode::Active { (asked, false) } else { (Index::Off, requested.is_some()) }
}

fn decide_index(pass: Mode) -> Index {
    let requested = std::env::var("VICTORY_METAL_PURE_INDEX").ok();
    let (index, refused) = index_for(requested.as_deref(), pass);
    INDEX.store(index as u8, Ordering::Release);
    match index {
        Index::Full => tracing::info!("Metal: pure slots are kept in a per-heap pool set and pool ranges, not in gpu_slots and guest_slots; title pages in a direct-mapped cache"),
        Index::Shadow => tracing::info!("Metal: pure slots are kept both ways; section retirement and remap answers compared (VICTORY_METAL_PURE_INDEX=shadow)"),
        Index::Off if refused => tracing::warn!("Metal: VICTORY_METAL_PURE_INDEX has no effect without the pure slot pass active"),
        Index::Off => {}
    }
    index
}

pub(crate) fn index() -> Index {
    match INDEX.load(Ordering::Acquire) {
        1 => Index::Shadow,
        2 => Index::Full,
        _ => Index::Off,
    }
}

/// `VICTORY_METAL_PURE_FORCE_RETIRE=<n>` (a test switch, with the index
/// not off): a dry retirement of one live pool section at the first
/// boundary of 3D frame `n` and every [`FORCE_RETIRE_EVERY`] 3D frames on,
/// nulling what a real retirement with the index on would null and then
/// counting what still names the section (`forced_left`: 0, or a real
/// retirement would leave a slot naming a freed buffer). Nothing is freed.
pub(crate) fn force_retire_setting(value: Option<&str>) -> Option<u64> {
    value?.trim().parse::<u64>().ok().filter(|&frame| frame > 0)
}

pub(crate) const FORCE_RETIRE_EVERY: u64 = 60;

pub(crate) fn force_retire_frame() -> Option<u64> {
    static FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAME.get_or_init(|| {
        let frame = force_retire_setting(std::env::var("VICTORY_METAL_PURE_FORCE_RETIRE").ok().as_deref());
        if let Some(frame) = frame {
            tracing::warn!(frame, every = FORCE_RETIRE_EVERY,
                "Metal: TEST: dry retirement of a live pool section from this 3D frame (VICTORY_METAL_PURE_FORCE_RETIRE); slots it names are nulled and resolve again");
        }
        frame
    })
}

/// Whether 3D frame `frame` fires a forced retirement, the last fired at
/// `last` (0: none yet), the first at `first`.
pub(crate) fn force_retire_due(first: u64, last: u64, frame: u64) -> bool {
    frame >= first && (last == 0 || frame >= last + FORCE_RETIRE_EVERY)
}

/// With the index in shadow, the pool set is checked against `gpu_slots`
/// for every live section once in this many passes (some 10 frames).
pub(crate) const INDEX_CHECK_PASSES: u64 = 512;

/// A set of slot numbers, one bit each: the heap's slots the pure pass
/// wrote with a pool buffer entry ([`Index::Full`]). A bit is cleared only
/// when a retirement nulls the slot; a slot written since by another path
/// keeps its bit, and its entry is what the retirement asks.
#[derive(Default)]
pub(crate) struct SlotBits {
    words: Vec<u64>,
    count: usize,
    /// W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT`: each slot whose bit
    /// changes is marked in its heap's write-through cells (empty off).
    wt: super::metal_lockfree_facts::FactsSink,
}

impl SlotBits {
    /// With the heap's write-through sink (W12-238).
    pub(crate) fn with_wt(wt: super::metal_lockfree_facts::FactsSink) -> Self {
        Self { wt, ..Self::default() }
    }

    pub(crate) fn set(&mut self, slot: u32) {
        let (word, bit) = (slot as usize / 64, 1u64 << (slot % 64));
        if word >= self.words.len() { self.words.resize(word + 1, 0); }
        if self.words[word] & bit == 0 {
            self.wt.mark(slot);
            self.words[word] |= bit;
            self.count += 1;
        }
    }

    pub(crate) fn clear(&mut self, slot: u32) {
        let (word, bit) = (slot as usize / 64, 1u64 << (slot % 64));
        if let Some(w) = self.words.get_mut(word) && *w & bit != 0 {
            self.wt.mark(slot);
            *w &= !bit;
            self.count -= 1;
        }
    }

    pub(crate) fn contains(&self, slot: u32) -> bool {
        self.words.get(slot as usize / 64).is_some_and(|w| w & (1 << (slot % 64)) != 0)
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    /// The slots in the set, in order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(i, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                if rest == 0 { return None; }
                let bit = rest.trailing_zeros();
                rest &= rest - 1;
                Some(i as u32 * 64 + bit)
            })
        })
    }
}

/// Counters for `pure_write` fast-path eligibility, invariant verification,
/// side-map probes, `PoolRanges` page pushes/compactions, and live entry fences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FastWriteTotals {
    pub pure_fast_safe: u64,
    pub pure_fast_mismatch: u64,
    pub pure_was_pool: u64,
    pub pool_page_pushes: u64,
    pub pool_page_compacts: u64,
    pub pure_map_probes: u64,
    pub pure_live_fences: u64,
    /// Of `pool_page_pushes`, those whose page list was the last one pushed
    /// to (`VICTORY_METAL_PURE_BATCH_WRITE=1` only): no page lookup.
    pub pool_page_memo_hits: u64,
}

/// A counter the pure pass bumps per slot, by the module that prints it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TallyCounter {
    Texture(super::metal_pure_texture::Count),
    Typed(super::metal_pure_typed::Count),
    Prep(super::metal_record_prep2::Count),
}

/// The per-slot counters of one pure pass, kept in the pass and added to
/// their global counters once on [`Self::flush`] (or on [`Drop`] if the pass
/// unwinds early): one `fetch_add` per counter and pass in place of one per
/// slot. Counting only: no decision reads these counters, and every count
/// still lands in the same counter before the pass leaves scope.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct PassTally {
    /// `VICTORY_METAL_PURE_TEXTURE`: answered, written, not in the records cache.
    pub texture_answered: u64,
    pub texture_written: u64,
    pub texture_not_cached: u64,
    /// `VICTORY_METAL_PURE_TEX_FAST`: view-map locks the ID filters skipped.
    pub texture_side_skipped: u64,
    /// `VICTORY_METAL_PURE_TYPED`: what `typed_resolve` counts.
    pub typed_answered: u64,
    pub typed_made: u64,
    pub typed_not_pool: u64,
    pub typed_refused_format: u64,
    pub typed_refused_align: u64,
    pub typed_refused_metal: u64,
    /// `VICTORY_METAL_RECORD_PREP2`: ready answers taken.
    pub prep_used: u64,
}

impl PassTally {
    /// One of `typed_resolve`'s counts. A count it does not keep goes to
    /// its global counter at once.
    pub(crate) fn typed(&mut self, what: super::metal_pure_typed::Count) {
        use super::metal_pure_typed::Count;
        match what {
            Count::Answered => self.typed_answered += 1,
            Count::Made => self.typed_made += 1,
            Count::NotPool => self.typed_not_pool += 1,
            Count::RefusedFormat => self.typed_refused_format += 1,
            Count::RefusedAlign => self.typed_refused_align += 1,
            Count::RefusedMetal => self.typed_refused_metal += 1,
            other => super::metal_pure_typed::count(other, 1),
        }
    }

    /// Takes and emits each non-zero count, zeroing `self` so later drains or
    /// [`Drop`] cannot emit the same counts twice.
    pub(crate) fn drain(&mut self, mut sink: impl FnMut(TallyCounter, u64)) {
        use super::metal_pure_texture::Count as Tex;
        use super::metal_pure_typed::Count as Typed;
        use super::metal_record_prep2::Count as Prep;
        let all = [
            (TallyCounter::Texture(Tex::Answered), std::mem::take(&mut self.texture_answered)),
            (TallyCounter::Texture(Tex::Written), std::mem::take(&mut self.texture_written)),
            (TallyCounter::Texture(Tex::NotCached), std::mem::take(&mut self.texture_not_cached)),
            (TallyCounter::Texture(Tex::SideSkipped), std::mem::take(&mut self.texture_side_skipped)),
            (TallyCounter::Typed(Typed::Answered), std::mem::take(&mut self.typed_answered)),
            (TallyCounter::Typed(Typed::Made), std::mem::take(&mut self.typed_made)),
            (TallyCounter::Typed(Typed::NotPool), std::mem::take(&mut self.typed_not_pool)),
            (TallyCounter::Typed(Typed::RefusedFormat), std::mem::take(&mut self.typed_refused_format)),
            (TallyCounter::Typed(Typed::RefusedAlign), std::mem::take(&mut self.typed_refused_align)),
            (TallyCounter::Typed(Typed::RefusedMetal), std::mem::take(&mut self.typed_refused_metal)),
            (TallyCounter::Prep(Prep::Used), std::mem::take(&mut self.prep_used)),
        ];
        for (counter, n) in all {
            if n != 0 { sink(counter, n); }
        }
    }

    /// Adds the pass's pending counts to the global counters and zeroes `self`.
    pub(crate) fn flush(&mut self) {
        self.drain(|counter, n| match counter {
            TallyCounter::Texture(what) => super::metal_pure_texture::count(what, n),
            TallyCounter::Typed(what) => super::metal_pure_typed::count(what, n),
            TallyCounter::Prep(what) => super::metal_record_prep2::count(what, n),
        });
    }
}

impl Drop for PassTally {
    fn drop(&mut self) {
        self.flush();
    }
}

/// `VICTORY_METAL_PURE_BATCH_WRITE`: on by default (Wave 6/7 packs); `0`,
/// `off` or `false` turns it off ([`super::metal_switch::default_on`]).
pub(crate) fn batch_write_for(requested: Option<&str>) -> bool {
    super::metal_switch::default_on(requested)
}

/// Whether the pure pass batches its lookups (`VICTORY_METAL_PURE_BATCH_WRITE`, on unless `0`):
/// the heap of the previous request kept for the next one of the same heap,
/// the page list of the previous [`PoolRanges`] push kept for the next push to
/// the same page, and the heap of the previous publication kept in
/// `publish_slots`. Lossless: every memo answers what the lookup it skips
/// would answer, so every heap, index, entry and stamp is the same either way.
pub(crate) fn batch_write() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = batch_write_for(std::env::var("VICTORY_METAL_PURE_BATCH_WRITE").ok().as_deref());
        if on {
            tracing::info!("Metal: the pure pass batches its heap, page and publication lookups (VICTORY_METAL_PURE_BATCH_WRITE)");
        }
        on
    })
}

/// The batch write's lookups skipped and made, taken per frame
/// ([`take_batch_fields`]).
pub(crate) struct BatchCounts {
    heap_hits: AtomicU64,
    heap_lookups: AtomicU64,
    page_hits: AtomicU64,
    publish_hits: AtomicU64,
    publish_lookups: AtomicU64,
}

pub(crate) static BATCH_COUNTS: BatchCounts = BatchCounts {
    heap_hits: AtomicU64::new(0),
    heap_lookups: AtomicU64::new(0),
    page_hits: AtomicU64::new(0),
    publish_hits: AtomicU64::new(0),
    publish_lookups: AtomicU64::new(0),
};

impl BatchCounts {
    /// One pure pass: heaps taken from the memo and looked up, page pushes
    /// that took the page memo.
    pub(crate) fn add_pass(&self, heap_hits: u64, heap_lookups: u64, page_hits: u64) {
        let add = |c: &AtomicU64, n: u64| if n != 0 { c.fetch_add(n, Ordering::Relaxed); };
        add(&self.heap_hits, heap_hits);
        add(&self.heap_lookups, heap_lookups);
        add(&self.page_hits, page_hits);
    }

    /// One `publish_slots` call: heaps taken from the memo and looked up.
    pub(crate) fn add_publish(&self, hits: u64, lookups: u64) {
        let add = |c: &AtomicU64, n: u64| if n != 0 { c.fetch_add(n, Ordering::Relaxed); };
        add(&self.publish_hits, hits);
        add(&self.publish_lookups, lookups);
    }
}

/// ` batch_heap_hits=… batch_heap_lookups=… batch_page_hits=…
/// batch_publish_hits=… batch_publish_lookups=…` since the last call, for the
/// `MetalPureLean` line; empty with the batch write off (the line as before).
pub(crate) fn take_batch_fields() -> String {
    if !batch_write() { return String::new(); }
    let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
    let c = &BATCH_COUNTS;
    format!(" batch_heap_hits={} batch_heap_lookups={} batch_page_hits={} batch_publish_hits={} batch_publish_lookups={}",
        take(&c.heap_hits), take(&c.heap_lookups), take(&c.page_hits), take(&c.publish_hits), take(&c.publish_lookups))
}

pub(crate) struct FastWriteCounts {
    pure_fast_safe: AtomicU64,
    pure_fast_mismatch: AtomicU64,
    pure_was_pool: AtomicU64,
    pool_page_pushes: AtomicU64,
    pool_page_compacts: AtomicU64,
    pure_map_probes: AtomicU64,
    pure_live_fences: AtomicU64,
}

impl FastWriteCounts {
    pub(crate) const fn new() -> Self {
        Self {
            pure_fast_safe: AtomicU64::new(0),
            pure_fast_mismatch: AtomicU64::new(0),
            pure_was_pool: AtomicU64::new(0),
            pool_page_pushes: AtomicU64::new(0),
            pool_page_compacts: AtomicU64::new(0),
            pure_map_probes: AtomicU64::new(0),
            pure_live_fences: AtomicU64::new(0),
        }
    }

    pub(crate) fn add(&self, delta: &FastWriteTotals) {
        let add = |c: &AtomicU64, n: u64| if n != 0 { c.fetch_add(n, Ordering::Relaxed); };
        add(&self.pure_fast_safe, delta.pure_fast_safe);
        add(&self.pure_fast_mismatch, delta.pure_fast_mismatch);
        add(&self.pure_was_pool, delta.pure_was_pool);
        add(&self.pool_page_pushes, delta.pool_page_pushes);
        add(&self.pool_page_compacts, delta.pool_page_compacts);
        add(&self.pure_map_probes, delta.pure_map_probes);
        add(&self.pure_live_fences, delta.pure_live_fences);
    }

    pub(crate) fn totals(&self) -> FastWriteTotals {
        let load = |c: &AtomicU64| c.load(Ordering::Relaxed);
        FastWriteTotals {
            pure_fast_safe: load(&self.pure_fast_safe),
            pure_fast_mismatch: load(&self.pure_fast_mismatch),
            pure_was_pool: load(&self.pure_was_pool),
            pool_page_pushes: load(&self.pool_page_pushes),
            pool_page_compacts: load(&self.pool_page_compacts),
            pure_map_probes: load(&self.pure_map_probes),
            pure_live_fences: load(&self.pure_live_fences),
            // Counted per frame in `BATCH_COUNTS`, not here.
            pool_page_memo_hits: 0,
        }
    }
}

pub(crate) static FAST_WRITE_COUNTS: FastWriteCounts = FastWriteCounts::new();

/// Cumulative `(pure_fast_safe, pure_fast_mismatch, pure_was_pool, pool_page_pushes, pure_map_probes, pure_live_fences)`.
pub(crate) fn pure_write_fast_counts() -> (u64, u64, u64, u64, u64, u64) {
    let t = FAST_WRITE_COUNTS.totals();
    (
        t.pure_fast_safe,
        t.pure_fast_mismatch,
        t.pure_was_pool,
        t.pool_page_pushes,
        t.pure_map_probes,
        t.pure_live_fences,
    )
}

/// Ranges of at most this length are listed by the 64 KiB page they start
/// in; longer ones (rare: big placed buffer views) in a [`super::metal_lean_slots::SlotRanges`].
pub(crate) const POOL_RANGE_PAGE: u64 = 1 << 16;

/// One 64 KiB page's lazy slot list and its amortized compaction threshold.
struct PageList {
    slots: Vec<u32>,
    /// Next length threshold for amortized compaction (`(live * 2).max(64)`).
    next_compact: usize,
}

impl Default for PageList {
    fn default() -> Self {
        Self { slots: Vec::new(), next_compact: 64 }
    }
}

/// `VICTORY_METAL_PURE_SLOT_FAST_GEN=1` (`metal::pure_slots::pure_kept`):
/// whether the pool rewrite fast path's index and table writes for slot
/// `index` ([`PoolRanges::set_pool_fast_memo`] of `[va, va + bytes)` and
/// `key`, `ViewTables::set_if_changed` of `table`) would write nothing: the
/// slot is in the pool set with that range and key, and the tables (if
/// any) hold that address and stride.
pub(crate) fn pool_slot_indexed(ranges: &PoolRanges, marked: &SlotBits, tables: Option<&super::metal_memory::ViewTables>,
    index: u32, key: [u32; 2], (va, bytes): (u64, u64), table: impl FnOnce() -> (u64, u32)) -> bool {
    bytes != 0
        && ranges.get(index) == Some((va, va + bytes))
        && ranges.key(index) == Some(key)
        && marked.contains(index)
        && tables.is_none_or(|tables| tables.get(index) == table())
}

/// Whether a [`PoolRanges`] update pushed to a 64 KiB page list and/or compacted it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PoolSetOutcome {
    pub pushed: bool,
    pub compacted: bool,
    /// The push took the page list of the previous push (no page lookup).
    pub memo_hit: bool,
}

/// Per-slot atomic range cell for [`PoolRanges`]: 24 bytes (exact same layout
/// as `(u64, u64, [u32; 2])`), allowing sound lock-free updates of strictly
/// disjoint slot indices under `HeapsGuard` (`VICTORY_METAL_PARALLEL_SYNC_HEAP`)
/// without casting `&[T]` to `*mut T` (zero Stacked/Tree Borrows UB).
#[derive(Default)]
struct RangeCell {
    lo: AtomicU64,
    hi: AtomicU64,
    key: AtomicU64,
}

impl RangeCell {
    #[inline]
    const fn pack_key(key: [u32; 2]) -> u64 {
        (key[0] as u64) | ((key[1] as u64) << 32)
    }

    #[inline]
    const fn unpack_key(word: u64) -> [u32; 2] {
        [word as u32, (word >> 32) as u32]
    }

    #[inline]
    fn zero() -> Self {
        Self::default()
    }

    #[inline]
    fn load_range(&self) -> (u64, u64) {
        (self.lo.load(Ordering::Relaxed), self.hi.load(Ordering::Relaxed))
    }

    #[inline]
    fn load_all(&self) -> (u64, u64, [u32; 2]) {
        (
            self.lo.load(Ordering::Relaxed),
            self.hi.load(Ordering::Relaxed),
            Self::unpack_key(self.key.load(Ordering::Relaxed)),
        )
    }

    #[inline]
    fn store_all(&self, lo: u64, hi: u64, key: [u32; 2]) {
        self.lo.store(lo, Ordering::Relaxed);
        self.hi.store(hi, Ordering::Relaxed);
        self.key.store(Self::pack_key(key), Ordering::Relaxed);
    }

    #[inline]
    fn load_range_mut(&mut self) -> (u64, u64) {
        (*self.lo.get_mut(), *self.hi.get_mut())
    }

    #[inline]
    fn store_all_mut(&mut self, lo: u64, hi: u64, key: [u32; 2]) {
        *self.lo.get_mut() = lo;
        *self.hi.get_mut() = hi;
        *self.key.get_mut() = Self::pack_key(key);
    }
}

/// The title ranges of the pure pass's slots (the pure index),
/// for the remap re-encode, in place of their `guest_slots` records: the
/// slot's current range by slot number, and the slots listed by the page
/// their range starts in. A slot is listed when its range moves to another
/// page and never unlisted there: a list keeps slots that left, and a
/// question checks each against its current range ([`Self::affected`]);
/// a list is compacted when it doubles. So a write is one store and, when
/// the page changes, one hash and a push (no removal from the old page).
/// The page lists live in a slab (`lists`) that only grows, named by page in
/// `pages`; `hot` is the last page pushed to and its list, so a run of pushes
/// to one page (`VICTORY_METAL_PURE_BATCH_WRITE=1`) skips the hash.
#[derive(Default)]
pub(crate) struct PoolRanges {
    /// By slot: the range (empty: none) and the record it was written from.
    ranges: Vec<RangeCell>,
    /// By page: its list's index in `lists`, never removed or changed.
    pages: crate::fx::Map<u64, u32>,
    lists: Vec<PageList>,
    /// The page of the last push and its list's index: `pages[hot.0] == hot.1`
    /// always (`pages` only gains entries), so taking it answers as `pages` would.
    hot: Option<(u64, u32)>,
    long: super::metal_lean_slots::SlotRanges,
    longs: usize,
    /// `VICTORY_METAL_LOCKFREE_FACTS`: each slot whose range or record
    /// changes is marked in its heap's slot facts (empty with the switch off).
    facts: super::metal_lockfree_facts::FactsSink,
}

impl PoolRanges {
    /// With the heap's slot facts sink (`VICTORY_METAL_LOCKFREE_FACTS`).
    pub(crate) fn with_facts(facts: super::metal_lockfree_facts::FactsSink) -> Self {
        Self { facts, ..Self::default() }
    }

    pub(crate) fn take_flat_dirty(&mut self) -> Vec<u32> {
        self.facts.take_flat_dirty()
    }

    pub(crate) fn restore_flat_dirty(&mut self, buf: Vec<u32>) {
        self.facts.restore_flat_dirty(buf);
    }

    fn page(range: (u64, u64)) -> Option<u64> {
        (range.0 < range.1 && range.1 - range.0 <= POOL_RANGE_PAGE).then_some(range.0 / POOL_RANGE_PAGE)
    }

    /// The slot's current range.
    pub(crate) fn get(&self, slot: u32) -> Option<(u64, u64)> {
        self.ranges.get(slot as usize).map(RangeCell::load_range).filter(|&(lo, hi)| lo < hi)
    }

    /// The record the slot's current range was written from, as `guest_slots.key`.
    pub(crate) fn key(&self, slot: u32) -> Option<[u32; 2]> {
        self.ranges.get(slot as usize)
            .filter(|cell| {
                let (lo, hi) = cell.load_range();
                lo < hi
            })
            .map(|cell| RangeCell::unpack_key(cell.key.load(Ordering::Relaxed)))
    }

    /// Replaces `slot`'s record key in place in O(1) without touching page
    /// lists or `long` when `slot` already holds the non-empty `(lo, hi)` `range`.
    pub(crate) fn replace_key(&mut self, slot: u32, range: (u64, u64), key: [u32; 2]) -> bool {
        if range.0 >= range.1 {
            return false;
        }
        if let Some(cell) = self.ranges.get_mut(slot as usize) && cell.load_range_mut() == range {
            self.facts.mark(slot);
            *cell.key.get_mut() = RangeCell::pack_key(key);
            return true;
        }
        false
    }

    /// Lock-free parallel update for strictly disjoint `slot` indices under
    /// `HeapsGuard` (`VICTORY_METAL_PARALLEL_SYNC_HEAP`) when both old and new
    /// ranges are short (`<= POOL_RANGE_PAGE`) and lie on the exact same
    /// `POOL_RANGE_PAGE`, so `pages`, `lists`, `hot`, and `long` need zero
    /// mutation. Returns `true` if updated in place; `false` if the caller
    /// must update `PoolRanges` serially post-join.
    ///
    /// Callers must guarantee every parallel worker accesses strictly disjoint
    /// `slot` indices under exclusive `HeapsGuard` so per-cell `(lo, hi, key)`
    /// stores never race with another writer to the same slot.
    pub(crate) fn try_set_same_page_disjoint(
        &self,
        slot: u32,
        lo: u64,
        hi: u64,
        key: [u32; 2],
        facts_dirty: &mut bool,
    ) -> bool {
        let Some(new_page) = Self::page((lo, hi)) else {
            return false;
        };
        let Some(cell) = self.ranges.get(slot as usize) else {
            return false;
        };
        let (old_lo, old_hi, old_key) = cell.load_all();
        let Some(old_page) = Self::page((old_lo, old_hi)) else {
            return false;
        };
        if old_page != new_page {
            return false;
        }
        if (old_lo, old_hi, old_key) != (lo, hi, key) {
            *facts_dirty |= self.facts.mark_parallel(slot);
            cell.store_all(lo, hi, key);
        }
        true
    }

    /// `memo`: take `hot` when it is this page (the batch write); else look
    /// the page up. Either way the same list gets the same push.
    fn push_page(&mut self, slot: u32, page: u64, amortized_compact: bool, memo: bool) -> PoolSetOutcome {
        let (at, memo_hit) = match self.hot {
            Some((hot, at)) if memo && hot == page => (at, true),
            _ => {
                let lists = &mut self.lists;
                let at = *self.pages.entry(page).or_insert_with(|| {
                    lists.push(PageList::default());
                    u32::try_from(lists.len() - 1).expect("fewer than 2^32 pool range pages")
                });
                (at, false)
            }
        };
        self.hot = Some((page, at));
        let entry = &mut self.lists[at as usize];
        entry.slots.push(slot);
        let should_compact = if amortized_compact {
            entry.slots.len() >= entry.next_compact
        } else {
            entry.slots.len() >= 64 && entry.slots.len().is_power_of_two()
        };
        if should_compact {
            // Compact: the slots whose current range still starts here, once.
            let ranges = &self.ranges;
            entry.slots.retain(|&s| {
                ranges.get(s as usize)
                    .map(RangeCell::load_range)
                    .filter(|&(lo, hi)| lo < hi)
                    .and_then(Self::page) == Some(page)
            });
            entry.slots.sort_unstable();
            entry.slots.dedup();
            entry.next_compact = (entry.slots.len().saturating_mul(2)).max(64);
            return PoolSetOutcome { pushed: true, compacted: true, memo_hit };
        }
        PoolSetOutcome { pushed: true, compacted: false, memo_hit }
    }

    /// Slot `slot` names title range `range`, written from record `key`, now
    /// (`None`: nothing), as `guest_slots.update`.
    pub(crate) fn set(&mut self, slot: u32, record: Option<((u64, u64), [u32; 2])>) {
        self.set_counted(slot, record, false);
    }

    /// As [`Self::set`], returning whether a page list push / compaction ran.
    /// `amortized_compact`: compact at `next_compact = (live * 2).max(64)`
    /// instead of every power-of-two length (avoids O(N) compaction thrashing
    /// when a 64 KiB page holds 63/127 live slots).
    pub(crate) fn set_counted(
        &mut self,
        slot: u32,
        record: Option<((u64, u64), [u32; 2])>,
        amortized_compact: bool,
    ) -> PoolSetOutcome {
        self.facts.mark(slot);
        let at = slot as usize;
        let range = record.map(|(range, _)| range).filter(|&(lo, hi)| lo < hi);
        let old = self.get(slot);
        if at >= self.ranges.len() {
            if range.is_none() { return PoolSetOutcome::default(); }
            self.ranges.resize_with(at + 1, RangeCell::zero);
        }
        match (range, record) {
            (Some((lo, hi)), Some((_, key))) => self.ranges[at].store_all_mut(lo, hi, key),
            _ => self.ranges[at].store_all_mut(0, 0, [0; 2]),
        }
        if old == range { return PoolSetOutcome::default(); }
        let (was_long, is_long) = (old.is_some_and(|r| Self::page(r).is_none()), range.is_some_and(|r| Self::page(r).is_none()));
        if was_long || is_long {
            self.long.update(slot, range.filter(|_| is_long).map(|r| (r, [slot, 0])));
            self.longs = self.longs + usize::from(is_long) - usize::from(was_long);
        }
        let Some(page) = range.and_then(Self::page) else { return PoolSetOutcome::default() };
        if old.and_then(Self::page) == Some(page) { return PoolSetOutcome::default(); }
        self.push_page(slot, page, amortized_compact, false)
    }

    /// Fast pool->pool update when `slot` already has an active range in
    /// `self.ranges` (`self.get(slot).is_some()`) and `lo < hi`: reads and
    /// writes `self.ranges[slot]` in one lookup and uses amortized compaction.
    #[cfg(test)]
    pub(crate) fn set_pool_fast(&mut self, slot: u32, lo: u64, hi: u64, key: [u32; 2]) -> PoolSetOutcome {
        self.set_pool_fast_memo(slot, lo, hi, key, false)
    }

    /// Drops `slot` from every page list and the long ranges, its range
    /// left: an index a question no longer finds it in (a fault to catch).
    #[cfg(test)]
    pub(crate) fn unlist(&mut self, slot: u32) {
        for list in &mut self.lists { list.slots.retain(|&s| s != slot); }
        if self.get(slot).is_some_and(|r| Self::page(r).is_none()) {
            self.long.update(slot, None);
            self.longs -= 1;
        }
    }

    /// Where slot `slot`'s range lies now, for a prefetch hint only (never
    /// read through); none past the ranges.
    pub(crate) fn range_hint(&self, slot: u32) -> Option<*const u8> {
        self.ranges.get(slot as usize).map(|range| std::ptr::from_ref(range).cast())
    }

    /// As [`Self::set_pool_fast`]; `memo` (`VICTORY_METAL_PURE_BATCH_WRITE=1`):
    /// a push to the page of the previous push takes its list without the
    /// lookup. The same state either way.
    pub(crate) fn set_pool_fast_memo(&mut self, slot: u32, lo: u64, hi: u64, key: [u32; 2], memo: bool) -> PoolSetOutcome {
        self.facts.mark(slot);
        let at = slot as usize;
        let Some(cell) = self.ranges.get_mut(at) else {
            return self.set_counted(slot, Some(((lo, hi), key)), true);
        };
        let old = cell.load_range_mut();
        if old.0 >= old.1 || lo >= hi {
            return self.set_counted(slot, Some(((lo, hi), key)), true);
        }
        cell.store_all_mut(lo, hi, key);
        if old == (lo, hi) {
            return PoolSetOutcome::default();
        }
        let old_short = old.1 - old.0 <= POOL_RANGE_PAGE;
        let new_short = hi - lo <= POOL_RANGE_PAGE;
        if old_short && new_short {
            let new_page = lo / POOL_RANGE_PAGE;
            if old.0 / POOL_RANGE_PAGE == new_page {
                return PoolSetOutcome::default();
            }
            return self.push_page(slot, new_page, true, memo);
        }
        let was_long = !old_short;
        let is_long = !new_short;
        self.long.update(slot, is_long.then_some(((lo, hi), [slot, 0])));
        self.longs = self.longs + usize::from(is_long) - usize::from(was_long);
        if new_short {
            self.push_page(slot, lo / POOL_RANGE_PAGE, true, memo)
        } else {
            PoolSetOutcome::default()
        }
    }

    /// The slots whose current range overlaps one of `changes` (address,
    /// length), each once, in order: what `guest_slots.affected` answers
    /// for the same slots.
    pub(crate) fn affected(&self, changes: &[(u64, u64)]) -> Vec<u32> {
        let mut found = Vec::new();
        for &(at, len) in changes {
            if len == 0 { continue; }
            let end = at.saturating_add(len);
            // A short range overlapping [at, end) starts in [at - PAGE + 1, end).
            let first = at.saturating_sub(POOL_RANGE_PAGE - 1) / POOL_RANGE_PAGE;
            let last = (end - 1) / POOL_RANGE_PAGE;
            for page in first..=last {
                let Some(&list) = self.pages.get(&page) else { continue };
                let list = &self.lists[list as usize];
                found.extend(list.slots.iter().copied().filter(|&slot| {
                    self.get(slot).is_some_and(|r| Self::page(r) == Some(page) && r.0 < end && r.1 > at)
                }));
            }
            if self.longs != 0 {
                self.long.overlapping(at, end, |slot| found.push(slot));
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// Everything the index holds, by page in page order (not slab order):
    /// each slot's range and key, each page's list as pushed and its next
    /// compaction, and the long-range count. Two indexes fed the same writes
    /// answer alike exactly when these are equal (the long ranges are the
    /// slots' own, in `ranges`).
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot(&self) -> (Vec<(u64, u64, [u32; 2])>, Vec<(u64, Vec<u32>, usize)>, usize) {
        let mut pages: Vec<(u64, Vec<u32>, usize)> = self.pages.iter()
            .map(|(&page, &at)| {
                let list = &self.lists[at as usize];
                (page, list.slots.clone(), list.next_compact)
            })
            .collect();
        pages.sort_unstable_by_key(|&(page, ..)| page);
        assert_eq!(self.pages.len(), self.lists.len(), "every list is named by one page");
        if let Some((page, at)) = self.hot {
            assert_eq!(self.pages.get(&page), Some(&at), "the hot page names its list");
        }
        let ranges: Vec<(u64, u64, [u32; 2])> = self.ranges.iter().map(RangeCell::load_all).collect();
        (ranges, pages, self.longs)
    }
}

/// Entries of the lean pass's page cache.
pub(crate) const PAGE_CACHE: usize = 256;

/// A direct-mapped cache of title pages by 64 KiB page number: the lean
/// pass's alias pages, each with the provenance epoch it was read under
/// ([`Index`] not off; the caller checks the epoch).
pub(crate) struct PageCache<T: Copy> {
    entries: Box<[Option<(u64, T)>; PAGE_CACHE]>,
}

impl<T: Copy> Default for PageCache<T> {
    fn default() -> Self {
        Self { entries: Box::new([None; PAGE_CACHE]) }
    }
}

impl<T: Copy> PageCache<T> {
    fn at(va: u64) -> (usize, u64) {
        let page = va >> 16;
        (((page ^ (page >> 8)) as usize) % PAGE_CACHE, page)
    }

    /// The value cached for `va`'s page.
    pub(crate) fn get(&self, va: u64) -> Option<T> {
        let (i, page) = Self::at(va);
        self.entries[i].filter(|&(tag, _)| tag == page).map(|(_, value)| value)
    }

    pub(crate) fn put(&mut self, va: u64, value: T) {
        let (i, page) = Self::at(va);
        self.entries[i] = Some((page, value));
    }

    /// Forgets every page; whether there was any.
    #[cfg(test)]
    pub(crate) fn clear(&mut self) -> bool {
        let any = self.entries.iter().any(Option::is_some);
        self.entries.fill(None);
        any
    }
}

/// Of a lean pass, one slot in this many is timed (resolve, write and its
/// parts): a clock read costs some 0.1 us under Wine and Rosetta (the
/// census arm's pass ran 0.7 us a slot slower than without it).
pub(crate) const LEAN_SAMPLE: u64 = 16;

/// Where alias address `at` (`bytes` long) lies in the section
/// `[start, end)`: its offset; `PastSection` when it runs past the end,
/// as [`victory_metal::pool::answer`] says; `None` when the section does
/// not hold `at` (another one may: ask the registry).
pub(crate) fn section_offset(start: u64, end: u64, at: u64, bytes: u64) -> Option<Result<u64, Fallback>> {
    if at < start || at >= end { return None; }
    let last = at.checked_add(bytes.max(1))?;
    Some(if last <= end { Ok(at - start) } else { Err(Fallback::PastSection) })
}

/// The lean pass's totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LeanTotals {
    /// Slots the lean answer was asked for, and of those answered without
    /// the registry or section lock (from the run's page and section).
    pub asked: u64,
    pub cached: u64,
    /// Runs: page refills (registry asked) and section refills (pool asked).
    pub page_fills: u64,
    pub section_fills: u64,
    /// Slots outside any alias page: asked the pass's own way (Direct, Guest, ...).
    pub slow: u64,
    /// Pages dropped as stale: the registry generation moved (one-page
    /// run), or the page's own range's provenance epoch did (page cache).
    pub generation_flushes: u64,
    /// Sampled slots ([`LEAN_SAMPLE`]) and their time: the answer used
    /// (lean when on, the pass's own in shadow), the write, and in shadow
    /// the lean answer computed beside it.
    pub sampled: u64,
    pub resolve_ns: u64,
    pub write_ns: u64,
    /// The write's parts: stamp and provisional head, the two range
    /// indexes (`guest_slots`, `gpu_slots`), the rest (side indexes, entry).
    pub write_head_ns: u64,
    pub write_ranges_ns: u64,
    pub write_rest_ns: u64,
    /// The same parts finer: `guest_slots`, then `gpu_slots` or the pool
    /// set (ranges = guest + gpu); the side indexes, then the entry and
    /// texture and depth bookkeeping (rest = side + entry).
    pub write_guest_ns: u64,
    pub write_gpu_ns: u64,
    pub write_side_ns: u64,
    pub write_entry_ns: u64,
    pub shadow_ns: u64,
    /// [`Index::Shadow`]: checks of the pool set against `gpu_slots` (each
    /// live section, or the sections a retirement takes), slots each
    /// answered, slots only `gpu_slots` named whose entry names the range
    /// (`index_missing`: the pool set would leave them, a fault), only
    /// `gpu_slots` whose entry no longer does (`index_stale`: harmless),
    /// only the pool set (`index_extra`); slots in the pool sets.
    pub index_checks: u64,
    pub index_old: u64,
    pub index_new: u64,
    pub index_missing: u64,
    pub index_stale: u64,
    pub index_extra: u64,
    pub index_marked: u64,
    /// The same for the remap re-encode's question (`guest_slots` against
    /// [`PoolRanges`]), at each boundary with remaps ([`Index::Shadow`]).
    pub guest_checks: u64,
    pub guest_old: u64,
    pub guest_new: u64,
    pub guest_missing: u64,
    pub guest_stale: u64,
    pub guest_extra: u64,
    /// `VICTORY_METAL_PURE_FORCE_RETIRE`: dry retirements of a live pool
    /// section (nothing freed), the slots nulled through the pool set and
    /// through `gpu_slots`, and the title or twin slots whose entry still
    /// named the section after both (a fault in a real retirement).
    pub forced: u64,
    pub forced_pool: u64,
    pub forced_gpu: u64,
    pub forced_left: u64,
    /// Written slots whose heap has number-indexed tables (`write_side`
    /// then writes three table words).
    pub tables_slots: u64,
    /// Shadow: answers compared, and those that differed by entry (GPU
    /// address, length, range), by stamp memory, by fallback class, and
    /// those whose title memory moved between the two answers.
    pub compared: u64,
    pub mismatch_entry: u64,
    pub mismatch_memory: u64,
    pub mismatch_class: u64,
    pub raced: u64,
    /// `pure_write` diagnostic counters.
    pub pure_fast_safe: u64,
    pub pure_fast_mismatch: u64,
    pub pure_was_pool: u64,
    pub pool_page_pushes: u64,
    pub pool_page_compacts: u64,
    pub pure_map_probes: u64,
    pub pure_live_fences: u64,
}

impl LeanTotals {
    pub(crate) fn add_fast_write(&mut self, fast: &FastWriteTotals) {
        self.pure_fast_safe += fast.pure_fast_safe;
        self.pure_fast_mismatch += fast.pure_fast_mismatch;
        self.pure_was_pool += fast.pure_was_pool;
        self.pool_page_pushes += fast.pool_page_pushes;
        self.pool_page_compacts += fast.pool_page_compacts;
        self.pure_map_probes += fast.pure_map_probes;
        self.pure_live_fences += fast.pure_live_fences;
    }

    pub(crate) fn add(&mut self, other: &Self) {
        let Self { asked, cached, page_fills, section_fills, slow, generation_flushes, sampled, resolve_ns, write_ns,
            write_head_ns, write_ranges_ns, write_rest_ns, write_guest_ns, write_gpu_ns, write_side_ns, write_entry_ns,
            shadow_ns, index_checks, index_old, index_new, index_missing, index_stale, index_extra, index_marked,
            guest_checks, guest_old, guest_new, guest_missing, guest_stale, guest_extra, forced, forced_pool, forced_gpu,
            forced_left, tables_slots, compared, mismatch_entry, mismatch_memory, mismatch_class, raced,
            pure_fast_safe, pure_fast_mismatch, pure_was_pool, pool_page_pushes, pool_page_compacts,
            pure_map_probes, pure_live_fences } = *other;
        self.guest_checks += guest_checks;
        self.guest_old += guest_old;
        self.guest_new += guest_new;
        self.guest_missing += guest_missing;
        self.guest_stale += guest_stale;
        self.guest_extra += guest_extra;
        self.forced += forced;
        self.forced_pool += forced_pool;
        self.forced_gpu += forced_gpu;
        self.forced_left += forced_left;
        self.tables_slots += tables_slots;
        self.generation_flushes += generation_flushes;
        self.write_guest_ns += write_guest_ns;
        self.write_gpu_ns += write_gpu_ns;
        self.write_side_ns += write_side_ns;
        self.write_entry_ns += write_entry_ns;
        self.index_checks += index_checks;
        self.index_old += index_old;
        self.index_new += index_new;
        self.index_missing += index_missing;
        self.index_stale += index_stale;
        self.index_extra += index_extra;
        // A level, not a count: the latest pass's.
        if index_marked != 0 { self.index_marked = index_marked; }
        self.asked += asked;
        self.cached += cached;
        self.page_fills += page_fills;
        self.section_fills += section_fills;
        self.slow += slow;
        self.sampled += sampled;
        self.resolve_ns += resolve_ns;
        self.write_ns += write_ns;
        self.write_head_ns += write_head_ns;
        self.write_ranges_ns += write_ranges_ns;
        self.write_rest_ns += write_rest_ns;
        self.shadow_ns += shadow_ns;
        self.compared += compared;
        self.mismatch_entry += mismatch_entry;
        self.mismatch_memory += mismatch_memory;
        self.mismatch_class += mismatch_class;
        self.raced += raced;
        self.pure_fast_safe += pure_fast_safe;
        self.pure_fast_mismatch += pure_fast_mismatch;
        self.pure_was_pool += pure_was_pool;
        self.pool_page_pushes += pool_page_pushes;
        self.pool_page_compacts += pool_page_compacts;
        self.pure_map_probes += pure_map_probes;
        self.pure_live_fences += pure_live_fences;
    }

    /// The per-present line's fields.
    pub(crate) fn fields(&self) -> String {
        let per = |ns: u64| if self.sampled == 0 { 0.0 } else { ns as f64 / self.sampled as f64 / 1000.0 };
        let base = format!(
            "asked={} cached={} runs={} section_fills={} slow={} sampled={} resolve_us_per_slot={:.3} \
             write_us_per_slot={:.3} write_head_us={:.3} write_ranges_us={:.3} write_rest_us={:.3} \
             shadow_us_per_slot={:.3} compared={} lean_mismatch_entry={} \
             lean_mismatch_memory={} lean_mismatch_class={} lean_raced={} generation_flushes={} \
             write_guest_us={:.3} write_gpu_us={:.3} write_side_us={:.3} write_entry_us={:.3} \
             index_checks={} index_old={} index_new={} index_missing={} index_stale={} index_extra={} index_marked={} \
             guest_checks={} guest_old={} guest_new={} guest_missing={} guest_stale={} guest_extra={} \
             forced={} forced_pool={} forced_gpu={} forced_left={} tables_slots={}",
            self.asked, self.cached, self.page_fills, self.section_fills, self.slow, self.sampled,
            per(self.resolve_ns), per(self.write_ns), per(self.write_head_ns), per(self.write_ranges_ns),
            per(self.write_rest_ns), per(self.shadow_ns), self.compared,
            self.mismatch_entry, self.mismatch_memory, self.mismatch_class, self.raced, self.generation_flushes,
            per(self.write_guest_ns), per(self.write_gpu_ns), per(self.write_side_ns), per(self.write_entry_ns),
            self.index_checks, self.index_old, self.index_new, self.index_missing, self.index_stale, self.index_extra,
            self.index_marked, self.guest_checks, self.guest_old, self.guest_new, self.guest_missing, self.guest_stale,
            self.guest_extra, self.forced, self.forced_pool, self.forced_gpu, self.forced_left, self.tables_slots,
        );
        format!(
            "{base} pure_fast_safe={} pure_fast_mismatch={} pure_was_pool={} pool_page_pushes={} \
             pool_page_compacts={} pure_map_probes={} pure_live_fences={}",
            self.pure_fast_safe, self.pure_fast_mismatch, self.pure_was_pool, self.pool_page_pushes,
            self.pool_page_compacts, self.pure_map_probes, self.pure_live_fences,
        )
    }
}

/// Totals since start, taken per present (`metal_pool::log_present`).
pub(crate) static LEAN_TOTALS: std::sync::Mutex<LeanTotals> = std::sync::Mutex::new(LeanTotals {
    asked: 0, cached: 0, page_fills: 0, section_fills: 0, slow: 0, generation_flushes: 0, sampled: 0, resolve_ns: 0,
    write_ns: 0, write_head_ns: 0, write_ranges_ns: 0, write_rest_ns: 0, write_guest_ns: 0, write_gpu_ns: 0,
    write_side_ns: 0, write_entry_ns: 0, shadow_ns: 0, index_checks: 0, index_old: 0, index_new: 0, index_missing: 0,
    index_stale: 0, index_extra: 0, index_marked: 0, guest_checks: 0, guest_old: 0, guest_new: 0, guest_missing: 0,
    guest_stale: 0, guest_extra: 0, forced: 0, forced_pool: 0, forced_gpu: 0, forced_left: 0, tables_slots: 0, compared: 0, mismatch_entry: 0, mismatch_memory: 0, mismatch_class: 0, raced: 0,
    pure_fast_safe: 0, pure_fast_mismatch: 0, pure_was_pool: 0, pool_page_pushes: 0, pool_page_compacts: 0,
    pure_map_probes: 0, pure_live_fences: 0,
});

/// This present's lean totals, reset.
pub(crate) fn take_lean() -> LeanTotals {
    std::mem::take(&mut *LEAN_TOTALS.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Acquire) {
        1 => Mode::Shadow,
        2 => Mode::Active,
        _ => Mode::Off,
    }
}

static AHEAD: AtomicBool = AtomicBool::new(false);

/// Whether `VICTORY_METAL_SLOT_WRITE_AHEAD` (`1`) is granted: only with the
/// pass active (which needs U2), since the
/// pass is what finds the slots written ahead holding; and whether a
/// request was refused.
pub(crate) fn ahead_for(requested: Option<&str>, pass: Mode) -> (bool, bool) {
    let asked = requested == Some("1");
    (asked && pass == Mode::Active, asked && pass != Mode::Active)
}

/// Settles W1 once, after the pass's mode ([`decide`]).
pub(crate) fn decide_ahead(pass: Mode) -> bool {
    let requested = std::env::var("VICTORY_METAL_SLOT_WRITE_AHEAD").ok();
    let (on, refused) = ahead_for(requested.as_deref(), pass);
    AHEAD.store(on, Ordering::Release);
    if on {
        tracing::info!("Metal: pool alias buffer slots are written when the title writes them (VICTORY_METAL_SLOT_WRITE_AHEAD=1)");
    } else if refused {
        tracing::warn!("Metal: VICTORY_METAL_SLOT_WRITE_AHEAD has no effect without the pure slot pass active; slots are written at submission");
    }
    on
}

/// Whether title slot writes are written ahead (W1): one load, all that
/// the title's descriptor writes pay with the switch unset.
pub(crate) fn ahead() -> bool {
    AHEAD.load(Ordering::Relaxed)
}

/// Slots written ahead per frame at most ([`FrameBudget`]): a heavy frame
/// has some 25,600 pool alias slots (`DECISION.md` §2.1); past this the
/// title's writes are left to the pass, counted as `budget`.
pub(crate) const AHEAD_PER_FRAME: u64 = 1 << 16;

/// Slots resolved and then written under one hold of the heaps lock at
/// most, so a long descriptor copy keeps the submit thread waiting for
/// one chunk only.
pub(crate) const AHEAD_CHUNK: u32 = 64;

/// What the slots written ahead may take of one frame.
pub(crate) struct FrameBudget {
    frame: AtomicU64,
    used: AtomicU64,
}

impl FrameBudget {
    pub(crate) const fn new() -> Self {
        Self { frame: AtomicU64::new(u64::MAX), used: AtomicU64::new(0) }
    }

    /// Takes up to `n` slots of frame `frame`'s `cap`: how many were
    /// granted. A new frame starts from zero (racing threads may let one
    /// frame overrun by a chunk each; the cap is a bound, not an account).
    pub(crate) fn take(&self, frame: u64, n: u64, cap: u64) -> u64 {
        if self.frame.swap(frame, Ordering::AcqRel) != frame {
            self.used.store(0, Ordering::Release);
        }
        let before = self.used.fetch_add(n, Ordering::AcqRel);
        n.min(cap.saturating_sub(before))
    }
}

/// Why a slot went to the general path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// Its heap has no Metal heap yet, or the destination is past it.
    NoHeap,
    /// No live record, a texture, a sampler, or a view that cannot be read.
    NotBuffer,
    /// A typed buffer view: a texture buffer view of its own.
    Typed,
    /// A buffer view of no bytes: the general path writes NULL.
    Empty,
    Direct,
    Guest,
    Remappable,
    Host,
    /// An alias of an anonymous section (not on a heap).
    NotInPool,
    PastSection,
    Retiring,
    /// The title memory registry changed while the slot resolved (or, W1,
    /// the title rewrote the slot before it was written).
    Moved,
    /// W1: the heaps lock was held; the pass writes the slot.
    Busy,
    /// W1: the frame's budget ([`AHEAD_PER_FRAME`]) was spent.
    Budget,
}

impl Fallback {
    pub(crate) const ALL: [Fallback; 14] = [
        Self::NoHeap, Self::NotBuffer, Self::Typed, Self::Empty, Self::Direct, Self::Guest,
        Self::Remappable, Self::Host, Self::NotInPool, Self::PastSection, Self::Retiring, Self::Moved,
        Self::Busy, Self::Budget,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::NoHeap => "no_heap",
            Self::NotBuffer => "not_buffer",
            Self::Typed => "typed",
            Self::Empty => "empty",
            Self::Direct => "direct",
            Self::Guest => "guest",
            Self::Remappable => "remappable",
            Self::Host => "host",
            Self::NotInPool => "not_in_pool",
            Self::PastSection => "past_section",
            Self::Retiring => "retiring",
            Self::Moved => "moved",
            Self::Busy => "busy",
            Self::Budget => "budget",
        }
    }

    #[cfg(windows)]
    pub(crate) fn from_alias(why: victory_metal::pool::AliasFallback) -> Self {
        use victory_metal::pool::AliasFallback;
        match why {
            AliasFallback::NotInPool => Self::NotInPool,
            AliasFallback::PastSection => Self::PastSection,
            AliasFallback::Retiring => Self::Retiring,
        }
    }
}

/// What the general path's buffer encoder (`metal_heap::entry`) made of a
/// view, given the pass's answer for its title range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoded {
    /// A buffer entry of the address answered.
    Buffer,
    /// NULL: a view of no bytes, or past its resource.
    Null,
    /// A typed buffer view (`Missing::Typed`), before any range is asked.
    Typed,
    /// The answer was refused (`Missing::Unmapped`).
    Unmapped,
    /// A texture, a sampler, a description that cannot be read.
    Other,
}

/// Whether the pass writes the slot: the title range it names if the
/// encoder made a buffer entry from the one range it asked about, else
/// why not (`refused`: the pass's reason, when it refused the range).
pub(crate) fn classify(encoded: Encoded, asked: Option<(u64, u64)>, refused: Option<Fallback>) -> Result<(u64, u64), Fallback> {
    match (encoded, asked) {
        (Encoded::Buffer, Some(range)) => Ok(range),
        (Encoded::Buffer | Encoded::Other, _) => Err(Fallback::NotBuffer),
        (Encoded::Null, _) => Err(Fallback::Empty),
        (Encoded::Typed, _) => Err(Fallback::Typed),
        (Encoded::Unmapped, _) => Err(refused.unwrap_or(Fallback::Host)),
    }
}

/// A slot the pass can write: its entry, and the title range it names
/// (its remap index range and freshness scope).
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pure {
    pub entry: DescriptorEntry,
    pub va: u64,
    pub bytes: u64,
}

/// The entry of `view` if it is a plain buffer view whose one title range
/// `gpu` answers (the pool buffer's GPU address of `[va, va+bytes)`), as
/// the general path's encoder makes it (`metal_heap::entry`); else why not.
/// Texture views of placed memory never reach `metal_heap::entry` in the
/// general path (`encode_slot_indexed`), so they are refused first.
#[cfg(all(test, windows))]
pub(crate) fn pure_entry(view: &View, gpu: impl FnMut(u64, u64) -> Result<u64, Fallback>) -> Result<Pure, Fallback> {
    pure_entry_named(view, super::metal_heap::view_buffer(view), gpu)
}

/// [`pure_entry`] with the buffer `view` names read before
/// ([`super::metal_heap::entry_named`]): the pass reads no resource.
#[cfg(windows)]
pub(crate) fn pure_entry_named(view: &View, named: Option<(u64, u64)>, mut gpu: impl FnMut(u64, u64) -> Result<u64, Fallback>) -> Result<Pure, Fallback> {
    if matches!(view, View::Placed(_, _, desc) if desc[1] != 1) {
        return Err(Fallback::NotBuffer);
    }
    let mut asked = None;
    let mut refused = None;
    let entry = super::metal_heap::entry_named(view, named, &mut |va, bytes| {
        asked = Some((va, bytes));
        gpu(va, bytes).unwrap_or_else(|why| {
            refused = Some(why);
            0
        })
    });
    use super::metal_heap::Missing;
    let encoded = match &entry {
        Ok(entry) if *entry == DescriptorEntry::NULL => Encoded::Null,
        Ok(_) => Encoded::Buffer,
        Err(Missing::Typed { .. }) => Encoded::Typed,
        Err(Missing::Unmapped) => Encoded::Unmapped,
        Err(_) => Encoded::Other,
    };
    let (va, bytes) = classify(encoded, asked, refused)?;
    Ok(Pure { entry: entry.map_err(|_| Fallback::NotBuffer)?, va, bytes })
}

/// Running totals of the pass, read per frame as differences.
pub(crate) struct Counts {
    /// Slots the pass wrote (active) or computed (shadow).
    slots: AtomicU64,
    /// Of those, entries that changed (active only).
    written: AtomicU64,
    /// Slots of the pass whose stamp held at a later boundary, and of
    /// those, the ones a `SlotScope::Range` stamp of the same title range
    /// (the general path's kind) would have refused: misses saved.
    hits: AtomicU64,
    saved: AtomicU64,
    /// Nanoseconds in the pass, decisions and writes.
    ns: AtomicU64,
    /// Shadow: entries the general path wrote differently, the title
    /// memory unchanged in between (an error), and changed (expected).
    mismatch: AtomicU64,
    mismatch_moved: AtomicU64,
    fallbacks: [AtomicU64; Fallback::ALL.len()],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub slots: u64,
    pub written: u64,
    pub hits: u64,
    pub saved: u64,
    pub ns: u64,
    pub mismatch: u64,
    pub mismatch_moved: u64,
    pub fallbacks: [u64; Fallback::ALL.len()],
}

impl Counts {
    pub(crate) const fn new() -> Self {
        Self {
            slots: AtomicU64::new(0),
            written: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            saved: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            mismatch: AtomicU64::new(0),
            mismatch_moved: AtomicU64::new(0),
            fallbacks: [const { AtomicU64::new(0) }; Fallback::ALL.len()],
        }
    }

    /// Adds one boundary's pass.
    pub(crate) fn add(&self, pass: &Totals) {
        let add = |counter: &AtomicU64, n: u64| if n != 0 { counter.fetch_add(n, Ordering::Relaxed); };
        add(&self.slots, pass.slots);
        add(&self.written, pass.written);
        add(&self.hits, pass.hits);
        add(&self.saved, pass.saved);
        add(&self.ns, pass.ns);
        add(&self.mismatch, pass.mismatch);
        add(&self.mismatch_moved, pass.mismatch_moved);
        for (counter, &n) in self.fallbacks.iter().zip(&pass.fallbacks) {
            add(counter, n);
        }
    }

    pub(crate) fn totals(&self) -> Totals {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        Totals {
            slots: load(&self.slots),
            written: load(&self.written),
            hits: load(&self.hits),
            saved: load(&self.saved),
            ns: load(&self.ns),
            mismatch: load(&self.mismatch),
            mismatch_moved: load(&self.mismatch_moved),
            fallbacks: self.fallbacks.each_ref().map(load),
        }
    }
}

impl Totals {
    pub(crate) const ZERO: Self = Self { slots: 0, written: 0, hits: 0, saved: 0, ns: 0, mismatch: 0, mismatch_moved: 0, fallbacks: [0; Fallback::ALL.len()] };

    pub(crate) fn fell_back(&mut self, why: Fallback) {
        self.fallbacks[why as usize] += 1;
    }

    /// What happened since `before`.
    pub(crate) fn since(self, before: Self) -> Self {
        Self {
            slots: self.slots.saturating_sub(before.slots),
            written: self.written.saturating_sub(before.written),
            hits: self.hits.saturating_sub(before.hits),
            saved: self.saved.saturating_sub(before.saved),
            ns: self.ns.saturating_sub(before.ns),
            mismatch: self.mismatch.saturating_sub(before.mismatch),
            mismatch_moved: self.mismatch_moved.saturating_sub(before.mismatch_moved),
            fallbacks: std::array::from_fn(|i| self.fallbacks[i].saturating_sub(before.fallbacks[i])),
        }
    }

    /// `reason:count,...` of the fallbacks that happened, `none` if none.
    pub(crate) fn fallback_summary(&self) -> String {
        fallback_summary(&self.fallbacks)
    }
}

fn fallback_summary(fallbacks: &[u64; Fallback::ALL.len()]) -> String {
    let parts: Vec<_> = Fallback::ALL.iter().zip(fallbacks)
        .filter(|&(_, &n)| n != 0)
        .map(|(why, n)| format!("{}:{n}", why.name()))
        .collect();
    if parts.is_empty() { "none".to_owned() } else { parts.join(",") }
}

pub(crate) static COUNTS: Counts = Counts::new();

/// Who owns a buffer slot's stamp next to the refresh-ahead helper
/// (`VICTORY_METAL_REFRESH_AHEAD=1`, `metal_refresh_ahead`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    /// The pure pass at the submit boundary: the helper neither checks nor
    /// publishes the slot.
    PurePass,
    /// The general path: the submit thread's boundary refresh, or the
    /// helper ahead of it.
    General,
}

/// The one choice by scope, for the helper (`MetalBackend::pure_owns`,
/// before its freshness check and again under the heaps lock): with the
/// pass active, a slot whose stamp is pool scope (`SlotStamp::is_pool`,
/// fresh or stale) or whose view the pass would answer from a pool buffer
/// (`pure_entry` with the pass's own range question) is the pass's. Every
/// other slot, a view whose answer is unknown before resolution included,
/// is the general path's. Mode off or shadow reads neither question: the
/// helper runs as on its own branch, and no pool-scope stamp exists.
///
/// The submit boundary makes the same split through the stamps
/// (`metal::boundary_slots`, `pure_pass`): a slot whose stamp holds is a
/// hit for its owner's scope, and a stale one goes to the pass if it
/// answers from a pool buffer, else to the general path. A slot changes
/// owner only there, under the heaps lock, after its stamp went stale.
///
/// W1 (`VICTORY_METAL_SLOT_WRITE_AHEAD=1`, [`ahead`]) writes for the pass:
/// only with the pass active, only slots whose view `pure_entry` answers
/// from a pool buffer (this rule's second question), each published with a
/// `SlotScope::Pool` stamp under the heaps lock. It moves a slot to the
/// pass after a title write made its stamp stale, under the same lock the
/// helper's second check holds; the helper then sees a pool stamp.
pub(crate) fn owner(mode: Mode, stamp_is_pool: impl FnOnce() -> bool, pool_alias_view: impl FnOnce() -> bool) -> Owner {
    if mode == Mode::Active && (stamp_is_pool() || pool_alias_view()) { Owner::PurePass } else { Owner::General }
}

/// W1's totals: what the title's threads wrote ahead, and what the pass
/// found of it at the next boundaries ([`Ledger`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AheadTotals {
    /// Slots written ahead (entry and stamp), and of those, entries that changed.
    pub written: u64,
    pub changed: u64,
    /// Slots written ahead that the pass found holding: validated, no work.
    pub valid: u64,
    /// Slots written ahead whose stamp failed when the pass met them with
    /// the same record: written again at submission.
    pub rewritten: u64,
    /// Slots written ahead that no boundary used as written: written ahead
    /// again, met with another record, or dropped from the ledger ([`LEDGER_CAP`]).
    pub unused: u64,
    /// Nanoseconds on the title's threads (resolving, waiting for nothing,
    /// writing), summed over threads.
    pub ns: u64,
    pub fallbacks: [u64; Fallback::ALL.len()],
}

impl AheadTotals {
    pub(crate) const ZERO: Self = Self { written: 0, changed: 0, valid: 0, rewritten: 0, unused: 0, ns: 0, fallbacks: [0; Fallback::ALL.len()] };

    pub(crate) fn fell_back(&mut self, why: Fallback, n: u64) {
        self.fallbacks[why as usize] += n;
    }

    pub(crate) fn since(self, before: Self) -> Self {
        Self {
            written: self.written.saturating_sub(before.written),
            changed: self.changed.saturating_sub(before.changed),
            valid: self.valid.saturating_sub(before.valid),
            rewritten: self.rewritten.saturating_sub(before.rewritten),
            unused: self.unused.saturating_sub(before.unused),
            ns: self.ns.saturating_sub(before.ns),
            fallbacks: std::array::from_fn(|i| self.fallbacks[i].saturating_sub(before.fallbacks[i])),
        }
    }

    pub(crate) fn fallback_summary(&self) -> String {
        fallback_summary(&self.fallbacks)
    }

    /// Adds what the pass found ([`Seen`]).
    pub(crate) fn saw(&mut self, seen: Seen) {
        match seen {
            Seen::Valid => self.valid += 1,
            Seen::Rewritten => self.rewritten += 1,
            Seen::Unused => self.unused += 1,
            Seen::Untracked | Seen::Pass => {}
        }
    }
}

pub(crate) struct AheadCounts {
    written: AtomicU64,
    changed: AtomicU64,
    valid: AtomicU64,
    rewritten: AtomicU64,
    unused: AtomicU64,
    ns: AtomicU64,
    fallbacks: [AtomicU64; Fallback::ALL.len()],
}

impl AheadCounts {
    pub(crate) const fn new() -> Self {
        Self {
            written: AtomicU64::new(0),
            changed: AtomicU64::new(0),
            valid: AtomicU64::new(0),
            rewritten: AtomicU64::new(0),
            unused: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            fallbacks: [const { AtomicU64::new(0) }; Fallback::ALL.len()],
        }
    }

    pub(crate) fn add(&self, ahead: &AheadTotals) {
        let add = |counter: &AtomicU64, n: u64| if n != 0 { counter.fetch_add(n, Ordering::Relaxed); };
        add(&self.written, ahead.written);
        add(&self.changed, ahead.changed);
        add(&self.valid, ahead.valid);
        add(&self.rewritten, ahead.rewritten);
        add(&self.unused, ahead.unused);
        add(&self.ns, ahead.ns);
        for (counter, &n) in self.fallbacks.iter().zip(&ahead.fallbacks) {
            add(counter, n);
        }
    }

    pub(crate) fn totals(&self) -> AheadTotals {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        AheadTotals {
            written: load(&self.written),
            changed: load(&self.changed),
            valid: load(&self.valid),
            rewritten: load(&self.rewritten),
            unused: load(&self.unused),
            ns: load(&self.ns),
            fallbacks: self.fallbacks.each_ref().map(load),
        }
    }
}

pub(crate) static AHEAD_COUNTS: AheadCounts = AheadCounts::new();

/// Slots the ledger follows at most: past this, written ahead, it forgets
/// them all (those not yet met are counted `unused`). Counting only.
pub(crate) const LEDGER_CAP: usize = 1 << 18;

/// What a slot's ledger entry said when the pass met it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    /// Not in the ledger, or another record.
    Untracked,
    /// Written by the pass, met before (U3's own counting applies).
    Pass,
    /// Written ahead with this record; holding (a hit) when met.
    Valid,
    /// Written ahead with this record; its stamp failed (a miss).
    Rewritten,
    /// Written ahead with another record: that write served nothing.
    Unused,
}

/// The slots the pass or the title's threads wrote, by title heap and
/// slot: the record written and `V` (U3's hit counting), and whether it
/// was written ahead and not yet met by the pass. Read and written under
/// the heaps lock only. Counting only: whether a slot holds is its stamp's
/// to say.
pub(crate) struct Ledger<V> {
    slots: HashMap<(usize, u32), ([u32; 2], V, bool)>,
}

impl<V> Default for Ledger<V> {
    fn default() -> Self {
        Self { slots: HashMap::new() }
    }
}

impl<V: Copy> Ledger<V> {
    /// The pass found `slot` holding with record `key`: what the ledger
    /// says, and U3's value if the pass wrote it. A slot written ahead is
    /// met once; later hits are the pass's to count.
    pub(crate) fn hit(&mut self, slot: (usize, u32), key: [u32; 2]) -> (Seen, Option<V>) {
        match self.slots.get_mut(&slot) {
            Some((was, _, ahead)) if *was == key && *ahead => {
                *ahead = false;
                (Seen::Valid, None)
            }
            Some((was, value, _)) if *was == key => (Seen::Pass, Some(*value)),
            _ => (Seen::Untracked, None),
        }
    }

    /// The pass found `slot` not holding (record `key`, if any) and resolves
    /// it again: the slot leaves the ledger.
    pub(crate) fn miss(&mut self, slot: (usize, u32), key: Option<[u32; 2]>) -> Seen {
        match self.slots.remove(&slot) {
            Some((was, _, true)) if Some(was) == key => Seen::Rewritten,
            Some((_, _, true)) => Seen::Unused,
            Some(_) => Seen::Pass,
            None => Seen::Untracked,
        }
    }

    /// The pass wrote `slot` with record `key`.
    pub(crate) fn wrote(&mut self, slot: (usize, u32), key: [u32; 2], value: V) {
        self.slots.insert(slot, (key, value, false));
    }

    /// A title thread wrote `slot` ahead with record `key`: how many slots
    /// written ahead earlier served nothing (the one replaced, or all those
    /// not yet met when the ledger is full and starts over).
    pub(crate) fn wrote_ahead(&mut self, slot: (usize, u32), key: [u32; 2], value: V) -> u64 {
        let mut unused = 0;
        if self.slots.len() >= LEDGER_CAP && !self.slots.contains_key(&slot) {
            unused = self.slots.values().filter(|&&(_, _, ahead)| ahead).count() as u64;
            self.slots.clear();
        }
        let replaced = self.slots.insert(slot, (key, value, true));
        unused + u64::from(replaced.is_some_and(|(_, _, ahead)| ahead))
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the ledger costs the pass per written slot (a miss and a
    /// write; the lean pass skips both): native, release, a heap's worth of
    /// slots in rings as `metal_lean_slots::lean_slot_update_cost` writes them.
    /// `cargo test --release -p victory-gpu --lib -- --ignored ledger_cost --nocapture`
    #[test]
    #[ignore]
    fn ledger_cost() {
        const SLOTS: u32 = 1_245_184;
        const PER_FRAME: u32 = 21_000;
        let mut ledger = Ledger::<(u64, u64, u64)>::default();
        let mut frame = |frame: u32| for i in 0..PER_FRAME {
            let slot = (0x1000, (frame * PER_FRAME + i) % SLOTS);
            let key = [slot.1, frame];
            std::hint::black_box(ledger.miss(slot, Some(key)));
            ledger.wrote(slot, key, (u64::from(i), 256, u64::from(frame)));
        };
        (0..SLOTS / PER_FRAME + 1).for_each(&mut frame);
        let start = std::time::Instant::now();
        (100..220).for_each(&mut frame);
        let ns = start.elapsed().as_nanos() as f64 / f64::from(120 * PER_FRAME);
        eprintln!("ledger: {ns:7.1} ns per written slot ({} slots held)", ledger.len());
    }

    #[test]
    fn index_is_full_by_default_and_needs_the_pass_active() {
        assert_eq!(index_for(None, Mode::Active), (Index::Full, false), "full by default");
        assert_eq!(index_for(Some("yes"), Mode::Active), (Index::Full, false));
        assert_eq!(index_for(Some("0"), Mode::Active), (Index::Full, false));
        assert!(Index::Full.gpu_pool() && Index::Full.guest_pool() && !Index::Full.both());
        assert!(Index::Shadow.both() && !Index::Shadow.gpu_pool() && !Index::Shadow.guest_pool());
        assert_eq!(index_for(Some("shadow"), Mode::Active), (Index::Shadow, false));
        for pass in [Mode::Off, Mode::Shadow] {
            assert_eq!(index_for(Some("1"), pass), (Index::Off, true), "{pass:?}");
            assert_eq!(index_for(None, pass), (Index::Off, false), "{pass:?}");
            assert_eq!(index_for(Some("shadow"), pass), (Index::Off, true), "{pass:?}");
        }
    }

    /// The guest index's cost per written slot against the pool ranges',
    /// on the ring of `metal_lean_slots::pure_index_update_cost` (512-byte
    /// constants, 21,000 slots a frame over a 1.25 M-slot heap). Native, release.
    /// `cargo test --release -p victory-gpu --lib -- --ignored pool_ranges_update_cost --nocapture`
    #[test]
    #[ignore]
    fn pool_ranges_update_cost() {
        use super::super::metal_lean_slots::SlotRanges;
        const SLOTS: u32 = 1_245_184;
        const PER_FRAME: u32 = 21_000;
        let record = |n: u32| {
            let va = 0x2_0000_0000 + u64::from(n % (1 << 22)) * 512;
            ((va, va + 512), [n % SLOTS, n])
        };
        let time = |update: &mut dyn FnMut(u32)| {
            for n in 0..(SLOTS / PER_FRAME + 1) * PER_FRAME { update(n); }
            let start = std::time::Instant::now();
            for n in 100 * PER_FRAME..220 * PER_FRAME { update(n); }
            start.elapsed().as_nanos() as f64 / f64::from(120 * PER_FRAME)
        };
        let mut lean = SlotRanges::default();
        let old = time(&mut |n| lean.update(n % SLOTS, Some(record(n))));
        let mut pool = PoolRanges::default();
        let new = time(&mut |n| pool.set(n % SLOTS, Some(record(n))));
        eprintln!("guest_slots (lean) {old:7.1} ns per slot, pool ranges {new:7.1} ns per slot");
    }

    /// Pool ranges answer as the interval index (`GuestSlots`) through
    /// random rewrites, short and long ranges, clears and repeats.
    #[test]
    fn pool_ranges_answer_as_guest_slots() {
        use super::super::metal_retire::GuestSlots;
        let (mut pool, mut base) = (PoolRanges::default(), GuestSlots::default());
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        for step in 0..40_000u32 {
            let slot = (next() % 2000) as u32;
            let lo = 0x2_0000_0000 + (next() % (8 << 20)) / 16 * 16;
            let len = match next() % 10 { 0 => 0, 1 => 1 << (17 + next() % 6), _ => 16 + next() % 4096 };
            let range = (next() % 13 != 0 && len != 0).then_some((lo, lo + len));
            pool.set(slot, range.map(|r| (r, [slot, step])));
            base.update(slot, range.map(|r| (r, [slot, step])));
            assert_eq!(pool.get(slot).map(|(lo, hi)| (lo, hi - lo)), base.range(slot), "GuestSlots::range is (start, length)");
            assert_eq!(pool.key(slot), base.key(slot));
            if step % 101 == 0 {
                let changes: Vec<_> = (0..1 + next() % 3).map(|_| {
                    let at = 0x2_0000_0000 + next() % (9 << 20);
                    (at, match next() % 4 { 0 => 1, 1 => 1 << 16, 2 => 300, _ => 4 << 20 })
                }).collect();
                let mut expect: Vec<u32> = base.affected(&changes).into_iter().map(|(slot, _)| slot).collect();
                expect.sort_unstable();
                expect.dedup();
                assert_eq!(pool.affected(&changes), expect, "step {step}: {changes:x?}");
            }
        }
    }

    #[test]
    fn a_forced_retirement_fires_from_its_frame_and_every_60() {
        assert_eq!(force_retire_setting(None), None);
        assert_eq!(force_retire_setting(Some("0")), None);
        assert_eq!(force_retire_setting(Some("x")), None);
        assert_eq!(force_retire_setting(Some(" 40 ")), Some(40));
        assert!(!force_retire_due(40, 0, 39));
        assert!(force_retire_due(40, 0, 40));
        assert!(!force_retire_due(40, 40, 99));
        assert!(force_retire_due(40, 40, 100));
    }

    #[test]
    fn slot_bits_hold_a_set() {
        let mut bits = SlotBits::default();
        for slot in [0, 63, 64, 1_245_183, 64] { bits.set(slot); }
        assert_eq!(bits.len(), 4);
        assert_eq!(bits.iter().collect::<Vec<_>>(), [0, 63, 64, 1_245_183]);
        bits.clear(63);
        bits.clear(63);
        bits.clear(5_000_000);
        assert!(!bits.contains(63) && bits.contains(64));
        assert_eq!(bits.len(), 3);
        assert_eq!(bits.iter().count(), 3);
    }

    #[test]
    fn the_page_cache_holds_a_page_until_cleared_or_displaced() {
        let mut cache = PageCache::<u32>::default();
        assert!(cache.get(0x1_0000).is_none());
        cache.put(0x1_0040, 7);
        assert_eq!(cache.get(0x1_ffff), Some(7), "the whole 64 KiB page");
        assert_eq!(cache.get(0x2_0000), None);
        // Another page in the same entry displaces it.
        let (i, _) = PageCache::<u32>::at(0x1_0000);
        let other = (1u64..).map(|p| p << 16).find(|&va| va != 0x1_0000 && PageCache::<u32>::at(va).0 == i).unwrap();
        cache.put(other, 9);
        assert_eq!((cache.get(0x1_0000), cache.get(other)), (None, Some(9)));
        assert!(cache.clear());
        assert!(!cache.clear(), "nothing left");
        assert_eq!(cache.get(other), None);
    }

    #[test]
    fn lean_needs_the_pass_active() {
        assert_eq!(lean_for(None, Mode::Active), (Lean::On, false), "on by default");
        assert_eq!(lean_for(Some("0"), Mode::Active), (Lean::On, false));
        assert_eq!(lean_for(Some("1"), Mode::Active), (Lean::On, false));
        assert_eq!(lean_for(Some("shadow"), Mode::Active), (Lean::Shadow, false));
        for pass in [Mode::Off, Mode::Shadow] {
            assert_eq!(lean_for(Some("1"), pass), (Lean::Off, true), "{pass:?}");
            assert_eq!(lean_for(Some("shadow"), pass), (Lean::Off, true), "{pass:?}");
            assert_eq!(lean_for(None, pass), (Lean::Off, false), "{pass:?}");
        }
    }

    #[test]
    fn a_section_offset_answers_as_the_pool_registry() {
        // pool::answer over one section [0x1000, 0x5000): find(at, len) holds
        // [at, at + max(len, 1)) inside it, else PastSection if `at` is in it.
        let (start, end) = (0x1000, 0x5000);
        assert_eq!(section_offset(start, end, 0x1000, 0x100), Some(Ok(0)));
        assert_eq!(section_offset(start, end, 0x4f00, 0x100), Some(Ok(0x3f00)));
        assert_eq!(section_offset(start, end, 0x4fff, 0), Some(Ok(0x3fff)));
        assert_eq!(section_offset(start, end, 0x4f00, 0x101), Some(Err(Fallback::PastSection)));
        assert_eq!(section_offset(start, end, u64::MAX - 1, 4), None);
        // Not in this section: the registry is asked again.
        assert_eq!(section_offset(start, end, 0xfff, 1), None);
        assert_eq!(section_offset(start, end, 0x5000, 1), None);
        let wrap = section_offset(0, u64::MAX, u64::MAX - 1, 4);
        assert_eq!(wrap, None, "an end past the address space is no answer");
    }

    #[test]
    fn lean_totals_add_and_print_per_sampled_slot() {
        let mut totals = LeanTotals::default();
        let one = LeanTotals { asked: 10, cached: 8, page_fills: 2, section_fills: 1, slow: 1, sampled: 2,
            resolve_ns: 600, write_ns: 1_000, write_head_ns: 200, write_ranges_ns: 600, write_rest_ns: 200,
            shadow_ns: 400, compared: 10, mismatch_entry: 0, mismatch_memory: 1, mismatch_class: 0, raced: 2,
            generation_flushes: 1, write_guest_ns: 400, write_gpu_ns: 200, write_side_ns: 100, write_entry_ns: 100,
            index_checks: 1, index_old: 5, index_new: 6, index_missing: 0, index_stale: 1, index_extra: 2, index_marked: 7,
            guest_checks: 1, guest_old: 3, guest_new: 3, guest_missing: 0, guest_stale: 0, guest_extra: 1, forced: 1,
            forced_pool: 4, forced_gpu: 1, forced_left: 0, tables_slots: 5,
            pure_fast_safe: 8, pure_fast_mismatch: 0, pure_was_pool: 9, pool_page_pushes: 4,
            pool_page_compacts: 1, pure_map_probes: 12, pure_live_fences: 7 };
        totals.add(&one);
        totals.add(&one);
        let expected_base = "asked=20 cached=16 runs=4 section_fills=2 slow=2 sampled=4 resolve_us_per_slot=0.300 \
             write_us_per_slot=0.500 write_head_us=0.100 write_ranges_us=0.300 write_rest_us=0.100 \
             shadow_us_per_slot=0.200 compared=20 lean_mismatch_entry=0 \
             lean_mismatch_memory=2 lean_mismatch_class=0 lean_raced=4 generation_flushes=2 \
             write_guest_us=0.200 write_gpu_us=0.100 write_side_us=0.050 write_entry_us=0.050 \
             index_checks=2 index_old=10 index_new=12 index_missing=0 index_stale=2 index_extra=4 index_marked=7 \
             guest_checks=2 guest_old=6 guest_new=6 guest_missing=0 guest_stale=0 guest_extra=2 \
             forced=2 forced_pool=8 forced_gpu=2 forced_left=0 tables_slots=10";
        assert_eq!(totals.fields(),
            format!("{expected_base} pure_fast_safe=16 pure_fast_mismatch=0 pure_was_pool=18 pool_page_pushes=8 \
             pool_page_compacts=2 pure_map_probes=24 pure_live_fences=14"));
        assert!(LeanTotals::default().fields().contains("resolve_us_per_slot=0.000"));
    }

    #[test]
    fn a_slot_has_exactly_one_owner_and_off_reads_nothing() {
        use std::cell::Cell;
        for mode in [Mode::Off, Mode::Shadow, Mode::Active] {
            for stamp_pool in [false, true] {
                for alias in [false, true] {
                    let (stamp_read, view_read) = (Cell::new(false), Cell::new(false));
                    let who = owner(mode, || { stamp_read.set(true); stamp_pool }, || { view_read.set(true); alias });
                    let pure = mode == Mode::Active && (stamp_pool || alias);
                    assert_eq!(who, if pure { Owner::PurePass } else { Owner::General }, "{mode:?} {stamp_pool} {alias}");
                    // Off and shadow: the helper's path is its own branch's.
                    if mode != Mode::Active { assert!(!stamp_read.get() && !view_read.get()); }
                    // A pool-scope stamp settles it before the view is resolved.
                    if mode == Mode::Active && stamp_pool { assert!(!view_read.get()); }
                }
            }
        }
    }

    #[test]
    fn the_switch_needs_u2_active() {
        assert_eq!(mode_for(None, true), (Mode::Active, false), "on by default");
        assert_eq!(mode_for(Some("0"), true), (Mode::Active, false));
        assert_eq!(mode_for(Some("1"), true), (Mode::Active, false));
        assert_eq!(mode_for(Some("shadow"), true), (Mode::Shadow, false));
        assert_eq!(mode_for(Some("1"), false), (Mode::Off, true), "refused without U2, and said so");
        assert_eq!(mode_for(Some("shadow"), false), (Mode::Off, true));
        assert_eq!(mode_for(None, false), (Mode::Off, false), "a default refused quietly");
        assert_eq!(mode(), Mode::Off, "nothing decided: off");
    }

    #[test]
    fn only_a_buffer_entry_of_the_range_asked_is_pure() {
        let range = (0x2_0000_1100, 256);
        assert_eq!(classify(Encoded::Buffer, Some(range), None), Ok(range));
        // A buffer entry that asked nothing is not the pass's answer.
        assert_eq!(classify(Encoded::Buffer, None, None), Err(Fallback::NotBuffer));
        assert_eq!(classify(Encoded::Other, None, None), Err(Fallback::NotBuffer));
        assert_eq!(classify(Encoded::Null, None, None), Err(Fallback::Empty));
        assert_eq!(classify(Encoded::Typed, None, None), Err(Fallback::Typed));
        // A refused range gives the pass's reason.
        for why in [Fallback::Direct, Fallback::Guest, Fallback::Remappable, Fallback::Host,
            Fallback::NotInPool, Fallback::PastSection, Fallback::Retiring, Fallback::Moved] {
            assert_eq!(classify(Encoded::Unmapped, Some(range), Some(why)), Err(why));
        }
    }

    #[test]
    fn write_ahead_needs_the_pass_active() {
        assert_eq!(ahead_for(None, Mode::Active), (false, false));
        assert_eq!(ahead_for(Some("0"), Mode::Active), (false, false));
        assert_eq!(ahead_for(Some("1"), Mode::Active), (true, false));
        assert_eq!(ahead_for(Some("1"), Mode::Shadow), (false, true), "shadow lets the general path write");
        assert_eq!(ahead_for(Some("1"), Mode::Off), (false, true));
        assert_eq!(ahead_for(None, Mode::Off), (false, false));
        assert!(!ahead(), "nothing decided: off");
    }

    #[test]
    fn the_budget_is_per_frame() {
        let budget = FrameBudget::new();
        assert_eq!(budget.take(7, 40, 100), 40);
        assert_eq!(budget.take(7, 40, 100), 40);
        assert_eq!(budget.take(7, 40, 100), 20, "the rest of the cap");
        assert_eq!(budget.take(7, 40, 100), 0);
        assert_eq!(budget.take(8, 40, 100), 40, "a new frame starts over");
    }

    #[test]
    fn the_ledger_counts_the_pass_as_before() {
        // With nothing written ahead, U3's counting: a hit of a slot the
        // pass wrote with the same record gives its value back.
        let mut ledger = Ledger::default();
        let (slot, key, other) = ((0x10, 3), [5, 1], [6, 1]);
        assert_eq!(ledger.hit(slot, key), (Seen::Untracked, None));
        ledger.wrote(slot, key, 'r');
        assert_eq!(ledger.hit(slot, key), (Seen::Pass, Some('r')));
        assert_eq!(ledger.hit(slot, key), (Seen::Pass, Some('r')));
        assert_eq!(ledger.hit(slot, other), (Seen::Untracked, None));
        assert_eq!(ledger.miss(slot, Some(other)), Seen::Pass);
        assert_eq!(ledger.len(), 0);
    }

    #[test]
    fn a_slot_written_ahead_is_met_once() {
        let mut ledger = Ledger::default();
        let (a, b, key, other) = ((0x10, 3), (0x10, 4), [5, 1], [6, 1]);
        let mut totals = AheadTotals::default();
        // Validated once, then the pass's own hit.
        assert_eq!(ledger.wrote_ahead(a, key, 'r'), 0);
        let (seen, value) = ledger.hit(a, key);
        totals.saw(seen);
        assert_eq!((seen, value), (Seen::Valid, None));
        assert_eq!(ledger.hit(a, key), (Seen::Pass, Some('r')));
        // Missed with the same record: written again at submission.
        ledger.wrote_ahead(b, key, 'r');
        let seen = ledger.miss(b, Some(key));
        totals.saw(seen);
        assert_eq!(seen, Seen::Rewritten);
        // Missed with another record, or written ahead again before any
        // boundary met it: the write served nothing.
        ledger.wrote_ahead(b, key, 'r');
        let seen = ledger.miss(b, Some(other));
        totals.saw(seen);
        assert_eq!(seen, Seen::Unused);
        ledger.wrote_ahead(b, key, 'r');
        totals.unused += ledger.wrote_ahead(b, other, 'r');
        assert_eq!((totals.valid, totals.rewritten, totals.unused), (1, 1, 2));
        // A slot the pass wrote and a title thread then wrote ahead.
        ledger.wrote(a, key, 'r');
        assert_eq!(ledger.wrote_ahead(a, other, 'r'), 0);
        assert_eq!(ledger.hit(a, other), (Seen::Valid, None));
    }

    #[test]
    fn a_full_ledger_starts_over() {
        let mut ledger = Ledger::default();
        for i in 0..LEDGER_CAP as u32 {
            ledger.slots.insert((1, i), ([i, 1], (), i % 2 == 0));
        }
        // Rewriting a slot it follows does not clear it.
        assert_eq!(ledger.wrote_ahead((1, 0), [0, 1], ()), 1);
        assert_eq!(ledger.len(), LEDGER_CAP);
        // A new slot clears it: the half written ahead and not met served nothing.
        assert_eq!(ledger.wrote_ahead((2, 0), [0, 1], ()), (LEDGER_CAP / 2) as u64);
        assert_eq!(ledger.len(), 1);
    }

    #[test]
    fn ahead_counts_per_frame() {
        let counts = AheadCounts::new();
        let mut ahead = AheadTotals { written: 4, changed: 3, ns: 5_000, ..AheadTotals::default() };
        ahead.fell_back(Fallback::Busy, 2);
        ahead.fell_back(Fallback::Typed, 1);
        counts.add(&ahead);
        let first = counts.totals();
        assert_eq!(first.fallback_summary(), "typed:1,busy:2");
        counts.add(&AheadTotals { valid: 3, rewritten: 1, unused: 1, ..AheadTotals::default() });
        let frame = counts.totals().since(first);
        assert_eq!((frame.written, frame.valid, frame.rewritten, frame.unused), (0, 3, 1, 1));
        assert_eq!(frame.fallback_summary(), "none");
        assert_eq!(AheadTotals::ZERO, AheadTotals::default());
    }

    #[test]
    fn counts_per_frame() {
        let counts = Counts::new();
        let mut pass = Totals { slots: 3, written: 2, ns: 900, ..Totals::default() };
        pass.fell_back(Fallback::Typed);
        pass.fell_back(Fallback::Typed);
        pass.fell_back(Fallback::Direct);
        counts.add(&pass);
        let first = counts.totals();
        assert_eq!(first.fallback_summary(), "typed:2,direct:1");
        counts.add(&Totals { slots: 1, mismatch: 1, hits: 5, saved: 2, ..Totals::default() });
        let frame = counts.totals().since(first);
        assert_eq!((frame.slots, frame.written, frame.mismatch, frame.hits, frame.saved), (1, 0, 1, 5, 2));
        assert_eq!(frame.fallback_summary(), "none");
        assert_eq!(Totals::ZERO, Totals::default());
    }


    #[test]
    fn fast_write_counts_accumulate_into_atomics_and_lean_totals() {
        let counts = FastWriteCounts::new();
        let delta = FastWriteTotals {
            pure_fast_safe: 100,
            pure_fast_mismatch: 1,
            pure_was_pool: 102,
            pool_page_pushes: 80,
            pool_page_compacts: 2,
            pure_map_probes: 300,
            pure_live_fences: 95,
            pool_page_memo_hits: 0,
        };
        counts.add(&delta);
        counts.add(&delta);
        let t = counts.totals();
        assert_eq!(t.pure_fast_safe, 200);
        assert_eq!(t.pure_fast_mismatch, 2);
        assert_eq!(t.pure_was_pool, 204);
        assert_eq!(t.pool_page_pushes, 160);
        assert_eq!(t.pool_page_compacts, 4);
        assert_eq!(t.pure_map_probes, 600);
        assert_eq!(t.pure_live_fences, 190);
        let mut lean = LeanTotals::default();
        lean.add_fast_write(&t);
        assert_eq!(
            (lean.pure_fast_safe, lean.pure_fast_mismatch, lean.pure_was_pool,
             lean.pool_page_pushes, lean.pool_page_compacts, lean.pure_map_probes, lean.pure_live_fences),
            (200, 2, 204, 160, 4, 600, 190),
        );
    }

    #[test]
    fn pool_ranges_fast_matches_guest_slots_and_amortizes_compactions() {
        use super::super::metal_retire::GuestSlots;
        let (mut fast, mut base) = (PoolRanges::default(), GuestSlots::default());
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        for step in 0..30_000u32 {
            let slot = (next() % 1500) as u32;
            let lo = 0x2_0000_0000 + (next() % (8 << 20)) / 16 * 16;
            let len = match next() % 10 { 0 => 0, 1 => 1 << (17 + next() % 5), _ => 16 + next() % 4096 };
            let range = (next() % 13 != 0 && len != 0).then_some((lo, lo + len));
            let key = [slot, step];
            if let Some((rlo, rhi)) = range && fast.get(slot).is_some() {
                fast.set_pool_fast(slot, rlo, rhi, key);
            } else {
                fast.set_counted(slot, range.map(|r| (r, key)), step % 2 == 0);
            }
            base.update(slot, range.map(|r| (r, key)));
            assert_eq!(fast.get(slot).map(|(lo, hi)| (lo, hi - lo)), base.range(slot));
            assert_eq!(fast.key(slot), base.key(slot));
            if step % 151 == 0 {
                let changes: Vec<_> = (0..1 + next() % 3).map(|_| {
                    let at = 0x2_0000_0000 + next() % (9 << 20);
                    (at, match next() % 4 { 0 => 1, 1 => 1 << 16, 2 => 300, _ => 4 << 20 })
                }).collect();
                let mut expect: Vec<u32> = base.affected(&changes).into_iter().map(|(s, _)| s).collect();
                expect.sort_unstable();
                expect.dedup();
                assert_eq!(fast.affected(&changes), expect, "step {step}");
            }
        }

        // Pathological 63-live / 127-live page compaction thrashing: with `live - 1`
        // permanent slots and 2 alternating churn slots on `page_a`, every push hits
        // `len == 64` (or `128`), drops the 1 stale churn slot back to `63` (or `127`),
        // and compacts again on the very next push. Amortized `next_compact` avoids it.
        for live in [63u32, 127u32] {
            let (mut legacy, mut amortized) = (PoolRanges::default(), PoolRanges::default());
            let page_a = 0x3_0000_0000u64;
            let page_b = page_a + POOL_RANGE_PAGE;
            for s in 0..(live - 1) {
                let r = (page_a + u64::from(s) * 256, page_a + u64::from(s) * 256 + 256);
                legacy.set_counted(s, Some((r, [s, 1])), false);
                amortized.set_counted(s, Some((r, [s, 1])), true);
            }
            let (churn_a, churn_b) = (live - 1, live);
            legacy.set_counted(churn_a, Some(((page_a, page_a + 256), [churn_a, 1])), false);
            amortized.set_counted(churn_a, Some(((page_a, page_a + 256), [churn_a, 1])), true);
            legacy.set_counted(churn_b, Some(((page_b, page_b + 256), [churn_b, 1])), false);
            amortized.set_counted(churn_b, Some(((page_b, page_b + 256), [churn_b, 1])), true);
            let (mut legacy_compacts, mut amort_compacts) = (0u64, 0u64);
            for i in 0..200u32 {
                let (leaving, entering) = if i % 2 == 0 { (churn_a, churn_b) } else { (churn_b, churn_a) };
                legacy.set_counted(leaving, Some(((page_b, page_b + 256), [leaving, i + 2])), false);
                amortized.set_pool_fast(leaving, page_b, page_b + 256, [leaving, i + 2]);
                let out_l = legacy.set_counted(entering, Some(((page_a, page_a + 256), [entering, i + 1000])), false);
                let out_a = amortized.set_pool_fast(entering, page_a, page_a + 256, [entering, i + 1000]);
                legacy_compacts += u64::from(out_l.compacted);
                amort_compacts += u64::from(out_a.compacted);
            }
            assert!(legacy_compacts >= 190, "expected power-of-two thrashing for live={live}, got {legacy_compacts}");
            assert!(amort_compacts <= 4, "expected amortized compactions for live={live}, got {amort_compacts}");
            assert_eq!(legacy.affected(&[(page_a, POOL_RANGE_PAGE)]), amortized.affected(&[(page_a, POOL_RANGE_PAGE)]));
            assert_eq!(legacy.affected(&[(page_b, POOL_RANGE_PAGE)]), amortized.affected(&[(page_b, POOL_RANGE_PAGE)]));
        }
    }

    #[test]
    fn view_tables_set_if_changed_and_get_min_lod_raw() {
        use super::super::metal_memory::{ViewTables, Words};
        let count = 16;
        let words = Words::owned(ViewTables::bytes(count) / 4);
        let mut tables = ViewTables::new(words, count);
        assert_eq!(tables.get_min_lod_raw(3), 0);
        assert_eq!(tables.get_min_lod_raw(99), 0, "out-of-range slot reads 0");
        tables.set_min_lod(3, 1.5);
        assert_ne!(tables.get_min_lod_raw(3), 0);
        tables.set_min_lod(3, 0.0);
        assert_eq!(tables.get_min_lod_raw(3), 0);

        tables.set_if_changed(3, 0x2_0000_1000, 64);
        assert_eq!(tables.get(3), (0x2_0000_1000, 64));
        // Same stride, new address.
        tables.set_if_changed(3, 0x2_0000_2000, 64);
        assert_eq!(tables.get(3), (0x2_0000_2000, 64));
        // Same address, new stride.
        tables.set_if_changed(3, 0x2_0000_2000, 128);
        assert_eq!(tables.get(3), (0x2_0000_2000, 128));
        // Identical write stays intact and min_lod remains 0.
        tables.set_if_changed(3, 0x2_0000_2000, 128);
        assert_eq!(tables.get(3), (0x2_0000_2000, 128));
        assert_eq!(tables.get_min_lod_raw(3), 0);
    }

    /// Portable heap state mirroring `MetalHeap`'s side tables, `ViewTables`,
    /// entries, and `SlotStamp`s to verify `PURE_WRITE_FAST` (`Off` | `Shadow` | `On`),
    /// `0 -> 1 -> 0` transitions, `texture -> pool` clearing, pool retirement,
    /// invariant-mismatch detection, and `!same_epoch` stamp invalidation.
    struct SimHeap {
        entries: Vec<(u64, u64)>, // (gpu_va, texture_view_id)
        provisional: super::super::metal_provisional::ProvisionalSlots,
        evicted_slots: super::super::metal_submit_plan::RetrySlots,
        texture_retries: super::super::metal_texture_heap::TextureRetries,
        aliases: super::super::metal_alias_slots::AliasSlots,
        depth_views: std::collections::BTreeMap<u32, u64>,
        writeback_views: std::collections::BTreeMap<u32, u64>,
        texture_keys: super::super::metal_tex_evict::SlotKeys,
        guest_slots: super::super::metal_retire::GuestSlots,
        gpu_slots: super::super::metal_retire::GuestSlots,
        pool_marked: SlotBits,
        pool_ranges: PoolRanges,
        tables: super::super::metal_memory::ViewTables,
        stamps: Vec<crate::descriptor::SlotStamp>,
    }

    impl SimHeap {
        fn new(count: u32) -> Self {
            use super::super::metal_memory::{ViewTables, Words};
            let words = Words::owned(ViewTables::bytes(count) / 4);
            Self {
                entries: vec![(0, 0); count as usize],
                provisional: Default::default(),
                evicted_slots: Default::default(),
                texture_retries: Default::default(),
                aliases: Default::default(),
                depth_views: Default::default(),
                writeback_views: Default::default(),
                texture_keys: Default::default(),
                guest_slots: super::super::metal_retire::GuestSlots::new(),
                gpu_slots: super::super::metal_retire::GuestSlots::new(),
                pool_marked: Default::default(),
                pool_ranges: Default::default(),
                tables: ViewTables::new(words, count),
                stamps: (0..count).map(|_| crate::descriptor::SlotStamp::default()).collect(),
            }
        }

        fn check_invariants(&self, slot: u32, slot_index: Index) -> Option<&'static str> {
            let (old_gpu, old_tex) = self.entries[slot as usize];
            if self.provisional.contains(slot) { return Some("provisional"); }
            if self.evicted_slots.contains(slot) { return Some("evicted_slots"); }
            if self.texture_retries.contains(slot) { return Some("texture_retries"); }
            if self.aliases.contains_slot(slot) { return Some("aliases"); }
            if self.depth_views.contains_key(&slot) { return Some("depth_views"); }
            if self.writeback_views.contains_key(&slot) { return Some("writeback_views"); }
            if old_gpu == 0 && old_tex != 0 { return Some("texture_id"); }
            if self.texture_keys.get(slot).is_some() { return Some("texture_keys"); }
            if self.tables.get_min_lod_raw(slot) != 0 { return Some("min_lod"); }
            if self.guest_slots.key(slot).is_some() { return Some("guest_slots"); }
            if slot_index.gpu_pool() && self.gpu_slots.key(slot).is_some() { return Some("gpu_slots"); }
            if slot_index.gpu_pool() && !self.pool_marked.contains(slot) { return Some("pool_marked"); }
            None
        }

        /// Mirrors `MetalBackend::pure_write` under `Index::Full`.
        #[allow(clippy::too_many_arguments)]
        fn pure_write(
            &mut self,
            slot: u32,
            key: [u32; 2],
            va: u64,
            bytes: u64,
            gpu_va: u64,
            stride: u32,
            sampled: Option<u64>,
            counts: &mut FastWriteTotals,
        ) -> bool {
            self.pure_write_memo(slot, key, va, bytes, gpu_va, stride, sampled, counts, false)
        }

        /// As [`Self::pure_write`]; `memo`: the fast path's page push takes
        /// the page memo (`VICTORY_METAL_PURE_BATCH_WRITE=1`).
        #[allow(clippy::too_many_arguments)]
        fn pure_write_memo(
            &mut self,
            slot: u32,
            key: [u32; 2],
            va: u64,
            bytes: u64,
            gpu_va: u64,
            stride: u32,
            sampled: Option<u64>,
            counts: &mut FastWriteTotals,
            memo: bool,
        ) -> bool {
            let slot_index = Index::Full;
            let pure_before = slot_index.guest_pool() && self.pool_ranges.get(slot).is_some();
            let fast_eligible = pure_before && sampled.is_none() && self.pool_marked.contains(slot);
            if fast_eligible {
                counts.pure_was_pool += 1;
                counts.pure_fast_safe += 1;
                if self.stamps[slot as usize].is_published() {
                    self.stamps[slot as usize].invalidate();
                }
                let out = self.pool_ranges.set_pool_fast_memo(slot, va, va + bytes, key, memo);
                if out.pushed { counts.pool_page_pushes += 1; }
                if out.compacted { counts.pool_page_compacts += 1; }
                if out.memo_hit { counts.pool_page_memo_hits += 1; }
                self.tables.set_if_changed(slot, va, stride);
                let old = self.entries[slot as usize];
                let entry = (gpu_va, 0);
                if old != entry {
                    if old != (0, 0) { counts.pure_live_fences += 1; }
                    self.entries[slot as usize] = entry;
                }
                return true;
            }
            counts.pure_map_probes += u64::from(!self.provisional.is_empty())
                + u64::from(!self.evicted_slots.is_empty())
                + u64::from(!self.texture_retries.is_empty())
                + u64::from(!self.aliases.is_empty())
                + u64::from(!self.depth_views.is_empty())
                + u64::from(!self.writeback_views.is_empty());
            if pure_before { counts.pure_was_pool += 1; }
            self.stamps[slot as usize].invalidate();
            self.provisional.update(slot, None);
            if !pure_before && self.guest_slots.key(slot).is_some() { self.guest_slots.update(slot, None); }
            let record = Some(((va, va + bytes), key));
            let out = self.pool_ranges.set_counted(slot, record, false);
            if out.pushed { counts.pool_page_pushes += 1; }
            if out.compacted { counts.pool_page_compacts += 1; }
            if !pure_before && self.gpu_slots.key(slot).is_some() { self.gpu_slots.update(slot, None); }
            self.pool_marked.set(slot);
            if !self.evicted_slots.is_empty() { self.evicted_slots.remove(&slot); }
            self.texture_retries.clear(slot);
            self.tables.set(slot, va, stride);
            self.tables.set_min_lod(slot, 0.0);
            self.aliases.record(slot, Some(key), sampled);
            let old = self.entries[slot as usize];
            let was_tex = old.0 == 0 && old.1 != 0;
            self.texture_keys.rewrite(slot, Some(key), was_tex, false);
            let entry = (gpu_va, 0);
            if old != entry {
                if old != (0, 0) { counts.pure_live_fences += 1; }
                self.entries[slot as usize] = entry;
            }
            self.depth_views.remove(&slot);
            self.writeback_views.remove(&slot);
            false
        }

        /// Mirrors `retire_title_backing` / `forced_retire` / `end_pins_locked` (`pool_ranges` preserved for remap).
        fn retire_pool_slot(&mut self, slot: u32) {
            self.entries[slot as usize] = (0, 0);
            self.stamps[slot as usize].invalidate();
            self.gpu_slots.update(slot, None);
            self.evicted_slots.remove(&slot);
            self.pool_marked.clear(slot);
        }
    }

    #[test]
    fn pure_write_fast_texture_to_pool() {
        use super::super::metal_texture_heap::RetryClock;
        let mut heap = SimHeap::new(32);
        let slot = 5u32;
        let other = 6u32;
        // Populate unrelated slot `other` so side maps stay non-empty (as in 3D).
        heap.provisional.update(other, Some(([other, 1], 1)));
        heap.aliases.record(other, Some([other, 1]), Some(0x9_0000_0000));
        heap.depth_views.insert(other, 77);
        heap.writeback_views.insert(other, 88);

        // Slot 5 starts as a dirty texture with every side-table populated + non-zero min_lod.
        heap.entries[slot as usize] = (0, 0xCAFE);
        heap.provisional.update(slot, Some(([slot, 1], 1)));
        heap.evicted_slots.insert(slot, [slot, 1]);
        heap.texture_retries.queue(slot, [slot, 1], RetryClock { frame: 1, generation: 1, breaker: false });
        heap.aliases.record(slot, Some([slot, 1]), Some(0x8_0000_0000));
        heap.depth_views.insert(slot, 11);
        heap.writeback_views.insert(slot, 22);
        heap.texture_keys.record(slot, Some([slot, 1]), true);
        heap.guest_slots.update(slot, Some(((0x1_0000, 0x1_0100), [slot, 1])));
        heap.gpu_slots.update(slot, Some(((0x4_0000, 0x4_0001), [slot, 1])));
        heap.tables.set_min_lod(slot, 2.0);
        assert_ne!(heap.tables.get_min_lod_raw(slot), 0);

        // 1. Texture -> pool: `pure_before == false`, so slow path clears everything.
        let mut counts = FastWriteTotals::default();
        let fast = heap.pure_write(slot, [slot, 2], 0x2_0000_0000, 256, 0x10_0000, 16, None, &mut counts);
        assert!(!fast);
        assert_eq!((counts.pure_was_pool, counts.pure_fast_safe, counts.pure_fast_mismatch), (0, 0, 0));
        assert_eq!(heap.tables.get_min_lod_raw(slot), 0);
        assert_eq!(heap.check_invariants(slot, Index::Full), None, "slow path restored all invariants");

        // Pool rewrite uses the fast path and skips side-map probes.
        counts = FastWriteTotals::default();
        assert!(heap.pure_write(slot, [slot, 5], 0x2_0003_0000, 256, 0x10_3000, 16, None, &mut counts));
        assert_eq!((counts.pure_was_pool, counts.pure_fast_safe, counts.pure_fast_mismatch), (1, 1, 0));
        assert_eq!(counts.pure_map_probes, 0, "fast path skips all side-map probes");
        assert_eq!(counts.pool_page_pushes, 1);
        assert_eq!(counts.pure_live_fences, 1);
        assert_eq!(heap.tables.get(slot), (0x2_0003_0000, 16));
        assert_eq!(heap.tables.get_min_lod_raw(slot), 0);
        assert_eq!(heap.pool_ranges.get(slot), Some((0x2_0003_0000, 0x2_0003_0100)));
        assert_eq!(heap.pool_ranges.key(slot), Some([slot, 5]));
        assert_eq!(heap.check_invariants(slot, Index::Full), None);


    }

    #[test]
    fn pure_write_fast_pool_retirement_preserves_pool_ranges_and_rearms_pool_marked() {
        let mut heap = SimHeap::new(16);
        let slot = 4u32;
        let mut counts = FastWriteTotals::default();
        // Establish slot as pool-owned.
        heap.pure_write(slot, [slot, 1], 0x2_0000_0000, 256, 0x10_0000, 0, None, &mut counts);
        assert!(heap.pool_marked.contains(slot));
        assert!(heap.pool_ranges.get(slot).is_some());

        // Pool section retires: clears `pool_marked`, preserves `pool_ranges` so remap `affected` still finds it.
        heap.retire_pool_slot(slot);
        assert!(!heap.pool_marked.contains(slot));
        assert_eq!(heap.pool_ranges.affected(&[(0x2_0000_0000, 256)]), vec![slot]);

        // Next write sees `!pool_marked.contains(slot)` (`fast_eligible == false`), runs slow path, re-sets `pool_marked`.
        counts = FastWriteTotals::default();
        let fast = heap.pure_write(slot, [slot, 2], 0x2_0001_0000, 256, 0x20_0000, 0, None, &mut counts);
        assert!(!fast, "post-retire write must run slow path to re-mark pool_marked");
        assert!(heap.pool_marked.contains(slot));
        assert_eq!(heap.pool_ranges.get(slot), Some((0x2_0001_0000, 0x2_0001_0100)));

        // Subsequent pool -> pool write is fast-eligible again with 0 mismatches.
        counts = FastWriteTotals::default();
        assert!(heap.pure_write(slot, [slot, 4], 0x2_0003_0000, 256, 0x20_2000, 0, None, &mut counts));
        assert_eq!(counts.pure_fast_safe, 1);
        assert!(heap.pool_marked.contains(slot));
    }

    #[test]
    fn pure_write_fast_same_epoch_and_moved_epoch_stamp_invalidation() {
        use crate::descriptor::{SlotMemory, SlotScope, test_constant_record};
        let mut heap = SimHeap::new(8);
        let slot = 2u32;
        let va1 = 0x7_6100_0000u64;
        let va2 = 0x7_6200_0000u64;
        let va3 = 0x7_6300_0000u64;
        let key1 = test_constant_record(va1, 256);
        let key2 = test_constant_record(va2, 256);
        let key3 = test_constant_record(va3, 256);
        let mut counts = FastWriteTotals::default();

        // Seed pool_ranges on slot 2.
        heap.pure_write(slot, key1, va1, 256, 0x10_0000, 0, None, &mut counts);
        assert!(!heap.stamps[slot as usize].is_published());

        // Case 1: `same_epoch == true` — inline publish holds immediately.
        let fast = heap.pure_write(slot, key2, va2, 256, 0x10_1000, 0, None, &mut counts);
        assert!(fast);
        let mem2 = SlotMemory::for_pool_range(va2, 256);
        heap.stamps[slot as usize].publish_scoped(key2, 1, None, SlotScope::Pool(va2, 256, mem2));
        let inline_published = vec![slot];
        let (pass_epoch, epoch) = (10u64, 10u64);
        if pass_epoch != epoch {
            for s in &inline_published { heap.stamps[*s as usize].invalidate(); }
        }
        assert!(heap.stamps[slot as usize].is_published());
        assert!(heap.stamps[slot as usize].is_pool());
        assert!(heap.stamps[slot as usize].holds_scoped(key2, || epoch));

        // Case 2: rewrite while previously published (`invalidate_if_published` clears old stamp before entry write),
        // then `pass_epoch != epoch` (`!same_epoch`) in `finish_pure` invalidates inline-published stamps.
        let fast = heap.pure_write(slot, key3, va3, 256, 0x10_2000, 0, None, &mut counts);
        assert!(fast);
        assert!(!heap.stamps[slot as usize].is_published(), "published old stamp invalidated before new publish");
        let mem3 = SlotMemory::for_pool_range(va3, 256);
        heap.stamps[slot as usize].publish_scoped(key3, 1, None, SlotScope::Pool(va3, 256, mem3));
        assert!(heap.stamps[slot as usize].is_published());
        let inline_published = vec![slot];
        let (pass_epoch, epoch) = (10u64, 11u64);
        if pass_epoch != epoch {
            for s in &inline_published { heap.stamps[*s as usize].invalidate(); }
        }
        assert!(!heap.stamps[slot as usize].is_published(), "!same_epoch must invalidate inline-published stamp");
        assert!(!heap.stamps[slot as usize].holds_scoped(key3, || epoch));
    }

    #[test]
    fn the_batch_write_switch_is_on_unless_turned_off() {
        assert!(batch_write_for(None), "on by default");
        assert!(batch_write_for(Some("1")));
        for off in ["0", " 0", "off", "false"] {
            assert!(!batch_write_for(Some(off)), "{off:?}");
        }
    }

    /// The page memo changes no state: two indexes fed the same random
    /// writes, one with the memo and one without, hold exactly the same
    /// ranges, keys, page lists (order included) and compaction thresholds,
    /// report the same pushes and compactions, and answer every remap
    /// question alike. Writes come as a title's do: slots of a constant
    /// ring in runs (consecutive pushes to one 64 KiB page), page crossings,
    /// long ranges, clears by another writer (`write_slot`, retirement),
    /// in-place key rewrites (`replace_key`) and the legacy compaction.
    #[test]
    fn pool_ranges_page_memo_is_bit_identical() {
        let (mut plain, mut memo) = (PoolRanges::default(), PoolRanges::default());
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        let base = 0x2_0000_0000u64;
        let ring = 8u64 << 20;
        let mut cursor = 0u64;
        let (mut memo_hits, mut pushes) = (0u64, 0u64);
        for step in 0..60_000u32 {
            let slot = match next() % 4 {
                // A run: the slot after the last one (draw tables are contiguous).
                0 | 1 => step % 3000,
                _ => (next() % 3000) as u32,
            };
            let bytes = match next() % 16 { 0 => 1 << (17 + next() % 4), 1 => 16, _ => 256 * (1 + next() % 4) };
            cursor = (cursor + bytes) % ring;
            let (lo, hi) = (base + cursor, base + cursor + bytes);
            let key = [slot, step];
            let (a, b) = match next() % 20 {
                // Another writer takes the slot (or a retirement clears it).
                0 => (plain.set_counted(slot, None, false), memo.set_counted(slot, None, false)),
                // The general path's legacy compaction.
                1 => (plain.set_counted(slot, Some(((lo, hi), key)), false), memo.set_counted(slot, Some(((lo, hi), key)), false)),
                // A pending write naming the same range under a new record.
                2 => {
                    let kept = plain.get(slot);
                    let k = kept.map(|r| (plain.replace_key(slot, r, key), memo.replace_key(slot, r, key)));
                    if let Some((p, m)) = k { assert_eq!(p, m, "step {step}"); }
                    (PoolSetOutcome::default(), PoolSetOutcome::default())
                }
                _ if plain.get(slot).is_some() => {
                    (plain.set_pool_fast_memo(slot, lo, hi, key, false), memo.set_pool_fast_memo(slot, lo, hi, key, true))
                }
                _ => (plain.set_counted(slot, Some(((lo, hi), key)), true), memo.set_counted(slot, Some(((lo, hi), key)), true)),
            };
            assert_eq!((a.pushed, a.compacted), (b.pushed, b.compacted), "step {step}");
            assert!(!a.memo_hit, "no memo asked, none taken (step {step})");
            assert!(!b.memo_hit || b.pushed, "a memo hit is a push (step {step})");
            memo_hits += u64::from(b.memo_hit);
            pushes += u64::from(b.pushed);
            assert_eq!(plain.get(slot), memo.get(slot), "step {step}");
            assert_eq!(plain.key(slot), memo.key(slot), "step {step}");
            if step % 97 == 0 {
                let changes: Vec<_> = (0..1 + next() % 3).map(|_| {
                    (base + next() % (ring + (1 << 20)), match next() % 4 { 0 => 1, 1 => 1 << 16, 2 => 300, _ => 4 << 20 })
                }).collect();
                assert_eq!(plain.affected(&changes), memo.affected(&changes), "step {step}");
            }
            if step % 1009 == 0 {
                assert_eq!(plain.snapshot(), memo.snapshot(), "step {step}");
            }
        }
        assert_eq!(plain.snapshot(), memo.snapshot());
        assert_eq!(plain.affected(&[(base, ring + (1 << 20))]), memo.affected(&[(base, ring + (1 << 20))]));
        assert!(memo_hits > pushes / 4, "the ring's runs take the memo: {memo_hits} of {pushes} pushes");
    }

    /// The memo stays right when the page lists grow between pushes to the
    /// same page (a new page's list may move the slab) and across compactions.
    #[test]
    fn the_page_memo_survives_new_pages_and_compactions() {
        let (mut plain, mut memo) = (PoolRanges::default(), PoolRanges::default());
        let page = |n: u64| 0x3_0000_0000 + n * POOL_RANGE_PAGE;
        // Every slot pool-owned on page 0 first.
        for s in 0..300u32 {
            let r = (page(0) + u64::from(s) * 128, page(0) + u64::from(s) * 128 + 128);
            plain.set_counted(s, Some((r, [s, 0])), true);
            memo.set_counted(s, Some((r, [s, 0])), true);
        }
        for round in 1..40u64 {
            for s in 0..300u32 {
                // Most slots to this round's page, every seventh to a fresh page.
                let p = if s % 7 == 0 { 1000 + round * 300 + u64::from(s) } else { round };
                let lo = page(p) + u64::from(s) * 64 % POOL_RANGE_PAGE;
                let key = [s, round as u32];
                let a = plain.set_pool_fast_memo(s, lo, lo + 64, key, false);
                let b = memo.set_pool_fast_memo(s, lo, lo + 64, key, true);
                assert_eq!((a.pushed, a.compacted), (b.pushed, b.compacted), "round {round} slot {s}");
            }
            assert_eq!(plain.snapshot(), memo.snapshot(), "round {round}");
        }
        for round in 1..40u64 {
            assert_eq!(plain.affected(&[(page(round), POOL_RANGE_PAGE)]), memo.affected(&[(page(round), POOL_RANGE_PAGE)]));
        }
    }

    /// One heap's state as the pass leaves it, for comparing two runs.
    #[allow(clippy::type_complexity)]
    fn sim_state(heap: &SimHeap) -> (Vec<(u64, u64)>, Vec<(bool, bool)>, Vec<((u64, u32), u32, bool, Option<[u32; 2]>, Option<[u32; 2]>)>,
        (Vec<(u64, u64, [u32; 2])>, Vec<(u64, Vec<u32>, usize)>, usize)) {
        let count = heap.entries.len() as u32;
        let stamps = heap.stamps.iter().map(|s| (s.is_published(), s.is_pool())).collect();
        let slots = (0..count).map(|i| (heap.tables.get(i), heap.tables.get_min_lod_raw(i), heap.pool_marked.contains(i),
            heap.guest_slots.key(i), heap.gpu_slots.key(i))).collect();
        (heap.entries.clone(), stamps, slots, heap.pool_ranges.snapshot())
    }

    /// The batch write over a pass as `pure_pass` runs it: requests of
    /// several heaps in runs and interleaved, each written through
    /// `pure_write` (fast or full path), fast-path slots published inline
    /// with their pool stamp, the rest published after the pass through
    /// `publish_slots`, a moved epoch invalidating the inline ones
    /// (`finish_pure`), the refresh-ahead check reading the heaps map
    /// mid-pass (`verify_ahead`), and between passes retirements and other
    /// writers taking slots. Off (a lookup per request and per publication)
    /// and on (the heap memo as `pure_pass` keeps it, the page memo, the
    /// publication memo) leave every heap's entries, stamps, view tables,
    /// pool set, interval indexes and pool ranges bit-identical, and make
    /// the same publications in the same order.
    #[test]
    fn the_batch_write_pass_is_bit_identical_to_the_lookup_pass() {
        const HEAPS: usize = 5;
        const COUNT: u32 = 512;
        // (heap, slot, key, va, bytes, gpu_va, stride)
        type Request = (usize, u32, [u32; 2], u64, u64, u64, u32);
        type Publication = (usize, u32, [u32; 2], u64, u64, u64);
        fn heaps() -> crate::fx::Map<usize, SimHeap> {
            (0..HEAPS).map(|h| (0x1000 * (h + 1), SimHeap::new(COUNT))).collect()
        }
        /// One pass; returns what was published, in order, and the memo counts.
        fn pass(heaps: &mut crate::fx::Map<usize, SimHeap>, requests: &[Request], batch: bool, verify_at: &[usize],
            epoch_moved: bool) -> (Vec<Publication>, u64, u64) {
            let mut publish: Vec<Publication> = Vec::new();
            let mut inline: Vec<(usize, u32)> = Vec::new();
            let mut published: Vec<Publication> = Vec::new();
            let mut counts = FastWriteTotals::default();
            enum SimAccess<'a> {
                Run(Option<&'a mut SimHeap>, bool),
                Map(&'a mut crate::fx::Map<usize, SimHeap>),
            }
            impl SimAccess<'_> {
                fn get(&self, ptr: usize) -> Option<&SimHeap> {
                    match self {
                        Self::Run(h, _) => h.as_deref(),
                        Self::Map(m) => m.get(&ptr),
                    }
                }
                fn get_mut(&mut self, ptr: usize, hits: &mut u64, lookups: &mut u64) -> Option<&mut SimHeap> {
                    match self {
                        Self::Run(h, used) => {
                            if *used { *hits += 1; } else { *used = true; *lookups += 1; }
                            h.as_deref_mut()
                        }
                        Self::Map(m) => m.get_mut(&ptr),
                    }
                }
            }
            let (mut hits, mut lookups) = (0u64, 0u64);
            let mut iter = requests.iter().enumerate().peekable();
            while let Some((n0, &req0)) = iter.next() {
                let run_ptr = req0.0;
                let mut access = if batch {
                    SimAccess::Run(heaps.get_mut(&run_ptr), false)
                } else {
                    SimAccess::Map(heaps)
                };
                let mut next_item = Some((n0, req0));
                while let Some((n, (ptr, index, key, va, bytes, gpu_va, stride))) = next_item.take().or_else(|| {
                    if batch {
                        iter.next_if(|&(_, r)| r.0 == run_ptr).map(|(n, &r)| (n, r))
                    } else {
                        None
                    }
                }) {
                    if verify_at.contains(&n) {
                        assert!(access.get(ptr).is_some_and(|heap| heap.entries.len() as u32 == COUNT));
                    }
                    let Some(heap) = access.get_mut(ptr, &mut hits, &mut lookups)
                        .filter(|heap| index < heap.entries.len() as u32) else { continue };
                    let fast = heap.pure_write_memo(index, key, va, bytes, gpu_va, stride, None, &mut counts, batch);
                    if fast {
                        heap.stamps[index as usize].publish_scoped(key, 1, None, crate::descriptor::SlotScope::Pool(va, bytes, crate::descriptor::SlotMemory { title: va, wrappers: bytes }));
                        inline.push((ptr, index));
                        published.push((ptr, index, key, 1, va, bytes));
                    } else {
                        publish.push((ptr, index, key, 7, va, bytes));
                    }
                }
            }
            if epoch_moved {
                // `finish_pure`: the pass's own publications dropped, inline ones invalidated.
                for (ptr, index) in inline {
                    if let Some(heap) = heaps.get(&ptr) { heap.stamps[index as usize].invalidate(); }
                }
                return (published, hits, lookups);
            }
            // `publish_slots`, off and on.
            let mut hot: Option<(usize, &SimHeap)> = None;
            for (ptr, index, key, epoch, va, bytes) in publish {
                let heap = if batch {
                    match hot {
                        Some((hot_ptr, heap)) if hot_ptr == ptr => heap,
                        _ => { let heap = &heaps[&ptr]; hot = Some((ptr, heap)); heap }
                    }
                } else {
                    &heaps[&ptr]
                };
                heap.stamps[index as usize].publish_scoped(key, epoch, None, crate::descriptor::SlotScope::Pool(va, bytes, crate::descriptor::SlotMemory { title: va, wrappers: bytes }));
                published.push((ptr, index, key, epoch, va, bytes));
            }
            (published, hits, lookups)
        }

        let (mut off, mut on) = (heaps(), heaps());
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        let mut cursor = [0u64; HEAPS];
        let (mut hits, mut lookups) = (0u64, 0u64);
        for frame in 0..120u32 {
            // A boundary's requests: runs of one heap, some interleaving.
            let mut requests: Vec<Request> = Vec::new();
            while requests.len() < 1500 {
                let h = (next() % HEAPS as u64) as usize;
                let run = 1 + next() % if next() % 3 == 0 { 2 } else { 64 };
                let first = (next() % u64::from(COUNT + 8)) as u32; // a few past the heap: NoHeap
                for i in 0..run as u32 {
                    let slot = (first + i) % (COUNT + 8);
                    let bytes = if next() % 23 == 0 { 1 << 17 } else { 256 };
                    cursor[h] = (cursor[h] + bytes) % (4 << 20);
                    let va = 0x2_0000_0000 + (h as u64) * (8 << 20) + cursor[h];
                    let key = [slot, frame * 4096 + requests.len() as u32];
                    requests.push((0x1000 * (h + 1), slot, key, va, bytes, 0x10_0000 + va / 16, 16 + (next() % 3) as u32 * 16));
                }
            }
            if frame % 11 == 5 {
                // A heap the pass does not know (released): every request of it is NoHeap.
                let (_, slot, key, va, bytes, gpu_va, stride) = requests[0];
                requests.insert(7, (0xdead_0000, slot, key, va, bytes, gpu_va, stride));
            }
            let verify_at: Vec<usize> = (0..next() % 4).map(|_| (next() % requests.len() as u64) as usize).collect();
            let epoch_moved = frame % 13 == 9;
            let (a, _, _) = pass(&mut off, &requests, false, &verify_at, epoch_moved);
            let (b, h, l) = pass(&mut on, &requests, true, &verify_at, epoch_moved);
            hits += h;
            lookups += l;
            assert_eq!(a, b, "frame {frame}: the same publications in the same order");
            // Between passes: retirements and other writers (remap re-encodes, `write_slot`).
            for _ in 0..next() % 40 {
                let ptr = 0x1000 * (1 + (next() % HEAPS as u64) as usize);
                let slot = (next() % u64::from(COUNT)) as u32;
                for heaps in [&mut off, &mut on] {
                    let heap = heaps.get_mut(&ptr).unwrap();
                    if slot % 2 == 0 {
                        heap.retire_pool_slot(slot);
                    } else {
                        heap.pool_ranges.set(slot, None);
                        heap.pool_marked.clear(slot);
                        heap.stamps[slot as usize].invalidate();
                        heap.guest_slots.update(slot, Some(((0x9_0000_0000 + u64::from(slot) * 64, 0x9_0000_0000 + u64::from(slot) * 64 + 64), [slot, 1])));
                        heap.entries[slot as usize] = (0xbeef_0000 + u64::from(slot), 0);
                    }
                }
            }
            for ptr in (0..HEAPS).map(|h| 0x1000 * (h + 1)) {
                assert!(sim_state(&off[&ptr]) == sim_state(&on[&ptr]), "frame {frame}: heap {ptr:#x} differs");
            }
        }
        assert!(hits > lookups, "the runs take the heap memo: {hits} hits, {lookups} lookups");
    }
}

/// The views' entries through the general path's encoder (Windows: it is
/// built there only).
#[cfg(all(test, windows))]
mod entry_tests {
    use super::*;

    const POOL_GPU: u64 = 0x10_0000_0000;
    const ALIAS: u64 = 0x2_0000_0000;
    const SECTION: u64 = 64 << 20;

    /// The pool as the pass sees it: one section on a heap at `ALIAS`.
    fn pool(va: u64, bytes: u64) -> Result<u64, Fallback> {
        if va < ALIAS || va >= ALIAS + SECTION {
            return Err(Fallback::NotInPool);
        }
        if va + bytes > ALIAS + SECTION {
            return Err(Fallback::PastSection);
        }
        Ok(POOL_GPU + (va - ALIAS))
    }

    fn srv(format: u32, first: u64, count: u32, stride: u32, flags: u32, address: u64) -> View {
        let mut desc = [0u32; 16];
        desc[0] = format;
        desc[1] = 1;
        desc[4] = first as u32;
        desc[5] = (first >> 32) as u32;
        desc[6] = count;
        desc[7] = stride;
        desc[8] = flags;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        View::Placed(false, [0; 14], desc)
    }

    #[test]
    fn the_entry_is_the_pool_buffer_at_the_alias_offset() {
        let pure = pure_entry(&View::Constant(ALIAS + 0x1100, 256), pool).unwrap();
        assert_eq!(pure.entry, DescriptorEntry::buffer(POOL_GPU + 0x1100, 256));
        assert_eq!((pure.va, pure.bytes), (ALIAS + 0x1100, 256));
    }

    #[test]
    fn section_bounds() {
        // The first byte and the last bytes of the section.
        assert_eq!(pure_entry(&View::Constant(ALIAS, 16), pool).unwrap().entry, DescriptorEntry::buffer(POOL_GPU, 16));
        let last = ALIAS + SECTION - 256;
        assert_eq!(pure_entry(&View::Constant(last, 256), pool).unwrap().entry, DescriptorEntry::buffer(POOL_GPU + SECTION - 256, 256));
        // One byte past the end, and outside the section.
        assert_eq!(pure_entry(&View::Constant(last, 257), pool), Err(Fallback::PastSection));
        assert_eq!(pure_entry(&View::Constant(ALIAS - 256, 256), pool), Err(Fallback::NotInPool));
    }

    #[test]
    fn raw_and_structured_placed_views_are_pure() {
        // Raw: 4-byte elements from element 8.
        let raw = pure_entry(&srv(0, 8, 64, 0, 1, ALIAS + 0x1_0000), pool).unwrap();
        assert_eq!(raw.entry, DescriptorEntry::buffer(POOL_GPU + 0x1_0000 + 32, 256));
        // Structured: 16-byte elements.
        let structured = pure_entry(&srv(0, 2, 4, 16, 0, ALIAS), pool).unwrap();
        assert_eq!(structured.entry, DescriptorEntry::buffer(POOL_GPU + 32, 64));
    }

    #[test]
    fn everything_else_goes_to_the_general_path() {
        // DXGI_FORMAT_R32_UINT: typed.
        assert_eq!(pure_entry(&srv(42, 0, 16, 0, 0, ALIAS), pool), Err(Fallback::Typed));
        // A texture view of placed memory never reaches the buffer encoder.
        let mut texture = [0u32; 16];
        texture[1] = 4;
        let mut asked = false;
        assert_eq!(pure_entry(&View::Placed(false, [0; 14], texture), |_, _| { asked = true; Ok(POOL_GPU) }), Err(Fallback::NotBuffer));
        assert!(!asked);
        assert_eq!(pure_entry(&View::Sampler([0; 13]), pool), Err(Fallback::NotBuffer));
        // No bytes: the general path writes NULL.
        assert_eq!(pure_entry(&View::Constant(ALIAS, 0), pool), Err(Fallback::Empty));
        // What the resolver refuses is the reason given.
        for why in [Fallback::Direct, Fallback::Guest, Fallback::Remappable, Fallback::Host, Fallback::Retiring, Fallback::Moved] {
            assert_eq!(pure_entry(&View::Constant(ALIAS, 16), |_, _| Err(why)), Err(why));
        }
    }

    /// One per-slot event of the pure pass, as it bumped its global counter
    /// before [`PassTally`]: the counter and how much (`count` skips 0).
    fn tally_event(tally: &mut PassTally, event: u64) -> (TallyCounter, u64) {
        use super::super::metal_pure_texture::Count as Tex;
        use super::super::metal_pure_typed::Count as Typed;
        use super::super::metal_record_prep2::Count as Prep;
        const TYPED: [Typed; 6] = [Typed::Answered, Typed::Made, Typed::NotPool, Typed::RefusedFormat, Typed::RefusedAlign, Typed::RefusedMetal];
        match event % 7 {
            0 => { tally.texture_answered += 1; (TallyCounter::Texture(Tex::Answered), 1) }
            1 => {
                // `texture_write` answers whether the entry changed.
                let written = (event >> 8) & 1;
                tally.texture_written += written;
                (TallyCounter::Texture(Tex::Written), written)
            }
            2 => { tally.texture_not_cached += 1; (TallyCounter::Texture(Tex::NotCached), 1) }
            3 | 4 => {
                let what = TYPED[(event >> 8) as usize % TYPED.len()];
                tally.typed(what);
                (TallyCounter::Typed(what), 1)
            }
            5 => {
                // `texture_write` skips 0, 1 or 2 view-map locks.
                let skipped = (event >> 8) % 3;
                tally.texture_side_skipped += skipped;
                (TallyCounter::Texture(Tex::SideSkipped), skipped)
            }
            _ => { tally.prep_used += 1; (TallyCounter::Prep(Prep::Used), 1) }
        }
    }

    fn add_to(totals: &mut Vec<(TallyCounter, u64)>, counter: TallyCounter, n: u64) {
        if n == 0 { return; }
        match totals.iter_mut().find(|(c, _)| *c == counter) {
            Some((_, total)) => *total += n,
            None => totals.push((counter, n)),
        }
    }

    fn sorted(mut totals: Vec<(TallyCounter, u64)>) -> Vec<(TallyCounter, u64)> {
        totals.sort_by_key(|&(counter, _)| format!("{counter:?}"));
        totals
    }

    /// The batched counters add exactly what the per-slot `fetch_add`s
    /// added: every counter, every total, over random passes of up to
    /// 40,000 events (a heavy frame's requests), empty passes included.
    #[test]
    fn the_pass_tally_adds_exactly_the_per_slot_counts() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        for pass in 0..200u32 {
            let events = match pass % 5 { 0 => 0, 1 => 1, _ => next() % 40_000 };
            let mut tally = PassTally::default();
            let mut per_slot = Vec::new();
            for _ in 0..events {
                let (counter, n) = tally_event(&mut tally, next());
                add_to(&mut per_slot, counter, n);
            }
            let mut flushed = Vec::new();
            let mut calls = 0;
            tally.drain(|counter, n| {
                assert_ne!(n, 0, "a zero count is never flushed");
                assert!(flushed.iter().all(|&(c, _)| c != counter), "{counter:?} flushed twice");
                calls += 1;
                flushed.push((counter, n));
            });
            assert_eq!(calls, flushed.len());
            assert_eq!(sorted(flushed), sorted(per_slot), "pass {pass}");
            // A second drain (and Drop) sees nothing left to flush.
            let mut again = Vec::new();
            tally.drain(|counter, n| again.push((counter, n)));
            assert!(again.is_empty(), "pass {pass} drained twice");
        }
    }

    /// Each count `typed_resolve` makes lands in its own counter; nothing
    /// else moves.
    #[test]
    fn the_pass_tally_keeps_each_typed_count_apart() {
        use super::super::metal_pure_typed::{Count, Refusal, refused};
        for what in [Count::Answered, Count::Made, Count::NotPool, refused(Refusal::Format), refused(Refusal::Align), refused(Refusal::Metal)] {
            let mut tally = PassTally::default();
            tally.typed(what);
            tally.typed(what);
            let mut flushed = Vec::new();
            tally.drain(|counter, n| flushed.push((counter, n)));
            assert_eq!(flushed, vec![(TallyCounter::Typed(what), 2)], "{what:?}");
        }
        let mut nothing = Vec::new();
        PassTally::default().drain(|counter, n| nothing.push((counter, n)));
        assert!(nothing.is_empty());
    }

    /// Flushed into the real counters: normal completion (explicit `flush`
    /// followed by `Drop`, and even a redundant second `flush`) and an early
    /// panic unwind each publish every pending count exactly once.
    #[test]
    fn the_pass_tally_flushes_exactly_once_on_completion_and_unwind() {
        use super::super::metal_pure_texture::{self as tex, Count};
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let before = tex::snapshot_for_tests();
        {
            let mut tally = PassTally { texture_answered: 2_669, texture_written: 2_545, texture_not_cached: 3, ..PassTally::default() };
            tally.flush();
            tally.flush();
        }
        let after = tex::snapshot_for_tests();
        assert_eq!(after[Count::Answered as usize] - before[Count::Answered as usize], 2_669);
        assert_eq!(after[Count::Written as usize] - before[Count::Written as usize], 2_545);
        assert_eq!(after[Count::NotCached as usize] - before[Count::NotCached as usize], 3);

        let before_unwind = tex::snapshot_for_tests();
        let unwound = std::panic::catch_unwind(|| {
            let mut tally = PassTally::default();
            tally.texture_answered += 17;
            tally.texture_written += 11;
            tally.texture_not_cached += 2;
            panic!("simulated iterator panic before explicit flush");
        });
        assert!(unwound.is_err());
        let after_unwind = tex::snapshot_for_tests();
        assert_eq!(after_unwind[Count::Answered as usize] - before_unwind[Count::Answered as usize], 17);
        assert_eq!(after_unwind[Count::Written as usize] - before_unwind[Count::Written as usize], 11);
        assert_eq!(after_unwind[Count::NotCached as usize] - before_unwind[Count::NotCached as usize], 2);
    }

    #[test]
    fn an_indexed_pool_slot_takes_no_index_or_table_write_from_the_fast_rewrite() {
        use super::super::metal_memory::{ViewTables, Words};
        let (slot, key, va, bytes) = (7u32, [7, 3], 0x2_0000_1000u64, 256u64);
        let count = 16;
        let mut tables = ViewTables::new(Words::owned(ViewTables::bytes(count) / 4), count);
        let mut ranges = PoolRanges::default();
        let mut marked = SlotBits::default();
        let table = (0x10_1000u64, 256u32);
        let indexed = |ranges: &PoolRanges, marked: &SlotBits, tables: Option<&ViewTables>, key, at, table: (u64, u32)| {
            pool_slot_indexed(ranges, marked, tables, slot, key, at, || table)
        };
        // Not in the pool set yet (a texture's, or another path's slot): the pass writes it.
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va, bytes), table));
        // As the pass's general write leaves it.
        ranges.set_counted(slot, Some(((va, va + bytes), key)), false);
        marked.set(slot);
        tables.set(slot, table.0, table.1);
        assert!(indexed(&ranges, &marked, Some(&tables), key, (va, bytes), table));
        assert!(pool_slot_indexed(&ranges, &marked, None, slot, key, (va, bytes), || unreachable!("no tables, no table read")));
        // Then every index and table write of the fast rewrite is a no-op.
        let before = ranges.snapshot();
        for memo in [false, true] {
            assert_eq!(ranges.set_pool_fast_memo(slot, va, va + bytes, key, memo), PoolSetOutcome::default());
            assert_eq!(ranges.snapshot(), before);
        }
        assert!(!tables.set_if_changed(slot, table.0, table.1));
        assert_eq!(tables.get(slot), table);
        // Another record, range (same page, another section, longer), table or an unmarked slot is written.
        assert!(!indexed(&ranges, &marked, Some(&tables), [7, 4], (va, bytes), table));
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va + 256, bytes), table));
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (0x3_0000_0000, bytes), table));
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va, 2 * bytes), table));
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va, 0), table));
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va, bytes), (table.0 + 256, table.1)));
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va, bytes), (table.0, 16)));
        assert!(!indexed(&ranges, &SlotBits::default(), Some(&tables), key, (va, bytes), table));
        // A texture write takes the slot's range: written again.
        ranges.set(slot, None);
        assert!(!indexed(&ranges, &marked, Some(&tables), key, (va, bytes), table));
    }
}
