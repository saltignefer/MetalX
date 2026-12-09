//! Depth access parts kept across submissions (levers A and A2 of
//! PARALLEL-SUBMIT.md §18-§21). `VICTORY_METAL_PART_CACHE=compare2` checks
//! every kept part against a fresh build.
//!
//! A submission's resolver (`DepthResolver`) dedups parts only within the
//! submission, and there are some 45 a frame: the parts of a heap's views,
//! above all the "whole heap" ones of unresolved slots, were built again in
//! each. A part is a pure function of one heap's depth views (the
//! `Arc<DepthHeapViews>` the view snapshot holds for that heap) and of its
//! key (read or write slots, write kinds). This cache keeps parts per heap
//! with a `Weak` of that `Arc`:
//!
//! - The `Weak` holds the allocation, not the views: it keeps no texture
//!   alive (idle eviction counts `Arc<MetalTexture>` holders) and no
//!   allocation can be reused at its address while it exists.
//! - While a `Weak` exists, `Arc::make_mut` never changes the views in
//!   place: with other `Arc`s it copies them, with only `Weak`s it moves
//!   them (a map header) to a new allocation. Every change of a heap's
//!   depth views is `Arc::make_mut` on `MetalHeap::depth_views`
//!   ([`change_views`]), so the views at the `Weak`'s address are the ones its
//!   parts were built from for as long as any snapshot holds that address.
//! - A part is handed out only while the submission's snapshot holds the
//!   same address (strong): its targets, kept as raw pointers, are then
//!   the snapshot's own textures. A heap whose snapshot address differs, or
//!   that is gone from the snapshot, has its parts dropped at once (start
//!   of each submission, and on lookup).
//! - Writes bounded by a draw's write scope (unresolved slots with a scope)
//!   are not cached: the scope is a per-list snapshot.
//! - Parts name subresources (with the Metal texture handle) and their
//!   textures only; depth state (freshness, exact dirty, shadows and depth
//!   planes, scratch) is read from the textures when the access is used,
//!   for kept and fresh parts alike.
//!
//! Parts come from the cache when kept, and (A2, PARALLEL-SUBMIT.md §20.7)
//! the parts of every view of a heap (unresolved slots, the costly ones) are kept across changes of the
//! heap's views: `WholeParts` records each slot's view signature and the
//! subresources it names, and a changed snapshot is compared slot by slot
//! with the record, so only changed slots are taken out and put in. Off, no
//! mutation site reports anything, so none can be missed; nothing of the old
//! views is held (`VICTORY_METAL_PART_CACHE_DELTA` logs the changed slots). `compare2`: every handed-out part is built again and
//! compared subresource for subresource (Metal texture handle, mip, slice,
//! plane) and target for target (`MetalTexture` address); `part_mismatch`
//! must stay 0 (a WARN names the first ones).
//!
//! `VICTORY_METAL_PART_CACHE_DELTA` (`metal_part_cache_delta`): the
//! whole-heap parts patched from a journal of the slots [`change_views`]
//! changed instead of the walk of every view (`shadow`: both, compared).
//!
//! With `VICTORY_METAL_FRAME_PROFILE=1` only: one `MetalPartCache` line per
//! present (builds by slot kind with their time, lookups and hits,
//! invalidations, what the cache holds, how `make_mut` changed heaps' depth
//! views).

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Instant;

use super::super::metal_depth_access::{DepthReads, DepthResolver, DepthWriteExclusions, DepthWrites, PartVia, WholeParts};
use super::super::metal_depth_access::join_fast::ResolveMemo;
use super::super::metal_texture::{DepthView, DepthViewSig};
use super::super::metal_depth_sync::DepthWriteKinds;
use super::super::metal_frame_profile as frame_profile;
use super::super::metal_part_cache_delta::{self as delta, Journal, Patched};
use super::{DepthHeapViews, HashMap, MetalTexture};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    /// A2: kept parts, and the parts of every view of a heap patched when
    /// its views change instead of built again (`WholeParts`).
    Whole,
    /// `Whole`, every kept or patched part compared with a fresh build.
    WholeCompare,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::WholeCompare => "compare2",
        }
    }

    fn compare(self) -> bool {
        self == Self::WholeCompare
    }
}

pub(super) fn parse(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("compare2") => Mode::WholeCompare,
        _ => Mode::Whole,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_PART_CACHE").ok().as_deref());
        match mode {
            Mode::WholeCompare => tracing::info!("Metal: whole-heap depth access parts are patched when views change and compared with fresh builds (VICTORY_METAL_PART_CACHE=compare2)"),
            Mode::Whole => {}
        }
        mode
    })
}

/// The line is printed (builds timed, views changes counted) while the
/// frame profile is on.
fn counting() -> bool {
    frame_profile::enabled()
}

/// Parts kept per heap before its parts are dropped (a runaway key set).
const MAX_PARTS_PER_HEAP: usize = 4096;

/// A kept part's targets: the textures of the views at `HeapParts::views`,
/// valid while a snapshot holds that allocation.
type Target = NonNull<MetalTexture>;
type Kept<P> = (P, u64);

struct HeapParts {
    views: Weak<DepthHeapViews>,
    reads_whole: Option<Kept<DepthReads<Target>>>,
    reads: crate::fx::Map<Box<[u32]>, Kept<DepthReads<Target>>>,
    writes_whole: crate::fx::Map<DepthWriteKinds, Kept<DepthWrites<Target>>>,
    writes: crate::fx::Map<Box<[u32]>, Kept<DepthWrites<Target>>>,
    /// A2: the parts of every view, kept across changes of the views.
    whole: Option<Box<Whole>>,
}

/// A2's whole-heap parts of one heap and what was taken out of them for
/// the current views.
#[derive(Default)]
struct Whole {
    parts: WholeParts<Target, DepthViewSig>,
    /// `VICTORY_METAL_PART_CACHE_DELTA`: the journal `rev` of the views
    /// `parts` are patched to (`None`: views it does not relate).
    rev: Option<u64>,
    /// `shadow`: the same parts patched by the journal, compared with
    /// `parts` (walked) after every patch.
    shadow: Option<Box<(WholeParts<Target, DepthViewSig>, Option<u64>)>>,
    /// Patched to the views at `HeapParts::views`.
    synced: bool,
    reads: Option<DepthReads<Target>>,
    writes: crate::fx::Map<DepthWriteKinds, DepthWrites<Target>>,
}

impl Whole {
    /// Patches the parts to `views` (those of `HeapParts::views`, `heap`'s)
    /// unless done.
    fn sync(&mut self, heap: u64, views: &Arc<DepthHeapViews>, timed: bool) {
        if self.synced {
            return;
        }
        let rebuilt = self.parts.len() == 0;
        let start = timed.then(Instant::now);
        let changed = match delta::Mode::get() {
            delta::Mode::Off => self.parts.patch(views.as_ref(), DepthView::part_sig, keep),
            delta::Mode::On => {
                let (changed, how) = delta::patch(journal, heap, &mut self.parts, &mut self.rev, views, DepthView::part_sig, keep);
                note_patched(how);
                changed
            }
            delta::Mode::Shadow => {
                let changed = self.parts.patch(views.as_ref(), DepthView::part_sig, keep);
                let (parts, rev) = &mut **self.shadow.get_or_insert_with(Box::default);
                let (_, how) = delta::patch(journal, heap, parts, rev, views, DepthView::part_sig, keep);
                note_patched(how);
                add(Count::DeltaChecked, 1);
                if let Some(diff) = parts.diff(&self.parts) {
                    delta_mismatch(heap, how, &diff);
                    // Walked again, so the next check stands on its own.
                    *parts = WholeParts::default();
                    *rev = None;
                }
                changed
            }
        } as u64;
        if let Some(start) = start {
            add(Count::WholePatchNs, ns_since(start));
        }
        add(if rebuilt { Count::WholeRebuilt } else { Count::WholePatched }, 1);
        if !rebuilt {
            add(Count::DeltaSlots, changed);
            TOTALS[Count::DeltaMax as usize].fetch_max(changed, Ordering::Relaxed);
            add(match changed {
                0..=1 => Count::Delta1,
                2..=4 => Count::Delta4,
                5..=8 => Count::Delta8,
                9..=16 => Count::Delta16,
                17..=64 => Count::Delta64,
                _ => Count::DeltaOver64,
            }, 1);
        }
        self.synced = true;
        self.reads = None;
        self.writes.clear();
    }

    fn reads(&mut self, timed: bool) -> DepthReads<Target> {
        if self.reads.is_none() {
            let start = timed.then(Instant::now);
            self.reads = Some(self.parts.reads());
            if let Some(start) = start {
                add(Count::WholeMaterializeNs, ns_since(start));
            }
        }
        self.reads.clone().unwrap_or_default()
    }

    fn writes(&mut self, kinds: DepthWriteKinds, timed: bool) -> DepthWrites<Target> {
        let parts = &self.parts;
        self.writes.entry(kinds).or_insert_with(|| {
            let start = timed.then(Instant::now);
            let part = parts.writes(kinds);
            if let Some(start) = start {
                add(Count::WholeMaterializeNs, ns_since(start));
            }
            part
        }).clone()
    }
}

impl HeapParts {
    fn new(views: &Arc<DepthHeapViews>) -> Self {
        Self {
            views: Arc::downgrade(views), reads_whole: None, reads: Default::default(), writes_whole: Default::default(),
            writes: Default::default(), whole: None,
        }
    }

    /// Drops the parts kept by key and remakes them for `views`; the
    /// whole-heap parts stay, to be patched when the views differ.
    fn renew(&mut self, views: &Arc<DepthHeapViews>) {
        let same = self.of(views);
        let whole = self.whole.take();
        *self = Self::new(views);
        self.whole = whole.map(|mut whole| {
            whole.synced &= same;
            whole
        });
    }

    /// Made for these views (the same allocation).
    fn of(&self, views: &Arc<DepthHeapViews>) -> bool {
        std::ptr::eq(self.views.as_ptr(), Arc::as_ptr(views))
    }

    fn len(&self) -> usize {
        usize::from(self.reads_whole.is_some()) + self.reads.len() + self.writes_whole.len() + self.writes.len()
    }

    /// Subresources its parts name.
    fn subresources(&self) -> usize {
        self.reads_whole.iter().map(|(p, _)| p.len()).sum::<usize>()
            + self.reads.values().map(|(p, _)| p.len()).sum::<usize>()
            + self.writes_whole.values().map(|(p, _)| p.len()).sum::<usize>()
            + self.writes.values().map(|(p, _)| p.len()).sum::<usize>()
    }
}

// SAFETY: the raw targets are only dereferenced on the submit thread, under
// the mutex, while the submission's snapshot holds the views they point into.
unsafe impl Send for HeapParts {}

#[derive(Default)]
struct Cache {
    heaps: HashMap<u64, HeapParts>,
}

static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

/// Presents seen: a kept part's stamp tells this frame from earlier ones.
static FRAME: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
enum Count {
    Lookups,
    HitsSameFrame,
    HitsPrevFrame,
    HitsOlder,
    BuildsWhole,
    BuildsRange,
    BuildsSingle,
    BuildWholeNs,
    BuildRangeNs,
    BuildSingleNs,
    UncachedScoped,
    UncachedScopedNs,
    ViewsChanged,
    HeapGone,
    Full,
    Compared,
    Mismatch,
    Busy,
    ViewsCopies,
    ViewsCopyNs,
    ViewsCopiedViews,
    ViewsMoves,
    ViewsInPlace,
    WholeServed,
    WholePatched,
    WholeRebuilt,
    WholePatchNs,
    WholeMaterializeNs,
    DeltaSlots,
    DeltaMax,
    Delta1,
    Delta4,
    Delta8,
    Delta16,
    Delta64,
    DeltaOver64,
    DeltaJournal,
    DeltaWalks,
    DeltaJournalSlots,
    DeltaChecked,
    DeltaMismatches,
    ViewsCopiesInFlight,
}

const COUNTS: [Count; 42] = [
    Count::Lookups, Count::HitsSameFrame, Count::HitsPrevFrame, Count::HitsOlder, Count::BuildsWhole, Count::BuildsRange,
    Count::BuildsSingle, Count::BuildWholeNs, Count::BuildRangeNs, Count::BuildSingleNs, Count::UncachedScoped,
    Count::UncachedScopedNs, Count::ViewsChanged, Count::HeapGone, Count::Full, Count::Compared, Count::Mismatch, Count::Busy,
    Count::ViewsCopies, Count::ViewsCopyNs, Count::ViewsCopiedViews, Count::ViewsMoves, Count::ViewsInPlace,
    Count::WholeServed, Count::WholePatched, Count::WholeRebuilt, Count::WholePatchNs, Count::WholeMaterializeNs,
    Count::DeltaSlots, Count::DeltaMax, Count::Delta1, Count::Delta4, Count::Delta8, Count::Delta16, Count::Delta64,
    Count::DeltaOver64, Count::DeltaJournal, Count::DeltaWalks, Count::DeltaJournalSlots, Count::DeltaChecked,
    Count::DeltaMismatches, Count::ViewsCopiesInFlight,
];

impl Count {
    fn key(self) -> &'static str {
        match self {
            Self::Lookups => "part_lookups",
            Self::HitsSameFrame => "hits_same_frame",
            Self::HitsPrevFrame => "hits_prev_frame",
            Self::HitsOlder => "hits_older",
            Self::BuildsWhole => "builds_whole",
            Self::BuildsRange => "builds_range",
            Self::BuildsSingle => "builds_single",
            Self::BuildWholeNs => "build_whole_ms",
            Self::BuildRangeNs => "build_range_ms",
            Self::BuildSingleNs => "build_single_ms",
            Self::UncachedScoped => "uncached_scoped",
            Self::UncachedScopedNs => "uncached_scoped_ms",
            Self::ViewsChanged => "invalid_views_changed",
            Self::HeapGone => "invalid_heap_gone",
            Self::Full => "invalid_full",
            Self::Compared => "part_compared",
            Self::Mismatch => "part_mismatch",
            Self::Busy => "busy",
            Self::ViewsCopies => "views_copies",
            Self::ViewsCopyNs => "views_copy_ms",
            Self::ViewsCopiedViews => "views_copied_views",
            Self::ViewsMoves => "views_moves",
            Self::ViewsInPlace => "views_in_place",
            Self::WholeServed => "whole_served",
            Self::WholePatched => "whole_patched",
            Self::WholeRebuilt => "whole_rebuilt",
            Self::WholePatchNs => "whole_patch_ms",
            Self::WholeMaterializeNs => "whole_materialize_ms",
            Self::DeltaSlots => "delta_slots",
            Self::DeltaMax => "delta_max",
            Self::Delta1 => "delta_le1",
            Self::Delta4 => "delta_le4",
            Self::Delta8 => "delta_le8",
            Self::Delta16 => "delta_le16",
            Self::Delta64 => "delta_le64",
            Self::DeltaOver64 => "delta_gt64",
            Self::DeltaJournal => "delta_journal_patches",
            Self::DeltaWalks => "delta_walks",
            Self::DeltaJournalSlots => "delta_journal_slots",
            Self::DeltaChecked => "delta_checked",
            Self::DeltaMismatches => "delta_mismatches",
            Self::ViewsCopiesInFlight => "views_copies_in_flight",
        }
    }

    fn ns(self) -> bool {
        matches!(self, Self::BuildWholeNs | Self::BuildRangeNs | Self::BuildSingleNs | Self::UncachedScopedNs | Self::ViewsCopyNs
            | Self::WholePatchNs | Self::WholeMaterializeNs)
    }
}

static TOTALS: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];

fn add(count: Count, n: u64) {
    if n != 0 {
        TOTALS[count as usize].fetch_add(n, Ordering::Relaxed);
    }
}

fn ns_since(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// `Arc::make_mut` of a heap's depth views, the only way they change (by
/// [`change_views`]). Another `Arc` alive (a snapshot: the cached one, a submission's) makes
/// it copy the views whole (`views_copies`, timed); only `Weak`s (this
/// cache) make it move them to a new allocation (`views_moves`, no copy);
/// otherwise they change in place. The cache adds no copy.
fn views_mut<V: Clone + Len>(views: &mut Arc<V>) -> &mut V {
    if !counting() {
        return Arc::make_mut(views);
    }
    if Arc::strong_count(views) > 1 {
        add(Count::ViewsCopies, 1);
        if OPEN_SESSIONS.load(Ordering::Relaxed) != 0 { add(Count::ViewsCopiesInFlight, 1); }
        add(Count::ViewsCopiedViews, views.len() as u64);
        let start = crate::clock_diet::start(true);
        Arc::make_mut(views);
        if let Some(start) = start { add(Count::ViewsCopyNs, ns_since(start)); }
        return Arc::make_mut(views);
    }
    add(if Arc::weak_count(views) > 0 { Count::ViewsMoves } else { Count::ViewsInPlace }, 1);
    Arc::make_mut(views)
}

/// Submissions between [`Session::start`] and its drop, counted while the
/// frame profile is on: a views copy made while one is open is
/// `views_copies_in_flight` (its snapshot is the other `Arc`).
static OPEN_SESSIONS: AtomicU64 = AtomicU64::new(0);

/// The change journal of `VICTORY_METAL_PART_CACHE_DELTA`, taken last
/// (under the heaps lock by [`change_views`], under the cache by
/// `Whole::sync`).
fn journal() -> MutexGuard<'static, Journal<DepthHeapViews>> {
    static JOURNAL: OnceLock<Mutex<Journal<DepthHeapViews>>> = OnceLock::new();
    JOURNAL.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// One change of `slot` in the depth views of the heap in `heap` (its
/// handle is the snapshot's key), under the heaps lock: `change` on
/// [`views_mut`], logged in the journal when `VICTORY_METAL_PART_CACHE_DELTA`
/// is on. Every change of a heap's depth views goes through here.
pub(in crate::backend) fn change_views<R>(heap: &victory_metal::Buffer, views: &mut Arc<DepthHeapViews>, slot: u32,
    change: impl FnOnce(&mut DepthHeapViews) -> R) -> R {
    if delta::Mode::get() == delta::Mode::Off {
        return change(views_mut(views));
    }
    let before = Arc::as_ptr(views);
    let out = change(views_mut(views));
    journal().record(heap.handle(), before, views, slot);
    out
}

fn note_patched(how: Patched) {
    match how {
        Patched::Walk => add(Count::DeltaWalks, 1),
        Patched::Journal(slots) => {
            add(Count::DeltaJournal, 1);
            add(Count::DeltaJournalSlots, slots as u64);
        }
    }
}

fn delta_mismatch(heap: u64, how: Patched, diff: &str) {
    add(Count::DeltaMismatches, 1);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(heap = format_args!("{heap:#x}"), ?how, diff,
            "[vm-part-cache-delta] whole-heap depth parts patched by the journal differ from the walked ones");
    }
}

/// Views counted when copied.
pub(in crate::backend) trait Len {
    fn len(&self) -> usize;
}

impl<K, V> Len for std::collections::BTreeMap<K, V> {
    fn len(&self) -> usize {
        std::collections::BTreeMap::len(self)
    }
}

/// How a part's slots name views: every view of the heap, several, or one.
#[derive(Clone, Copy)]
enum Kind {
    Whole,
    Range,
    Single,
}

fn kind(slots: Option<&[u32]>) -> Kind {
    match slots {
        None => Kind::Whole,
        Some(slots) if slots.len() == 1 => Kind::Single,
        Some(_) => Kind::Range,
    }
}

/// One submission's side of the cache: locked for the submission (submit
/// thread; a second resolution at the same time, which the plan never makes,
/// goes uncached and is counted `busy`).
pub(super) struct Session {
    cache: Option<MutexGuard<'static, Cache>>,
    compare: bool,
    /// The frame profile is on: builds are counted.
    counted: bool,
    /// ... and timed (not under `VICTORY_METAL_CLOCK_DIET=1`).
    timed: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.counted {
            OPEN_SESSIONS.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Session {
    /// Drops the parts of heaps whose views changed or that are gone from
    /// `heaps`, the submission's view snapshot.
    pub(super) fn start(heaps: &HashMap<u64, Arc<DepthHeapViews>>) -> Self {
        let mode = mode();
        let mut cache = match CACHE.get_or_init(Mutex::default).try_lock() {
            Ok(cache) => Some(cache),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                add(Count::Busy, 1);
                None
            }
        };
        let delta = delta::Mode::get() != delta::Mode::Off;
        if let Some(cache) = cache.as_deref_mut() {
            cache.heaps.retain(|handle, parts| match heaps.get(handle) {
                None => {
                    add(Count::HeapGone, 1);
                    if delta { journal().forget(*handle); }
                    false
                }
                Some(views) if !parts.of(views) => {
                    add(Count::ViewsChanged, 1);
                    // A2 keeps the whole-heap parts to patch them.
                    parts.renew(views);
                    true
                }
                Some(_) => true,
            });
        }
        let counted = counting();
        if counted {
            OPEN_SESSIONS.fetch_add(1, Ordering::Relaxed);
        }
        Self { cache, compare: mode.compare(), counted, timed: crate::clock_diet::keeps(counted) }
    }

    /// Parts resolved against `heaps` (the snapshot the resolver resolves with).
    pub(super) fn via<'s, 'h>(&'s mut self, heaps: &'h HashMap<u64, Arc<DepthHeapViews>>) -> Via<'s, 'h> {
        Via { session: self, heaps }
    }

    fn timed_build<P>(&self, kind: Kind, build: &mut dyn FnMut() -> P) -> P {
        counted_build(self.counted, self.timed, kind, build, Instant::now, add)
    }
}

/// `build`, counted by `kind` when `counted` and timed by `clock` only when
/// `timed` too (the clock diet counts without the clock).
fn counted_build<P>(
    counted: bool,
    timed: bool,
    kind: Kind,
    build: &mut dyn FnMut() -> P,
    clock: impl FnOnce() -> Instant,
    mut add: impl FnMut(Count, u64),
) -> P {
    if !counted {
        return build();
    }
    let start = timed.then(clock);
    let part = build();
    let (builds, time) = match kind {
        Kind::Whole => (Count::BuildsWhole, Count::BuildWholeNs),
        Kind::Range => (Count::BuildsRange, Count::BuildRangeNs),
        Kind::Single => (Count::BuildsSingle, Count::BuildSingleNs),
    };
    if let Some(start) = start {
        add(time, ns_since(start));
    }
    add(builds, 1);
    part
}

pub(super) struct Via<'s, 'h> {
    session: &'s mut Session,
    heaps: &'h HashMap<u64, Arc<DepthHeapViews>>,
}

impl Via<'_, '_> {
    /// The kept parts of `heap`, made for its views in the snapshot. A part
    /// is only kept or handed out here, so never across a views change.
    fn parts(&mut self, heap: u64) -> Option<&mut HeapParts> {
        let views = self.heaps.get(&heap)?;
        let cache = self.session.cache.as_deref_mut()?;
        let parts = cache.heaps.entry(heap).or_insert_with(|| HeapParts::new(views));
        if !parts.of(views) || parts.len() >= MAX_PARTS_PER_HEAP {
            add(if parts.of(views) { Count::Full } else { Count::ViewsChanged }, 1);
            parts.renew(views);
        }
        Some(parts)
    }

    /// A2: the whole-heap parts of `heap`, patched to its views in the
    /// snapshot.
    fn whole(&mut self, heap: u64) -> Option<&mut Whole> {
        let heaps = self.heaps;
        let views = heaps.get(&heap)?;
        let timed = self.session.timed;
        let whole = self.parts(heap)?.whole.get_or_insert_with(Box::default);
        whole.sync(heap, views, timed);
        Some(whole)
    }
}

fn note_hit(stamp: &mut u64) {
    let frame = FRAME.load(Ordering::Relaxed);
    add(match frame.saturating_sub(*stamp) {
        0 => Count::HitsSameFrame,
        1 => Count::HitsPrevFrame,
        _ => Count::HitsOlder,
    }, 1);
    *stamp = frame;
}

fn mismatch(what: &'static str, heap: u64, slots: Option<&[u32]>) {
    add(Count::Mismatch, 1);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(what, heap = format_args!("{heap:#x}"), ?slots, "Metal depth part kept across submissions differs from a fresh build");
    }
}

fn keep(texture: &MetalTexture) -> Target {
    NonNull::from(texture)
}

/// A kept target, for a part handed out against the snapshot whose views it
/// points into.
///
/// # Safety
/// The snapshot borrowed for `'a` holds (strong) the views allocation the
/// part was kept with (`HeapParts::of`); those views hold the texture.
unsafe fn target<'a>(target: Target) -> &'a MetalTexture {
    // SAFETY: as documented for the function.
    unsafe { target.as_ref() }
}

impl<'a> PartVia<&'a MetalTexture> for Via<'_, 'a> {
    fn reads(&mut self, heap: u64, slots: Option<&[u32]>, build: &mut dyn FnMut() -> DepthReads<&'a MetalTexture>) -> DepthReads<&'a MetalTexture> {
        let kind = kind(slots);
        if self.session.cache.is_none() {
            return self.session.timed_build(kind, build);
        }
        add(Count::Lookups, 1);
        let compare = self.session.compare;
        if slots.is_none() {
            let timed = self.session.timed;
            let Some(whole) = self.whole(heap) else { return self.session.timed_build(kind, build) };
            add(Count::WholeServed, 1);
            // SAFETY: patched to the snapshot's views for `heap` (`Via::whole`):
            // every target is a texture of those views.
            let part = whole.reads(timed).map(|t| unsafe { target::<'a>(t) });
            if compare {
                add(Count::Compared, 1);
                if !part.same(&build(), |a, b| std::ptr::eq(a, b)) {
                    mismatch("whole reads", heap, slots);
                }
            }
            return part;
        }
        let kept = {
            let Some(parts) = self.parts(heap) else { return self.session.timed_build(kind, build) };
            let kept = match slots {
                None => parts.reads_whole.as_mut(),
                Some(slots) => parts.reads.get_mut(slots),
            };
            kept.map(|(part, stamp)| {
                note_hit(stamp);
                // SAFETY: `parts` is of the snapshot's views for `heap` (`Via::parts`).
                part.map(|t| unsafe { target::<'a>(t) })
            })
        };
        if let Some(part) = kept {
            if compare {
                add(Count::Compared, 1);
                if !part.same(&build(), |a, b| std::ptr::eq(a, b)) {
                    mismatch("reads", heap, slots);
                }
            }
            return part;
        }
        let part = self.session.timed_build(kind, build);
        let frame = FRAME.load(Ordering::Relaxed);
        if let Some(parts) = self.parts(heap) {
            let kept = (part.map(keep), frame);
            match slots {
                None => parts.reads_whole = Some(kept),
                Some(slots) => {
                    parts.reads.insert(slots.into(), kept);
                }
            }
        }
        part
    }

    fn writes(&mut self, heap: u64, slots: Option<&[u32]>, kinds: DepthWriteKinds, scoped: bool,
        build: &mut dyn FnMut() -> DepthWrites<&'a MetalTexture>) -> DepthWrites<&'a MetalTexture> {
        let kind = kind(slots);
        if self.session.cache.is_none() {
            return self.session.timed_build(kind, build);
        }
        if scoped {
            let start = crate::clock_diet::start(true);
            let part = build();
            if let Some(start) = start { add(Count::UncachedScopedNs, ns_since(start)); }
            add(Count::UncachedScoped, 1);
            return part;
        }
        add(Count::Lookups, 1);
        let compare = self.session.compare;
        if slots.is_none() {
            let timed = self.session.timed;
            let Some(whole) = self.whole(heap) else { return self.session.timed_build(kind, build) };
            add(Count::WholeServed, 1);
            // SAFETY: as for reads.
            let part = whole.writes(kinds, timed).map(|t| unsafe { target::<'a>(t) });
            if compare {
                add(Count::Compared, 1);
                if !part.same(&build(), |a, b| std::ptr::eq(a, b)) {
                    mismatch("whole writes", heap, slots);
                }
            }
            return part;
        }
        let kept = {
            let Some(parts) = self.parts(heap) else { return self.session.timed_build(kind, build) };
            let kept = match slots {
                None => parts.writes_whole.get_mut(&kinds),
                Some(slots) => parts.writes.get_mut(slots),
            };
            kept.map(|(part, stamp)| {
                note_hit(stamp);
                // SAFETY: as for reads.
                part.map(|t| unsafe { target::<'a>(t) })
            })
        };
        if let Some(part) = kept {
            if compare {
                add(Count::Compared, 1);
                if !part.same(&build(), |a, b| std::ptr::eq(a, b)) {
                    mismatch("writes", heap, slots);
                }
            }
            return part;
        }
        let part = self.session.timed_build(kind, build);
        let frame = FRAME.load(Ordering::Relaxed);
        if let Some(parts) = self.parts(heap) {
            let kept = (part.map(keep), frame);
            match slots {
                None => {
                    parts.writes_whole.insert(kinds, kept);
                }
                Some(slots) => {
                    parts.writes.insert(slots.into(), kept);
                }
            }
        }
        part
    }
}

/// A submission's depth resolver and its side of the cache; dereferences to
/// the resolver whose parts every id names.
pub(super) struct Resolution<'k, 'a> {
    resolver: DepthResolver<'k, &'a MetalTexture>,
    parts: Session,
    /// `VICTORY_METAL_JOIN_RESOLVE_FAST`: the last resolutions by their inputs.
    pub(super) memo: JoinMemo<'k, 'a>,
}

pub(super) type JoinMemo<'k, 'a> = ResolveMemo<'k, 'a, HashMap<u64, Arc<DepthHeapViews>>, DepthWriteExclusions<MetalTexture>>;

impl<'k, 'a> Resolution<'k, 'a> {
    /// Drops the cache's parts of heaps whose views changed or are gone from
    /// `heaps`, the snapshot the submission resolves against.
    pub(super) fn start(heaps: &HashMap<u64, Arc<DepthHeapViews>>) -> Self {
        Self { resolver: DepthResolver::default(), parts: Session::start(heaps), memo: ResolveMemo::default() }
    }

    pub(super) fn split(&mut self) -> (&mut DepthResolver<'k, &'a MetalTexture>, &mut Session) {
        (&mut self.resolver, &mut self.parts)
    }
}

impl<'k, 'a> std::ops::Deref for Resolution<'k, 'a> {
    type Target = DepthResolver<'k, &'a MetalTexture>;

    fn deref(&self) -> &Self::Target {
        &self.resolver
    }
}

impl std::ops::DerefMut for Resolution<'_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.resolver
    }
}

/// What the cache holds at a present: heaps, parts, the subresources they
/// name, and heaps whose views no snapshot or heap holds any more
/// (`superseded`, dropped at the next submission's start). It holds no
/// texture: its `Weak`s keep only allocations of views.
fn held() -> String {
    let Some(cache) = CACHE.get() else {
        return " held_heaps=0 held_parts=0 held_subresources=0 held_superseded=0 held_whole_views=0 held_journal_entries=0".into();
    };
    let Ok(cache) = cache.try_lock() else { return " held=busy".into() };
    let parts: usize = cache.heaps.values().map(HeapParts::len).sum();
    let subresources: usize = cache.heaps.values().map(HeapParts::subresources).sum();
    let superseded = cache.heaps.values().filter(|parts| parts.views.strong_count() == 0).count();
    let whole: usize = cache.heaps.values().filter_map(|parts| parts.whole.as_ref()).map(|whole| whole.parts.len()).sum();
    let journal = if delta::Mode::get() == delta::Mode::Off { 0 } else { journal().len() };
    format!(" held_heaps={} held_parts={parts} held_subresources={subresources} held_superseded={superseded} held_whole_views={whole} held_journal_entries={journal}",
        cache.heaps.len())
}

/// Ends a frame (a present): the line, while the cache is on or the encode
/// phases are counted.
pub(super) fn take_line(frame: u64) -> Option<String> {
    FRAME.fetch_add(1, Ordering::Relaxed);
    if !counting() {
        return None;
    }
    use std::fmt::Write;
    let name = mode().name();
    let mut out = format!("MetalPartCache frame={frame} mode={name}");
    for count in COUNTS {
        let n = TOTALS[count as usize].swap(0, Ordering::Relaxed);
        if count.ns() {
            let _ = write!(out, " {}={:.3}", count.key(), n as f64 / 1e6);
        } else {
            let _ = write!(out, " {}={n}", count.key());
        }
    }
    out.push_str(&held());
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_METAL_CLOCK_DIET=1` (counted, not timed): every build is
    /// counted by kind and no clock is read.
    #[test]
    fn the_clock_diet_counts_builds_without_the_clock() {
        for (kind, builds, time) in [
            (Kind::Whole, Count::BuildsWhole, Count::BuildWholeNs),
            (Kind::Range, Count::BuildsRange, Count::BuildRangeNs),
            (Kind::Single, Count::BuildsSingle, Count::BuildSingleNs),
        ] {
            let mut added = Vec::new();
            let part = counted_build(true, false, kind, &mut || 7, || panic!("no clock under the diet"), |c, n| added.push((c as usize, n)));
            assert_eq!(part, 7);
            assert_eq!(added, [(builds as usize, 1)]);
            // Off, the build is timed as before.
            let mut added = Vec::new();
            let mut reads = 0;
            counted_build(true, true, kind, &mut || (), || { reads += 1; Instant::now() }, |c, n| added.push((c as usize, n)));
            assert_eq!(reads, 1);
            assert_eq!(added.iter().map(|&(c, _)| c).collect::<Vec<_>>(), [time as usize, builds as usize]);
        }
        // Profile off: neither.
        let mut added = 0;
        counted_build(false, false, Kind::Whole, &mut || (), || panic!("no clock"), |_, _| added += 1);
        assert_eq!(added, 0);
    }

    #[test]
    fn whole_unless_asked_otherwise() {
        assert_eq!(parse(None), Mode::Whole);
        assert_eq!(parse(Some("2")), Mode::Whole);
        assert_eq!(parse(Some("0")), Mode::Whole);
        assert_eq!(parse(Some("compare")), Mode::Whole);
        assert_eq!(parse(Some("compare2")), Mode::WholeCompare);
        assert_eq!(parse(Some("x")), Mode::Whole);
    }

    #[test]
    fn slot_kinds() {
        assert!(matches!(kind(None), Kind::Whole));
        assert!(matches!(kind(Some(&[3])), Kind::Single));
        assert!(matches!(kind(Some(&[3, 4])), Kind::Range));
        assert!(matches!(kind(Some(&[])), Kind::Range));
    }
}
