//! Title memory by address on Metal (`victory_shader::emit::SLOT_MEMORY`),
//! the contract `crate::memory` keeps for D3D12 (after MetalVI-upstream
//! f0ce0af `metal_memory.rs`):
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the view that holds the page (0: none) and the page's byte offset
//!   in it; read by shaders in place through a root SRV;
//! - view `n` at view-heap slot `base + n`, `base` the first slot after the
//!   title's slots of the bound view heap ([`RUN_SLOTS`] slots); slot `base`
//!   is the null view;
//! - the **faults**: the pages shaders found without a view, read once a
//!   frame and given views for the frames to come.
//!
//! Zero copy: a view is a no-copy buffer over title memory itself
//! (`Chunks::window_buffer`, which adds it to the residency set and commits
//! the set before returning), so what a shader stores lands in title memory.
//!
//! Safety beyond the upstream port:
//!
//! - the null view and unwritten heap slots name the zero-filled sentinel;
//! - remaps clear only the affected guest directory entries. Section alias
//!   views and their heap slots stay resident and can be reused;
//! - a view never extends to the directory's last page;
//! - below 4 GiB, only registered xmem graphics memory gets a view.
//! - outcomes are counted by reason ([`Stats`]): legitimate nulls (address 0,
//!   past the directory, uncommitted memory) apart from missing resident
//!   pages (wrap refused, view numbers exhausted), and GPU faults by how
//!   they were resolved.
//!
//! shortcut: what a stage reaches only through pointers it reads out of
//! memory gets its view from the fault list, a frame late (as upstream and
//! `crate::memory`).
//!
//! The view heap's layout ([`HeapLayout`]): the title's `count` slots, at
//! `count` the slot title view indices are clamped to in shaders with title
//! memory by address (`USER_VIEW_COUNT`: an empty entry, as an unwritten
//! title slot), then the unsigned twins of title slots moved as halves
//! (`metal_views::HalfTwins`), then the run ([`RUN_SLOTS`], its null view
//! first, the `USER_MEMORY_BASE` slot), then the ray-tracing slots
//! ([`RT_SLOTS`], `USER_RT_BASE`). Beside the heap, in a resident
//! buffer of our own, its [`ViewTables`]: what shaders that pick views by an
//! index they compute read of them by number.

use std::collections::{BTreeMap, HashMap};

use victory_shader::RootType;
use victory_shader::emit::{
    MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_VIEW_ADDRESSES, VIEW_MIN_LOD_STEPS,
    USER_MEMORY_BASE, USER_VIEW_COUNT,
};

/// Views that can be numbered.
pub(crate) const COPIES: u32 = 1024;
/// Heap slots of the run: the null view and [`COPIES`] views.
pub(crate) const RUN_SLOTS: u32 = COPIES + 1;
/// The ray-tracing slots (C4): slot 0 (the empty top level) and 1..=8.
pub(crate) const RT_SLOTS: u32 = crate::rt::TLAS_SLOTS as u32 + 1;

/// Where a Metal view heap keeps what lies past the title's `count` slots,
/// none of it overlapping: `[0, count)` the title's, `count` the clamp slot
/// (`USER_VIEW_COUNT`), [`HeapLayout::twins`] the unsigned twins of title
/// slots, then [`HeapLayout::run`], the title-memory views (its first slot
/// the null view, `USER_MEMORY_BASE`), then [`HeapLayout::rt`], the
/// ray-tracing slots (`USER_RT_BASE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapLayout {
    pub(crate) count: u32,
    twins: u32,
}

impl HeapLayout {
    /// `count` title slots and up to `twins` twin slots (fewer where the
    /// slot numbers would end); `None` if not even the clamp slot, the run
    /// and the ray-tracing slots fit.
    pub(crate) fn new(count: u32, twins: u32) -> Option<Self> {
        let room = u32::MAX.checked_sub(count)?.checked_sub(1 + RUN_SLOTS + RT_SLOTS)?;
        Some(Self { count, twins: twins.min(room) })
    }

    /// The slot title view indices are clamped to.
    pub(crate) fn clamp(self) -> u32 {
        self.count
    }

    /// The twin slots (`metal_views::HalfTwins`).
    pub(crate) fn twins(self) -> std::ops::Range<u32> {
        let first = self.clamp() + 1;
        first..first + self.twins
    }

    /// The run of title-memory views; its first slot is the null view.
    pub(crate) fn run(self) -> std::ops::Range<u32> {
        let base = self.twins().end;
        base..base + RUN_SLOTS
    }

    /// The ray-tracing slots (`USER_RT_BASE`), past the run so that the
    /// run's place (`USER_MEMORY_BASE`) does not move.
    pub(crate) fn rt(self) -> std::ops::Range<u32> {
        let base = self.run().end;
        base..base + RT_SLOTS
    }

    /// Slots of the whole heap.
    pub(crate) fn capacity(self) -> u32 {
        self.rt().end
    }
}
/// A window named around an address. 16 MiB (`crate::memory` names 4):
/// [`COPIES`] views of 4 MiB were all taken by a Series X title in under a
/// minute (13.5 GiB of title memory, run 140f: views=1024, named_full=1693);
/// of 16 MiB they cover 16 GiB. A view is a no-copy wrapper of title memory
/// (`Chunks::window_buffer`), so a larger window takes no memory of its own;
/// directory offsets (32 bits) and buffer bounds hold it.
pub(crate) const WINDOW: u64 = 16 << 20;
/// Below this address, xmem provenance is required.
pub(crate) const TITLE_FLOOR: u64 = 1 << 32;
/// A directory page.
pub(crate) const PAGE: u64 = 1 << 16;
/// The directory's last page: addresses past the directory read it, so it
/// is never filled.
const LAST: u64 = MEMORY_PAGES as u64 - 1;
/// Bytes of the sentinel buffer: a page offset plus the widest access.
pub(crate) const SENTINEL_BYTES: u64 = 2 * PAGE;

/// Whether a translated shader reads title memory by address.
pub(crate) fn wants(root_srvs: &[u8], root_uavs: &[u8], user_data: impl IntoIterator<Item = RootType>) -> bool {
    root_srvs.contains(&SLOT_MEMORY)
        || root_uavs.contains(&SLOT_FAULTS)
        || user_data.into_iter().any(|r| r == RootType::Other(USER_MEMORY_BASE))
}

/// What a dispatch binds for its memory roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ready {
    /// GPU address of the directory (root SRV `SLOT_MEMORY`).
    pub(crate) directory: u64,
    /// GPU address of the faults (root UAV `SLOT_FAULTS`).
    pub(crate) faults: u64,
    /// The view-heap slot of the null view (user-data `USER_MEMORY_BASE`):
    /// the first of the run ([`HeapLayout::run`]).
    pub(crate) base: u32,
}

impl Ready {
    /// The address bound at root slot `slot` (an SRV if `srv`), when it is
    /// one of the memory roots.
    pub(crate) fn root(&self, srv: bool, slot: u8) -> Option<u64> {
        match (srv, slot) {
            (true, SLOT_MEMORY) => Some(self.directory),
            (false, SLOT_FAULTS) => Some(self.faults),
            _ => None,
        }
    }
}

/// Why a dispatch that reads title memory by address was dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryDrop {
    /// No view heap is bound (the views live in its run).
    NoViewHeap,
    /// The directory, fault or sentinel buffer could not be made.
    Buffers,
    /// The view heap's Metal buffer could not be made or has no run.
    NoRoom,
    /// Translated shaders clamp view indices below the run's end.
    ViewLimit,
    /// No sampler heap is bound for a shader that reads sampler biases there.
    NoSamplerHeap,
}

impl MemoryDrop {
    pub(crate) const ALL: [Self; 5] = [Self::NoViewHeap, Self::Buffers, Self::NoRoom, Self::ViewLimit, Self::NoSamplerHeap];

    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::NoViewHeap => "memory directory: no view heap bound",
            Self::Buffers => "memory directory: buffers unavailable",
            Self::NoRoom => "memory directory: no heap run",
            Self::ViewLimit => "memory directory: heap run past the view limit",
            Self::NoSamplerHeap => "sampler biases: no sampler heap bound",
        }
    }
}

/// Why an address got no view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// Address 0 (legitimate null).
    Null,
    /// Past the directory (legitimate null: reads the empty last entry).
    OutOfRange,
    /// Below [`TITLE_FLOOR`]: the host's memory, not the title's
    /// (legitimate null: reads 0, writes dropped).
    Host,
    /// Not committed title memory (legitimate null).
    Uncommitted,
    /// Committed, but no buffer could be wrapped over it (missing page).
    WrapRefused,
    /// Committed, but every view number is taken (missing page).
    Full,
}

/// What [`Directory::map`] did with an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mapped {
    /// A new view `n` holds the page now.
    New(u32),
    /// The page already had a view.
    Already,
    Miss(Miss),
}

/// Counters, for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    /// Addresses named by root arguments, by outcome.
    pub(crate) named_new: u64,
    pub(crate) named_already: u64,
    pub(crate) named_null: u64,
    pub(crate) named_out_of_range: u64,
    pub(crate) named_host: u64,
    pub(crate) named_uncommitted: u64,
    pub(crate) named_wrap_refused: u64,
    pub(crate) named_full: u64,
    /// Views made, and directory pages they filled.
    pub(crate) views: u64,
    pub(crate) pages: u64,
    /// Pages shaders found without a view, by how the host answered.
    pub(crate) fault_pages: u64,
    /// Given a view now (a missing resident page).
    pub(crate) fault_resolved: u64,
    /// Had a view by the time the host looked (made after the access).
    pub(crate) fault_late: u64,
    /// Not title memory (legitimate null: the access read 0).
    pub(crate) fault_null: u64,
    /// Title memory still without a view (wrap refused, numbers exhausted).
    pub(crate) fault_unresolved: u64,
    /// Remapped ranges seen and the views they retired.
    pub(crate) remaps: u64,
    pub(crate) retired_views: u64,
}

impl Stats {
    fn named(&mut self, outcome: Mapped) {
        let at = match outcome {
            Mapped::New(_) => &mut self.named_new,
            Mapped::Already => &mut self.named_already,
            Mapped::Miss(Miss::Null) => &mut self.named_null,
            Mapped::Miss(Miss::OutOfRange) => &mut self.named_out_of_range,
            Mapped::Miss(Miss::Host) => &mut self.named_host,
            Mapped::Miss(Miss::Uncommitted) => &mut self.named_uncommitted,
            Mapped::Miss(Miss::WrapRefused) => &mut self.named_wrap_refused,
            Mapped::Miss(Miss::Full) => &mut self.named_full,
        };
        *at += 1;
    }

    fn fault(&mut self, outcome: Mapped) {
        self.fault_pages += 1;
        let at = match outcome {
            Mapped::New(_) => &mut self.fault_resolved,
            Mapped::Already => &mut self.fault_late,
            Mapped::Miss(Miss::Null | Miss::OutOfRange | Miss::Host | Miss::Uncommitted) => &mut self.fault_null,
            Mapped::Miss(Miss::WrapRefused | Miss::Full) => &mut self.fault_unresolved,
        };
        *at += 1;
    }
}

#[cfg(windows)]
pub(crate) use victory_metal::chunks::TitleRange;

#[cfg(not(windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TitleRange {
    Direct { start: u64, end: u64 },
    Alias { address: u64, start: u64, end: u64 },
    Guest { start: u64, end: u64 },
    Host,
    Remappable,
}

/// Guest mappings can move while a wrapper is being built. Direct and alias
/// backing is protected by pending wraps and provenance validation.
#[cfg(any(windows, test))]
pub(crate) fn try_read_guest_window<R>(
    provenance: TitleRange, bounds: (u64, u64), held: Option<(u64, u64)>,
    reading_now: impl FnOnce(usize, usize) -> Option<R>,
) -> Result<Option<R>, ()> {
    if !matches!(provenance, TitleRange::Guest { .. }) || held == Some(bounds) {
        return Ok(None);
    }
    let (start, end) = bounds;
    reading_now(start as usize, (end - start) as usize).map(Some).ok_or(())
}

#[cfg(test)]
#[test]
fn only_unheld_guest_windows_contend_on_the_mapping_gate() {
    let mapping = std::sync::RwLock::new(());
    let reading_now = |_, _| mapping.try_read().ok();
    let _writer = mapping.write().unwrap();
    let (start, end) = (0x1000, 0x2000);
    let bounds = (start, end);
    let guest = TitleRange::Guest { start, end };
    assert!(matches!(try_read_guest_window(TitleRange::Direct { start, end }, bounds, None, reading_now), Ok(None)));
    assert!(matches!(try_read_guest_window(TitleRange::Alias { address: start, start, end }, bounds, None, reading_now), Ok(None)));
    assert!(matches!(try_read_guest_window(guest, bounds, Some(bounds), reading_now), Ok(None)));
    assert!(try_read_guest_window(guest, bounds, None, reading_now).is_err());
}

/// Without a known resource, a root view reaches at most this far.
pub(crate) const UNATTACHED_ROOT_BYTES: u64 = 4 << 20;

/// A root SRV/UAV has no length of its own. Preserve the full accessible
/// resource extent, restricted only by the true mapped end for scatter
/// pools. Only CBVs have a 64 KiB architectural cap. A root that names no
/// known resource keeps the 4 MiB cap even inside a long mapped run: the
/// run's end says nothing about the view, and wrapping the rest of a 1 GiB
/// pool for one root stalls the translator for every new wrapper.
pub(crate) fn root_extent(resource: Option<u64>, mapped: Option<u64>, constant: bool, committed: impl FnOnce(u64) -> u64) -> u64 {
    let cap = if constant { 64 << 10 } else { u64::MAX };
    match (resource, mapped) {
        (Some(resource), Some(mapped)) => resource.min(mapped).min(cap),
        (Some(resource), None) => resource.min(cap),
        (None, Some(mapped)) => mapped.min(cap.min(UNATTACHED_ROOT_BYTES)),
        (None, None) => committed(cap.min(UNATTACHED_ROOT_BYTES)),
    }
}

#[cfg(test)]
#[test]
fn root_extent_keeps_large_mapped_shader_ranges() {
    let pool = 182 << 20;
    let no_query = |_| panic!("registered run needs no VM query");
    assert_eq!(root_extent(Some(pool), Some(pool), false, no_query), pool);
    assert_eq!(root_extent(None, Some(PAGE), false, no_query), PAGE);
    assert_eq!(root_extent(Some(pool), Some(pool - PAGE), false, no_query), pool - PAGE);
    assert_eq!(root_extent(Some(pool), Some(pool), true, no_query), 64 << 10);
    assert_eq!(root_extent(None, None, false, |max| max), 4 << 20);
}

#[cfg(test)]
#[test]
fn unattached_root_keeps_4_mib_cap_inside_long_mapped_runs() {
    let no_query = |_| panic!("registered run needs no VM query");
    let run = 1 << 30;
    assert_eq!(root_extent(None, Some(run), false, no_query), UNATTACHED_ROOT_BYTES);
    assert_eq!(root_extent(None, Some(run), true, no_query), 64 << 10);
    assert_eq!(root_extent(None, Some(UNATTACHED_ROOT_BYTES - PAGE), false, no_query), UNATTACHED_ROOT_BYTES - PAGE);
}

/// What the directory needs of title memory.
pub(crate) trait Title {
    /// What keeps a view's memory wrapped (and resident) while it is held.
    type Span;
    fn resolve(&self, va: u64, len: u64) -> TitleRange;
    /// Wrap a permanent alias directly; guest provenance was checked before
    /// looking up the physical window.
    fn wrap_alias(&mut self, va: u64, len: u64, start: u64, end: u64) -> Option<(Self::Span, u64)>;
    /// How far committed memory runs on from `va`, at most `max` bytes.
    fn committed(&mut self, va: u64, max: u64) -> u64;
    /// A resident GPU buffer over `[va, va + len)`, and the GPU address of
    /// `va` in it.
    fn wrap(&mut self, va: u64, len: u64) -> Option<(Self::Span, u64)>;
}

/// Dwords the GPU reads (and writes) in place.
pub(crate) struct Words {
    ptr: *mut u32,
    len: usize,
    _owned: Option<Box<[u64]>>,
}

// SAFETY: the memory is only touched through `&self` / `&mut self` by its
// owner, and by the GPU.
unsafe impl Send for Words {}

impl Words {
    /// Zeroed memory of our own (tests).
    #[cfg(test)]
    pub(crate) fn owned(len: usize) -> Self {
        // Of u64s: aligned as the GPU's memory is, for `set_u64`.
        let mut b = vec![0u64; len.div_ceil(2)].into_boxed_slice();
        Self { ptr: b.as_mut_ptr().cast(), len, _owned: Some(b) }
    }

    /// # Safety
    /// `ptr` holds `len` dwords for as long as the value lives.
    #[cfg(windows)]
    pub(crate) unsafe fn raw(ptr: *mut u32, len: usize) -> Self {
        Self { ptr, len, _owned: None }
    }

    pub(crate) fn get(&self, i: usize) -> u32 {
        assert!(i < self.len);
        // SAFETY: in bounds; the GPU may write concurrently (plain dwords).
        unsafe { self.ptr.add(i).read_volatile() }
    }

    fn get_u64(&self, i: usize) -> u64 {
        assert!(i.is_multiple_of(2) && i + 1 < self.len);
        // SAFETY: in bounds; the memory is 8-byte aligned (`owned`, or the
        // page-aligned memory of `raw`) and `i` is even.
        unsafe { self.ptr.add(i).cast::<u64>().read_volatile() }
    }

    fn set(&mut self, i: usize, v: u32) {
        assert!(i < self.len);
        // SAFETY: as above.
        unsafe { self.ptr.add(i).write_volatile(v) }
    }

    /// Dwords `i` and `i + 1` in one store (`i` even: 8-byte aligned, so a
    /// GPU load of the pair sees the old value or the new, never half).
    fn set_u64(&mut self, i: usize, v: u64) {
        assert!(i % 2 == 0 && i + 1 < self.len);
        // SAFETY: in bounds; the memory is 8-byte aligned (`owned`, or the
        // page-aligned memory of `raw`) and `i` is even.
        unsafe { self.ptr.add(i).cast::<u64>().write_volatile(v) }
    }

    /// For tests: what the GPU would write.
    #[cfg(test)]
    pub(crate) fn gpu_store(&mut self, i: usize, v: u32) {
        self.set(i, v);
    }
}

/// A slot of the run: a buffer view of `len` bytes at `gpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) gpu: u64,
    /// 0: the sentinel (bounds 0: reads zeros, writes dropped).
    pub(crate) len: u64,
}

/// Slots of one heap's run to write: `slots[k]` goes to run slot `from + k`
/// (run slot 0 is the null view, `n` is view `n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RunWrite {
    pub(crate) generation: u64,
    pub(crate) from: u32,
    pub(crate) slots: Vec<Slot>,
}

struct View<S> {
    start: u64,
    len: u64,
    gpu: u64,
    /// Keeps the wrapper alive across guest remaps.
    _span: Option<S>,
    pages: std::collections::BTreeSet<u64>,
}

pub(crate) struct Directory<S> {
    pub(crate) directory: Words,
    pub(crate) faults: Words,
    sentinel: u64,
    /// View `n` is `views[n - 1]`.
    views: Vec<View<S>>,
    windows: BTreeMap<(u64, u64), u32>,
    vacant: Vec<usize>,
    /// Per heap: run slots written (from 0), for `generation`.
    written: HashMap<usize, u32>,
    generation: u64,
    /// Pages found uncommitted this frame (not asked again until the next).
    refused: HashMap<u64, Miss>,
    frame: Option<u64>,
    pub(crate) stats: Stats,
}

impl<S> Directory<S> {
    /// `directory`: `2 * MEMORY_PAGES` dwords; `faults`: `MEMORY_FAULTS`;
    /// `sentinel`: the GPU address of a zero-filled resident buffer.
    pub(crate) fn new(directory: Words, faults: Words, sentinel: u64) -> Self {
        assert!(directory.len >= 2 * MEMORY_PAGES as usize);
        assert!(faults.len >= MEMORY_FAULTS as usize);
        assert_ne!(sentinel, 0);
        Self {
            directory,
            faults,
            sentinel,
            views: Vec::new(),
            windows: BTreeMap::new(),
            vacant: Vec::new(),
            written: HashMap::new(),
            generation: 0,
            refused: HashMap::new(),
            frame: None,
            stats: Stats::default(),
        }
    }

    pub(crate) fn views(&self) -> usize {
        self.windows.len()
    }

    /// The directory entry of `page`: (view number, byte offset).
    pub(crate) fn entry(&self, page: u64) -> (u32, u32) {
        let at = 2 * page as usize;
        (self.directory.get(at), self.directory.get(at + 1))
    }

    fn set_entry(&mut self, page: u64, view: u32, offset: u32) {
        let (old, _) = self.entry(page);
        if old != 0 {
            self.views[old as usize - 1].pages.remove(&page);
        }
        if view != 0 {
            self.views[view as usize - 1].pages.insert(page);
        }
        self.directory.set_u64(2 * page as usize, u64::from(view) | (u64::from(offset) << 32));
    }

    pub(crate) fn overlaps(&self, at: u64, len: u64) -> bool {
        let end = at.saturating_add(len);
        len != 0 && self.windows.keys().any(|&(start, stop)| start < end && at < stop)
    }

    /// Evict overlapping backing windows, including all guest aliases that
    /// currently refer to them. Existing heap runs must be rewritten.
    pub(crate) fn evict(&mut self, at: u64, len: u64) -> Vec<S> {
        let end = at.saturating_add(len);
        let mut removed = Vec::new();
        self.windows.retain(|&(start, stop), &mut n| {
            if start < end && at < stop {
                let view = &mut self.views[n as usize - 1];
                for page in std::mem::take(&mut view.pages) {
                    self.directory.set_u64(2 * page as usize, 0);
                }
                removed.extend(view._span.take());
                self.vacant.push(n as usize - 1);
                false
            } else {
                true
            }
        });
        self.refused.retain(|&page, _| page * PAGE >= end || page * PAGE + PAGE <= at);
        if !removed.is_empty() {
            self.generation += 1;
            self.written.clear();
        }
        removed
    }

    /// Before the dispatches of frame `frame`: a new frame takes the faults
    /// shaders left since the last look. True when the frame changed.
    pub(crate) fn begin(&mut self, title: &mut impl Title<Span = S>, frame: u64) -> bool {
        if self.frame == Some(frame) {
            return false;
        }
        self.frame = Some(frame);
        self.refused.clear();
        self.take_faults(title);
        true
    }

    /// What a dispatch's root arguments name (`addresses`: its root views,
    /// `constants`: its root constants) gets views.
    pub(crate) fn name_all(&mut self, title: &mut impl Title<Span = S>, addresses: &[u64], constants: &[u32]) {
        for address in named(addresses, constants) {
            self.name(title, address);
        }
    }

    /// The window around `address` and the one after it.
    pub(crate) fn name(&mut self, title: &mut impl Title<Span = S>, address: u64) -> Mapped {
        let outcome = self.map(title, address);
        self.stats.named(outcome);
        if address != 0 && outcome != Mapped::Miss(Miss::Host)
            && let Some(next) = (address & !(WINDOW - 1)).checked_add(WINDOW)
        {
            self.map(title, next);
        }
        outcome
    }

    /// A view of the committed memory of `address`'s window from its page
    /// on (from the window's start where that is committed through the
    /// page), its pages entered in the directory where they have none yet.
    pub(crate) fn map(&mut self, title: &mut impl Title<Span = S>, address: u64) -> Mapped {
        if address == 0 {
            return Mapped::Miss(Miss::Null);
        }
        let page = address / PAGE;
        if page >= LAST {
            return Mapped::Miss(Miss::OutOfRange);
        }
        let from_page = page * PAGE;
        let range = title.resolve(from_page, PAGE);
        let (backing, lo, hi, alias) = match range {
            TitleRange::Host | TitleRange::Remappable | TitleRange::Guest { .. } => {
                self.set_entry(page, 0, 0);
                return Mapped::Miss(if range == TitleRange::Host { Miss::Host } else { Miss::Uncommitted });
            }
            TitleRange::Direct { start, end } => (from_page, start, end.min(LAST * PAGE), false),
            TitleRange::Alias { address, start, end } => (address, start, end, true),
        };
        let (n, offset) = self.entry(page);
        if n != 0 {
            let view = &self.views[n as usize - 1];
            if view.start + u64::from(offset) == backing && lo <= view.start && view.start + view.len <= hi {
                return Mapped::Already;
            }
            self.set_entry(page, 0, 0);
        }
        if let Some(&why) = self.refused.get(&page) {
            return Mapped::Miss(why);
        }
        let window = (backing & !(WINDOW - 1)).max(lo.next_multiple_of(PAGE));
        let limit = (backing & !(WINDOW - 1)).saturating_add(WINDOW).min(hi & !(PAGE - 1));
        let whole = title.committed(window, limit - window);
        let (start, len) = if window + whole >= backing + PAGE {
            (window, whole)
        } else {
            (backing, title.committed(backing, limit - backing))
        };
        let len = len & !(PAGE - 1);
        if len < PAGE {
            self.refused.insert(page, Miss::Uncommitted);
            return Mapped::Miss(Miss::Uncommitted);
        }
        let previous = self.windows.range(..=(backing, u64::MAX)).rev()
            .take_while(|((s, _), _)| *s >= window)
            .find(|((s, e), _)| *s <= backing && backing + PAGE <= *e && *e <= limit)
            .map(|(_, &n)| n);
        let (n, outcome) = if let Some(n) = previous {
            (n, Mapped::Already)
        } else {
            let vacant = self.vacant.last().copied();
            if vacant.is_none() && self.views.len() as u32 >= COPIES {
                static FULL: std::sync::Once = std::sync::Once::new();
                FULL.call_once(|| tracing::warn!(COPIES, "Metal: title memory by address: every view number is taken; further pages read 0"));
                return Mapped::Miss(Miss::Full);
            }
            let wrapped = if alias {
                title.wrap_alias(start, len, lo, hi)
            } else {
                title.wrap(start, len)
            };
            let Some((span, gpu)) = wrapped else {
                self.refused.insert(page, Miss::WrapRefused);
                return Mapped::Miss(Miss::WrapRefused);
            };
            let view = View { start, len, gpu, _span: Some(span), pages: Default::default() };
            let n = if let Some(i) = vacant {
                self.vacant.pop();
                self.views[i] = view;
                self.generation += 1;
                self.written.clear();
                i as u32 + 1
            } else {
                self.views.push(view);
                self.views.len() as u32
            };
            self.windows.insert((start, start + len), n);
            self.stats.views += 1;
            (n, Mapped::New(n))
        };

        let (view_start, view_len) = {
            let v = &self.views[n as usize - 1];
            (v.start, v.len)
        };
        let (guest_start, guest_end) = if alias {
            let guest_window = from_page & !(WINDOW - 1);
            (guest_window, guest_window + WINDOW)
        } else {
            (view_start, view_start + view_len)
        };
        for p in guest_start / PAGE..(guest_end / PAGE).min(LAST) {
            let at = 2 * p as usize;
            if self.directory.get(at) != 0 {
                continue;
            }
            let resolved = if alias {
                match title.resolve(p * PAGE, PAGE) {
                    TitleRange::Alias { address, .. } => address,
                    _ => continue,
                }
            } else {
                p * PAGE
            };
            if resolved >= view_start && resolved + PAGE <= view_start + view_len {
                self.set_entry(p, n, (resolved - view_start) as u32);
                self.stats.pages += 1;
            }
        }
        outcome
    }

    /// The pages shaders found without a view since the last look: their
    /// views are made now, for the frames to come.
    fn take_faults(&mut self, title: &mut impl Title<Span = S>) {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            let page = self.faults.get(i);
            if page != 0 {
                pages.push(page);
                // A number the GPU writes again now is seen next frame.
                self.faults.set(i, 0);
            }
        }
        let first = pages.first().copied();
        let before = self.stats;
        for page in pages {
            let outcome = self.map(title, u64::from(page) * PAGE);
            self.stats.fault(outcome);
        }
        if let Some(first) = first {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50 {
                tracing::warn!(
                    pages = self.stats.fault_pages - before.fault_pages,
                    resolved = self.stats.fault_resolved - before.fault_resolved,
                    late = self.stats.fault_late - before.fault_late,
                    null = self.stats.fault_null - before.fault_null,
                    unresolved = self.stats.fault_unresolved - before.fault_unresolved,
                    first = format_args!("{:#x}", u64::from(first) * PAGE),
                    views = self.views.len(),
                    "Metal: title memory by address: shaders touched pages without a view (those accesses read 0 or were dropped)"
                );
            }
        }
    }

    /// Repoint affected guest entries at existing stable alias views. A
    /// page whose alias has no view yet stays empty until it is named.
    pub(crate) fn remapped(&mut self, title: &impl Title<Span = S>, at: u64, len: u64) -> usize {
        self.stats.remaps += 1;
        let first = (at / PAGE).min(LAST);
        let end = at.saturating_add(len).div_ceil(PAGE).min(LAST);
        let mut changed = 0;
        for p in first..end {
            self.refused.remove(&p);
            let entry = match title.resolve(p * PAGE, PAGE) {
                TitleRange::Alias { address, start, end } => {
                    let window = (address & !(WINDOW - 1)).max(start);
                    self.windows.range(..=(address, u64::MAX)).rev()
                        .take_while(|((s, _), _)| *s >= window)
                        .find(|((_, e), _)| address + PAGE <= *e && *e <= end)
                        .map_or((0, 0), |(&(s, _), &n)| (n, (address - s) as u32))
                }
                _ => (0, 0),
            };
            if self.entry(p) != entry {
                self.set_entry(p, entry.0, entry.1);
                changed += 1;
            }
        }
        changed
    }

    fn slot(&self, n: u32) -> Slot {
        match n.checked_sub(1).and_then(|i| self.views.get(i as usize)) {
            Some(v) if v._span.is_some() => Slot { gpu: v.gpu, len: v.len },
            _ => Slot { gpu: self.sentinel, len: 0 },
        }
    }

    /// The slots of `heap`'s run not written yet.
    pub(crate) fn run(&self, heap: usize) -> RunWrite {
        let from = self.written.get(&heap).copied().unwrap_or(0);
        let until = self.views.len() as u32 + 1;
        RunWrite { generation: self.generation, from, slots: (from..until).map(|n| self.slot(n)).collect() }
    }

    /// `write` is in `heap`'s run now.
    pub(crate) fn written(&mut self, heap: usize, write: &RunWrite) {
        if write.generation != self.generation {
            return;
        }
        let done = write.from + write.slots.len() as u32;
        let at = self.written.entry(heap).or_insert(0);
        *at = (*at).max(done);
    }
}

/// The tables of a title view heap that shaders read by heap index, in
/// memory the GPU reads in place:
///
/// - `SLOT_VIEW_ADDRESSES`: two dwords per slot, the title address of the
///   buffer view there (0: none, or not a buffer); the entry of slot
///   `count`, where shaders clamp the index (`USER_VIEW_COUNT`), stays 0;
/// - `SLOT_STRIDES`, from [`ViewTables::strides_at`]: `SLOT_STRIDES_COUNT`
///   dwords, the buffer stride and integer kind or null texture marker
///   followed by the same number of minimum LOD clamps in 256ths of a mip.
///
/// A slot's entries are written with its heap entry (under the heaps lock),
/// so a shader finds what the descriptor it reads says.
pub(crate) struct ViewTables {
    words: Words,
    count: u32,
    /// W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT`: each slot whose address
    /// or stride words change is marked in its heap's write-through cells.
    wt: super::metal_lockfree_facts::FactsSink,
}

impl ViewTables {
    /// Where slot `index`'s address word lies, for a prefetch hint only
    /// (never read through); none past the tables.
    pub(crate) fn address_hint(&self, index: u32) -> Option<*const u8> {
        (index < self.count).then(|| self.words.ptr.cast_const().wrapping_add(2 * index as usize).cast())
    }

    /// Byte offset of the strides: after the addresses, on a page.
    pub(crate) fn strides_at(count: u32) -> usize {
        ((count as usize + 1) * 8).next_multiple_of(PAGE as usize)
    }

    /// Bytes of the tables of a heap of `count` slots.
    pub(crate) fn bytes(count: u32) -> usize {
        Self::strides_at(count) + SLOT_STRIDES_COUNT as usize * 8
    }

    /// `words`: zeroed, [`Self::bytes`] long.
    pub(crate) fn new(words: Words, count: u32) -> Self {
        assert!(words.len * 4 >= Self::bytes(count));
        Self { words, count, wt: Default::default() }
    }

    /// W12-238: from now on each changed slot is marked in `wt`.
    pub(crate) fn mark_into(&mut self, wt: super::metal_lockfree_facts::FactsSink) {
        self.wt = wt;
    }

    /// Title slot `index` holds a buffer view at `address` (0: none) of
    /// `stride` (with its kind bits; 0: none).
    pub(crate) fn set(&mut self, index: u32, address: u64, stride: u32) {
        if index >= self.count {
            return;
        }
        self.wt.mark(index);
        self.words.set_u64(2 * index as usize, address);
        if index < SLOT_STRIDES_COUNT {
            self.words.set(Self::strides_at(self.count) / 4 + index as usize, stride);
        }
    }

    pub(crate) fn min_lod_word(min_lod: f32) -> u32 {
        (min_lod * VIEW_MIN_LOD_STEPS as f32).round() as u32
    }

    pub(crate) fn set_min_lod(&mut self, index: u32, min_lod: f32) {
        if index < self.count.min(SLOT_STRIDES_COUNT) {
            let at = Self::strides_at(self.count) / 4 + SLOT_STRIDES_COUNT as usize + index as usize;
            self.words.set(at, Self::min_lod_word(min_lod));
        }
    }

    /// Like [`Self::set`], writing each coherent word only when its stored
    /// value differs. Returns `true` if any word was written.
    pub(crate) fn set_if_changed(&mut self, index: u32, address: u64, stride: u32) -> bool {
        if index >= self.count {
            return false;
        }
        let mut wrote = false;
        let addr_at = 2 * index as usize;
        if self.words.get_u64(addr_at) != address {
            self.words.set_u64(addr_at, address);
            wrote = true;
        }
        if index < SLOT_STRIDES_COUNT {
            let stride_at = Self::strides_at(self.count) / 4 + index as usize;
            if self.words.get(stride_at) != stride {
                self.words.set(stride_at, stride);
                wrote = true;
            }
        }
        if wrote {
            self.wt.mark(index);
        }
        wrote
    }

    /// Like [`Self::set_min_lod`], writing only when the stored clamp word
    /// differs. Returns `true` if the word was written.
    pub(crate) fn set_min_lod_if_changed(&mut self, index: u32, min_lod: f32) -> bool {
        if index < self.count.min(SLOT_STRIDES_COUNT) {
            let at = Self::strides_at(self.count) / 4 + SLOT_STRIDES_COUNT as usize + index as usize;
            let word = Self::min_lod_word(min_lod);
            if self.words.get(at) != word {
                self.words.set(at, word);
                return true;
            }
        }
        false
    }

    /// The raw minimum LOD word for slot `index` (`0` when out of range).
    #[cfg(test)]
    pub(crate) fn get_min_lod_raw(&self, index: u32) -> u32 {
        if index < self.count.min(SLOT_STRIDES_COUNT) {
            let at = Self::strides_at(self.count) / 4 + SLOT_STRIDES_COUNT as usize + index as usize;
            self.words.get(at)
        } else {
            0
        }
    }

    /// What slot `index` holds: its address and stride.
    pub(crate) fn get(&self, index: u32) -> (u64, u32) {
        if index >= self.count {
            return (0, 0);
        }
        let address = self.words.get_u64(2 * index as usize);
        let stride = if index < SLOT_STRIDES_COUNT { self.words.get(Self::strides_at(self.count) / 4 + index as usize) } else { 0 };
        (address, stride)
    }

    pub(crate) fn get_min_lod_word(&self, index: u32) -> u32 {
        if index < self.count.min(SLOT_STRIDES_COUNT) {
            let at = Self::strides_at(self.count) / 4 + SLOT_STRIDES_COUNT as usize + index as usize;
            self.words.get(at)
        } else {
            0
        }
    }

    /// Current `(address, stride, min_lod_word)` stored for `index`.
    pub(crate) fn snapshot(&self, index: u32) -> (u64, u32, u32) {
        let (address, stride) = self.get(index);
        (address, stride, self.get_min_lod_word(index))
    }

    /// Expected `(address, stride, min_lod_word)` after [`Self::set`] and
    /// [`Self::set_min_lod`] on this table (respecting `count` and `SLOT_STRIDES_COUNT`).
    pub(crate) fn expected(&self, index: u32, address: u64, stride: u32, min_lod: f32) -> (u64, u32, u32) {
        if index >= self.count {
            return (0, 0, 0);
        }
        if index < SLOT_STRIDES_COUNT {
            (address, stride, Self::min_lod_word(min_lod))
        } else {
            (address, 0, 0)
        }
    }

    /// What a dispatch binds, the tables being at GPU address `gpu`.
    pub(crate) fn roots(&self, gpu: u64) -> TableRoots {
        TableRoots { addresses: gpu, strides: gpu + Self::strides_at(self.count) as u64, count: self.count }
    }
}

/// What a dispatch binds for its view tables ([`ViewTables`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableRoots {
    /// GPU address of the view addresses (root SRV `SLOT_VIEW_ADDRESSES`).
    pub(crate) addresses: u64,
    /// GPU address of the strides (root SRV `SLOT_STRIDES`).
    pub(crate) strides: u64,
    /// The title's view count (user-data `USER_VIEW_COUNT`).
    pub(crate) count: u32,
}

impl TableRoots {
    /// The address bound at root SRV `slot`, when it is one of the tables.
    pub(crate) fn root(&self, slot: u8) -> Option<u64> {
        match slot {
            SLOT_VIEW_ADDRESSES => Some(self.addresses),
            SLOT_STRIDES => Some(self.strides),
            _ => None,
        }
    }
}

/// Whether a translated shader reads a view heap's tables by number.
pub(crate) fn wants_tables(root_srvs: &[u8]) -> bool {
    root_srvs.iter().any(|&s| s == SLOT_STRIDES || s == SLOT_VIEW_ADDRESSES)
}

/// Whether a translated shader needs the bound view heap's title count:
/// it clamps title view indices to it, or reads the view tables.
pub(crate) fn wants_count(root_srvs: &[u8], user_data: impl IntoIterator<Item = RootType>) -> bool {
    wants_tables(root_srvs) || user_data.into_iter().any(|r| r == RootType::Other(USER_VIEW_COUNT))
}

/// With the heap index clamp on (unless `VICTORY_METAL_HEAP_INDEX_CLAMP=0`), logs view heap `heap` of
/// `count` title slots the first time a shader that clamps title view
/// indices (`USER_VIEW_COUNT` in `user_data`) binds it (`logged`: the heap's
/// flag). Whether this call logged it.
pub(crate) fn note_index_clamp(
    logged: &std::sync::atomic::AtomicBool, on: bool, heap: usize, count: u32, user_data: impl IntoIterator<Item = RootType>,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !on || logged.load(Relaxed) || !user_data.into_iter().any(|r| r == RootType::Other(USER_VIEW_COUNT)) || logged.swap(true, Relaxed) {
        return false;
    }
    let capacity = HeapLayout::new(count, super::metal_views::HALF_TWINS).map(HeapLayout::capacity);
    tracing::info!(
        heap = format_args!("{heap:#x}"),
        clamp_slot = count,
        capacity,
        "Metal: heap index clamp armed: computed title view indices past the clamp slot read it"
    );
    true
}

/// The addresses a dispatch's root arguments name: each root view, each
/// pair of root constants that is a title address (low dword, then bits 32
/// to 39), and each root constant that is one in 256-byte units (as
/// `crate::memory`).
pub(crate) fn named(addresses: &[u64], constants: &[u32]) -> Vec<u64> {
    let mut out: Vec<u64> = addresses.iter().copied().filter(|&a| a != 0).collect();
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0xFF).contains(&high)
            && c >= 0x1_0000
        {
            out.push(u64::from(c) | u64::from(high) << 32);
        }
        if c >= 0x0100_0000 {
            out.push(u64::from(c) << 8);
        }
    }
    out
}

#[cfg(windows)]
pub(crate) use glue::{HeapTables, MetalMemory};

#[cfg(windows)]
mod glue {
    use std::sync::{Mutex, OnceLock};

    use victory_metal::chunks::Chunks;
    use victory_metal::{Buffer, Device};

    use super::{Directory, MEMORY_FAULTS, MEMORY_PAGES, SENTINEL_BYTES, Title, ViewTables, Words};

    /// Memory of our own, zeroed, wrapped for the GPU (never freed).
    struct Own {
        buffer: Buffer,
        ptr: *mut u32,
        bytes: usize,
    }

    // SAFETY: the pointer is into memory never freed; access goes through
    // `Words` under the directory lock.
    unsafe impl Send for Own {}
    unsafe impl Sync for Own {}

    impl Own {
        fn new(device: &Device, chunks: &Mutex<Chunks>, bytes: usize) -> Option<Self> {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            let bytes = bytes.next_multiple_of(64 << 10);
            // SAFETY: a fresh allocation, zeroed, never freed.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if mem.is_null() {
                return None;
            }
            // SAFETY: as above.
            let buffer = unsafe { device.wrap(mem, bytes as u64) }.ok()?;
            // Resident before any GPU use: added and committed now (the raw
            // lock: callers may hold the directory lock).
            let c = chunks.lock().unwrap_or_else(|e| e.into_inner());
            c.residency().add(&[buffer.residency_allocation()]);
            Some(Self { buffer, ptr: mem.cast(), bytes })
        }
    }

    struct Buffers {
        directory: Own,
        faults: Own,
    }

    /// Title memory through the backend's no-copy wrappers.
    pub(crate) struct TitleChunks<'a>(&'a Mutex<Chunks>);

    impl Title for TitleChunks<'_> {
        type Span = Buffer;

        fn committed(&mut self, va: u64, max: u64) -> u64 {
            victory_metal::chunks::committed_extent(va, max)
        }

        fn resolve(&self, va: u64, len: u64) -> super::TitleRange {
            crate::backend::title_memory::title_memory_resolve(va, len)
        }

        fn wrap_alias(&mut self, va: u64, len: u64, start: u64, end: u64) -> Option<(Buffer, u64)> {
            let (buffer, offset) = Chunks::alias_buffer_shared(self.0, va, len, start, end)?;
            let gpu = buffer.gpu_address + offset;
            Some((buffer, gpu))
        }

        fn wrap(&mut self, va: u64, len: u64) -> Option<(Buffer, u64)> {
            // Raw lock: pending remaps are applied by `MetalBackend::chunks`
            // only, which takes the directory lock first. `window_buffer`
            // adds a new wrapper to the residency set and commits it.
            let (buffer, offset) = {
                let provenance = self.resolve(va, len);
                let (start, end) = Chunks::window_lock_range(va, len, provenance)?;
                let _mapping = super::try_read_guest_window(
                    provenance, (start, end), None, crate::watch::title_memory_reading_now,
                ).ok()?;
                let generation = crate::descriptor::SlotMemory::for_range(start, end - start);
                Chunks::window_buffer_shared(self.0, va, len, provenance, || self.resolve(va, len) == provenance
                    && crate::descriptor::SlotMemory::for_range(start, end - start) == generation)?
            };
            let gpu = buffer.gpu_address + offset;
            crate::backend::metal_dual_name::at(crate::backend::metal_dual_name::Site::Catalogue, true,
                || crate::backend::metal_dual_name::note_resolved(va, len, gpu));
            Some((buffer, gpu))
        }
    }

    /// The backend's memory directory. Lock order: directory, then chunks;
    /// the heaps lock is never taken while the directory lock is held.
    #[derive(Default)]
    pub(crate) struct MetalMemory {
        sentinel: OnceLock<Option<Own>>,
        buffers: OnceLock<Option<Buffers>>,
        /// [`MetalMemory::blind`]'s, made on first use.
        blind: OnceLock<Option<Buffers>>,
        /// [`MetalMemory::const_window_faults`]'s, made on first use.
        window_faults: OnceLock<Option<Own>>,
        /// [`MetalMemory::const_window_zero`]'s, made on first use.
        window_zero: OnceLock<Option<Own>>,
        directory: Mutex<Option<Directory<Buffer>>>,
    }

    /// A view heap's [`ViewTables`] and the resident buffer they are in.
    pub(crate) struct HeapTables {
        pub(crate) tables: ViewTables,
        pub(crate) buffer: Buffer,
    }

    impl HeapTables {
        /// Zeroed tables of a heap of `count` slots, resident before any
        /// GPU use (the caller may hold the heaps lock, not the chunks lock).
        pub(crate) fn new(device: &Device, chunks: &Mutex<Chunks>, count: u32) -> Option<Self> {
            let own = Own::new(device, chunks, ViewTables::bytes(count))?;
            // SAFETY: memory of our own, never freed, of this size.
            let words = unsafe { Words::raw(own.ptr, own.bytes / 4) };
            Some(Self { tables: ViewTables::new(words, count), buffer: own.buffer })
        }
    }

    impl MetalMemory {
        pub(crate) fn overlaps(&self, at: u64, len: u64) -> bool {
            self.directory.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
                .is_some_and(|d| d.overlaps(at, len))
        }

        pub(crate) fn evict(&self, at: u64, len: u64) -> Vec<Buffer> {
            self.directory.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
                .map_or_else(Vec::new, |d| d.evict(at, len))
        }

        /// The zero-filled resident buffer empty run slots name.
        pub(crate) fn sentinel(&self, device: &Device, chunks: &Mutex<Chunks>) -> Option<u64> {
            self.sentinel
                .get_or_init(|| Own::new(device, chunks, SENTINEL_BYTES as usize))
                .as_ref()
                .map(|o| o.buffer.gpu_address)
        }

        /// The constant windows' shadow counters (root UAV
        /// `SLOT_CONST_WINDOW_FAULTS`, `metal_const_window`): its GPU address.
        pub(crate) fn const_window_faults(&self, device: &Device, chunks: &Mutex<Chunks>) -> Option<u64> {
            self.window_faults
                .get_or_init(|| Own::new(device, chunks, 16))
                .as_ref()
                .map(|o| o.buffer.gpu_address)
        }

        /// The constant windows' zero buffer (`metal_const_window`): its GPU
        /// address. Zeroed, resident, never written and never in the
        /// directory (unlike [`MetalMemory::sentinel`], which unchecked global
        /// stores reach): bound only to root CBVs, as constant memory.
        pub(crate) fn const_window_zero(&self, device: &Device, chunks: &Mutex<Chunks>) -> Option<u64> {
            const BYTES: u64 = crate::backend::metal_const_window::ZERO_BYTES;
            self.window_zero
                .get_or_init(|| Own::new(device, chunks, BYTES as usize).filter(|own| own.bytes as u64 >= BYTES))
                .as_ref()
                .map(|o| o.buffer.gpu_address)
        }

        /// The shadow counters' first two words (mismatched loads, windows'
        /// bits), once the buffer exists.
        pub(crate) fn const_window_fault_words(&self) -> Option<[u32; 2]> {
            let own = self.window_faults.get()?.as_ref()?;
            // SAFETY: memory of our own, never freed, at least 64 KiB; the GPU
            // only adds to these words.
            Some([0, 1].map(|k| unsafe { own.ptr.add(k).read_volatile() }))
        }

        /// A directory of its own with no page (every lookup the null view)
        /// and a faults list nobody reads: what a program that may not see
        /// title memory binds while others see it
        /// (`metal_rt::Sight::Blind`). Its directory's and faults' GPU
        /// addresses.
        pub(crate) fn blind(&self, device: &Device, chunks: &Mutex<Chunks>) -> Option<(u64, u64)> {
            let b = self
                .blind
                .get_or_init(|| {
                    Some(Buffers {
                        directory: Own::new(device, chunks, MEMORY_PAGES as usize * 8)?,
                        faults: Own::new(device, chunks, MEMORY_FAULTS as usize * 4)?,
                    })
                })
                .as_ref()?;
            Some((b.directory.buffer.gpu_address, b.faults.buffer.gpu_address))
        }

        /// `f` under the directory lock (the directory made on first use),
        /// with title memory; also the directory's and faults' GPU
        /// addresses. `None` if the buffers could not be made.
        pub(crate) fn with<R>(
            &self,
            device: &Device,
            chunks: &Mutex<Chunks>,
            f: impl FnOnce(&mut Directory<Buffer>, &mut TitleChunks<'_>) -> R,
        ) -> Option<(R, u64, u64)> {
            let sentinel = self.sentinel(device, chunks)?;
            let buffers = self
                .buffers
                .get_or_init(|| {
                    Some(Buffers {
                        directory: Own::new(device, chunks, MEMORY_PAGES as usize * 8)?,
                        faults: Own::new(device, chunks, MEMORY_FAULTS as usize * 4)?,
                    })
                })
                .as_ref()?;
            let mut guard = self.directory.lock().unwrap_or_else(|e| e.into_inner());
            let d = guard.get_or_insert_with(|| {
                // SAFETY: memory of our own, never freed, of these sizes.
                let (dir, faults) = unsafe {
                    (
                        Words::raw(buffers.directory.ptr, buffers.directory.bytes / 4),
                        Words::raw(buffers.faults.ptr, buffers.faults.bytes / 4),
                    )
                };
                Directory::new(dir, faults, sentinel)
            });
            let mut title = TitleChunks(chunks);
            for (at, len) in crate::backend::metal::take_title_memory_changes() {
                d.remapped(&title, at, len);
            }
            let r = f(d, &mut title);
            Some((r, buffers.directory.buffer.gpu_address, buffers.faults.buffer.gpu_address))
        }
    }
}

#[cfg(test)]
#[path = "metal_memory_tests.rs"]
mod tests;
