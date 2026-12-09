//! Title reservations whose 64 KiB pages the runtime points at physical
//! pages itself, from the host side (xmem).
//! Wine keeps one committed view for each such reservation and never learns
//! what its pages show, so its `VirtualQuery` calls every page committed.
//! The runtime's own questions about these ranges are answered here instead
//! ([`virtual_query`]), from one table per reservation ([`HostPages`]):
//! written by xmem under its page records, read without a lock.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// The pages the tables count.
pub const PAGE: usize = 64 << 10;

/// What a page of a host-mapped reservation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Reserved, showing nothing: an access faults.
    Hole,
    /// Shows a physical page.
    Mapped,
    /// Released by the title (a piece it split off and freed).
    Free,
}

/// A table entry: [`HOLE`], [`FREE`], or the host address of the page shown
/// (a 64 KiB aligned address in a section's alias, never 0 or 1).
const HOLE: u64 = 0;
const FREE: u64 = 1;

/// How many pages one answer looks at, at most: an answer about a large
/// run ends early and the caller asks again from there, as it would at the
/// end of any region.
const SCAN: usize = 1024;

/// A run of pages of one state, `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub start: usize,
    pub end: usize,
    pub state: State,
}

/// One reservation's pages.
pub struct HostPages {
    base: usize,
    pages: Box<[AtomicU64]>,
    /// Where the title split the reservation as it would a placeholder
    /// (`VirtualFree` with `MEM_PRESERVE_PLACEHOLDER`): the starts of its
    /// pieces other than `base`.
    pieces: Mutex<BTreeSet<usize>>,
}

impl HostPages {
    /// `len` bytes at `base`, all holes; both 64 KiB multiples.
    pub fn new(base: usize, len: usize) -> Self {
        assert!(base.is_multiple_of(PAGE) && len.is_multiple_of(PAGE) && len > 0);
        Self {
            base,
            pages: (0..len / PAGE).map(|_| AtomicU64::new(HOLE)).collect(),
            pieces: Mutex::new(BTreeSet::new()),
        }
    }

    pub fn base(&self) -> usize {
        self.base
    }

    pub fn len(&self) -> usize {
        self.pages.len() * PAGE
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn end(&self) -> usize {
        self.base + self.len()
    }

    pub fn contains(&self, at: usize) -> bool {
        (self.base..self.end()).contains(&at)
    }

    fn index(&self, at: usize) -> usize {
        assert!(self.contains(at), "{at:#x} outside the host-mapped reservation at {:#x}", self.base);
        (at - self.base) / PAGE
    }

    fn pages_of(&self, at: usize, len: usize) -> std::ops::Range<usize> {
        let first = self.index(at);
        let n = len.div_ceil(PAGE);
        assert!(first + n <= self.pages.len(), "range past the host-mapped reservation at {:#x}", self.base);
        first..first + n
    }

    fn decode(word: u64) -> State {
        match word {
            HOLE => State::Hole,
            FREE => State::Free,
            _ => State::Mapped,
        }
    }

    pub fn state(&self, at: usize) -> State {
        Self::decode(self.pages[self.index(at)].load(Ordering::Acquire))
    }

    /// The host address of what the page at `at` shows, if it shows a page.
    pub fn shows(&self, at: usize) -> Option<usize> {
        let word = self.pages[self.index(at)].load(Ordering::Acquire);
        (Self::decode(word) == State::Mapped).then_some(word as usize)
    }

    /// `[at, at + len)` shows the consecutive pages from `source` on.
    pub fn set_mapped(&self, at: usize, len: usize, source: usize) {
        assert!(source.is_multiple_of(PAGE) && source != 0);
        for (k, i) in self.pages_of(at, len).enumerate() {
            self.pages[i].store((source + k * PAGE) as u64, Ordering::Release);
        }
    }

    /// `[at, at + len)` shows nothing.
    pub fn set_hole(&self, at: usize, len: usize) {
        for i in self.pages_of(at, len) {
            self.pages[i].store(HOLE, Ordering::Release);
        }
    }

    /// `[at, at + len)` was released.
    pub fn set_free(&self, at: usize, len: usize) {
        for i in self.pages_of(at, len) {
            self.pages[i].store(FREE, Ordering::Release);
        }
    }

    pub fn all_free(&self) -> bool {
        self.pages.iter().all(|p| p.load(Ordering::Acquire) == FREE)
    }

    /// The pages around `at` of its state: from `at` (rounded down to a
    /// page) on, at most [`SCAN`] pages.
    pub fn region(&self, at: usize) -> Region {
        let first = self.index(at);
        let state = Self::decode(self.pages[first].load(Ordering::Acquire));
        let last = (first + SCAN).min(self.pages.len());
        let n = 1 + self.pages[first + 1..last]
            .iter()
            .take_while(|p| Self::decode(p.load(Ordering::Acquire)) == state)
            .count();
        Region { start: self.base + first * PAGE, end: self.base + (first + n) * PAGE, state }
    }

    /// Of the ranges `pending`, the pages that are holes now, as runs of
    /// consecutive pages in address order: what is left to make
    /// unreachable on the host once the pages of a call that are mapped
    /// again have been.
    pub fn holes(&self, pending: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut pages: Vec<usize> = pending
            .iter()
            .flat_map(|&(at, len)| self.pages_of(at, len))
            .filter(|&i| self.pages[i].load(Ordering::Acquire) == HOLE)
            .collect();
        pages.sort_unstable();
        pages.dedup();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for i in pages {
            let at = self.base + i * PAGE;
            match runs.last_mut() {
                Some((start, len)) if *start + *len == at => *len += PAGE,
                _ => runs.push((at, PAGE)),
            }
        }
        runs
    }

    /// The title split `[at, at + len)` off as a piece of its own.
    pub fn split(&self, at: usize, len: usize) {
        let mut pieces = self.pieces.lock().unwrap_or_else(|e| e.into_inner());
        for edge in [at, at + len] {
            if edge > self.base && edge < self.end() {
                pieces.insert(edge);
            }
        }
    }

    /// The title joined the pieces in `[at, at + len)` again.
    pub fn coalesce(&self, at: usize, len: usize) {
        let mut pieces = self.pieces.lock().unwrap_or_else(|e| e.into_inner());
        let inner: Vec<usize> = pieces.range(at + 1..at + len).copied().collect();
        for edge in inner {
            pieces.remove(&edge);
        }
    }

    /// Where the piece starting at `at` ends.
    pub fn piece_end(&self, at: usize) -> usize {
        let pieces = self.pieces.lock().unwrap_or_else(|e| e.into_inner());
        pieces.range(at + 1..).next().copied().unwrap_or(self.end())
    }

    /// Whether the title never split the reservation.
    pub fn whole(&self) -> bool {
        self.pieces.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
}

/// Events at the edge of host-mapped reservations, since the start, for
/// xmem's view census (`VICTORY_VM_CENSUS=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A no-copy wrapper refused because its range holds a hole of a
    /// host-mapped reservation (the GPU side's mapping probe).
    WrapRefusedHole,
    /// A guest wrapper over a host-mapped reservation dropped because a
    /// page it shows changed.
    GuestRewrap,
    /// The title's `VirtualProtect` inside a host-mapped reservation: Wine
    /// changes the protection, the table still answers read-write.
    TitleProtect,
    /// The title's `VirtualAlloc` inside a host-mapped reservation: Wine
    /// believes it committed already and says so.
    TitleAlloc,
    /// Host-mapped reservations made.
    Reservation,
    /// Host remaps refused because a destination is not memory a remap may
    /// replace ([`remappable`]).
    RemapRefused,
}

impl Event {
    pub const ALL: [Event; 6] = [
        Event::WrapRefusedHole,
        Event::GuestRewrap,
        Event::TitleProtect,
        Event::TitleAlloc,
        Event::Reservation,
        Event::RemapRefused,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Event::WrapRefusedHole => "wraps_refused_host_hole",
            Event::GuestRewrap => "guest_rewraps_host",
            Event::TitleProtect => "title_protect_host",
            Event::TitleAlloc => "title_alloc_host",
            Event::Reservation => "host_reservations",
            Event::RemapRefused => "host_remaps_refused",
        }
    }
}

static EVENTS: [AtomicU64; Event::ALL.len()] = [const { AtomicU64::new(0) }; Event::ALL.len()];

pub fn count(event: Event, n: u64) {
    EVENTS[event as usize].fetch_add(n, Ordering::Relaxed);
}

/// How often each event happened, in [`Event::ALL`] order.
pub fn events() -> [u64; Event::ALL.len()] {
    std::array::from_fn(|i| EVENTS[i].load(Ordering::Relaxed))
}

/// Whether `[at, at + len)` overlaps a host-mapped reservation.
pub fn overlaps(at: usize, len: usize) -> bool {
    if !ANY.load(Ordering::Acquire) || len == 0 {
        return false;
    }
    let end = at.saturating_add(len);
    let tables = TABLES.read().unwrap_or_else(|e| e.into_inner());
    tables.range(..end).next_back().is_some_and(|(_, t)| t.end() > at)
}

static TABLES: RwLock<BTreeMap<usize, Arc<HostPages>>> = RwLock::new(BTreeMap::new());
/// Whether any table exists: without one, nothing here takes a lock.
static ANY: AtomicBool = AtomicBool::new(false);

/// Moves at every [`register`] and [`unregister`], under the tables' write
/// lock: two equal reads mean the set of tables, and so which addresses
/// [`find`] answers for, did not change in between.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// [`GENERATION`] now.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

/// Makes `pages` the answer for its range.
pub fn register(pages: Arc<HostPages>) {
    let mut tables = TABLES.write().unwrap_or_else(|e| e.into_inner());
    tables.insert(pages.base(), pages);
    ANY.store(true, Ordering::Release);
    GENERATION.fetch_add(1, Ordering::SeqCst);
}

/// Forgets the table at `base`.
pub fn unregister(base: usize) -> Option<Arc<HostPages>> {
    let mut tables = TABLES.write().unwrap_or_else(|e| e.into_inner());
    let gone = tables.remove(&base);
    ANY.store(!tables.is_empty(), Ordering::Release);
    GENERATION.fetch_add(1, Ordering::SeqCst);
    gone
}

/// The table whose range holds `at`.
pub fn find(at: usize) -> Option<Arc<HostPages>> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    let tables = TABLES.read().unwrap_or_else(|e| e.into_inner());
    tables.range(..=at).next_back().filter(|(_, t)| t.contains(at)).map(|(_, t)| t.clone())
}

/// Memory of ours a host remap may replace that is no host-mapped
/// reservation: a Metal pool section's alias, and xmem's probe pages.
/// Start to length.
static OWNED: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());

/// `[base, base + len)` is ours to remap until [`disown`].
pub fn own(base: usize, len: usize) {
    OWNED.write().unwrap_or_else(|e| e.into_inner()).insert(base, len);
}

/// `base` is no longer ours to remap: before it is freed, while nothing
/// else can be made there.
pub fn disown(base: usize) {
    OWNED.write().unwrap_or_else(|e| e.into_inner()).remove(&base);
}

/// Why a host remap's destination was refused ([`remappable`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No bytes, or past the end of the address space.
    Empty,
    /// Starts in a host-mapped reservation and runs past its end.
    PastReservation { base: usize, end: usize },
    /// Starts in an owned range and runs past its end.
    PastOwned { base: usize, end: usize },
    /// In no host-mapped reservation and no owned range.
    Unknown,
}

impl Refusal {
    pub fn reason(self) -> &'static str {
        match self {
            Refusal::Empty => "empty or past the end of the address space",
            Refusal::PastReservation { .. } => "runs past the end of its host-mapped reservation",
            Refusal::PastOwned { .. } => "runs past the end of its pool alias or probe page",
            Refusal::Unknown => "in no host-mapped reservation, pool alias or probe page",
        }
    }
}

/// Whether a host remap may replace `[at, at + len)`: only if it lies
/// wholly inside one host-mapped reservation or one range we [`own`]. The
/// remap replaces whatever is there, the host's own memory too (Metal's,
/// Rosetta's), so a stale or overlong destination is refused before it.
pub fn remappable(at: usize, len: usize) -> Result<(), Refusal> {
    let Some(end) = at.checked_add(len).filter(|_| len > 0) else {
        return Err(Refusal::Empty);
    };
    if let Some(table) = find(at) {
        return if end <= table.end() {
            Ok(())
        } else {
            Err(Refusal::PastReservation { base: table.base(), end: table.end() })
        };
    }
    let owned = OWNED.read().unwrap_or_else(|e| e.into_inner());
    match owned.range(..=at).next_back() {
        Some((&base, &n)) if at < base + n => {
            if end <= base + n { Ok(()) } else { Err(Refusal::PastOwned { base, end: base + n }) }
        }
        _ => Err(Refusal::Unknown),
    }
}

/// The run of pages around `at` and the base of its reservation, if `at`
/// lies in a host-mapped one.
pub fn region(at: usize) -> Option<(Region, usize)> {
    let table = find(at)?;
    Some((table.region(at), table.base()))
}

/// `VirtualQuery` for this process: answered from the tables inside
/// host-mapped reservations (as Windows would for placeholders and views:
/// a hole is reserved, a mapped page a committed read-write view, a freed
/// piece free), passed to the host everywhere else.
///
/// # Safety
/// As `VirtualQuery`: `out` points at `len` writable bytes.
#[cfg(windows)]
pub unsafe fn virtual_query(
    at: *const core::ffi::c_void,
    out: *mut windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION,
    len: usize,
) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS,
        PAGE_READWRITE, VirtualQuery,
    };
    let Some((region, base)) = region(at as usize) else {
        // SAFETY: as the caller promises.
        return unsafe { VirtualQuery(at, out, len) };
    };
    if len < size_of::<MEMORY_BASIC_INFORMATION>() || out.is_null() {
        // SAFETY: the host fails the call as it should.
        return unsafe { VirtualQuery(at, out, len) };
    }
    let start = (at as usize) & !0xfff;
    let (state, protect, kind, allocation) = match region.state {
        State::Mapped => (MEM_COMMIT, PAGE_READWRITE, MEM_MAPPED, base),
        State::Hole => (MEM_RESERVE, 0, MEM_PRIVATE, base),
        State::Free => (MEM_FREE, PAGE_NOACCESS, 0, 0),
    };
    let info = MEMORY_BASIC_INFORMATION {
        BaseAddress: start as *mut _,
        AllocationBase: allocation as *mut _,
        AllocationProtect: if allocation == 0 { 0 } else { PAGE_READWRITE },
        PartitionId: 0,
        RegionSize: region.end - start,
        State: state,
        Protect: protect,
        Type: kind,
    };
    // SAFETY: room for the structure, checked above.
    unsafe { out.write(info) };
    size_of::<MEMORY_BASIC_INFORMATION>()
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: usize = 0x7_0000_0000;

    #[test]
    fn a_new_table_is_one_hole() {
        let t = HostPages::new(BASE, 8 * PAGE);
        assert_eq!(t.region(BASE + 3 * PAGE + 5), Region { start: BASE + 3 * PAGE, end: BASE + 8 * PAGE, state: State::Hole });
        assert_eq!(t.shows(BASE), None);
    }

    #[test]
    fn regions_follow_the_state_of_each_page() {
        let t = HostPages::new(BASE, 8 * PAGE);
        t.set_mapped(BASE + PAGE, 3 * PAGE, 0x10_0000_0000);
        t.set_mapped(BASE + 4 * PAGE, PAGE, 0x20_0000_0000);
        assert_eq!(t.region(BASE).state, State::Hole);
        assert_eq!(t.region(BASE).end, BASE + PAGE);
        // Pages of different sources are one committed run.
        assert_eq!(t.region(BASE + 2 * PAGE), Region { start: BASE + 2 * PAGE, end: BASE + 5 * PAGE, state: State::Mapped });
        assert_eq!(t.shows(BASE + 3 * PAGE), Some(0x10_0000_0000 + 2 * PAGE));
        assert_eq!(t.shows(BASE + 4 * PAGE), Some(0x20_0000_0000));
        t.set_hole(BASE + 2 * PAGE, PAGE);
        assert_eq!(t.region(BASE + PAGE).end, BASE + 2 * PAGE);
        assert_eq!(t.region(BASE + 2 * PAGE).state, State::Hole);
        assert_eq!(t.region(BASE + 3 * PAGE).end, BASE + 5 * PAGE);
    }

    #[test]
    fn an_answer_looks_at_a_bounded_run() {
        let t = HostPages::new(BASE, (SCAN + 10) * PAGE);
        assert_eq!(t.region(BASE).end, BASE + SCAN * PAGE);
        assert_eq!(t.region(BASE + SCAN * PAGE).end, t.end());
    }

    #[test]
    fn holes_left_are_the_pending_pages_not_mapped_again() {
        let t = HostPages::new(BASE, 8 * PAGE);
        t.set_mapped(BASE, 8 * PAGE, 0x10_0000_0000);
        // A call unmaps pages 1-4 and 6, then maps page 3 again.
        t.set_hole(BASE + PAGE, 4 * PAGE);
        t.set_hole(BASE + 6 * PAGE, PAGE);
        t.set_mapped(BASE + 3 * PAGE, PAGE, 0x20_0000_0000);
        let pending = [(BASE + 6 * PAGE, PAGE), (BASE + PAGE, 4 * PAGE), (BASE + 2 * PAGE, PAGE)];
        assert_eq!(t.holes(&pending), vec![(BASE + PAGE, 2 * PAGE), (BASE + 4 * PAGE, PAGE), (BASE + 6 * PAGE, PAGE)]);
        assert!(t.holes(&[]).is_empty());
    }

    #[test]
    fn pieces_end_where_the_title_split_them() {
        let t = HostPages::new(BASE, 8 * PAGE);
        assert!(t.whole());
        assert_eq!(t.piece_end(BASE), BASE + 8 * PAGE);
        t.split(BASE + 2 * PAGE, 3 * PAGE);
        assert!(!t.whole());
        assert_eq!(t.piece_end(BASE), BASE + 2 * PAGE);
        assert_eq!(t.piece_end(BASE + 2 * PAGE), BASE + 5 * PAGE);
        assert_eq!(t.piece_end(BASE + 5 * PAGE), BASE + 8 * PAGE);
        t.coalesce(BASE, 5 * PAGE);
        assert_eq!(t.piece_end(BASE), BASE + 5 * PAGE);
        t.coalesce(BASE, 8 * PAGE);
        assert!(t.whole());
    }

    #[test]
    fn freed_pages_are_free_until_all_are() {
        let t = HostPages::new(BASE, 4 * PAGE);
        t.set_free(BASE, 2 * PAGE);
        assert_eq!(t.region(BASE), Region { start: BASE, end: BASE + 2 * PAGE, state: State::Free });
        assert!(!t.all_free());
        t.set_free(BASE + 2 * PAGE, 2 * PAGE);
        assert!(t.all_free());
    }

    #[test]
    fn lookups_find_the_reservation_holding_an_address() {
        // Addresses of this test alone: the registry is process-wide.
        let base = 0x6_1230_0000;
        register(Arc::new(HostPages::new(base, 2 * PAGE)));
        assert!(find(base - 1).is_none());
        assert_eq!(find(base + PAGE).map(|t| t.base()), Some(base));
        assert!(find(base + 2 * PAGE).is_none());
        assert_eq!(region(base).map(|(r, b)| (r.state, b)), Some((State::Hole, base)));
        assert!(unregister(base).is_some());
        assert!(find(base).is_none());
    }

    #[test]
    fn ranges_overlap_a_reservation_by_any_byte() {
        // Addresses of this test alone: the registry is process-wide.
        let base = 0x6_4560_0000;
        register(Arc::new(HostPages::new(base, 2 * PAGE)));
        assert!(!overlaps(base - PAGE, PAGE));
        assert!(overlaps(base - PAGE, PAGE + 1));
        assert!(overlaps(base + PAGE, 8 * PAGE));
        assert!(overlaps(base + 2 * PAGE - 1, 1));
        assert!(!overlaps(base + 2 * PAGE, PAGE));
        assert!(!overlaps(base, 0));
        assert!(unregister(base).is_some());
        assert!(!overlaps(base, PAGE));
    }

    #[test]
    fn events_count_by_kind() {
        let before = events();
        count(Event::GuestRewrap, 3);
        count(Event::Reservation, 1);
        let after = events();
        assert_eq!(after[Event::GuestRewrap as usize] - before[Event::GuestRewrap as usize], 3);
        assert_eq!(after[Event::Reservation as usize] - before[Event::Reservation as usize], 1);
        assert_eq!(Event::ALL.map(|e| e as usize), [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn remaps_go_only_into_reservations_and_owned_ranges() {
        // Addresses of this test alone: the registries are process-wide.
        let base = 0x6_7890_0000;
        register(Arc::new(HostPages::new(base, 4 * PAGE)));
        assert_eq!(remappable(base, 4 * PAGE), Ok(()));
        assert_eq!(remappable(base + PAGE, PAGE), Ok(()));
        assert_eq!(remappable(base + 3 * PAGE, 2 * PAGE), Err(Refusal::PastReservation { base, end: base + 4 * PAGE }));
        assert_eq!(remappable(base - PAGE, 2 * PAGE), Err(Refusal::Unknown));
        assert_eq!(remappable(base + 4 * PAGE, PAGE), Err(Refusal::Unknown));
        assert_eq!(remappable(base, 0), Err(Refusal::Empty));
        assert_eq!(remappable(usize::MAX - PAGE + 1, PAGE), Err(Refusal::Empty));
        // Released: its range is no longer ours.
        assert!(unregister(base).is_some());
        assert_eq!(remappable(base, PAGE), Err(Refusal::Unknown));
    }

    #[test]
    fn owned_ranges_are_remappable_until_disowned() {
        // Addresses of this test alone: the registries are process-wide.
        let alias = 0x100_0000_0000;
        assert_eq!(remappable(alias, PAGE), Err(Refusal::Unknown));
        own(alias, 16 * PAGE);
        assert_eq!(remappable(alias, 16 * PAGE), Ok(()));
        assert_eq!(remappable(alias + 15 * PAGE, PAGE), Ok(()));
        assert_eq!(remappable(alias + 15 * PAGE, 2 * PAGE), Err(Refusal::PastOwned { base: alias, end: alias + 16 * PAGE }));
        assert_eq!(remappable(alias + 16 * PAGE, PAGE), Err(Refusal::Unknown));
        assert_eq!(remappable(alias - PAGE, PAGE), Err(Refusal::Unknown));
        disown(alias);
        assert_eq!(remappable(alias, PAGE), Err(Refusal::Unknown));
    }
}
