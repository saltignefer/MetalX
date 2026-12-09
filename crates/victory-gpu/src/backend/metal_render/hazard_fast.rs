//! `VICTORY_METAL_HAZARD_WAVE_FAST` (W12-176; `2` by default, `0` turns it
//! off): a compact
//! copy of a hazard wave's buffer accesses that its decisions scan instead
//! of the [`Access`] list, and a dedup filter for [`DispatchAccess::push_from`]
//! and the wave's join. The list stays what the off path keeps (every
//! access, in order, merged as before); the copy only finds the same pairs
//! sooner, so every decision, the first conflicting pair, the barrier's
//! scope and the narrow debt are the off path's
//! (`scripts/formal/hazard_wave_fast/check.py`).
//!
//! - [`HotRows`]: each wave access as six `u64`s (Metal, title and backing
//!   range, a missing backing as `0..0`, which overlaps no range), its kind
//!   apart, and the stores (writes and atomics) once more on their own. A
//!   read of the next dispatch meets only stores, so it scans those alone.
//! - [`Pages`]: the 64 KiB pages each address space's ranges reach, hashed
//!   onto 256 bits, over all accesses and over the stores: a bounding set
//!   finer than a `[min, max]` envelope, which titles' scattered heaps fill.
//!   An access none of whose pages is set meets no access of the set and
//!   skips the scan.
//! - [`Bloom`]: one bit per access by a hash of what [`Access`] equality
//!   compares (128 bits for a dispatch, 1024 for a wave), so an access
//!   whose bit is clear has no equal in the list and joins without the
//!   search.
//!
//! `shadow`: waves plan as with the switch off, and a fast twin of each
//! plans beside it; every decision, conflict, scope, narrow debt and wave
//! list is compared (`[vm-hazard-wave-fast]`, `mismatch=0` expected), and
//! each dedup the filter skips is checked by the search.
//!
//! `2` (W12-190): the same decisions for less work per dispatch.
//! - A dispatch's list takes the room of the one before
//!   ([`DispatchAccess::recycle`], a buffer per thread): no allocation per
//!   dispatch.
//! - A wave keeps no rows of its reads: each next access is prepared once
//!   ([`Probe`], 16 bytes: its kind, key bits and the page bit of each
//!   range that stays in one page) into a buffer the wave keeps across
//!   dispatches; its decision and its join read that, the access's ranges
//!   only past a filter, and a write or atomic scans the wave list itself.
//!   The probes are the next dispatch's for one decision only
//!   ([`HotRows::done`]).
//! - A join looks for an equal access through a 32-bit key per wave access
//!   ([`V2Rows::keys`]), not through the 80-byte accesses.
//! - All of it lives in [`HotRows::v2`], allocated for `2`'s waves alone.
//!
//! `shadow2`: as `shadow`, with a twin under `2`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::{Access, DispatchAccess, Found, Kind};

/// `VICTORY_METAL_HAZARD_WAVE_FAST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum HazardFast {
    Off,
    /// `1`, `on`, `true`: waves scan [`HotRows`]; dedup goes through [`Bloom`].
    On,
    /// `shadow`: the off path plans, a fast twin is compared with it.
    Shadow,
    /// `2` (W12-190): `1` with prepared probes and recycled lists.
    V2,
    /// `shadow2`: the off path plans, a twin under `2` is compared with it.
    ShadowV2,
}

impl HazardFast {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("" | "2") => Self::V2,
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            Some("shadow2") => Self::ShadowV2,
            _ => Self::Off,
        }
    }

    /// The off path plans and a twin is compared with it.
    pub(crate) fn shadowed(self) -> bool {
        matches!(self, Self::Shadow | Self::ShadowV2)
    }

    /// `2` or `shadow2`: [`HotRows::v2`], recycled lists.
    pub(crate) fn v2(self) -> bool {
        matches!(self, Self::V2 | Self::ShadowV2)
    }

    /// Parses `VICTORY_METAL_HAZARD_WAVE_FAST` as the mode [`Dedup`] takes
    /// over `VICTORY_METAL_COMPUTE_ENCODE_V3`: always `Some`. Unset or empty
    /// is `2`, the default, so `COMPUTE_ENCODE_V3` no longer picks the mode
    /// when the lever is unset; only an explicit `0` / `off` turns it off.
    pub(crate) fn parse_explicit(value: Option<&str>) -> Option<Self> {
        Some(Self::parse(value))
    }

    /// The switch, read from the environment once: an atomic load on
    /// each later call (every new [`DispatchAccess`], whose [`Dedup`]
    /// keeps it for each push).
    #[inline]
    pub(crate) fn get() -> Self {
        Self::configured().unwrap_or(Self::V2)
    }

    /// The configured switch ([`Self::parse_explicit`]: `2` when unset).
    #[inline]
    pub(crate) fn configured() -> Option<Self> {
        match MODE.load(Ordering::Relaxed) {
            0 => Some(Self::Off),
            1 => Some(Self::On),
            2 => Some(Self::Shadow),
            3 => Some(Self::V2),
            4 => Some(Self::ShadowV2),
            5 => None,
            _ => Self::init(),
        }
    }

    #[cold]
    fn init() -> Option<Self> {
        static ONCE: OnceLock<Option<HazardFast>> = OnceLock::new();
        let configured = *ONCE.get_or_init(|| {
            let configured = Self::parse_explicit(std::env::var("VICTORY_METAL_HAZARD_WAVE_FAST").ok().as_deref());
            if let Some(mode) = configured
                && mode != Self::Off
            {
                tracing::info!("Metal hazard waves scan compact rows (VICTORY_METAL_HAZARD_WAVE_FAST={mode:?})");
            }
            configured
        });
        let code = match configured {
            Some(mode) => mode as u8,
            None => 5,
        };
        MODE.store(code, Ordering::Relaxed);
        configured
    }
}

/// [`HazardFast::get`]'s cache: the mode's discriminant, `u8::MAX` unread.
static MODE: AtomicU8 = AtomicU8::new(u8::MAX);

static SHADOW_CHECKED: AtomicU64 = AtomicU64::new(0);
static SHADOW_MISMATCH: AtomicU64 = AtomicU64::new(0);

/// One compared decision or dedup (`shadow`): logs `[vm-hazard-wave-fast]`
/// at each power of two of the checks, and at once (WARN) on a mismatch.
pub(super) fn note_shadow(same: bool) {
    let checked = SHADOW_CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    let mismatch = SHADOW_MISMATCH.fetch_add(u64::from(!same), Ordering::Relaxed) + u64::from(!same);
    if !same {
        tracing::warn!("[vm-hazard-wave-fast] shadow checked={checked} mismatch={mismatch}");
    } else if checked.is_power_of_two() {
        tracing::info!("[vm-hazard-wave-fast] shadow checked={checked} mismatch={mismatch}");
    }
}

#[cfg(test)]
pub(super) fn shadow_counts() -> (u64, u64) {
    (SHADOW_CHECKED.load(Ordering::Relaxed), SHADOW_MISMATCH.load(Ordering::Relaxed))
}

/// The wave size (accesses) from which a lazy fast wave indexes
/// (`VICTORY_METAL_ENCODE_LOOP_FAST`'s [`super::fast_wave::LAZY_INDEX_AT`]
/// for a default one): below it the page-filtered scan of [`HotRows`] is
/// faster than the index (`hazard_wave_fast_bench`'s crossover rows).
pub(super) const INDEX_AT: usize = 1024;

const READ: u8 = 0;
const WRITE: u8 = 1;
const ATOMIC: u8 = 2;

fn kind_tag(kind: &Kind) -> u8 {
    match kind {
        Kind::Read => READ,
        Kind::Write => WRITE,
        Kind::Atomic(_) => ATOMIC,
    }
}

/// An access's three ranges, `[gpu, title, backing]` as `(start, end)`; no
/// backing is `0..0`: `x < 0` never holds, so it overlaps no range, as
/// [`Access::overlaps`] compares backings only when both have one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Row([u64; 6]);

impl Row {
    #[inline(always)]
    fn of(access: &Access) -> Self {
        let (b0, b1) = access.backing.map_or((0, 0), |b| (b.start, b.end));
        Self([access.gpu.start, access.gpu.end, access.title.start, access.title.end, b0, b1])
    }

    /// [`Access::overlaps`] on rows.
    #[inline(always)]
    fn overlaps(&self, o: &Self) -> bool {
        let (a, b) = (&self.0, &o.0);
        ((a[0] < b[1]) & (b[0] < a[1])) | ((a[2] < b[3]) & (b[2] < a[3])) | ((a[4] < b[5]) & (b[4] < a[5]))
    }

    /// What [`Access`] equality compares but the atomic map.
    fn same_key(&self, o: &Self) -> bool {
        self.0[..4] == o.0[..4]
    }
}

/// `2^PAGE_SHIFT` bytes a bit of [`Pages`].
const PAGE_SHIFT: u32 = 16;

/// The 64 KiB pages of an address space that some range of a set may
/// meet, hashed onto `64 W` bits ([`page_bit`]; aligned allocations would
/// fold onto a few bits of `p mod 64 W`): 256 under `1`, 4,096 under `2`
/// (W12-190: a particle wave's 100 to 300 accesses fill most of 256). A
/// range `start < end` sets the pages of `start..=end - 1`; two such ranges
/// that overlap share the page of the higher start. A range that names no
/// bytes (`end <= start`) still overlaps by [`super::GpuRange::overlaps`]
/// whatever holds `end - 1` or more, so it sets every bit, unless `end` is
/// `0`, which overlaps no range and sets none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pages<const W: usize = 4>([u64; W]);

impl<const W: usize> Default for Pages<W> {
    fn default() -> Self {
        Self([0; W])
    }
}

/// The page filter of `2`'s waves ([`HotRows::v2`]): 4,096 bits.
const WIDE: usize = 64;

/// The bucket span of `start..end`: `None`, no bits; `Some((first, count))`
/// with `count >= bits` (the filter's) for every bit.
#[inline(always)]
fn span(start: u64, end: u64, bits: u64) -> Option<(u64, u64)> {
    if end == 0 {
        None
    } else if end <= start {
        Some((0, bits))
    } else {
        let first = start >> PAGE_SHIFT;
        Some((first, ((end - 1) >> PAGE_SHIFT) - first + 1))
    }
}

/// A page's bit of [`Pages<W>`], `0..64 W` (`W` a power of two).
#[inline(always)]
fn page_index<const W: usize>(page: u64) -> usize {
    (page.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (58 - W.trailing_zeros())) as usize
}

#[inline(always)]
fn page_bit<const W: usize>(page: u64) -> (usize, u64) {
    let bit = page_index::<W>(page);
    (bit >> 6, 1 << (bit & 63))
}

impl<const W: usize> Pages<W> {
    const BITS: u64 = 64 * W as u64;

    fn add(&mut self, start: u64, end: u64) {
        match span(start, end, Self::BITS) {
            None => {}
            Some((_, count)) if count >= Self::BITS => self.0 = [u64::MAX; W],
            Some((first, count)) => {
                for page in first..first + count {
                    let (word, bit) = page_bit::<W>(page);
                    self.0[word] |= bit;
                }
            }
        }
    }

    /// Whether some range of the set may overlap `start..end`: a page the
    /// range sets is set ([`Self::add`]).
    #[inline(always)]
    fn may_meet(&self, start: u64, end: u64) -> bool {
        match span(start, end, Self::BITS) {
            None => false,
            Some((_, count)) if count >= Self::BITS => self.0 != [0; W],
            Some((first, count)) => (first..first + count).any(|page| {
                let (word, bit) = page_bit::<W>(page);
                self.0[word] & bit != 0
            }),
        }
    }
}

/// [`Pages`] of the Metal, title and backing ranges of a set of rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowPages<const W: usize = 4>([Pages<W>; 3]);

impl<const W: usize> Default for RowPages<W> {
    fn default() -> Self {
        Self([Pages::default(); 3])
    }
}

impl RowPages {
    fn add(&mut self, row: &Row) {
        let r = &row.0;
        self.0[0].add(r[0], r[1]);
        self.0[1].add(r[2], r[3]);
        self.0[2].add(r[4], r[5]);
    }

    /// Whether some row of the set may overlap `row` ([`Row::overlaps`]).
    #[inline(always)]
    fn may_meet(&self, row: &Row) -> bool {
        let r = &row.0;
        self.0[0].may_meet(r[0], r[1]) || self.0[1].may_meet(r[2], r[3]) || self.0[2].may_meet(r[4], r[5])
    }
}

/// A filter of [`Access`] keys (gpu and title ranges) over `64 W` bits:
/// equal accesses set the same bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bloom<const W: usize = 4>([u64; W]);

impl<const W: usize> Default for Bloom<W> {
    fn default() -> Self {
        Self([0; W])
    }
}

/// An access's place in a [`Bloom`]: word and bit.
#[derive(Clone, Copy, Debug)]
pub(super) struct BloomBit(usize, u64);

/// A hash of what [`Access`] equality compares but the kind.
#[inline(always)]
fn key_hash(access: &Access) -> u64 {
    (access.gpu.start ^ access.gpu.end.rotate_left(17) ^ access.title.start.rotate_left(31) ^ access.title.end.rotate_left(47))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

impl<const W: usize> Bloom<W> {
    #[inline(always)]
    pub(super) fn bit(access: &Access) -> BloomBit {
        let at = (key_hash(access) >> (58 - W.trailing_zeros())) as usize;
        BloomBit(at >> 6, 1 << (at & 63))
    }

    /// Whether some access with this key may be in the set.
    #[inline(always)]
    pub(super) fn may_hold(&self, bit: BloomBit) -> bool {
        self.0[bit.0] & bit.1 != 0
    }

    #[inline(always)]
    pub(super) fn insert(&mut self, bit: BloomBit) {
        self.0[bit.0] |= bit.1;
    }

    /// [`Self::bit`] as one index, `0..64 W`.
    #[inline(always)]
    fn index(hash: u64) -> u16 {
        (hash >> (58 - W.trailing_zeros())) as u16
    }

    #[inline(always)]
    fn may_hold_index(&self, at: u16) -> bool {
        self.0[usize::from(at >> 6)] & 1 << (at & 63) != 0
    }

    #[inline(always)]
    fn insert_index(&mut self, at: u16) {
        self.0[usize::from(at >> 6)] |= 1 << (at & 63);
    }
}

/// [`DispatchAccess::push_from`]'s switch, read once per list, and its key
/// filter: 128 bits (a dispatch lists 4 to 24 accesses) over the keys of
/// `accesses[..len]`, the whole list's while `len` is its length
/// ([`Self::covers`]). A list cleared under it starts over; a list joined
/// to ([`DispatchAccess::join`]) is pushed past it, so the filter is
/// forgotten ([`Self::forget`]) until the list is empty again.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dedup {
    pub(super) bloom: Bloom<2>,
    pub(super) len: u32,
    pub(super) mode: HazardFast,
}

impl Default for Dedup {
    #[inline]
    fn default() -> Self {
        Self::of(Self::resolve_mode(HazardFast::configured(), crate::backend::metal_compute_encode_v3::mode()))
    }
}

impl Dedup {
    /// Resolves `Dedup`'s mode from `VICTORY_METAL_HAZARD_WAVE_FAST` (`Some`,
    /// including explicit `Off`) and `VICTORY_METAL_COMPUTE_ENCODE_V3`. The
    /// environment always gives `Some` ([`HazardFast::parse_explicit`]: unset
    /// is `2`); `None`, `COMPUTE_ENCODE_V3` picking the mode, is left for
    /// callers that pass it.
    #[inline]
    pub(crate) fn resolve_mode(
        hazard_fast: Option<HazardFast>,
        v3: crate::backend::metal_compute_encode_v3::Mode,
    ) -> HazardFast {
        match hazard_fast {
            Some(explicit) => explicit,
            None => match v3 {
                crate::backend::metal_compute_encode_v3::Mode::Off => HazardFast::Off,
                crate::backend::metal_compute_encode_v3::Mode::On => HazardFast::On,
                crate::backend::metal_compute_encode_v3::Mode::Shadow => HazardFast::Shadow,
            },
        }
    }
    /// An empty filter under `mode`.
    #[inline]
    pub(super) fn of(mode: HazardFast) -> Self {
        Self { bloom: Bloom::default(), len: 0, mode }
    }

    /// Whether the filter holds the keys of all of a list of `list`
    /// accesses: it saw each push. A list shorter than the filter's count
    /// lost accesses (cleared, or forgotten): the filter starts over,
    /// covering it only when empty, so a list grown back to the old count
    /// is not taken for the one the bits are of.
    #[inline(always)]
    pub(super) fn covers(&mut self, list: usize) -> bool {
        let len = self.len as usize;
        if len > list {
            *self = Self::of(self.mode);
            return list == 0;
        }
        len == list
    }

    /// `bit`'s access was pushed onto a list the filter covers.
    #[inline(always)]
    pub(super) fn insert(&mut self, bit: BloomBit) {
        self.bloom.insert(bit);
        self.len += 1;
    }

    /// The list was pushed to past the filter (a join): it covers no list
    /// until one is empty ([`Self::covers`] starts it over).
    #[inline(always)]
    pub(super) fn forget(&mut self) {
        self.len = u32::MAX;
    }

    /// The list was cleared: an empty filter under the same mode.
    #[inline(always)]
    pub(super) fn clear(&mut self) {
        *self = Self::of(self.mode);
    }
}

thread_local! {
    /// `2`: the room of the last list [`DispatchAccess::recycle`]d, for the
    /// next list's first push.
    static SPARE: std::cell::Cell<Vec<Access>> = const { std::cell::Cell::new(Vec::new()) };
}

/// The room [`DispatchAccess::recycle`] last kept on this thread (empty).
#[inline]
pub(super) fn take_spare() -> Vec<Access> {
    SPARE.with(std::cell::Cell::take)
}

/// Keeps `list`'s room for the next list: cleared (its accesses are
/// `Copy`, nothing to drop), and only up to a wave's worth.
#[inline]
pub(super) fn keep_spare(mut list: Vec<Access>) {
    if list.capacity() != 0 && list.capacity() <= INDEX_AT {
        list.clear();
        SPARE.with(|spare| spare.set(list));
    }
}

/// A wave's accesses as rows, kept in step with its list while the wave
/// has no index: row `i` is access `i` ([`Self::of`]). An indexed wave
/// keeps none. Under `2` ([`Self::v2`]) it keeps the stores and the
/// filters of [`V2Rows`], no row of each access.
#[derive(Clone, Debug, Default)]
pub(crate) struct HotRows {
    /// Each access's row and kind ([`kind_tag`]); none under `2`.
    rows: Vec<(Row, u8)>,
    /// The stores (writes and atomics) with their positions, in list order.
    stores: Vec<(Row, u32)>,
    /// `1`'s page filters (`2` keeps them empty).
    all_pages: RowPages,
    stored_pages: RowPages,
    bloom: Bloom<16>,
    /// `2` alone: its wider filters, keys and probes, apart so that a wave
    /// under `1` stays as compact as before W12-190.
    pub(super) v2: Option<Box<V2Rows>>,
}

/// What [`HotRows`] keeps under `2` only: a decision scans the list for a
/// write or an atomic, and the next dispatch is read through [`Self::probe`].
#[derive(Clone, Debug, Default)]
pub(super) struct V2Rows {
    /// The page filters, wider ([`WIDE`]).
    wide_all: RowPages<WIDE>,
    wide_stored: RowPages<WIDE>,
    /// Each list access's [`Probe::key`], key `i` access `i`: a join
    /// compares an access only past an equal key.
    keys: Vec<u32>,
    /// The next dispatch's accesses as [`Probe`]s, probe `j` access `j`,
    /// while `ready`; the buffer is kept across dispatches.
    probe: Vec<Probe>,
    /// `probe` holds the dispatch being decided: set by [`HotRows::prepare`],
    /// cleared by [`HotRows::done`] at the end of each decision.
    pub(super) ready: bool,
}

/// `2`: a next access as its decision and its join read it: its kind,
/// its key ([`access_key`]) and key filter bit, and per range
/// ([`Self::pages`]) the `Pages<WIDE>` bit of a range within one page,
/// [`ONE_PAGE_NONE`] for no bits, or [`ONE_PAGE_MANY`] for a range over
/// more pages (taken from the access). Its ranges stay in the access.
#[derive(Clone, Copy, Debug)]
struct Probe {
    key: u32,
    bloom: u16,
    pages: [u16; 3],
    kind: u8,
}

/// What [`Access`] equality compares, hashed to 32 bits: equal accesses
/// have equal keys (an atomic's map aside, a kind's tag).
#[inline(always)]
fn access_key(hash: u64, kind: u8) -> u32 {
    ((hash ^ u64::from(kind)) >> 32) as u32
}

/// [`Probe::pages`]: the range sets no bit (`end == 0`).
const ONE_PAGE_NONE: u16 = u16::MAX;
/// [`Probe::pages`]: the range reaches more than one page.
const ONE_PAGE_MANY: u16 = u16::MAX - 1;

#[inline(always)]
fn one_page(start: u64, end: u64) -> u16 {
    match span(start, end, Pages::<WIDE>::BITS) {
        None => ONE_PAGE_NONE,
        Some((first, 1)) => page_index::<WIDE>(first) as u16,
        Some(_) => ONE_PAGE_MANY,
    }
}

impl Probe {
    #[inline(always)]
    fn of(access: &Access) -> Self {
        let r = Row::of(access).0;
        let hash = key_hash(access);
        let kind = kind_tag(&access.kind);
        Self {
            key: access_key(hash, kind),
            bloom: Bloom::<16>::index(hash),
            pages: [one_page(r[0], r[1]), one_page(r[2], r[3]), one_page(r[4], r[5])],
            kind,
        }
    }
}

impl Pages<WIDE> {
    /// [`Self::add`] of a probe's range `i`.
    #[inline(always)]
    fn add_one(&mut self, page: u16, start: u64, end: u64) {
        match page {
            ONE_PAGE_NONE => {}
            ONE_PAGE_MANY => self.add(start, end),
            bit => self.0[usize::from(bit >> 6)] |= 1 << (bit & 63),
        }
    }
}

impl RowPages<WIDE> {
    #[inline(always)]
    fn add_probe(&mut self, p: &Probe, row: &Row) {
        let r = &row.0;
        self.0[0].add_one(p.pages[0], r[0], r[1]);
        self.0[1].add_one(p.pages[1], r[2], r[3]);
        self.0[2].add_one(p.pages[2], r[4], r[5]);
    }

    /// Whether some range the set holds may overlap a probe's (`access`).
    #[inline(always)]
    fn may_meet_probe(&self, p: &Probe, access: &Access) -> bool {
        let one = |i: usize, page: u16, (start, end): (u64, u64)| match page {
            ONE_PAGE_NONE => false,
            ONE_PAGE_MANY => self.0[i].may_meet(start, end),
            bit => self.0[i].0[usize::from(bit >> 6)] & (1 << (bit & 63)) != 0,
        };
        let backing = || access.backing.map_or((0, 0), |b| (b.start, b.end));
        one(0, p.pages[0], (access.gpu.start, access.gpu.end))
            || one(1, p.pages[1], (access.title.start, access.title.end))
            || one(2, p.pages[2], backing())
    }
}

impl HotRows {
    /// An empty wave's rows under `2`.
    pub(crate) fn v2() -> Self {
        Self { v2: Some(Box::default()), ..Self::default() }
    }

    /// An empty wave's rows under `2` when `v2`, else under `1`.
    pub(crate) fn new(v2: bool) -> Self {
        if v2 { Self::v2() } else { Self::default() }
    }

    pub(crate) fn clear(&mut self) {
        self.rows.clear();
        self.stores.clear();
        match &mut self.v2 {
            Some(v2) => {
                v2.keys.clear();
                v2.wide_all = RowPages::default();
                v2.wide_stored = RowPages::default();
            }
            None => {
                self.all_pages = RowPages::default();
                self.stored_pages = RowPages::default();
            }
        }
        self.bloom = Bloom::default();
    }

    /// `2`: the probes hold a dispatch being decided ([`Self::prepare`]).
    #[cfg(test)]
    pub(super) fn ready(&self) -> bool {
        self.v2.as_ref().is_some_and(|v2| v2.ready)
    }

    fn push(&mut self, access: &Access, bit: BloomBit) {
        let row = Row::of(access);
        let kind = kind_tag(&access.kind);
        if kind != READ {
            self.stores.push((row, u32::try_from(self.rows.len()).expect("wave accesses fit u32")));
            self.stored_pages.add(&row);
        }
        self.all_pages.add(&row);
        self.bloom.insert(bit);
        self.rows.push((row, kind));
    }

    /// Seeds this reusable `HotRows` from an already-collected wave access
    /// slice (e.g. when `WaveState::Single` transitions to `WaveState::HotRows`
    /// on a `Concurrent` dispatch), reusing all backing `Vec`s with zero allocs.
    pub(crate) fn seed_from(&mut self, accesses: &[Access]) {
        self.clear();
        self.seed_from_cleared(accesses);
    }

    /// Seeds an already-cleared `HotRows` without a redundant `RowPages<64>` memset.
    pub(crate) fn seed_from_cleared(&mut self, accesses: &[Access]) {
        self.done();
        for (at, access) in accesses.iter().enumerate() {
            match &mut self.v2 {
                Some(v2) => v2.push_probe(&mut self.stores, &mut self.bloom, &Probe::of(access), access, at),
                None => self.push(access, Bloom::<16>::bit(access)),
            }
        }
    }

    /// The rows of `accesses`, as [`Self::join`] keeps them; `v2`: as
    /// [`Self::join_v2`] keeps them.
    pub(super) fn of_in(accesses: &[Access], v2: bool) -> Self {
        let mut hot = Self::new(v2);
        for (at, access) in accesses.iter().enumerate() {
            match &mut hot.v2 {
                Some(v2) => v2.push_probe(&mut hot.stores, &mut hot.bloom, &Probe::of(access), access, at),
                None => hot.push(access, Bloom::<16>::bit(access)),
            }
        }
        hot
    }

    /// What [`Self::same`] compares: every field but the probes.
    #[allow(clippy::type_complexity)]
    fn kept(&self) -> (&[(Row, u8)], &[(Row, u32)], [&RowPages; 2], &Bloom<16>, Option<([&RowPages<WIDE>; 2], &[u32])>) {
        let v2 = self.v2.as_deref().map(|v2| ([&v2.wide_all, &v2.wide_stored], &v2.keys[..]));
        (&self.rows, &self.stores, [&self.all_pages, &self.stored_pages], &self.bloom, v2)
    }

    /// No rows and no filter bits: an indexed wave's.
    pub(super) fn is_empty(&self) -> bool {
        self.kept() == Self::of_in(&[], self.v2.is_some()).kept()
    }

    /// Whether these are the rows of `accesses` ([`Self::of_in`]), every field:
    /// each row and kind, the stores and their positions, both page
    /// filters, the key filter and (`2`) the keys.
    pub(super) fn same(&self, accesses: &[Access]) -> bool {
        self.kept() == Self::of_in(accesses, self.v2.is_some()).kept()
    }

    /// The decision is over: the probes are no other dispatch's.
    #[inline]
    pub(crate) fn done(&mut self) {
        if let Some(v2) = &mut self.v2 {
            v2.ready = false;
        }
    }

    /// [`DispatchAccess::find_conflict`]'s buffer pair over `wave` (the list
    /// these rows are of): the first access of `next` (in order) that meets
    /// one of `wave` it does not commute with, and the first such access of
    /// `wave`. Only reads commute with reads and only atomics with atomics
    /// ([`Access::commutes`]), so a read meets the stores alone.
    pub(super) fn first_buffer_conflict<'a>(&mut self, wave: &'a [Access], next: &'a [Access]) -> Option<Found<'a>> {
        if let Some(v2) = &mut self.v2 {
            return v2.first_buffer_conflict(&self.stores, wave, next);
        }
        debug_assert_eq!(self.rows.len(), wave.len());
        for n in next {
            let row = Row::of(n);
            if matches!(n.kind, Kind::Read) {
                if !self.stored_pages.may_meet(&row) {
                    continue;
                }
                if let Some(&(_, at)) = self.stores.iter().find(|(e, _)| row.overlaps(e)) {
                    return Some(Found::Buffer(&wave[at as usize], n));
                }
                continue;
            }
            if !self.all_pages.may_meet(&row) {
                continue;
            }
            let atomic = matches!(n.kind, Kind::Atomic(_));
            for (at, (e, kind)) in self.rows.iter().enumerate() {
                if row.overlaps(e) {
                    if atomic && *kind == ATOMIC && n.commutes(&wave[at]) {
                        continue;
                    }
                    return Some(Found::Buffer(&wave[at], n));
                }
            }
        }
        None
    }

    /// [`DispatchAccess::join`] of `next` into `wave`, the list these rows
    /// are of, keeping them in step: the same list.
    pub(crate) fn join(&mut self, wave: &mut DispatchAccess, next: &DispatchAccess) {
        if let Some(v2) = &mut self.v2 {
            return v2.join(&mut self.stores, &mut self.bloom, wave, next);
        }
        debug_assert_eq!(self.rows.len(), wave.accesses.len());
        wave.join_flags(next);
        if self.rows.capacity() == 0 {
            // A wave's first join: room for a few dispatches at once, not
            // a doubling of each list per dispatch.
            self.rows.reserve(64);
            self.stores.reserve(16);
            wave.accesses.reserve(64usize.saturating_sub(wave.accesses.len()));
        }
        for access in &next.accesses {
            let bit = Bloom::<16>::bit(access);
            if self.bloom.may_hold(bit) {
                let row = Row::of(access);
                let kind = kind_tag(&access.kind);
                let found = self.rows.iter().enumerate().position(|(at, (e, k))| {
                    *k == kind && e.same_key(&row) && (kind != ATOMIC || wave.accesses[at].kind == access.kind)
                });
                if let Some(at) = found {
                    let existing = &mut wave.accesses[at];
                    existing.indirect |= access.indirect;
                    existing.store_only &= access.store_only;
                    continue;
                }
            }
            self.push(access, bit);
            wave.accesses.push(*access);
        }
    }
}

impl V2Rows {
    /// [`HotRows::push`] under `2`: `access`, at `at` of the list, from its
    /// probe, into the rows' `stores` and `bloom` and these filters.
    #[inline(always)]
    fn push_probe(&mut self, stores: &mut Vec<(Row, u32)>, bloom: &mut Bloom<16>, p: &Probe, access: &Access, at: usize) {
        let row = Row::of(access);
        if p.kind != READ {
            stores.push((row, u32::try_from(at).expect("wave accesses fit u32")));
            self.wide_stored.add_probe(p, &row);
        }
        self.wide_all.add_probe(p, &row);
        bloom.insert_index(p.bloom);
        self.keys.push(p.key);
    }

    /// `next`'s probes, prepared once per decision.
    #[inline]
    fn prepare(&mut self, next: &[Access]) {
        if !self.ready {
            self.probe.clear();
            self.probe.extend(next.iter().map(Probe::of));
            self.ready = true;
        }
        debug_assert_eq!(self.probe.len(), next.len());
    }

    /// [`HotRows::first_buffer_conflict`] under `2` (`stores` the rows'):
    /// through `next`'s probes, a write or an atomic scanning the list.
    fn first_buffer_conflict<'a>(&mut self, stores: &[(Row, u32)], wave: &'a [Access], next: &'a [Access]) -> Option<Found<'a>> {
        self.prepare(next);
        for (p, n) in self.probe.iter().zip(next) {
            if p.kind == READ {
                if !self.wide_stored.may_meet_probe(p, n) {
                    continue;
                }
                let row = Row::of(n);
                if let Some(&(_, at)) = stores.iter().find(|(e, _)| row.overlaps(e)) {
                    return Some(Found::Buffer(&wave[at as usize], n));
                }
                continue;
            }
            if !self.wide_all.may_meet_probe(p, n) {
                continue;
            }
            let row = Row::of(n);
            for e in wave {
                if row.overlaps(&Row::of(e)) {
                    if p.kind == ATOMIC && matches!(e.kind, Kind::Atomic(_)) && n.commutes(e) {
                        continue;
                    }
                    return Some(Found::Buffer(e, n));
                }
            }
        }
        None
    }

    /// [`HotRows::join`] under `2` (`stores` and `bloom` the rows'): through
    /// `next`'s probes, a key the filter may hold searched in the list.
    fn join(&mut self, stores: &mut Vec<(Row, u32)>, bloom: &mut Bloom<16>, wave: &mut DispatchAccess, next: &DispatchAccess) {
        wave.join_flags(next);
        self.prepare(&next.accesses);
        if wave.accesses.capacity() < 64 {
            // A wave's first join: room for a few dispatches at once.
            wave.accesses.reserve(64 - wave.accesses.len());
            self.keys.reserve(64);
            stores.reserve(16);
        }
        debug_assert_eq!(self.keys.len(), wave.accesses.len());
        let probe = std::mem::take(&mut self.probe);
        for (p, access) in probe.iter().zip(&next.accesses) {
            if bloom.may_hold_index(p.bloom) {
                let mut at = 0;
                let found = loop {
                    match self.keys[at..].iter().position(|&k| k == p.key) {
                        None => break None,
                        Some(i) if wave.accesses[at + i] == *access => break Some(at + i),
                        Some(i) => at += i + 1,
                    }
                };
                if let Some(at) = found {
                    let existing = &mut wave.accesses[at];
                    existing.indirect |= access.indirect;
                    existing.store_only &= access.store_only;
                    continue;
                }
            }
            self.push_probe(stores, bloom, p, access, wave.accesses.len());
            wave.accesses.push(*access);
        }
        self.probe = probe;
    }
}

#[cfg(test)]
impl HotRows {
    /// Drifts of each field [`Self::same`] compares but the rows.
    pub(super) fn drifts() -> [(&'static str, fn(&mut Self)); 6] {
        [
            ("store position", |h| h.stores[0].1 += 1),
            ("store row", |h| h.stores[0].0.0[1] += 1),
            ("store dropped", |h| h.stores.truncate(0)),
            ("all pages", |h| h.all_pages.0[0].0[0] ^= 1 << 7),
            ("stored pages", |h| h.stored_pages.0[2] = Pages([u64::MAX; 4])),
            ("key filter", |h| h.bloom = Bloom::default()),
        ]
    }
}
