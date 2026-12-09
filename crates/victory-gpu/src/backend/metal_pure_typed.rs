//! `VICTORY_METAL_PURE_TYPED` (`goal-33ms/POOL-TYPED.md`): the pure slot
//! pass ([`super::metal_pure_slots`]) answers typed buffer views whose
//! memory has a stable buffer, instead of leaving them to the general path.
//!
//! The general path's `typed_entry` resolves the range's wrapper
//! (`descriptor_window`) and keeps one texture buffer view per (GPU address,
//! bytes, format) in the backend's typed view map. For pool alias memory
//! that address is the section's buffer plus the offset, which does not
//! move while the section lives. The pass resolves only pool aliases, with
//! the same pool buffer lookup as the general path. Direct ranges stay
//! with the general path even if pinned, so it cannot introduce a second
//! GPU name for those bytes. It takes the
//! view from the same map by the same key (`MetalBackend::typed_view`, made
//! there on a miss, over the section buffer), and writes the slot as
//! it writes a buffer slot. A refusal (no Metal format, an offset Metal's
//! linear alignment cannot take, Metal refusing the view) and any range the
//! pass does not take leave the slot to the general path.
//!
//! A view goes when its buffer does: a section's retirement and a pin's end
//! (`retire_title_backing`, `evict_typed` over their GPU ranges, the slots
//! naming them nulled through the pool set), a pin ended at a boundary
//! (`end_pins_locked`, the same eviction). The map is held to [`CAP`]
//! views while the switch is on: past it, a boundary drops the views no
//! slot names (counted, retired behind the submissions in flight).
//!
//! Values: `1` writes; `shadow` lets the general path write first, compares
//! (the entry, the view's identity, the slot's pool stamp memory), then
//! writes the pass's answer, as `1` would. Unset or empty: `1` (the
//! default). `0`, `off` or anything else: off.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Typed {
    Off,
    Shadow,
    On,
}

pub(crate) fn setting_for(value: Option<&str>) -> Typed {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => Typed::On,
        Some("shadow") => Typed::Shadow,
        _ => Typed::Off,
    }
}

/// The switch, read once.
pub(crate) fn setting() -> Typed {
    static SETTING: AtomicU8 = AtomicU8::new(0);
    match SETTING.load(Ordering::Relaxed) {
        1 => Typed::Off,
        2 => Typed::Shadow,
        3 => Typed::On,
        _ => {
            let typed = setting_for(std::env::var("VICTORY_METAL_PURE_TYPED").ok().as_deref());
            SETTING.store(match typed { Typed::Off => 1, Typed::Shadow => 2, Typed::On => 3 }, Ordering::Relaxed);
            if typed != Typed::Off {
                tracing::info!(mode = ?typed, cap = CAP, "Metal: the pure slot pass answers typed buffer views over pool memory (VICTORY_METAL_PURE_TYPED)");
            }
            typed
        }
    }
}

/// Only pool aliases have the same GPU name in both resolution paths.
pub(crate) fn pool_alias_address(range: super::metal_memory::TitleRange, alias_active: bool, bytes: u64) -> Option<u64> {
    match range {
        super::metal_memory::TitleRange::Alias { address, .. } if alias_active && bytes != 0 => Some(address),
        _ => None,
    }
}

/// Views the typed view map keeps while the switch is on.
pub(crate) const CAP: usize = 65_536;
/// What an eviction past [`CAP`] leaves.
pub(crate) const CAP_AFTER: usize = CAP * 3 / 4;

/// Why `typed_view` made no view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No Metal pixel format, or a format of no bytes.
    Format,
    /// The skip from the aligned start is not whole elements, or above 255.
    Align,
    /// Metal refused it.
    Metal,
}

/// Whether a view of `elem`-byte elements can start at `offset` in its
/// buffer: from the offset rounded down to `align`, the rest an element
/// skip of at most 255 (MSC's field) in the entry. The skip, in elements.
pub(crate) fn skip(offset: u64, elem: u64, align: u64) -> Result<u64, Refusal> {
    if elem == 0 { return Err(Refusal::Format); }
    let skip = offset % align.max(1);
    if !skip.is_multiple_of(elem) || skip / elem > 255 { return Err(Refusal::Align); }
    Ok(skip / elem)
}

/// A typed buffer view's place in its buffer, in elements: it starts `skip`
/// elements before the D3D view, at the aligned `start` (bytes), and is
/// `width` elements wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub(crate) skip: u64,
    pub(crate) start: u64,
    pub(crate) width: u32,
}

/// The view of `bytes` at `offset` in `elem`-byte elements ([`skip`]):
/// `width = skip + bytes / elem`, so `width >= skip` for every view, an empty
/// one included. A shader bounds element `c` of the D3D view by
/// `c < width - skip`, and a hardware-bounds mark on the entry (W12-331's
/// `OOB_SAFE` bits) leaves the bound to Metal as `c + skip < width`; both
/// hold only with `width >= skip` (#5904; a mark must take its width from here).
/// [`Refusal::Metal`] past Metal's 32-bit width.
pub(crate) fn geometry(offset: u64, bytes: u64, elem: u64, align: u64) -> Result<Geometry, Refusal> {
    let skip = skip(offset, elem, align)?;
    let width = skip.checked_add(bytes / elem).and_then(|w| u32::try_from(w).ok()).ok_or(Refusal::Metal)?;
    debug_assert!(u64::from(width) >= skip);
    Ok(Geometry { skip, start: offset - skip * elem, width })
}

/// What is counted, per present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Typed slots the pass answered (shadow: computed), and of those the
    /// ones whose view was made then.
    Answered,
    Made,
    /// Typed slots left to the general path: the range is not the pass's
    /// (direct, guest, ...), the view was refused, or no range.
    NotPool,
    RefusedFormat,
    RefusedAlign,
    RefusedMetal,
    /// Shadow: compared; the same entry; the same address with another view
    /// or metadata; another buffer; the general path wrote NULL; raced.
    Compared,
    Same,
    Mismatch,
    OtherBuffer,
    GeneralNull,
    Raced,
    /// The forced dry retirement: typed slots nulled through the index, and
    /// left naming the section after (must be 0).
    ForcedTyped,
    ForcedLeftTyped,
    /// The view map past [`CAP`]: views dropped, and views kept (named).
    Evicted,
    KeptNamed,
}

const COUNTS: usize = 16;
const NAMES: [&str; COUNTS] = [
    "answered", "made", "not_pool", "refused_format", "refused_align", "refused_metal",
    "compared", "same", "mismatch", "other_buffer", "general_null", "raced",
    "forced_typed", "forced_left_typed", "evicted", "kept_named",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// The typed view map's size at the last view made.
static MAP_LEN: AtomicU64 = AtomicU64::new(0);
/// The map grew past [`CAP`]: the next boundary evicts.
static OVER_CAP: AtomicBool = AtomicBool::new(false);

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

pub(crate) fn refused(why: Refusal) -> Count {
    match why {
        Refusal::Format => Count::RefusedFormat,
        Refusal::Align => Count::RefusedAlign,
        Refusal::Metal => Count::RefusedMetal,
    }
}

/// A view was made and the map holds `len`: past [`CAP`] with the switch
/// on, the next boundary evicts.
pub(crate) fn note_map_len(len: usize) {
    MAP_LEN.store(len as u64, Ordering::Relaxed);
    if len > CAP && setting() != Typed::Off { OVER_CAP.store(true, Ordering::Release); }
}

pub(crate) fn take_over_cap() -> bool {
    OVER_CAP.swap(false, Ordering::AcqRel)
}

pub(crate) fn fields(counts: [u64; COUNTS], map_len: u64) -> String {
    let mut out = format!("map_len={map_len}");
    for (name, value) in NAMES.iter().zip(counts) {
        out.push_str(&format!(" {name}={value}"));
    }
    out
}

/// `VICTORY_METAL_TYPED_PURE_FAST`: on by default (Wave 7.3a/7.3b ABBA);
/// `0`, `off` or `false` turns it off ([`super::metal_switch::default_on`]).
///
/// On, with typed slots answered (`VICTORY_METAL_PURE_TYPED`):
/// - a typed slot's title range is looked up in the pass's page cache
///   (`VICTORY_METAL_PURE_PAGE_CACHE`) and section cache as a buffer slot's
///   is, by the same proof (`metal::pure_slots::PurePageRun`): no registry
///   lock, `pool::buffer_for` or section buffer clone while they answer. A
///   range inside a cached Direct window is not pool memory at once
///   ([`page_answer`]); anything else the caches cannot answer is resolved
///   as with the switch off;
/// - the views found are kept for the pass ([`TypedViews`]): no view
///   leaves the typed view map while the pass holds the heaps lock;
/// - the refresh-ahead helper (`VICTORY_METAL_REFRESH_AHEAD=pool`) answers
///   typed slots too ([`pass_mode`]), so they are written ahead instead of
///   being left to the boundary.
pub(crate) fn fast_for(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// The switch, read once.
pub(crate) fn fast() -> bool {
    static FAST: AtomicU8 = AtomicU8::new(0);
    match FAST.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let fast = fast_for(std::env::var("VICTORY_METAL_TYPED_PURE_FAST").ok().as_deref());
            FAST.store(if fast { 2 } else { 1 }, Ordering::Relaxed);
            if fast {
                tracing::info!("Metal: typed slots of the pure pass resolve through its page and section caches, \
                    and the refresh-ahead helper answers them (VICTORY_METAL_TYPED_PURE_FAST)");
            }
            fast
        }
    }
}

/// The typed mode of one pure pass: the boundary's is the switch; the
/// refresh-ahead helper's is off, or on with [`fast`], a pass that writes
/// (`writes`: `Mode::Active`) and the switch on. `shadow` compares after
/// the boundary's general path, which the helper's pass does not run; and
/// `VICTORY_METAL_PARREC=shadow`'s helper pass (`Mode::Shadow`) resolves no
/// typed slot, so it predicts none (the boundary's typed writes stay
/// unanswered there, as without [`fast`]). `setting` (the switch, read once
/// and logged on first read) is asked only when the mode depends on it: a
/// helper pass without [`fast`] never reads it, as before.
pub(crate) fn pass_mode(boundary: bool, writes: bool, fast: bool, setting: impl FnOnce() -> Typed) -> Typed {
    if boundary { return setting(); }
    if fast && writes && setting() == Typed::On { Typed::On } else { Typed::Off }
}

/// A typed range's pool answer, checked after its section was found
/// (`MetalBackend::typed_resolve_at`, and [`fast`]'s cached answer): it
/// stands only if what it was resolved by still reads the same, `before`
/// read before the range resolved and `now` after (the title memory
/// generation, and the range's pool memory; [`fast`] adds its page's
/// provenance epoch). Else `Fallback::Moved`: a remap raced it, which is
/// no refusal, and `pool-verify` counts it raced, not a mismatch
/// (`metal_refresh_ahead::verify_unresolved`).
pub(crate) fn settled<M: PartialEq>(before: M, now: M) -> Result<(), super::metal_pure_slots::Fallback> {
    if before == now { Ok(()) } else { Err(super::metal_pure_slots::Fallback::Moved) }
}

/// Whether a typed range can be a pool alias the pass takes: the
/// precondition of [`pool_alias_address`], asked before the range is.
pub(crate) fn may_be_pool(bytes: u64, alias_active: bool) -> bool {
    alias_active && bytes != 0
}

/// What a page cache entry whose epoch still holds says of typed range
/// `[va, va+bytes)` (`bytes` not 0, [`may_be_pool`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageAnswer {
    /// `title_memory_resolve` of the range answers this alias address
    /// (`AliasPage::alias_of`, `Registry::alias_page`).
    Alias(u64),
    /// It answers `Direct` (`Registry::direct_window`: every non-empty
    /// range inside the window does): never a typed pool alias, pinned or
    /// not, so the general path's (`Count::NotPool`).
    NotPool,
    /// The page does not answer for this range: resolve it.
    Slow,
}

pub(crate) fn page_answer(page: super::metal_pure_page_cache::CachedPurePage, va: u64, bytes: u64) -> PageAnswer {
    use super::metal_pure_page_cache::CachedPurePage;
    match page {
        CachedPurePage::Alias { page, .. } => page.alias_of(va, bytes).map_or(PageAnswer::Slow, PageAnswer::Alias),
        CachedPurePage::Direct { check_start, check_end, .. } => {
            let inside = bytes != 0 && va.checked_add(bytes).is_some_and(|end| check_start <= va && end <= check_end);
            if inside { PageAnswer::NotPool } else { PageAnswer::Slow }
        }
    }
}

/// The key of the typed view map (`MetalBackend::typed_view`): the view's
/// GPU address, bytes and format.
pub(crate) type ViewKey = (u64, u64, u32);

/// [`fast`]: the typed views one pure pass found, by the typed view map's
/// own key. Every removal from that map (`evict_typed`, the cap eviction)
/// runs under the heaps lock, which the pass holds throughout, and the map
/// never replaces an entry (`or_insert`): while the pass runs, a key found
/// here answers what the map would. Refusals are not kept (asked again).
pub(crate) struct TypedViews<V> {
    found: crate::fx::Map<ViewKey, V>,
}

impl<V> Default for TypedViews<V> {
    fn default() -> Self {
        Self { found: crate::fx::Map::default() }
    }
}

impl<V: Copy> TypedViews<V> {
    /// The entry for `key`: kept by this pass, else `ask`ed of the map
    /// (and kept on an answer). Whether it was made then, and whether this
    /// pass had it.
    pub(crate) fn answer<E>(&mut self, key: ViewKey, ask: impl FnOnce() -> Result<(V, bool), E>) -> Result<(V, bool, bool), E> {
        if let Some(&entry) = self.found.get(&key) {
            return Ok((entry, false, true));
        }
        let (entry, made) = ask()?;
        self.found.insert(key, entry);
        Ok((entry, made, false))
    }
}

/// [`fast`]'s counts of one pass, added to the present line once per pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FastTally {
    /// Typed ranges the page cache answered, and pages read for them.
    pub page_hits: u64,
    pub page_fills: u64,
    /// Not pool memory, answered without resolving the range.
    pub not_pool_fast: u64,
    /// Resolved as with the switch off.
    pub slow: u64,
    /// Entries the pass's [`TypedViews`] held.
    pub views_kept: u64,
    /// Cached answers a remap raced after the section was found ([`settled`]):
    /// left to the general path as `Fallback::Moved`.
    pub moved: u64,
}

const FAST_COUNTS: usize = 6;
const FAST_NAMES: [&str; FAST_COUNTS] = ["fast_page_hits", "fast_page_fills", "fast_not_pool", "fast_slow", "fast_views_kept", "fast_moved"];
static FAST_COUNTERS: [AtomicU64; FAST_COUNTS] = [const { AtomicU64::new(0) }; FAST_COUNTS];

impl FastTally {
    fn values(&self) -> [u64; FAST_COUNTS] {
        [self.page_hits, self.page_fills, self.not_pool_fast, self.slow, self.views_kept, self.moved]
    }

    /// A page whose epoch held (`cached`; else just read) gave `answer`
    /// for a typed range: a page hit only if the page answers for the
    /// whole range. A range running out of the page ([`PageAnswer::Slow`])
    /// is resolved as with the switch off and counted there (`slow`), not
    /// as a hit too.
    pub(crate) fn note_page(&mut self, cached: bool, answer: PageAnswer) -> PageAnswer {
        if cached && answer != PageAnswer::Slow { self.page_hits += 1; }
        answer
    }

    pub(crate) fn flush(&mut self) {
        for (counter, n) in FAST_COUNTERS.iter().zip(std::mem::take(self).values()) {
            if n != 0 { counter.fetch_add(n, Ordering::Relaxed); }
        }
    }
}

/// The present line's [`fast`] fields: none with the switch off, and its
/// counters (`take`, which drains them) left untouched then.
pub(crate) fn fast_fields(on: bool, take: impl FnOnce() -> [u64; FAST_COUNTS]) -> String {
    if !on { return String::new(); }
    FAST_NAMES.iter().zip(take()).map(|(name, value)| format!(" {name}={value}")).collect()
}

#[cfg(windows)]
pub(crate) use views::*;

#[cfg(windows)]
mod views {
    use super::*;
    use std::sync::Mutex;
    use victory_metal::texture::Texture;

    /// Views dropped under the heaps lock (a pin ended at a boundary, the
    /// map past its cap), retired at the next title backing reclaim behind
    /// the newest submission.
    static ENDED: Mutex<Vec<Texture>> = Mutex::new(Vec::new());

    pub(crate) fn park(views: impl IntoIterator<Item = Texture>) {
        ENDED.lock().unwrap_or_else(|e| e.into_inner()).extend(views);
    }

    pub(crate) fn take_parked() -> Vec<Texture> {
        std::mem::take(&mut *ENDED.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The typed buffer view a `View` describes: its title range and format.
    /// `named`: the buffer it names, read under the views lock
    /// ([`super::super::metal_heap::entry_named`]).
    pub(crate) fn typed_window(view: &crate::descriptor::View, named: Option<(u64, u64)>) -> Option<(u64, u64, u32)> {
        match super::super::metal_heap::entry_named(view, named, &mut |_, _| 0) {
            Err(super::super::metal_heap::Missing::Typed { va, bytes, format }) => Some((va, bytes, format)),
            _ => None,
        }
    }

    /// The present line (`MetalPureTyped`), while the switch is on.
    pub(crate) fn log_present(frame: u64) {
        let counts = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
        let mode = if setting() == Typed::On { "on" } else { "shadow" };
        let fast = fast_fields(fast(), || std::array::from_fn(|i| FAST_COUNTERS[i].swap(0, Ordering::Relaxed)));
        tracing::info!("MetalPureTyped frame={frame} mode={mode} {}{fast}", fields(counts, MAP_LEN.load(Ordering::Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_is_never_narrower_than_its_skip() {
        // The shader's bounds `c < width - skip` (and Metal's `c + skip < width` under the
        // hardware-bounds marks) rest on `width >= skip`, empty and sub-element views included.
        for align in [1u64, 4, 16, 64, 256] {
            for elem in [1u64, 2, 4, 8, 12, 16] {
                for offset in 0..2 * align {
                    for bytes in [0u64, 1, elem - 1, elem, 3 * elem + 1, 1 << 20] {
                        if let Ok(g) = geometry(offset, bytes, elem, align) {
                            assert!(u64::from(g.width) >= g.skip, "{offset} {bytes} {elem} {align}: {g:?}");
                            assert_eq!(g.skip, skip(offset, elem, align).unwrap());
                            assert_eq!(g.start + g.skip * elem, offset);
                            assert_eq!(u64::from(g.width), g.skip + bytes / elem);
                        }
                    }
                }
            }
        }
        assert_eq!(geometry(48, 0, 16, 64), Ok(Geometry { skip: 3, start: 0, width: 3 }));
        assert_eq!(geometry(4, 64, 4, 16), Ok(Geometry { skip: 1, start: 0, width: 17 }));
        assert_eq!(geometry(0, 4 << 32, 1, 1), Err(Refusal::Metal), "wider than Metal's u32 width");
        assert_eq!(geometry(2, 8, 4, 16), Err(Refusal::Align));
    }

    #[test]
    fn the_switch_is_off_unless_one_or_shadow() {
        // on by default; `0` (or `off`, or anything unknown) turns it off
        assert_eq!(setting_for(None), Typed::On);
        assert_eq!(setting_for(Some("")), Typed::On);
        assert_eq!(setting_for(Some("on")), Typed::On);
        assert_eq!(setting_for(Some("0")), Typed::Off);
        assert_eq!(setting_for(Some(" off ")), Typed::Off);
        assert_eq!(setting_for(Some("yes")), Typed::Off);
        assert_eq!(setting_for(Some("1")), Typed::On);
        assert_eq!(setting_for(Some("shadow")), Typed::Shadow);
    }

    #[test]
    fn typed_slots_use_only_the_general_paths_pool_alias() {
        use super::super::metal_memory::TitleRange;
        let alias = TitleRange::Alias { address: 0x20000, start: 0x20000, end: 0x30000 };
        assert_eq!(pool_alias_address(alias, true, 16), Some(0x20000));
        assert_eq!(pool_alias_address(alias, false, 16), None);
        assert_eq!(pool_alias_address(alias, true, 0), None);
        for range in [TitleRange::Direct { start: 0x10000, end: 0x20000 },
            TitleRange::Guest { start: 0x10000, end: 0x20000 }, TitleRange::Host, TitleRange::Remappable] {
            assert_eq!(pool_alias_address(range, true, 16), None);
        }
    }

    #[test]
    fn a_view_starts_aligned_and_skips_whole_elements_up_to_255() {
        assert_eq!(skip(0, 16, 256), Ok(0));
        assert_eq!(skip(512 + 48, 16, 256), Ok(3));
        assert_eq!(skip(256 + 8, 16, 256), Err(Refusal::Align));
        assert_eq!(skip(1020, 4, 4096), Ok(255));
        assert_eq!(skip(1024, 4, 4096), Err(Refusal::Align));
        assert_eq!(skip(64, 0, 256), Err(Refusal::Format));
        // No alignment asked: every offset is its own start.
        assert_eq!(skip(12, 4, 0), Ok(0));
    }

    #[test]
    fn the_present_line_names_every_count() {
        let mut counts = [0; COUNTS];
        counts[Count::ForcedLeftTyped as usize] = 2;
        let line = fields(counts, 1234);
        assert!(line.starts_with("map_len=1234 answered=0 made=0 not_pool=0"));
        assert!(line.contains(" forced_left_typed=2 "));
        assert!(line.ends_with(" kept_named=0"));
        assert_eq!(line.matches('=').count(), 1 + COUNTS);
        assert_eq!(refused(Refusal::Align), Count::RefusedAlign);
        assert!(CAP_AFTER < CAP);
    }

    #[test]
    fn the_fast_switch_is_on_unless_turned_off() {
        assert!(fast_for(None), "on by default");
        assert!(fast_for(Some("")));
        assert!(fast_for(Some("1")));
        assert!(fast_for(Some(" on ")));
        assert!(!fast_for(Some("0")));
        assert!(!fast_for(Some("off")));
        assert!(!fast_for(Some("false")));
    }

    #[test]
    fn without_the_fast_switch_each_pass_keeps_its_base_typed_mode() {
        // Base: the boundary's mode is the switch, the helper's always off.
        for setting in [Typed::Off, Typed::Shadow, Typed::On] {
            for writes in [false, true] {
                assert_eq!(pass_mode(true, writes, false, || setting), setting);
                // The fast switch leaves the boundary's mode alone.
                assert_eq!(pass_mode(true, writes, true, || setting), setting);
                // The helper never reads the switch without the fast one,
                // as base never did (no first read, no log, from its thread).
                assert_eq!(pass_mode(false, writes, false, || panic!("read the switch")), Typed::Off);
            }
        }
    }

    #[test]
    fn with_the_fast_switch_the_helper_answers_typed_slots_only_when_on() {
        assert_eq!(pass_mode(false, true, true, || Typed::On), Typed::On);
        // Shadow compares after the general path, which the helper does not run.
        assert_eq!(pass_mode(false, true, true, || Typed::Shadow), Typed::Off);
        assert_eq!(pass_mode(false, true, true, || Typed::Off), Typed::Off);
    }

    #[test]
    fn the_parrec_shadow_helper_claims_no_typed_slot() {
        // VICTORY_METAL_PARREC=shadow: the helper's pass is `Mode::Shadow`
        // (computes, writes nothing), which resolves no typed slot, so its
        // mode says so rather than claim them; the switch is not read.
        for fast in [false, true] {
            assert_eq!(pass_mode(false, false, fast, || panic!("read the switch")), Typed::Off);
        }
    }

    #[test]
    fn a_typed_answer_stands_only_if_nothing_moved_after_its_section_was_found() {
        use super::super::metal_pure_slots::Fallback;
        // (generation, (page epoch, pool memory)) as the fast path reads them.
        let before = (7u64, (3u64, 0xa1u64));
        assert_eq!(settled(before, before), Ok(()));
        // A remap after the page and section answered: the range's pool
        // memory moved, its page's epoch moved, or any remap ran.
        assert_eq!(settled(before, (7, (3, 0xa2))), Err(Fallback::Moved));
        assert_eq!(settled(before, (7, (4, 0xa1))), Err(Fallback::Moved));
        assert_eq!(settled(before, (8, (3, 0xa1))), Err(Fallback::Moved));
    }

    #[test]
    fn a_stale_bucket_entry_is_refreshed_so_the_next_same_bucket_lookup_succeeds() {
        use super::super::metal_pure_page_cache::{BatchCounts, BucketPoolMemory};
        use super::super::metal_pure_slots::Fallback;
        use crate::descriptor::SlotMemory;

        let mut buckets = BucketPoolMemory::default();
        let mut counts = BatchCounts::default();
        let (va1, va2, bytes) = (0x4000_0000u64, 0x4000_1000u64, 256u64);
        let old_mem = SlotMemory { title: 1, wrappers: 0 };
        let new_mem = SlotMemory { title: 2, wrappers: 0 };

        // Prime the 4 MiB bucket with `old_mem`.
        assert_eq!(buckets.get_with(va1, bytes, &mut counts, |_, _| old_mem), old_mem);

        // First typed lookup sees `old_mem` from the bucket, then a remap moves
        // the live pool memory to `new_mem`: reject with Moved AND refresh the bucket.
        let before1 = buckets.get_with(va1, bytes, &mut counts, |_, _| panic!("bucket should hit"));
        assert_eq!(before1, old_mem);
        if new_mem != before1 {
            buckets.refresh_bucket(va1, bytes, new_mem);
        }
        assert_eq!(settled((7u64, 3u64, before1), (7u64, 3u64, new_mem)), Err(Fallback::Moved));

        // Second stable lookup in the same 4 MiB bucket reads the refreshed
        // `new_mem` and succeeds instead of repeating Moved for the rest of the pass.
        let before2 = buckets.get_with(va2, bytes, &mut counts, |_, _| panic!("refreshed bucket should hit"));
        assert_eq!(before2, new_mem);
        assert_eq!(settled((8u64, 4u64, before2), (8u64, 4u64, new_mem)), Ok(()));
    }

    #[test]
    fn pool_verify_counts_an_unrelated_remap_during_typed_recompute_as_a_race() {
        use super::super::metal_refresh_ahead::{Count as Ahead, verify_unresolved};
        use super::super::metal_pure_slots::Fallback;
        // A remap in another bucket bumped the generation; the sampled slot's
        // pool memory (so its stamp) still holds.
        let why = settled((41u64, 0x5eedu64), (42, 0x5eed)).unwrap_err();
        assert_eq!(why, Fallback::Moved, "a race, not a typed refusal");
        let holds = true;
        assert_eq!(verify_unresolved(why == Fallback::Moved, holds), Ahead::VerifyRaced);
        // What `Fallback::Typed` (a refusal) would have counted.
        assert_eq!(verify_unresolved(false, holds), Ahead::VerifyMismatch);
    }

    #[test]
    fn a_page_hit_is_counted_only_for_a_range_inside_the_page() {
        use super::super::metal_pure_page_cache::CachedPurePage;
        let page = alias_page();
        let cached = CachedPurePage::Alias { page, epoch: 3 };
        let mut tally = FastTally::default();
        // Inside: a hit.
        let inside = page_answer(cached, page.start + 0x40, 16);
        assert_eq!(tally.note_page(true, inside), PageAnswer::Alias(page.alias + 0x40));
        // Running out of the page: resolved slowly, not a hit too.
        let across = page_answer(cached, page.end - 8, 16);
        assert_eq!(tally.note_page(true, across), PageAnswer::Slow);
        // A page just read is a fill, not a hit.
        assert_eq!(tally.note_page(false, inside), inside);
        // A cached Direct window answering NotPool is a hit.
        let direct = CachedPurePage::Direct { check_start: 0x3_0040_0000, check_end: 0x3_0140_0000, epoch: 9 };
        assert_eq!(tally.note_page(true, page_answer(direct, 0x3_0040_0000, 16)), PageAnswer::NotPool);
        assert_eq!(tally.page_hits, 2);
    }

    #[test]
    fn may_be_pool_is_the_pool_alias_precondition() {
        use super::super::metal_memory::TitleRange;
        let alias = TitleRange::Alias { address: 0x20000, start: 0x20000, end: 0x30000 };
        for bytes in [0, 1, 4, 16, 0x1_0000, u64::MAX] {
            for active in [false, true] {
                assert_eq!(may_be_pool(bytes, active), pool_alias_address(alias, active, bytes).is_some(),
                    "bytes={bytes} active={active}");
            }
        }
    }

    fn alias_page() -> super::super::title_memory::AliasPage {
        super::super::title_memory::AliasPage {
            start: 0x2_0010_0000,
            end: 0x2_0020_0000,
            alias: 0x10_0040_0000,
            section_start: 0x10_0000_0000,
            section_end: 0x10_1000_0000,
        }
    }

    #[test]
    fn a_cached_alias_page_answers_the_registrys_alias_or_asks_again() {
        use super::super::metal_pure_page_cache::CachedPurePage;
        let page = alias_page();
        let cached = CachedPurePage::Alias { page, epoch: 3 };
        let span = page.end - page.start;
        // Inside: the alias address, at any (misaligned) offset and length.
        for (offset, bytes) in [(0, 1), (0, span), (4, 12), (0x333, 0x10), (span - 16, 16), (span - 1, 1)] {
            let va = page.start + offset;
            assert_eq!(page_answer(cached, va, bytes), PageAnswer::Alias(page.alias + offset), "offset={offset:#x} bytes={bytes}");
            assert_eq!(Some(page.alias + offset), page.alias_of(va, bytes));
        }
        // Past the page's end, before its start, or wrapping: asked again.
        assert_eq!(page_answer(cached, page.end - 16, 17), PageAnswer::Slow);
        assert_eq!(page_answer(cached, page.end, 1), PageAnswer::Slow);
        assert_eq!(page_answer(cached, page.start - 1, 2), PageAnswer::Slow);
        assert_eq!(page_answer(cached, page.start + 16, u64::MAX), PageAnswer::Slow);
        assert_eq!(page_answer(cached, u64::MAX - 4, 16), PageAnswer::Slow);
    }

    #[test]
    fn the_cached_alias_and_its_section_give_the_pool_buffers_offset() {
        use super::super::metal_pure_page_cache::CachedPurePage;
        use super::super::metal_pure_slots::{Fallback, section_offset};
        let page = alias_page();
        let cached = CachedPurePage::Alias { page, epoch: 3 };
        // The section holding the page's alias, as `pool::section_at` would give it.
        // It ends inside the page's alias range, so a range can run past it.
        let (start, end) = (0x10_0000_0000u64, 0x10_0048_0000u64);
        let at = |va: u64, bytes: u64| match page_answer(cached, va, bytes) {
            PageAnswer::Alias(alias) => section_offset(start, end, alias, bytes),
            other => panic!("{other:?}"),
        };
        // The offset in the section is the alias's: the typed view map key
        // (section GPU address + offset, bytes, format) is the general path's.
        assert_eq!(at(page.start, 256), Some(Ok(page.alias - start)));
        assert_eq!(at(page.start + 0x48, 24), Some(Ok(page.alias - start + 0x48)));
        // A range running past the section: `PastSection` (the pass's NotPool).
        let last = page.start + (end - page.alias) - 8;
        assert_eq!(at(last, 8), Some(Ok(end - 8 - start)));
        assert_eq!(at(last, 16), Some(Err(Fallback::PastSection)));
        // Another section: not this one's to answer (the pool is asked).
        assert_eq!(section_offset(end, end + 0x1000, page.alias, 16), None);
    }

    #[test]
    fn a_cached_direct_window_is_not_pool_only_for_ranges_inside_it() {
        use super::super::metal_pure_page_cache::CachedPurePage;
        let (check_start, check_end) = (0x3_0040_0000u64, 0x3_0140_0000u64);
        let cached = CachedPurePage::Direct { check_start, check_end, epoch: 9 };
        assert_eq!(page_answer(cached, check_start, 1), PageAnswer::NotPool);
        assert_eq!(page_answer(cached, check_start + 0x1234, 0x40), PageAnswer::NotPool);
        assert_eq!(page_answer(cached, check_end - 16, 16), PageAnswer::NotPool);
        // Crossing the window, before it, empty or wrapping: asked again.
        assert_eq!(page_answer(cached, check_end - 16, 17), PageAnswer::Slow);
        assert_eq!(page_answer(cached, check_start - 1, 2), PageAnswer::Slow);
        assert_eq!(page_answer(cached, check_start + 16, 0), PageAnswer::Slow);
        assert_eq!(page_answer(cached, check_start + 16, u64::MAX), PageAnswer::Slow);
    }

    #[test]
    fn the_passs_typed_views_answer_by_the_maps_key_and_keep_no_refusal() {
        let mut views = TypedViews::<u32>::default();
        let mut asked = 0;
        let mut ask = |entry: Result<u32, Refusal>, made: bool| {
            asked += 1;
            entry.map(|entry| (entry, made))
        };
        let key = (0x10_0000_0100, 256, 41);
        assert_eq!(views.answer(key, || ask(Ok(7), true)), Ok((7, true, false)));
        // Kept: the same key answers without the map, never "made" again.
        assert_eq!(views.answer(key, || ask(Ok(99), true)), Ok((7, false, true)));
        // Another address, length or format is another view.
        assert_eq!(views.answer((key.0 + 16, 256, 41), || ask(Ok(8), false)), Ok((8, false, false)));
        assert_eq!(views.answer((key.0, 128, 41), || ask(Ok(9), false)), Ok((9, false, false)));
        assert_eq!(views.answer((key.0, 256, 42), || ask(Ok(10), true)), Ok((10, true, false)));
        // A refusal is not kept: asked again.
        let refused = (0x10_0000_0208, 64, 2);
        assert_eq!(views.answer(refused, || ask(Err(Refusal::Align), false)), Err(Refusal::Align));
        assert_eq!(views.answer(refused, || ask(Ok(11), true)), Ok((11, true, false)));
        drop(ask);
        assert_eq!(asked, 6);
    }

    #[test]
    fn the_fast_fields_join_the_present_line_only_with_the_switch() {
        let counts = [1, 2, 3, 4, 5, 6];
        // Off: the counters are not drained (no swaps on the present line).
        assert_eq!(fast_fields(false, || panic!("drained the fast counters")), "");
        assert_eq!(fast_fields(true, || counts),
            " fast_page_hits=1 fast_page_fills=2 fast_not_pool=3 fast_slow=4 fast_views_kept=5 fast_moved=6");
        let mut tally = FastTally { page_hits: 1, slow: 2, ..FastTally::default() };
        tally.flush();
        assert_eq!(tally, FastTally::default());
    }
}
