use std::collections::{BTreeMap, BTreeSet};

use crate::retire::MemoryPolicy;

/// Reserve a prospective wrapper under the span-map lock. The charge
/// survives an unlocked allocation and is converted or rolled back by the
/// publisher. Retired but still resident bytes remain in `resident`.
pub(crate) fn reserve_span(resident: u64, reserved: &mut u64, bytes: u64, limit: u64) -> Result<(), u64> {
    let total = resident.checked_add(*reserved).and_then(|charged| charged.checked_add(bytes)).ok_or(u64::MAX)?;
    let excess = total.saturating_sub(limit);
    if excess != 0 { return Err(excess); }
    *reserved += bytes;
    Ok(())
}

/// Wrapped spans' budget: above the ~5 GiB working set seen in 3D (run
/// 140f), which a 5 GiB budget evicted and re-wrapped every submission.
/// The most wrappers hold: what they may hold at a time is their share of
/// the one VRAM ceiling ([`crate::retire::Ceiling::wrapped_limit`]).
pub(crate) const WRAPPED_BUDGET: u64 = 7 << 30;
/// How far below a ceiling one eviction goes, so the wraps that follow fit
/// without evicting again at the next boundary.
pub(crate) const PRESSURE_HEADROOM: u64 = 512 << 20;
/// Submissions (about two frames) a span must have gone unused before an
/// eviction that does not wait for the GPU may take it.
pub const EVICT_MIN_AGE: u64 = 64;
pub(crate) const GRID: u64 = 2 << 20;
const PAGE: u64 = 64 << 10;

pub(crate) fn wrapped_budget(value: Option<&str>, policy: MemoryPolicy) -> u64 {
    let default = if policy == MemoryPolicy::EmergencyOnly { u64::MAX } else { WRAPPED_BUDGET };
    value.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(default, |mib| mib.saturating_mul(1 << 20))
}

/// Prefer one canonical window over sliding, page-aligned ranges. Bounds
/// must be page aligned and may cut through the canonical grid.
pub(crate) fn canonical_bounds(start: u64, end: u64, lo: u64, hi: u64, window: u64) -> Option<(u64, u64)> {
    let lo = lo.checked_next_multiple_of(PAGE)?;
    let hi = hi & !(PAGE - 1);
    if start >= end || start < lo || end > hi { return None; }
    Some(((start & !(window - 1)).max(lo), end.checked_next_multiple_of(window).unwrap_or(hi).min(hi)))
}

/// The bounds a new wrapper of page-aligned `[start, end)` takes inside the
/// permitted extent `[lo, hi)`. A guest extent is already the window the
/// backend chose (whole chunks for a short view, a whole scatter pool for a
/// long one) and is wrapped as it is, so every view of it shares one
/// wrapper; other provenance snaps to the canonical `window` grid.
pub(crate) fn wrap_bounds(start: u64, end: u64, lo: u64, hi: u64, window: u64, guest: bool) -> Option<(u64, u64)> {
    if !guest { return canonical_bounds(start, end, lo, hi, window); }
    let aligned = lo.is_multiple_of(PAGE) && hi.is_multiple_of(PAGE);
    (aligned && start < end && lo <= start && end <= hi).then_some((lo, hi))
}

/// Guest wrappers made since the start: how many, their bytes, the
/// largest, and of them those over a host-mapped reservation
/// (xmem's host remap), to compare the two page mappings.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestWraps {
    pub count: u64,
    pub bytes: u64,
    pub max: u64,
    pub host_count: u64,
    pub host_bytes: u64,
}

impl GuestWraps {
    pub(crate) fn made(&mut self, bytes: u64, host: bool) {
        self.count += 1;
        self.bytes += bytes;
        self.max = self.max.max(bytes);
        if host {
            self.host_count += 1;
            self.host_bytes += bytes;
        }
    }
}

pub(crate) struct Span<T> {
    pub(crate) value: T,
    pub(crate) last_used_serial: u64,
}

pub(crate) struct SpanMap<T> {
    entries: BTreeMap<(u64, u64), Span<T>>,
    // The maximum length in each class bounds a covering span's start.
    classes: BTreeMap<u32, BTreeSet<(u64, u64)>>,
    /// The stable map: each insert and removal bumps [`crate::STABLE_SPANS_EPOCH`].
    epoch: bool,
}

impl<T> Default for SpanMap<T> {
    fn default() -> Self {
        Self { entries: BTreeMap::new(), classes: BTreeMap::new(), epoch: false }
    }
}

impl<T> SpanMap<T> {
    fn class(start: u64, end: u64) -> u32 {
        64 - (end - start - 1).leading_zeros()
    }

    pub(crate) fn get(&self, key: (u64, u64)) -> Option<&Span<T>> {
        self.entries.get(&key)
    }

    pub(crate) fn covering(&mut self, start: u64, end: u64, lo: u64, hi: u64, serial: u64) -> Option<((u64, u64), &T)> {
        let mut best: Option<(u64, u64)> = None;
        for (&class, keys) in &self.classes {
            let max_len = 1u64.checked_shl(class).unwrap_or(u64::MAX);
            let first = end.saturating_sub(max_len).max(lo);
            if first > start { continue; }
            for &(s, e) in keys.range((first, 0)..=(start, u64::MAX)) {
                if e >= end && e <= hi && best.is_none_or(|(a, b)| e - s < b - a) {
                    best = Some((s, e));
                }
            }
        }
        let key = best?;
        let span = self.entries.get_mut(&key)?;
        span.last_used_serial = serial;
        Some((key, &span.value))
    }

    /// Every span holding `[start, end)`, without touching its age.
    pub(crate) fn all_covering(&self, start: u64, end: u64) -> Vec<((u64, u64), &T)> {
        let mut found = Vec::new();
        for (&class, keys) in &self.classes {
            let max_len = 1u64.checked_shl(class).unwrap_or(u64::MAX);
            let first = end.saturating_sub(max_len);
            if first > start { continue; }
            for &(s, e) in keys.range((first, 0)..=(start, u64::MAX)) {
                if e >= end && let Some(span) = self.entries.get(&(s, e)) {
                    found.push(((s, e), &span.value));
                }
            }
        }
        found
    }

    pub(crate) fn insert(&mut self, key: (u64, u64), value: T, serial: u64) {
        self.classes.entry(Self::class(key.0, key.1)).or_default().insert(key);
        self.entries.insert(key, Span { value, last_used_serial: serial });
        self.bump();
    }

    fn bump(&self) {
        if self.epoch {
            crate::STABLE_SPANS_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    pub(crate) fn remove(&mut self, key: (u64, u64)) -> Option<T> {
        let span = self.entries.remove(&key)?;
        let class = Self::class(key.0, key.1);
        if let Some(keys) = self.classes.get_mut(&class) {
            keys.remove(&key);
            if keys.is_empty() { self.classes.remove(&class); }
        }
        self.bump();
        Some(span.value)
    }

    /// The newest serial any span overlapping `[at, at+len)` was used at (0: none).
    pub(crate) fn newest_use_overlapping(&self, at: u64, len: u64) -> u64 {
        if len == 0 { return 0; }
        let end = at.saturating_add(len);
        self.entries.range(..(end, 0)).filter(|&(&(_, stop), _)| at < stop).map(|(_, span)| span.last_used_serial).max().unwrap_or(0)
    }

    pub(crate) fn take_overlapping(&mut self, at: u64, len: u64) -> Vec<((u64, u64), T)> {
        if len == 0 { return Vec::new(); }
        let end = at.saturating_add(len);
        let keys: Vec<_> = self.entries.range(..(end, 0)).filter(|&(&(_, stop), _)| at < stop).map(|(&key, _)| key).collect();
        keys.into_iter().filter_map(|key| self.remove(key).map(|value| (key, value))).collect()
    }
}

/// Guest remaps invalidate snapshots without changing permanent aliases.
pub(crate) struct SpanMaps<T> {
    pub(crate) stable: SpanMap<T>,
    pub(crate) guest: SpanMap<T>,
}

impl<T> Default for SpanMaps<T> {
    fn default() -> Self {
        Self { stable: SpanMap { epoch: true, ..SpanMap::default() }, guest: SpanMap::default() }
    }
}

impl<T> SpanMaps<T> {
    /// Oldest eligible wrappers across both provenance maps. A caller must
    /// still invalidate descriptor addresses and retire the removed values.
    pub(crate) fn take_lru(&mut self, bytes: u64, room: u64, completed: u64, mut idle: impl FnMut(&T) -> bool) -> Vec<T> {
        if room == 0 || bytes == 0 { return Vec::new(); }
        let mut candidates = Vec::new();
        for (guest, map) in [(false, &self.stable), (true, &self.guest)] {
            candidates.extend(map.entries.iter().filter(|(_, span)| span.last_used_serial <= completed && idle(&span.value))
                .map(|(&key, span)| (span.last_used_serial, key, guest)));
        }
        candidates.sort_unstable();
        let mut removed = Vec::new();
        let mut freed = 0u64;
        for (_, key, guest) in candidates {
            if freed >= bytes { break; }
            if key.1 - key.0 > room - freed { continue; }
            let map = if guest { &mut self.guest } else { &mut self.stable };
            if let Some(value) = map.remove(key) {
                freed = freed.saturating_add(key.1 - key.0);
                removed.push(value);
            }
        }
        removed
    }

    /// The newest serial a span of either map overlapping `[at, at+len)` was used at (0: none).
    pub(crate) fn newest_use_overlapping(&self, at: u64, len: u64) -> u64 {
        self.stable.newest_use_overlapping(at, len).max(self.guest.newest_use_overlapping(at, len))
    }

    /// Whether [`SpanMaps::take_lru`] could remove anything once `serial` completes.
    pub(crate) fn any_evictable(&self, serial: u64, mut idle: impl FnMut(&T) -> bool) -> bool {
        [&self.stable, &self.guest].into_iter()
            .any(|map| map.entries.values().any(|span| span.last_used_serial <= serial && idle(&span.value)))
    }
}

/// Bytes to evict: the larger of the excess over the total ceiling and the
/// excess of wrapped spans over their budget.
pub(crate) fn eviction_target(allocated: u64, total_limit: u64, span_bytes: u64, wrapped_budget: u64) -> u64 {
    allocated.saturating_sub(total_limit).max(span_bytes.saturating_sub(wrapped_budget))
}

/// The newest serial a span may have last been used at to be evicted once
/// `completed` has finished, `min_age` submissions earlier.
pub(crate) fn lru_eligible(completed: u64, min_age: u64) -> u64 {
    completed.saturating_sub(min_age)
}

/// Pending LRU pressure on wrapped spans. Refused admissions record their
/// excess (what was missing, not what was asked for), and each boundary
/// turns current usage and those excesses into one target, with headroom.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pressure {
    /// Bytes the next LRU eviction removes, recomputed at each boundary.
    pub(crate) bytes: u64,
    /// Refused admissions since the last boundary: excess over the total
    /// ceiling and over the wrapped budget. Each counts once, then drops.
    requests: (u64, u64),
    last_attempt: Option<u64>,
}

impl Pressure {
    /// An allocation was refused `excess` bytes past the total ceiling.
    pub(crate) fn request_total(&mut self, excess: u64) {
        self.requests.0 = self.requests.0.max(excess);
        self.raise(excess);
    }

    /// A wrapper was refused `excess` bytes past the wrapped budget.
    pub(crate) fn request_wrapped(&mut self, excess: u64) {
        self.requests.1 = self.requests.1.max(excess);
        self.raise(excess);
    }

    fn raise(&mut self, bytes: u64) {
        if bytes == 0 { return; }
        if self.bytes == 0 {
            self.last_attempt = None;
        }
        self.bytes = self.bytes.max(bytes);
    }

    pub(crate) fn pending(&self) -> bool {
        self.bytes != 0
    }

    /// Whether no eviction has been tried yet for spans last used through
    /// serial `eligible` ([`lru_eligible`]): one LRU scan per serial.
    pub(crate) fn ready(&self, eligible: u64) -> bool {
        self.pending() && self.last_attempt != Some(eligible)
    }

    /// Replace a possibly stale target with what usage needs now and the
    /// excesses refused since the last boundary, plus [`PRESSURE_HEADROOM`].
    /// Zero clears the pressure.
    pub(crate) fn retarget(&mut self, allocated: u64, total_limit: u64, span_bytes: u64, wrapped_budget: u64) -> u64 {
        let (total, wrapped) = std::mem::take(&mut self.requests);
        let excess = eviction_target(allocated, total_limit, span_bytes, wrapped_budget).max(total).max(wrapped);
        let target = if excess == 0 { 0 } else { excess.saturating_add(PRESSURE_HEADROOM) };
        if target == 0 {
            self.clear();
        } else {
            if self.bytes == 0 {
                self.last_attempt = None;
            }
            self.bytes = target;
        }
        target
    }

    /// [`Pressure::retarget`] with `retired_pending` bytes already evicted
    /// and sealed for retirement: still resident and charged as wrapped
    /// until the GPU passes them, but freed without evicting again. Without
    /// this, every boundary while the GPU lags would evict the same excess.
    pub(crate) fn retarget_released(&mut self, allocated: u64, total_limit: u64, span_bytes: u64, wrapped_budget: u64, retired_pending: u64) -> u64 {
        self.retarget(allocated.saturating_sub(retired_pending), total_limit, span_bytes.saturating_sub(retired_pending), wrapped_budget)
    }

    pub(crate) fn clear(&mut self) {
        self.bytes = 0;
        self.requests = (0, 0);
    }

    /// An eviction of spans eligible through `eligible` removed `freed` bytes.
    pub(crate) fn evicted(&mut self, eligible: u64, freed: u64) {
        self.last_attempt = Some(eligible);
        self.bytes = self.bytes.saturating_sub(freed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_wraps_keep_the_largest_and_split_out_host_mapped_ones() {
        let mut wraps = GuestWraps::default();
        wraps.made(2 * GRID, false);
        wraps.made(PAGE, true);
        wraps.made(GRID, true);
        assert_eq!(wraps, GuestWraps { count: 3, bytes: 3 * GRID + PAGE, max: 2 * GRID, host_count: 2, host_bytes: GRID + PAGE });
    }

    #[test]
    fn canonical_grid_reuses_sliding_windows_and_clamps_at_mapping_bounds() {
        assert_eq!(canonical_bounds(PAGE, 2 * GRID + PAGE, 0, 8 * GRID, GRID), Some((0, 3 * GRID)));
        assert_eq!(canonical_bounds(2 * PAGE, 2 * GRID + 2 * PAGE, 0, 8 * GRID, GRID), Some((0, 3 * GRID)));
        assert_eq!(canonical_bounds(PAGE, 2 * GRID + PAGE, PAGE, 2 * GRID + PAGE, GRID), Some((PAGE, 2 * GRID + PAGE)));
        assert_eq!(canonical_bounds(PAGE, 2 * GRID + PAGE, 2 * PAGE, 3 * GRID, GRID), None);
        assert_eq!(wrapped_budget(None, crate::retire::MemoryPolicy::Adaptive), 7 << 30);
        assert_eq!(wrapped_budget(Some("7168"), crate::retire::MemoryPolicy::Adaptive), 7168 << 20);
        assert_eq!(wrapped_budget(Some("128"), crate::retire::MemoryPolicy::Adaptive), 128 << 20);
    }

    #[test]
    fn covering_lookup_reaches_before_the_containing_chunk() {
        let mut map = SpanMap::default();
        map.insert((0, 4 * GRID), 1, 1);
        map.insert((2 * GRID, 3 * GRID), 2, 1);
        assert_eq!(map.covering(3 * GRID - PAGE, 3 * GRID + PAGE, 0, 4 * GRID, 5), Some(((0, 4 * GRID), &1)));
        assert_eq!(map.get((0, 4 * GRID)).unwrap().last_used_serial, 5);
        assert!(map.covering(PAGE, 2 * GRID, PAGE, 4 * GRID, 6).is_none());
    }

    #[test]
    fn all_covering_finds_every_holding_span_and_leaves_ages() {
        let mut map = SpanMap::default();
        map.insert((0, 4 * GRID), 1, 1);
        map.insert((2 * GRID, 3 * GRID), 2, 1);
        map.insert((3 * GRID, 4 * GRID), 3, 1);
        let mut found = map.all_covering(2 * GRID + PAGE, 2 * GRID + 2 * PAGE);
        found.sort_unstable();
        assert_eq!(found, vec![((0, 4 * GRID), &1), ((2 * GRID, 3 * GRID), &2)]);
        assert_eq!(map.get((0, 4 * GRID)).unwrap().last_used_serial, 1);
        assert!(map.all_covering(3 * GRID - PAGE, 3 * GRID + PAGE).iter().all(|&(key, _)| key == (0, 4 * GRID)));
        assert!(map.all_covering(4 * GRID, 5 * GRID).is_empty());
    }

    #[test]
    fn guest_eviction_preserves_permanent_aliases_and_disjoint_guests() {
        let mut spans = SpanMaps::default();
        spans.guest.insert((0, GRID), 1, 1);
        spans.guest.insert((GRID, 2 * GRID), 2, 1);
        spans.stable.insert((0, 2 * GRID), 3, 1);
        assert_eq!(spans.guest.take_overlapping(PAGE, PAGE), vec![((0, GRID), 1)]);
        assert!(spans.guest.get((GRID, 2 * GRID)).is_some());
        assert!(spans.stable.get((0, 2 * GRID)).is_some());
    }

    #[test]
    fn lru_skips_current_and_referenced_spans() {
        let mut spans = SpanMaps::default();
        spans.guest.insert((0, GRID), 1, 2);
        spans.stable.insert((GRID, 2 * GRID), 2, 1);
        spans.stable.insert((2 * GRID, 3 * GRID), 3, 3);
        spans.guest.insert((3 * GRID, 4 * GRID), 4, 4);
        assert_eq!(spans.take_lru(3 * GRID, u64::MAX, 3, |&id| id != 3), [2, 1]);
        assert_eq!(spans.take_lru(GRID, u64::MAX, 3, |_| true), [3]);
        assert!(spans.take_lru(GRID, u64::MAX, 3, |_| true).is_empty());
        assert_eq!(spans.take_lru(GRID, u64::MAX, 4, |_| true), [4]);
        assert!(spans.take_lru(GRID, u64::MAX, 4, |_| true).is_empty());
    }

    #[test]
    fn reclaim_preserves_live_bytes_even_when_the_target_exceeds_all_wrappers() {
        const MIB: u64 = 1 << 20;
        let ceiling = crate::retire::Ceiling::new(22_428 * MIB, 17_408 * MIB, 7168 * MIB);
        for (strain, keep) in [(None, 5020), (Some(crate::retire::Strain::Pressure), 2048)] {
            let mut spans = SpanMaps::default();
            for i in 0..328 { spans.guest.insert((i * 16 * MIB, (i + 1) * 16 * MIB), i, 0); }
            let live = 328 * 16 * MIB;
            let freed = spans.take_lru(u64::MAX, live - ceiling.reclaim_floor(strain), 1, |_| true).len() as u64 * 16 * MIB;
            assert!((keep * MIB..(keep + 16) * MIB).contains(&(live - freed)));
        }
    }

    #[test]
    fn eviction_target_is_recomputed_from_current_usage() {
        const MIB: u64 = 1 << 20;
        assert_eq!(eviction_target(900 * MIB, 1000 * MIB, 100 * MIB, 200 * MIB), 0);
        assert_eq!(eviction_target(1100 * MIB, 1000 * MIB, 50 * MIB, 200 * MIB), 100 * MIB);
        assert_eq!(eviction_target(1010 * MIB, 1000 * MIB, 260 * MIB, 200 * MIB), 60 * MIB);
        assert_eq!(eviction_target(u64::MAX, 0, u64::MAX, 0), u64::MAX);
    }

    #[test]
    fn evictable_ignores_spans_of_the_recording_submission_and_referenced_spans() {
        let mut spans = SpanMaps::default();
        assert!(!spans.any_evictable(10, |_| true));
        spans.guest.insert((0, GRID), 1, 5);
        assert!(!spans.any_evictable(4, |_| true));
        assert!(!spans.any_evictable(5, |_| false));
        assert!(spans.any_evictable(5, |_| true));
        spans.stable.insert((GRID, 2 * GRID), 2, 3);
        assert!(spans.any_evictable(4, |&id| id == 2));
    }

    #[test]
    fn lru_respects_the_age_threshold() {
        let mut spans = SpanMaps::default();
        // Used by the last two frames, and long ago.
        spans.stable.insert((0, GRID), 1, 100);
        spans.guest.insert((GRID, 2 * GRID), 2, 130);
        spans.stable.insert((2 * GRID, 3 * GRID), 3, 10);
        let completed = 140;
        let eligible = lru_eligible(completed, EVICT_MIN_AGE);
        assert_eq!(eligible, 76);
        assert!(spans.any_evictable(eligible, |_| true));
        assert_eq!(spans.take_lru(u64::MAX, u64::MAX, eligible, |_| true), [3]);
        assert!(spans.take_lru(u64::MAX, u64::MAX, eligible, |_| true).is_empty(), "spans of the last 64 submissions stay");
        assert_eq!(lru_eligible(10, EVICT_MIN_AGE), 0);
        // An emergency after a full drain may take any completed span.
        assert_eq!(spans.take_lru(u64::MAX, u64::MAX, lru_eligible(completed, 0), |&id| id != 2), [1]);
    }

    #[test]
    fn requested_excess_is_not_counted_twice() {
        const MIB: u64 = 1 << 20;
        let budget = 7168 * MIB;
        let limit = 23_040 * MIB;
        let mut pressure = Pressure::default();
        // Under every ceiling: nothing to do, even after a stale target.
        assert_eq!(pressure.retarget(10_000 * MIB, limit, 5_000 * MIB, budget), 0);
        assert!(!pressure.pending());
        // A wrap refused 10 MiB short of the wrapped budget asks for those
        // 10 MiB plus headroom, not span_bytes + deficit - budget again.
        let span_bytes = budget - 40 * MIB;
        pressure.request_wrapped(span_bytes + 50 * MIB - budget);
        assert!(pressure.pending());
        let target = pressure.retarget(10_000 * MIB, limit, span_bytes, budget);
        assert_eq!(target, 10 * MIB + PRESSURE_HEADROOM);
        // The request counted for one boundary only.
        assert_eq!(pressure.retarget(10_000 * MIB, limit, span_bytes, budget), 0);
        // Over the budget by 30 MiB: 30 MiB plus headroom, not doubled.
        assert_eq!(pressure.retarget(10_000 * MIB, limit, budget + 30 * MIB, budget), 30 * MIB + PRESSURE_HEADROOM);
        // A refused total admission records its excess only as total pressure.
        pressure.clear();
        pressure.request_total(8 * MIB);
        assert_eq!(pressure.retarget(limit - 2 * MIB, limit, MIB, budget), 8 * MIB + PRESSURE_HEADROOM);
        // A small refusal is no longer inflated to 64 MiB.
        pressure.clear();
        pressure.request_wrapped(MIB);
        assert_eq!(pressure.bytes, MIB);
        assert_eq!(pressure.retarget(1, limit, 1, budget), MIB + PRESSURE_HEADROOM);
    }

    #[test]
    fn retired_bytes_do_not_evict_again_while_the_gpu_lags() {
        const MIB: u64 = 1 << 20;
        let budget = 7168 * MIB;
        let limit = 23_040 * MIB;
        let mut pressure = Pressure::default();
        // Boundary 1: 300 MiB over the total ceiling and the wrapped budget.
        let (allocated, span_bytes) = (limit + 300 * MIB, budget + 300 * MIB);
        let target = pressure.retarget_released(allocated, limit, span_bytes, budget, 0);
        assert_eq!(target, 300 * MIB + PRESSURE_HEADROOM);
        // The eviction retires `target` bytes. They stay resident and
        // charged as wrapped until the GPU completes the sealed serial.
        pressure.evicted(10, target);
        assert!(!pressure.pending());
        let retired = target;
        // Boundaries 2..4, GPU still behind: nothing more to evict.
        for _ in 0..3 {
            assert_eq!(pressure.retarget_released(allocated, limit, span_bytes, budget, retired), 0);
            assert!(!pressure.pending());
        }
        // Counting the retired bytes again would evict the same excess twice.
        assert_eq!(pressure.retarget(allocated, limit, span_bytes, budget), target);
        pressure.clear();
        // New usage past what is retired is still evicted, once.
        let more = 64 * MIB;
        assert_eq!(pressure.retarget_released(allocated + target + more, limit, span_bytes + target + more, budget, retired),
            300 * MIB + more + PRESSURE_HEADROOM);
        // Retirement may hold more than the spans (alias windows): no underflow.
        assert_eq!(pressure.retarget_released(MIB, limit, MIB, budget, 2 * MIB), 0);
    }

    #[test]
    fn one_guest_wrapper_covers_every_view_of_a_scatter_pool() {
        const MIB: u64 = 1 << 20;
        // A 182 MiB pool off the 2 MiB grid, resolved whole for every view.
        let pool = 0x63a_0000;
        let (lo, hi) = (pool, pool + 2_781 * PAGE);
        let page_range = |va: u64, len: u64| (va & !(PAGE - 1), (va + len).next_multiple_of(PAGE));
        let (a_start, a_end) = page_range(pool + 40 * MIB, 64 * MIB);
        let (b_start, b_end) = page_range(pool + 0xff80, 182_190_208 - 2 * PAGE);
        assert_eq!(wrap_bounds(a_start, a_end, lo, hi, GRID, true), Some((lo, hi)));
        assert_eq!(wrap_bounds(b_start, b_end, lo, hi, GRID, true), Some((lo, hi)));
        // The canonical grid would have wrapped a second, overlapping pool.
        assert_ne!(canonical_bounds(a_start, a_end, lo, hi, GRID), canonical_bounds(b_start, b_end, lo, hi, GRID));
        // As in Chunks::span_buffer: the first view wraps, the second reuses it.
        let mut map = SpanMap::default();
        assert!(map.covering(a_start, a_end, lo, hi, 1).is_none());
        map.insert(wrap_bounds(a_start, a_end, lo, hi, GRID, true).unwrap(), 1, 1);
        assert_eq!(map.covering(b_start, b_end, lo, hi, 2), Some(((lo, hi), &1)));
        assert_eq!(map.entries.len(), 1);
        // Outside the extent or unaligned: no wrapper.
        assert_eq!(wrap_bounds(lo - PAGE, a_end, lo, hi, GRID, true), None);
        assert_eq!(wrap_bounds(a_start, hi + PAGE, lo, hi, GRID, true), None);
        assert_eq!(wrap_bounds(a_start, a_end, lo + 1, hi, GRID, true), None);
        // Other provenance keeps the canonical grid.
        assert_eq!(wrap_bounds(PAGE, 2 * GRID + PAGE, 0, 8 * GRID, GRID, false), Some((0, 3 * GRID)));
    }

    #[test]
    fn newest_use_covers_every_overlapping_span_of_both_maps() {
        let mut maps: SpanMaps<u32> = SpanMaps::default();
        maps.stable.insert((0, 2 * GRID), 1, 4);
        maps.stable.insert((2 * GRID, 4 * GRID), 2, 9);
        maps.guest.insert((GRID, 3 * GRID), 3, 7);
        maps.stable.insert((8 * GRID, 9 * GRID), 4, 30);
        assert_eq!(maps.newest_use_overlapping(0, GRID), 4);
        assert_eq!(maps.newest_use_overlapping(GRID, GRID), 7);
        assert_eq!(maps.newest_use_overlapping(0, 4 * GRID), 9);
        assert_eq!(maps.newest_use_overlapping(4 * GRID, 4 * GRID), 0);
        assert_eq!(maps.newest_use_overlapping(0, 0), 0);
        // A use through `covering` moves it.
        maps.stable.covering(0, GRID, 0, 2 * GRID, 12);
        assert_eq!(maps.newest_use_overlapping(0, GRID), 12);
    }

    #[test]
    fn one_eviction_attempt_per_completed_serial() {
        let mut pressure = Pressure::default();
        assert!(!pressure.ready(5));
        pressure.request_total(1 << 20);
        assert!(pressure.ready(5));
        pressure.evicted(5, 1 << 19);
        assert!(!pressure.ready(5));
        assert!(pressure.ready(6));
        assert_eq!(pressure.bytes, 1 << 19);
        pressure.evicted(6, 1 << 20);
        assert!(!pressure.pending());
        // New pressure after a clear may try again at the same serial.
        pressure.request_wrapped(1);
        assert!(pressure.ready(6));
    }
}

#[cfg(test)]
#[test]
fn concurrent_wrap_reservations_and_duplicate_publications_stay_within_budget() {
    use std::sync::{Arc, Barrier, Mutex};
    #[derive(Default)]
    struct State {
        spans: SpanMap<u64>,
        reserved: u64,
        resident: u64,
        admitted: usize,
    }
    let state = Arc::new(Mutex::new(State::default()));
    let planned = Arc::new(Barrier::new(8));
    let threads: Vec<_> = (0..8).map(|id| {
        let state = state.clone();
        let planned = planned.clone();
        std::thread::spawn(move || {
            let admitted = {
                let mut state = state.lock().unwrap();
                let resident = state.resident;
                if reserve_span(resident, &mut state.reserved, PAGE, 4 * PAGE).is_ok() {
                    let ticket = state.admitted;
                    state.admitted += 1;
                    Some(ticket)
                } else { None }
            };
            // Each plan released the lock before the allocation. All eight
            // can reach this rendezvous even though only four are admitted.
            planned.wait();
            if let Some(ticket) = admitted {
                let allocated = ticket != 0;
                let mut state = state.lock().unwrap();
                state.reserved -= PAGE;
                if allocated && state.spans.covering(0, PAGE, 0, PAGE, 1).is_none() {
                    state.spans.insert((0, PAGE), id, 1);
                    state.resident += PAGE;
                }
                assert!(state.resident + state.reserved <= 4 * PAGE);
            }
            admitted.is_some()
        })
    }).collect();
    assert_eq!(threads.into_iter().map(|thread| thread.join().unwrap()).filter(|&ok| ok).count(), 4);
    let mut state = state.lock().unwrap();
    assert_eq!(state.reserved, 0);
    assert_eq!(state.resident, PAGE);
    let resident = state.resident;
    let available = 4 * PAGE - resident;
    assert_eq!(reserve_span(resident, &mut state.reserved, available, 4 * PAGE), Ok(()));
    assert_eq!(reserve_span(resident, &mut state.reserved, PAGE, 4 * PAGE), Err(PAGE));
}
