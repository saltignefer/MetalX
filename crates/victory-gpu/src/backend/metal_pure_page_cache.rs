//! `VICTORY_METAL_PURE_PAGE_CACHE`: persistent 2048-entry page provenance cache
//! (positive `AliasPage` + negative `Direct` windows) and per-pass 4-MiB bucket
//! `SlotMemory` cache for `MetalBackend::pure_pass`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::title_memory::AliasPage;
use crate::descriptor::SlotMemory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PurePageCacheMode {
    /// `0`, `off`, unset, or unknown: exact base `LeanRun` + `for_pool_range`.
    Off,
    /// `shadow`: run `PurePageCache` + `BucketPoolMemory` beside reference `LeanRun`
    /// and verify complete entry, `SlotMemory`, and `Fallback` equivalence.
    Shadow,
    /// `1` or `on`: answer `pure_pass` from persistent `PurePageCache` +
    /// `BucketPoolMemory`, skip `WRAPPER_GENS` in `for_pool_range`, and hand off
    /// already-resolved `SlotRecord`s in `PurePass::rest`.
    On,
}

/// On by default; `0`, `off` or any other unknown value turns it off, `shadow` checks it.
pub(crate) fn parse_mode(value: Option<&str>) -> PurePageCacheMode {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => PurePageCacheMode::On,
        Some("shadow") => PurePageCacheMode::Shadow,
        _ => PurePageCacheMode::Off,
    }
}

pub(crate) fn pure_page_cache_mode() -> PurePageCacheMode {
    static MODE: OnceLock<PurePageCacheMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_METAL_PURE_PAGE_CACHE").ok().as_deref());
        if mode != PurePageCacheMode::Off {
            tracing::info!(
                ?mode,
                "Metal: persistent 2048-entry pure page cache enabled (VICTORY_METAL_PURE_PAGE_CACHE)"
            );
        }
        mode
    })
}

pub(crate) const PURE_PAGE_CACHE_ENTRIES: usize = 2048;
const BUCKET_SHIFT: u32 = 22; // matches `remap_epoch::RANGE_BUCKET_SHIFT` (4 MiB)
const BUCKET_SLOTS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CachedPurePage {
    Alias {
        page: AliasPage,
        epoch: u64,
    },
    Direct {
        check_start: u64,
        check_end: u64,
        epoch: u64,
    },
}

pub(crate) struct PurePageCache {
    entries: Box<[Option<(u64, CachedPurePage)>; PURE_PAGE_CACHE_ENTRIES]>,
}

impl Default for PurePageCache {
    fn default() -> Self {
        Self {
            entries: Box::new([None; PURE_PAGE_CACHE_ENTRIES]),
        }
    }
}

impl PurePageCache {
    #[inline]
    fn slot(va: u64) -> (usize, u64) {
        let page = va >> 16;
        let idx = ((page ^ (page >> 11)) as usize) & (PURE_PAGE_CACHE_ENTRIES - 1);
        (idx, page)
    }

    #[inline]
    pub(crate) fn get(&self, va: u64) -> Option<CachedPurePage> {
        let (idx, page) = Self::slot(va);
        self.entries[idx].filter(|&(tag, _)| tag == page).map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn put(&mut self, va: u64, value: CachedPurePage) {
        let (idx, page) = Self::slot(va);
        self.entries[idx] = Some((page, value));
    }
}

/// Per-`pure_pass` 4-MiB bucket `SlotMemory` cache. Lives on the stack for one
/// boundary pass only so stamp epochs never outlive the pass's `SlotMemory::now()`.
pub(crate) struct BucketPoolMemory {
    entries: [Option<(u64, SlotMemory)>; BUCKET_SLOTS],
}

impl Default for BucketPoolMemory {
    fn default() -> Self {
        Self {
            entries: [None; BUCKET_SLOTS],
        }
    }
}

impl BucketPoolMemory {
    #[inline]
    pub(crate) fn get_with(
        &mut self,
        va: u64,
        bytes: u64,
        counts: &mut BatchCounts,
        mut compute: impl FnMut(u64, u64) -> SlotMemory,
    ) -> SlotMemory {
        if bytes > 0 {
            let b0 = va >> BUCKET_SHIFT;
            let b1 = va.saturating_add(bytes - 1) >> BUCKET_SHIFT;
            if b0 == b1 {
                let idx = (b0 as usize) & (BUCKET_SLOTS - 1);
                if let Some((tag, mem)) = self.entries[idx]
                    && tag == b0
                {
                    counts.mem_hits += 1;
                    return mem;
                }
                counts.pc_epoch_scans += 3;
                let mem = compute(va, bytes);
                self.entries[idx] = Some((b0, mem));
                return mem;
            }
        }
        counts.pc_epoch_scans += 3;
        compute(va, bytes)
    }

    #[inline]
    pub(crate) fn refresh_bucket(&mut self, va: u64, bytes: u64, fresh: SlotMemory) {
        if bytes > 0 {
            let b0 = va >> BUCKET_SHIFT;
            let b1 = va.saturating_add(bytes - 1) >> BUCKET_SHIFT;
            if b0 == b1 {
                self.entries[(b0 as usize) & (BUCKET_SLOTS - 1)] = Some((b0, fresh));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchCounts {
    pub(crate) hits: u64,
    pub(crate) neg_hits: u64,
    pub(crate) fills: u64,
    pub(crate) mem_hits: u64,
    pub(crate) rest_reused: u64,
    pub(crate) mismatch: u64,
    pub(crate) raced: u64,
    pub(crate) reg_reads: u64,
    pub(crate) pc_reg_reads: u64,
    pub(crate) epoch_scans: u64,
    pub(crate) pc_epoch_scans: u64,
}

static HITS: AtomicU64 = AtomicU64::new(0);
static NEG_HITS: AtomicU64 = AtomicU64::new(0);
static FILLS: AtomicU64 = AtomicU64::new(0);
static MEM_HITS: AtomicU64 = AtomicU64::new(0);
static REST_REUSED: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
static RACED: AtomicU64 = AtomicU64::new(0);
static REG_READS: AtomicU64 = AtomicU64::new(0);
static PC_REG_READS: AtomicU64 = AtomicU64::new(0);
static EPOCH_SCANS: AtomicU64 = AtomicU64::new(0);
static PC_EPOCH_SCANS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TotalsSnapshot {
    pub(crate) hits: u64,
    pub(crate) neg_hits: u64,
    pub(crate) fills: u64,
    pub(crate) mem_hits: u64,
    pub(crate) rest_reused: u64,
    pub(crate) mismatch: u64,
    pub(crate) raced: u64,
    pub(crate) reg_reads: u64,
    pub(crate) pc_reg_reads: u64,
    pub(crate) epoch_scans: u64,
    pub(crate) pc_epoch_scans: u64,
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn add_counts(batch: BatchCounts) {
    #[cfg(windows)]
    use super::metal_frame_profile::{Counter as C, count};

    macro_rules! pub_field {
        ($val:expr, $atom:ident, $variant:ident) => {
            if $val != 0 {
                $atom.fetch_add($val, Ordering::Relaxed);
                #[cfg(windows)]
                count(C::$variant, $val);
            }
        };
    }

    pub_field!(batch.hits, HITS, PurePcHits);
    pub_field!(batch.neg_hits, NEG_HITS, PurePcNegHits);
    pub_field!(batch.fills, FILLS, PurePcFills);
    pub_field!(batch.mem_hits, MEM_HITS, PurePcMemHits);
    pub_field!(batch.rest_reused, REST_REUSED, PurePcRestReused);
    pub_field!(batch.mismatch, MISMATCH, PurePcMismatch);
    pub_field!(batch.raced, RACED, PurePcRaced);
    pub_field!(batch.reg_reads, REG_READS, PureRegReads);
    pub_field!(batch.pc_reg_reads, PC_REG_READS, PurePcRegReads);
    pub_field!(batch.epoch_scans, EPOCH_SCANS, PureEpochScans);
    pub_field!(batch.pc_epoch_scans, PC_EPOCH_SCANS, PurePcEpochScans);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_rest_reused(n: u64) {
    if n != 0 {
        REST_REUSED.fetch_add(n, Ordering::Relaxed);
        #[cfg(windows)]
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::PurePcRestReused, n);
    }
}

#[allow(dead_code)]
pub(crate) fn totals_snapshot() -> TotalsSnapshot {
    TotalsSnapshot {
        hits: HITS.load(Ordering::Relaxed),
        neg_hits: NEG_HITS.load(Ordering::Relaxed),
        fills: FILLS.load(Ordering::Relaxed),
        mem_hits: MEM_HITS.load(Ordering::Relaxed),
        rest_reused: REST_REUSED.load(Ordering::Relaxed),
        mismatch: MISMATCH.load(Ordering::Relaxed),
        raced: RACED.load(Ordering::Relaxed),
        reg_reads: REG_READS.load(Ordering::Relaxed),
        pc_reg_reads: PC_REG_READS.load(Ordering::Relaxed),
        epoch_scans: EPOCH_SCANS.load(Ordering::Relaxed),
        pc_epoch_scans: PC_EPOCH_SCANS.load(Ordering::Relaxed),
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_mismatch(
    slot: u32,
    reason: &'static str,
    own_desc: &str,
    pc_desc: &str,
) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(
            slot,
            reason,
            own = own_desc,
            pc = pc_desc,
            "pure_page_cache shadow: answer differed from reference LeanRun (VICTORY_METAL_PURE_PAGE_CACHE)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mode_handles_expected_values() {
        assert_eq!(parse_mode(None), PurePageCacheMode::On);
        assert_eq!(parse_mode(Some("")), PurePageCacheMode::On);
        assert_eq!(parse_mode(Some(" 0 ")), PurePageCacheMode::Off);
        assert_eq!(parse_mode(Some("2")), PurePageCacheMode::Off);
        assert_eq!(parse_mode(Some("0")), PurePageCacheMode::Off);
        assert_eq!(parse_mode(Some("off")), PurePageCacheMode::Off);
        assert_eq!(parse_mode(Some("shadow")), PurePageCacheMode::Shadow);
        assert_eq!(parse_mode(Some(" shadow ")), PurePageCacheMode::Shadow);
        assert_eq!(parse_mode(Some("1")), PurePageCacheMode::On);
        assert_eq!(parse_mode(Some("on")), PurePageCacheMode::On);
    }

    #[test]
    fn page_cache_stores_positive_alias_and_negative_direct_entries() {
        let mut cache = PurePageCache::default();
        let va_alias = 0x2_0010_4000;
        let va_direct = 0x3_0040_2000;
        assert_eq!(cache.get(va_alias), None);
        assert_eq!(cache.get(va_direct), None);

        let page = AliasPage {
            start: 0x2_0010_0000,
            end: 0x2_0020_0000,
            alias: 0x10_0000_0000,
            section_start: 0x10_0000_0000,
            section_end: 0x10_1000_0000,
        };
        cache.put(va_alias, CachedPurePage::Alias { page, epoch: 7 });
        cache.put(
            va_direct,
            CachedPurePage::Direct {
                check_start: 0x3_0040_0000,
                check_end: 0x3_0140_0000,
                epoch: 9,
            },
        );

        assert_eq!(cache.get(va_alias + 256), Some(CachedPurePage::Alias { page, epoch: 7 }));
        assert_eq!(
            cache.get(va_direct + 512),
            Some(CachedPurePage::Direct {
                check_start: 0x3_0040_0000,
                check_end: 0x3_0140_0000,
                epoch: 9,
            })
        );
        assert_eq!(cache.get(va_alias + 0x1_0000), None, "adjacent 64 KiB page has its own tag");
    }

    #[test]
    fn bucket_pool_memory_caches_within_4mib_and_bypasses_straddling_ranges() {
        let mut buckets = BucketPoolMemory::default();
        let mut counts = BatchCounts::default();
        let mut calls = 0u64;
        let base = 0x4_0000_0000u64;

        let m1 = buckets.get_with(base + 0x100, 256, &mut counts, |_, _| {
            calls += 1;
            SlotMemory { title: 11, wrappers: 22 }
        });
        assert_eq!(m1, SlotMemory { title: 11, wrappers: 22 });
        assert_eq!(calls, 1);
        assert_eq!(counts.mem_hits, 0);
        assert_eq!(counts.pc_epoch_scans, 3);

        // Second request in the same 4-MiB bucket hits cache.
        let m2 = buckets.get_with(base + 0x20_0000, 4096, &mut counts, |_, _| {
            calls += 1;
            SlotMemory { title: 99, wrappers: 99 }
        });
        assert_eq!(m2, m1);
        assert_eq!(calls, 1);
        assert_eq!(counts.mem_hits, 1);
        assert_eq!(counts.pc_epoch_scans, 3);

        // Straddling a 4-MiB boundary bypasses bucket cache and computes directly.
        let m3 = buckets.get_with(base + (4 << 20) - 64, 128, &mut counts, |_, _| {
            calls += 1;
            SlotMemory { title: 33, wrappers: 44 }
        });
        assert_eq!(m3, SlotMemory { title: 33, wrappers: 44 });
        assert_eq!(calls, 2);
        assert_eq!(counts.mem_hits, 1);
        assert_eq!(counts.pc_epoch_scans, 6);
    }
}
