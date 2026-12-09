//! The static samplers' table of a converted shader.
//!
//! A root signature with static samplers (the title's immediate samplers,
//! `s<n>` in space 0) gives the converted shader one more top-level entry
//! after the root parameters: a pointer to a descriptor table with one
//! `IRDescriptorTableEntry` per static sampler, in register order. The
//! shader reads each sampler and its LOD bias (the entry's metadata) from
//! that table, so the root signature's descriptions reach the GPU only
//! through it. Left zero, every immediate sampler read a null table.

use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_build_cache::BuildCache;
#[cfg(windows)]
use victory_metal::{ir::{ResourceType, TopLevel}, msc::StaticSampler};

/// The static samplers' table among `kinds`, the kinds of a top level's
/// locations: the table right after the `root_params` root parameters
/// (locations come in root parameter order). Root descriptor tables are
/// tables too, with no space or register of their own, so only the place
/// tells them apart.
fn static_table(mut kinds: impl Iterator<Item = bool>, root_params: usize) -> Option<usize> {
    kinds.nth(root_params).filter(|&table| table).map(|_| root_params)
}

/// The static samplers' table among a top level's locations, if the top
/// level has room for its 8-byte address.
#[cfg(windows)]
pub(crate) fn table_index(top: &TopLevel, root_params: usize) -> Option<usize> {
    static_table(top.layout.iter().map(|l| l.kind == ResourceType::Table), root_params)
        .filter(|&index| top.offset_of(index).is_some_and(|at| at as usize + 8 <= top.bytes.len()))
}

/// Why a converted shader's static samplers did not all reach its table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// Converted before the Metal backend was made, so no table yet.
    /// [`get_bound`] converts it again once the backend exists.
    BackendNotReady,
    /// The converted top level has no table (or no room for its address)
    /// after the root parameters.
    NoTableSlot,
    /// Sampler states that could not be made: null entries in the table.
    NullSampler,
    /// No table could be made: every immediate sampler reads null.
    TableFailed,
}

impl Miss {
    #[cfg(test)]
    const ALL: [Miss; 4] = [Miss::BackendNotReady, Miss::NoTableSlot, Miss::NullSampler, Miss::TableFailed];

    fn name(self) -> &'static str {
        match self {
            Miss::BackendNotReady => "backend_not_ready",
            Miss::NoTableSlot => "no_table_slot",
            Miss::NullSampler => "null_sampler",
            Miss::TableFailed => "table_failed",
        }
    }
}

/// Counts of [`Miss`]es. The first of each kind and every power of two
/// after it are logged, with the shader's MSC cache key.
pub(crate) struct Misses([AtomicU64; 4]);

/// The process's static sampler misses.
pub(crate) static MISSES: Misses = Misses::new();

impl Misses {
    pub(crate) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 4])
    }

    /// Counts one `miss` for `shader` with `samplers` static samplers, `null`
    /// of them left null. Returns the kind's count and whether it was logged.
    pub(crate) fn record(&self, miss: Miss, shader: &str, samplers: usize, null: usize) -> (u64, bool) {
        let count = self.0[miss as usize].fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let logged = count.is_power_of_two();
        if logged {
            if miss == Miss::BackendNotReady {
                tracing::info!(miss = miss.name(), shader, samplers, null, count,
                    "Metal static samplers: converted before the backend, bound when it exists");
            } else {
                tracing::warn!(miss = miss.name(), shader, samplers, null, count,
                    "Metal static samplers: immediate samplers read null");
            }
        }
        (count, logged)
    }

    #[cfg(test)]
    fn count(&self, miss: Miss) -> u64 {
        self.0[miss as usize].load(Ordering::Relaxed)
    }
}

/// A cached conversion and whether its static samplers waited for the
/// backend when it was made. The bit lives on the value, so whoever holds
/// it knows, with no table beside the cache to lose or race.
pub(super) struct Bound<V> {
    value: Arc<V>,
    samplers_pending: bool,
}

/// `key`'s conversion from `cache`, its static samplers bound once the
/// backend is `ready`. `build` converts and binds, and says whether the
/// binding waited for the backend. Such a conversion is handed out as is
/// while the backend is not ready; once it is, every caller that finds one
/// drops that exact value from the cache and converts again, so none hands
/// out an empty table past the backend's making.
pub(super) fn get_bound<K: Copy + Eq + Hash, V, E: Clone>(
    cache: &BuildCache<K, Bound<V>, E>,
    key: K,
    ready: impl Fn() -> bool,
    build: impl Fn() -> Result<(V, usize, bool), E>,
) -> Result<Arc<V>, E> {
    let build = || build().map(|(value, bytes, samplers_pending)| (Bound { value: Arc::new(value), samplers_pending }, bytes));
    let mut bound = cache.get_or_build(key, build)?;
    // The first rebuild may join a conversion that started before the
    // backend; one started after it binds, so two rounds suffice.
    for _ in 0..2 {
        if !bound.samplers_pending || !ready() {
            break;
        }
        cache.evict(key, &bound);
        bound = cache.get_or_build(key, build)?;
    }
    Ok(Arc::clone(&bound.value))
}

/// `D3D12_STATIC_BORDER_COLOR` as RGBA: transparent black, opaque black,
/// opaque white (the UINT forms as their float twins).
fn border_rgba(border: u32) -> [f32; 4] {
    match border {
        1 | 3 => [0.0, 0.0, 0.0, 1.0],
        2 | 4 => [1.0; 4],
        _ => [0.0; 4],
    }
}

/// A static sampler as the 13 words of a heap sampler description
/// (`MetalBackend::sampler_entry`): filter, address U/V/W, LOD bias, maximum
/// anisotropy, comparison, border colour, minimum and maximum LOD.
#[cfg(windows)]
pub(crate) fn words(s: &StaticSampler) -> [u32; 13] {
    let border = border_rgba(s.border_color);
    [
        s.filter,
        s.address_u,
        s.address_v,
        s.address_w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison_func,
        border[0].to_bits(),
        border[1].to_bits(),
        border[2].to_bits(),
        border[3].to_bits(),
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_static_table_follows_the_root_parameters() {
        // A converted mesh shader's layout (seed-picfix-1, 00229190…): user
        // data, a root descriptor table, a root SRV, then the static
        // samplers' table, the one the shader reads its samplers from.
        let kinds = [false, true, false, true];
        assert_eq!(static_table(kinds.into_iter(), 3), Some(3));
        // A fragment shader with user data only (0d0085b1…).
        assert_eq!(static_table([false, true].into_iter(), 1), Some(1));
        // No static samplers: nothing after the root parameters.
        assert_eq!(static_table([false, true, false].into_iter(), 3), None);
        assert_eq!(static_table([false, false].into_iter(), 1), None);
    }

    /// A conversion: whether its static samplers' table is bound.
    struct Conv {
        bound: bool,
    }

    /// `get_bound` over a cache whose builds bind only once `ready`, as
    /// `metal::convert_cached` does: counts builds and misses.
    struct Harness {
        cache: BuildCache<u32, Bound<Conv>, String>,
        ready: std::sync::atomic::AtomicBool,
        table_ok: std::sync::atomic::AtomicBool,
        builds: AtomicU64,
        misses: Misses,
    }

    impl Harness {
        /// Each conversion costs 1 of the cache's `budget`.
        fn new(budget: usize) -> Self {
            Self {
                cache: BuildCache::new(budget),
                ready: false.into(),
                table_ok: true.into(),
                builds: AtomicU64::new(0),
                misses: Misses::new(),
            }
        }

        fn get(&self, key: u32) -> Arc<Conv> {
            self.get_with(key, || self.ready.load(Ordering::Relaxed))
        }

        /// As [`Self::get`], with `ready` as `get_bound`'s readiness check.
        fn get_with(&self, key: u32, ready: impl Fn() -> bool) -> Arc<Conv> {
            get_bound(&self.cache, key, ready, || {
                self.builds.fetch_add(1, Ordering::Relaxed);
                if !self.ready.load(Ordering::Relaxed) {
                    self.misses.record(Miss::BackendNotReady, "00ab", 3, 3);
                    return Ok((Conv { bound: false }, 1, true));
                }
                if !self.table_ok.load(Ordering::Relaxed) {
                    self.misses.record(Miss::TableFailed, "00ab", 3, 3);
                    return Ok((Conv { bound: false }, 1, false));
                }
                Ok((Conv { bound: true }, 1, false))
            })
            .unwrap()
        }

        fn builds(&self) -> u64 {
            self.builds.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn binding_before_the_backend_does_not_poison_the_cache() {
        let h = Harness::new(1 << 20);
        let early = h.get(7);
        assert!(!early.bound);
        // Still no backend: the cached conversion is handed out, not redone.
        assert!(Arc::ptr_eq(&early, &h.get(7)));
        assert_eq!(h.builds(), 1);
        assert_eq!(h.misses.count(Miss::BackendNotReady), 1);

        h.ready.store(true, Ordering::Relaxed);
        let late = h.get(7);
        assert!(late.bound, "the conversion is bound once the backend exists");
        assert_eq!(h.builds(), 2);
        // Bound conversions stay cached; an old holder gets the bound one.
        assert!(Arc::ptr_eq(&late, &h.get(7)));
        assert_eq!(h.builds(), 2);
        assert_eq!(h.misses.count(Miss::BackendNotReady), 1);
    }

    #[test]
    fn a_table_that_failed_for_good_is_not_rebuilt_on_every_lookup() {
        let h = Harness::new(1 << 20);
        h.ready.store(true, Ordering::Relaxed);
        h.table_ok.store(false, Ordering::Relaxed);
        let failed = h.get(9);
        assert!(!failed.bound);
        for _ in 0..4 {
            assert!(Arc::ptr_eq(&failed, &h.get(9)));
        }
        assert_eq!(h.builds(), 1);
        assert_eq!(h.misses.count(Miss::TableFailed), 1);
    }

    #[test]
    fn a_waiting_conversion_failing_after_the_backend_is_counted_once() {
        let h = Harness::new(1 << 20);
        assert!(!h.get(3).bound);
        h.ready.store(true, Ordering::Relaxed);
        h.table_ok.store(false, Ordering::Relaxed);
        let failed = h.get(3);
        assert!(!failed.bound);
        assert!(Arc::ptr_eq(&failed, &h.get(3)));
        assert_eq!(h.builds(), 2);
        assert_eq!(h.misses.count(Miss::BackendNotReady), 1);
        assert_eq!(h.misses.count(Miss::TableFailed), 1);
    }

    #[test]
    fn two_callers_holding_an_early_conversion_both_get_it_bound() {
        let h = Harness::new(1 << 20);
        let early = h.get(5);
        assert!(!early.bound);
        h.ready.store(true, Ordering::Relaxed);
        // Both callers hold the early conversion before either drops it from
        // the cache: neither may hand it out.
        let both_hold = std::sync::Barrier::new(2);
        let get = || {
            let first = std::cell::Cell::new(true);
            h.get_with(5, || {
                if first.replace(false) {
                    both_hold.wait();
                }
                h.ready.load(Ordering::Relaxed)
            })
        };
        let (a, b) = std::thread::scope(|s| {
            let a = s.spawn(get);
            let b = s.spawn(get);
            (a.join().unwrap(), b.join().unwrap())
        });
        assert!(a.bound && b.bound);
        assert!(Arc::ptr_eq(&a, &b), "one conversion again, shared");
        assert_eq!(h.builds(), 2);
    }

    #[test]
    fn an_early_conversion_replaced_after_eviction_is_still_bound_later() {
        // Room for one conversion: each build evicts the other key's.
        let h = Harness::new(1);
        let a = h.get(1);
        h.get(2);
        let b = h.get(1);
        assert!(!a.bound && !b.bound && !Arc::ptr_eq(&a, &b));
        assert_eq!(h.builds(), 3);
        h.ready.store(true, Ordering::Relaxed);
        let late = h.get(1);
        assert!(late.bound, "the replacement carries its own pending bit");
        assert!(h.get(2).bound);
        assert_eq!(h.builds(), 5);
    }

    #[test]
    fn every_miss_kind_counts_and_logs_powers_of_two() {
        let misses = Misses::new();
        for miss in Miss::ALL {
            let logged: Vec<bool> = (0..5).map(|_| misses.record(miss, "0123456789abcdef", 4, 1).1).collect();
            assert_eq!(logged, [true, true, false, true, false], "{miss:?}");
            assert_eq!(misses.count(miss), 5, "{miss:?}");
        }
        assert_eq!(misses.record(Miss::NullSampler, "ff", 2, 2), (6, false));
        assert_eq!(misses.count(Miss::NoTableSlot), 5);
    }

    #[test]
    fn static_border_colors() {
        assert_eq!(border_rgba(0), [0.0; 4]);
        assert_eq!(border_rgba(1), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(border_rgba(2), [1.0; 4]);
    }
}
