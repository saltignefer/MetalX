//! `VICTORY_METAL_BRIDGE_DIET=1`: fewer PE→unix calls (off by default).
//!
//! Each part can be turned off on its own while the diet is on
//! (`VICTORY_METAL_BRIDGE_DIET_<PART>=0`, [`Part::env`]):
//! - `POOL`: one autorelease pool per refresh-ahead job instead of one per
//!   batch ([`job_pool`], [`batch_pool`]).
//! - `EVENTS`: a command buffer's event signals and waits queued with
//!   [`crate::CommandBuffer::queue_wait_for_event`] go out with the next
//!   pass batch op, or in one `VM_EncodePasses` call before the next direct
//!   use of the buffer, instead of one crossing each. While a pass batch of
//!   the buffer holds ops they are deferred with the diet off too: encoded
//!   at once they would go ahead of those ops.
//! - `FENCES`: the intra fences of a command buffer dropped before it was
//!   committed go back to the pool: the GPU never saw them
//!   ([`fence_disposition`]).
//! - `ALLOC_SIZE`: `MTLDevice.currentAllocatedSize` is read again only after
//!   a device allocation is made or released ([`invalidate`]) or
//!   [`ALLOC_SIZE_WINDOW_NS`] later; between them a reading is reused
//!   (`current_allocated_size`). Off, no epoch, clock or cache is touched.
//!
//! Off, every path behaves as before; the counters still run (one relaxed
//! add), so both sides of an A/B report the same census ([`take`]).
#![cfg_attr(not(windows), allow(dead_code))]

use std::ffi::OsString;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// One part of the diet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Pool,
    Events,
    Fences,
    AllocSize,
}

impl Part {
    const ALL: [Part; 4] = [Part::Pool, Part::Events, Part::Fences, Part::AllocSize];

    fn bit(self) -> u8 {
        1 << self as u8
    }

    /// The variable that turns this part off (`0`) while the diet is on.
    pub fn env(self) -> &'static str {
        match self {
            Part::Pool => "VICTORY_METAL_BRIDGE_DIET_POOL",
            Part::Events => "VICTORY_METAL_BRIDGE_DIET_EVENTS",
            Part::Fences => "VICTORY_METAL_BRIDGE_DIET_FENCES",
            Part::AllocSize => "VICTORY_METAL_BRIDGE_DIET_ALLOC_SIZE",
        }
    }
}

/// The parts on, from the environment `get` reads.
fn parse(get: impl Fn(&str) -> Option<OsString>) -> u8 {
    let on = |value: Option<OsString>| value.is_some_and(|v| !v.is_empty() && v != "0");
    if !on(get("VICTORY_METAL_BRIDGE_DIET")) {
        return 0;
    }
    Part::ALL.iter().filter(|part| get(part.env()).is_none_or(|v| v != "0")).fold(0, |parts, part| parts | part.bit())
}

/// Whether `part` is on (read once per process).
pub fn on(part: Part) -> bool {
    static PARTS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| parse(|name| std::env::var_os(name))) & part.bit() != 0
}

/// The pool around a whole refresh-ahead job ([`Part::Pool`] on). Unix
/// calls without a pool of their own on the unix side (residency adds) need
/// an enclosing one: with this off, [`batch_pool`] gives one per batch.
#[cfg(windows)]
pub fn job_pool() -> Option<crate::Pool> {
    on(Part::Pool).then(crate::Pool::new)
}

/// The pool around one batch of a refresh-ahead job: [`job_pool`]'s
/// encloses the batch instead while [`Part::Pool`] is on.
#[cfg(windows)]
pub fn batch_pool() -> Option<crate::Pool> {
    (!on(Part::Pool)).then(crate::Pool::new)
}

/// The census of one diet line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// `currentAllocatedSize` answered from the last reading.
    pub alloc_size_cached: u64,
    /// `currentAllocatedSize` read through the bridge.
    pub alloc_size_reads: u64,
    /// Fence sets taken from a pool instead of `newFence`.
    pub fence_reused: u64,
    /// `MTLDevice_newFence` calls for intra-buffer fence sets.
    pub fence_new: u64,
    /// Fence sets of never-committed buffers returned to the pool (on only).
    pub fence_recycled_uncommitted: u64,
    /// Fence sets released: their buffer was committed and not seen to
    /// complete, or the pool was full.
    pub fence_released: u64,
    /// Event ops queued instead of crossing on their own.
    pub events_deferred: u64,
    /// `VM_EncodePasses` calls that carried only deferred event ops.
    pub events_flushes: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum Counter {
    AllocSizeCached,
    AllocSizeReads,
    FenceReused,
    FenceNew,
    FenceRecycledUncommitted,
    FenceReleased,
    EventsDeferred,
    EventsFlushes,
}

static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) fn count(counter: Counter, n: u64) {
    COUNTS[counter as usize].fetch_add(n, Ordering::Relaxed);
}

/// The counts since the last call.
pub fn take() -> Counts {
    let take = |counter: Counter| COUNTS[counter as usize].swap(0, Ordering::Relaxed);
    Counts {
        alloc_size_cached: take(Counter::AllocSizeCached),
        alloc_size_reads: take(Counter::AllocSizeReads),
        fence_reused: take(Counter::FenceReused),
        fence_new: take(Counter::FenceNew),
        fence_recycled_uncommitted: take(Counter::FenceRecycledUncommitted),
        fence_released: take(Counter::FenceReleased),
        events_deferred: take(Counter::EventsDeferred),
        events_flushes: take(Counter::EventsFlushes),
    }
}

/// A reading is reused at most this long. Allocations and final releases
/// of them end the reading at once ([`invalidate`]); the window bounds what
/// they miss (memory a resource frees before its object goes).
pub const ALLOC_SIZE_WINDOW_NS: u64 = 2_000_000;

/// Bumped by every device allocation that `currentAllocatedSize` counts.
static EPOCH: AtomicU64 = AtomicU64::new(0);

/// A device allocation (buffer, texture, heap, pool heap, counter sample
/// buffer) was made or finally released (`Object::adopt_allocation`): the
/// next reading goes to the bridge. Nothing to end with [`Part::AllocSize`] off.
pub fn invalidate() {
    if on(Part::AllocSize) {
        EPOCH.fetch_add(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reading {
    device: u64,
    epoch: u64,
    at_ns: u64,
    value: u64,
}

/// The last `currentAllocatedSize` reading and when it stops counting.
#[derive(Default)]
pub(crate) struct AllocSizeCache(Mutex<Option<Reading>>);

impl AllocSizeCache {
    /// The reading of `device` at `now_ns`, `epoch` the allocation epoch
    /// loaded before; `read` crosses the bridge. True when reused.
    pub(crate) fn read(&self, device: u64, now_ns: u64, epoch: u64, reuse: bool, read: impl FnOnce() -> u64) -> (u64, bool) {
        if reuse {
            let last = *self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(last) = last
                && last.device == device
                && last.epoch == epoch
                && now_ns.saturating_sub(last.at_ns) < ALLOC_SIZE_WINDOW_NS
            {
                return (last.value, true);
            }
        }
        let value = read();
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(Reading { device, epoch, at_ns: now_ns, value });
        (value, false)
    }
}

#[cfg(windows)]
fn now_ns() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// With [`Part::AllocSize`] off: the read and its count, no epoch, clock
/// or cache.
#[cfg(windows)]
fn reading(device: u64, reuse: bool, read: impl FnOnce() -> u64) -> u64 {
    if !on(Part::AllocSize) {
        count(Counter::AllocSizeReads, 1);
        return read();
    }
    static CACHE: std::sync::LazyLock<AllocSizeCache> = std::sync::LazyLock::new(AllocSizeCache::default);
    // The epoch before the call: an allocation during it ends the reading.
    let epoch = EPOCH.load(Ordering::Acquire);
    let (value, cached) = CACHE.read(device, now_ns(), epoch, reuse, read);
    count(if cached { Counter::AllocSizeCached } else { Counter::AllocSizeReads }, 1);
    value
}

/// `MTLDevice.currentAllocatedSize`; with [`Part::AllocSize`] on, a
/// reading less than [`ALLOC_SIZE_WINDOW_NS`] old and with no allocation since.
#[cfg(windows)]
pub fn current_allocated_size(device: &crate::Device) -> u64 {
    // SAFETY: a live device.
    reading(device.handle(), on(Part::AllocSize), || unsafe { crate::sys::MTLDevice_currentAllocatedSize(device.handle()) })
}

/// `MTLDevice.currentAllocatedSize` read now (a re-check after releasing).
#[cfg(windows)]
pub fn current_allocated_size_fresh(device: &crate::Device) -> u64 {
    // SAFETY: a live device.
    reading(device.handle(), false, || unsafe { crate::sys::MTLDevice_currentAllocatedSize(device.handle()) })
}

/// What happens to a buffer's intra fences as it is dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FenceDisposition {
    /// Back to the pool: the GPU finished with them, or (diet on) the
    /// buffer was never committed, so no encoder of it ever ran.
    Recycle,
    /// Released: the GPU may still use them.
    Release,
}

pub(crate) fn fence_disposition(completed: bool, committed: bool, diet: bool) -> FenceDisposition {
    if completed || (diet && !committed) { FenceDisposition::Recycle } else { FenceDisposition::Release }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| vars.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v))
    }

    #[test]
    fn parts_follow_the_switch_and_their_overrides() {
        let all = Part::ALL.iter().fold(0, |m, p| m | p.bit());
        assert_eq!(parse(env(&[])), 0, "off by default");
        assert_eq!(parse(env(&[("VICTORY_METAL_BRIDGE_DIET", "0")])), 0);
        assert_eq!(parse(env(&[("VICTORY_METAL_BRIDGE_DIET", "")])), 0);
        assert_eq!(parse(env(&[("VICTORY_METAL_BRIDGE_DIET_POOL", "1")])), 0, "a part alone is not the switch");
        assert_eq!(parse(env(&[("VICTORY_METAL_BRIDGE_DIET", "1")])), all);
        let no_events = parse(env(&[("VICTORY_METAL_BRIDGE_DIET", "1"), ("VICTORY_METAL_BRIDGE_DIET_EVENTS", "0")]));
        assert_eq!(no_events, all & !Part::Events.bit());
        let only_pool = parse(env(&[
            ("VICTORY_METAL_BRIDGE_DIET", "1"), ("VICTORY_METAL_BRIDGE_DIET_EVENTS", "0"),
            ("VICTORY_METAL_BRIDGE_DIET_FENCES", "0"), ("VICTORY_METAL_BRIDGE_DIET_ALLOC_SIZE", "0"),
        ]));
        assert_eq!(only_pool, Part::Pool.bit());
    }

    #[test]
    fn alloc_size_reuses_a_reading_until_an_allocation_or_the_window() {
        let cache = AllocSizeCache::default();
        let reads = std::cell::Cell::new(0);
        let read = |device, now, epoch, reuse, value| cache.read(device, now, epoch, reuse, || {
            reads.set(reads.get() + 1);
            value
        });
        assert_eq!(read(7, 0, 0, true, 100), (100, false), "first reading crosses");
        assert_eq!(read(7, 1_000, 0, true, 200), (100, true), "same epoch, inside the window");
        assert_eq!(read(7, 2_000, 1, true, 300), (300, false), "an allocation ends the reading");
        assert_eq!(read(7, 2_500, 1, true, 400), (300, true));
        assert_eq!(read(7, 2_000 + ALLOC_SIZE_WINDOW_NS, 1, true, 500), (500, false), "the window ends it");
        assert_eq!(read(8, 2_000 + ALLOC_SIZE_WINDOW_NS, 1, true, 600), (600, false), "another device");
        assert_eq!(read(8, 2_001 + ALLOC_SIZE_WINDOW_NS, 1, false, 700), (700, false), "off: every call crosses");
        assert_eq!(read(8, 2_002 + ALLOC_SIZE_WINDOW_NS, 1, true, 800), (700, true), "a fresh read refreshes the cache");
        assert_eq!(reads.get(), 5, "100, 300, 500, 600, 700 crossed");
    }

    #[test]
    fn epoch_moves_on_invalidate_only_with_the_cache_on() {
        let before = EPOCH.load(Ordering::Acquire);
        invalidate();
        assert_eq!(EPOCH.load(Ordering::Acquire) > before, on(Part::AllocSize));
    }

    #[test]
    fn fences_return_to_the_pool_only_when_the_gpu_cannot_use_them() {
        use FenceDisposition::*;
        for diet in [false, true] {
            assert_eq!(fence_disposition(true, true, diet), Recycle, "completed");
            assert_eq!(fence_disposition(false, true, diet), Release, "committed, not seen to complete");
        }
        assert_eq!(fence_disposition(false, false, false), Release, "off: as before");
        assert_eq!(fence_disposition(false, false, true), Recycle, "on: never committed");
    }

    #[test]
    fn counts_are_taken_once() {
        count(Counter::FenceReused, 2);
        assert!(take().fence_reused >= 2);
    }
}
