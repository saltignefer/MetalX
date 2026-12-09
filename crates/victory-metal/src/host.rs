//! `VM_HostMemory` (`native/victorymetal/src/winemetal_thunks.h`): what the
//! host has left for memory the GPU pins, read by a thread of its own every
//! [`POLL_MS`] so admission only reads a snapshot ([`pin_budget`]), lock
//! free ([`Snapshot`]). Without the export (an older victorymetal.dll)
//! nothing is read and the static ceiling stands.

use std::sync::atomic::{AtomicU64, Ordering, fence};

use crate::retire::HostMemory;

/// `struct vm_host_memory_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostMemoryParams {
    pub device: u64,
    pub valid: u64,
    pub physical: u64,
    pub free: u64,
    pub inactive: u64,
    pub speculative: u64,
    pub purgeable: u64,
    pub wired: u64,
    pub compressed: u64,
    pub swap_total: u64,
    pub swap_used: u64,
    pub free_percent: u64,
    pub pressure_level: u64,
    pub gpu_allocated: u64,
    pub gpu_recommended: u64,
    pub gpu_in_use: u64,
}

impl HostMemoryParams {
    pub(crate) fn host(&self) -> HostMemory {
        HostMemory {
            valid: self.valid,
            physical: self.physical,
            free: self.free,
            inactive: self.inactive,
            speculative: self.speculative,
            purgeable: self.purgeable,
            wired: self.wired,
            compressed: self.compressed,
            swap_total: self.swap_total,
            swap_used: self.swap_used,
            free_percent: self.free_percent,
            pressure_level: self.pressure_level,
            gpu_allocated: self.gpu_allocated,
            gpu_recommended: self.gpu_recommended,
            gpu_in_use: self.gpu_in_use,
        }
    }
}

/// How often the host is read.
pub const POLL_MS: u64 = 250;

/// A wake of the host watch thread asked by a reader that found the
/// snapshot old: set by [`WatchWake::request`] (true only for the first
/// request of a wait, so a reader asks once), cleared by the watch when it
/// has stored a new reading ([`WatchWake::served`]).
#[derive(Default)]
pub struct WatchWake {
    pending: std::sync::atomic::AtomicBool,
}

impl WatchWake {
    pub const fn new() -> Self {
        Self { pending: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Asks for a reading; whether this call is the one that asked.
    pub fn request(&self) -> bool {
        !self.pending.swap(true, Ordering::AcqRel)
    }

    pub fn pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    pub fn served(&self) {
        self.pending.store(false, Ordering::Release);
    }
}

/// The watch thread's timing since the last [`take_watch_times`]: the
/// longest query (the bridge's `VM_HostMemory`: vm and sysctl counters,
/// `currentAllocatedSize`, IOKit's accelerator statistics) and the longest
/// wait past `POLL_MS` before a query started (the thread not run, or a
/// wait it overslept), microseconds.
#[derive(Default)]
pub struct WatchTimes {
    query_max_us: AtomicU64,
    late_max_us: AtomicU64,
}

impl WatchTimes {
    pub const fn new() -> Self {
        Self { query_max_us: AtomicU64::new(0), late_max_us: AtomicU64::new(0) }
    }

    pub fn note(&self, query_us: u64, late_us: u64) {
        self.query_max_us.fetch_max(query_us, Ordering::Relaxed);
        self.late_max_us.fetch_max(late_us, Ordering::Relaxed);
    }

    /// (longest query, longest lateness), ms, and resets both.
    pub fn take(&self) -> (u64, u64) {
        (self.query_max_us.swap(0, Ordering::Relaxed) / 1000, self.late_max_us.swap(0, Ordering::Relaxed) / 1000)
    }
}

/// The newest host reading and when it was taken, as a seqlock: one
/// writer (the reading thread, or `start` before it spawns it) and readers
/// that take no lock. A reader that meets a write retries; a write is 17
/// stores.
pub struct Snapshot {
    /// Odd while a write is under way.
    seq: AtomicU64,
    /// When the host was read ([`crate::retire::now_ms`]); 0: never.
    at: AtomicU64,
    words: [AtomicU64; Snapshot::WORDS],
}

impl Snapshot {
    const WORDS: usize = 15;

    pub const fn new() -> Self {
        Self { seq: AtomicU64::new(0), at: AtomicU64::new(0), words: [const { AtomicU64::new(0) }; Self::WORDS] }
    }

    fn words(h: &HostMemory) -> [u64; Self::WORDS] {
        [h.valid, h.physical, h.free, h.inactive, h.speculative, h.purgeable, h.wired, h.compressed, h.swap_total, h.swap_used,
            h.free_percent, h.pressure_level, h.gpu_allocated, h.gpu_recommended, h.gpu_in_use]
    }

    fn host(w: [u64; Self::WORDS]) -> HostMemory {
        let [valid, physical, free, inactive, speculative, purgeable, wired, compressed, swap_total, swap_used, free_percent,
            pressure_level, gpu_allocated, gpu_recommended, gpu_in_use] = w;
        HostMemory { valid, physical, free, inactive, speculative, purgeable, wired, compressed, swap_total, swap_used, free_percent,
            pressure_level, gpu_allocated, gpu_recommended, gpu_in_use }
    }

    /// Publishes `reading`, a host and when it was read (`None`: forget
    /// the last one). Only one thread writes at a time.
    pub fn store(&self, reading: Option<(u64, &HostMemory)>) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        let (at, words) = reading.map_or((0, [0; Self::WORDS]), |(at, host)| (at.max(1), Self::words(host)));
        self.at.store(at, Ordering::Relaxed);
        for (slot, word) in self.words.iter().zip(words) {
            slot.store(word, Ordering::Relaxed);
        }
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    /// The newest reading and when it was taken, whole: never half of one
    /// write and half of another.
    pub fn load(&self) -> Option<(u64, HostMemory)> {
        loop {
            let before = self.seq.load(Ordering::Acquire);
            if before & 1 == 0 {
                let at = self.at.load(Ordering::Relaxed);
                let words = core::array::from_fn(|i| self.words[i].load(Ordering::Relaxed));
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == before {
                    return (at != 0).then(|| (at, Self::host(words)));
                }
            }
            core::hint::spin_loop();
        }
    }
}

impl Default for Snapshot {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(windows)]
pub use imp::*;

#[cfg(windows)]
mod imp {
    use std::sync::OnceLock;

    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    use super::{HostMemoryParams, POLL_MS, Snapshot, WatchTimes, WatchWake};
    use crate::retire::{HostMemory, PinBudget, PinSettings, Strain, host_strain, now_ms, pin_budget_at};
    use crate::sys::obj_handle_t;
    use crate::Device;

    type Query = unsafe extern "C" fn(*mut HostMemoryParams) -> i32;

    fn export() -> Option<Query> {
        static F: OnceLock<usize> = OnceLock::new();
        let f = *F.get_or_init(|| crate::sys::symbol(b"VM_HostMemory\0") as usize);
        // SAFETY: winemetal_thunks.h's signature.
        (f != 0).then(|| unsafe { core::mem::transmute::<usize, Query>(f) })
    }

    /// The host now, with `device`'s allocations less the page pool's
    /// heaps (`crate::pool::without_pool`, as every admission reading of
    /// them: the pool is title memory, outside what the envelope admits);
    /// `None` without the export.
    pub fn query(device: obj_handle_t) -> Option<HostMemory> {
        let f = export()?;
        let mut params = HostMemoryParams { device, ..HostMemoryParams::default() };
        // SAFETY: a writable struct of the C layout; the device is live.
        if unsafe { f(&mut params) } == 0 {
            return None;
        }
        let mut host = params.host();
        host.gpu_allocated = crate::pool::without_pool(host.gpu_allocated);
        Some(host)
    }

    /// The envelope's settings, with the swap the first reading found
    /// ([`PinSettings::swap_baseline`]); `None` before [`start`] read the
    /// host, or with the envelope off.
    static SETTINGS: OnceLock<PinSettings> = OnceLock::new();

    fn settings() -> Option<&'static PinSettings> {
        SETTINGS.get()
    }

    /// The newest snapshot and when it was read ([`now_ms`]).
    static SNAPSHOT: Snapshot = Snapshot::new();

    fn store(host: HostMemory) {
        SNAPSHOT.store(Some((now_ms(), &host)));
    }

    /// A wake asked of the watch thread ([`wake`]), and its signal.
    static WAKE: WatchWake = WatchWake::new();
    static WAKE_SIGNAL: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
    static TIMES: WatchTimes = WatchTimes::new();

    /// Asks the watch thread for a reading now (it may sleep up to
    /// `POLL_MS` otherwise); the reading lands in the snapshot when its
    /// query returns, for a later [`snapshot`]. A wait already asked is not
    /// asked again. Whether this call sent the wake (no host read here).
    pub fn wake() -> bool {
        if SETTINGS.get().is_none() || !WAKE.request() {
            return false;
        }
        let (lock, cv) = &WAKE_SIGNAL;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_one();
        true
    }

    /// The watch thread's longest query and longest lateness, ms, since
    /// the last call ([`WatchTimes`]).
    pub fn take_watch_times() -> (u64, u64) {
        TIMES.take()
    }

    /// The newest snapshot and its age; takes no lock.
    pub fn snapshot() -> Option<(HostMemory, u64)> {
        let (at, host) = SNAPSHOT.load()?;
        Some((host, now_ms().saturating_sub(at)))
    }

    /// Reads the host once and starts the thread that keeps reading it,
    /// unless `VICTORY_METAL_PIN_BUDGET=0` or the bridge lacks the call.
    /// The first read, for the log; `None` if the host is not watched.
    pub fn start(device: &Device) -> Option<HostMemory> {
        static STARTED: OnceLock<Option<HostMemory>> = OnceLock::new();
        *STARTED.get_or_init(|| {
            let configured = PinSettings::from_env()?;
            let first = query(device.handle())?;
            // What the host had swapped out before this run is history
            // (swap used, if it could be read).
            let swap_baseline = first.swap_growth(0);
            let s = SETTINGS.get_or_init(|| PinSettings { swap_baseline, ..configured });
            tracing::info!(swap_baseline_mib = s.swap_baseline >> 20, gpu_reserve_mib = s.gpu_reserve_for(first.gpu_recommended) >> 20,
                wired_percent = s.wired_percent, min_free_percent = s.min_free_percent, "Metal: host memory envelope on");
            store(first);
            let device = device.clone();
            let spawned = std::thread::Builder::new().name("Metal host memory".into()).spawn(move || {
                crate::thread_qos::own_thread_start();
                let poll = Duration::from_millis(POLL_MS);
                loop {
                    // Sleeps POLL_MS, or less when a reader asks ([`wake`]).
                    let slept = Instant::now();
                    let woken = {
                        let (lock, cv) = &WAKE_SIGNAL;
                        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        let (mut guard, _) = cv.wait_timeout_while(guard, poll, |asked| !*asked)
                            .unwrap_or_else(|e| e.into_inner());
                        std::mem::take(&mut *guard)
                    };
                    let started = Instant::now();
                    let late = if woken { 0 } else { started.duration_since(slept).saturating_sub(poll).as_micros() as u64 };
                    if let Some(host) = query(device.handle()) {
                        store(host);
                    }
                    TIMES.note(started.elapsed().as_micros() as u64, late);
                    WAKE.served();
                }
            });
            if let Err(error) = spawned {
                tracing::warn!(%error, "Metal: host memory watch did not start; the static VRAM ceiling stands");
                SNAPSHOT.store(None);
                return None;
            }
            Some(first)
        })
    }

    /// The most Metal may hold under `ceiling_total` on the host as last
    /// read ([`crate::retire::pin_budget`]).
    pub fn pin_budget(ceiling_total: u64) -> PinBudget {
        let snapshot = snapshot();
        pin_budget_at(snapshot.as_ref().map(|(host, age)| (host, *age)), ceiling_total, settings())
    }

    /// What strains the host as last read, for the commit breaker
    /// ([`host_strain`]); `None` if the host is quiet or not watched.
    pub fn strain() -> Option<Strain> {
        let s = settings()?;
        let snapshot = snapshot();
        host_strain(snapshot.as_ref().map(|(host, age)| (host, *age)), s)
    }

    /// An allocation of `bytes` refused by the host's envelope, with
    /// `allocated` bytes held: logged at power-of-two counts.
    pub fn note_refusal(what: &'static str, bytes: u64, allocated: u64, budget: PinBudget) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if !count.is_power_of_two() {
            return;
        }
        let host = snapshot().map(|(host, _)| host).unwrap_or_default();
        tracing::warn!(what, requested_bytes = bytes, allocated_mib = allocated >> 20, pin_budget_mib = budget.bytes >> 20,
            limit = budget.limit.name(), host_wired_mib = host.wired >> 20, host_available_mib = host.available().unwrap_or(0) >> 20,
            swap_used_mib = host.swap_used >> 20, swap_growth_mib = host.swap_growth(settings().map_or(0, |s| s.swap_baseline)) >> 20,
            free_percent = host.free_percent, pressure_level = host.pressure_level, foreign_gpu_mib = host.foreign_gpu() >> 20,
            count, "Metal: allocation refused by the host memory envelope");
    }

    /// An allocation of `bytes` refused while the slow commit breaker is
    /// latched: logged at power-of-two counts.
    pub fn note_breaker_refusal(what: &'static str, bytes: u64) {
        let count = crate::retire::COMMIT_BREAKER.refused();
        if count.is_power_of_two() {
            tracing::warn!(what, requested_bytes = bytes, count, trips = crate::retire::COMMIT_BREAKER.trips(),
                "Metal: allocation refused while the slow residency commit breaker is latched");
        }
    }
}

#[cfg(test)]
mod watch_tests {
    use super::*;

    #[test]
    fn a_wake_is_asked_once_until_served() {
        let wake = WatchWake::new();
        assert!(wake.request());
        assert!(wake.pending());
        assert!(!wake.request());
        wake.served();
        assert!(!wake.pending());
        assert!(wake.request());
    }

    #[test]
    fn watch_times_keep_the_longest_and_reset() {
        let times = WatchTimes::new();
        times.note(1_500, 0);
        times.note(800, 7_200_000);
        assert_eq!(times.take(), (1, 7_200));
        assert_eq!(times.take(), (0, 0));
    }
}

#[cfg(test)]
mod tests {
    use super::{HostMemoryParams, Snapshot};
    use crate::retire::HostMemory;
    use core::mem::offset_of;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Field for field the C struct (its `_Static_assert` checks the size).
    #[test]
    fn params_match_the_c_layout() {
        assert_eq!(size_of::<HostMemoryParams>(), 128);
        assert_eq!(offset_of!(HostMemoryParams, valid), 8);
        assert_eq!(offset_of!(HostMemoryParams, wired), 56);
        assert_eq!(offset_of!(HostMemoryParams, gpu_in_use), 120);
        let header = include_str!("../../../native/victorymetal/src/winemetal_thunks.h");
        assert!(header.contains("sizeof(struct vm_host_memory_params) == 128"));
        let fields: Vec<&str> = header
            .split("struct vm_host_memory_params {")
            .nth(1)
            .and_then(|body| body.split("};").next())
            .expect("the C struct")
            .lines()
            .filter_map(|line| line.trim().strip_prefix("uint64_t "))
            .collect();
        assert_eq!(fields, ["device;", "valid;", "physical;", "free;", "inactive;", "speculative;", "purgeable;", "wired;",
            "compressed;", "swap_total;", "swap_used;", "free_percent;", "pressure_level;", "gpu_allocated;", "gpu_recommended;",
            "gpu_in_use;"]);
        // The valid bits are the C ones.
        for (name, bit) in [("VM_HOST_VM", crate::retire::HostMemory::VM), ("VM_HOST_PHYSICAL", crate::retire::HostMemory::PHYSICAL),
            ("VM_HOST_SWAP", crate::retire::HostMemory::SWAP), ("VM_HOST_LEVEL", crate::retire::HostMemory::LEVEL),
            ("VM_HOST_DEVICE", crate::retire::HostMemory::DEVICE), ("VM_HOST_GPU_IN_USE", crate::retire::HostMemory::GPU_IN_USE)]
        {
            let defined = header.lines().find_map(|line| line.strip_prefix("#define ")?.strip_prefix(name)?.split_whitespace().next()?.parse::<u64>().ok());
            assert_eq!(defined, Some(bit), "{name}");
        }
    }

    #[test]
    fn a_read_carries_every_field_over() {
        let params = HostMemoryParams { device: 9, valid: 63, physical: 1, free: 2, inactive: 3, speculative: 4, purgeable: 5, wired: 6,
            compressed: 7, swap_total: 8, swap_used: 9, free_percent: 10, pressure_level: 11, gpu_allocated: 12, gpu_recommended: 13,
            gpu_in_use: 14 };
        let host = params.host();
        assert_eq!((host.valid, host.physical, host.wired, host.swap_used, host.gpu_in_use), (63, 1, 6, 9, 14));
        // `free` is `free_count`, speculative pages (4) included.
        assert_eq!(host.available(), Some(2 + 3 + 5));
        assert_eq!(host.foreign_gpu(), 2);
    }

    #[test]
    fn a_snapshot_reads_back_what_was_stored_and_forgets_on_none() {
        let snapshot = Snapshot::new();
        assert_eq!(snapshot.load(), None);
        let host = HostMemoryParams { valid: 63, physical: 1, free: 2, inactive: 3, speculative: 4, purgeable: 5, wired: 6,
            compressed: 7, swap_total: 8, swap_used: 9, free_percent: 10, pressure_level: 11, gpu_allocated: 12, gpu_recommended: 13,
            gpu_in_use: 14, ..HostMemoryParams::default() }.host();
        snapshot.store(Some((77, &host)));
        assert_eq!(snapshot.load(), Some((77, host)));
        snapshot.store(None);
        assert_eq!(snapshot.load(), None);
    }

    /// Readers on other threads, with a writer storing without pause, only
    /// ever see whole readings: every field of one write, none of another.
    #[test]
    fn snapshot_readers_never_see_a_torn_reading() {
        let snapshot = Snapshot::new();
        let done = AtomicBool::new(false);
        let reading = |n: u64| HostMemory { valid: n, physical: n, free: n, inactive: n, speculative: n, purgeable: n, wired: n,
            compressed: n, swap_total: n, swap_used: n, free_percent: n, pressure_level: n, gpu_allocated: n, gpu_recommended: n,
            gpu_in_use: n };
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..3).map(|_| scope.spawn(|| {
                let mut seen = 0u64;
                while !done.load(Ordering::Relaxed) {
                    if let Some((at, host)) = snapshot.load() {
                        assert_eq!(host, reading(at), "torn at {at}");
                        assert!(at >= seen, "went back from {seen} to {at}");
                        seen = at;
                    }
                }
                seen
            })).collect();
            for n in 1..=200_000u64 {
                snapshot.store(Some((n, &reading(n))));
            }
            done.store(true, Ordering::Relaxed);
            for reader in readers {
                assert!(reader.join().unwrap() <= 200_000);
            }
        });
        assert_eq!(snapshot.load(), Some((200_000, reading(200_000))));
    }
}
