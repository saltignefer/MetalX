//! `VICTORY_MEM_CENSUS` (`0` or unset: off, `1`: on; any other value warns
//! and is off): what the process's memory is made of, one `[vm-mem-census]`
//! line every [`PERIOD`], in MiB.
//!
//! Observation only. Off, nothing runs: no thread, no counter, no lock;
//! the backend reads the switch once at start. On, a thread of its own
//! ([`start`]) wakes every [`PERIOD`] and reads what already exists:
//! atomics, and a few locks taken with `try_lock` around O(1) or
//! few-entry reads. A lock that is held gives `n/a` for its bucket, never
//! a wait ([`try_with`]). Nothing new is counted on any hot path.
//!
//! The buckets ([`Reading`]):
//! - process: `WorkingSetSize` and `PagefileUsage` (`K32GetProcessMemoryInfo`,
//!   Wine's answer) and the device's `currentAllocatedSize`. Wine on macOS
//!   answers the Mach `resident_size` and `virtual_size`: `ws` leaves out
//!   compressed and swapped pages and Private Metal memory and counts a page
//!   once per mapping (pool pages show through the section and the title's
//!   reservation); `pf` is address space, not commit;
//! - title memory (xmem): the physical pages the title holds, the Metal
//!   heaps behind them (`victory_metal::pool`), the title's reservations of
//!   64 KiB pages and its other graphics reservations (committed whole at
//!   allocation), and the reservation the title makes for its render graph's
//!   alias pool (`XMemVirtualAlloc` flags `0x23`, protection `0x2404`): its
//!   length, not the physical pages mapped into it, and `n/a` until xmem
//!   has seen the pool;
//! - our Metal copies of textures: live title textures (all Private), the
//!   texture heaps' capacity, ready spare heaps, upload staging slabs,
//!   retired textures waiting for the GPU, the reuse cache, `REMAP_KEEP`;
//! - no-copy wrappers over title memory (`wrap`): Metal counts them in
//!   `currentAllocatedSize`, but they add no memory;
//! - ray tracing: the structures' heaps, scratch, staging;
//! - shaders and pipelines: `n/a` (no byte counter exists).
//!
//! `metal_own` is `currentAllocatedSize` less the wrappers and the pool's
//! heaps: the Metal memory that is ours, not the title's. `known` is the
//! title's physical pages and direct reservations plus `metal_own`, and
//! `other` the working set less `known`, never below zero (`over` says by
//! how much `known` passes the working set). With `ws` the resident size,
//! `other` and `over` are the gap between two accounting systems, not memory
//! nobody owns: no decision rests on them.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock, TryLockError};
use std::time::Duration;

/// Between two lines.
pub(crate) const PERIOD: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
}

/// The switch's mode; `None` for a value it does not know.
pub(crate) fn parse(value: Option<&str>) -> Option<Mode> {
    match value.map(str::trim) {
        None | Some("" | "0") => Some(Mode::Off),
        Some("1") => Some(Mode::On),
        Some(_) => None,
    }
}

/// [`parse`], with an unknown value given to `warn` and taken as off.
pub(crate) fn mode_of(value: Option<&str>, warn: impl FnOnce(&str)) -> Mode {
    parse(value).unwrap_or_else(|| {
        warn(value.unwrap_or_default());
        Mode::Off
    })
}

/// The one line [`start`] logs under `1`. `mem_census_active=1` is the
/// lever's own counter for an A/B run's `lever_counter`, printed once,
/// never by the periodic line.
pub(crate) fn start_line(mode: Mode) -> Option<String> {
    let active: u32 = 1;
    let period_s = PERIOD.as_secs();
    (mode == Mode::On).then(|| {
        format!("[vm-mem-census] mem_census_active={active} period_s={period_s} process memory by owner in MiB, ws_mib resident and pf_mib virtual size (VICTORY_MEM_CENSUS)")
    })
}

/// Under [`Mode::On`] only: `spawn` starts the census thread; whether it
/// started.
pub(crate) fn start_with(mode: Mode, spawn: impl FnOnce() -> bool) -> bool {
    mode == Mode::On && spawn()
}

/// `read` of what `lock` guards, or `None` while someone holds it: never
/// waits. A poisoned lock is read all the same (the census only reads).
pub(crate) fn try_with<T, R>(lock: &Mutex<T>, read: impl FnOnce(&T) -> R) -> Option<R> {
    match lock.try_lock() {
        Ok(guard) => Some(read(&guard)),
        Err(TryLockError::Poisoned(poisoned)) => Some(read(&poisoned.into_inner())),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// [`try_with`] for a reader-writer lock: `None` while a writer holds it.
pub(crate) fn try_read_with<T, R>(lock: &RwLock<T>, read: impl FnOnce(&T) -> R) -> Option<R> {
    match lock.try_read() {
        Ok(guard) => Some(read(&guard)),
        Err(TryLockError::Poisoned(poisoned)) => Some(read(&poisoned.into_inner())),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// One census, in bytes; `None`: `n/a` (its lock was held, or no source).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reading {
    /// Seconds since the census started (lines times [`PERIOD`]).
    pub(crate) t_s: u64,
    pub(crate) ws: Option<u64>,
    pub(crate) pagefile: Option<u64>,
    pub(crate) gpu_alloc: Option<u64>,
    pub(crate) xmem_phys: Option<u64>,
    pub(crate) xmem_pool_heap: Option<u64>,
    pub(crate) xmem_place_rsv: Option<u64>,
    pub(crate) xmem_direct_rsv: Option<u64>,
    pub(crate) xmem_alias_pool_rsv: Option<u64>,
    pub(crate) tex_live: Option<u64>,
    pub(crate) tex_heap: Option<u64>,
    pub(crate) tex_spare: Option<u64>,
    pub(crate) tex_staging: Option<u64>,
    pub(crate) tex_retired: Option<u64>,
    pub(crate) reuse: Option<u64>,
    pub(crate) remap_keep: Option<u64>,
    pub(crate) wrap: Option<u64>,
    pub(crate) rt_heap: Option<u64>,
    pub(crate) rt_scratch: Option<u64>,
    pub(crate) rt_staging: Option<u64>,
    pub(crate) shader: Option<u64>,
}

impl Reading {
    /// `currentAllocatedSize` less the wrappers and the pool's heaps.
    pub(crate) fn metal_own(&self) -> Option<u64> {
        Some(self.gpu_alloc?.saturating_sub(self.wrap?).saturating_sub(self.xmem_pool_heap?))
    }

    /// The title's physical pages and direct reservations, and [`Self::metal_own`].
    pub(crate) fn known(&self) -> Option<u64> {
        Some(self.xmem_phys?.saturating_add(self.xmem_direct_rsv?).saturating_add(self.metal_own()?))
    }

    /// The working set less [`Self::known`], at least 0.
    pub(crate) fn other(&self) -> Option<u64> {
        Some(self.ws?.saturating_sub(self.known()?))
    }

    /// By how much [`Self::known`] passes the working set (0 if it does not).
    pub(crate) fn over(&self) -> Option<u64> {
        Some(self.known()?.saturating_sub(self.ws?))
    }

    /// Buckets that read `n/a`.
    fn unread(&self) -> usize {
        self.buckets().iter().filter(|(_, v)| v.is_none()).count()
    }

    fn buckets(&self) -> [(&'static str, Option<u64>); 21] {
        [
            ("ws", self.ws),
            ("pf", self.pagefile),
            ("gpu_alloc", self.gpu_alloc),
            ("xmem_phys", self.xmem_phys),
            ("xmem_pool_heap", self.xmem_pool_heap),
            ("xmem_place_rsv", self.xmem_place_rsv),
            ("xmem_direct_rsv", self.xmem_direct_rsv),
            ("xmem_alias_pool_rsv", self.xmem_alias_pool_rsv),
            ("tex_live", self.tex_live),
            ("tex_heap", self.tex_heap),
            ("tex_spare", self.tex_spare),
            ("tex_staging", self.tex_staging),
            ("tex_retired", self.tex_retired),
            ("reuse", self.reuse),
            ("remap_keep", self.remap_keep),
            ("wrap", self.wrap),
            ("rt_heap", self.rt_heap),
            ("rt_scratch", self.rt_scratch),
            ("rt_staging", self.rt_staging),
            ("shader", self.shader),
            ("metal_own", self.metal_own()),
        ]
    }

    /// The `[vm-mem-census]` line: `KEY_mib=<MiB>` or `KEY_mib=n/a` each,
    /// then `known`, `other`, `over` and the count of `n/a` buckets.
    pub(crate) fn line(&self) -> String {
        use std::fmt::Write;
        let mib = |v: Option<u64>| v.map_or_else(|| "n/a".to_owned(), |b| (b >> 20).to_string());
        let mut line = format!("[vm-mem-census] t_s={}", self.t_s);
        for (key, value) in self.buckets() {
            let _ = write!(line, " {key}_mib={}", mib(value));
        }
        let _ = write!(
            line,
            " known_mib={} other_mib={} over_mib={} unread={}",
            mib(self.known()),
            mib(self.other()),
            mib(self.over()),
            self.unread()
        );
        line
    }
}

/// The alias pool's reservation (`XMemVirtualAlloc(0, size, 64 KiB pages,
/// 0x23, 0x2404)`): its start and bytes, from xmem; 0, 0 before it.
static ALIAS_POOL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// xmem reserved the alias pool at `at`, `len` bytes (the title's one call
/// with these arguments; a later one replaces it). Cold: at reservation.
pub fn note_alias_pool(at: usize, len: usize) {
    ALIAS_POOL[1].store(len as u64, Ordering::Relaxed);
    ALIAS_POOL[0].store(at as u64, Ordering::Release);
}

/// xmem's reading of the physical pages the title holds, in bytes (`None`
/// while its page records are locked); registered once by xmem.
static XMEM_PHYS: OnceLock<fn() -> Option<u64>> = OnceLock::new();

/// Registers xmem's reader of its physical pages (see [`XMEM_PHYS`]).
pub fn register_xmem_reader(read: fn() -> Option<u64>) {
    let _ = XMEM_PHYS.set(read);
}

/// The alias pool's start, if xmem saw it.
pub(crate) fn alias_pool_at() -> Option<u64> {
    match ALIAS_POOL[0].load(Ordering::Acquire) {
        0 => None,
        at => Some(at),
    }
}

/// xmem's physical pages, `None` with no reader or while it is busy.
pub(crate) fn xmem_phys() -> Option<u64> {
    XMEM_PHYS.get()?()
}

/// Reads `VICTORY_MEM_CENSUS` and, under `1`, logs the start line and
/// starts the census thread. Once, from the backend's start.
#[cfg(windows)]
pub(crate) fn start() {
    static STARTED: OnceLock<bool> = OnceLock::new();
    STARTED.get_or_init(|| {
        let value = victory_flags::flag_var!("VICTORY_MEM_CENSUS");
        let mode = mode_of(value.as_deref(), |value| {
            tracing::warn!(value, "[vm-mem-census] VICTORY_MEM_CENSUS takes `0` or `1`: this value is off");
        });
        start_with(mode, || {
            let spawned = std::thread::Builder::new().name("Metal mem census".into()).spawn(|| {
                // No clock read: the line's time is its number times the period.
                for n in 1u64.. {
                    std::thread::sleep(PERIOD);
                    let Some(backend) = super::metal::backend() else { return };
                    let mut reading = probe::sample(backend);
                    reading.t_s = n * PERIOD.as_secs();
                    tracing::info!("{}", reading.line());
                }
            });
            match spawned {
                Ok(_) => {
                    if let Some(line) = start_line(mode) {
                        tracing::info!("{line}");
                    }
                    true
                }
                Err(error) => {
                    tracing::warn!(%error, "[vm-mem-census] the census thread did not start");
                    false
                }
            }
        })
    });
}

#[cfg(windows)]
mod probe {
    use super::{Reading, try_with};
    use super::super::metal::MetalBackend;

    /// `WorkingSetSize` and `PagefileUsage` of this process.
    fn process() -> Option<(u64, u64)> {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
        // SAFETY: our own process and a sized structure.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
        ok.then_some((c.WorkingSetSize as u64, c.PagefileUsage as u64))
    }

    /// One census of `backend`; takes no lock it would wait for.
    pub(super) fn sample(backend: &MetalBackend) -> Reading {
        let process = process();
        // SAFETY: the device is live for the process.
        let gpu_alloc = unsafe { victory_metal::sys::MTLDevice_currentAllocatedSize(backend.device.handle()) };
        let reservations = super::super::title_memory::census_reservations(super::alias_pool_at());
        let [reuse, retired] = super::super::metal_retire::census_bytes();
        let rt = super::super::metal_rt_bridge::native::census_bytes();
        Reading {
            t_s: 0,
            ws: process.map(|p| p.0),
            pagefile: process.map(|p| p.1),
            gpu_alloc: Some(gpu_alloc),
            xmem_phys: super::xmem_phys(),
            xmem_pool_heap: Some(victory_metal::pool::live_heap_bytes()),
            xmem_place_rsv: reservations.map(|r| r[0]),
            xmem_direct_rsv: reservations.map(|r| r[1]),
            xmem_alias_pool_rsv: super::alias_pool_at().and(reservations.map(|r| r[2])),
            tex_live: Some(super::super::metal_texture::live_texture_bytes()),
            tex_heap: try_with(&backend.texture_heaps, |heaps| heaps.held_bytes()),
            tex_spare: Some(super::super::metal_spare_heaps::totals().ready_mib << 20),
            tex_staging: super::super::metal_texture::census_staging_bytes(),
            tex_retired: retired,
            reuse,
            remap_keep: super::super::metal_texture::census_kept_bytes(),
            wrap: try_with(&backend.chunks, |chunks| chunks.stats.span_bytes),
            rt_heap: rt.map(|r| r[0]),
            rt_scratch: rt.map(|r| r[1]),
            rt_staging: rt.map(|r| r[2]),
            shader: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(parse(None), Some(Mode::Off));
        assert_eq!(parse(Some("")), Some(Mode::Off));
        assert_eq!(parse(Some("0")), Some(Mode::Off));
        assert_eq!(parse(Some(" 1 ")), Some(Mode::On));
        assert_eq!(parse(Some("on")), None);
        assert_eq!(parse(Some("shadow")), None);
        assert_eq!(parse(Some("2")), None);
    }

    #[test]
    fn an_unknown_value_warns_and_is_off() {
        let mut warned = None;
        assert_eq!(mode_of(Some("yes"), |v| warned = Some(v.to_owned())), Mode::Off);
        assert_eq!(warned.as_deref(), Some("yes"));
        let mut warned = false;
        assert_eq!(mode_of(Some("1"), |_| warned = true), Mode::On);
        assert_eq!(mode_of(None, |_| warned = true), Mode::Off);
        assert!(!warned);
    }

    #[test]
    fn off_starts_no_thread_and_logs_no_start_line() {
        let mut asked = false;
        assert!(!start_with(Mode::Off, || {
            asked = true;
            true
        }));
        assert!(!asked, "off never asks for the thread");
        assert_eq!(start_line(Mode::Off), None);
        assert!(start_with(Mode::On, || true));
        assert!(!start_with(Mode::On, || false), "a thread that did not start is not on");
    }

    #[test]
    fn the_start_line_holds_the_lever_counter_and_the_periodic_line_does_not() {
        let start = start_line(Mode::On).unwrap();
        assert!(start.contains(" mem_census_active=1 "), "{start}");
        assert!(start.contains("(VICTORY_MEM_CENSUS)"), "{start}");
        let line = full().line();
        // gpuq-env-lint rule n: no key of the start line in the periodic one.
        for key in start.split_whitespace().filter_map(|w| w.split_once('=').map(|(k, _)| k)) {
            assert!(!line.contains(&format!(" {key}=")), "{key} in {line}");
        }
        assert!(!line.contains("VICTORY_"), "{line}");
    }

    fn full() -> Reading {
        let mib = |n: u64| Some(n << 20);
        Reading {
            t_s: 10,
            ws: mib(20_000),
            pagefile: mib(22_000),
            gpu_alloc: mib(9_000),
            xmem_phys: mib(6_000),
            xmem_pool_heap: mib(6_144),
            xmem_place_rsv: mib(30_000),
            xmem_direct_rsv: mib(1_000),
            xmem_alias_pool_rsv: mib(2_048),
            tex_live: mib(1_500),
            tex_heap: mib(1_024),
            tex_spare: mib(128),
            tex_staging: mib(192),
            tex_retired: mib(7),
            reuse: mib(300),
            remap_keep: mib(40),
            wrap: mib(500),
            rt_heap: mib(256),
            rt_scratch: mib(384),
            rt_staging: mib(96),
            shader: None,
        }
    }

    #[test]
    fn the_line_names_every_bucket_in_mib() {
        let line = full().line();
        assert_eq!(
            line,
            "[vm-mem-census] t_s=10 ws_mib=20000 pf_mib=22000 gpu_alloc_mib=9000 xmem_phys_mib=6000 xmem_pool_heap_mib=6144 \
             xmem_place_rsv_mib=30000 xmem_direct_rsv_mib=1000 xmem_alias_pool_rsv_mib=2048 tex_live_mib=1500 tex_heap_mib=1024 \
             tex_spare_mib=128 tex_staging_mib=192 tex_retired_mib=7 reuse_mib=300 remap_keep_mib=40 wrap_mib=500 rt_heap_mib=256 \
             rt_scratch_mib=384 rt_staging_mib=96 shader_mib=n/a metal_own_mib=2356 known_mib=9356 other_mib=10644 over_mib=0 unread=1"
        );
    }

    #[test]
    fn other_never_goes_below_zero() {
        let mut r = full();
        r.ws = Some(4_000 << 20);
        assert_eq!(r.known(), Some(9_356 << 20));
        assert_eq!(r.other(), Some(0));
        assert_eq!(r.over(), Some(5_356 << 20));
        assert!(r.line().contains(" other_mib=0 over_mib=5356 "), "{}", r.line());
        // Wrappers and pool heaps larger than the allocation: no wrap below zero either.
        r.gpu_alloc = Some(100 << 20);
        assert_eq!(r.metal_own(), Some(0));
    }

    #[test]
    fn an_unread_addend_makes_the_sums_unread() {
        let mut r = full();
        r.wrap = None;
        assert_eq!(r.metal_own(), None);
        assert_eq!(r.known(), None);
        assert_eq!(r.other(), None);
        let line = r.line();
        assert!(line.contains(" wrap_mib=n/a "), "{line}");
        assert!(line.contains(" known_mib=n/a other_mib=n/a over_mib=n/a unread=3"), "{line}");
        let mut r = full();
        r.ws = None;
        assert_eq!(r.known(), Some(9_356 << 20), "known needs no working set");
        assert_eq!(r.other(), None);
    }

    #[test]
    fn a_held_lock_reads_as_unread_without_waiting() {
        let lock = Mutex::new(7u64);
        let held = lock.lock().unwrap();
        let started = std::time::Instant::now();
        assert_eq!(try_with(&lock, |v| *v), None);
        assert!(started.elapsed() < Duration::from_millis(100), "no wait for the lock");
        drop(held);
        assert_eq!(try_with(&lock, |v| *v), Some(7));

        let rw = RwLock::new(9u64);
        let writer = rw.write().unwrap();
        assert_eq!(try_read_with(&rw, |v| *v), None);
        drop(writer);
        let reader = rw.read().unwrap();
        assert_eq!(try_read_with(&rw, |v| *v), Some(9), "readers share");
        drop(reader);
    }

    #[test]
    fn a_held_lock_on_another_thread_gives_n_a_in_the_line() {
        let lock = std::sync::Arc::new(Mutex::new(5u64 << 20));
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let lock = lock.clone();
            std::thread::spawn(move || {
                let _guard = lock.lock().unwrap();
                held_tx.send(()).unwrap();
                go_rx.recv().unwrap();
            })
        };
        held_rx.recv().unwrap();
        let mut r = full();
        r.reuse = try_with(&lock, |v| *v);
        assert!(r.line().contains(" reuse_mib=n/a "), "{}", r.line());
        go_tx.send(()).unwrap();
        holder.join().unwrap();
        r.reuse = try_with(&lock, |v| *v);
        assert!(r.line().contains(" reuse_mib=5 "), "{}", r.line());
    }

    #[test]
    fn a_poisoned_lock_is_still_read() {
        let lock = std::sync::Arc::new(Mutex::new(3u64));
        let poisoner = lock.clone();
        let _ = std::thread::spawn(move || {
            let _guard = poisoner.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(lock.is_poisoned());
        assert_eq!(try_with(&lock, |v| *v), Some(3));

        let rw = std::sync::Arc::new(RwLock::new(4u64));
        let poisoner = rw.clone();
        let _ = std::thread::spawn(move || {
            let _guard = poisoner.write().unwrap();
            panic!("poison");
        })
        .join();
        assert!(rw.is_poisoned());
        assert_eq!(try_read_with(&rw, |v| *v), Some(4));
    }

    #[test]
    fn the_alias_pool_is_unknown_until_xmem_notes_it() {
        // The only test that touches these process-wide statics.
        assert_eq!(alias_pool_at(), None);
        note_alias_pool(0x10_0000_0000, 2 << 30);
        assert_eq!(alias_pool_at(), Some(0x10_0000_0000));
        assert_eq!(ALIAS_POOL[1].load(Ordering::Relaxed), 2 << 30);
        assert_eq!(xmem_phys(), None, "no xmem reader in host tests");
    }
}
