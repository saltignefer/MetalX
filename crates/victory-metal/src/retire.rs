//! Allocations let go of behind the GPU. Shaders reach textures and views
//! through argument buffers (their `gpuResourceID`), which no command
//! buffer retains, and the residency set keeps everything in it alive: an
//! allocation the title released must leave the set, and be released, only
//! once no command buffer that may name it can still run.
//!
//! Submissions carry serials that complete in order. An allocation retired
//! now may be named by a submission still being encoded, whose serial is
//! not known yet, so it waits unsealed until a point where no submission is
//! being encoded ([`Retirement::seal`], with the newest serial committed by
//! then); it goes once the GPU has completed that serial
//! ([`Retirement::take`]).

use std::collections::VecDeque;

/// What was retired and not released yet.
pub struct Retirement<T> {
    /// Retired since the last seal: submissions that may name these may
    /// still be encoding.
    unsealed: Vec<(T, u64)>,
    /// (fence, item, bytes), fences rising: what goes once the GPU has
    /// completed submission `fence`.
    sealed: VecDeque<(u64, T, u64)>,
    unsealed_bytes: u64,
    sealed_bytes: u64,
    /// The newest fence sealed so far (fences never go back).
    fence: u64,
    pub stats: Stats,
}

/// Counters, for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub retired: u64,
    pub retired_bytes: u64,
    pub released: u64,
    pub released_bytes: u64,
}

impl<T> Default for Retirement<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Retirement<T> {
    pub const fn new() -> Self {
        Self {
            unsealed: Vec::new(),
            sealed: VecDeque::new(),
            unsealed_bytes: 0,
            sealed_bytes: 0,
            fence: 0,
            stats: Stats { retired: 0, retired_bytes: 0, released: 0, released_bytes: 0 },
        }
    }

    /// `item` (about `bytes` of GPU memory) is no longer used by anything
    /// recorded from now on.
    pub fn retire(&mut self, item: T, bytes: u64) {
        self.unsealed.push((item, bytes));
        self.unsealed_bytes += bytes;
        self.stats.retired += 1;
        self.stats.retired_bytes += bytes;
    }

    /// No submission is being encoded and `fence` is the newest committed:
    /// what was retired so far waits for it. A fence lower than one sealed
    /// before is taken as that one.
    pub fn seal(&mut self, fence: u64) {
        self.fence = self.fence.max(fence);
        let fence = self.fence;
        self.sealed.extend(self.unsealed.drain(..).map(|(item, bytes)| (fence, item, bytes)));
        self.sealed_bytes += std::mem::take(&mut self.unsealed_bytes);
    }

    /// What no command buffer can name once the GPU has completed
    /// submission `completed`, taken out (the caller releases it).
    pub fn take(&mut self, completed: u64) -> Vec<T> {
        let mut out = Vec::new();
        while let Some(&(fence, _, _)) = self.sealed.front()
            && fence <= completed
        {
            let (_, item, bytes) = self.sealed.pop_front().expect("a sealed item");
            self.sealed_bytes -= bytes;
            self.stats.released += 1;
            self.stats.released_bytes += bytes;
            out.push(item);
        }
        out
    }

    /// The fence the GPU must reach for everything sealed to go.
    pub fn last_fence(&self) -> Option<u64> {
        self.sealed.back().map(|&(fence, _, _)| fence)
    }

    /// Items not released yet, sealed or not.
    pub fn pending(&self) -> usize {
        self.unsealed.len() + self.sealed.len()
    }

    /// Bytes not released yet, sealed or not.
    pub fn pending_bytes(&self) -> u64 {
        self.unsealed_bytes + self.sealed_bytes
    }
}

/// Healthy 36 GiB runs use about 20 GiB. A separate run froze growth on
/// a kernel warning at 14.5 GiB. On large hosts, use one static ceiling
/// unless the operator requests the adaptive pin budget for testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoryPolicy {
    Adaptive,
    EmergencyOnly,
}

impl MemoryPolicy {
    const LARGE_LIMIT: u64 = 26 << 30;

    fn select(physical: u64, pin_override: Option<&str>) -> Self {
        if physical >= 32 << 30 && pin_override.is_none_or(|v| v.trim() == "0") {
            Self::EmergencyOnly
        } else {
            Self::Adaptive
        }
    }

    pub(crate) fn current() -> Self {
        // Admission initializes before the host polling thread. A null device
        // requests host metrics only. Read once, outside the allocation path.
        #[cfg(windows)]
        {
            static POLICY: std::sync::OnceLock<MemoryPolicy> = std::sync::OnceLock::new();
            *POLICY.get_or_init(|| {
                let physical = crate::host::query(0).filter(|h| h.has(HostMemory::PHYSICAL)).map_or(0, |h| h.physical);
                Self::select(physical, std::env::var("VICTORY_METAL_PIN_BUDGET").ok().as_deref())
            })
        }
        #[cfg(not(windows))]
        { Self::select(0, None) }
    }

    fn total(self, recommended: u64) -> u64 {
        match self {
            Self::EmergencyOnly if recommended == 0 => Self::LARGE_LIMIT,
            Self::EmergencyOnly => Self::LARGE_LIMIT.min(recommended),
            Self::Adaptive if recommended == 0 => Budget::TOTAL_LIMIT,
            Self::Adaptive => Budget::TOTAL_LIMIT.min((u128::from(recommended) * u128::from(Budget::TOTAL_PERCENT) / 100) as u64),
        }
    }

    fn budget(self, value: Option<&str>) -> Budget {
        let default = if self == Self::EmergencyOnly { Self::LARGE_LIMIT >> 20 } else { Budget::DEFAULT_MIB };
        let mib = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default);
        Budget { bytes: (mib != 0).then(|| mib.saturating_mul(1 << 20)) }
    }
}

/// A high-water mark on what the device has allocated, from
/// `VICTORY_METAL_VRAM_BUDGET_MIB` (17 GiB in adaptive mode, 26 GiB in
/// emergency-only mode, `0` disables the soft budget). Past it, submission
/// waits for the GPU to finish work that keeps retired allocations alive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    bytes: Option<u64>,
}

impl Budget {
    /// Non-wrapped allocations, including the title's static textures:
    /// above the 16.4 GiB of streamed 3D textures seen at peak (run 140f).
    pub const DEFAULT_MIB: u64 = 17 << 10;
    /// Everything Metal has allocated, wrappers included: 22.5 GiB, more
    /// than 6 GiB under the 28.7 GiB working set where macOS fails.
    pub const TOTAL_LIMIT: u64 = 45 << 29;
    /// Percent of Metal's recommended working set the total may reach.
    pub const TOTAL_PERCENT: u64 = 78;

    pub fn total_limit_bytes(recommended: u64) -> u64 {
        MemoryPolicy::current().total(recommended)
    }

    /// The budget an environment value gives (`None`: unset). A value that
    /// is not a number of MiB keeps the default.
    pub fn parse(value: Option<&str>) -> Self {
        MemoryPolicy::current().budget(value)
    }

    pub fn from_env() -> Self {
        Self::parse(std::env::var("VICTORY_METAL_VRAM_BUDGET_MIB").ok().as_deref())
    }

    /// Clamp the configured budget to the total device ceiling.
    pub fn hard_limit_bytes(&self, recommended_max_working_set_size: u64) -> u64 {
        let total = Self::total_limit_bytes(recommended_max_working_set_size);
        self.bytes.map_or(total, |budget| budget.min(total))
    }

    /// Whether `allocated` bytes are past the mark.
    pub fn over(&self, allocated: u64) -> bool {
        self.bytes.is_some_and(|limit| allocated > limit)
    }

    pub fn bytes(&self) -> Option<u64> {
        self.bytes
    }
}

/// One ceiling on everything Metal has allocated, shared by title wrappers
/// and the rest (textures, heaps, staging): the two shares never add up
/// past `total`. Separately they did, 17 408 MiB non-wrapped + 7 168 MiB
/// wrapped over a 22 428 MiB total (run 140f), so textures were denied
/// with the non-wrapped share 2 GiB short of its limit. Wrappers yield:
/// they borrow what the rest leaves unused, less a reserve for the next
/// texture heap, and with the rest at its limit keep `total - nonwrapped`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ceiling {
    pub total: u64,
    /// The non-wrapped limit ([`Budget::hard_limit_bytes`]), at most `total`.
    pub nonwrapped: u64,
    /// The most wrappers ever hold, at most `total`.
    pub wrapped: u64,
}

/// Which limit of a [`Ceiling`] refuses an allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeilingRefusal {
    Nonwrapped,
    Total,
}

impl CeilingRefusal {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nonwrapped => "nonwrapped",
            Self::Total => "total",
        }
    }
}

impl Ceiling {
    /// Room wrappers leave below the total for the rest to grow into
    /// between boundaries: a medium texture heap (256 MiB) twice.
    pub const TEXTURE_RESERVE: u64 = 512 << 20;

    pub fn new(total: u64, nonwrapped: u64, wrapped: u64) -> Self {
        Self { total, nonwrapped: nonwrapped.min(total), wrapped: wrapped.min(total) }
    }

    /// What wrappers keep with the rest at its limit.
    pub fn wrapped_floor(&self) -> u64 {
        self.wrapped.min(self.total - self.nonwrapped)
    }

    /// Reclaim idle wrappers while preserving a working set for live bindings.
    pub fn reclaim_floor(&self, strain: Option<Strain>) -> u64 {
        let minimum = self.wrapped.min(2 << 30);
        if strain.is_some() { minimum } else { self.wrapped_floor().max(minimum) }
    }

    /// What wrappers may hold with `nonwrapped` bytes allocated otherwise.
    /// With `nonwrapped` at most its limit, `nonwrapped + wrapped_limit`
    /// never passes the total.
    pub fn wrapped_limit(&self, nonwrapped: u64) -> u64 {
        self.wrapped_limit_for(nonwrapped, MemoryPolicy::current())
    }

    fn wrapped_limit_for(&self, nonwrapped: u64, policy: MemoryPolicy) -> u64 {
        let unused = self.total.saturating_sub(nonwrapped);
        // Large-host default: wrappers share the entire hard limit with textures.
        if policy == MemoryPolicy::EmergencyOnly && self.wrapped == self.total {
            return unused;
        }
        self.wrapped
            .min(unused.saturating_sub(Self::TEXTURE_RESERVE))
            .max(self.wrapped_floor())
            .min(unused)
    }

    /// The non-wrapped limit in force with `wrapped` bytes of wrappers:
    /// the total less those, never past the non-wrapped limit.
    pub fn nonwrapped_limit(&self, wrapped: u64) -> u64 {
        self.nonwrapped.min(self.total.saturating_sub(wrapped))
    }

    /// Which limit refuses `bytes` more with `allocated` bytes allocated,
    /// `wrapped` of them wrappers; `None` if it fits.
    pub fn refusal(&self, bytes: u64, allocated: u64, wrapped: u64) -> Option<CeilingRefusal> {
        let over = |used: u64, limit: u64| used.checked_add(bytes).is_none_or(|total| total > limit);
        if over(allocated.saturating_sub(wrapped), self.nonwrapped) {
            Some(CeilingRefusal::Nonwrapped)
        } else if over(allocated, self.total) {
            Some(CeilingRefusal::Total)
        } else {
            None
        }
    }
}

/// What the host has left for memory the GPU pins, as `VM_HostMemory`
/// (`native/victorymetal/src/winemetal_thunks.h`) reads it: bytes, and the
/// `VM_HOST_*` bits of what could be read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMemory {
    pub valid: u64,
    pub physical: u64,
    /// `HOST_VM_INFO64` `free_count`: speculative pages included (`vm_stat`
    /// prints "Pages free" with them taken out).
    pub free: u64,
    pub inactive: u64,
    pub speculative: u64,
    pub purgeable: u64,
    pub wired: u64,
    pub compressed: u64,
    pub swap_total: u64,
    pub swap_used: u64,
    /// `kern.memorystatus_level`: percent of memory available.
    pub free_percent: u64,
    /// `kern.memorystatus_vm_pressure_level`: 1 normal, 2 warn, 4 critical.
    pub pressure_level: u64,
    /// This process' `currentAllocatedSize`, read with the rest.
    pub gpu_allocated: u64,
    pub gpu_recommended: u64,
    /// GPU memory in use by every process, this one included.
    pub gpu_in_use: u64,
}

impl HostMemory {
    pub const VM: u64 = 1;
    pub const PHYSICAL: u64 = 2;
    pub const SWAP: u64 = 4;
    pub const LEVEL: u64 = 8;
    pub const DEVICE: u64 = 16;
    pub const GPU_IN_USE: u64 = 32;
    /// `kern.memorystatus_vm_pressure_level` at warn.
    pub const PRESSURE_WARN: u64 = 2;
    pub const PRESSURE_CRITICAL: u64 = 4;

    fn critical(&self) -> bool {
        self.has(Self::LEVEL) && self.pressure_level >= Self::PRESSURE_CRITICAL
    }

    fn has(&self, bits: u64) -> bool {
        self.valid & bits == bits
    }

    /// RAM the host can hand out without swapping: free (speculative
    /// included, as `free_count` counts them), inactive and purgeable pages.
    pub fn available(&self) -> Option<u64> {
        self.has(Self::VM).then(|| self.free.saturating_add(self.inactive).saturating_add(self.purgeable))
    }

    /// Swap used past `baseline` (what was swapped out when the host was
    /// first read): this run's swapping, not the host's history.
    pub fn swap_growth(&self, baseline: u64) -> u64 {
        if self.has(Self::SWAP) { self.swap_used.saturating_sub(baseline) } else { 0 }
    }

    /// `vm.swapusage` total less used, if swap is on.
    pub fn swap_free(&self) -> Option<u64> {
        (self.has(Self::SWAP) && self.swap_total != 0).then(|| self.swap_total.saturating_sub(self.swap_used))
    }

    /// GPU memory other processes hold (the GPU-wide figure less ours).
    pub fn foreign_gpu(&self) -> u64 {
        if self.has(Self::GPU_IN_USE | Self::DEVICE) { self.gpu_in_use.saturating_sub(self.gpu_allocated) } else { 0 }
    }
}

/// The host-aware envelope on what Metal may hold ([`pin_budget`]), from
/// `VICTORY_METAL_PIN_BUDGET` (`0`: off) and the variables below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinSettings {
    /// Only stop growth on critical kernel pressure. The static device ceiling
    /// applies independently in both modes.
    pub critical_only: bool,
    /// Host wired memory, ours included, stays at most this percent of
    /// physical RAM (`VICTORY_METAL_PIN_WIRED_PCT`). Every byte the GPU
    /// makes resident is wired. Under pressure the cap drops to at most 55%.
    pub wired_percent: u64,
    /// Of the recommended working set, left to other processes' GPU
    /// memory and the system: at most this, and at most a sixth of the
    /// working set ([`PinSettings::gpu_reserve_for`]).
    pub gpu_reserve: u64,
    /// Available RAM to leave free when the host is under pressure.
    pub ram_reserve: u64,
    /// Below this free percentage, sustained swap growth signals host strain
    /// (`VICTORY_METAL_PIN_FREE_PCT`).
    pub min_free_percent: u64,
    /// Swap used when the host was first read ([`crate::host::start`]).
    /// Swap stays used until reboot: only growth past this is this run's
    /// pressure ([`HostMemory::swap_growth`]).
    pub swap_baseline: u64,
}

impl PinSettings {
    pub const DEFAULT: Self = Self {
        critical_only: false, wired_percent: 65, gpu_reserve: 4 << 30, ram_reserve: 4 << 30,
        min_free_percent: Strain::FREE_PERCENT, swap_baseline: 0,
    };

    /// Under [`SWAP_FREE_FLOOR`] of free swap, with this run's swap grown
    /// at least this much, nothing grows. Any growth fills a 1 GiB swap
    /// file before macOS adds the next, so a smaller slack would stop
    /// healthy runs: run 2d0fabe1 had grown 1.55 GiB at its wedge (the
    /// wired limit stops it first), and 5.2 GiB in `?E`.
    pub const SWAP_GROWTH_SLACK: u64 = 2 << 30;

    /// Swap growth large enough to tighten the pin envelope.
    const SWAP_PRESSURE_GROWTH: u64 = 512 << 20;

    /// RAM to leave for other work on a healthy host.
    const HEALTHY_RAM_RESERVE: u64 = 6 << 30;
    const PRESSURED_WIRED_PERCENT: u64 = 55;

    /// The GPU reserve is one sixth of the working set, up to the configured reserve.
    pub fn gpu_reserve_for(&self, recommended: u64) -> u64 {
        self.gpu_reserve.min(recommended / 6)
    }

    /// The settings `var` gives (`None`: the envelope is off).
    pub fn parse(var: impl Fn(&str) -> Option<String>) -> Option<Self> {
        if var("VICTORY_METAL_PIN_BUDGET").is_some_and(|v| v.trim() == "0") {
            return None;
        }
        let num = |k: &str| var(k).and_then(|v| v.trim().parse::<u64>().ok());
        Some(Self {
            wired_percent: num("VICTORY_METAL_PIN_WIRED_PCT").unwrap_or(Self::DEFAULT.wired_percent).clamp(20, 90),
            min_free_percent: num("VICTORY_METAL_PIN_FREE_PCT").unwrap_or(Self::DEFAULT.min_free_percent).min(90),
            ..Self::DEFAULT
        })
    }

    pub fn from_env() -> Option<Self> {
        Self::parse(|k| std::env::var(k).ok()).map(|s| Self { critical_only: MemoryPolicy::current() == MemoryPolicy::EmergencyOnly, ..s })
    }
}

/// What bounds a [`PinBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinLimit {
    /// The static ceiling ([`Budget::total_limit_bytes`]): the host leaves more.
    Ceiling,
    /// The working set less other processes' GPU memory and a reserve.
    Gpu,
    /// Host wired memory at [`PinSettings::wired_percent`].
    Wired,
    /// The RAM envelope, with a tighter available-memory cap under pressure.
    Ram,
    /// Free swap under [`SWAP_FREE_FLOOR`] while this run grows swap: no growth.
    Swap,
    /// Memory pressure: no growth.
    Pressure,
    /// The host has not been read for [`HOST_STALE_MS`]: no growth.
    Stale,
}

impl PinLimit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ceiling => "ceiling",
            Self::Gpu => "gpu",
            Self::Wired => "wired",
            Self::Ram => "ram",
            Self::Swap => "swap",
            Self::Pressure => "pressure",
            Self::Stale => "stale",
        }
    }

    /// Whether this limit is the host's rather than the static ceiling.
    pub fn host(self) -> bool {
        self != Self::Ceiling
    }
}

/// The most Metal may hold: `bytes`, and the limit that sets it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinBudget {
    pub bytes: u64,
    pub limit: PinLimit,
}

/// In adaptive mode a host snapshot older than this gives no growth: the host could not be
/// read, and a thread stuck reading it is a host in trouble.
pub const HOST_STALE_MS: u64 = 5_000;

/// REPORT §5's swap hard stop: under this much free swap, nothing grows.
/// macOS adds 1 GiB swap files on demand, so old swap or a little growth
/// alone often leaves less than this free; the stop needs this run's swap
/// to have grown [`PinSettings::SWAP_GROWTH_SLACK`] as well.
pub const SWAP_FREE_FLOOR: u64 = 1 << 30;

/// How far Metal's allocations (`host.gpu_allocated` when the host was
/// read) may go on `host` without pinning memory past its safe envelope,
/// never past `ceiling_total`. In critical-only mode the ceiling stands
/// until critical pressure freezes growth. Adaptive mode takes the smallest of:
///
/// - the recommended working set less other processes' GPU memory and
///   [`PinSettings::gpu_reserve_for`];
/// - ours plus what keeps host wired memory under
///   [`PinSettings::wired_percent`] of RAM (what the GPU makes resident is
///   wired, so growth is wired growth);
/// - physical RAM less foreign wired memory and a reserve on a healthy host;
///   under pressure, our current allocation plus available RAM, less swap
///   growth and [`PinSettings::ram_reserve`];
/// - ours, under [`SWAP_FREE_FLOOR`] of free swap while swap grows;
/// - ours, at kernel warn pressure or below 15% free with at least 1 GiB of new swap.
///
/// All but the first may fall under ours: the excess is what to let go of.
/// What `host` could not read does not limit.
pub fn pin_budget(host: &HostMemory, ceiling_total: u64, s: &PinSettings) -> PinBudget {
    let mut budget = PinBudget { bytes: ceiling_total, limit: PinLimit::Ceiling };
    if !host.has(HostMemory::DEVICE) {
        return budget;
    }
    let mut cap = |bytes: u64, limit| {
        if bytes < budget.bytes {
            budget = PinBudget { bytes, limit };
        }
    };
    let own = host.gpu_allocated;
    if s.critical_only {
        if host.critical() {
            cap(own, PinLimit::Pressure);
        }
        return budget;
    }
    if host.gpu_recommended != 0 {
        let reserve = s.gpu_reserve_for(host.gpu_recommended);
        cap(host.gpu_recommended.saturating_sub(host.foreign_gpu()).saturating_sub(reserve), PinLimit::Gpu);
    }
    let swap_growth = host.swap_growth(s.swap_baseline);
    let warn = host.has(HostMemory::LEVEL) && host.pressure_level >= HostMemory::PRESSURE_WARN;
    let strained = warn || swap_growth >= PinSettings::SWAP_PRESSURE_GROWTH;
    let physical = host.has(HostMemory::VM | HostMemory::PHYSICAL) && host.physical != 0;
    let foreign_wired = host.wired.saturating_sub(own);
    if physical {
        let pct = if strained { s.wired_percent.min(PinSettings::PRESSURED_WIRED_PERCENT) } else { s.wired_percent };
        let wired_cap = (u128::from(host.physical) * u128::from(pct) / 100) as u64;
        cap(wired_cap.saturating_sub(foreign_wired), PinLimit::Wired);
    }
    if strained {
        if let Some(available) = host.available() {
            cap(own.saturating_add(available).saturating_sub(swap_growth).saturating_sub(s.ram_reserve), PinLimit::Ram);
        }
    } else if physical {
        cap(host.physical.saturating_sub(foreign_wired).saturating_sub(PinSettings::HEALTHY_RAM_RESERVE), PinLimit::Ram);
    }
    if host.swap_free().is_some_and(|free| free < SWAP_FREE_FLOOR) && swap_growth >= PinSettings::SWAP_GROWTH_SLACK {
        cap(own, PinLimit::Swap);
    }
    if warn || (host.has(HostMemory::LEVEL) && swap_growth >= 1 << 30 && host.free_percent < 15) {
        cap(own, PinLimit::Pressure);
    }
    budget
}

/// [`pin_budget`] for a snapshot `age_ms` old (`None`: the host is never
/// read, as without `VM_HostMemory`; the ceiling stands).
pub fn pin_budget_at(host: Option<(&HostMemory, u64)>, ceiling_total: u64, s: Option<&PinSettings>) -> PinBudget {
    let ceiling = PinBudget { bytes: ceiling_total, limit: PinLimit::Ceiling };
    match (host, s) {
        (Some((host, age_ms)), Some(s)) if age_ms > HOST_STALE_MS && !s.critical_only => {
            PinBudget { bytes: host.gpu_allocated.min(ceiling_total), limit: PinLimit::Stale }
        }
        (Some((host, _)), Some(s)) => pin_budget(host, ceiling_total, s),
        _ => ceiling,
    }
}

/// Milliseconds since the first call, from 1.
pub fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// The slow residency commit breaker: `VICTORY_METAL_COMMIT_BREAKER_MS`
/// (50; `0`: off), `VICTORY_METAL_COMMIT_BREAKER_QUIET_MS` (500) and
/// `VICTORY_METAL_COMMIT_BREAKER_COOLDOWN_MS` (2000).
///
/// A slow commit trips it only where it says the kernel's wire path is
/// struggling: on a strained host ([`host_strain`]) from `threshold_ms`, on
/// a quiet one from `quiet_ms`. Below the 2-second emergency ceiling, a
/// batch must also average at least 10 ms per changed allocation.
/// A clean host's loading commits are slow by
/// their size alone: run 5cbaf4f5 (Wave 1D) took 113 ms for a 512-change
/// batch at 6.7 GiB pinned (24% wired, 69% free) and ran on; run 2d0fabe1
/// (Wave 1E) went `?E` after slow commits on a host at 40% wired and past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BreakerSettings {
    /// A commit at least this slow trips the breaker on a strained host;
    /// 0: never.
    pub threshold_ms: u64,
    /// Minimum duration for a trip on a quiet or unread host.
    pub quiet_ms: u64,
    /// How long a trip blocks growth.
    pub cooldown_ms: u64,
}

impl BreakerSettings {
    pub const DEFAULT: Self = Self { threshold_ms: 50, quiet_ms: 500, cooldown_ms: 2_000 };

    pub fn parse(var: impl Fn(&str) -> Option<String>) -> Self {
        let num = |k: &str| var(k).and_then(|v| v.trim().parse::<u64>().ok());
        let threshold_ms = num("VICTORY_METAL_COMMIT_BREAKER_MS").unwrap_or(Self::DEFAULT.threshold_ms);
        Self {
            threshold_ms,
            quiet_ms: num("VICTORY_METAL_COMMIT_BREAKER_QUIET_MS").unwrap_or(Self::DEFAULT.quiet_ms).max(threshold_ms),
            cooldown_ms: num("VICTORY_METAL_COMMIT_BREAKER_COOLDOWN_MS").unwrap_or(Self::DEFAULT.cooldown_ms).clamp(100, 600_000),
        }
    }

    /// Whether a commit of `elapsed_ms` trips the breaker, with the host
    /// strained or not.
    pub fn trips(&self, elapsed_ms: u64, changes: usize, strain: Option<Strain>) -> bool {
        let threshold = if strain.is_some() { self.threshold_ms } else { self.quiet_ms };
        self.threshold_ms != 0
            && (elapsed_ms >= 2_000 || (elapsed_ms >= threshold && elapsed_ms / changes.max(1) as u64 >= 10))
    }

    pub fn from_env() -> Self {
        static S: std::sync::OnceLock<BreakerSettings> = std::sync::OnceLock::new();
        *S.get_or_init(|| Self::parse(|k| std::env::var(k).ok()))
    }
}

/// What makes the host strained enough for a [`BreakerSettings::threshold_ms`]
/// commit to trip the breaker ([`host_strain`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strain {
    /// Wired memory at [`Strain::WIRED_PERCENT`] of RAM or more while swap grows.
    Wired,
    /// Ours at [`Strain::BUDGET_PERCENT`] of the host envelope while swap grows.
    Budget,
    /// Low available percentage accompanied by sustained swap growth.
    Free,
    /// Warn memory pressure or worse.
    Pressure,
    /// The host has not been read for [`HOST_STALE_MS`].
    Stale,
}

impl Strain {
    pub const WIRED_PERCENT: u64 = 40;
    pub const BUDGET_PERCENT: u64 = 70;
    pub const FREE_PERCENT: u64 = 20;

    pub fn name(self) -> &'static str {
        match self {
            Self::Wired => "wired",
            Self::Budget => "budget",
            Self::Free => "free",
            Self::Pressure => "pressure",
            Self::Stale => "stale",
        }
    }
}

/// What strains `host`, read `age_ms` ago (`None`: the host is quiet, or
/// is not watched and only [`BreakerSettings::quiet_ms`] trips). What the
/// host could not read does not strain it.
pub fn host_strain(host: Option<(&HostMemory, u64)>, s: &PinSettings) -> Option<Strain> {
    let (host, age_ms) = host?;
    if s.critical_only {
        return host.critical().then_some(Strain::Pressure);
    }
    if age_ms > HOST_STALE_MS {
        return Some(Strain::Stale);
    }
    let at_least = |part: u64, whole: u64, pct: u64| whole != 0 && u128::from(part) * 100 >= u128::from(whole) * u128::from(pct);
    if host.has(HostMemory::LEVEL) && host.pressure_level >= HostMemory::PRESSURE_WARN {
        return Some(Strain::Pressure);
    }
    // Swap grows in small steps even on a healthy host.
    if host.swap_growth(s.swap_baseline) < PinSettings::SWAP_PRESSURE_GROWTH {
        return None;
    }
    if host.has(HostMemory::LEVEL) && host.free_percent < s.min_free_percent {
        return Some(Strain::Free);
    }
    if host.has(HostMemory::VM | HostMemory::PHYSICAL)
        && at_least(host.wired, host.physical, Strain::WIRED_PERCENT)
    {
        return Some(Strain::Wired);
    }
    let envelope = pin_budget(host, u64::MAX, s);
    let near = u128::from(host.gpu_allocated) * 100 >= u128::from(envelope.bytes) * u128::from(Strain::BUDGET_PERCENT);
    (envelope.limit.host() && near).then_some(Strain::Budget)
}

/// A slow `MTLResidencySet` commit on a strained host says the kernel's
/// wire path is struggling at the memory pinned now (run 2d0fabe1: 608 ms,
/// 62 s before a commit never came back). Once tripped, wrappers and
/// textures do not grow, and neither wrappers nor textures are evicted (no
/// residency commit, no wait for the GPU), until the cooldown has passed;
/// a trip during one extends it.
#[derive(Debug, Default)]
pub struct CommitBreaker {
    /// Growth is blocked before this ([`now_ms`]); 0: never tripped.
    until_ms: std::sync::atomic::AtomicU64,
    trips: std::sync::atomic::AtomicU64,
    refusals: std::sync::atomic::AtomicU64,
}

/// A trip ([`CommitBreaker::note`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trip {
    /// Trips so far, this one included.
    pub trips: u64,
    /// The breaker was not latched before: the trip to log.
    pub latched_now: bool,
    pub until_ms: u64,
}

impl CommitBreaker {
    pub const fn new() -> Self {
        use std::sync::atomic::AtomicU64;
        Self { until_ms: AtomicU64::new(0), trips: AtomicU64::new(0), refusals: AtomicU64::new(0) }
    }

    /// A commit took `elapsed_ms`, ending at `now_ms` on a host `strain`
    /// strains: the trip, if it is one ([`BreakerSettings::trips`]).
    pub fn note(&self, s: &BreakerSettings, elapsed_ms: u64, changes: usize, strain: Option<Strain>, now_ms: u64) -> Option<Trip> {
        use std::sync::atomic::Ordering;
        if !s.trips(elapsed_ms, changes, strain) {
            return None;
        }
        let until_ms = now_ms.saturating_add(s.cooldown_ms);
        let before = self.until_ms.fetch_max(until_ms, Ordering::AcqRel);
        let trips = self.trips.fetch_add(1, Ordering::Relaxed) + 1;
        Some(Trip { trips, latched_now: before <= now_ms, until_ms: until_ms.max(before) })
    }

    /// Whether growth is blocked at `now_ms`.
    pub fn latched(&self, now_ms: u64) -> bool {
        now_ms < self.until_ms.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Counts a growth the latch refused; the count so far.
    pub fn refused(&self) -> u64 {
        self.refusals.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    pub fn trips(&self) -> u64 {
        self.trips.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The process' breaker, tripped by residency commits.
pub static COMMIT_BREAKER: CommitBreaker = CommitBreaker::new();

/// Whether the breaker blocks growth now (it is off when
/// `VICTORY_METAL_COMMIT_BREAKER_MS=0`: it never trips).
pub fn growth_blocked() -> bool {
    COMMIT_BREAKER.latched(now_ms())
}

#[cfg(test)]
mod tests {
    use super::{Budget, Retirement};

    #[test]
    fn nothing_goes_before_it_is_sealed_however_far_the_gpu_is() {
        let mut r = Retirement::new();
        r.retire("texture", 64);
        assert!(r.take(u64::MAX).is_empty());
        assert_eq!((r.pending(), r.pending_bytes()), (1, 64));
        assert_eq!(r.last_fence(), None);
    }

    #[test]
    fn a_sealed_item_goes_only_once_its_fence_completes() {
        let mut r = Retirement::new();
        r.retire(1, 10);
        r.seal(7);
        assert_eq!(r.last_fence(), Some(7));
        assert!(r.take(6).is_empty(), "submission 7 may still name it");
        assert_eq!(r.take(7), vec![1]);
        assert_eq!((r.pending(), r.pending_bytes()), (0, 0));
        assert_eq!((r.stats.released, r.stats.released_bytes), (1, 10));
    }

    #[test]
    fn items_retired_after_a_seal_wait_for_the_next_one() {
        let mut r = Retirement::new();
        r.retire('a', 1);
        r.seal(3);
        // Retired while submission 4 was encoding: it may name 'b'.
        r.retire('b', 2);
        assert_eq!(r.take(10), vec!['a']);
        r.seal(4);
        assert!(r.take(3).is_empty());
        assert_eq!(r.take(4), vec!['b']);
    }

    #[test]
    fn fences_never_go_back() {
        let mut r = Retirement::new();
        r.retire(1, 0);
        r.seal(9);
        r.retire(2, 0);
        // A lower serial (another counter's view, a late caller) waits as 9.
        r.seal(5);
        assert_eq!(r.last_fence(), Some(9));
        assert!(r.take(8).is_empty());
        assert_eq!(r.take(9), vec![1, 2]);
    }

    #[test]
    fn release_follows_completion_in_fence_order() {
        let mut r = Retirement::new();
        for fence in 1..=5 {
            r.retire(fence, fence * 100);
            r.seal(fence);
        }
        assert_eq!(r.pending_bytes(), 1500);
        assert_eq!(r.take(2), vec![1, 2]);
        assert_eq!(r.pending_bytes(), 1200);
        assert_eq!(r.take(4), vec![3, 4]);
        assert_eq!(r.take(5), vec![5]);
        assert_eq!(r.stats.retired, 5);
        assert_eq!(r.stats.released, 5);
        assert_eq!(r.stats.released_bytes, r.stats.retired_bytes);
    }

    #[test]
    fn the_budget_defaults_to_17_gib_and_zero_turns_it_off() {
        let default = Budget::parse(None);
        assert_eq!(default.bytes(), Some(17 << 30));
        assert!(!default.over(17 << 30));
        assert!(default.over((17 << 30) + 1));
        assert_eq!(Budget::parse(Some("not a number")), default);
        assert_eq!(Budget::parse(Some(" 2048 ")).bytes(), Some(2 << 30));
        let off = Budget::parse(Some("0"));
        assert_eq!(off.bytes(), None);
        assert!(!off.over(u64::MAX));
    }

    #[test]
    fn hard_limit_respects_both_budget_and_recommended_working_set() {
        let budget = Budget::parse(Some("2048"));
        assert_eq!(budget.hard_limit_bytes(4 << 30), 2 << 30);
        assert_eq!(budget.hard_limit_bytes(2 << 30), (2u64 << 30) * 78 / 100);
        assert_eq!(budget.hard_limit_bytes(0), 2 << 30);
        assert_eq!(Budget::parse(None).hard_limit_bytes(0), 17 << 30);
        assert_eq!(Budget::parse(Some("0")).hard_limit_bytes(4 << 30), (4u64 << 30) * 78 / 100);
        assert_eq!(Budget::parse(Some("0")).hard_limit_bytes(0), 23_040 << 20);
        assert_eq!(Budget::parse(Some("0")).hard_limit_bytes(u64::MAX), 23_040 << 20);
    }

    #[test]
    fn total_ceiling_includes_wrappers_and_leaves_headroom() {
        const MIB: u64 = 1 << 20;
        // M3 Max, 36 GiB: 78% of the 28 753 MiB recommended working set.
        let m3_max = Budget::total_limit_bytes(28_753 * MIB);
        assert_eq!(m3_max, 28_753 * MIB * 78 / 100);
        assert!((22_400 * MIB..=23_040 * MIB).contains(&m3_max));
        assert!(28_753 * MIB - m3_max > 6_200 * MIB, "over 6.2 GiB below the OOM cliff");
        assert_eq!(Budget::TOTAL_LIMIT, 23_040 * MIB);
        assert_eq!(Budget::total_limit_bytes(64 << 30), 23_040 * MIB);
        assert_eq!(Budget::total_limit_bytes(16 << 30), (16u64 << 30) * 78 / 100);
        assert_eq!(Budget::total_limit_bytes(0), 23_040 * MIB);
        assert_eq!(Budget::total_limit_bytes(u64::MAX), 23_040 * MIB);
        assert_eq!(Budget::parse(Some("99999")).hard_limit_bytes(36 << 30), 23_040 * MIB);
        // The non-wrapped peak fits under the total with the wrapped budget.
        assert!(Budget::parse(None).hard_limit_bytes(28_753 * MIB) == 17 << 30);
    }

    #[test]
    fn wrapped_and_nonwrapped_shares_never_pass_the_total() {
        use super::{Ceiling, CeilingRefusal};
        const MIB: u64 = 1 << 20;
        let total = Budget::total_limit_bytes(28_753 * MIB);
        let nonwrapped = Budget::parse(None).hard_limit_bytes(28_753 * MIB);
        let c = Ceiling::new(total, nonwrapped, 7 << 30);
        // Run 140f: the shares added up to 24 576 MiB over a 22 427 MiB total.
        assert!(nonwrapped + (7 << 30) > total);
        assert_eq!(c.wrapped_floor(), total - nonwrapped);
        let mut n = 0;
        while n <= nonwrapped {
            let w = c.wrapped_limit(n);
            assert!(n + w <= total, "nonwrapped {n} + wrapped {w} past {total}");
            assert!(w >= c.wrapped_floor() && w <= 7 << 30);
            // With wrappers at their limit, a 256 MiB texture heap that fits
            // the non-wrapped limit also fits the total.
            if n + 256 * MIB <= nonwrapped {
                assert_eq!(c.refusal(256 * MIB, n + w, w), None, "spurious denial at nonwrapped {n}");
            }
            n += 64 * MIB;
        }
        // Little else allocated: wrappers get their whole budget.
        assert_eq!(c.wrapped_limit(4_000 * MIB), 7 << 30);
        // The first logged denial: 15 007 MiB non-wrapped, 7 166 MiB wrapped,
        // a 256 MiB heap. Wrappers now stop short of that.
        assert!(c.wrapped_limit(15_007 * MIB) < 7_166 * MIB);
        assert_eq!(c.refusal(256 * MIB, 22_174 * MIB, 7_166 * MIB), Some(CeilingRefusal::Total));
        assert_eq!(c.refusal(256 * MIB, 15_007 * MIB + c.wrapped_limit(15_007 * MIB), c.wrapped_limit(15_007 * MIB)), None);
        // Past the non-wrapped limit, and the active limit the log prints.
        assert_eq!(c.refusal(1, nonwrapped, 0), Some(CeilingRefusal::Nonwrapped));
        assert_eq!(c.nonwrapped_limit(7_166 * MIB), total - 7_166 * MIB);
        assert_eq!(c.nonwrapped_limit(0), nonwrapped);
        // Over its limit, the rest still leaves wrappers no more than the total.
        assert_eq!(c.wrapped_limit(total - MIB), MIB);
        assert_eq!(c.wrapped_limit(total + MIB), 0);
    }

    #[test]
    fn a_ceiling_clamps_its_shares_to_the_total() {
        use super::Ceiling;
        let c = Ceiling::new(100, 200, 300);
        assert_eq!((c.nonwrapped, c.wrapped, c.wrapped_floor()), (100, 100, 0));
        // No non-wrapped budget (`VICTORY_METAL_VRAM_BUDGET_MIB=0`): the
        // rest may take the whole total, so wrappers have no floor.
        let c = Ceiling::new(1 << 40, 1 << 40, 7 << 30);
        assert_eq!(c.wrapped_floor(), 0);
        assert_eq!(c.wrapped_limit((1 << 40) - (Ceiling::TEXTURE_RESERVE + 1)), 1);
        assert_eq!(c.wrapped_limit(0), 7 << 30);
        assert_eq!(c.refusal(u64::MAX, 0, 0), Some(super::CeilingRefusal::Nonwrapped));
    }

    #[test]
    fn the_budget_sits_under_the_seen_failure() {
        // Command buffers failed with allocated_mib=25138 (run 140f).
        assert!(Budget::parse(None).over(25_138 << 20));
    }
}

#[cfg(test)]
mod host_tests {
    use super::{BreakerSettings, CommitBreaker, HOST_STALE_MS, HostMemory, PinLimit, PinSettings, Strain, host_strain, pin_budget,
        pin_budget_at};
    use std::collections::HashMap;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    /// The M3 Max both runs had: 36 GiB of 16 KiB pages.
    const PAGE: u64 = 16_384;
    const PHYSICAL: u64 = 38_654_705_664;
    const RECOMMENDED: u64 = 28_753 * MIB;
    /// `Budget::total_limit_bytes(RECOMMENDED)`.
    const CEILING: u64 = 22_428 * MIB;
    /// Residency `allocated_bytes` of the commit that never came back
    /// (run 2d0fabe1, 09:52:44): the kernel wedge.
    const WEDGE: u64 = 20_366_671_872;

    struct VmStat {
        free: u64,
        inactive: u64,
        speculative: u64,
        purgeable: u64,
        wired: u64,
        compressor: u64,
    }

    /// `vm` as `vm_stat` prints it ("Pages free" without the speculative
    /// ones), read back as `HOST_VM_INFO64` gives it: `free_count` with them.
    fn host(vm: VmStat, swap_total_mib: f64, swap_used_mib: f64, free_percent: u64, gpu_in_use: u64, own: u64) -> HostMemory {
        HostMemory {
            valid: HostMemory::VM | HostMemory::PHYSICAL | HostMemory::SWAP | HostMemory::LEVEL | HostMemory::DEVICE | HostMemory::GPU_IN_USE,
            physical: PHYSICAL,
            free: (vm.free + vm.speculative) * PAGE,
            inactive: vm.inactive * PAGE,
            speculative: vm.speculative * PAGE,
            purgeable: vm.purgeable * PAGE,
            wired: vm.wired * PAGE,
            compressed: vm.compressor * PAGE,
            swap_total: (swap_total_mib * MIB as f64) as u64,
            swap_used: (swap_used_mib * MIB as f64) as u64,
            free_percent,
            pressure_level: 1,
            gpu_allocated: own,
            gpu_recommended: RECOMMENDED,
            gpu_in_use,
        }
    }

    /// Run 2d0fabe1 `preflight.txt` (09:49:45): AGX 2.33 GiB in use by
    /// others, 5.05 GiB wired, 74% free, 702 MiB swapped; nothing of ours.
    fn wave1e_start() -> HostMemory {
        host(VmStat { free: 765_463, inactive: 441_300, speculative: 39_708, purgeable: 3_753, wired: 331_235, compressor: 244_922 },
            2048.0, 702.12, 74, 2_506_702_848, 0)
    }

    /// Run 2d0fabe1 `postflight.txt` (10:00:49), the process in `?E`:
    /// 21.8 GiB wired, 25% free, 2.29 GB swapped, ours at the wedge.
    fn wave1e_wedged() -> HostMemory {
        host(VmStat { free: 5_818, inactive: 253_943, speculative: 34_398, purgeable: 14_213, wired: 1_429_790, compressor: 290_556 },
            3072.0, 2290.88, 25, 22_924_345_344, WEDGE)
    }

    /// Run 5cbaf4f5 `preflight.txt` (08:02:33): a clean host.
    fn wave1d_start() -> HostMemory {
        host(VmStat { free: 704_689, inactive: 626_791, speculative: 20_995, purgeable: 7_493, wired: 181_697, compressor: 121_714 },
            2048.0, 775.75, 86, 13_664_256, 0)
    }

    fn lerp(a: u64, b: u64, t: f64) -> u64 {
        (a as f64 + (b as f64 - a as f64) * t).max(0.0) as u64
    }

    /// `start` with the host moved as run 2d0fabe1 moved it from its start
    /// to its wedge, in proportion to `own` of the wedge's pinned bytes.
    fn replayed(start: &HostMemory, own: u64) -> HostMemory {
        let (from, to) = (wave1e_start(), wave1e_wedged());
        let t = own as f64 / WEDGE as f64;
        // `s` moved by the share `t` of what run 2d0fabe1 moved from `a` to `b`.
        let shift = |s: u64, a: u64, b: u64| if b >= a { lerp(s, s + (b - a), t) } else { lerp(s, s.saturating_sub(a - b), t) };
        HostMemory {
            free: shift(start.free, from.free, to.free),
            inactive: shift(start.inactive, from.inactive, to.inactive),
            speculative: shift(start.speculative, from.speculative, to.speculative),
            purgeable: shift(start.purgeable, from.purgeable, to.purgeable),
            wired: shift(start.wired, from.wired, to.wired),
            compressed: shift(start.compressed, from.compressed, to.compressed),
            swap_total: shift(start.swap_total, from.swap_total, to.swap_total),
            swap_used: shift(start.swap_used, from.swap_used, to.swap_used),
            free_percent: shift(start.free_percent, from.free_percent, to.free_percent),
            // Other processes' GPU memory stays what it was.
            gpu_in_use: start.gpu_in_use + own,
            gpu_allocated: own,
            ..*start
        }
    }

    /// The settings `host::start` makes on `start`: its swap is history.
    fn settings_at(start: &HostMemory) -> PinSettings {
        PinSettings { swap_baseline: start.swap_used, ..PinSettings::DEFAULT }
    }

    /// The first pinned size, in 64 MiB steps, at which another 64 MiB is
    /// refused, and the limit that refuses it.
    fn first_refusal(start: &HostMemory) -> Option<(u64, PinLimit)> {
        let s = settings_at(start);
        (0..=(24 * GIB / (64 * MIB))).map(|step| step * 64 * MIB).find_map(|own| {
            let b = pin_budget(&replayed(start, own), CEILING, &s);
            (own + 64 * MIB > b.bytes).then_some((own, b.limit))
        })
    }

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs.iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect();
        move |k| map.get(k).cloned()
    }

    #[test]
    fn live_clean_startup_keeps_the_title_working_set() {
        // f108faa0, 13:07:18: available minus the old reserve was 9,462 MiB.
        let start = HostMemory {
            free: 13_558 * MIB,
            inactive: 0,
            purgeable: 0,
            wired: 6_246 * MIB,
            gpu_in_use: 3_550 * MIB,
            swap_used: 3 * MIB,
            ..wave1d_start()
        };
        let settings = settings_at(&start);
        let start_budget = pin_budget_at(Some((&start, 0)), CEILING, Some(&settings));
        assert_eq!(start_budget.limit, PinLimit::Wired);
        assert_eq!(start_budget.bytes / MIB, 17_715);
        let own = 11_679 * MIB;
        let running = HostMemory {
            gpu_allocated: own, gpu_in_use: start.gpu_in_use + own,
            wired: start.wired + own, free: 4_900 * MIB,
            free_percent: 25, ..start
        };
        assert_eq!(pin_budget(&running, CEILING, &settings), start_budget);
    }

    #[test]
    fn real_swap_growth_or_warn_pressure_tightens_the_wired_cap() {
        let start = wave1e_start();
        let s = settings_at(&start);
        let own = 17 * GIB;
        let h = HostMemory {
            gpu_allocated: own, gpu_in_use: start.gpu_in_use + own,
            wired: start.wired + own, ..start
        };
        let benign = HostMemory { swap_used: start.swap_used + 511 * MIB, ..h };
        assert!(pin_budget(&benign, CEILING, &s).bytes > own);
        let swapping = HostMemory { swap_used: start.swap_used + 512 * MIB, ..h };
        let warned = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..h };
        for pressured in [swapping, warned] {
            let budget = pin_budget(&pressured, CEILING, &s);
            assert_eq!(budget.limit, PinLimit::Wired);
            assert_eq!(budget.bytes, PHYSICAL * 55 / 100 - start.wired);
            assert!(budget.bytes < own);
        }
    }

    #[test]
    fn the_wave1e_host_refuses_growth_well_before_the_wedge() {
        let (own, limit) = first_refusal(&wave1e_start()).expect("a refusal before 24 GiB");
        // The wired cap tightens once this run starts swapping in earnest.
        assert_eq!(limit, PinLimit::Wired);
        assert!(own <= WEDGE - GIB, "first refusal at {} MiB", own >> 20);
        assert!(own >= 15 * GIB, "not absurdly early: {} MiB", own >> 20);
    }

    #[test]
    fn at_the_wedge_the_host_asks_for_memory_back() {
        let wedged = wave1e_wedged();
        let b = pin_budget(&wedged, CEILING, &PinSettings::DEFAULT);
        // 21.8 GiB wired against 19.8 GiB: memory must be released.
        assert!(matches!(b.limit, PinLimit::Wired | PinLimit::Ram));
        assert!(b.bytes < WEDGE - GIB / 2, "budget {} MiB", b.bytes >> 20);
        // Pressure still constrains a lax configured wired limit.
        let lax = PinSettings { wired_percent: 90, ..PinSettings::DEFAULT };
        assert!(pin_budget(&wedged, CEILING, &lax).bytes <= WEDGE);
        // Other processes held 2.38 GiB of GPU memory.
        assert_eq!(wedged.foreign_gpu(), 22_924_345_344 - WEDGE);
    }

    #[test]
    fn a_clean_host_keeps_room_the_wave1e_host_does_not() {
        let clean_host = wave1d_start();
        let dirty_host = wave1e_start();
        let clean = pin_budget(&clean_host, CEILING, &settings_at(&clean_host));
        let dirty = pin_budget(&dirty_host, CEILING, &settings_at(&dirty_host));
        // Wired at the start: 2.77 GiB against 5.05 GiB.
        assert_eq!((clean.limit, dirty.limit), (PinLimit::Wired, PinLimit::Wired));
        assert!(clean.bytes >= 15 * GIB && clean.bytes > dirty.bytes, "{clean:?} {dirty:?}");
        // The same growth on run 5cbaf4f5's host goes on 2.5 GiB further.
        let (clean_at, _) = first_refusal(&wave1d_start()).expect("refused before 24 GiB");
        let (dirty_at, _) = first_refusal(&wave1e_start()).unwrap();
        assert!(clean_at >= 17 * GIB && clean_at >= dirty_at + 2 * GIB + GIB / 2, "{} vs {} MiB", clean_at >> 20, dirty_at >> 20);
    }

    #[test]
    fn foreign_gpu_memory_and_pressure_limit_on_their_own() {
        let s = PinSettings::DEFAULT;
        // Plenty of RAM, little wired, but others hold 12 GiB of GPU memory.
        let mut h = wave1d_start();
        h.gpu_in_use = 12 * GIB;
        let b = pin_budget(&h, CEILING, &s);
        assert_eq!(b, super::PinBudget { bytes: RECOMMENDED - 12 * GIB - s.gpu_reserve, limit: PinLimit::Gpu });
        // Warn pressure: what we hold now, nothing more.
        let mut h = wave1d_start();
        h.gpu_allocated = 3 * GIB;
        h.pressure_level = HostMemory::PRESSURE_WARN;
        assert_eq!(pin_budget(&h, CEILING, &s), super::PinBudget { bytes: 3 * GIB, limit: PinLimit::Pressure });
        // Swap this run grew counts against free RAM.
        let mut h = wave1d_start();
        h.wired = 0;
        h.swap_used = 14 * GIB;
        h.swap_total = 15 * GIB;
        let b = pin_budget(&h, CEILING, &s);
        assert_eq!(b.limit, PinLimit::Ram);
        assert_eq!(b.bytes, h.available().unwrap() - 14 * GIB - s.ram_reserve);
    }

    #[test]
    fn what_the_host_cannot_say_does_not_limit() {
        let s = PinSettings::DEFAULT;
        // No device figures (an older bridge): the ceiling.
        let mut h = wave1e_wedged();
        h.valid &= !HostMemory::DEVICE;
        assert_eq!(pin_budget(&h, CEILING, &s).limit, PinLimit::Ceiling);
        // Only the device: the working set less the reserve.
        let h = HostMemory { valid: HostMemory::DEVICE, gpu_recommended: RECOMMENDED, gpu_allocated: GIB, ..HostMemory::default() };
        assert_eq!(pin_budget(&h, u64::MAX, &s), super::PinBudget { bytes: RECOMMENDED - s.gpu_reserve, limit: PinLimit::Gpu });
        assert_eq!(pin_budget(&h, CEILING, &s).limit, PinLimit::Ceiling);
        assert_eq!(h.foreign_gpu(), 0);
        assert_eq!(h.available(), None);
        // A healthy big host leaves the ceiling alone.
        let roomy = HostMemory { physical: 128 * GIB, free: 90 * GIB, wired: 4 * GIB, gpu_recommended: 96 * GIB, ..wave1d_start() };
        assert_eq!(pin_budget(&roomy, CEILING, &s).limit, PinLimit::Ceiling);
    }

    #[test]
    fn no_snapshot_keeps_the_ceiling_and_a_stale_one_stops_growth() {
        let s = PinSettings::DEFAULT;
        let h = HostMemory { gpu_allocated: 9 * GIB, ..wave1d_start() };
        assert_eq!(pin_budget_at(None, CEILING, Some(&s)).limit, PinLimit::Ceiling);
        assert_eq!(pin_budget_at(Some((&h, 0)), CEILING, None).limit, PinLimit::Ceiling);
        assert_eq!(pin_budget_at(Some((&h, HOST_STALE_MS)), CEILING, Some(&s)), pin_budget(&h, CEILING, &s));
        assert_eq!(pin_budget_at(Some((&h, HOST_STALE_MS + 1)), CEILING, Some(&s)), super::PinBudget { bytes: 9 * GIB, limit: PinLimit::Stale });
    }

    #[test]
    fn reclaimable_cache_does_not_pause_growth_or_remove_the_wrapper_floor() {
        let s = settings_at(&wave1d_start());
        let capacity = PHYSICAL * s.wired_percent / 100;
        let own = 13 * GIB;
        let mut h = HostMemory { wired: capacity - GIB, gpu_allocated: own, free: 18 * GIB,
            free_percent: 20, ..wave1d_start() };
        assert_eq!(pin_budget(&h, CEILING, &s), super::PinBudget { bytes: own + GIB, limit: PinLimit::Wired });
        let ceiling = super::Ceiling::new(22_428 * MIB, 17_408 * MIB, 7168 * MIB);
        h.swap_used = s.swap_baseline + 83 * MIB;
        h.free = 0;
        h.inactive = 0;
        h.purgeable = 0;
        for free in [19, 14, 20, 25] {
            h.free_percent = free;
            assert_eq!(pin_budget_at(Some((&h, 0)), CEILING, Some(&s)).bytes, own + GIB);
            let strain = host_strain(Some((&h, 0)), &s);
            assert_eq!(strain, None);
            assert_eq!(ceiling.reclaim_floor(strain), 5020 * MIB);
        }
        assert_eq!(ceiling.reclaim_floor(Some(Strain::Pressure)), 2048 * MIB);
        h.wired = capacity;
        assert_eq!(pin_budget(&h, CEILING, &s).bytes, own);
        h.wired += PAGE;
        assert_eq!(pin_budget(&h, CEILING, &s).bytes, own - PAGE);
    }

    #[test]
    fn low_free_needs_a_gib_of_new_swap_to_stop_growth() {
        let mut h = HostMemory { gpu_allocated: 4 * GIB, free: 20 * GIB, free_percent: 14, ..wave1d_start() };
        let s = settings_at(&h);
        h.swap_used += GIB - 1;
        h.swap_total = h.swap_used + 3 * GIB;
        assert!(pin_budget(&h, CEILING, &s).bytes > h.gpu_allocated);
        h.swap_used += 1;
        assert_eq!(pin_budget(&h, CEILING, &s), super::PinBudget { bytes: h.gpu_allocated, limit: PinLimit::Pressure });
        h.free_percent = 15;
        assert!(pin_budget(&h, CEILING, &s).bytes > h.gpu_allocated);
    }

    #[test]
    fn breaker_distinguishes_large_batches_from_slow_single_changes() {
        let s = BreakerSettings::DEFAULT;
        let b = CommitBreaker::new();
        let strained = Some(Strain::Wired);
        assert_eq!(b.note(&s, 51, 141, strained, 1), None);
        assert!(!b.latched(1));
        assert!(b.note(&s, 414, 1, strained, 2).is_some());
        assert!(b.latched(2));
        assert!(!s.trips(250, 141, strained));
        // Trip #3 in f108faa0: 3.44 ms per change despite the 826 ms batch.
        assert!(!s.trips(826, 240, strained));
        assert!(!s.trips(826, 240, None));
        assert!(!s.trips(1_999, 512, None) && s.trips(2_000, 512, None));
        assert!(s.trips(826, 1, strained));
        assert!(s.trips(826, 1, None));
        assert!(s.trips(50, 0, strained));
        assert!(!BreakerSettings { threshold_ms: 500, quiet_ms: 500, ..s }.trips(414, 1, strained));
    }

    #[test]
    fn large_mac_warn_admits_the_3d_working_set_without_reclaim() {
        use super::{Ceiling, MemoryPolicy};
        use crate::span_ranges::{Pressure, reserve_span, wrapped_budget};
        let host = HostMemory { pressure_level: 2, gpu_allocated: 20 * GIB, ..wave1e_wedged() };
        let policy = MemoryPolicy::select(host.physical, None);
        let total = policy.total(RECOMMENDED);
        let ceiling = Ceiling::new(total, policy.budget(None).bytes().unwrap(), wrapped_budget(None, policy));
        assert_eq!((ceiling.total, ceiling.nonwrapped, ceiling.wrapped), (26 * GIB, 26 * GIB, 26 * GIB));
        let s = PinSettings { critical_only: policy == MemoryPolicy::EmergencyOnly, ..PinSettings::DEFAULT };
        let pin = pin_budget_at(Some((&host, 0)), total, Some(&s));
        assert_eq!((pin.bytes, pin.limit), (total, PinLimit::Ceiling));
        assert_eq!(host_strain(Some((&host, 0)), &s), None);

        let wrapped = 7 * GIB + GIB / 2;
        let limit = ceiling.wrapped_limit_for(host.gpu_allocated - wrapped, policy);
        assert_eq!(limit, total - (host.gpu_allocated - wrapped));
        let mut reserved = 0;
        assert_eq!(reserve_span(wrapped, &mut reserved, 16 * MIB, limit), Ok(()));
        assert_eq!(reserved, 16 * MIB);
        assert!(host.gpu_allocated + 16 * MIB <= pin.bytes);
        assert_eq!(ceiling.refusal(256 * MIB, host.gpu_allocated, wrapped), None);
        let mut pressure = Pressure::default();
        assert_eq!(pressure.retarget_released(host.gpu_allocated, pin.bytes, wrapped, limit, 0), 0);
        assert!(!pressure.ready(100)); // evict_lru returns before scanning any wrappers.
    }

    #[test]
    fn large_mac_stops_growth_at_critical_pressure_or_the_device_ceiling() {
        use super::{Ceiling, CeilingRefusal, MemoryPolicy};
        let policy = MemoryPolicy::select(PHYSICAL, None);
        let s = PinSettings { critical_only: policy == MemoryPolicy::EmergencyOnly, ..PinSettings::DEFAULT };
        let total = policy.total(RECOMMENDED);
        for level in [4, 8] {
            let host = HostMemory { pressure_level: level, gpu_allocated: 20 * GIB, ..wave1e_wedged() };
            let pin = pin_budget(&host, total, &s);
            assert_eq!((pin.bytes, pin.limit), (host.gpu_allocated, PinLimit::Pressure));
            assert_eq!(host_strain(Some((&host, 0)), &s), Some(Strain::Pressure));
        }
        let c = Ceiling::new(total, total, total);
        assert_eq!(c.refusal(1, total, 7 * GIB), Some(CeilingRefusal::Total));
        assert_eq!(policy.total(24 * GIB), 24 * GIB);
        assert_eq!(MemoryPolicy::select(32 * GIB, None), policy);
        assert_eq!(MemoryPolicy::select(PHYSICAL, Some("0")), policy);
        assert_eq!(MemoryPolicy::select(PHYSICAL, Some("1")), MemoryPolicy::Adaptive);
        assert_eq!(MemoryPolicy::select(32 * GIB - 1, None), MemoryPolicy::Adaptive);
    }

    #[test]
    fn pin_settings_default_on_zero_off_and_clamped() {
        assert_eq!(PinSettings::parse(env(&[])), Some(PinSettings::DEFAULT));
        assert_eq!(PinSettings::parse(env(&[("VICTORY_METAL_PIN_BUDGET", "0")])), None);
        assert_eq!(PinSettings::parse(env(&[("VICTORY_METAL_PIN_BUDGET", "1")])), Some(PinSettings::DEFAULT));
        let s = PinSettings::parse(env(&[("VICTORY_METAL_PIN_WIRED_PCT", "99"), ("VICTORY_METAL_PIN_FREE_PCT", "95")])).unwrap();
        assert_eq!((s.wired_percent, s.min_free_percent), (90, 90));
        let s = PinSettings::parse(env(&[("VICTORY_METAL_PIN_WIRED_PCT", "5"), ("VICTORY_METAL_PIN_FREE_PCT", "junk")])).unwrap();
        assert_eq!((s.wired_percent, s.min_free_percent), (20, 20));
    }

    #[test]
    fn breaker_settings_default_50_ms_and_zero_turns_it_off() {
        assert_eq!(BreakerSettings::parse(env(&[])), BreakerSettings { threshold_ms: 50, quiet_ms: 500, cooldown_ms: 2_000 });
        let off = BreakerSettings::parse(env(&[("VICTORY_METAL_COMMIT_BREAKER_MS", "0")]));
        assert_eq!(off.threshold_ms, 0);
        let b = CommitBreaker::new();
        assert_eq!(b.note(&off, 10_000, 1, Some(Strain::Wired), 1), None);
        assert!(!b.latched(1));
        let s = BreakerSettings::parse(env(&[("VICTORY_METAL_COMMIT_BREAKER_MS", " 120 "), ("VICTORY_METAL_COMMIT_BREAKER_COOLDOWN_MS", "1")]));
        assert_eq!(s, BreakerSettings { threshold_ms: 120, quiet_ms: 500, cooldown_ms: 100 });
        // The quiet threshold is never under the strained one.
        let s = BreakerSettings::parse(env(&[("VICTORY_METAL_COMMIT_BREAKER_MS", "800"), ("VICTORY_METAL_COMMIT_BREAKER_QUIET_MS", "300")]));
        assert_eq!((s.threshold_ms, s.quiet_ms), (800, 800));
        let s = BreakerSettings::DEFAULT;
        assert!(!s.trips(49, 1, Some(Strain::Wired)) && s.trips(50, 1, Some(Strain::Wired)));
        assert!(!s.trips(499, 1, None) && s.trips(500, 1, None));
    }

    #[test]
    fn the_breaker_latches_for_its_cooldown_and_a_trip_during_it_extends_it() {
        let s = BreakerSettings::DEFAULT;
        let b = CommitBreaker::new();
        assert!(!b.latched(1_000));
        // Fast commits never trip it.
        assert_eq!(b.note(&s, 49, 1, Some(Strain::Wired), 1_000), None);
        assert!(!b.latched(1_000));
        let trip = b.note(&s, 50, 1, Some(Strain::Wired), 1_000).expect("50 ms trips");
        assert_eq!(trip, super::Trip { trips: 1, latched_now: true, until_ms: 3_000 });
        assert!(b.latched(1_000) && b.latched(2_999));
        // A slow commit while latched extends it, and is not logged again.
        let again = b.note(&s, 64, 1, Some(Strain::Free), 2_500).unwrap();
        assert_eq!((again.latched_now, again.until_ms), (false, 4_500));
        assert!(b.latched(4_499));
        assert!(!b.latched(4_500));
        // An earlier deadline never shortens it.
        b.note(&BreakerSettings { cooldown_ms: 100, ..s }, 70, 1, Some(Strain::Budget), 4_000);
        assert!(b.latched(4_400) && !b.latched(4_500));
        assert_eq!(b.trips(), 3);
        // Once over, a trip latches anew.
        assert!(b.note(&s, 608, 1, None, 10_000).unwrap().latched_now);
    }

    /// The slow residency commits of a run (`run-140f.log`, "Metal slow
    /// residency commit"): seconds since the first, changes, ms, and the
    /// residency `allocated_bytes` last logged before it, in MiB.
    type Commits = [(f64, u64, u64, u64)];

    /// Run 5cbaf4f5 (Wave 1D, clean host), 08:03:04.063 on: the 512-change
    /// loading batch, then the slow ones of its 3D scene.
    const WAVE1D_COMMITS: &Commits = &[(0.0, 512, 113, 6_833), (152.02, 1, 64, 19_119), (216.064, 1, 124, 19_471),
        (257.127, 3, 55, 20_814), (377.035, 11, 423, 21_769), (417.064, 1, 57, 21_765), (436.236, 1, 132, 21_767),
        (463.027, 1, 72, 21_147)];

    /// Run 2d0fabe1 (Wave 1E, dirty host), 09:50:20.896 on; the commit that
    /// never returned came at 09:52:44.38, 143.5 s in.
    const WAVE1E_COMMITS: &Commits = &[(0.0, 512, 65, 5_747), (0.139, 56, 138, 6_407), (53.108, 1, 64, 10_478),
        (65.496, 16, 72, 15_422), (68.787, 1, 63, 16_430), (82.594, 1, 608, 17_247)];
    const WAVE1E_WEDGE_S: f64 = 143.5;

    /// Replays `commits` on `start` moved as run 2d0fabe1 moved its host
    /// ([`replayed`]): for each, the strain and whether it trips the breaker.
    fn breaker_replay(start: &HostMemory, commits: &Commits) -> Vec<(Option<Strain>, bool)> {
        let (s, pin) = (BreakerSettings::DEFAULT, settings_at(start));
        let b = CommitBreaker::new();
        commits.iter().map(|&(at_s, changes, ms, own_mib)| {
            let strain = host_strain(Some((&replayed(start, own_mib * MIB), 0)), &pin);
            (strain, b.note(&s, ms, changes as usize, strain, (at_s * 1000.0) as u64 + 1).is_some())
        }).collect()
    }

    #[test]
    fn clean_host_loading_commits_do_not_trip_the_breaker() {
        // Wave 1D's slow commits, 55-423 ms, every one on the host the
        // brief gives its loading: 25% wired, over 60% free, normal
        // pressure, ours far under the envelope. None trips.
        let pin = settings_at(&wave1d_start());
        let green = HostMemory { wired: PHYSICAL / 4, free_percent: 62, gpu_allocated: 6_833 * MIB, ..wave1d_start() };
        let strain = host_strain(Some((&green, 0)), &pin);
        assert_eq!(strain, None, "{:?}", pin_budget(&green, u64::MAX, &pin));
        let (s, b) = (BreakerSettings::DEFAULT, CommitBreaker::new());
        for &(at_s, changes, ms, _) in WAVE1D_COMMITS {
            assert_eq!(b.note(&s, ms, changes as usize, strain, (at_s * 1000.0) as u64 + 1), None, "{changes} changes, {ms} ms");
        }
        assert_eq!(b.trips(), 0);
        // Replayed with what it pinned: the 512-change loading batch (113
        // ms at 6.7 GiB, 24% wired, 69% free) does not trip either.
        let replay = breaker_replay(&wave1d_start(), WAVE1D_COMMITS);
        assert_eq!(replay[0], (None, false));
        let loading = replayed(&wave1d_start(), 6_833 * MIB);
        assert!(loading.wired * 100 < loading.physical * 26 && loading.free_percent > 60, "{loading:?}");
    }

    #[test]
    fn clean_host_replay_only_trips_as_swap_grows() {
        let start = wave1d_start();
        for (&(_, _, ms, own_mib), (strain, tripped)) in WAVE1D_COMMITS.iter().zip(breaker_replay(&start, WAVE1D_COMMITS)) {
            if tripped {
                let h = replayed(&start, own_mib * MIB);
                assert!(strain.is_some() && h.swap_growth(start.swap_used) > 0, "{ms} ms at {own_mib} MiB");
            }
        }
    }

    #[test]
    fn the_wave1e_escalation_trips_the_breaker_well_before_the_wedge() {
        let replay = breaker_replay(&wave1e_start(), WAVE1E_COMMITS);
        // Loading batches do not trip. The 72 ms / 16-change batch on
        // the strained host is also fine, but its next single-change commit trips.
        assert_eq!(replay[..2], [(None, false), (None, false)]);
        assert_eq!(replay[2], (None, false));
        assert_eq!(replay[3], (Some(Strain::Wired), false));
        assert!(replay[4..].iter().all(|&(strain, tripped)| strain.is_some() && tripped), "{replay:?}");
        let first = WAVE1E_COMMITS[replay.iter().position(|&(_, t)| t).unwrap()];
        assert!(WAVE1E_WEDGE_S - first.0 >= 60.0, "first trip {} s in", first.0);
        // The 608 ms commit trips even on a host read as quiet.
        assert!(BreakerSettings::DEFAULT.trips(608, 1, None));
        // And the wedged host is strained on every count.
        let wedged = wave1e_wedged();
        assert_eq!(host_strain(Some((&wedged, 0)), &settings_at(&wave1e_start())), Some(Strain::Wired));
        assert_eq!(host_strain(Some((&wave1d_start(), HOST_STALE_MS + 1)), &PinSettings::DEFAULT), Some(Strain::Stale));
        assert_eq!(host_strain(None, &PinSettings::DEFAULT), None);
    }

    #[test]
    fn host_strain_counts_free_pressure_and_budget_alone() {
        let s = settings_at(&wave1d_start());
        assert_eq!(host_strain(Some((&wave1d_start(), 0)), &s), None);
        let h = HostMemory { free_percent: 19, ..wave1d_start() };
        assert_eq!(host_strain(Some((&h, 0)), &s), None);
        let swapping = HostMemory { swap_used: s.swap_baseline + 512 * MIB, ..h };
        assert_eq!(host_strain(Some((&swapping, 0)), &s), Some(Strain::Free));
        let h = HostMemory { free_percent: 20, ..wave1d_start() };
        assert_eq!(host_strain(Some((&h, 0)), &s), None);
        let h = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..wave1d_start() };
        assert_eq!(host_strain(Some((&h, 0)), &s), Some(Strain::Pressure));
        let h = HostMemory { wired: PHYSICAL * 2 / 5 + PAGE, ..wave1d_start() };
        assert_eq!(host_strain(Some((&h, 0)), &s), None);
        // Healthy 13 GiB own working set and ordinary OS wired memory.
        let h = HostMemory { gpu_allocated: 13 * GIB, wired: 18 * GIB + GIB / 2, free_percent: 30, ..wave1d_start() };
        assert_eq!(host_strain(Some((&h, 0)), &s), None);
        let small_swap = HostMemory { swap_used: h.swap_used + 4 * MIB, ..h };
        let strain = host_strain(Some((&small_swap, 0)), &s);
        assert_eq!(strain, None);
        assert!(!BreakerSettings::DEFAULT.trips(181, 2, strain));
        let h = HostMemory { swap_used: h.swap_used + GIB, ..h };
        assert_eq!(host_strain(Some((&h, 0)), &s), Some(Strain::Wired));
    }

    #[test]
    fn historical_swap_does_not_starve_a_healthy_host() {
        // 5.9 GB swapped out before the run started, swap files of 7 GiB:
        // history, not this run's pressure.
        for start in [wave1d_start(), wave1e_start()] {
            let history = HostMemory { swap_used: 5_900_000_000, swap_total: 7 * GIB, ..start };
            let none = HostMemory { swap_used: 0, ..start };
            assert_eq!(pin_budget(&history, CEILING, &settings_at(&history)), pin_budget(&none, CEILING, &settings_at(&none)));
        }
        // The working set bounds this healthy host with 2.33 GiB of
        // foreign GPU memory and a configured 90% wired ceiling.
        let healthy = HostMemory { free: 20 * GIB, inactive: 6 * GIB, purgeable: 0, wired: 3 * GIB, swap_used: 5_900_000_000,
            swap_total: 7 * GIB, ..wave1e_start() };
        let lax = PinSettings { wired_percent: 90, ..settings_at(&healthy) };
        let b = pin_budget(&healthy, CEILING, &lax);
        assert_eq!(b.limit, PinLimit::Gpu);
        assert_eq!(b.bytes, RECOMMENDED - healthy.foreign_gpu() - 4 * GIB);
        // Subtracting all of it, as before, starved it to 16.5 GiB.
        let starved = pin_budget(&healthy, CEILING, &PinSettings { swap_baseline: 0, ..lax });
        assert_eq!(starved, super::PinBudget { bytes: 26 * GIB - 5_900_000_000 - 4 * GIB, limit: PinLimit::Ram });
        // Under 1 GiB of swap free with nothing grown: no stop.
        let tight = HostMemory { swap_used: 6 * GIB + GIB / 2, swap_total: 7 * GIB, ..wave1d_start() };
        assert_ne!(pin_budget(&tight, CEILING, &settings_at(&tight)).limit, PinLimit::Swap);
    }

    #[test]
    fn swap_growth_tightens_the_budget_and_free_swap_running_out_stops_it() {
        // Wave 1E in `?E`: 2.29 GB swapped at the wedge, on to 5.9 GB.
        let s = PinSettings { swap_baseline: 2_290_000_000, wired_percent: 90, min_free_percent: 0, ..PinSettings::DEFAULT };
        let at = |swap_used: u64, swap_total: u64| {
            let h = HostMemory { wired: 0, free_percent: 80, swap_used, swap_total, gpu_allocated: 2 * GIB, ..wave1d_start() };
            pin_budget(&h, CEILING, &s)
        };
        let before = at(2_290_000_000, 8 * GIB);
        let grown = at(5_900_000_000, 8 * GIB);
        assert_eq!((before.limit, grown.limit), (PinLimit::Ceiling, PinLimit::Ram));
        assert_eq!(grown.bytes, 2 * GIB + wave1d_start().available().unwrap() - (5_900_000_000 - 2_290_000_000) - s.ram_reserve);
        // Under 1 GiB of swap left while it grows: what we hold, no more.
        assert_eq!(at(5_900_000_000, 6 * GIB), super::PinBudget { bytes: 2 * GIB, limit: PinLimit::Swap });
        // The 1E replay, its start's 702 MiB of swap as the baseline, still
        // stops at least 1 GiB short of the wedge.
        let (own, _) = first_refusal(&wave1e_start()).unwrap();
        assert!(own <= WEDGE - GIB, "{} MiB", own >> 20);
        // At the wedge, 1.55 GiB of growth and 781 MiB of swap left: not
        // yet the stop (the wired limit refused growth long before). In
        // `?E`, swap on to 5.9 GB in 6 GiB of files, 5.2 GiB grown since the
        // start: nothing more is pinned, however much RAM reads as free.
        let wedged = wave1e_wedged();
        let s = PinSettings { wired_percent: 90, min_free_percent: 0, ..settings_at(&wave1e_start()) };
        assert!(wedged.swap_free().unwrap() < super::SWAP_FREE_FLOOR);
        assert!(wedged.swap_growth(s.swap_baseline) < PinSettings::SWAP_GROWTH_SLACK);
        assert!(matches!(pin_budget(&wedged, CEILING, &settings_at(&wave1e_start())).limit, PinLimit::Wired | PinLimit::Ram));
        let stuck = HostMemory { free: 40 * GIB, wired: 0, swap_used: 5_900_000_000, swap_total: 6 * GIB, ..wedged };
        assert_eq!(pin_budget(&stuck, CEILING, &s), super::PinBudget { bytes: WEDGE, limit: PinLimit::Swap });
    }

    #[test]
    fn the_gpu_reserve_scales_down_on_small_macs() {
        let s = PinSettings::DEFAULT;
        // 8 and 16 GiB Macs (working sets of 5.3 and 10.7 GiB): a sixth.
        assert_eq!(s.gpu_reserve_for(5_461 * MIB), 5_461 * MIB / 6);
        assert_eq!(s.gpu_reserve_for(10_922 * MIB), 10_922 * MIB / 6);
        assert_eq!(s.gpu_reserve_for(RECOMMENDED), 4 * GIB);
        assert_eq!(s.gpu_reserve_for(96 * GIB), 4 * GIB);
        let small = HostMemory { valid: HostMemory::DEVICE, gpu_recommended: 5_461 * MIB, ..HostMemory::default() };
        let b = pin_budget(&small, u64::MAX, &s);
        assert_eq!(b, super::PinBudget { bytes: 5_461 * MIB - 5_461 * MIB / 6, limit: PinLimit::Gpu });
    }

    #[test]
    fn free_count_already_counts_speculative_pages() {
        // vm_stat prints free less speculative; free_count has them.
        let h = wave1e_start();
        assert_eq!(h.free, (765_463 + 39_708) * PAGE);
        assert_eq!(h.available(), Some((765_463 + 39_708 + 441_300 + 3_753) * PAGE));
    }
}
