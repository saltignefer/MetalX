//! `VICTORY_METAL_HOST_PRESSURE_RELIEF` (`0` or unset: off, `1`: on; any
//! other value warns and is off): under host memory pressure, the two
//! caches that hold memory no live texture needs let it go.
//!
//! On a host with 32 GiB or more the envelope is `EmergencyOnly`
//! (`victory_metal::retire::MemoryPolicy`), so neither the reuse cache of
//! retired textures (`metal_retire`, up to 768 MiB and 1024 entries) nor the textures
//! `VICTORY_METAL_REMAP_KEEP` keeps waiting for their check (up to 512 MiB)
//! lets go before the GPU budget does, while swap grows and the compressor
//! squeezes the title's memory.
//!
//! At each frame end, at most every [`PERIOD_MS`], [`Relief::step`] reads the
//! host watch's snapshot (`victory_metal::host::snapshot`, no new query). Any
//! of these starts relief:
//! - the kernel pressure level at warn or past it (`pressure_level >= 2`);
//! - swap grown [`SWAP_GROWTH`] past its baseline: the first swap read, then
//!   the swap at each swap trigger, and it follows swap down. macOS keeps swap
//!   used, so a level on the total growth would hold for the rest of the run;
//!   as an edge, each further [`SWAP_GROWTH`] is one start;
//! - available RAM (free, inactive, purgeable) under [`AVAILABLE_FLOOR`].
//!
//! Relief holds its own flag ([`holds`]), apart from the GPU budget's reuse
//! pressure (`metal_retire::set_reuse_pressure`). Only the paths that let go
//! of the two caches read it, ORed with the budget's ([`with_hold`]):
//! - `pool_completed`, `take_reused` and `pending` (`metal_retire`): the next
//!   retirement boundary drains the reuse cache, completed textures go
//!   straight to release instead of into it, and none is reused;
//! - `expire_kept` (`metal_texture`): the next submission boundary evicts every
//!   kept texture still waiting for its check, and it retires behind the GPU
//!   fence like any remapped texture.
//!
//! The budget's other readers do not see it: admission's reclaim
//! (`reuse_eviction_pending`), spare heap refill (`admit_spare_heap`) and
//! keeping an empty heap warm (`release_ref`). Both caches hold only retired
//! textures the GPU has completed, or kept ones that leave through the remap
//! retirement: no live texture, nothing work in flight names. Relief ends
//! after [`CALM_MS`] of readings with no trigger. The GPU budget and the
//! envelope are not touched.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

// `victory-metal` is a Windows (and test) dependency: the decisions that read it are too.
#[cfg(any(windows, test))]
use victory_metal::retire::HostMemory;

/// The shortest time between two readings (the host watch reads every 250 ms).
pub(crate) const PERIOD_MS: u64 = 250;
/// Readings with no trigger for this long end relief.
pub(crate) const CALM_MS: u64 = 5_000;
/// A snapshot older than this is no reading: no trigger.
pub(crate) const STALE_MS: u64 = 2_000;
/// Swap growth that starts relief (the envelope's `SWAP_PRESSURE_GROWTH`).
pub(crate) const SWAP_GROWTH: u64 = 512 << 20;
/// Available RAM under this starts relief.
pub(crate) const AVAILABLE_FLOOR: u64 = 2 << 30;
/// On this long with no reading at all: one warning (the host is not
/// watched: `VICTORY_METAL_PIN_BUDGET=0` or a bridge without `VM_HostMemory`).
pub(crate) const NO_READING_MS: u64 = 10_000;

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

/// What starts relief, as read from one snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Triggers {
    pub(crate) warn: bool,
    pub(crate) swap: bool,
    pub(crate) available: bool,
}

impl Triggers {
    const WARN: u8 = 1;
    const SWAP: u8 = 2;
    const AVAILABLE: u8 = 4;

    pub(crate) fn any(self) -> bool {
        self.warn || self.swap || self.available
    }

    fn union(self, other: Self) -> Self {
        Self { warn: self.warn || other.warn, swap: self.swap || other.swap, available: self.available || other.available }
    }

    /// One bit each; never 0 for a set that has one.
    fn bits(self) -> u8 {
        (u8::from(self.warn) * Self::WARN) | (u8::from(self.swap) * Self::SWAP) | (u8::from(self.available) * Self::AVAILABLE)
    }

    fn names(self) -> String {
        let names: Vec<&str> = [(self.warn, "warn"), (self.swap, "swap"), (self.available, "available")]
            .into_iter().filter_map(|(on, name)| on.then_some(name)).collect();
        if names.is_empty() { "-".to_owned() } else { names.join(",") }
    }
}

/// The triggers `host` shows, swap measured from `swap_baseline`.
#[cfg(any(windows, test))]
pub(crate) fn triggers(host: &HostMemory, swap_baseline: u64) -> Triggers {
    Triggers {
        warn: host.valid & HostMemory::LEVEL != 0 && host.pressure_level >= HostMemory::PRESSURE_WARN,
        swap: host.swap_growth(swap_baseline) >= SWAP_GROWTH,
        available: host.available().is_some_and(|available| available < AVAILABLE_FLOOR),
    }
}

/// What the caches let go of under relief.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// The reuse cache of retired textures, drained.
    Reuse = 0,
    /// Kept textures waiting for their check, evicted.
    RemapKeep = 1,
}

/// What relief does now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hold {
    /// Hold the reuse pressure, for these triggers (every one seen since relief began).
    On(Triggers),
    /// Let it go.
    Off,
}

/// A change of relief, for its `[vm-host-relief]` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Transition {
    pub(crate) on: bool,
    pub(crate) triggers: Triggers,
    pub(crate) level: u64,
    pub(crate) swap_growth: u64,
    pub(crate) available: Option<u64>,
    /// Off: how long relief held, and the bytes freed meanwhile by source.
    pub(crate) held_ms: u64,
    pub(crate) freed: [u64; 2],
}

impl Transition {
    pub(crate) fn line(&self) -> String {
        let available = self.available.map_or_else(|| "-".to_owned(), |bytes| (bytes >> 20).to_string());
        let mut line = format!("[vm-host-relief] on={} triggers={} level={} swap_growth_mib={} available_mib={available}",
            u8::from(self.on), self.triggers.names(), self.level, self.swap_growth >> 20);
        if !self.on {
            line.push_str(&format!(" held_ms={} reuse_released_mib={} remap_evicted_mib={}", self.held_ms,
                self.freed[Source::Reuse as usize] >> 20, self.freed[Source::RemapKeep as usize] >> 20));
        }
        line
    }
}

/// One step's plan. The caller takes each field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) hold: Option<Hold>,
    pub(crate) transition: Option<Transition>,
    /// On for [`NO_READING_MS`] without one reading: warn, once.
    pub(crate) no_reading: bool,
}

struct Held {
    since_ms: u64,
    calm_since_ms: Option<u64>,
    triggers: Triggers,
    freed_at_start: [u64; 2],
}

/// The relief state: when to read next, the swap baseline, and the
/// episode under way.
#[derive(Default)]
pub(crate) struct Relief {
    next_ms: u64,
    swap_baseline: Option<u64>,
    held: Option<Held>,
    /// The first step, whether any reading came, and whether that was warned of.
    first_ms: Option<u64>,
    read: bool,
    warned: bool,
}

/// The state for `mode`: none when off, so nothing ever holds.
pub(crate) fn relief_for(mode: Mode) -> Option<Relief> {
    (mode == Mode::On).then(Relief::default)
}

#[cfg(any(windows, test))]
impl Relief {
    /// At a frame end at `now_ms`, with the host watch's newest `reading`
    /// and its age, and the bytes freed so far by source ([`freed_totals`]).
    pub(crate) fn step(&mut self, now_ms: u64, reading: Option<(HostMemory, u64)>, freed: [u64; 2]) -> Plan {
        if now_ms < self.next_ms {
            return Plan::default();
        }
        self.next_ms = now_ms.saturating_add(PERIOD_MS);
        let host = reading.filter(|&(_, age)| age <= STALE_MS).map(|(host, _)| host);
        let first_ms = *self.first_ms.get_or_insert(now_ms);
        self.read |= host.is_some();
        let no_reading = !self.read && !self.warned && now_ms.saturating_sub(first_ms) >= NO_READING_MS;
        self.warned |= no_reading;
        // The baseline: the first swap read, never above the swap now.
        let swap = host.filter(|host| host.valid & HostMemory::SWAP != 0).map(|host| host.swap_used);
        if let Some(swap) = swap {
            self.swap_baseline = Some(self.swap_baseline.map_or(swap, |baseline| baseline.min(swap)));
        }
        let baseline = self.swap_baseline.unwrap_or(0);
        let now = host.map(|host| triggers(&host, baseline)).unwrap_or_default();
        // An edge: the next swap start needs as much growth again.
        if now.swap && let Some(swap) = swap {
            self.swap_baseline = Some(swap);
        }
        let transition = |on, triggers, held_ms, freed| {
            let host = host.unwrap_or_default();
            Transition { on, triggers, level: host.pressure_level, swap_growth: host.swap_growth(baseline), available: host.available(),
                held_ms, freed }
        };
        let plan = match &mut self.held {
            None if now.any() => {
                self.held = Some(Held { since_ms: now_ms, calm_since_ms: None, triggers: now, freed_at_start: freed });
                Plan { hold: Some(Hold::On(now)), transition: Some(transition(true, now, 0, [0; 2])), no_reading: false }
            }
            None => Plan::default(),
            Some(held) if now.any() => {
                held.calm_since_ms = None;
                held.triggers = held.triggers.union(now);
                Plan { hold: Some(Hold::On(held.triggers)), transition: None, no_reading: false }
            }
            Some(held) => {
                let calm_since = *held.calm_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(calm_since) < CALM_MS {
                    Plan { hold: Some(Hold::On(held.triggers)), transition: None, no_reading: false }
                } else {
                    let since: [u64; 2] = std::array::from_fn(|i| freed[i].saturating_sub(held.freed_at_start[i]));
                    let (held_ms, triggers) = (now_ms.saturating_sub(held.since_ms), held.triggers);
                    self.held = None;
                    Plan { hold: Some(Hold::Off), transition: Some(transition(false, triggers, held_ms, since)), no_reading: false }
                }
            }
        };
        Plan { no_reading, ..plan }
    }
}

/// The triggers of the relief under way ([`Triggers::bits`]); 0: none.
static HOLD: AtomicU8 = AtomicU8::new(0);
/// Bytes freed under relief: by source, then by trigger (warn, swap, available).
static FREED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Takes a step's hold into `hold` ([`HOLD`] at the frame end): the
/// episode's trigger bits, or 0 to let go.
pub(crate) fn apply(hold: &AtomicU8, plan: Option<Hold>) {
    match plan {
        Some(Hold::On(triggers)) => hold.store(triggers.bits(), Ordering::Release),
        Some(Hold::Off) => hold.store(0, Ordering::Release),
        None => {}
    }
}

/// Whether relief holds now.
pub(crate) fn holds() -> bool {
    holds_at(&HOLD)
}

fn holds_at(hold: &AtomicU8) -> bool {
    hold.load(Ordering::Acquire) != 0
}

/// For the paths that let go of the two caches only: the GPU budget's reuse
/// pressure `budget`, held on under relief.
pub(crate) fn with_hold(budget: bool) -> bool {
    budget || holds()
}

/// `source` let go of `bytes()` bytes: counted only under relief (`bytes`
/// is not called otherwise), for that source and every trigger of the episode.
pub(crate) fn note_freed(source: Source, bytes: impl FnOnce() -> u64) {
    let bits = HOLD.load(Ordering::Acquire);
    if bits != 0 {
        tally(&FREED, bits, source, bytes());
    }
}

fn tally(freed: &[AtomicU64; 5], bits: u8, source: Source, bytes: u64) {
    if bits == 0 || bytes == 0 {
        return;
    }
    freed[source as usize].fetch_add(bytes, Ordering::Relaxed);
    for (i, bit) in [Triggers::WARN, Triggers::SWAP, Triggers::AVAILABLE].into_iter().enumerate() {
        if bits & bit != 0 {
            freed[2 + i].fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

/// Bytes freed under relief so far, by source.
pub(crate) fn freed_totals() -> [u64; 2] {
    [FREED[0].load(Ordering::Relaxed), FREED[1].load(Ordering::Relaxed)]
}

/// The lever line's MiB counts: by source, then by trigger.
pub(crate) fn freed_mib() -> [u64; 5] {
    std::array::from_fn(|i| FREED[i].load(Ordering::Relaxed) >> 20)
}

/// The entries counts of a start of relief: every start, then by trigger.
fn entries(triggers: Triggers) -> [(super::metal_lever_telemetry::Count, u64); 4] {
    use super::metal_lever_telemetry::Count;
    [(Count::HrEntries, 1), (Count::HrEntriesWarn, u64::from(triggers.warn)), (Count::HrEntriesSwap, u64::from(triggers.swap)),
        (Count::HrEntriesAvailable, u64::from(triggers.available))]
}

/// The state, made at the first frame end: none when off.
#[cfg(windows)]
fn relief() -> Option<&'static std::sync::Mutex<Relief>> {
    static RELIEF: std::sync::OnceLock<Option<std::sync::Mutex<Relief>>> = std::sync::OnceLock::new();
    RELIEF.get_or_init(|| {
        let value = victory_flags::flag_var!("VICTORY_METAL_HOST_PRESSURE_RELIEF");
        let mode = mode_of(value.as_deref(), |value| tracing::warn!(value,
            "VICTORY_METAL_HOST_PRESSURE_RELIEF is not 0 or 1: off"));
        let relief = relief_for(mode)?;
        super::metal_lever_telemetry::activate(super::metal_lever_telemetry::Lever::HostPressureRelief);
        tracing::info!(period_ms = PERIOD_MS, calm_ms = CALM_MS, swap_growth_mib = SWAP_GROWTH >> 20,
            available_floor_mib = AVAILABLE_FLOOR >> 20,
            "Metal: host pressure relief on (VICTORY_METAL_HOST_PRESSURE_RELIEF): reuse cache and REMAP_KEEP let go under host pressure");
        Some(std::sync::Mutex::new(relief))
    }).as_ref()
}

/// At every frame end (`queue::present`): off, one load.
#[cfg(windows)]
pub(crate) fn frame_end() {
    let Some(relief) = relief() else { return };
    let reading = victory_metal::host::snapshot();
    let now = victory_metal::retire::now_ms();
    // Taken and applied under the lock: two frame ends never store out of order.
    let mut relief = relief.lock().unwrap_or_else(|e| e.into_inner());
    let Plan { hold, transition, no_reading } = relief.step(now, reading, freed_totals());
    apply(&HOLD, hold);
    drop(relief);
    if no_reading {
        tracing::warn!(after_ms = NO_READING_MS,
            "VICTORY_METAL_HOST_PRESSURE_RELIEF is on but the host is not watched (VICTORY_METAL_PIN_BUDGET=0 or no VM_HostMemory): it never acts");
    }
    if let Some(transition) = transition {
        if transition.on {
            for (count, n) in entries(transition.triggers) {
                super::metal_lever_telemetry::add(count, n);
            }
        }
        tracing::info!("{}", transition.line());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// A quiet 36 GiB host: level normal, 8 GiB available, 1 GiB swapped before the run.
    fn quiet() -> HostMemory {
        HostMemory {
            valid: HostMemory::VM | HostMemory::PHYSICAL | HostMemory::SWAP | HostMemory::LEVEL,
            physical: 36 * GIB,
            free: 4 * GIB,
            inactive: 3 * GIB,
            purgeable: GIB,
            swap_total: 2 * GIB,
            swap_used: GIB,
            pressure_level: 1,
            ..HostMemory::default()
        }
    }

    fn fresh(host: HostMemory) -> Option<(HostMemory, u64)> {
        Some((host, 0))
    }

    #[test]
    fn values() {
        assert_eq!(parse(None), Some(Mode::Off));
        assert_eq!(parse(Some("0")), Some(Mode::Off));
        assert_eq!(parse(Some("")), Some(Mode::Off));
        assert_eq!(parse(Some(" 1 ")), Some(Mode::On));
        for unknown in ["on", "2", "true", "shadow"] {
            assert_eq!(parse(Some(unknown)), None, "{unknown}");
        }
    }

    #[test]
    fn an_unknown_value_warns_and_is_off() {
        let mut warned = Vec::new();
        assert_eq!(mode_of(Some("yes"), |v| warned.push(v.to_owned())), Mode::Off);
        assert_eq!(warned, ["yes"]);
        assert_eq!(mode_of(Some("1"), |v| warned.push(v.to_owned())), Mode::On);
        assert_eq!(mode_of(None, |v| warned.push(v.to_owned())), Mode::Off);
        assert_eq!(warned.len(), 1, "known values never warn");
    }

    #[test]
    fn off_makes_no_state_so_nothing_holds() {
        assert!(relief_for(Mode::Off).is_none());
        assert!(relief_for(Mode::On).is_some());
        // With no relief nothing sets the hold: the flag is the GPU budget's alone.
        let freed: [AtomicU64; 5] = Default::default();
        tally(&freed, 0, Source::Reuse, 64 * MIB);
        tally(&freed, 0, Source::RemapKeep, 64 * MIB);
        assert!(freed.iter().all(|f| f.load(Ordering::Relaxed) == 0), "nothing counted without relief");
        // No step, no plan: the hold stays empty.
        let hold = AtomicU8::new(0);
        apply(&hold, None);
        assert!(!holds_at(&hold));
    }

    /// A step's hold lands in the flag: the episode's bits, kept by a step
    /// with nothing to say, cleared by `Off`.
    #[test]
    fn a_plan_is_applied_to_the_hold() {
        let hold = AtomicU8::new(0);
        let both = Triggers { warn: true, swap: true, ..Triggers::default() };
        apply(&hold, Some(Hold::On(both)));
        assert_eq!(hold.load(Ordering::Relaxed), both.bits());
        assert!(holds_at(&hold));
        apply(&hold, None);
        assert!(holds_at(&hold), "a step with nothing to say keeps it");
        apply(&hold, Some(Hold::On(Triggers { available: true, ..Triggers::default() })));
        assert_eq!(hold.load(Ordering::Relaxed), Triggers::AVAILABLE);
        apply(&hold, Some(Hold::Off));
        assert!(!holds_at(&hold));
    }

    /// The process-wide hold, the only test that sets it: the readers the
    /// cache paths use see it, frees count only under it, and without it the
    /// bytes are never even summed.
    #[test]
    fn the_process_hold_drives_the_cache_readers_and_the_counts() {
        assert!(!holds() && !with_hold(false) && with_hold(true), "no hold: the budget's flag as is");
        note_freed(Source::Reuse, || panic!("summed without relief"));
        let before = freed_totals();
        apply(&HOLD, Some(Hold::On(Triggers { swap: true, ..Triggers::default() })));
        assert!(holds() && with_hold(false));
        note_freed(Source::RemapKeep, || 3 * MIB);
        note_freed(Source::Reuse, || 5 * MIB);
        let after = freed_totals();
        apply(&HOLD, Some(Hold::Off));
        assert_eq!([after[0] - before[0], after[1] - before[1]], [5 * MIB, 3 * MIB]);
        assert!(!holds() && !with_hold(false), "let go: the budget's flag again");
        note_freed(Source::Reuse, || panic!("summed after relief"));
    }

    #[test]
    fn warn_needs_the_level_read_and_at_least_warn() {
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        assert_eq!(triggers(&warn, GIB), Triggers { warn: true, ..Triggers::default() });
        let critical = HostMemory { pressure_level: HostMemory::PRESSURE_CRITICAL, ..quiet() };
        assert!(triggers(&critical, GIB).warn);
        assert!(!triggers(&quiet(), GIB).any(), "normal level, nothing else");
        let unread = HostMemory { valid: warn.valid & !HostMemory::LEVEL, ..warn };
        assert!(!triggers(&unread, GIB).warn, "a level that was not read is no warning");
    }

    #[test]
    fn swap_growth_counts_from_the_baseline() {
        let at = |grown| HostMemory { swap_used: GIB + grown, ..quiet() };
        assert!(!triggers(&at(SWAP_GROWTH - 1), GIB).swap);
        assert_eq!(triggers(&at(SWAP_GROWTH), GIB), Triggers { swap: true, ..Triggers::default() });
        assert!(!triggers(&at(0), 0).available);
        assert!(triggers(&at(0), 0).swap, "1 GiB used against a 0 baseline is growth");
        let unread = HostMemory { valid: quiet().valid & !HostMemory::SWAP, ..at(4 * GIB) };
        assert!(!triggers(&unread, GIB).swap);
    }

    #[test]
    fn available_under_the_floor() {
        // free 1 GiB + inactive 512 MiB + purgeable 511 MiB = 2 GiB - 1 MiB.
        let low = HostMemory { free: GIB, inactive: 512 * MIB, purgeable: 511 * MIB, ..quiet() };
        assert_eq!(triggers(&low, GIB), Triggers { available: true, ..Triggers::default() });
        let at_floor = HostMemory { purgeable: 512 * MIB, ..low };
        assert!(!triggers(&at_floor, GIB).available, "exactly the floor is enough");
        let unread = HostMemory { valid: low.valid & !HostMemory::VM, ..low };
        assert!(!triggers(&unread, GIB).available, "unread vm counters are no shortage");
    }

    #[test]
    fn the_first_swap_read_is_the_baseline() {
        let mut relief = Relief::default();
        // A host already 3 GiB into swap: history, not this run's growth.
        let swapped = HostMemory { swap_used: 3 * GIB, ..quiet() };
        assert_eq!(relief.step(0, fresh(swapped), [0; 2]), Plan::default());
        let grown = HostMemory { swap_used: 3 * GIB + SWAP_GROWTH, ..quiet() };
        let plan = relief.step(PERIOD_MS, fresh(grown), [0; 2]);
        assert_eq!(plan.hold, Some(Hold::On(Triggers { swap: true, ..Triggers::default() })));
        assert_eq!(plan.transition.unwrap().swap_growth, SWAP_GROWTH);
    }

    /// Run the readings `host(now)` every period from `from` to `to`: (starts, ends, held at the end).
    fn run(relief: &mut Relief, from: u64, to: u64, host: impl Fn(u64) -> HostMemory) -> (u32, u32, bool) {
        let (mut starts, mut ends, mut held) = (0, 0, false);
        let mut now = from;
        while now <= to {
            let plan = relief.step(now, fresh(host(now)), [0; 2]);
            match plan.hold {
                Some(Hold::On(_)) => held = true,
                Some(Hold::Off) => held = false,
                None => {}
            }
            if let Some(t) = plan.transition { if t.on { starts += 1 } else { ends += 1 } }
            now += PERIOD_MS;
        }
        (starts, ends, held)
    }

    /// macOS keeps swap used: grown once and flat for 30 minutes is one
    /// episode that ends, not relief for the rest of the run.
    #[test]
    fn swap_grown_once_then_flat_is_one_episode() {
        let mut relief = Relief::default();
        let grown = HostMemory { swap_used: GIB + SWAP_GROWTH + 88 * MIB, ..quiet() };
        assert_eq!(relief.step(0, fresh(quiet()), [0; 2]), Plan::default());
        assert_eq!(run(&mut relief, PERIOD_MS, 30 * 60 * 1000, |_| grown), (1, 1, false));
        // Each further SWAP_GROWTH is one more start, from the swap at the last one.
        let more = HostMemory { swap_used: grown.swap_used + SWAP_GROWTH, ..quiet() };
        let almost = HostMemory { swap_used: grown.swap_used + SWAP_GROWTH - 1, ..quiet() };
        assert_eq!(run(&mut relief, 31 * 60 * 1000, 32 * 60 * 1000, |_| almost), (0, 0, false));
        assert_eq!(run(&mut relief, 33 * 60 * 1000, 34 * 60 * 1000, |_| more), (1, 1, false));
    }

    /// A swap trigger inside an episode another trigger holds is used up too:
    /// swap grown under a warning and flat after it is an episode that ends.
    #[test]
    fn a_swap_trigger_inside_an_episode_is_used_up() {
        let mut relief = Relief::default();
        assert_eq!(relief.step(0, fresh(quiet()), [0; 2]), Plan::default());
        let grown = HostMemory { swap_used: GIB + SWAP_GROWTH + 88 * MIB, ..quiet() };
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        assert!(relief.step(PERIOD_MS, fresh(warn), [0; 2]).transition.is_some_and(|t| t.on));
        let both = Some(Hold::On(Triggers { warn: true, swap: true, ..Triggers::default() }));
        assert_eq!(relief.step(2 * PERIOD_MS, fresh(HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..grown }), [0; 2]).hold, both);
        // The warning is over and swap stays where it grew to: no start, one end.
        assert_eq!(run(&mut relief, 3 * PERIOD_MS, 60_000, |_| grown), (0, 1, false));
    }

    /// Resy: swap growing slowly, 50 MiB per reading. Read every period, the
    /// edges come every 11 readings, inside the calm: one episode for the whole
    /// minute of growth, ended 5 s after it stops. Read once a minute, each
    /// edge is an episode of its own that ends.
    #[test]
    fn slow_swap_growth_gives_a_fixed_number_of_episodes() {
        let at = |readings: u64| HostMemory { swap_used: GIB + readings.min(240) * 50 * MIB, ..quiet() };
        let mut relief = Relief::default();
        assert_eq!(run(&mut relief, 0, 60_000 + 10_000, |now| at(now / PERIOD_MS)), (1, 1, false));
        let mut relief = Relief::default();
        let (mut starts, mut ends) = (0, 0);
        for minute in 0..=60u64 {
            for now in (minute * 60_000..minute * 60_000 + 10_000).step_by(PERIOD_MS as usize) {
                let plan = relief.step(now, fresh(at(minute.min(60))), [0; 2]);
                if let Some(t) = plan.transition { if t.on { starts += 1 } else { ends += 1 } }
            }
        }
        assert_eq!((starts, ends), (5, 5));
    }

    /// The baseline follows swap down, so growth after a fall counts from the low.
    #[test]
    fn the_swap_baseline_follows_swap_down() {
        let mut relief = Relief::default();
        relief.step(0, fresh(HostMemory { swap_used: 3 * GIB, ..quiet() }), [0; 2]);
        relief.step(PERIOD_MS, fresh(HostMemory { swap_used: GIB, ..quiet() }), [0; 2]);
        let plan = relief.step(2 * PERIOD_MS, fresh(HostMemory { swap_used: GIB + SWAP_GROWTH, ..quiet() }), [0; 2]);
        assert_eq!(plan.hold, Some(Hold::On(Triggers { swap: true, ..Triggers::default() })));
    }

    /// Swap not read at first: the baseline is the first swap read, not the unread 0.
    #[test]
    fn unread_swap_sets_no_baseline() {
        let mut relief = Relief::default();
        let unread = HostMemory { valid: quiet().valid & !HostMemory::SWAP, swap_used: 0, ..quiet() };
        assert_eq!(relief.step(0, fresh(unread), [0; 2]), Plan::default());
        let read = HostMemory { swap_used: 5 * GIB, ..quiet() };
        assert_eq!(relief.step(PERIOD_MS, fresh(read), [0; 2]), Plan::default(), "5 GiB of history, no growth");
        let stale_first = &mut Relief::default();
        stale_first.step(0, Some((HostMemory { swap_used: 0, ..quiet() }, STALE_MS + 1)), [0; 2]);
        assert_eq!(stale_first.step(PERIOD_MS, fresh(read), [0; 2]), Plan::default(), "a stale reading sets no baseline");
    }

    /// On with no reading at all for NO_READING_MS: one warning, never again.
    #[test]
    fn no_reading_warns_once() {
        let mut relief = Relief::default();
        let mut warnings = Vec::new();
        let mut now = 1_000;
        while now <= 1_000 + 3 * NO_READING_MS {
            if relief.step(now, None, [0; 2]).no_reading { warnings.push(now); }
            now += PERIOD_MS;
        }
        assert_eq!(warnings, [1_000 + NO_READING_MS]);
        let mut watched = Relief::default();
        watched.step(0, fresh(quiet()), [0; 2]);
        let mut now = PERIOD_MS;
        while now <= 3 * NO_READING_MS {
            assert!(!watched.step(now, None, [0; 2]).no_reading, "a watch that read once is not warned of");
            now += PERIOD_MS;
        }
    }

    /// CODING_STANDARDS (runtime pressure thresholds): victory-metal's recorded
    /// clean host (run 5cbaf4f5 preflight, `wave1d_start`) moved as run
    /// 2d0fabe1 moved from its start to its wedge, in proportion to the bytes
    /// pinned, read every period as the title pins 64 MiB more.
    #[test]
    fn the_recorded_clean_host_starts_relief_only_late_and_each_episode_ends() {
        const PAGE: u64 = 16_384;
        const PHYSICAL: u64 = 38_654_705_664;
        const WEDGE: u64 = 20_366_671_872;
        let host = |free: u64, inactive: u64, speculative: u64, purgeable: u64, swap_total: f64, swap_used: f64, free_percent: u64| HostMemory {
            valid: HostMemory::VM | HostMemory::PHYSICAL | HostMemory::SWAP | HostMemory::LEVEL,
            physical: PHYSICAL, free: (free + speculative) * PAGE, inactive: inactive * PAGE, speculative: speculative * PAGE,
            purgeable: purgeable * PAGE, swap_total: (swap_total * MIB as f64) as u64, swap_used: (swap_used * MIB as f64) as u64,
            free_percent, pressure_level: 1, ..HostMemory::default()
        };
        // 2d0fabe1 from its start to its wedge, and the clean host (wave1d_start).
        let from = host(765_463, 441_300, 39_708, 3_753, 2048.0, 702.12, 74);
        let to = host(5_818, 253_943, 34_398, 14_213, 3072.0, 2290.88, 25);
        let clean = host(704_689, 626_791, 20_995, 7_493, 2048.0, 775.75, 86);
        let lerp = |a: u64, b: u64, t: f64| (a as f64 + (b as f64 - a as f64) * t).max(0.0) as u64;
        let replayed = |own: u64| {
            let t = own.min(WEDGE) as f64 / WEDGE as f64;
            let shift = |s: u64, a: u64, b: u64| if b >= a { lerp(s, s + (b - a), t) } else { lerp(s, s.saturating_sub(a - b), t) };
            HostMemory { free: shift(clean.free, from.free, to.free), inactive: shift(clean.inactive, from.inactive, to.inactive),
                purgeable: shift(clean.purgeable, from.purgeable, to.purgeable), swap_used: shift(clean.swap_used, from.swap_used, to.swap_used),
                ..clean }
        };
        let mut relief = Relief::default();
        let (mut starts, mut first_start, mut available) = (Vec::new(), None, false);
        let steps = WEDGE / (64 * MIB);
        for step in 0..=steps + 40 {
            let own = step * 64 * MIB;
            let plan = relief.step(step * PERIOD_MS, fresh(replayed(own)), [0; 2]);
            if let Some(t) = plan.transition.filter(|t| t.on) {
                first_start.get_or_insert(own >> 20);
                available |= t.triggers.available;
                starts.push(own >> 20);
            }
        }
        // A healthy host gives no relief for the first 6 GiB pinned; then each
        // 512 MiB of the 1.55 GiB swap growth to the wedge is one short episode.
        assert!(first_start.is_some_and(|mib| (6_000..6_500).contains(&mib)), "{starts:?}");
        assert!(!available, "available RAM never drops under 2 GiB on this host");
        assert_eq!(starts.len(), 3, "{starts:?}");
        assert!(!relief.held.is_some(), "at the wedge, swap flat for 10 s: ended");
    }

    #[test]
    fn each_trigger_starts_relief_and_holds_with_its_name() {
        for (host, name) in [
            (HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() }, "warn"),
            (HostMemory { swap_used: GIB + SWAP_GROWTH, ..quiet() }, "swap"),
            (HostMemory { free: GIB, inactive: 0, purgeable: 0, ..quiet() }, "available"),
        ] {
            let mut relief = Relief::default();
            assert_eq!(relief.step(0, fresh(quiet()), [0; 2]), Plan::default(), "{name}: quiet first");
            let plan = relief.step(PERIOD_MS, fresh(host), [0; 2]);
            let Some(Hold::On(triggers)) = plan.hold else { panic!("{name}: no hold") };
            assert_eq!(triggers.names(), name);
            let transition = plan.transition.expect("a start line");
            assert!(transition.on && transition.line().starts_with(&format!("[vm-host-relief] on=1 triggers={name} ")),
                "{}", transition.line());
        }
    }

    #[test]
    fn readings_come_at_most_every_period() {
        let mut relief = Relief::default();
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        assert!(relief.step(1_000, fresh(quiet()), [0; 2]).hold.is_none());
        for now in [1_001, 1_100, 1_000 + PERIOD_MS - 1] {
            assert_eq!(relief.step(now, fresh(warn), [0; 2]), Plan::default(), "{now}: inside the period, not read");
        }
        assert!(relief.step(1_000 + PERIOD_MS, fresh(warn), [0; 2]).hold.is_some());
    }

    #[test]
    fn relief_ends_only_after_calm_ms_of_quiet_readings() {
        let mut relief = Relief::default();
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        let on = Some(Hold::On(Triggers { warn: true, ..Triggers::default() }));
        assert_eq!(relief.step(0, fresh(warn), [0; 2]).hold, on);
        // Quiet from 250: still held up to 250 + CALM_MS - 1.
        let mut now = PERIOD_MS;
        while now < PERIOD_MS + CALM_MS {
            let plan = relief.step(now, fresh(quiet()), [0; 2]);
            assert_eq!((plan.hold, plan.transition), (on, None), "{now}: held, the hold asserted again");
            now += PERIOD_MS;
        }
        let plan = relief.step(now, fresh(quiet()), [0; 2]);
        assert_eq!(plan.hold, Some(Hold::Off));
        assert!(plan.transition.is_some_and(|t| !t.on && t.held_ms == now));
        assert_eq!(relief.step(now + PERIOD_MS, fresh(quiet()), [0; 2]), Plan::default(), "ended: nothing held");
    }

    #[test]
    fn a_trigger_inside_the_calm_window_starts_it_again() {
        let mut relief = Relief::default();
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        let low = HostMemory { free: GIB, inactive: 0, purgeable: 0, ..quiet() };
        relief.step(0, fresh(warn), [0; 2]);
        relief.step(1_000, fresh(quiet()), [0; 2]);
        // Pressure back at 4 s; a calm that kept its 1 s start would end at 6 s.
        let plan = relief.step(4_000, fresh(low), [0; 2]);
        assert_eq!(plan.hold, Some(Hold::On(Triggers { warn: true, available: true, ..Triggers::default() })),
            "every trigger of the episode");
        assert!(plan.transition.is_none(), "still the same episode");
        relief.step(4_250, fresh(quiet()), [0; 2]);
        assert_eq!(relief.step(6_000, fresh(quiet()), [0; 2]).hold, Some(Hold::On(Triggers { warn: true, available: true,
            ..Triggers::default() })));
        assert_eq!(relief.step(4_250 + CALM_MS, fresh(quiet()), [0; 2]).hold, Some(Hold::Off));
    }

    #[test]
    fn a_stale_or_missing_reading_is_quiet() {
        let mut relief = Relief::default();
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        assert_eq!(relief.step(0, Some((warn, STALE_MS + 1)), [0; 2]), Plan::default(), "stale: no trigger");
        assert_eq!(relief.step(PERIOD_MS, None, [0; 2]), Plan::default());
        assert!(relief.step(2 * PERIOD_MS, Some((warn, STALE_MS)), [0; 2]).hold.is_some());
        // A watch gone quiet ends relief like quiet readings, never sticks.
        relief.step(3 * PERIOD_MS, None, [0; 2]);
        assert_eq!(relief.step(3 * PERIOD_MS + CALM_MS, None, [0; 2]).hold, Some(Hold::Off));
    }

    #[test]
    fn the_end_line_gives_what_each_source_freed_during_the_episode() {
        let mut relief = Relief::default();
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        relief.step(0, fresh(warn), [100 * MIB, 7 * MIB]);
        relief.step(PERIOD_MS, fresh(quiet()), [300 * MIB, 40 * MIB]);
        let plan = relief.step(PERIOD_MS + CALM_MS, fresh(quiet()), [612 * MIB, 71 * MIB]);
        let transition = plan.transition.unwrap();
        assert_eq!(transition.freed, [512 * MIB, 64 * MIB]);
        assert_eq!(transition.line(), "[vm-host-relief] on=0 triggers=warn level=1 swap_growth_mib=0 available_mib=8192 \
            held_ms=5250 reuse_released_mib=512 remap_evicted_mib=64");
    }

    #[test]
    fn freed_bytes_count_by_source_and_by_every_trigger_held() {
        let freed: [AtomicU64; 5] = Default::default();
        let bits = Triggers { warn: true, available: true, ..Triggers::default() }.bits();
        tally(&freed, bits, Source::Reuse, 256 * MIB);
        tally(&freed, bits, Source::RemapKeep, 64 * MIB);
        tally(&freed, Triggers { swap: true, ..Triggers::default() }.bits(), Source::Reuse, 32 * MIB);
        let mib: Vec<u64> = freed.iter().map(|f| f.load(Ordering::Relaxed) / MIB).collect();
        // reuse, remap_keep, then warn, swap, available.
        assert_eq!(mib, [288, 64, 320, 32, 320]);
    }

    #[test]
    fn a_start_counts_once_and_once_per_trigger() {
        use super::super::metal_lever_telemetry::Count;
        let counts = entries(Triggers { warn: true, swap: true, ..Triggers::default() });
        assert_eq!(counts, [(Count::HrEntries, 1), (Count::HrEntriesWarn, 1), (Count::HrEntriesSwap, 1), (Count::HrEntriesAvailable, 0)]);
    }

    /// R1: relief only holds the flag. What that flag lets go of is, in the
    /// reuse cache, retired textures `due` handed over once their serial
    /// completed, and of the kept textures, only parked ones, which leave
    /// through the remap retirement: held until a submission encoded after
    /// that boundary is committed, then retired behind the GPU fence.
    #[test]
    fn relief_lets_go_only_of_parked_and_completed_textures() {
        use super::super::metal_remap_keep::{AGE_MS, MAX_BYTES, Parked};
        use super::super::metal_retire::RemapRetirement;
        let mut relief = Relief::default();
        let warn = HostMemory { pressure_level: HostMemory::PRESSURE_WARN, ..quiet() };
        let Some(Hold::On(triggers)) = relief.step(0, fresh(warn), [0; 2]).hold else { panic!("no hold") };
        let hold = AtomicU8::new(0);
        apply(&hold, Some(Hold::On(triggers)));
        let pressure = holds_at(&hold);
        // Live textures 1..=3 are in the cache, not parked; 7 and 8 wait for their check.
        let live = [1usize, 2, 3];
        let mut parked = Parked::new(MAX_BYTES, AGE_MS);
        assert!(parked.park(7, 'k', MIB, 10) && parked.park(8, 'l', MIB, 10));
        let expired: Vec<usize> = parked.expired(11, pressure).into_iter().map(|(key, _)| key).collect();
        assert_eq!(expired, [7, 8], "every parked texture, early, and nothing else");
        assert!(live.iter().all(|key| !expired.contains(key)));
        // In flight: evicted at a boundary where 41 was the newest committed.
        let mut retirement = RemapRetirement::default();
        retirement.hold(41, expired);
        assert!(retirement.release(41).is_empty(), "nothing committed after the boundary: still held");
        assert_eq!(retirement.release(42), [7, 8]);
    }

    /// The Windows wiring, by its text: each site of the lever is in place.
    #[test]
    fn the_wiring_is_in_place() {
        let this = include_str!("metal_host_relief.rs");
        let body = this.split("pub(crate) fn frame_end()").nth(1).and_then(|rest| rest.split("\n}\n").next()).expect("frame_end");
        assert!(body.contains("let Plan { hold, transition, no_reading } ="), "the plan is taken whole, field by field");
        assert!(body.contains("apply(&HOLD, hold);\n    drop(relief);"), "applied under the state's lock");
        assert!(body.contains("relief.step(now, reading, freed_totals());"), "the snapshot and the totals reach the step");
        assert!(body.contains("let reading = victory_metal::host::snapshot();"), "the host watch's snapshot");
        assert!(body.contains("let now = victory_metal::retire::now_ms();"), "the snapshot's clock");
        let bridge = include_str!("metal_rt_bridge.rs");
        assert!(bridge.contains("if super::super::metal_rt_exec::peaks_due(&mut self.peaks_at, victory_metal::retire::now_ms()) {"),
            "the RT peaks line, by time");
        // The flag is all relief touches: no eviction, wait or reclaim of its own.
        for banned in ["evict", "relieve", "reclaim", "drain", "textures", "wait"] {
            assert!(!body.contains(banned), "frame_end must not {banned}");
        }
        let queue = include_str!("../queue.rs");
        assert!(queue.contains("crate::backend::metal_host_relief::frame_end();"), "queue::present calls frame_end");
        let retire = include_str!("metal_retire.rs");
        // The budget's flag is written as asked; the hold is ORed in only where the caches read it.
        assert!(retire.contains("    pub(super) fn set_reuse_pressure(pressure: bool) {\n        PRESSURE.store(pressure, Ordering::Release);"));
        assert!(retire.contains("super::super::metal_host_relief::with_hold(PRESSURE.load(Ordering::Acquire))"), "cache_pressure");
        assert_eq!(retire.matches("cache_pressure()").count(), 4, "its definition, take_reused (twice) and pending");
        assert!(retire.contains("super::pool_completed(&REUSE, cache_pressure,"), "the drain");
        assert!(retire.contains("reuse_pressure() && CACHED.load(Ordering::Acquire) != 0"), "admission's reclaim: the budget only");
        assert!(retire.contains("metal_host_relief::note_freed(super::super::metal_host_relief::Source::Reuse"),
            "the reuse drain is counted");
        assert!(retire.contains("u8::from(reuse_pressure()), u8::from(super::super::metal_host_relief::holds()));"),
            "the shape-reuse line shows the budget's pressure and the hold apart");
        assert_eq!(retire.matches("metal_host_relief::").count(), 4, "nowhere else in metal_retire");
        let texture = include_str!("metal_texture.rs");
        assert!(texture.contains("let pressure = super::metal_host_relief::with_hold(super::metal_retire::reuse_pressure());"),
            "expire_kept");
        assert!(texture.contains("metal_host_relief::note_freed(super::metal_host_relief::Source::RemapKeep"),
            "the kept evictions are counted");
        assert_eq!(texture.matches("metal_host_relief::").count(), 3, "nowhere else in metal_texture");
        let residency = include_str!("metal/residency_and_retire.rs");
        assert!(!residency.contains("metal_host_relief"), "spare heaps, warm heaps and admission read the budget only");
        let telemetry = include_str!("metal_lever_telemetry.rs");
        assert!(telemetry.contains("super::metal_host_relief::freed_mib()"), "the lever line reads the MiB freed");
    }
}
