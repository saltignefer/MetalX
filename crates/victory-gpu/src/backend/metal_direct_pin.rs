//! `VICTORY_METAL_DIRECT_PIN` (design A, `goal-33ms/POOL-DIRECT.md`): one
//! pinned no-copy wrapper per reserved Direct range, so the pure slot pass
//! ([`super::metal_pure_slots`]) answers the buffer slots there by
//! arithmetic, as it answers pool alias slots, instead of leaving them to
//! the general path (a chunk wrapper per 2 MiB window and a
//! `SlotScope::Range` stamp that misses at every boundary).
//!
//! A reserved Direct range is a registered reservation that is not
//! remappable (a GRAPHICS `XMemVirtualAlloc` without placeholders): private
//! Wine memory the title owns until it frees it. A pin is made at a
//! boundary for a range the pass met, under the heaps lock, when the whole
//! reservation is committed, aligned to host pages, still one Direct range
//! of the registry, and the Metal headroom leaves [`MARGIN`] after it
//! ([`admit`]). It stays out of the chunk span cache and the wrapped
//! charge: nothing evicts it but its end.
//!
//! A pin ends, and every slot naming any of it is nulled before the memory
//! changes, when:
//! - the title decommits, releases, protects or resets memory inside it
//!   (`victory-hle`'s kernel hooks, [`title_memory_direct_change`]): the
//!   change waits for `release_direct_title_memory`, which drains the GPU
//!   and retires the pin with the chunk wrappers of the range
//!   (`retire_title_backing`, the pool section retirement's discipline);
//! - the headroom at a boundary falls below [`DROP_BELOW`] (pressure). With
//!   the foreign guard ([`foreign_guard`]) the working set's headroom also
//!   leaves out other processes' GPU memory, and a texture allocation the
//!   ceiling refused ends them at the next boundary;
//! - the forced test says so (`VICTORY_METAL_DIRECT_PIN_FORCE=<n>`: at 3D
//!   frame `n` and every 60 on, one pin ends as on a decommit of it, and a
//!   scan of every slot counts the ones still naming it: `forced_left`).
//!
//! A wrapper never outlives part of its pages: a pin ends whole on any
//! change inside it, so no wrapper over partly decommitted pages is ever
//! named (the GPU would see the old physical pages, the CPU new zero ones).
//!
//! Values. Unset or anything else: off, no pin. `sole`: pins whose wrapper
//! is the only GPU name of their bytes (one page, one GPU name: every
//! window of a Direct range inside a live pin resolves to the pin; request
//! dual-name 2026-12-01: the culling gate reads `same` against pins off,
//! mesh records +0% / -0%, dispatch groups -0% / -2% while pins live;
//! sole-main on c0ef3b36: gate `same`, mesh -3% / -2%, delivery -1% by
//! cutscene time, inside the noise, so not the default). `1` / `on`: the
//! old pins, kept for comparison only:
//! the pure pass names the pin, every other site a chunk wrapper of the
//! same bytes (dual-name: mesh records -20%, dispatch groups -25% while
//! pins live; characters break). `shadow` lets the general path write each
//! pinned slot first, compares its entry with the pin's (all fields but
//! the address, and the address through the stable chunk wrapper that
//! holds the range) and the slot's pool stamp memory, then writes the
//! pin's entry, as `1` would.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::Mutex;

/// The switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pin {
    Off,
    Shadow,
    On,
    /// As `On`, and the pin is the only GPU name of its bytes
    /// (`victory_metal::chunks::Chunks::add_sole`).
    Sole,
}

pub(crate) fn setting_for(value: Option<&str>) -> Pin {
    match value.map(str::trim) {
        Some("sole") => Pin::Sole,
        Some("1" | "on") => Pin::On,
        Some("shadow") => Pin::Shadow,
        _ => Pin::Off,
    }
}

/// The switch's name for the counter lines.
pub(crate) fn mode_name() -> &'static str {
    match setting() {
        Pin::Off => "off",
        Pin::Shadow => "shadow",
        Pin::On => "on",
        Pin::Sole => "sole",
    }
}

/// The switch, read once.
pub(crate) fn setting() -> Pin {
    static SETTING: AtomicU8 = AtomicU8::new(0);
    match SETTING.load(Ordering::Relaxed) {
        1 => Pin::Off,
        2 => Pin::Shadow,
        3 => Pin::On,
        4 => Pin::Sole,
        _ => {
            let pin = setting_for(std::env::var("VICTORY_METAL_DIRECT_PIN").ok().as_deref());
            SETTING.store(match pin { Pin::Off => 1, Pin::Shadow => 2, Pin::On => 3, Pin::Sole => 4 }, Ordering::Relaxed);
            if pin != Pin::Off {
                tracing::info!(mode = ?pin, margin_mib = MARGIN >> 20, drop_below_mib = DROP_BELOW >> 20,
                    "Metal: reserved Direct ranges pinned in one wrapper each (VICTORY_METAL_DIRECT_PIN)");
            }
            pin
        }
    }
}

/// `VICTORY_METAL_DIRECT_PIN_FORCE=<n>`: the forced test's first 3D frame.
pub(crate) fn force_frame() -> Option<u64> {
    static FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAME.get_or_init(|| {
        let frame = super::metal_pure_slots::force_retire_setting(std::env::var("VICTORY_METAL_DIRECT_PIN_FORCE").ok().as_deref());
        if let Some(frame) = frame {
            tracing::warn!(frame, every = super::metal_pure_slots::FORCE_RETIRE_EVERY,
                "Metal: TEST: a pinned Direct range ends as on a decommit from this 3D frame (VICTORY_METAL_DIRECT_PIN_FORCE)");
        }
        frame
    })
}

/// `VICTORY_METAL_DIRECT_PIN_FOREIGN`: the foreign guard. On (the default):
/// the working set headroom of [`admit`] and [`short`] leaves out other
/// processes' GPU memory (the host watch's `foreign_gpu`, read every
/// `victory_metal::host::POLL_MS` on its own thread), and a texture
/// allocation the VRAM ceiling refused, not at shutdown, ends every pin at
/// the next boundary ([`note_admission_refused`]). Without a fresh reading
/// the foreign memory is unknown, never 0 ([`reading`], [`step`]): older
/// than [`FOREIGN_STALE_MS`] the boundary wakes the watch thread and waits
/// (no new pin, none ended) for its reading at a later boundary; older than
/// [`FOREIGN_LOST_MS`] or with the host not watched
/// (`VICTORY_METAL_PIN_BUDGET=0`) no pin is kept either. `0`, `off` or
/// empty: off, the headroom counts our memory only. Unset or anything else:
/// on (pin-foreign-3 2026-12-01: base arms went to 311 and 535 MiB of
/// working set left with foreign memory counted; the guard kept 2,003 MiB).
pub(crate) fn foreign_guard_for(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | ""))
}

pub(crate) fn foreign_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = foreign_guard_for(std::env::var("VICTORY_METAL_DIRECT_PIN_FOREIGN").ok().as_deref());
        if on && setting() != Pin::Off {
            tracing::info!("Metal: pinned Direct ranges leave room for other processes' GPU memory (VICTORY_METAL_DIRECT_PIN_FOREIGN)");
        }
        on
    })
}

/// `VICTORY_METAL_DIRECT_PIN_FOREIGN_FORCE=<what>@<frame>[+<frames>]`: the
/// forced test of the guard, from 3D frame `frame` for `frames` 3D frames
/// (default [`FOREIGN_FORCE_FRAMES`]). `<what>`: `<mib>` adds that much
/// foreign memory to what the host watch reads, so one run ends the pins,
/// holds them off for [`RETRY_FRAMES`] and pins again; `age<ms>` makes the
/// reading at least that old (a silent host watch: `age6000` stale,
/// `age16000` lost). The ends scan every slot (`forced_nulled`,
/// `forced_left`, which must stay 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ForeignForce {
    pub(crate) bytes: u64,
    pub(crate) age_ms: u64,
    pub(crate) from: u64,
    pub(crate) frames: u64,
}

pub(crate) const FOREIGN_FORCE_FRAMES: u64 = 60;

impl ForeignForce {
    /// Whether the test is on at 3D frame `frame`.
    pub(crate) fn active(self, frame: u64) -> bool {
        frame >= self.from && frame - self.from < self.frames
    }
}

pub(crate) fn foreign_force_for(value: Option<&str>) -> Option<ForeignForce> {
    let (what, rest) = value?.trim().split_once('@')?;
    let (from, frames) = rest.split_once('+').map_or((rest, None), |(from, frames)| (from, Some(frames)));
    let frames = match frames { Some(f) => f.trim().parse().ok()?, None => FOREIGN_FORCE_FRAMES };
    let what = what.trim();
    let (bytes, age_ms) = match what.strip_prefix("age") {
        Some(ms) => (0, ms.parse::<u64>().ok()?),
        None => (what.parse::<u64>().ok()?.checked_mul(1 << 20)?, 0),
    };
    let force = ForeignForce { bytes, age_ms, from: from.trim().parse().ok()?, frames };
    (force.bytes.max(force.age_ms) > 0 && force.from > 0 && force.frames > 0).then_some(force)
}

/// A host reading older than this makes no new pin: the boundary wakes the
/// watch and waits (`stale_waits`); live pins stay, judged on the last
/// known foreign memory.
pub(crate) const FOREIGN_STALE_MS: u64 = 5_000;
/// Older than this, or the host not watched: the live pins end too
/// (`ended_stale`); the guard cannot keep the headroom without data.
pub(crate) const FOREIGN_LOST_MS: u64 = 15_000;

/// What the guard knows of other processes' GPU memory at a boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reading {
    /// Read within [`FOREIGN_STALE_MS`].
    Fresh(u64),
    /// The last known bytes, read [`FOREIGN_STALE_MS`]..[`FOREIGN_LOST_MS`] ago.
    Stale(u64),
    /// Not read for [`FOREIGN_LOST_MS`], or the host is not watched.
    Lost,
}

/// What a boundary does with the guard on, by its reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Fresh: pins are ended and made on the reading.
    Decide,
    /// Stale: wake the watch thread; no pin made, none ended for the
    /// reading (the wanted ranges stay wanted, not cooled).
    Wait,
    /// Lost: live pins end (`ended_stale`), wanted ranges are refused
    /// (`refused_stale`) and cool.
    Drop,
}

pub(crate) fn step(reading: Reading) -> Step {
    match reading {
        Reading::Fresh(_) => Step::Decide,
        Reading::Stale(_) => Step::Wait,
        Reading::Lost => Step::Drop,
    }
}

impl Reading {
    /// The bytes the headroom leaves out: the last known, 0 when lost (a
    /// lost reading never decides by bytes: it ends every pin).
    pub(crate) fn bytes(self) -> u64 {
        match self { Reading::Fresh(b) | Reading::Stale(b) => b, Reading::Lost => 0 }
    }
}

/// The guard's reading from the host watch's last snapshot (`foreign`
/// bytes, age in ms; `None`: not watched) and the forced test active now.
pub(crate) fn reading(snapshot: Option<(u64, u64)>, force: Option<ForeignForce>) -> Reading {
    let Some((foreign, age)) = snapshot else { return Reading::Lost };
    let (foreign, age) = match force {
        Some(f) => (foreign.saturating_add(f.bytes), age.max(f.age_ms)),
        None => (foreign, age),
    };
    if age > FOREIGN_LOST_MS {
        Reading::Lost
    } else if age > FOREIGN_STALE_MS {
        Reading::Stale(foreign)
    } else {
        Reading::Fresh(foreign)
    }
}

pub(crate) fn foreign_force() -> Option<ForeignForce> {
    static FORCE: std::sync::OnceLock<Option<ForeignForce>> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| {
        let force = foreign_force_for(std::env::var("VICTORY_METAL_DIRECT_PIN_FOREIGN_FORCE").ok().as_deref());
        if let Some(f) = force {
            tracing::warn!(mib = f.bytes >> 20, age_ms = f.age_ms, from = f.from, frames = f.frames,
                "Metal: TEST: foreign GPU memory pretended for the pins' headroom (VICTORY_METAL_DIRECT_PIN_FOREIGN_FORCE)");
        }
        force
    })
}

/// Headroom a pin must leave in both the working set and the hard limit.
/// FHD's GPU OOMs came at our 24.3-24.9 GiB plus 3.4-3.7 GiB of other
/// processes' GPU memory, which `currentAllocatedSize` does not show
/// (`fhd-gpu-oom-foreign-memory`): 4 GiB covers that foreign share.
pub(crate) const MARGIN: u64 = 4 << 30;
/// Headroom under which live pins end at a boundary (half the margin).
pub(crate) const DROP_BELOW: u64 = 2 << 30;
/// 3D frames before a reservation is tried again after a refusal or an end.
pub(crate) const RETRY_FRAMES: u64 = 30;
/// The host page: a no-copy wrapper's address and length are multiples.
pub(crate) const HOST_PAGE: u64 = 16 << 10;

/// Why a reservation was not pinned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    Align,
    /// Not committed whole (or not readable and writable) from its start.
    Uncommitted,
    /// Working set or hard limit headroom under the pin plus [`MARGIN`].
    Headroom,
    /// As `Headroom`, only once other processes' GPU memory is left out.
    Foreign,
    /// The guard has no fresh reading of other processes' GPU memory.
    Stale,
    /// Past the host's envelope on pinned memory.
    Budget,
    /// The slow commit breaker is latched.
    Breaker,
    /// Metal refused the wrapper.
    Wrap,
    /// The registry no longer answers it as one Direct range, or the title
    /// changed memory inside a reservation while the pin was made.
    Changed,
}

/// The working set left by `headroom` (`MetalBackend::residency_headroom`:
/// the device's allocated bytes, those without the pool, the recommended
/// working set and the hard limit) and `foreign` bytes of other processes.
pub(crate) fn ws_left(headroom: [u64; 4], foreign: u64) -> u64 {
    let [total, _, recommended, _] = headroom;
    recommended.saturating_sub(total).saturating_sub(foreign)
}

fn hard_left(headroom: [u64; 4]) -> u64 {
    let [_, nonpool, _, hard] = headroom;
    hard.saturating_sub(nonpool)
}

/// Whether a pin of `len` bytes fits `headroom` with `foreign` bytes of
/// other processes' GPU memory (0 with the guard off).
pub(crate) fn admit(len: u64, headroom: [u64; 4], foreign: u64) -> Result<(), Refusal> {
    let need = len.saturating_add(MARGIN);
    if ws_left(headroom, 0) < need || hard_left(headroom) < need {
        return Err(Refusal::Headroom);
    }
    if ws_left(headroom, foreign) < need {
        return Err(Refusal::Foreign);
    }
    Ok(())
}

/// Why live pins must go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Short {
    /// Either headroom under [`DROP_BELOW`] on our memory alone.
    Pressure,
    /// The working set's, once `foreign` is left out.
    Foreign,
}

/// Whether live pins must go: either headroom under [`DROP_BELOW`].
pub(crate) fn short(headroom: [u64; 4], foreign: u64) -> Option<Short> {
    if ws_left(headroom, 0) < DROP_BELOW || hard_left(headroom) < DROP_BELOW {
        Some(Short::Pressure)
    } else if ws_left(headroom, foreign) < DROP_BELOW {
        Some(Short::Foreign)
    } else {
        None
    }
}

pub(crate) fn aligned(start: u64, end: u64) -> bool {
    end > start && start.is_multiple_of(HOST_PAGE) && end.is_multiple_of(HOST_PAGE)
}

/// The GPU address of `[va, va+bytes)` in a pin of `[start, end)` whose
/// wrapper starts at `gpu`.
pub(crate) fn pinned_gpu(start: u64, end: u64, gpu: u64, va: u64, bytes: u64) -> Option<u64> {
    (start <= va && va.checked_add(bytes)? <= end).then(|| gpu + (va - start))
}

/// What is counted, per present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Slots a pin answered (pass, owner checks, W1).
    Answered,
    /// Shadow: slots compared, and what differed.
    Compared,
    MismatchEntry,
    MismatchMemory,
    /// The general path's address is in no stable chunk wrapper.
    Unverified,
    /// The general path wrote NULL where the pin has memory.
    GeneralNull,
    Raced,
    Made,
    MadeMib,
    /// Ends on a title call inside a pin, on pressure, by the forced test.
    EndedCall,
    EndedPressure,
    EndedForced,
    /// Forced test: slots nulled by the index, and left after (must be 0).
    ForcedNulled,
    ForcedLeft,
    RefusedAlign,
    RefusedUncommitted,
    RefusedHeadroom,
    RefusedBudget,
    RefusedBreaker,
    RefusedWrap,
    RefusedChanged,
    /// Ends on the working set's headroom once foreign memory is left out,
    /// and on a texture allocation the ceiling refused (the guard).
    EndedForeign,
    EndedRefusal,
    RefusedForeign,
    /// The guard without a reading for [`FOREIGN_LOST_MS`]: pins ended, wanted
    /// ranges refused.
    EndedStale,
    RefusedStale,
    /// Boundaries that found a stale reading with a pin live or wanted, and
    /// the wakes of the watch thread they sent.
    StaleWaits,
    Wakes,
    /// `sole`: chunk wrappers a make took out of the span maps (the shelf),
    /// and those released from it to retirement once nothing named them.
    Shelved,
    ShelfReleased,
}

const COUNTS: usize = 30;
const NAMES: [&str; COUNTS] = [
    "answered", "compared", "mismatch_entry", "mismatch_memory", "unverified", "general_null", "raced",
    "made", "made_mib", "ended_call", "ended_pressure", "ended_forced", "forced_nulled", "forced_left",
    "refused_align", "refused_uncommitted", "refused_headroom", "refused_budget", "refused_breaker",
    "refused_wrap", "refused_changed", "ended_foreign", "ended_refusal", "refused_foreign",
    "ended_stale", "refused_stale", "stale_waits", "wakes", "shelved", "shelf_released",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

pub(crate) fn refused(why: Refusal) -> Count {
    match why {
        Refusal::Align => Count::RefusedAlign,
        Refusal::Uncommitted => Count::RefusedUncommitted,
        Refusal::Headroom => Count::RefusedHeadroom,
        Refusal::Budget => Count::RefusedBudget,
        Refusal::Breaker => Count::RefusedBreaker,
        Refusal::Wrap => Count::RefusedWrap,
        Refusal::Changed => Count::RefusedChanged,
        Refusal::Foreign => Count::RefusedForeign,
        Refusal::Stale => Count::RefusedStale,
    }
}

/// The present line's fields: the counts since the last present, the live
/// pins and their MiB, the headroom (MiB) the last pin was made with, then
/// the foreign memory (MiB, pretended included) at the last boundary, the
/// least working set left with it at a boundary since the last present,
/// signed (below 0: past the working set; `-`: no boundary), whether the
/// guard is on, then the host watch: the oldest snapshot a boundary saw
/// since the last present (ms, `-`: none), the watch thread's longest query
/// and longest lateness past its poll (ms, `victory_metal::host::WatchTimes`).
pub(crate) fn fields(counts: [u64; COUNTS], pins: usize, pinned_mib: u64, made_with: [u64; 2], foreign: (u64, i64), guard: bool,
    watch: (Option<u64>, u64, u64)) -> String {
    let mut out = format!("pins={pins} pinned_mib={pinned_mib} made_ws_headroom_mib={} made_hard_headroom_mib={}", made_with[0], made_with[1]);
    for (name, value) in NAMES.iter().zip(counts) {
        out.push_str(&format!(" {name}={value}"));
    }
    let min = if foreign.1 == i64::MAX { "-".to_string() } else { foreign.1.to_string() };
    let age = watch.0.map_or("-".to_string(), |age| age.to_string());
    out.push_str(&format!(" foreign_mib={} min_ws_left_mib={min} foreign_guard={} host_age_max_ms={age} host_query_max_ms={} host_late_max_ms={}",
        foreign.0, u8::from(guard), watch.1, watch.2));
    out
}

/// The oldest host snapshot a boundary saw since the last present line,
/// ms; `u64::MAX`: none seen.
static HOST_AGE_MAX_MS: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn note_host_age(age_ms: u64) {
    let _ = HOST_AGE_MAX_MS.try_update(Ordering::Relaxed, Ordering::Relaxed,
        |max| Some(if max == u64::MAX { age_ms } else { max.max(age_ms) }));
}

fn take_host_age() -> Option<u64> {
    Some(HOST_AGE_MAX_MS.swap(u64::MAX, Ordering::Relaxed)).filter(|&age| age != u64::MAX)
}

/// The working set left by `headroom` with `foreign` bytes out, MiB, signed.
pub(crate) fn ws_left_signed_mib(headroom: [u64; 4], foreign: u64) -> i64 {
    let [total, _, recommended, _] = headroom;
    (recommended as i128 - total as i128 - foreign as i128).div_euclid(1 << 20) as i64
}

/// Foreign MiB at the last boundary, and the least working set left (MiB,
/// foreign memory out, signed) since the last present line.
static FOREIGN_MIB: AtomicU64 = AtomicU64::new(0);
static MIN_WS_LEFT_MIB: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MAX);

/// A boundary's headroom and foreign bytes, for the present line.
pub(crate) fn note_headroom(headroom: [u64; 4], foreign: u64) {
    FOREIGN_MIB.store(foreign >> 20, Ordering::Relaxed);
    MIN_WS_LEFT_MIB.fetch_min(ws_left_signed_mib(headroom, foreign), Ordering::Relaxed);
}

fn take_foreign() -> (u64, i64) {
    (FOREIGN_MIB.load(Ordering::Relaxed), MIN_WS_LEFT_MIB.swap(i64::MAX, Ordering::Relaxed))
}

/// Whether a pin is live or wanted: the guard has something to decide.
pub(crate) fn live_or_wanted() -> bool {
    ANY.load(Ordering::Acquire) || !WANTED.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// A texture allocation the VRAM ceiling refused (not at shutdown: that
/// returns before). With the guard on and a pin live, the next boundary
/// ends every pin ([`take_yield`]).
pub(crate) fn note_admission_refused() {
    if setting() != Pin::Off && foreign_guard() && ANY.load(Ordering::Acquire) {
        YIELD.store(true, Ordering::Release);
    }
}

static YIELD: AtomicBool = AtomicBool::new(false);

pub(crate) fn take_yield() -> bool {
    YIELD.swap(false, Ordering::AcqRel)
}

fn take_counts() -> [u64; COUNTS] {
    std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed))
}

static MADE_WITH: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub(crate) fn note_made_with(headroom: [u64; 4]) {
    let [total, nonpool, recommended, hard] = headroom;
    MADE_WITH[0].store(recommended.saturating_sub(total) >> 20, Ordering::Relaxed);
    MADE_WITH[1].store(hard.saturating_sub(nonpool) >> 20, Ordering::Relaxed);
}

/// Title calls inside reservations that are under way, and their count:
/// a pin is published only if neither moved while it was made.
static BUSY: AtomicU64 = AtomicU64::new(0);
static CHANGES: AtomicU64 = AtomicU64::new(0);
/// Whether any pin is live (one load on the pass's Direct answers).
static ANY: AtomicBool = AtomicBool::new(false);
/// Reservations the pass met with no pin, to pin at the next boundary.
static WANTED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Reservations refused or ended, and the 3D frame then.
static COOLING: Mutex<Vec<((u64, u64), u64)>> = Mutex::new(Vec::new());
const WANTED_CAP: usize = 16;

pub(crate) fn changes() -> u64 { CHANGES.load(Ordering::SeqCst) }
pub(crate) fn busy() -> bool { BUSY.load(Ordering::SeqCst) != 0 }

fn want(start: u64, end: u64) {
    let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    if wanted.len() < WANTED_CAP && !wanted.contains(&(start, end)) { wanted.push((start, end)); }
}

/// The last reservation [`answer`] asked the registry about.
static LAST_WANTED: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn take_wanted() -> Vec<(u64, u64)> {
    LAST_WANTED.store(u64::MAX, Ordering::Relaxed);
    std::mem::take(&mut *WANTED.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether `range` was refused or ended within [`RETRY_FRAMES`] of `frame`.
pub(crate) fn cooling(range: (u64, u64), frame: u64) -> bool {
    let mut cooling = COOLING.lock().unwrap_or_else(|e| e.into_inner());
    cooling.retain(|&(_, at)| frame < at.saturating_add(RETRY_FRAMES));
    cooling.iter().any(|&(r, _)| r == range)
}

pub(crate) fn cool(range: (u64, u64), frame: u64) {
    let mut cooling = COOLING.lock().unwrap_or_else(|e| e.into_inner());
    cooling.retain(|&(r, _)| r != range);
    cooling.push((range, frame));
}

/// `sole`: name switches since the last submission boundary took them
/// ([`take_name_switch`]), and the newest submission serial that may name
/// an old name of a switched range.
static SWITCHES: AtomicU64 = AtomicU64::new(0);
static SWITCH_OLD: AtomicU64 = AtomicU64::new(0);

/// Name switches a submission boundary must close (`close_name_switch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NameSwitch {
    /// Switches (a pin made or ended) since the last boundary took them.
    pub(crate) count: u64,
    /// The newest submission serial that may name an old name: for a pin
    /// made, the newest that used a chunk wrapper inside it; for a pin
    /// ended, the newest committed (every flight since it was made may
    /// name it).
    pub(crate) old_serial: u64,
}

/// A range's GPU name changed; `old_serial` as in [`NameSwitch`].
pub(crate) fn note_name_switch(old_serial: u64) {
    SWITCH_OLD.fetch_max(old_serial, Ordering::AcqRel);
    SWITCHES.fetch_add(1, Ordering::AcqRel);
}

/// The switches since the last call, if any.
pub(crate) fn take_name_switch() -> Option<NameSwitch> {
    if SWITCHES.load(Ordering::Acquire) == 0 { return None; }
    let count = SWITCHES.swap(0, Ordering::AcqRel);
    let old_serial = SWITCH_OLD.swap(0, Ordering::AcqRel);
    (count != 0).then_some(NameSwitch { count, old_serial })
}

#[cfg(windows)]
pub(crate) use pins::*;
#[cfg(windows)]
pub use pins::title_memory_direct_change;

#[cfg(windows)]
mod pins {
    use super::*;
    use std::sync::RwLock;
    use victory_metal::Buffer;

    /// A live pin: the reservation and its wrapper.
    pub(crate) struct Pinned {
        pub(crate) start: u64,
        pub(crate) end: u64,
        pub(crate) buffer: Buffer,
    }

    static PINS: RwLock<Vec<Pinned>> = RwLock::new(Vec::new());
    /// Pins ended under the heaps lock (pressure, forced test), retired
    /// at the next title backing reclaim behind the newest submission.
    static ENDED: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());

    /// The pin's GPU address of `[va, va+bytes)` in reservation
    /// `[start, end)` (`TitleRange::Direct` there), with its wrapper when
    /// `keep`; else the reservation is wanted and `None`.
    pub(crate) fn answer(va: u64, bytes: u64, start: u64, end: u64, keep: bool) -> Option<(u64, Option<Buffer>)> {
        if setting() == Pin::Off { return None; }
        if ANY.load(Ordering::Acquire) {
            let pins = PINS.read().unwrap_or_else(|e| e.into_inner());
            if let Some(pin) = pins.iter().find(|pin| pin.start == start && pin.end == end && pin.buffer.span_live())
                && let Some(gpu) = pinned_gpu(start, end, pin.buffer.gpu_address, va, bytes)
            {
                count(Count::Answered, 1);
                return Some((gpu, keep.then(|| pin.buffer.clone())));
            }
        }
        // One registry question per reservation in a row, not per slot
        // (forgotten at each boundary: [`take_wanted`]).
        if LAST_WANTED.swap(start, Ordering::Relaxed) != start && super::super::title_memory::title_memory_reserved(va) {
            want(start, end);
        }
        None
    }

    /// Whether a live pin, or an ended one still resident (retired behind
    /// submissions not yet complete), has a page in `[at, at+len)`.
    pub(crate) fn overlaps(at: u64, len: u64) -> bool {
        let end = at.saturating_add(len.max(1));
        let live = ANY.load(Ordering::Acquire)
            && PINS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|pin| pin.start < end && at < pin.end);
        live || RETIRING.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, stop, _)| start < end && at < stop)
    }

    /// Ended pins not yet released: reservation bounds and wrapper handle.
    static RETIRING: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());

    /// `pins` ended: they stay in [`overlaps`]' answer until their
    /// wrappers are released ([`released`]).
    pub(crate) fn note_retiring<'a>(pins: impl IntoIterator<Item = &'a Pinned>) {
        let mut retiring = RETIRING.lock().unwrap_or_else(|e| e.into_inner());
        retiring.extend(pins.into_iter().map(|pin| (pin.start, pin.end, pin.buffer.handle())));
    }

    /// Retired title backing was released (`reclaim_title_backing`).
    pub(crate) fn released(buffers: &[Buffer]) {
        let mut retiring = RETIRING.lock().unwrap_or_else(|e| e.into_inner());
        if retiring.is_empty() { return; }
        retiring.retain(|&(_, _, handle)| !buffers.iter().any(|b| b.handle() == handle));
    }

    /// Publishes `pin` unless the title changed memory inside a
    /// reservation since `seen` (or is changing it): then it is returned.
    /// `old_name`: the newest submission serial that used a chunk wrapper
    /// inside it (`victory_metal::chunks::Chunks::last_named`).
    pub(crate) fn publish(pin: Pinned, seen: u64, old_name: u64) -> Result<(), Pinned> {
        let mut pins = PINS.write().unwrap_or_else(|e| e.into_inner());
        // The registry again, under the lock a release's drain must see
        // the pin through: still one Direct range, no release under way.
        let len = pin.end - pin.start;
        let whole = super::super::title_memory::title_memory_resolve(pin.start, len)
            == (victory_metal::chunks::TitleRange::Direct { start: pin.start, end: pin.end });
        if CHANGES.load(Ordering::SeqCst) != seen || busy() || !whole || pins.iter().any(|p| p.start < pin.end && pin.start < p.end) {
            return Err(pin);
        }
        if setting() == Pin::Sole {
            victory_metal::chunks::Chunks::add_sole(pin.start, pin.end, pin.buffer.clone());
            sole_switched(pin.start, pin.end, old_name);
        }
        pins.push(pin);
        ANY.store(true, Ordering::Release);
        super::super::metal_dual_name::set_pins(pins.iter().map(|p| (p.start, p.end, p.buffer.gpu_address)));
        Ok(())
    }

    fn take(filter: impl Fn(usize, &Pinned) -> bool) -> Vec<Pinned> {
        let mut pins = PINS.write().unwrap_or_else(|e| e.into_inner());
        let mut taken = Vec::new();
        let mut i = 0;
        let mut at = 0;
        while i < pins.len() {
            if filter(at, &pins[i]) {
                let pin = pins.swap_remove(i);
                victory_metal::chunks::Chunks::end_pinned(&pin.buffer);
                if setting() == Pin::Sole {
                    sole_switched(pin.start, pin.end, super::super::metal_render::latest_submission());
                }
                taken.push(pin);
            } else {
                i += 1;
            }
            at += 1;
        }
        ANY.store(!pins.is_empty(), Ordering::Release);
        super::super::metal_dual_name::set_pins(pins.iter().map(|p| (p.start, p.end, p.buffer.gpu_address)));
        taken
    }

    /// `sole`: the name of `[start, end)` changed (a pin made or ended).
    /// What holds a name of it resolves again: general-path slots and
    /// record-time windows by their range stamps, the title memory
    /// catalogue's pages by a remap of the range. Recorded commands are
    /// stale and resolved again at submission (`refresh_guest_ops`): on a
    /// make the chunk wrappers inside leave the span maps (`make_pin`,
    /// `Chunks::evict_sole`, shelved until nothing names them), on an end
    /// the pin's span flag is cleared and its wrapper retired behind the
    /// GPU. Work encoded before the switch may still
    /// name the old name: the next submission boundary closes that window
    /// ([`note_name_switch`], `close_name_switch`).
    fn sole_switched(start: u64, end: u64, old_serial: u64) {
        note_name_switch(old_serial);
        let len = end - start;
        crate::descriptor::slot_memory_changed_range(start, len, super::super::metal_refresh_ahead::BumpSource::Remap);
        super::super::metal::catalogue_changed(start, len);
        super::super::metal_dual_name::note_sole_switch();
    }

    /// Ends the pins overlapping `[at, at+len)`: they answer no slot now.
    pub(crate) fn take_overlapping(at: u64, len: u64) -> Vec<Pinned> {
        if !ANY.load(Ordering::Acquire) { return Vec::new(); }
        let end = at.saturating_add(len.max(1));
        take(|_, pin| pin.start < end && at < pin.end)
    }

    pub(crate) fn take_all() -> Vec<Pinned> {
        if !ANY.load(Ordering::Acquire) { return Vec::new(); }
        take(|_, _| true)
    }

    /// The `turn`-th live pin (modulo their number), ended.
    pub(crate) fn take_turn(turn: usize) -> Vec<Pinned> {
        let n = PINS.read().unwrap_or_else(|e| e.into_inner()).len();
        if n == 0 { return Vec::new(); }
        let pick = turn % n;
        take(|at, _| at == pick)
    }

    pub(crate) fn park_ended(buffers: impl IntoIterator<Item = Buffer>) {
        ENDED.lock().unwrap_or_else(|e| e.into_inner()).extend(buffers);
    }

    pub(crate) fn take_ended() -> Vec<Buffer> {
        std::mem::take(&mut *ENDED.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// `sole`: chunk wrappers a pin's make took out of the span maps
    /// (`Chunks::evict_sole`), with the 3D frame they were taken at. They
    /// stay resident until nothing names them ([`release_shelved`]) or the
    /// title changes memory under them ([`take_shelved_overlapping`]).
    static SHELF: Mutex<Vec<(u64, Buffer)>> = Mutex::new(Vec::new());
    static SHELF_ANY: AtomicBool = AtomicBool::new(false);

    /// Frames a shelved wrapper waits before [`release_shelved`] looks at
    /// it: commands recorded before the make are submitted by then.
    pub(crate) const SHELF_MIN_FRAMES: u64 = 2;

    /// `sole`: the live pins' reservations and GPU addresses.
    pub(crate) fn sole_pins() -> Vec<(u64, u64, u64)> {
        if setting() != Pin::Sole || !ANY.load(Ordering::Acquire) { return Vec::new(); }
        PINS.read().unwrap_or_else(|e| e.into_inner()).iter()
            .filter(|pin| pin.buffer.span_live())
            .map(|pin| (pin.start, pin.end, pin.buffer.gpu_address)).collect()
    }

    pub(crate) fn shelve(buffers: Vec<Buffer>, frame: u64) {
        if buffers.is_empty() { return; }
        count(Count::Shelved, buffers.len() as u64);
        let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
        shelf.extend(buffers.into_iter().map(|buffer| (frame, buffer)));
        SHELF_ANY.store(true, Ordering::Release);
    }

    /// The shelved wrappers with a page in `[at, at+len)`, taken: the
    /// title is changing that memory (`retire_title_backing`).
    pub(crate) fn take_shelved_overlapping(at: u64, len: u64) -> Vec<Buffer> {
        if !SHELF_ANY.load(Ordering::Acquire) { return Vec::new(); }
        let end = at.saturating_add(len.max(1));
        let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
        let taken: Vec<Buffer> = shelf.extract_if(.., |(_, buffer)| {
            buffer.cpu_address.is_none_or(|start| start < end && at < start.saturating_add(buffer.len))
        }).map(|(_, buffer)| buffer).collect();
        SHELF_ANY.store(!shelf.is_empty(), Ordering::Release);
        taken
    }

    /// The shelved wrappers at least [`SHELF_MIN_FRAMES`] old that nothing
    /// but the shelf holds and `named` (a heap slot or a typed view) does
    /// not name, taken: they go to retirement behind the GPU.
    pub(crate) fn release_shelved(frame: u64, mut named: impl FnMut(&Buffer) -> bool) -> Vec<Buffer> {
        if !SHELF_ANY.load(Ordering::Acquire) { return Vec::new(); }
        let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
        let taken: Vec<Buffer> = shelf.extract_if(.., |(at, buffer)| {
            frame >= at.saturating_add(SHELF_MIN_FRAMES) && !buffer.has_other_references() && !named(buffer)
        }).map(|(_, buffer)| buffer).collect();
        SHELF_ANY.store(!shelf.is_empty(), Ordering::Release);
        count(Count::ShelfReleased, taken.len() as u64);
        taken
    }

    /// The title is about to change `[at, at+len)` by `os` (a decommit,
    /// release, protection change or reset of private memory). Inside a
    /// pin: every slot naming the pin is nulled and the pin retired behind
    /// the GPU first (`release_direct_title_memory`, as a reservation's
    /// release retires its chunk wrappers), and `None` if that could not
    /// be done (the call is refused, as a release is). Off: `os` alone.
    pub fn title_memory_direct_change<R>(at: usize, len: usize, os: impl FnOnce() -> R) -> Option<R> {
        if setting() == Pin::Off { return Some(os()); }
        guarded(|| {
            let (at, len) = (at as u64, len.max(1) as u64);
            let ready = !overlaps(at, len) || super::super::metal::release_direct_title_memory(at, len);
            ready.then(os)
        })
    }

    /// Runs `change` (a title call that changes or releases memory inside a
    /// reservation) with [`BUSY`] up and [`CHANGES`] moved before and after:
    /// no pin made meanwhile is published ([`publish`]). Off: `change` alone.
    pub(crate) fn guarded<R>(change: impl FnOnce() -> R) -> R {
        if setting() == Pin::Off { return change(); }
        BUSY.fetch_add(1, Ordering::SeqCst);
        CHANGES.fetch_add(1, Ordering::SeqCst);
        let result = change();
        CHANGES.fetch_add(1, Ordering::SeqCst);
        BUSY.fetch_sub(1, Ordering::SeqCst);
        result
    }

    /// The present line (`MetalDirectPin`), while the switch is on.
    pub(crate) fn log_present(frame: u64) {
        let (pins, mib) = {
            let pins = PINS.read().unwrap_or_else(|e| e.into_inner());
            (pins.len(), pins.iter().map(|pin| pin.buffer.len).sum::<u64>() >> 20)
        };
        let made_with = [MADE_WITH[0].load(Ordering::Relaxed), MADE_WITH[1].load(Ordering::Relaxed)];
        let mode = mode_name();
        let watch_times = victory_metal::host::take_watch_times();
        tracing::info!("MetalDirectPin frame={frame} mode={mode} {}", fields(take_counts(), pins, mib, made_with, take_foreign(), foreign_guard(),
            (take_host_age(), watch_times.0, watch_times.1)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn name_switches_are_taken_once_with_the_newest_old_serial() {
        let _ = take_name_switch();
        assert_eq!(take_name_switch(), None);
        note_name_switch(40);
        note_name_switch(12);
        assert_eq!(take_name_switch(), Some(NameSwitch { count: 2, old_serial: 40 }));
        assert_eq!(take_name_switch(), None);
        note_name_switch(0);
        assert_eq!(take_name_switch(), Some(NameSwitch { count: 1, old_serial: 0 }));
    }

    #[test]
    fn the_switch_is_off_unless_sole_one_or_shadow() {
        assert_eq!(setting_for(None), Pin::Off);
        assert_eq!(setting_for(Some("")), Pin::Off);
        assert_eq!(setting_for(Some("0")), Pin::Off);
        assert_eq!(setting_for(Some(" off ")), Pin::Off);
        assert_eq!(setting_for(Some("count")), Pin::Off);
        assert_eq!(setting_for(Some(" on ")), Pin::On);
        assert_eq!(setting_for(Some("1")), Pin::On);
        assert_eq!(setting_for(Some(" shadow ")), Pin::Shadow);
        assert_eq!(setting_for(Some("sole")), Pin::Sole);
    }

    #[test]
    fn a_pin_must_leave_the_margin_in_both_headrooms() {
        // pl3shadow's worst 3D present: 7,972 MiB of working set and
        // 10,522 MiB of hard limit left; the larger reservation 1,277 MiB.
        let (recommended, hard) = (28753 * MIB, 26624 * MIB);
        let tonight = [recommended - 7972 * MIB, hard - 10522 * MIB, recommended, hard];
        assert_eq!(admit(1277 * MIB, tonight, 0), Ok(()));
        // Both reservations at once: still 5.4 GiB of working set left.
        assert_eq!(admit(2439 * MIB, tonight, 0), Ok(()));
        // The OOM runs: 24.5 GiB of ours under 28.7 leaves 4.2 GiB.
        let oom = [recommended - 4300 * MIB, hard - 6000 * MIB, recommended, hard];
        assert_eq!(admit(1162 * MIB, oom, 0), Err(Refusal::Headroom));
        let hard_short = [recommended - 9 * GIB, hard - 5 * GIB, recommended, hard];
        assert_eq!(admit(1162 * MIB, hard_short, 0), Err(Refusal::Headroom));
        assert_eq!(short(tonight, 0), None);
        assert_eq!(short([recommended - GIB, 0, recommended, hard], 0), Some(Short::Pressure));
        assert_eq!(short([0, hard - GIB, recommended, hard], 0), Some(Short::Pressure));
    }

    #[test]
    fn foreign_memory_counts_against_the_working_set_only() {
        let (recommended, hard) = (28753 * MIB, 26624 * MIB);
        // plbase2's peak: 25,392 MiB of ours, 2,088 MiB foreign at the start.
        let peak = [25392 * MIB, 20713 * MIB, recommended, hard];
        assert_eq!(short(peak, 0), None);
        assert_eq!(short(peak, 2088 * MIB), Some(Short::Foreign));
        assert_eq!(ws_left(peak, 2088 * MIB), 1273 * MIB);
        // Pressure on our memory alone stays Pressure with foreign memory.
        assert_eq!(short([recommended - GIB, 0, recommended, hard], 3 * GIB), Some(Short::Pressure));
        // A pin made early (9,971 MiB left) fits 1.9 GiB of foreign memory;
        // 4 GiB of it refuses the larger reservation as Foreign.
        let early = [recommended - 9971 * MIB, hard - 12520 * MIB, recommended, hard];
        assert_eq!(admit(1277 * MIB, early, 1904 * MIB), Ok(()));
        assert_eq!(admit(1277 * MIB, early, 4 * GIB + 1904 * MIB), Err(Refusal::Foreign));
        // The hard limit is ours alone: foreign memory never decides it.
        let hard_short = [recommended - 9 * GIB, hard - 5 * GIB, recommended, hard];
        assert_eq!(admit(1162 * MIB, hard_short, 8 * GIB), Err(Refusal::Headroom));
        assert_eq!(refused(Refusal::Foreign), Count::RefusedForeign);
    }

    #[test]
    fn a_reading_without_fresh_data_is_unknown_never_zero() {
        // Fresh: within 5 s.
        assert_eq!(reading(Some((2 * GIB, 250)), None), Reading::Fresh(2 * GIB));
        assert_eq!(reading(Some((2 * GIB, FOREIGN_STALE_MS)), None), Reading::Fresh(2 * GIB));
        // 5..15 s: the last known bytes, stale (no new pin; live pins judged on them).
        assert_eq!(reading(Some((2 * GIB, 6_000)), None), Reading::Stale(2 * GIB));
        assert_eq!(reading(Some((2 * GIB, FOREIGN_LOST_MS)), None), Reading::Stale(2 * GIB));
        // Over 15 s, and the host not watched (VICTORY_METAL_PIN_BUDGET=0): lost.
        assert_eq!(reading(Some((2 * GIB, 16_000)), None), Reading::Lost);
        assert_eq!(reading(None, None), Reading::Lost);
        assert_eq!(Reading::Lost.bytes(), 0);
        assert_eq!(Reading::Stale(3 * GIB).bytes(), 3 * GIB);
        // The forced test: bytes add, an age makes the reading at least that old.
        let bytes = ForeignForce { bytes: 6 * GIB, age_ms: 0, from: 40, frames: 60 };
        assert_eq!(reading(Some((2 * GIB, 250)), Some(bytes)), Reading::Fresh(8 * GIB));
        let stale = ForeignForce { bytes: 0, age_ms: 6_000, from: 40, frames: 60 };
        assert_eq!(reading(Some((2 * GIB, 250)), Some(stale)), Reading::Stale(2 * GIB));
        let lost = ForeignForce { age_ms: 16_000, ..stale };
        assert_eq!(reading(Some((2 * GIB, 250)), Some(lost)), Reading::Lost);
        // A forced age never makes a silent host look fresh.
        assert_eq!(reading(None, Some(bytes)), Reading::Lost);
        assert_eq!(refused(Refusal::Stale), Count::RefusedStale);
    }

    #[test]
    fn a_stale_boundary_wakes_the_watch_and_waits() {
        // (The wake itself, asked once until the watch serves it, is
        // victory_metal::host's a_wake_is_asked_once_until_served.)
        // 3D#1 ends 7.2 s after the watch's last reading: stale, wait.
        assert_eq!(step(reading(Some((2 * GIB, 7_200)), None)), Step::Wait);
        // Woken, it read: fresh at the next boundary, the pins are decided.
        assert_eq!(step(reading(Some((2 * GIB, 30)), None)), Step::Decide);
        // Woken but not read yet (its query waits too): still stale, still
        // waiting, nothing made or ended for foreign memory.
        assert_eq!(step(reading(Some((2 * GIB, 7_400)), None)), Step::Wait);
        // Silent past 15 s: lost, the pins go.
        assert_eq!(step(reading(Some((2 * GIB, 15_100)), None)), Step::Drop);
        assert_eq!(step(reading(None, None)), Step::Drop);
    }

    #[test]
    fn the_foreign_guard_switch_and_its_forced_test() {
        assert!(foreign_guard_for(None));
        assert!(!foreign_guard_for(Some("0")));
        assert!(!foreign_guard_for(Some(" off ")));
        assert!(!foreign_guard_for(Some("")));
        assert!(foreign_guard_for(Some("yes")));
        assert!(foreign_guard_for(Some(" 1 ")));
        assert!(foreign_guard_for(Some("on")));
        assert_eq!(foreign_force_for(None), None);
        assert_eq!(foreign_force_for(Some("16384@40")),
            Some(ForeignForce { bytes: 16 * GIB, age_ms: 0, from: 40, frames: FOREIGN_FORCE_FRAMES }));
        let force = foreign_force_for(Some(" 8192@40+20 ")).unwrap();
        assert_eq!(force, ForeignForce { bytes: 8 * GIB, age_ms: 0, from: 40, frames: 20 });
        assert_eq!((force.active(39), force.active(40), force.active(59), force.active(60)), (false, true, true, false));
        assert_eq!(foreign_force_for(Some("age16000@40+30")),
            Some(ForeignForce { bytes: 0, age_ms: 16_000, from: 40, frames: 30 }));
        for bad in ["", "8192", "0@40", "8192@0", "8192@40+0", "x@40", "8192@40+y", "age@40", "age0@40", "agex@40"] {
            assert_eq!(foreign_force_for(Some(bad)), None, "{bad}");
        }
    }

    #[test]
    fn pins_take_host_pages_and_answer_inside_only() {
        let (start, end) = (0x1_41a0_0000, 0x1_8a40_0000);
        assert!(aligned(start, end));
        assert!(!aligned(start + 0x1000, end));
        assert!(!aligned(start, start));
        let gpu = 0x9_0000_0000;
        assert_eq!(pinned_gpu(start, end, gpu, start + 0x40, 0x100), Some(gpu + 0x40));
        assert_eq!(pinned_gpu(start, end, gpu, end - 0x100, 0x100), Some(gpu + (end - start) - 0x100));
        assert_eq!(pinned_gpu(start, end, gpu, end - 0x100, 0x101), None);
        assert_eq!(pinned_gpu(start, end, gpu, start - 1, 1), None);
    }

    #[test]
    fn a_refused_range_cools_for_thirty_frames() {
        let range = (0x7000_0000, 0x7100_0000);
        assert!(!cooling(range, 100));
        cool(range, 100);
        assert!(cooling(range, 100 + RETRY_FRAMES - 1));
        assert!(!cooling(range, 100 + RETRY_FRAMES));
        cool(range, 200);
        cool(range, 210);
        assert!(cooling(range, 210 + RETRY_FRAMES - 1));
    }

    #[test]
    fn the_present_line_names_every_count() {
        let mut counts = [0; COUNTS];
        counts[Count::ForcedLeft as usize] = 3;
        counts[Count::RefusedChanged as usize] = 1;
        counts[Count::RefusedForeign as usize] = 2;
        let line = fields(counts, 2, 2439, [7972, 10522], (1904, i64::MAX), true, (None, 0, 0));
        assert!(line.starts_with("pins=2 pinned_mib=2439 made_ws_headroom_mib=7972 made_hard_headroom_mib=10522 answered=0"));
        assert!(line.contains(" forced_left=3 "));
        assert!(line.contains(" refused_changed=1 ended_foreign=0 ended_refusal=0 refused_foreign=2 ended_stale=0 refused_stale=0 stale_waits=0 wakes=0 "));
        assert!(line.ends_with(" foreign_mib=1904 min_ws_left_mib=- foreign_guard=1 host_age_max_ms=- host_query_max_ms=0 host_late_max_ms=0"));
        assert_eq!(line.matches('=').count(), 10 + COUNTS);
        assert!(fields(counts, 0, 0, [0, 0], (0, -820), false, (Some(7_250), 3, 6_980))
            .ends_with(" min_ws_left_mib=-820 foreign_guard=0 host_age_max_ms=7250 host_query_max_ms=3 host_late_max_ms=6980"));
        // pfbase2's last 3D present: 25,486 MiB of ours and 2,447 MiB foreign leave 820 MiB.
        let peak = [25486 * MIB, 20807 * MIB, 28753 * MIB, 26624 * MIB];
        assert_eq!(ws_left_signed_mib(peak, 2447 * MIB), 820);
        assert_eq!(ws_left_signed_mib(peak, 4 * GIB), -829);
        assert_eq!(refused(Refusal::Wrap), Count::RefusedWrap);
    }
}
