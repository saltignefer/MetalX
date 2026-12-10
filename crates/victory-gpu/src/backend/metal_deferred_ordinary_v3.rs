//! W12-243 `VICTORY_METAL_DEFERRED_ORDINARY_V3` (off by default; `1`, `on`
//! or `true`; `shadow`). Three changes to how the submit thread and the
//! refresh-ahead helper share the slot stamps and the heaps lock. None of
//! them changes what is written to a slot, what is published, or in what
//! order the writers go (`scripts/formal/deferred_ordinary_v3/check.py`).
//!
//! 1. Lined stamp pages ([`StampPage`]): each [`SlotStamp`] starts a
//!    128-byte line. The fields a held check of a pool stamp reads come
//!    first in the stamp ([`crate::descriptor::SLOT_STAMP_HOT_BYTES`]), so
//!    such a hit reads one line in place of 1.375 on average at an 88-byte
//!    stride. The pages are 45% larger (128 KiB per 1,024 slots).
//! 2. Submit intent ([`intent`]): the submit thread says it is about to
//!    take the heaps lock again and again (its slot sync, from the heap use
//!    to the view heaps) before it blocks on it. Until it drops that, the
//!    helper starts no hold ([`crate::backend::metal_refresh_ahead::yield_to_submit`],
//!    at most its 2 ms) and a hold it has started ends before its next
//!    slot, the first one included. The slots not served go back to the
//!    helper's queue, as a waiting submit thread's cut gives them back
//!    (`VICTORY_METAL_AHEAD_DEMAND_YIELD`). Nothing is abandoned for
//!    intent alone: a batch is left to the submit thread only as before.
//!    Why: the submit thread raises `SUBMIT_WAITING` only once its
//!    `try_lock` has failed, after a helper hold has begun, so every hold
//!    that began inside the slot sync's gaps between submit holds made it
//!    wait out at least one slot and the hold's end
//!    (`submit_heaps_wait_us_held_refresh_ahead`, 201 waits a frame).
//! 3. Spin before block ([`spin_lock`]): a submit thread whose `try_lock`
//!    failed tries again for up to [`SPIN_BUDGET`] before it sleeps in the
//!    mutex. A helper hold cut for it ends within one slot, so the lock is
//!    usually free again before the sleep and wake would have finished.
//!
//! `shadow`: the pages stay packed, nothing waits or spins, and the holds
//! the intent would have cut are counted (`would_cut`).
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use crate::descriptor::{FlatV5SlotStamp, SlotStamp, SlotStampRef};
use super::metal_lever_telemetry::{self as telemetry, Count, Lever};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

/// A value of `VICTORY_METAL_DEFERRED_ORDINARY_V3`: `1`, `on` or `true` is
/// on, `shadow` counts only, anything else (unset) is off.
pub(crate) fn mode_for(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "on" | "true") => Mode::On,
        Some(v) if v == "shadow" => Mode::Shadow,
        _ => Mode::Off,
    }
}

const UNREAD: u8 = 0xff;
static MODE: AtomicU8 = AtomicU8::new(UNREAD);

/// The switch, read from the environment once; then one relaxed byte load.
#[inline]
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Shadow,
        2 => Mode::On,
        _ => init(),
    }
}

#[cold]
#[inline(never)]
fn init() -> Mode {
    let mode = mode_for(std::env::var("VICTORY_METAL_DEFERRED_ORDINARY_V3").ok().as_deref());
    let code = match mode { Mode::Off => 0, Mode::Shadow => 1, Mode::On => 2 };
    if MODE.compare_exchange(UNREAD, code, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        match mode {
            Mode::Off => {}
            Mode::On => tracing::info!("Metal: lined slot stamps, submit intent on the heaps lock and a spin before blocking on it (VICTORY_METAL_DEFERRED_ORDINARY_V3=1)"),
            Mode::Shadow => tracing::info!("Metal: refresh-ahead holds the submit intent would cut are counted (VICTORY_METAL_DEFERRED_ORDINARY_V3=shadow)"),
        }
        if mode != Mode::Off { telemetry::activate(Lever::DeferredOrdinaryV3); }
    }
    mode
}

#[inline]
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// One stamp at the start of its own 128-byte line (Apple's line size).
#[derive(Default)]
#[repr(C, align(128))]
pub(crate) struct LinedStamp(SlotStamp);

/// One FlatV5 stamp at the start of its own 128-byte line.
#[derive(Default)]
#[repr(C, align(128))]
pub(crate) struct LinedFlatV5Stamp(FlatV5SlotStamp);

/// One page of a heap's slot stamps (`MetalSlotCache`), packed at 88 bytes
/// a stamp as before, lined ([`LinedStamp`]) with deferred_ordinary_v3 on,
/// or FlatV5 ([`FlatV5SlotStamp`] / [`LinedFlatV5Stamp`]) when
/// `VICTORY_METAL_ORDINARY_FLAT_V5=1`.
pub(crate) enum StampPage {
    Packed(Box<[SlotStamp]>),
    Lined(Box<[LinedStamp]>),
    FlatV5Packed(Box<[FlatV5SlotStamp]>),
    FlatV5Lined(Box<[LinedFlatV5Stamp]>),
}

impl StampPage {
    /// `len` unpublished legacy stamps; lined when `lined`.
    pub(crate) fn new(len: usize, lined: bool) -> Self {
        if lined {
            Self::Lined((0..len).map(|_| LinedStamp::default()).collect())
        } else {
            Self::Packed((0..len).map(|_| SlotStamp::default()).collect())
        }
    }

    /// `len` unpublished stamps for `(lined, flat_v5)`.
    pub(crate) fn new_with_flat_v5(len: usize, lined: bool, flat_v5: bool) -> Self {
        match (lined, flat_v5) {
            (false, false) => Self::Packed((0..len).map(|_| SlotStamp::default()).collect()),
            (true, false) => Self::Lined((0..len).map(|_| LinedStamp::default()).collect()),
            (false, true) => Self::FlatV5Packed((0..len).map(|_| FlatV5SlotStamp::default()).collect()),
            (true, true) => Self::FlatV5Lined((0..len).map(|_| LinedFlatV5Stamp::default()).collect()),
        }
    }

    /// A page as [`on`] and `metal_ordinary_flat_v5::on()` want it.
    pub(crate) fn for_mode(len: usize) -> Self {
        Self::new_with_flat_v5(len, on(), super::metal_ordinary_flat_v5::on())
    }

    #[inline]
    pub(crate) fn get_ref(&self, i: usize) -> Option<SlotStampRef<'_>> {
        match self {
            Self::Packed(page) => page.get(i).map(SlotStampRef::Legacy),
            Self::Lined(page) => page.get(i).map(|lined| SlotStampRef::Legacy(&lined.0)),
            Self::FlatV5Packed(page) => page.get(i).map(SlotStampRef::FlatV5),
            Self::FlatV5Lined(page) => page.get(i).map(|lined| SlotStampRef::FlatV5(&lined.0)),
        }
    }

    #[inline]
    pub(crate) fn get(&self, i: usize) -> Option<&SlotStamp> {
        match self {
            Self::Packed(page) => page.get(i),
            Self::Lined(page) => page.get(i).map(|lined| &lined.0),
            Self::FlatV5Packed(_) | Self::FlatV5Lined(_) => None,
        }
    }
}

impl std::ops::Index<usize> for StampPage {
    type Output = SlotStamp;
    fn index(&self, i: usize) -> &SlotStamp {
        self.get(i).expect("stamp index in its page")
    }
}

/// Submit threads inside a stretch of heaps lock holds ([`intent`]), with
/// the switch on.
static INTENT: AtomicU32 = AtomicU32::new(0);
/// The same, with `shadow`: read only to count ([`would_cut`]).
static SHADOW_INTENT: AtomicU32 = AtomicU32::new(0);

/// While held, the helper takes no new hold and cuts the one it holds.
/// Raising is a count, so guards nest, and the drop lowers it on unwinding.
pub(crate) struct Intent(&'static AtomicU32);

impl Drop for Intent {
    fn drop(&mut self) {
        if self.0.fetch_sub(1, Ordering::AcqRel) == 1 && std::ptr::eq(self.0, &INTENT) {
            super::metal_refresh_ahead::wake_helper();
        }
    }
}

/// The submit thread is about to take the heaps lock many times: with the
/// switch on (or `shadow`, counted only) and the refresh-ahead helper on.
pub(crate) fn intent() -> Option<Intent> {
    let counter = match mode() {
        Mode::Off => return None,
        Mode::On => &INTENT,
        Mode::Shadow => &SHADOW_INTENT,
    };
    if !super::metal_refresh_ahead::enabled() { return None; }
    counter.fetch_add(1, Ordering::AcqRel);
    Some(Intent(counter))
}

/// Whether the submit thread said it is about to take the lock (read
/// relaxed: a stale answer ends a hold one slot later or sooner). Always
/// false with the switch off: nothing raises it.
#[inline]
pub(crate) fn intent_now() -> bool {
    INTENT.load(Ordering::Relaxed) != 0
}

/// The active intent counter, for [`super::metal_refresh_ahead::yield_to_submit`]
/// to re-check with `SeqCst` before parking in `VICTORY_METAL_AHEAD_WAIT=park`.
#[inline]
pub(crate) fn intent_atomic() -> &'static AtomicU32 {
    &INTENT
}

/// Whether the submit thread is inside an intent window, with the switch
/// on or `shadow` (read relaxed): the frame profile's O1 split of
/// `submit_heaps_wait_us_other`. Always false with the switch off.
pub(crate) fn intent_window() -> bool {
    INTENT.load(Ordering::Relaxed) != 0 || SHADOW_INTENT.load(Ordering::Relaxed) != 0
}

/// `shadow`: a helper hold during which the intent was raised is one the
/// switch would have cut (counted as its hold ends).
pub(crate) fn would_cut() {
    if SHADOW_INTENT.load(Ordering::Relaxed) != 0 {
        telemetry::add(Count::V3ShadowWouldCut, 1);
    }
}

/// A helper hold the intent cut, with the slots it gave back (none: it
/// was not cut).
pub(crate) fn note_cut(left: usize) {
    if left != 0 {
        telemetry::add(Count::V3IntentCuts, 1);
        telemetry::add(Count::V3IntentSlotsLeft, left as u64);
    }
}

/// How long a submit thread whose `try_lock` failed keeps trying before it
/// blocks ([`spin_lock`]).
pub(crate) const SPIN_BUDGET: Duration = Duration::from_micros(40);
/// Spin hints between two tries.
const SPIN_PAUSE: u32 = 32;

/// With the switch on: `try_acquire` until it gives the lock or
/// [`SPIN_BUDGET`] has passed (`None`: block as before). The clock is read
/// once every 8 tries.
pub(crate) fn spin_lock<G>(try_acquire: impl FnMut() -> Option<G>) -> Option<G> {
    if !on() { return None; }
    let got = spin_with(try_acquire, SPIN_BUDGET);
    telemetry::add(if got.is_some() { Count::V3SpinTaken } else { Count::V3SpinBlocked }, 1);
    got
}

fn spin_with<G>(mut try_acquire: impl FnMut() -> Option<G>, budget: Duration) -> Option<G> {
    let start = Instant::now();
    let mut tries = 0u32;
    loop {
        for _ in 0..SPIN_PAUSE { std::hint::spin_loop(); }
        if let Some(guard) = try_acquire() { return Some(guard); }
        tries += 1;
        if tries.is_multiple_of(8) {
            if start.elapsed() >= budget { return None; }
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
#[path = "metal_deferred_ordinary_v3_tests.rs"]
mod tests;
