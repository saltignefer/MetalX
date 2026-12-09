//! W12-189 `VICTORY_METAL_HEAPS_LOCK_DIET` (off by default): the
//! refresh-ahead helper (`VICTORY_METAL_PARREC=1`, `metal/pure_slots.rs`
//! `refresh_ahead_pool`) resolves the pool buffer slots of its next holds
//! before it takes the heaps lock, so a hold only checks and writes.
//!
//! W12-159 census (M3 Max, `EVICTED_FAST=1`, `AHEAD_DEMAND_YIELD=1`):
//! metal-submit still waits 3.8 ms a frame on Series X (2.0 ms on Series S)
//! for the heaps lock while the helper holds it
//! (`submit_heaps_wait_us_held_refresh_ahead`). A helper hold is one
//! `pure_pass` over its batch: per slot the stamp check, the record read
//! (the views lock for a table record), the pool alias resolve
//! (`pure_resolve`: the pool's section map and the range's pool memory)
//! and the write. Only the stamp check and the write need the heaps; the
//! record read and the resolve are what W12-70's workers
//! (`metal_par_submit`, `par_resolve`) already do with no heaps lock.
//!
//! With the switch, before each try for the lock the helper resolves, on
//! its own thread, the slots of the next hold that have no answer yet
//! ([`Prefetch::fill`], a window of [`WINDOW`] slots): `heap_epoch` read
//! first (a move drops every answer kept), then per slot its live record
//! key and `section_retires`, then `par_resolve`. Under the lock the pass
//! takes an answer only as it takes a worker's ([`Prefetch::take`], W12-70
//! rules 5 and 6: `heap_epoch` still the one read before the resolve, the
//! record the one resolved and live, no section began retiring since, the
//! range's pool memory unchanged: `par::accept`); else the slot resolves
//! under the lock as before. An answer is taken at most once; one the hold
//! did not reach is kept for the next hold (the same guards apply then).
//!
//! The helper resolves holding no lock but the views lock, asked for
//! without waiting (busy: no answer): no lock edge is added and the heaps
//! lock is still only ever tried by the helper. Nothing it resolves
//! reaches a heap, a stamp or a cache except through the pass's guarded
//! take under the heaps lock.
//!
//! - unset, `0`: as before.
//! - `shadow`: the answers are made and checked as with `1`, but the pass
//!   resolves every slot under the lock as before and compares; an answer
//!   it would have taken that differs from the pass's own entry and pool
//!   memory is a `mismatch` (WARN on the first, must stay 0).
//! - `1`: taken.
//!
//! The lever line (`metal_lever_telemetry`): `resolved` answers made off
//! the lock, `fallback` slots it could not answer (views busy, not a pool
//! buffer, pinned), `taken`, `rejected` (a guard failed), `dropped` (kept
//! answers dropped by an epoch move), `offlock_us` (time resolving), and
//! with `shadow` `compared` and `mismatch`. The frame profile's helper
//! hold and metal-submit's wait behind it (`ahead_heaps_hold_us`,
//! `submit_heaps_wait_us_held_refresh_ahead`) are what it cuts; they are
//! charged as before.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

use super::metal_lever_telemetry::{self as telemetry, Count};

/// The slots ahead of the helper resolved before a try for the lock:
/// the most a hold takes (`metal_refresh_ahead::YIELD_MAX_SLOTS`, more
/// than `BATCH`).
pub(crate) const WINDOW: usize = super::metal_refresh_ahead::YIELD_MAX_SLOTS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("shadow") => Mode::Shadow,
        Some("1" | "on") => Mode::On,
        _ => Mode::Off,
    }
}

/// Read once per process.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_HEAPS_LOCK_DIET").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal: the refresh-ahead helper resolves its pool slots before it takes the heaps lock (VICTORY_METAL_HEAPS_LOCK_DIET)");
            telemetry::activate(telemetry::Lever::HeapsLockDiet);
        }
        mode
    })
}

/// One job's answers made off the heaps lock, by `(heap, index)`: `None`
/// for a slot tried that had none (not tried again until an epoch move).
/// All of them were resolved after `heap_epoch` read `epoch`.
pub(crate) struct Prefetch<A> {
    answers: crate::fx::Map<(usize, u32), Option<A>>,
    epoch: u64,
    shadow: bool,
    /// `shadow`: the answer taken for the slot the pass is on, until its own is compared.
    pending: Option<(u32, A)>,
    tally: Tally,
}

/// One job's counts, given to the lever line when dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) resolved: u64,
    pub(crate) fallback: u64,
    pub(crate) taken: u64,
    pub(crate) rejected: u64,
    pub(crate) dropped: u64,
    pub(crate) offlock_ns: u64,
    pub(crate) compared: u64,
    pub(crate) mismatch: u64,
}

impl<A> Prefetch<A> {
    pub(crate) fn new(shadow: bool) -> Self {
        Self { answers: crate::fx::Map::default(), epoch: 0, shadow, pending: None, tally: Tally::default() }
    }

    #[cfg(test)]
    pub(crate) fn tally(&self) -> Tally { self.tally }

    /// Off the heaps lock, before a try for it: with `epoch_now`
    /// (`heap_epoch`, read before any resolve here) moved, every answer
    /// kept is dropped; then each slot of `window` (`slot`: its heap and
    /// index; `None`: not one to answer) not tried at this epoch is
    /// resolved (`resolve`; `None`: no answer).
    pub(crate) fn fill<S>(&mut self, window: &[S], epoch_now: u64, slot: impl Fn(&S) -> Option<(usize, u32)>,
        mut resolve: impl FnMut(&S) -> Option<A>) {
        if epoch_now != self.epoch {
            self.tally.dropped += self.answers.values().filter(|answer| answer.is_some()).count() as u64;
            self.answers.clear();
            self.epoch = epoch_now;
        }
        let started = crate::clock_diet::start(true);
        for request in window {
            let Some(at) = slot(request) else { continue };
            if self.answers.contains_key(&at) { continue; }
            let answer = resolve(request);
            if answer.is_some() { self.tally.resolved += 1; } else { self.tally.fallback += 1; }
            self.answers.insert(at, answer);
        }
        if let Some(started) = started {
            self.tally.offlock_ns += started.elapsed().as_nanos() as u64;
        }
    }

    /// Under the heaps lock, in the pass: the answer for `slot`, removed
    /// (a later request of it resolves under the lock), if `heap_epoch`
    /// (`epoch_now`) is still the one read before it resolved and
    /// `accept` holds. With `shadow` an answer that passes is kept for
    /// [`Self::compare`] and none is returned.
    pub(crate) fn take(&mut self, slot: (usize, u32), epoch_now: u64, accept: impl FnOnce(&A) -> bool) -> Option<A> {
        let answer = self.answers.remove(&slot).flatten()?;
        if epoch_now != self.epoch || !accept(&answer) {
            self.tally.rejected += 1;
            return None;
        }
        if self.shadow {
            self.unmatched();
            self.pending = Some((slot.1, answer));
            return None;
        }
        self.tally.taken += 1;
        Some(answer)
    }

    /// `shadow`: the pass's own answer for the slot of the answer kept by
    /// [`Self::take`] (`same`: whether they agree; `None`: it found none).
    pub(crate) fn compare(&mut self, same: impl FnOnce(&A) -> Option<bool>) {
        let Some((index, answer)) = self.pending.take() else { return };
        self.tally.compared += 1;
        if same(&answer) != Some(true) { self.mismatch(index); }
    }

    /// `shadow`: an answer kept that the pass's own never met (the slot
    /// left the pass before it resolved) counts as a mismatch.
    pub(crate) fn unmatched(&mut self) {
        if let Some((index, _)) = self.pending.take() {
            self.tally.compared += 1;
            self.mismatch(index);
        }
    }

    fn mismatch(&mut self, index: u32) {
        self.tally.mismatch += 1;
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(slot = index,
            "Metal: VICTORY_METAL_HEAPS_LOCK_DIET=shadow: an answer made off the heaps lock differs from the pass's own (first)"));
    }
}

impl<A> Drop for Prefetch<A> {
    fn drop(&mut self) {
        self.unmatched();
        let t = self.tally;
        telemetry::add(Count::DietResolved, t.resolved);
        telemetry::add(Count::DietFallback, t.fallback);
        telemetry::add(Count::DietTaken, t.taken);
        telemetry::add(Count::DietRejected, t.rejected);
        telemetry::add(Count::DietDropped, t.dropped);
        telemetry::add(Count::DietOfflockUs, t.offlock_ns / 1_000);
        telemetry::add(Count::DietCompared, t.compared);
        telemetry::add(Count::DietMismatch, t.mismatch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_parses() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
        assert_eq!(parse(Some("yes")), Mode::Off);
    }

    fn slot(&(heap, index, _): &(usize, u32, u32)) -> Option<(usize, u32)> { Some((heap, index)) }

    #[test]
    fn an_answer_is_taken_once_and_only_at_its_epoch() {
        let mut pre = Prefetch::new(false);
        let window = [(1, 0, 10), (1, 1, 11), (2, 0, 20)];
        let mut calls = 0;
        pre.fill(&window, 5, slot, |&(_, _, v)| { calls += 1; Some(v) });
        assert_eq!(calls, 3);
        // Kept answers are not resolved again at the same epoch.
        pre.fill(&window, 5, slot, |_| panic!("resolved twice"));
        assert_eq!(pre.take((1, 0), 5, |_| true), Some(10));
        assert_eq!(pre.take((1, 0), 5, |_| true), None, "taken once");
        assert_eq!(pre.take((1, 1), 6, |_| true), None, "the epoch moved under the lock");
        assert_eq!(pre.take((2, 0), 5, |_| false), None, "a guard refused it");
        let t = pre.tally();
        assert_eq!((t.resolved, t.taken, t.rejected), (3, 1, 2));
    }

    #[test]
    fn an_epoch_move_drops_every_kept_answer_before_resolving() {
        let mut pre = Prefetch::new(false);
        pre.fill(&[(1, 0, 10), (1, 1, 11)], 1, slot, |&(_, _, v)| Some(v));
        pre.fill(&[(1, 1, 99)], 2, slot, |&(_, _, v)| Some(v));
        assert_eq!(pre.take((1, 0), 2, |_| true), None, "dropped with its epoch");
        assert_eq!(pre.take((1, 1), 2, |_| true), Some(99), "resolved again at the new epoch");
        assert_eq!(pre.tally().dropped, 2);
    }

    #[test]
    fn a_slot_without_an_answer_is_not_tried_again_at_the_epoch() {
        let mut pre: Prefetch<u32> = Prefetch::new(false);
        pre.fill(&[(1, 0, 0)], 1, slot, |_| None);
        pre.fill(&[(1, 0, 0)], 1, slot, |_| panic!("tried twice"));
        assert_eq!(pre.take((1, 0), 1, |_| true), None);
        assert_eq!(pre.tally().fallback, 1);
    }

    #[test]
    fn shadow_takes_nothing_and_compares() {
        let mut pre = Prefetch::new(true);
        pre.fill(&[(1, 0, 10), (1, 1, 11), (1, 2, 12)], 1, slot, |&(_, _, v)| Some(v));
        assert_eq!(pre.take((1, 0), 1, |_| true), None, "shadow writes its own");
        pre.compare(|&answer| Some(answer == 10));
        assert_eq!(pre.take((1, 1), 1, |_| true), None);
        pre.compare(|_| Some(false));
        assert_eq!(pre.take((1, 2), 1, |_| true), None);
        // The pass left the slot before resolving it: never compared.
        pre.unmatched();
        let t = pre.tally();
        assert_eq!((t.taken, t.compared, t.mismatch), (0, 3, 2));
    }
}

#[cfg(test)]
#[path = "metal_heaps_lock_diet_tests.rs"]
mod stress;
