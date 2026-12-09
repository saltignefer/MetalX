//! The descriptor `heaps` lock, taken through a named call site so the frame
//! profile can tell a convoy from work (`VICTORY_METAL_FRAME_PROFILE=1` only).
//!
//! Off, [`lock`] is the plain blocking lock. On, it tries the lock first and
//! times only the blocking path: on threads other than metal-submit (title
//! recording, the completion worker) that time is `title_heaps_wait_us`, split
//! by call site; on metal-submit it is `submit_heaps_wait_us`, split by its own
//! site (boundary, inside `sync_heap`, other) and by the site of the thread
//! that held the lock when the wait began ([`HOLDER`]). metal-submit's hold
//! time is `submit_heaps_hold_us`, split into the boundary refresh, other
//! holds inside `sync_heap`, and the rest; other threads' holds are
//! `title_heaps_hold_us` by site, the refresh-ahead helper's
//! `ahead_heaps_hold_us`, each with its longest hold.
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Instant;

use super::MetalHeaps;
use super::super::metal_frame_profile::{self as frame_profile, Counter};
use super::super::metal_refresh_ahead as ahead;

/// Who takes the lock. Sites the title's recording reaches have their own
/// wait column; the rest share `other`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeapsSite {
    /// `boundary_slots`, the submit thread's refresh of title slots.
    Boundary,
    RecordHeap,
    ViewTables,
    /// `half_twin` and `classify_half_twin`.
    HalfTwin,
    MemoryRun,
    RefreshSlots,
    RetireBacking,
    /// The refresh-ahead helper (its wait is not the title's).
    RefreshAhead,
    Other,
}

impl HeapsSite {
    fn title_wait(self) -> Counter {
        match self {
            Self::RecordHeap => Counter::TitleHeapsWaitUsRecordHeap,
            Self::ViewTables => Counter::TitleHeapsWaitUsViewTables,
            Self::HalfTwin => Counter::TitleHeapsWaitUsHalfTwin,
            Self::MemoryRun => Counter::TitleHeapsWaitUsMemoryRun,
            Self::RefreshSlots => Counter::TitleHeapsWaitUsRefreshSlots,
            Self::RetireBacking => Counter::TitleHeapsWaitUsRetireBacking,
            Self::RefreshAhead => Counter::TitleHeapsWaitUsRefreshAhead,
            Self::Boundary | Self::Other => Counter::TitleHeapsWaitUsOther,
        }
    }

    /// A title thread's hold, by site.
    fn title_hold(self) -> Counter {
        match self {
            Self::RecordHeap => Counter::TitleHeapsHoldUsRecordHeap,
            Self::ViewTables => Counter::TitleHeapsHoldUsViewTables,
            Self::HalfTwin => Counter::TitleHeapsHoldUsHalfTwin,
            Self::MemoryRun => Counter::TitleHeapsHoldUsMemoryRun,
            Self::RefreshSlots => Counter::TitleHeapsHoldUsRefreshSlots,
            Self::RetireBacking => Counter::TitleHeapsHoldUsRetireBacking,
            Self::Boundary | Self::RefreshAhead | Self::Other => Counter::TitleHeapsHoldUsOther,
        }
    }

    /// metal-submit's wait while a thread other than metal-submit held the
    /// lock at this site (`None`: unknown holder).
    fn held_wait(holder: Option<Self>) -> Counter {
        match holder {
            Some(Self::RecordHeap) => Counter::SubmitHeapsWaitUsHeldRecordHeap,
            Some(Self::ViewTables) => Counter::SubmitHeapsWaitUsHeldViewTables,
            Some(Self::HalfTwin) => Counter::SubmitHeapsWaitUsHeldHalfTwin,
            Some(Self::MemoryRun) => Counter::SubmitHeapsWaitUsHeldMemoryRun,
            Some(Self::RefreshSlots) => Counter::SubmitHeapsWaitUsHeldRefreshSlots,
            Some(Self::RetireBacking) => Counter::SubmitHeapsWaitUsHeldRetireBacking,
            Some(Self::RefreshAhead) => Counter::SubmitHeapsWaitUsHeldRefreshAhead,
            Some(Self::Boundary | Self::Other) | None => Counter::SubmitHeapsWaitUsHeldOther,
        }
    }

    /// metal-submit's site for a wait in `submit_heaps_wait_us_other` (O1).
    fn other_wait(self) -> frame_profile::OtherWaitSite {
        use frame_profile::OtherWaitSite as O;
        match self {
            Self::RecordHeap => O::RecordHeap,
            Self::ViewTables => O::ViewTables,
            Self::HalfTwin => O::HalfTwin,
            Self::MemoryRun => O::MemoryRun,
            Self::RefreshSlots => O::RefreshSlots,
            Self::RetireBacking => O::RetireBacking,
            Self::Boundary | Self::RefreshAhead | Self::Other => O::Other,
        }
    }

    /// [`HOLDER`]'s code for this site (0 is "none").
    fn code(self) -> u8 {
        SITES.iter().position(|&site| site == self).map_or(0, |i| i as u8 + 1)
    }

    fn from_code(code: u8) -> Option<Self> {
        SITES.get(usize::from(code).checked_sub(1)?).copied()
    }
}

/// Every site, in [`HeapsSite::code`] order.
const SITES: [HeapsSite; 9] = [
    HeapsSite::Boundary,
    HeapsSite::RecordHeap,
    HeapsSite::ViewTables,
    HeapsSite::HalfTwin,
    HeapsSite::MemoryRun,
    HeapsSite::RefreshSlots,
    HeapsSite::RetireBacking,
    HeapsSite::RefreshAhead,
    HeapsSite::Other,
];

/// With the profile on: the site of the thread other than metal-submit that
/// holds the lock now ([`HeapsSite::code`]; 0: none, metal-submit, or a
/// holder that took the mutex without this module). Set after the lock is
/// taken and cleared before it is let go, so it names the holder a waiting
/// metal-submit is blocked on, give or take one hand-over. Diagnostic only:
/// nothing waits on it.
static HOLDER: AtomicU8 = AtomicU8::new(0);

/// Whose hold a guard times.
#[derive(Clone, Copy, Debug)]
enum Role {
    /// metal-submit, charged to this counter (boundary, `sync_heap`, other).
    Submit(Counter),
    /// The refresh-ahead helper.
    Ahead,
    /// Another thread (title recording, the completion worker).
    Title(HeapsSite),
}

/// The locked heaps; with the profile on, charges its hold when dropped
/// (to metal-submit's, the helper's or the title's columns). The start is
/// `None` under `VICTORY_METAL_CLOCK_DIET=1`: the hold is counted, not timed.
pub(super) struct HeapsGuard<'a> {
    guard: MutexGuard<'a, MetalHeaps>,
    held: Option<(Role, Option<Instant>)>,
}

impl Deref for HeapsGuard<'_> {
    type Target = MetalHeaps;
    fn deref(&self) -> &MetalHeaps { &self.guard }
}

impl DerefMut for HeapsGuard<'_> {
    fn deref_mut(&mut self) -> &mut MetalHeaps { &mut self.guard }
}

impl<'a> HeapsGuard<'a> {
    /// A hold begins: with W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT=1` the
    /// title windows are shut out and the carried slots drained before the
    /// holder reads anything (nothing with it off).
    fn new(mut guard: MutexGuard<'a, MetalHeaps>, held: Option<(Role, Option<Instant>)>) -> Self {
        super::heap_wt::begin_hold(&mut guard);
        Self { guard, held }
    }
}

impl Drop for HeapsGuard<'_> {
    fn drop(&mut self) {
        // W12-236 `VICTORY_METAL_LOCKFREE_FACTS`: the slots this hold marked
        // are refilled while the lock is still held (nothing with it off);
        // W12-238: the write-through cells too, then the gate opens.
        // W12-236c: a hold that marked nothing (most) reads two flags and
        // walks no heap.
        use super::super::{metal_lockfree_facts as facts, metal_lockfree_heap_wt as wt};
        if facts::mode() != facts::Mode::Off || wt::mode() != wt::Mode::Off {
            // Both flags taken (`|`, not `||`): each is set again only by a mark.
            if facts::take_any_open() | wt::take_any_marked() {
                for heap in self.guard.heaps.values_mut() {
                    heap.close_facts();
                }
            }
            super::heap_wt::end_hold();
        }
        // Runs before `guard` lets the mutex go: the holder mark is cleared
        // while this thread still holds it.
        let Some((role, since)) = self.held else { return };
        let us = since.map_or(0, micros);
        match role {
            Role::Submit(holder) => {
                frame_profile::count(holder, us);
                frame_profile::count(Counter::SubmitHeapsHoldUs, us);
                frame_profile::count(Counter::SubmitHeapsHolds, 1);
            }
            Role::Ahead => {
                HOLDER.store(0, Ordering::Release);
                frame_profile::count(Counter::AheadHeapsHoldUs, us);
                frame_profile::count(Counter::AheadHeapsHoldMaxUs, us);
            }
            Role::Title(site) => {
                HOLDER.store(0, Ordering::Release);
                frame_profile::count(site.title_hold(), us);
                frame_profile::count(Counter::TitleHeapsHoldUs, us);
                frame_profile::count(Counter::TitleHeapsHolds, 1);
                frame_profile::count(Counter::TitleHeapsHoldMaxUs, us);
            }
        }
    }
}

/// Rounded to the nearest microsecond, so many short spans do not all read 0.
fn micros(since: Instant) -> u64 {
    (since.elapsed().as_nanos() as u64).saturating_add(500) / 1000
}

/// metal-submit's columns for `site`: its hold, then its wait.
fn submit_columns(site: HeapsSite) -> (Counter, Counter) {
    if site == HeapsSite::Boundary {
        (Counter::SubmitHeapsHoldUsBoundary, Counter::SubmitHeapsWaitUsBoundary)
    } else if frame_profile::in_sync_heap() {
        (Counter::SubmitHeapsHoldUsSyncHeap, Counter::SubmitHeapsWaitUsSyncHeap)
    } else {
        (Counter::SubmitHeapsHoldUsOther, Counter::SubmitHeapsWaitUsOther)
    }
}

/// With the profile on, right after the lock was taken: whose hold this
/// is, from now (no clock under the diet, `diet`); a thread other than
/// metal-submit marks itself the holder either way.
fn hold_timer(site: HeapsSite, submit: bool, diet: bool) -> (Role, Option<Instant>) {
    let role = if submit {
        Role::Submit(submit_columns(site).0)
    } else {
        HOLDER.store(site.code(), Ordering::Release);
        if site == HeapsSite::RefreshAhead { Role::Ahead } else { Role::Title(site) }
    };
    (role, (!diet).then(Instant::now))
}

/// The blocking lock; on metal-submit with
/// `VICTORY_METAL_HEAPS_SUBMIT_PRIORITY=1` (C1′a), the refresh-ahead helper
/// is told to stay off the lock for as long as this waits
/// ([`ahead::submit_wants`]: an atomic count, raised and lowered by an
/// RAII guard, so a nested or unwinding wait leaves it balanced). Neither
/// which mutex is taken nor in what order changes.
///
/// W12-243 `VICTORY_METAL_DEFERRED_ORDINARY_V3=1`: metal-submit tries
/// again for a short while before it sleeps in the mutex
/// ([`super::super::metal_deferred_ordinary_v3::spin_lock`]): a helper
/// hold cut for it ends within one slot.
fn blocking(heaps: &Mutex<MetalHeaps>, submit: bool) -> MutexGuard<'_, MetalHeaps> {
    let _wants = (submit && ahead::submit_priority()).then(ahead::submit_wants).flatten();
    if submit && let Some(guard) = super::super::metal_deferred_ordinary_v3::spin_lock(|| try_recovering(heaps)) {
        return guard;
    }
    heaps.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn lock(heaps: &Mutex<MetalHeaps>, site: HeapsSite) -> HeapsGuard<'_> {
    if !frame_profile::enabled() {
        let guard = if ahead::submit_priority() && crate::queue::on_submit_thread() {
            match heaps.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => blocking(heaps, true),
            }
        } else {
            heaps.lock().unwrap_or_else(|e| e.into_inner())
        };
        return HeapsGuard::new(guard, None);
    }
    let submit = crate::queue::on_submit_thread();
    profiled(heaps, site, submit, crate::clock_diet::on(), frame_profile::count)
}

/// [`lock`] with the profile on, for the caller's thread (`submit`),
/// charging `count`. Under the clock diet (`diet`) only the per-hold clock
/// goes: a blocking wait (rare, and what the convoy columns are for) is
/// still timed, counted and charged to its holder's site.
fn profiled<'a>(
    heaps: &'a Mutex<MetalHeaps>,
    site: HeapsSite,
    submit: bool,
    diet: bool,
    mut count: impl FnMut(Counter, u64),
) -> HeapsGuard<'a> {
    let guard = match heaps.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let holder = HeapsSite::from_code(HOLDER.load(Ordering::Acquire));
            let waited = Instant::now();
            let guard = blocking(heaps, submit);
            let us = micros(waited);
            if submit {
                count(Counter::SubmitHeapsWaitUs, us);
                count(Counter::SubmitHeapsWaits, 1);
                match submit_columns(site).1 {
                    Counter::SubmitHeapsWaitUsOther => frame_profile::charge_other_wait(
                        site.other_wait(),
                        super::super::metal_deferred_ordinary_v3::intent_window(),
                        us,
                        &mut count,
                    ),
                    wait => count(wait, us),
                }
                count(Counter::SubmitHeapsWaitMaxUs, us);
                count(HeapsSite::held_wait(holder), us);
            } else {
                count(site.title_wait(), us);
                if site != HeapsSite::RefreshAhead {
                    count(Counter::TitleHeapsWaitUs, us);
                    count(Counter::TitleHeapsWaits, 1);
                }
            }
            guard
        }
    };
    HeapsGuard::new(guard, Some(hold_timer(site, submit, diet)))
}

/// [`Mutex::try_lock`] as before (a poisoned lock is refused), with the
/// hold time charged like [`lock`].
pub(super) fn try_lock(heaps: &Mutex<MetalHeaps>, site: HeapsSite) -> Option<HeapsGuard<'_>> {
    let guard = heaps.try_lock().ok()?;
    let held = frame_profile::enabled().then(|| hold_timer(site, crate::queue::on_submit_thread(), crate::clock_diet::on()));
    Some(HeapsGuard::new(guard, held))
}

/// [`try_lock`] that takes a poisoned lock, as [`lock`] takes it (`None`:
/// held now). A hold that marks slots must go through a [`HeapsGuard`]:
/// its drop refills them and closes the facts moment before the mutex goes.
pub(super) fn try_lock_heaps(heaps: &Mutex<MetalHeaps>, site: HeapsSite) -> Option<HeapsGuard<'_>> {
    let guard = try_recovering(heaps)?;
    let held = frame_profile::enabled().then(|| hold_timer(site, crate::queue::on_submit_thread(), crate::clock_diet::on()));
    Some(HeapsGuard::new(guard, held))
}

/// The refresh-ahead helper's [`try_lock_heaps`], so a helper that only
/// tries ([`super::super::metal_refresh_ahead::lock_for_batch`]) is not
/// refused a poisoned lock for good. [`try_lock`] callers keep refusing.
pub(super) fn try_lock_ahead(heaps: &Mutex<MetalHeaps>) -> Option<HeapsGuard<'_>> {
    let guard = try_recovering(heaps)?;
    let held = frame_profile::enabled().then(|| hold_timer(HeapsSite::RefreshAhead, false, crate::clock_diet::on()));
    Some(HeapsGuard::new(guard, held))
}

/// [`Mutex::try_lock`], with a poisoned lock taken (`None`: held now).
fn try_recovering<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_codes_round_trip_and_zero_is_no_holder() {
        assert_eq!(HeapsSite::from_code(0), None);
        for site in SITES {
            assert_ne!(site.code(), 0);
            assert_eq!(HeapsSite::from_code(site.code()), Some(site));
        }
        assert_eq!(HeapsSite::from_code(SITES.len() as u8 + 1), None);
        assert_eq!(HeapsSite::from_code(u8::MAX), None);
    }

    #[test]
    fn every_holder_has_a_wait_column_and_unknown_is_other() {
        assert_eq!(HeapsSite::held_wait(None), Counter::SubmitHeapsWaitUsHeldOther);
        assert_eq!(HeapsSite::held_wait(Some(HeapsSite::RefreshAhead)), Counter::SubmitHeapsWaitUsHeldRefreshAhead);
        assert_eq!(HeapsSite::held_wait(Some(HeapsSite::RecordHeap)), Counter::SubmitHeapsWaitUsHeldRecordHeap);
        assert_eq!(HeapsSite::RecordHeap.title_hold(), Counter::TitleHeapsHoldUsRecordHeap);
    }

    /// `VICTORY_METAL_FRAME_PROFILE=1` with `VICTORY_METAL_CLOCK_DIET=1`:
    /// metal-submit's wait behind the refresh-ahead helper is still timed
    /// and charged to `submit_heaps_wait_us_held_refresh_ahead`; only the
    /// holds read no clock.
    #[test]
    fn the_clock_diet_keeps_submit_waits_and_their_holder() {
        let heaps = Mutex::new(MetalHeaps::default());
        let locked = std::sync::Barrier::new(2);
        let mut counted = Vec::new();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let ahead = profiled(&heaps, HeapsSite::RefreshAhead, false, true, |_, _| {});
                assert!(matches!(ahead.held, Some((Role::Ahead, None))), "the helper's hold is untimed");
                locked.wait();
                std::thread::sleep(std::time::Duration::from_millis(30));
            });
            locked.wait();
            let submit = profiled(&heaps, HeapsSite::Boundary, true, true, |counter, n| counted.push((counter, n)));
            assert!(matches!(submit.held, Some((Role::Submit(_), None))), "metal-submit's hold is untimed");
        });
        let charged = |want: Counter| counted.iter().find(|&&(counter, _)| counter == want).map(|&(_, n)| n);
        assert_eq!(charged(Counter::SubmitHeapsWaits), Some(1));
        let waited = charged(Counter::SubmitHeapsWaitUsHeldRefreshAhead).expect("charged to the helper");
        assert!(waited >= 1_000, "{waited} us");
        assert_eq!(charged(Counter::SubmitHeapsWaitUs), Some(waited));
        assert_eq!(charged(Counter::SubmitHeapsWaitUsBoundary), Some(waited));
        assert_eq!(HOLDER.load(Ordering::Acquire), 0, "the helper cleared its mark");
    }

    #[test]
    fn helper_try_lock_takes_a_poisoned_lock_and_waits_out_a_held_one() {
        let mutex = Mutex::new(7u32);
        let _ = std::panic::catch_unwind(|| {
            let _held = mutex.lock().unwrap();
            panic!("poison the lock");
        });
        assert!(mutex.is_poisoned());
        assert!(mutex.try_lock().is_err(), "plain try_lock refuses a poisoned lock");
        let mut guard = try_recovering(&mutex).expect("a poisoned lock is taken");
        *guard += 1;
        let again = std::thread::scope(|scope| scope.spawn(|| try_recovering(&mutex).is_none()).join().unwrap());
        assert!(again, "a held lock is still refused");
        drop(guard);
        assert_eq!(*try_recovering(&mutex).expect("free again"), 8);
    }
}
