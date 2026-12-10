//! Loom model of the E7 helper waiting-flag + `unpark` protocol
//! (`VICTORY_METAL_AHEAD_WAIT=park`). Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p victory-gpu --lib metal_refresh_ahead::loom_tests`
//! in a separate target dir.
//!
//! Models the exact `SeqCst` Dekker pair between:
//! - Helper (`yield_to_submit_park_in`): publishes `helper_parking = true`
//!   (`SeqCst`), re-checks `submit_waiting` and `intent` (`SeqCst`), and only
//!   if either is still non-zero enters `park_timeout(PARK_CHUNK)`.
//! - Submit (`Drop for SubmitWants` and `Drop for Intent`): decrements the
//!   counter (`SeqCst`), and if it transitioned to 0 and `helper_parking` is
//!   `true` (`SeqCst`), delivers `unpark()`.
//!
//! Invariant verified across every interleaving: once all wait flags are
//! cleared to 0, there is no execution where the helper enters `park_timeout`
//! without an `unpark` token (so it never sleeps past one chunk — in fact,
//! zero lost wakeups occur).

use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicU32, Ordering, fence};
use loom::thread;

struct WaitState {
    submit_waiting: AtomicU32,
    intent: AtomicU32,
    helper_parking: AtomicBool,
    unpark_token: AtomicBool,
    unparks: AtomicU32,
}

impl WaitState {
    fn new(submit_waiting: u32, intent: u32) -> Self {
        Self {
            submit_waiting: AtomicU32::new(submit_waiting),
            intent: AtomicU32::new(intent),
            helper_parking: AtomicBool::new(false),
            unpark_token: AtomicBool::new(false),
            unparks: AtomicU32::new(0),
        }
    }

    /// Submit side (`Drop for SubmitWants` / `Drop for Intent`).
    fn clear_flag(counter: &AtomicU32, state: &Self) {
        if counter.fetch_sub(1, Ordering::Release) == 1 {
            fence(Ordering::SeqCst);
            if state.helper_parking.load(Ordering::Acquire) {
                state.unpark_token.store(true, Ordering::Release);
                state.unparks.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Helper side: publish `helper_parking`, fence `SeqCst`, re-check both
    /// flags. Returns `true` if the helper commits to calling `park_timeout`.
    fn helper_begin_park(&self) -> bool {
        self.helper_parking.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        let still_waiting = self.submit_waiting.load(Ordering::Acquire) != 0;
        let still_intent = self.intent.load(Ordering::Acquire) != 0;
        if !(still_waiting || still_intent) {
            self.helper_parking.store(false, Ordering::Relaxed);
            return false;
        }
        true
    }
}

/// `Drop for SubmitWants` (1 -> 0) concurrent with helper entering park:
/// either the helper sees 0 on re-check and never parks, or submit sees
/// `helper_parking == true` and sets `unpark_token`, so `park_timeout` wakes
/// immediately without sleeping even one chunk.
#[test]
fn submit_waiting_clear_never_loses_wakeup() {
    loom::model(|| {
        let state = Arc::new(WaitState::new(1, 0));
        let submit = {
            let state = Arc::clone(&state);
            thread::spawn(move || WaitState::clear_flag(&state.submit_waiting, &state))
        };
        let parked = state.helper_begin_park();
        submit.join().unwrap();
        if parked {
            let woken = state.unpark_token.swap(false, Ordering::AcqRel);
            state.helper_parking.store(false, Ordering::Relaxed);
            assert!(
                woken,
                "lost wakeup: helper parked while SUBMIT_WAITING cleared without unpark"
            );
        }
    });
}

/// `Drop for Intent` (1 -> 0) concurrent with helper entering park:
/// same Dekker guarantee as `SubmitWants`.
#[test]
fn intent_clear_never_loses_wakeup() {
    loom::model(|| {
        let state = Arc::new(WaitState::new(0, 1));
        let submit = {
            let state = Arc::clone(&state);
            thread::spawn(move || WaitState::clear_flag(&state.intent, &state))
        };
        let parked = state.helper_begin_park();
        submit.join().unwrap();
        if parked {
            let woken = state.unpark_token.swap(false, Ordering::AcqRel);
            state.helper_parking.store(false, Ordering::Relaxed);
            assert!(
                woken,
                "lost wakeup: helper parked while INTENT cleared without unpark"
            );
        }
    });
}

/// Both `SUBMIT_WAITING` and `INTENT` raised and cleared concurrently:
/// once both reach 0, a helper that committed to park is guaranteed to have
/// received an `unpark` token.
#[test]
fn dual_flag_clear_never_loses_wakeup() {
    loom::model(|| {
        let state = Arc::new(WaitState::new(1, 1));
        let s1 = {
            let state = Arc::clone(&state);
            thread::spawn(move || WaitState::clear_flag(&state.submit_waiting, &state))
        };
        let s2 = {
            let state = Arc::clone(&state);
            thread::spawn(move || WaitState::clear_flag(&state.intent, &state))
        };
        let parked = state.helper_begin_park();
        s1.join().unwrap();
        s2.join().unwrap();
        if parked {
            let woken = state.unpark_token.swap(false, Ordering::AcqRel);
            state.helper_parking.store(false, Ordering::Relaxed);
            assert!(
                woken,
                "lost wakeup: helper parked while both flags cleared without unpark"
            );
        }
    });
}

/// Nested `SubmitWants` (2 -> 1 -> 0): the first drop (2 -> 1) never calls
/// `unpark`; the final drop (1 -> 0) wakes a parking helper.
#[test]
fn nested_submit_wants_unparks_only_on_zero() {
    loom::model(|| {
        let state = Arc::new(WaitState::new(2, 0));
        let submit = {
            let state = Arc::clone(&state);
            thread::spawn(move || {
                WaitState::clear_flag(&state.submit_waiting, &state);
                assert_eq!(state.unparks.load(Ordering::Relaxed), 0, "2 -> 1 must not unpark");
                WaitState::clear_flag(&state.submit_waiting, &state);
            })
        };
        let parked = state.helper_begin_park();
        submit.join().unwrap();
        if parked {
            let woken = state.unpark_token.swap(false, Ordering::AcqRel);
            state.helper_parking.store(false, Ordering::Relaxed);
            assert!(woken, "lost wakeup on final 1 -> 0 drop");
            assert_eq!(state.unparks.load(Ordering::Relaxed), 1);
        }
    });
}
