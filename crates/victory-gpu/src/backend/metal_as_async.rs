//! `VICTORY_METAL_ASYNC_AS_ENCODE` (#5981 L9 C2-2): the acceleration
//! structure pass (sel 167) without the split bridge's ordered sync call.
//!
//! - `0` (default, and any other value): the base. Sel 167 is a fenced sync
//!   call, its reply is the prefix of ops the daemon encoded; nothing here runs.
//! - `shadow`: still the sync call. The daemon also writes the pass's answer
//!   to a status word in shm (native `as_async.h`); at seal it is read and
//!   checked against the sync reply ([`settle`]), a difference counts as a
//!   mismatch and warns.
//! - `1`: the pass goes into the ring and the proxy returns at once with a
//!   ticket and the prefix its static checks predict. The daemon encodes it
//!   in ring order, gives every top level from a failed op on an empty
//!   stand-in, and writes the answer. The PE side reads it before the next
//!   pass and when the command buffer is sealed, and publishes ids of
//!   `ops[0..done)` only: whatever the prediction promised past `done` is
//!   withdrawn ([`crate::backend::metal_rt_exec::RtState::settle_async`]).
//!   A record too big for the ring goes as the base's bounded sync call and
//!   comes back as a `shadow` pass.
//!
//! What a stand-in covers: the run blitted the predicted slots and stubs
//! into the command buffer before the daemon encoded the pass, so a top
//! level after a failed op is still named by its slot there. The stand-in
//! makes that structure empty in the same buffer, which is what the base's
//! slot-0 blit shows a consumer. A refit's stand-in is a full build, so a
//! refit's scratch range is build-sized under `1` ([`standin_scratch`]).
//! The stand-in needs an AS encoder: when Metal gives none (the only failure
//! the daemon meets after the proxy's checks) the top level is `missed`, and
//! until the next run rewrites its slot (that run's buffer, or this one if
//! the run comes before the commit) the slot names the structure with its
//! old or unbuilt contents. The answer counts it (`as_async_missed`) and it
//! is a drop ([`crate::backend::metal_direct_indirect::DropSite::RtStandin`]).
//! The base's slot-0 blit in the same buffer is not reachable for it: the
//! daemon never sees the slot table and the PE side reads the answer only
//! at its next run or after the commit. A buffer that gives no encoder
//! rarely gives the base's slot blit one either.
//!
//! The model is Loopy's `async_as_encode.tla` (R1 a published top level is
//! built over built bottom levels, R2 ids only for `ops[0..done)` after the
//! word was read, R3/R4 no consumer reads a stale structure or runs ahead
//! of the AS encoder). Its bug configurations and what here stops each:
//! `EarlyPublish` ([`settle`]: no answer publishes nothing), `ContinueAfterFail`
//! and `OldAsOnFail` (native `vm_as_run`), `NoEventBarrier` ([`fenced`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(any(windows, test))]
use super::metal_rt_exec::RtState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    /// `1` and `shadow` (blanks trimmed, as the native side reads them);
    /// everything else, unset included, is off.
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(victory_flags::flag_var!("VICTORY_METAL_ASYNC_AS_ENCODE").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal AS passes answer through the split status word (VICTORY_METAL_ASYNC_AS_ENCODE)");
        }
        mode
    })
}

// `vm_rt_encode_params.pad` as native `as_async.h` lays it out.
const PAD_MODE_MASK: u32 = 3;
const PAD_SHADOW: u32 = 1;
const PAD_ASYNC: u32 = 2;
pub(crate) const PAD_QUERY: u32 = 3;
/// A query's answer: set on every answer, never on a query going in.
const ANSWER: u32 = 1 << 31;
const READY: u32 = 1;
const FAILED: u32 = 2;
const STANDIN_SHIFT: u32 = 2;
const MISSED_SHIFT: u32 = 9;
/// Stand-ins made and missed: 7 bits each, saturated.
const COUNT_MASK: u32 = 0x7f;
/// `vm_rt_op.reserved` of a refit top level whose scratch range is
/// build-sized (`VM_RT_OP_STANDIN_SCRATCH`).
pub(crate) const OP_STANDIN_SCRATCH: u64 = 1;

/// Under `1` a top level's refit takes build-sized scratch, so the
/// daemon's stand-in (a full build) fits its range.
pub(crate) fn standin_scratch() -> bool {
    mode() == Mode::On
}

/// A pass the proxy took with a mode: what the encode's `pad` came back as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ticket {
    pub(crate) ticket: u32,
    /// The pass went into the ring (`1`); false: the sync call (`shadow`).
    pub(crate) ring: bool,
}

impl Ticket {
    /// The ticket an encode's `pad` carries; `None` for the base's (0).
    pub(crate) fn from_pad(pad: u32) -> Option<Self> {
        let ticket = pad >> 2;
        match pad & PAD_MODE_MASK {
            PAD_SHADOW if ticket != 0 => Some(Self { ticket, ring: false }),
            PAD_ASYNC if ticket != 0 => Some(Self { ticket, ring: true }),
            _ => None,
        }
    }

    /// The `pad` of the query for this ticket.
    pub(crate) fn query_pad(self) -> u32 {
        self.ticket << 2 | PAD_QUERY
    }
}

/// The daemon's answer for a ticket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Answer {
    /// The prefix of the sent ops it encoded.
    pub(crate) done: u32,
    /// An op it could not encode stopped the pass.
    pub(crate) failed: bool,
    /// Top levels from the failed op on given an empty stand-in.
    pub(crate) standins: u32,
    /// Top levels from the failed op on Metal gave no encoder for a stand-in.
    pub(crate) missed: u32,
}

impl Answer {
    /// A query's `done` and `pad` out; `None` when no answer came (the
    /// proxy's wait ran out, the daemon is gone, or a proxy without the
    /// switch answered nothing).
    pub(crate) fn from_query(done: u32, pad: u32) -> Option<Self> {
        (pad & ANSWER != 0 && pad & READY != 0).then_some(Self {
            done,
            failed: pad & FAILED != 0,
            standins: pad >> STANDIN_SHIFT & COUNT_MASK,
            missed: pad >> MISSED_SHIFT & COUNT_MASK,
        })
    }
}

/// What a pending pass settles to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settled {
    /// Ops whose ids may stay published: `ops[0..keep)`.
    pub(crate) keep: u32,
    /// `shadow`: the answer differs from the sync reply.
    pub(crate) mismatch: bool,
}

/// The prefix a pass may publish. `predicted` is what the encode returned:
/// for a ring pass the proxy's static prefix, for a sync pass (`shadow`)
/// the daemon's own reply, already applied by the run.
///
/// A ring pass keeps only what the answer says was encoded, never more than
/// was predicted (the run only registered that much); no answer keeps
/// nothing (R2: ids only after the word was read). A sync pass keeps its
/// reply and compares the answer's prefix with it, a missing answer
/// included. (The failure flag is the daemon's `done < sent` over the ops
/// the proxy sent, which the PE side does not see after the proxy's static
/// cut: the prefix is the decision.)
pub(crate) fn settle(ticket: Ticket, predicted: u32, answer: Option<Answer>) -> Settled {
    if !ticket.ring {
        let mismatch = answer.is_none_or(|a| a.done != predicted);
        return Settled { keep: predicted, mismatch };
    }
    let keep = answer.map_or(0, |a| a.done.min(predicted));
    Settled { keep, mismatch: false }
}

/// The AS pass between two event barriers (`barrier(outside)` as
/// `RtNative::execute`'s): the one before orders it after the buffer's
/// earlier encoders, the one after orders every consumer after it. With
/// the pass in the ring the daemon encodes it later, in ring order, so the
/// barrier after it is what keeps a consumer off a structure still being
/// built (`NoEventBarrier`).
pub(crate) fn fenced<R>(barrier: &mut dyn FnMut(bool), encode: impl FnOnce() -> R) -> R {
    barrier(true);
    let out = encode();
    barrier(true);
    out
}

/// The census, kept only with the switch set (`metal_frame_profile` puts
/// it on the line then): passes submitted with a ticket, answered,
/// answered with a failure, stand-ins the daemon made and missed, prefix
/// ops withdrawn, wall time waiting for answers at seal and before a run
/// (frame-profile time, whatever `VICTORY_METAL_CLOCK_DIET` says), shadow
/// mismatches.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Census {
    Submitted,
    Completed,
    Failed,
    Standins,
    Missed,
    Withdrawn,
    SealWaitUs,
    RunWaitUs,
    Mismatch,
}

pub(crate) const CENSUS: usize = 9;

pub(crate) const CENSUS_KEYS: [&str; CENSUS] = [
    "as_async_submitted",
    "as_async_completed",
    "as_async_failed",
    "as_async_standins",
    "as_async_missed",
    "as_async_withdrawn",
    "as_async_seal_wait_us",
    "as_async_run_wait_us",
    "as_async_mismatch",
];

static COUNTS: [AtomicU64; CENSUS] = [const { AtomicU64::new(0) }; CENSUS];
static MISMATCHES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note(what: Census, n: u64) {
    if n != 0 {
        COUNTS[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// The census since the last take, in [`CENSUS_KEYS`] order.
pub(crate) fn take_census() -> [u64; CENSUS] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

/// Where a pending pass is settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before the next run.
    Run,
    /// When its command buffer is sealed.
    Seal,
}

/// Settles the pass `state` waits for, if any: `query` asks for the answer
/// of a ticket (`query_pad` in; `done`, `pad` out and the microseconds it
/// waited), the census counts it, and a pass that kept less than its run
/// registered, or whose stand-ins were missed, is a drop.
#[cfg(any(windows, test))]
pub(crate) fn settle_pending(state: &mut RtState, at: Wait, query: impl FnOnce(u32) -> (u32, u32, u64)) {
    let Some(ticket) = state.pending_ticket() else { return };
    let (done, pad, waited_us) = query(ticket.query_pad());
    note(if at == Wait::Seal { Census::SealWaitUs } else { Census::RunWaitUs }, waited_us);
    let answer = Answer::from_query(done, pad);
    let Some((ticket, predicted, settled)) = state.settle_async(answer) else { return };
    note_settled(ticket, predicted, answer, settled);
    use super::metal_direct_indirect::{DropSite, note_drop};
    if settled.keep < predicted {
        note_drop(DropSite::Encode);
    }
    if answer.is_some_and(|a| a.missed != 0) {
        note_drop(DropSite::RtStandin);
    }
}

/// Counts one settled pass.
pub(crate) fn note_settled(ticket: Ticket, predicted: u32, answer: Option<Answer>, settled: Settled) {
    if let Some(a) = answer {
        note(Census::Completed, 1);
        note(Census::Failed, u64::from(a.failed));
        note(Census::Standins, u64::from(a.standins));
        note(Census::Missed, u64::from(a.missed));
    }
    if ticket.ring {
        note(Census::Withdrawn, u64::from(predicted - settled.keep));
    }
    if settled.mismatch {
        note(Census::Mismatch, 1);
        // The 1st, 2nd, 4th, 8th... mismatch of the process warns.
        let seen = MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        if seen.is_power_of_two() {
            tracing::warn!(?answer, predicted, seen, "VICTORY_METAL_ASYNC_AS_ENCODE shadow: the status word differs from the sync reply");
        }
    }
}

/// The census is process-wide: tests that read it take turns.
#[cfg(test)]
pub(crate) static CENSUS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn ring(ticket: u32) -> Ticket {
        Ticket { ticket, ring: true }
    }

    #[test]
    fn modes_parse_as_the_native_side() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("on")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some(" 1\n")), Mode::On);
        assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
        assert_eq!(Mode::parse(Some("Shadow")), Mode::Off);
        assert!(victory_flags::lookup("VICTORY_METAL_ASYNC_AS_ENCODE").is_some());
    }

    #[test]
    fn the_base_pad_carries_no_ticket() {
        assert_eq!(Ticket::from_pad(0), None);
        assert_eq!(Ticket::from_pad(PAD_ASYNC), None, "ticket 0 is never given");
        assert_eq!(Ticket::from_pad(7 << 2 | PAD_QUERY), None);
        assert_eq!(Ticket::from_pad(7 << 2 | PAD_ASYNC), Some(ring(7)));
        assert_eq!(Ticket::from_pad(7 << 2 | PAD_SHADOW), Some(Ticket { ticket: 7, ring: false }));
        assert_eq!(ring(7).query_pad(), 7 << 2 | 3);
    }

    #[test]
    fn a_query_without_an_answer_reads_as_none() {
        // The query's own pad coming back (a proxy that answers nothing).
        assert_eq!(Answer::from_query(0, ring(9).query_pad()), None);
        assert_eq!(Answer::from_query(4, 0), None);
        assert_eq!(Answer::from_query(4, ANSWER), None, "not ready");
        assert_eq!(
            Answer::from_query(2, ANSWER | READY | FAILED | 3 << STANDIN_SHIFT),
            Some(Answer { done: 2, failed: true, standins: 3, missed: 0 })
        );
        // The word's saturated 7-bit counts, as native `vm_as_read` packs them.
        assert_eq!(
            Answer::from_query(1, ANSWER | READY | FAILED | 0x7f << STANDIN_SHIFT | 5 << MISSED_SHIFT),
            Some(Answer { done: 1, failed: true, standins: 0x7f, missed: 5 })
        );
    }

    /// `bug_early_publish`: a ring pass whose word was not read publishes
    /// nothing; the prediction alone is never published.
    #[test]
    fn an_unanswered_ring_pass_publishes_nothing() {
        assert_eq!(settle(ring(1), 4, None), Settled { keep: 0, mismatch: false });
        let failed = Answer { done: 1, failed: true, standins: 1, missed: 0 };
        assert_eq!(settle(ring(1), 4, Some(failed)).keep, 1);
        let all = Answer { done: 4, failed: false, standins: 0, missed: 0 };
        assert_eq!(settle(ring(1), 4, Some(all)).keep, 4);
        // Never more than the run registered.
        assert_eq!(settle(ring(1), 2, Some(all)).keep, 2);
    }

    /// `bug_no_event_barrier`: the pass sits between two barriers, the
    /// consumer's after the pass.
    #[test]
    fn the_pass_is_fenced_on_both_sides() {
        let log = std::cell::RefCell::new(Vec::new());
        let got = fenced(&mut |outside| log.borrow_mut().push(if outside { "barrier" } else { "chain" }), || {
            log.borrow_mut().push("pass");
            5
        });
        assert_eq!(got, 5);
        assert_eq!(*log.borrow(), ["barrier", "pass", "barrier"]);
    }

    /// The daemon's side of one pass as `as_async.h`'s `vm_as_run` does it:
    /// encodes `ok` ops then stops; a top level from there on gets a
    /// stand-in under async, is counted under shadow.
    fn daemon(sent: u32, ok: u32, tops: &[bool]) -> Answer {
        let done = ok.min(sent);
        let failed = done < sent;
        let standins = if failed { (done..sent).filter(|&i| tops[i as usize]).count() as u32 } else { 0 };
        Answer { done, failed, standins, missed: 0 }
    }

    proptest! {
        /// The shadow parity (requirement 4): over a series of passes, the
        /// async decision (the ring pass settled by the word) equals the
        /// sync one (the reply), failures included, and the shadow check
        /// finds no mismatch; a dropped answer is the only one it flags.
        #[test]
        fn shadow_parity_over_a_series(passes in proptest::collection::vec((1u32..12, 0u32..14, proptest::collection::vec(any::<bool>(), 12), any::<bool>()), 1..24)) {
            for (k, (sent, ok, tops, lost)) in passes.into_iter().enumerate() {
                let answer = daemon(sent, ok, &tops);
                let sync_done = ok.min(sent);
                let shadow = settle(Ticket { ticket: k as u32 + 1, ring: false }, sync_done, Some(answer));
                prop_assert_eq!(shadow, Settled { keep: sync_done, mismatch: false });
                let async_ = settle(ring(k as u32 + 1), sent, Some(answer));
                prop_assert_eq!(async_.keep, sync_done);
                prop_assert_eq!(answer.failed, sync_done < sent);
                if lost {
                    let unanswered = settle(Ticket { ticket: 1, ring: false }, sync_done, None);
                    prop_assert!(unanswered.mismatch);
                    prop_assert_eq!(settle(ring(1), sent, None).keep, 0);
                }
            }
        }
    }

    #[test]
    fn a_shadow_answer_that_differs_is_a_mismatch() {
        let shadow = Ticket { ticket: 3, ring: false };
        assert!(settle(shadow, 3, Some(Answer { done: 2, failed: true, standins: 0, missed: 0 })).mismatch);
        assert!(!settle(shadow, 2, Some(Answer { done: 2, failed: true, standins: 1, missed: 0 })).mismatch);
    }

    #[test]
    fn the_census_counts_and_resets() {
        let _guard = CENSUS_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = take_census();
        let answer = Answer { done: 1, failed: true, standins: 2, missed: 1 };
        note(Census::Submitted, 1);
        note_settled(ring(1), 3, Some(answer), settle(ring(1), 3, Some(answer)));
        let got = take_census();
        assert_eq!(got[Census::Submitted as usize], 1);
        assert_eq!(got[Census::Completed as usize], 1);
        assert_eq!(got[Census::Failed as usize], 1);
        assert_eq!(got[Census::Standins as usize], 2);
        assert_eq!(got[Census::Missed as usize], 1);
        assert_eq!(got[Census::Withdrawn as usize], 2);
        assert_eq!(take_census(), [0; CENSUS]);
        assert_eq!(CENSUS_KEYS[Census::Missed as usize], "as_async_missed");
        assert_eq!(CENSUS_KEYS[Census::Mismatch as usize], "as_async_mismatch");
    }
}
