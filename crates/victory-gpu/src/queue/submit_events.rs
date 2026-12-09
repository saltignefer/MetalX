//! Event-driven sleep of the Metal submit thread and the counters that show it work.
//!
//! The thread sleeps until a packet arrives, a producer nudges it, or a
//! command buffer completes. It sets a timer for the open command buffer's
//! age limit, and keeps the old 2 ms poll while a queue holds work that only
//! a write nothing signals can release (a title CPU write, a shader write).
#![cfg_attr(not(windows), allow(dead_code))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Wake causes the mailbox records ([`super::SubmitMailbox::wake_by`]).
pub(super) const NUDGE: u8 = 1;
pub(super) const COMPLETION: u8 = 2;

/// The old tick: the poll while held work has nothing to complete on the GPU.
pub(super) const POLL: Duration = Duration::from_millis(2);
/// The longest sleep: bounds a wake that was missed.
pub(super) const SAFETY: Duration = Duration::from_millis(50);

/// Why a timed sleep ends when nothing wakes the thread first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Timer {
    /// The open command buffer reaches its age limit.
    Deadline,
    Poll,
    Safety,
}

/// How long the submit thread may sleep. `open_due_in`: time until the open
/// command buffer must be committed. `held`: a queue holds work. `gpu_busy`:
/// a command buffer is still to complete, and its completion wakes the
/// thread. `blocked`: the fronts the latest drain stopped at. `retiring`:
/// a reclaim is pending, which the old tick retried.
pub(super) fn sleep_for(open_due_in: Option<Duration>, held: bool, gpu_busy: bool, blocked: u8, retiring: bool) -> (Duration, Timer) {
    let (limit, timer) = if retiring || held && !(gpu_busy && completion_releases(blocked)) {
        (POLL, Timer::Poll)
    } else {
        (SAFETY, Timer::Safety)
    };
    match open_due_in {
        Some(due) if due <= limit => (due, Timer::Deadline),
        _ => (limit, timer),
    }
}

/// What woke the submit thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Woke {
    Push,
    Nudge,
    Completion,
    Timer(Timer),
}

/// A packet wins over a recorded wake, a completion over a nudge.
pub(super) fn woke(item: bool, causes: u8, timer: Timer) -> Woke {
    if item { Woke::Push }
    else if causes & COMPLETION != 0 { Woke::Completion }
    else if causes & NUDGE != 0 { Woke::Nudge }
    else { Woke::Timer(timer) }
}

/// When the latest completion woke the submit thread, in ns after `ORIGIN` (0: none yet).
static COMPLETION_WAKE: AtomicU64 = AtomicU64::new(0);
static ORIGIN: OnceLock<Instant> = OnceLock::new();

fn now_ns() -> u64 {
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

pub(super) fn mark_completion_wake() {
    COMPLETION_WAKE.store(now_ns(), Ordering::Relaxed);
}

/// The time since the latest completion wake. Several completions before the
/// thread runs: from the last one.
pub(super) fn since_completion_wake() -> Option<Duration> {
    let at = COMPLETION_WAKE.load(Ordering::Relaxed);
    (at != 0).then(|| Duration::from_nanos(now_ns().saturating_sub(at)))
}

/// The latest flight whose CPU writes command buffers begun from now on must
/// wait for, and the latest one the completion worker has written and
/// signaled.
#[derive(Default)]
pub(crate) struct AfterMark {
    needed: AtomicU64,
    done: AtomicU64,
}

impl AfterMark {
    pub(crate) fn attach(&self, serial: u64) {
        self.needed.fetch_max(serial, Ordering::AcqRel);
    }

    /// Whether an op may be attached to the flight `serial`: one was
    /// attached to it or a later flight. A hint; attaches race it.
    pub(crate) fn attached_since(&self, serial: u64) -> bool {
        self.needed.load(Ordering::Acquire) >= serial
    }

    /// After the writes of `serial` and the event signal.
    pub(crate) fn done(&self, serial: u64) {
        self.done.fetch_max(serial, Ordering::AcqRel);
    }

    /// The newest flight whose writes the completion worker ran and signaled.
    pub(crate) fn completed(&self) -> u64 {
        self.done.load(Ordering::Acquire)
    }

    /// The event value a buffer begun now waits for; `None` when every
    /// attached write is done.
    pub(crate) fn wait_for(&self) -> Option<u64> {
        let needed = self.needed.load(Ordering::Acquire);
        (needed > self.done.load(Ordering::Acquire)).then_some(needed)
    }
}

/// What the front of a held line waits for when a drain stops at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Block {
    /// A memory value whose latest producer on the GPU writes another value.
    ValueRecorded,
    /// A memory value with no producer on record: a shader or the CPU writes it.
    ValueUnrecorded,
    /// A timestamp the CPU writes after the queue's GPU work.
    WriteTimestamp,
    /// A value the CPU writes after the queue's GPU work.
    WriteValue,
    /// A CPU copy after the queue's GPU work.
    Copy,
    /// A fence that has not reached its value.
    Fence,
}

impl Block {
    pub(super) const ALL: [Self; 6] = [
        Self::ValueRecorded, Self::ValueUnrecorded, Self::WriteTimestamp, Self::WriteValue, Self::Copy, Self::Fence,
    ];

    const fn bit(self) -> u8 { 1 << self as u8 }
}

/// Whether the completion of the GPU work in flight releases every front in
/// `blocked`: CPU writes and copies behind their queue's own submission.
/// A value or fence can also wait for a title CPU write, which nothing signals.
pub(super) fn completion_releases(blocked: u8) -> bool {
    const BY_COMPLETION: u8 = Block::WriteTimestamp.bit() | Block::WriteValue.bit() | Block::Copy.bit();
    blocked != 0 && blocked & !BY_COMPLETION == 0
}

/// The kinds of front the latest drain pass stopped at.
static BLOCKED: AtomicU8 = AtomicU8::new(0);

/// A drain pass starts: what it stops at replaces what the last one did.
pub(super) fn drain_pass() {
    BLOCKED.store(0, Ordering::Relaxed);
}

pub(super) fn note_block(block: Block) {
    BLOCKED.fetch_or(block.bit(), Ordering::Relaxed);
}

pub(super) fn blocked() -> u8 {
    BLOCKED.load(Ordering::Relaxed)
}

pub(super) fn blocks(mask: u8) -> impl Iterator<Item = Block> {
    Block::ALL.into_iter().filter(move |b| mask & b.bit() != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::SubmitMailbox;
    use std::sync::Arc;

    fn mask(blocks: &[Block]) -> u8 {
        blocks.iter().fold(0, |mask, b| mask | b.bit())
    }

    #[test]
    fn sleeps_long_only_when_a_completion_releases_what_is_held() {
        let write = mask(&[Block::WriteTimestamp, Block::Copy]);
        assert_eq!(sleep_for(None, true, true, write, false), (SAFETY, Timer::Safety));
        assert_eq!(sleep_for(None, false, false, 0, false), (SAFETY, Timer::Safety));
        assert_eq!(sleep_for(None, false, true, 0, false), (SAFETY, Timer::Safety));
        // Nothing in flight to complete.
        assert_eq!(sleep_for(None, true, false, write, false), (POLL, Timer::Poll));
    }

    #[test]
    fn keeps_polling_for_fronts_a_title_cpu_write_may_release() {
        for block in [Block::ValueRecorded, Block::ValueUnrecorded, Block::Fence] {
            assert_eq!(sleep_for(None, true, true, mask(&[block]), false), (POLL, Timer::Poll), "{block:?}");
            assert_eq!(sleep_for(None, true, true, mask(&[block, Block::WriteValue]), false), (POLL, Timer::Poll), "{block:?}");
        }
        // Held with no drain stop on record: no event is known to come.
        assert_eq!(sleep_for(None, true, true, 0, false), (POLL, Timer::Poll));
    }

    #[test]
    fn a_pending_reclaim_keeps_the_poll() {
        assert_eq!(sleep_for(None, false, false, 0, true), (POLL, Timer::Poll));
        assert_eq!(sleep_for(None, true, true, mask(&[Block::Copy]), true), (POLL, Timer::Poll));
    }

    #[test]
    fn the_open_buffer_deadline_cuts_the_sleep_short() {
        let due = Duration::from_micros(700);
        assert_eq!(sleep_for(Some(due), true, true, mask(&[Block::Copy]), false), (due, Timer::Deadline));
        assert_eq!(sleep_for(Some(due), true, false, 0, false), (due, Timer::Deadline));
        assert_eq!(sleep_for(Some(Duration::ZERO), false, false, 0, false), (Duration::ZERO, Timer::Deadline));
        assert_eq!(sleep_for(Some(Duration::from_secs(1)), true, false, 0, false), (POLL, Timer::Poll));
    }

    #[test]
    fn a_completion_wakes_a_long_sleep_at_once_and_names_itself() {
        let mailbox: Arc<SubmitMailbox<u32>> = Arc::new(SubmitMailbox::new());
        let waker = Arc::clone(&mailbox);
        let (asleep, sleeping) = std::sync::mpsc::channel();
        let wake = std::thread::spawn(move || {
            sleeping.recv().unwrap();
            waker.wake_by(COMPLETION);
        });
        let start = Instant::now();
        let (item, done, causes) = mailbox.pop_caused(Some(Duration::from_secs(30)), |idle| {
            assert!(idle);
            asleep.send(()).unwrap();
        });
        wake.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_eq!((item, done), (None, false));
        assert_eq!(woke(false, causes, Timer::Safety), Woke::Completion);
    }

    #[test]
    fn wake_causes_accumulate_until_the_next_pop_and_a_packet_wins() {
        let mailbox: SubmitMailbox<u32> = SubmitMailbox::new();
        mailbox.wake_by(NUDGE);
        mailbox.wake_by(COMPLETION);
        let (item, _, causes) = mailbox.pop_caused(Some(Duration::ZERO), |_| {});
        assert_eq!((item, woke(false, causes, Timer::Poll)), (None, Woke::Completion));
        let (_, _, causes) = mailbox.pop_caused(Some(Duration::ZERO), |_| {});
        assert_eq!(woke(false, causes, Timer::Poll), Woke::Timer(Timer::Poll));
        mailbox.wake_by(NUDGE);
        assert!(mailbox.push(7, false));
        let (item, _, causes) = mailbox.pop_caused(Some(Duration::ZERO), |_| {});
        assert_eq!(item, Some((7, false)));
        assert_eq!(woke(true, causes, Timer::Poll), Woke::Push);
        assert_eq!(woke(false, causes, Timer::Poll), Woke::Nudge);
    }

    #[test]
    fn buffers_wait_for_the_latest_attached_write_until_it_is_done() {
        let mark = AfterMark::default();
        assert_eq!(mark.wait_for(), None);
        mark.attach(5);
        assert_eq!(mark.wait_for(), Some(5));
        mark.done(3);
        assert_eq!(mark.wait_for(), Some(5));
        mark.attach(4);
        assert_eq!(mark.wait_for(), Some(5));
        mark.done(5);
        assert_eq!(mark.wait_for(), None);
        mark.attach(9);
        assert_eq!(mark.wait_for(), Some(9));
    }

    #[test]
    fn the_latest_drain_pass_names_the_fronts_it_stopped_at() {
        drain_pass();
        note_block(Block::WriteTimestamp);
        note_block(Block::ValueUnrecorded);
        note_block(Block::WriteTimestamp);
        assert_eq!(blocks(blocked()).collect::<Vec<_>>(), [Block::ValueUnrecorded, Block::WriteTimestamp]);
        assert_eq!(blocks(blocked()).count(), 2);
        drain_pass();
        note_block(Block::Copy);
        assert_eq!(blocks(blocked()).collect::<Vec<_>>(), [Block::Copy]);
    }
}
