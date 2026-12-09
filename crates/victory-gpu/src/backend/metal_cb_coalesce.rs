//! `VICTORY_METAL_CB_COALESCE_V2` (W12-204, off by default, but on whatever
//! it says while `VICTORY_METAL_CB_BUBBLE_CUT` is, and that is on by
//! default: roll back with `CB_BUBBLE_CUT=0`): fewer native
//! command buffers per frame from the commits a held line's head forces.
//!
//! The submit thread commits the open command buffer before every CPU write,
//! CPU copy and fence signal at the head of a held guest line
//! (`queue::drain_lines`, `cb_forced_held_*`), whatever the line's own
//! work is. Two of those commits order nothing:
//!
//! - The line's newest submission is committed already (its serial is at
//!   most `latest_submission()`): the open buffer holds only other queues'
//!   work. A signal attaches to that committed flight (`signal_after`); a
//!   write or copy that does not go to the completion worker runs or blocks
//!   on that flight alone. The commit is skipped ([`Cut::Skip`]).
//! - A signal whose work is in the open buffer (the line's serial is the
//!   open buffer's reserved one): the signal is parked on that serial
//!   ([`Cut::Park`]) and the commit adopts it into the flight it makes, so
//!   it fires when every earlier command of the line has run, as before,
//!   never sooner. The buffer keeps coalescing until its own due commit
//!   (age, encoder cap, present) or until something waits for the signal:
//!   a CPU poll or event wait on the fence, a blocking fence wait, another
//!   line's fence wait, a wait for the reserved serial. Each waiter commits
//!   the buffer at once ([`request_flush`]: a non-blocking try for the
//!   native state, else a nudge of the submit thread, which commits at its
//!   next turn; an encode holding the state commits at its end). A CPU
//!   waiter registers first and then looks for a parked signal (under the
//!   parked lock); the parker parks first and then looks for a registered
//!   waiter (`fence::awaited`, under the fence's lock), committing for one:
//!   whichever comes second sees the other.
//!
//! A guest that polls the fence value straight from memory (its GPU
//! address) is no waiter: its parked signal fires at the buffer's own due
//! commit, at most `VICTORY_METAL_OPEN_CB_AGE_US` after its work was encoded.
//!
//! Every other commit stays: a memory wait (its producer may be in the open
//! buffer), a write or copy the completion worker takes (`write_after`
//! refuses while a buffer is open), and one whose own work is open.
//!
//! - `off`: nothing changes.
//! - `shadow`: every commit still happens; the skips and parks it would make
//!   are counted.
//! - `1`, `on`, `true`: skips and parks. Any other value is `off`.
//!
//! Both log a `[MetalCbCoalesceV2]` line per frame while
//! `VICTORY_METAL_FRAME_PROFILE` is on: the decisions at line heads and the
//! reason of every native commit (`split_*`). The formal model and its
//! mutations: `scripts/formal/cb_coalesce_v2/check.py`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    /// Count what would be skipped or parked; every commit still happens.
    Shadow,
    On,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            // Unset, `0`/`off`/`false`, or anything unknown (a typo stays off).
            _ => Self::Off,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

pub(crate) fn effective_mode(v2: Mode, v3: super::metal_cb_coalesce_v3::Mode) -> Mode {
    if v3 == super::metal_cb_coalesce_v3::Mode::On {
        Mode::On
    } else {
        v2
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    let v2 = *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_CB_COALESCE_V2").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.name(), "VICTORY_METAL_CB_COALESCE_V2");
        }
        mode
    });
    if super::metal_cb_overlap::bubble_cut_active() {
        if v2 != Mode::On {
            static OVERRIDDEN: std::sync::Once = std::sync::Once::new();
            OVERRIDDEN.call_once(|| {
                tracing::warn!(asked = v2.name(),
                    "VICTORY_METAL_CB_COALESCE_V2 runs on under VICTORY_METAL_CB_BUBBLE_CUT; set CB_BUBBLE_CUT=0 to turn it off");
            });
        }
        return Mode::On;
    }
    effective_mode(v2, super::metal_cb_coalesce_v3::mode())
}

/// What stands at the head of a held line and asks for the open buffer's commit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Front {
    /// A wait for a memory value.
    Value,
    /// A CPU write (a value, a timestamp).
    Write,
    /// A CPU copy.
    Copy,
    /// A fence signal after the line's GPU work.
    Signal,
}

/// The line at its head, for [`decide`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Head {
    pub(crate) front: Front,
    /// The line's newest submission (`Queue::metal_submission`).
    pub(crate) serial: u64,
    /// `latest_submission()`: the newest committed serial.
    pub(crate) latest: u64,
    /// A write or copy may go to the completion worker (`front_step` calls
    /// `write_after`, which refuses while a buffer is open).
    pub(crate) attaches: bool,
}

/// Why the open buffer is committed at a line's head.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Need {
    /// A memory wait: its producer may be in the open buffer.
    Value,
    /// A write or copy the completion worker may take: it attaches only
    /// with no buffer open.
    Attach,
    /// The line's own work is in the open buffer.
    Own,
}

/// What a line's head does with the open buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Cut {
    /// Commit it now.
    Commit(Need),
    /// Its commit orders nothing the head does.
    Skip,
    /// A signal of the open buffer's own work: parked on its reserved serial.
    Park,
}

/// The rule, before the mode: what a line's head needs of the open buffer.
pub(crate) fn decide(head: Head) -> Cut {
    let committed = head.serial <= head.latest;
    match head.front {
        Front::Value => Cut::Commit(Need::Value),
        Front::Signal if committed => Cut::Skip,
        Front::Signal => Cut::Park,
        Front::Write | Front::Copy if !committed => Cut::Commit(Need::Own),
        Front::Write | Front::Copy if head.attaches => Cut::Commit(Need::Attach),
        Front::Write | Front::Copy => Cut::Skip,
    }
}

/// What the head does under `mode`: [`decide`] when on, a commit otherwise
/// (shadow counts the rule's outcome).
pub(crate) fn applied(mode: Mode, cut: Cut) -> Cut {
    match (mode, cut) {
        (Mode::On, cut) => cut,
        (_, Cut::Commit(need)) => Cut::Commit(need),
        (_, Cut::Skip | Cut::Park) => Cut::Commit(Need::Own),
    }
}

/// Fence signals parked on an open buffer's reserved serial, in arrival
/// order. The runtime keeps one under the flights lock's order: parked and
/// adopted only with the flights lock held, so a commit (which makes the
/// flight and bumps `last` under that lock) never misses one.
pub(crate) struct Parked<S> {
    entries: Vec<(u64, usize, u64, S)>,
}

impl<S> Default for Parked<S> {
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

impl<S> Parked<S> {
    pub(crate) fn park(&mut self, serial: u64, fence: usize, value: u64, signal: S) {
        self.entries.push((serial, fence, value, signal));
    }

    /// The signals a flight of `serial` carries: every parked one at or
    /// before it, in order.
    pub(crate) fn adopt(&mut self, serial: u64) -> Vec<(usize, u64, S)> {
        let mut adopted = Vec::new();
        let mut kept = Vec::with_capacity(self.entries.len());
        for (at, fence, value, signal) in self.entries.drain(..) {
            if at <= serial { adopted.push((fence, value, signal)) } else { kept.push((at, fence, value, signal)) }
        }
        self.entries = kept;
        adopted
    }

    /// Whether a parked signal moves `fence` past `above`.
    pub(crate) fn waits_on(&self, fence: usize, above: u64) -> bool {
        self.entries.iter().any(|&(_, f, value, _)| f == fence && value > above)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Every parked signal, for a buffer that will never be committed.
    pub(crate) fn orphans(&mut self) -> Vec<S> {
        self.entries.drain(..).map(|(_, _, _, signal)| signal).collect()
    }
}

/// Who asked for the open buffer's commit to release a parked signal.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Waiter {
    /// `GetCompletedValue` below a parked value.
    Poll,
    /// `SetEventOnCompletion` with an event or a blocking wait.
    Event,
    /// Another line's fence wait.
    Queue,
}

#[derive(Clone, Copy)]
enum Count {
    Heads,
    CommitValue,
    CommitAttach,
    CommitOwn,
    SkipSignal,
    SkipCpu,
    ParkSignal,
    Adopted,
    Orphaned,
    WaiterPoll,
    WaiterEvent,
    WaiterQueue,
    FlushDirect,
    FlushNudge,
    SplitAge,
    SplitFull,
    SplitForced,
    SplitOther,
}

const COUNTS: usize = 18;
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Forced commits by `ForcedBy` site (`forced_names`), this frame.
const SITES: usize = 16;
static FORCED_SITES: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static SITE_NAMES: [OnceLock<&'static str>; SITES] = [const { OnceLock::new() }; SITES];

fn add(count: Count, n: u64) {
    COUNTERS[count as usize].fetch_add(n, Ordering::Relaxed);
}

/// One line head's decision under `mode`, counted; returns what to do.
pub(crate) fn note_head(mode: Mode, head: Head) -> Cut {
    let cut = decide(head);
    add(Count::Heads, 1);
    add(match cut {
        Cut::Commit(Need::Value) => Count::CommitValue,
        Cut::Commit(Need::Attach) => Count::CommitAttach,
        Cut::Commit(Need::Own) => Count::CommitOwn,
        Cut::Skip if head.front == Front::Signal => Count::SkipSignal,
        Cut::Skip => Count::SkipCpu,
        Cut::Park => Count::ParkSignal,
    }, 1);
    applied(mode, cut)
}

/// Why a native command buffer was committed: `site` names a forced one's
/// caller (`ForcedBy`, by index and name).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Split {
    Age,
    Full,
    Forced { site: usize, name: &'static str },
    Other,
}

pub(crate) fn note_split(split: Split) {
    if mode() == Mode::Off { return; }
    add(match split {
        Split::Age => Count::SplitAge,
        Split::Full => Count::SplitFull,
        Split::Forced { .. } => Count::SplitForced,
        Split::Other => Count::SplitOther,
    }, 1);
    if let Split::Forced { site, name } = split && site < SITES {
        let _ = SITE_NAMES[site].set(name);
        FORCED_SITES[site].fetch_add(1, Ordering::Relaxed);
    }
}

/// The frame's line, counters reset; `None` while the switch is off.
pub(crate) fn take_line(frame: u64) -> Option<String> {
    let mode = mode();
    if mode == Mode::Off { return None; }
    let [heads, commit_value, commit_attach, commit_own, skip_signal, skip_cpu, park, adopted, orphaned,
        poll, event, queue, direct, nudge, age, full, forced, other] =
        std::array::from_fn::<u64, COUNTS, _>(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    let mut sites = String::new();
    for (site, count) in FORCED_SITES.iter().enumerate() {
        let n = count.swap(0, Ordering::Relaxed);
        if n != 0 {
            let name = SITE_NAMES[site].get().copied().unwrap_or("site");
            sites.push_str(&format!(" split_forced_{name}={n}"));
        }
    }
    Some(format!(
        "[MetalCbCoalesceV2] frame={frame} mode={} splits={} split_age={age} split_full={full} split_forced={forced} \
         split_other={other}{sites} heads={heads} commit_value={commit_value} commit_attach={commit_attach} \
         commit_own={commit_own} skip_signal={skip_signal} skip_cpu={skip_cpu} park_signal={park} adopted={adopted} \
         orphaned={orphaned} waiter_poll={poll} waiter_event={event} waiter_queue={queue} flush_direct={direct} \
         flush_nudge={nudge} parked_now={}",
        mode.name(),
        age + full + forced + other,
        PARKED_LEN.load(Ordering::Relaxed),
    ))
}

/// Parked signals now: a lock-free check for the fence hot paths.
static PARKED_LEN: AtomicUsize = AtomicUsize::new(0);
/// A waiter asked for the open buffer's commit; cleared once nothing is parked.
static FLUSH_REQUESTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn parked_any() -> bool {
    PARKED_LEN.load(Ordering::Acquire) != 0
}

/// Whether a commit is owed to a waiter, cleared: the encode holding the
/// native state commits at its end, the submit thread at its next turn.
pub(crate) fn take_flush_request() -> bool {
    FLUSH_REQUESTED.swap(false, Ordering::AcqRel) && parked_any()
}

#[cfg(windows)]
pub(crate) use live::*;

#[cfg(windows)]
mod live {
    use super::*;
    use crate::fence::MetalSignal;
    use std::sync::Mutex;

    /// Lock order: the flights lock, then this one; a waiter takes only this one.
    static PARKED: Mutex<Parked<MetalSignal>> = Mutex::new(Parked { entries: Vec::new() });

    fn parked() -> std::sync::MutexGuard<'static, Parked<MetalSignal>> {
        PARKED.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Parks `signal` on the open buffer's reserved `serial`. The caller
    /// holds the flights lock and found no flight of `serial` committed.
    pub(crate) fn park(serial: u64, fence: usize, value: u64, signal: MetalSignal) {
        let mut parked = parked();
        parked.park(serial, fence, value, signal);
        PARKED_LEN.store(parked.len(), Ordering::Release);
    }

    /// The parked signals the flight of `serial` takes. The caller holds the
    /// flights lock while it makes that flight.
    pub(crate) fn adopt(serial: u64) -> Vec<(usize, u64, MetalSignal)> {
        if !parked_any() { return Vec::new(); }
        let mut parked = parked();
        let adopted = parked.adopt(serial);
        PARKED_LEN.store(parked.len(), Ordering::Release);
        if parked.len() == 0 { FLUSH_REQUESTED.store(false, Ordering::Release); }
        add(Count::Adopted, adopted.len() as u64);
        adopted
    }

    /// A buffer that will never be committed (shutdown, a refused commit):
    /// its parked signals complete now, as `signal_after` completes one
    /// with no flight to attach to.
    pub(crate) fn release_orphans() {
        if !parked_any() { return; }
        let orphans = {
            let mut parked = parked();
            let orphans = parked.orphans();
            PARKED_LEN.store(0, Ordering::Release);
            orphans
        };
        add(Count::Orphaned, orphans.len() as u64);
        for signal in orphans {
            signal.complete();
        }
    }

    /// Whether a parked signal moves `fence` past `above`; counted by
    /// `waiter` when one does.
    pub(crate) fn waits_on(fence: usize, above: u64, waiter: Waiter) -> bool {
        if !parked_any() || !parked().waits_on(fence, above) { return false; }
        add(match waiter {
            Waiter::Poll => Count::WaiterPoll,
            Waiter::Event => Count::WaiterEvent,
            Waiter::Queue => Count::WaiterQueue,
        }, 1);
        true
    }

    /// `fence` is waited for past `above`: if a parked signal moves it
    /// there, the open buffer is committed now.
    pub(crate) fn wake_for_fence(fence: usize, above: u64, waiter: Waiter) -> bool {
        let waits = waits_on(fence, above, waiter);
        if waits { request_flush(); }
        waits
    }

    /// Commits the open buffer for a waiter without ever blocking on the
    /// native state: directly when it is free, else by the submit thread
    /// (nudged) or by the encode that holds it (at its end).
    pub(crate) fn request_flush() {
        FLUSH_REQUESTED.store(true, Ordering::Release);
        if super::super::metal_render::try_flush_open_for_waiter() {
            add(Count::FlushDirect, 1);
        } else {
            add(Count::FlushNudge, 1);
            crate::queue::nudge_open_flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(front: Front, serial: u64, latest: u64, attaches: bool) -> Head {
        Head { front, serial, latest, attaches }
    }

    #[test]
    fn the_switch_is_off_unless_set() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("FALSE")] {
            assert_eq!(Mode::parse(off), Mode::Off, "{off:?}");
        }
        // A typo never turns the lever on.
        for unknown in [Some("shdow"), Some("2"), Some("yes"), Some("count")] {
            assert_eq!(Mode::parse(unknown), Mode::Off, "{unknown:?}");
        }
        assert_eq!(Mode::parse(Some(" Shadow ")), Mode::Shadow);
        for on in [Some("1"), Some("on"), Some("TRUE")] {
            assert_eq!(Mode::parse(on), Mode::On, "{on:?}");
        }
    }

    #[test]
    fn a_memory_wait_always_commits() {
        assert_eq!(decide(head(Front::Value, 3, 5, false)), Cut::Commit(Need::Value));
        assert_eq!(decide(head(Front::Value, 6, 5, true)), Cut::Commit(Need::Value));
    }

    #[test]
    fn a_signal_skips_behind_a_committed_flight_and_parks_on_the_open_buffer() {
        assert_eq!(decide(head(Front::Signal, 5, 5, false)), Cut::Skip);
        assert_eq!(decide(head(Front::Signal, 0, 5, false)), Cut::Skip);
        assert_eq!(decide(head(Front::Signal, 6, 5, false)), Cut::Park);
    }

    #[test]
    fn a_cpu_op_commits_its_own_open_work_or_an_attach() {
        for front in [Front::Write, Front::Copy] {
            assert_eq!(decide(head(front, 6, 5, false)), Cut::Commit(Need::Own));
            assert_eq!(decide(head(front, 6, 5, true)), Cut::Commit(Need::Own));
            assert_eq!(decide(head(front, 5, 5, true)), Cut::Commit(Need::Attach));
            assert_eq!(decide(head(front, 4, 5, false)), Cut::Skip);
        }
    }

    #[test]
    fn only_on_skips_or_parks() {
        for cut in [Cut::Skip, Cut::Park] {
            assert!(matches!(applied(Mode::Off, cut), Cut::Commit(_)));
            assert!(matches!(applied(Mode::Shadow, cut), Cut::Commit(_)));
            assert_eq!(applied(Mode::On, cut), cut);
        }
        assert_eq!(applied(Mode::On, Cut::Commit(Need::Value)), Cut::Commit(Need::Value));
    }

    #[test]
    fn a_flight_adopts_every_signal_parked_at_or_before_its_serial() {
        let mut parked = Parked::default();
        parked.park(6, 1, 10, 'a');
        parked.park(6, 2, 3, 'b');
        parked.park(7, 1, 11, 'c');
        assert!(parked.waits_on(1, 10));
        assert!(!parked.waits_on(2, 3));
        assert!(parked.waits_on(2, 2));
        assert!(!parked.waits_on(3, 0));
        assert_eq!(parked.adopt(5), vec![]);
        assert_eq!(parked.adopt(6), vec![(1, 10, 'a'), (2, 3, 'b')]);
        assert_eq!(parked.len(), 1);
        assert_eq!(parked.orphans(), vec!['c']);
        assert_eq!(parked.len(), 0);
    }

    #[test]
    fn v3_on_implies_v2_on_and_v3_off_or_shadow_leaves_v2_untouched() {
        use super::super::metal_cb_coalesce_v3::Mode as V3;
        for v2 in [Mode::Off, Mode::Shadow, Mode::On] {
            assert_eq!(effective_mode(v2, V3::Off), v2);
            assert_eq!(effective_mode(v2, V3::Shadow), v2);
            assert_eq!(effective_mode(v2, V3::On), Mode::On);
        }
    }

    #[test]
    fn a_flush_request_lapses_with_nothing_parked() {
        FLUSH_REQUESTED.store(true, Ordering::Release);
        assert!(!take_flush_request());
        assert!(!FLUSH_REQUESTED.load(Ordering::Acquire));
    }
}
