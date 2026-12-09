//! Title threads waiting for the Metal submit thread
//! (`VICTORY_METAL_HELD_SYNC`, off by default).
//!
//! With the submit thread on, two title calls wait for it today:
//! - `CopyPageMappingsBatchX` drains every queue first
//!   (`release_held_sync`): whatever every queue was given before is
//!   encoded before the pages change;
//! - a release of direct title memory (`queue_direct_release`) runs on the
//!   submit thread, behind everything given before.
//!
//! The switch:
//! - `shadow`: each call decides whether it could skip the wait, waits as
//!   before anyway, and while it waits checks whether the submit thread
//!   reads the call's pages in place (`crate::watch` readers) or runs a
//!   held CPU write or copy over them: such a touch is a violation, a read
//!   the skip would have reordered;
//! - `on`: the calls that may skip do not wait;
//! - `strict`: page mappings skip only as releases do, when nothing at all
//!   is queued, held or being processed (the conservative rule);
//! - `range` (L6a): a page mapping skips only when no queued, held or
//!   encoding item of any queue reads or holds a CPU write or copy over the
//!   pages it changes ([`PendingVa`]). An item whose addresses are resolved
//!   only when it is encoded (Metal commands: descriptor heaps, guest
//!   wrappers, `GuestMiss` retries, presents, fences) counts as reading
//!   every page, and the call waits as off does. A mapping that skips is
//!   checked and run under one gate that queuing an item also takes
//!   ([`RangeSync::skip_or`]), so no item is queued between them. A
//!   mapping that waits drains and then maps with the gate released, as
//!   off does: the atomicity holds for skips only. Releases wait as off.
//!
//! `shadow` also makes the `range` decision, counts it and checks it
//! during the wait (`held_sync_range_violations`).
//!
//! In every mode but off, `quiet` counts the calls made with nothing
//! queued at all (what `strict` would skip).
//!
//! A page mapping skips when its own queue has nothing queued, held or
//! being encoded: the call keeps its place in its queue's order, as the
//! console's queue method does; work other queues were given earlier is
//! not waited for (the console does not order it either). A release skips
//! only when nothing at all is queued, held or being processed, and then
//! runs on the calling thread, as without the submit thread.
//!
//! Counters, per title `PresentX`: `held-sync` lines with skips, waits,
//! the waits' time and why each wait was left.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
    Strict,
    Range,
}

pub(crate) fn parse(value: Option<&str>) -> Result<Mode, String> {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(Mode::Off),
        Some("shadow") => Ok(Mode::Shadow),
        Some("1" | "on") => Ok(Mode::On),
        Some("strict") => Ok(Mode::Strict),
        Some("range") => Ok(Mode::Range),
        Some(other) => Err(format!("VICTORY_METAL_HELD_SYNC={other}: expected off, shadow, on, strict or range")),
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(victory_flags::flag_var!("VICTORY_METAL_HELD_SYNC").as_deref()).unwrap_or_else(|error| {
            tracing::warn!(%error, "held sync: switch ignored");
            Mode::Off
        });
        if mode != Mode::Off { tracing::info!(?mode, "held sync: title page mappings and releases wait only for what can read them"); }
        mode
    })
}

/// Whether queued items register what they read ([`Ticket`]): `range`
/// decides by it, `shadow` counts the decision.
pub(crate) fn tracks_range(mode: Mode) -> bool {
    matches!(mode, Mode::Shadow | Mode::Range)
}

/// A title call that waits for the submit thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    PageMap = 0,
    Release,
}

/// Why a call waited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// The page mapping named no queue.
    NoQueue = 0,
    /// Its queue has packets or a present in the submit mailbox.
    OwnQueued,
    /// Its queue's line holds packets.
    OwnHeld,
    /// The submit thread is running a packet of its queue's line.
    OwnEncoding,
    /// The mailbox holds items (a release).
    Mailbox,
    /// A queue's line holds packets (a release).
    Lines,
    /// The submit thread is processing an item (a release).
    SubmitBusy,
}

const LEFT: usize = 7;
const LEFT_NAMES: [&str; LEFT] = ["no_queue", "own_queued", "own_held", "own_encoding", "mailbox", "lines", "submit_busy"];

/// Per site: skipped, would skip (shadow), waited, waited us, violations
/// (shadow), quiet calls, one count per [`Left`], then the `range`
/// decisions (page mappings, `range` and `shadow` only): skips, waits by
/// [`RangeWait`], and shadow violations of the skips; then the page
/// mappings' wait time split by that decision ([`page_map_waited`]).
const FIRST_LEFT: usize = 6;
const RANGE_SKIP: usize = FIRST_LEFT + LEFT;
const FIRST_RANGE_WAIT: usize = RANGE_SKIP + 1;
const RANGE_WAITS: usize = 3;
const RANGE_VIOLATIONS: usize = FIRST_RANGE_WAIT + RANGE_WAITS;
/// Time queuing items waited for the gate a skipped mapping held.
const RANGE_GATE_WAIT_US: usize = RANGE_VIOLATIONS + 1;
/// Wait time of the calls the `range` decision let skip: the shadow watch
/// saw the submit thread touch their pages (`violating`) or not (`clean`);
/// then of the calls it made wait, by [`RangeWait`].
const RANGE_WAIT_US_VIOLATING: usize = RANGE_GATE_WAIT_US + 1;
const RANGE_WAIT_US_CLEAN: usize = RANGE_WAIT_US_VIOLATING + 1;
const FIRST_RANGE_WAIT_US: usize = RANGE_WAIT_US_CLEAN + 1;
const SLOTS: usize = FIRST_RANGE_WAIT_US + RANGE_WAITS;
const RANGE_WAIT_US_NAMES: [&str; 2 + RANGE_WAITS] = [
    "held_sync_range_wait_us_violating", "held_sync_range_wait_us_clean", "held_sync_range_wait_us_pending",
    "held_sync_range_wait_us_held", "held_sync_range_wait_us_dynamic",
];
const RANGE_NAMES: [&str; 1 + RANGE_WAITS + 2] = [
    "held_sync_range_skip", "held_sync_range_wait_pending", "held_sync_range_wait_held", "held_sync_range_wait_dynamic",
    "held_sync_range_violations", "held_sync_range_gate_wait_us",
];
const SKIPPED: usize = 0;
const WOULD: usize = 1;
const WAITED: usize = 2;
const WAITED_US: usize = 3;
const VIOLATIONS: usize = 4;
const QUIET: usize = 5;
static COUNTS: [[AtomicU64; SLOTS]; 2] = [const { [const { AtomicU64::new(0) }; SLOTS] }; 2];
static TOTALS: [[AtomicU64; SLOTS]; 2] = [const { [const { AtomicU64::new(0) }; SLOTS] }; 2];

fn count(site: Site, slot: usize, n: u64) {
    COUNTS[site as usize][slot].fetch_add(n, Ordering::Relaxed);
    TOTALS[site as usize][slot].fetch_add(n, Ordering::Relaxed);
}

/// The call may skip its wait (`On`, `Strict`), or would (`Shadow`, counted).
pub(crate) fn skipped(site: Site) {
    count(site, if mode() == Mode::Shadow { WOULD } else { SKIPPED }, 1);
}

/// The call came with nothing queued, held or being processed at all.
pub(crate) fn quiet(site: Site) {
    count(site, QUIET, 1);
}

/// A page mapping's `range` decision: skip (`None`) or wait, and why.
pub(crate) fn range_decided(wait: Option<RangeWait>) {
    count(Site::PageMap, wait.map_or(RANGE_SKIP, |wait| FIRST_RANGE_WAIT + wait as usize), 1);
}

/// The call waited `us` because of `left` (`None`: it would have skipped,
/// in shadow mode).
pub(crate) fn waited(site: Site, left: Option<Left>, us: u64) {
    count(site, WAITED, 1);
    count(site, WAITED_US, us);
    if let Some(left) = left {
        count(site, FIRST_LEFT + left as usize, 1);
    }
}

/// A page mapping waited `us` because of `left`, as [`waited`] counts it.
/// `range`: the `range` decision made for it (`None`: skip) and whether
/// the shadow watch saw the submit thread touch its pages; the time goes
/// to one of the `held_sync_range_wait_us_*` columns, which sum to the
/// `wait_us` of the calls that made the decision.
pub(crate) fn page_map_waited(left: Option<Left>, range: Option<(Option<RangeWait>, bool)>, us: u64) {
    waited(Site::PageMap, left, us);
    let Some((wait, touched)) = range else { return };
    let slot = match wait {
        None if touched => RANGE_WAIT_US_VIOLATING,
        None => RANGE_WAIT_US_CLEAN,
        Some(wait) => FIRST_RANGE_WAIT_US + wait as usize,
    };
    count(Site::PageMap, slot, us);
}

/// `[at, at + len)` overlaps one of `ranges`.
pub(crate) fn overlaps(ranges: &[(usize, usize)], at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    ranges.iter().any(|&(start, n)| start < end && at < start.saturating_add(n.max(1)))
}

/// Ranges a shadow wait watches, and whether the submit thread touched them.
struct Armed {
    id: u64,
    ranges: Vec<(usize, usize)>,
    touched: bool,
}

static ARMED: AtomicUsize = AtomicUsize::new(0);
static WATCH: Mutex<Vec<Armed>> = Mutex::new(Vec::new());
static NEXT: AtomicU64 = AtomicU64::new(1);

fn watch() -> std::sync::MutexGuard<'static, Vec<Armed>> {
    WATCH.lock().unwrap_or_else(|e| e.into_inner())
}

/// Shadow mode: watch `ranges` while the caller waits as before.
pub(crate) fn arm(ranges: Vec<(usize, usize)>) -> u64 {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut armed = watch();
    armed.push(Armed { id, ranges, touched: false });
    ARMED.fetch_add(1, Ordering::Release);
    id
}

/// Which decisions a shadow wait checks: the `on` skip, the `range` skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Skips {
    pub(crate) on: bool,
    pub(crate) range: bool,
}

/// The wait `id` ended: whether the submit thread touched its ranges,
/// counted as a violation of each decision in `skips`.
pub(crate) fn disarm(site: Site, id: u64, skips: Skips) -> bool {
    let mut armed = watch();
    let Some(i) = armed.iter().position(|a| a.id == id) else { return false };
    let entry = armed.swap_remove(i);
    ARMED.fetch_sub(1, Ordering::Release);
    drop(armed);
    if entry.touched {
        if skips.on { count(site, VIOLATIONS, 1); }
        if skips.range { count(site, RANGE_VIOLATIONS, 1); }
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            let first = entry.ranges.first().map(|&(at, len)| (at, len));
            tracing::warn!(?site, ranges = entry.ranges.len(), ?first,
                "held sync shadow: the submit thread touched the pages while the call waited (a skip would have reordered it)");
        }
    }
    entry.touched
}

/// The submit thread reads title memory `[at, at + len)` in place, or a
/// held CPU write or copy touches it. Inert unless a shadow wait watches.
pub(crate) fn note_touch(at: usize, len: usize) {
    if ARMED.load(Ordering::Acquire) == 0 { return; }
    #[cfg(windows)]
    if !crate::queue::on_submit_thread() { return; }
    for armed in watch().iter_mut() {
        if !armed.touched && overlaps(&armed.ranges, at, len) { armed.touched = true; }
    }
}

/// At a title `PresentX`: this frame's counters, if anything happened.
pub(crate) fn frame(frame: u64) {
    if mode() == Mode::Off { return; }
    #[cfg(not(loom))]
    count(Site::PageMap, RANGE_GATE_WAIT_US, range().take_gate_wait_us());
    let take = |site: Site| -> [u64; SLOTS] { std::array::from_fn(|i| COUNTS[site as usize][i].swap(0, Ordering::Relaxed)) };
    let (page, release) = (take(Site::PageMap), take(Site::Release));
    if page.iter().chain(&release).all(|&v| v == 0) && !frame.is_multiple_of(120) { return; }
    tracing::info!(
        frame, mode = ?mode(),
        page_map = %line(&page), release = %line(&release),
        "held-sync frame (skipped, would_skip, waited, wait_us, violations, quiet, then waits left by reason)"
    );
    if frame.is_multiple_of(120) {
        let total = |site: Site| -> [u64; SLOTS] { std::array::from_fn(|i| TOTALS[site as usize][i].load(Ordering::Relaxed)) };
        tracing::info!(frame, mode = ?mode(), page_map = %line(&total(Site::PageMap)), release = %line(&total(Site::Release)),
            "held-sync totals since the start");
    }
}

fn line(c: &[u64; SLOTS]) -> String {
    let mut parts = vec![
        format!("skipped:{}", c[SKIPPED]), format!("would_skip:{}", c[WOULD]), format!("waited:{}", c[WAITED]),
        format!("wait_us:{}", c[WAITED_US]), format!("violations:{}", c[VIOLATIONS]), format!("quiet:{}", c[QUIET]),
    ];
    parts.extend((0..LEFT).filter(|&i| c[FIRST_LEFT + i] != 0).map(|i| format!("left_{}:{}", LEFT_NAMES[i], c[FIRST_LEFT + i])));
    let range = &c[RANGE_SKIP..];
    if range.iter().any(|&v| v != 0) {
        parts.extend(RANGE_NAMES.iter().zip(range).map(|(name, v)| format!("{name}:{v}")));
    }
    let spent = &c[RANGE_WAIT_US_VIOLATING..];
    if spent.iter().any(|&v| v != 0) {
        parts.extend(RANGE_WAIT_US_NAMES.iter().zip(spent).map(|(name, v)| format!("{name}:{v}")));
    }
    parts.join(",")
}

/// Why a page mapping on a queue must wait: `queued` mailbox items of its
/// queue, whether its line `held` packets, and whether the submit thread is
/// `encoding` one of them. `None`: it may skip.
pub(crate) fn page_map_left(queued: u64, held: bool, encoding: bool) -> Option<Left> {
    if queued != 0 {
        Some(Left::OwnQueued)
    } else if held {
        Some(Left::OwnHeld)
    } else if encoding {
        Some(Left::OwnEncoding)
    } else {
        None
    }
}

/// The title memory a queued item may read in place, or hold a CPU write
/// or copy over, when the submit thread encodes it (`pending_va`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PendingVa {
    /// Not known before encoding: Metal commands resolve descriptor heap
    /// slots, guest wrappers (`metal_guest_fallback`, `GuestMiss` retries,
    /// stale recorded arguments) and texture refreshes then; a present
    /// shows its planes. Counts as every page.
    Dynamic,
    /// These `(at, len)` ranges only (none: it reads no title memory).
    Ranges(Vec<(usize, usize)>),
}

/// Ranges a line keeps apart before they fold into the one range that spans them.
const LINE_RANGES: usize = 32;

impl PendingVa {
    fn join(&mut self, other: PendingVa) {
        match (&mut *self, other) {
            (PendingVa::Dynamic, _) => {}
            (_, PendingVa::Dynamic) => *self = PendingVa::Dynamic,
            (PendingVa::Ranges(mine), PendingVa::Ranges(more)) => {
                mine.extend(more);
                if mine.len() > LINE_RANGES { *mine = vec![span(mine)]; }
            }
        }
    }
}

/// The one range that covers every one of `ranges` (a superset of them).
fn span(ranges: &[(usize, usize)]) -> (usize, usize) {
    let start = ranges.iter().map(|&(at, _)| at).min().unwrap_or(0);
    let end = ranges.iter().map(|&(at, len)| at.saturating_add(len.max(1))).max().unwrap_or(start);
    (start, end - start)
}

/// A packet of a submit mailbox item, as far as its title memory reads go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Packet {
    /// Metal commands.
    Commands,
    /// A fence wait or signal: runtime objects, no title memory.
    Fence,
    /// A memory wait reads, a CPU write writes, `(at, len)`.
    Memory(usize, usize),
    /// A CPU copy.
    Copy { dst: usize, src: usize, len: usize },
}

/// What an item of `packets` may read when it is encoded.
pub(crate) fn pending_va(packets: impl IntoIterator<Item = Packet>) -> PendingVa {
    let mut ranges = Vec::new();
    for packet in packets {
        match packet {
            Packet::Commands => return PendingVa::Dynamic,
            Packet::Fence => {}
            Packet::Memory(at, len) => ranges.push((at, len)),
            Packet::Copy { dst, src, len } => ranges.extend([(src, len), (dst, len)]),
        }
    }
    PendingVa::Ranges(ranges)
}

/// Why a `range` page mapping waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeWait {
    /// A submit mailbox item reads the pages.
    Pending = 0,
    /// A queue's line holds, or the submit thread encodes, a packet that
    /// reads them.
    Held,
    /// Something queued reads addresses known only when it is encoded.
    Dynamic,
}

/// What queued work may read: mailbox items by ticket, queue lines by
/// address. A line keeps the union of what reached it until it is empty
/// and nothing of it is being encoded.
#[derive(Default)]
pub(crate) struct Book {
    items: Vec<(u64, PendingVa)>,
    lines: Vec<(usize, PendingVa)>,
}

impl Book {
    /// `None`: nothing queued reads `ranges`, the mapping may skip its drain.
    pub(crate) fn decide(&self, ranges: &[(usize, usize)]) -> Option<RangeWait> {
        if ranges.is_empty() { return None; }
        let all = self.items.iter().map(|(_, va)| va).chain(self.lines.iter().map(|(_, va)| va));
        if all.into_iter().any(|va| *va == PendingVa::Dynamic) { return Some(RangeWait::Dynamic); }
        let meets = |va: &PendingVa| match va {
            PendingVa::Dynamic => true,
            PendingVa::Ranges(read) => read.iter().any(|&(at, len)| overlaps(ranges, at, len)),
        };
        if self.items.iter().any(|(_, va)| meets(va)) {
            Some(RangeWait::Pending)
        } else if self.lines.iter().any(|(_, va)| meets(va)) {
            Some(RangeWait::Held)
        } else {
            None
        }
    }

    fn insert(&mut self, id: u64, va: PendingVa) {
        self.items.push((id, va));
    }

    fn remove(&mut self, id: u64) -> Option<PendingVa> {
        let i = self.items.iter().position(|&(at, _)| at == id)?;
        Some(self.items.swap_remove(i).1)
    }

    /// The item `id`'s packets are in `line` now: the line reads what it did.
    fn line_takes(&mut self, id: u64, line: usize) {
        let Some(va) = self.remove(id) else { return };
        self.join_line(line, va);
    }

    fn join_line(&mut self, line: usize, va: PendingVa) {
        match self.lines.iter_mut().find(|(at, _)| *at == line) {
            Some((_, mine)) => mine.join(va),
            None => self.lines.push((line, va)),
        }
    }

    /// `line` is empty and none of its packets is being encoded.
    fn line_idle(&mut self, line: usize) {
        self.lines.retain(|&(at, _)| at != line);
    }
}

#[cfg(not(loom))]
use std::sync::MutexGuard;
#[cfg(loom)]
use loom::sync::{Mutex as GateMutex, MutexGuard};
#[cfg(not(loom))]
use std::sync::Mutex as GateMutex;

/// The `range` bookkeeping: the [`Book`], and the gate that keeps a page
/// mapping's check and its mapping one step. Queuing an item registers it
/// under the gate; the submit thread moves and drops entries under the
/// book's lock alone, which only ever narrows what the check saw.
pub(crate) struct RangeSync {
    gate: GateMutex<()>,
    book: GateMutex<Book>,
    next: AtomicU64,
    /// Microseconds [`register`](Self::register) waited for the gate.
    gate_wait_us: AtomicU64,
}

fn locked<T>(m: &GateMutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl RangeSync {
    pub(crate) fn new() -> Self {
        Self {
            gate: GateMutex::new(()),
            book: GateMutex::new(Book::default()),
            next: AtomicU64::new(1),
            gate_wait_us: AtomicU64::new(0),
        }
    }

    /// An item reading `va` is queued: its ticket. Only a wait for the gate
    /// (a skipped mapping running) is timed.
    pub(crate) fn register(&self, va: PendingVa) -> u64 {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let _gate = self.gate_timed();
        locked(&self.book).insert(id, va);
        id
    }

    fn gate_timed(&self) -> MutexGuard<'_, ()> {
        match self.gate.try_lock() {
            Ok(gate) => gate,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let start = std::time::Instant::now();
                let gate = locked(&self.gate);
                self.gate_wait_us.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
                gate
            }
        }
    }

    /// The gate wait counted since the last call.
    pub(crate) fn take_gate_wait_us(&self) -> u64 {
        self.gate_wait_us.swap(0, Ordering::Relaxed)
    }

    /// The ticket of an item reading `va`, if `tracked` (`va` is built only then).
    pub(crate) fn ticket(&self, tracked: bool, va: impl FnOnce() -> PendingVa) -> Option<Ticket<'_>> {
        tracked.then(|| Ticket { sync: self, id: self.register(va()) })
    }

    /// The item `id` was processed without reaching a line.
    pub(crate) fn release(&self, id: u64) {
        locked(&self.book).remove(id);
    }

    pub(crate) fn line_takes(&self, id: u64, line: usize) {
        locked(&self.book).line_takes(id, line);
    }

    /// Something not registered (a present marker) reached `line`.
    pub(crate) fn join_line(&self, line: usize, va: PendingVa) {
        locked(&self.book).join_line(line, va);
    }

    pub(crate) fn line_idle(&self, line: usize) {
        locked(&self.book).line_idle(line);
    }

    /// A mapping of `ranges`: when nothing queued reads them, runs `map`
    /// in the same step as the check, with no item queued in between;
    /// else hands `map` back with why it must wait first.
    pub(crate) fn skip_or<R, F: FnOnce() -> R>(&self, ranges: &[(usize, usize)], map: F) -> Result<R, (RangeWait, F)> {
        let gate = locked(&self.gate);
        let wait = locked(&self.book).decide(ranges);
        match wait {
            None => {
                let mapped = map();
                drop(gate);
                Ok(mapped)
            }
            Some(wait) => {
                drop(gate);
                Err((wait, map))
            }
        }
    }

    /// What [`skip_or`](Self::skip_or) would decide now (`shadow`).
    pub(crate) fn decide(&self, ranges: &[(usize, usize)]) -> Option<RangeWait> {
        let _gate = locked(&self.gate);
        locked(&self.book).decide(ranges)
    }
}

#[cfg(not(loom))]
static RANGE: std::sync::LazyLock<RangeSync> = std::sync::LazyLock::new(RangeSync::new);

/// The process's [`RangeSync`].
#[cfg(not(loom))]
pub(crate) fn range() -> &'static RangeSync {
    &RANGE
}

/// A registered mailbox item: dropped once processed, or handed to its
/// line ([`into_line`](Self::into_line)).
pub(crate) struct Ticket<'a> {
    sync: &'a RangeSync,
    id: u64,
}

impl Ticket<'_> {
    /// The item's packets reached `line` (under the line's lock).
    pub(crate) fn into_line(self, line: usize) {
        let ticket = std::mem::ManuallyDrop::new(self);
        ticket.sync.line_takes(ticket.id, line);
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.sync.release(self.id);
    }
}

/// The process's ticket for an item of `packets` (`None` unless the mode tracks ranges).
#[cfg(not(loom))]
pub(crate) fn packets_ticket(packets: impl IntoIterator<Item = Packet>) -> Option<Ticket<'static>> {
    range().ticket(tracks_range(mode()), || pending_va(packets))
}

/// The process's ticket for a present: it shows its planes, every page.
#[cfg(not(loom))]
pub(crate) fn present_ticket() -> Option<Ticket<'static>> {
    range().ticket(tracks_range(mode()), || PendingVa::Dynamic)
}

/// The queue line `line` is empty and nothing of it is being encoded
/// (the drainer, under the line's lock), or the queue is gone.
#[cfg(not(loom))]
pub(crate) fn line_emptied(line: usize) {
    if tracks_range(mode()) { range().line_idle(line); }
}

/// A present marker reached the line `line` (under its lock).
#[cfg(not(loom))]
pub(crate) fn line_presented(line: usize) {
    if tracks_range(mode()) { range().join_line(line, PendingVa::Dynamic); }
}

/// A `range` page mapping of `ranges` on `sync`: `map` runs under the gate
/// when nothing queued reads them; else `drain` runs first (what was
/// queued is encoded) and `map` after it, with the gate released, as off
/// does. Returns what `map` returned and the decision.
pub(crate) fn range_page_map<R>(
    sync: &RangeSync,
    ranges: &[(usize, usize)],
    map: impl FnOnce() -> R,
    drain: impl FnOnce(),
) -> (R, Option<RangeWait>) {
    match sync.skip_or(ranges, map) {
        Ok(mapped) => (mapped, None),
        Err((wait, map)) => {
            drain();
            (map(), Some(wait))
        }
    }
}

/// Why a release must wait: mailbox items, held lines, or the submit
/// thread processing an item. `None`: it may skip.
pub(crate) fn release_left(mailbox: bool, lines: bool, busy: bool) -> Option<Left> {
    if mailbox {
        Some(Left::Mailbox)
    } else if lines {
        Some(Left::Lines)
    } else if busy {
        Some(Left::SubmitBusy)
    } else {
        None
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse(None), Ok(Mode::Off));
        assert_eq!(parse(Some("0")), Ok(Mode::Off));
        assert_eq!(parse(Some(" shadow ")), Ok(Mode::Shadow));
        assert_eq!(parse(Some("1")), Ok(Mode::On));
        assert_eq!(parse(Some("on")), Ok(Mode::On));
        assert_eq!(parse(Some("strict")), Ok(Mode::Strict));
        assert_eq!(parse(Some("range")), Ok(Mode::Range));
        assert!(!tracks_range(Mode::Off) && !tracks_range(Mode::On) && !tracks_range(Mode::Strict));
        assert!(tracks_range(Mode::Range) && tracks_range(Mode::Shadow));
        assert!(parse(Some("2")).is_err());
    }

    #[test]
    fn overlap_is_half_open() {
        let ranges = [(0x1000, 0x1000)];
        assert!(overlaps(&ranges, 0x1fff, 1));
        assert!(!overlaps(&ranges, 0x2000, 0x10));
        assert!(!overlaps(&ranges, 0x0, 0x1000));
        assert!(overlaps(&ranges, 0x0, 0x1001));
        assert!(overlaps(&ranges, 0, usize::MAX), "a read of all title memory touches every range");
    }

    #[test]
    fn a_page_mapping_waits_for_its_own_queue_only() {
        assert_eq!(page_map_left(0, false, false), None);
        assert_eq!(page_map_left(2, true, true), Some(Left::OwnQueued));
        assert_eq!(page_map_left(0, true, false), Some(Left::OwnHeld));
        assert_eq!(page_map_left(0, false, true), Some(Left::OwnEncoding));
    }

    #[test]
    fn a_release_skips_only_when_nothing_is_queued() {
        assert_eq!(release_left(false, false, false), None);
        assert_eq!(release_left(true, false, false), Some(Left::Mailbox));
        assert_eq!(release_left(false, true, true), Some(Left::Lines));
        assert_eq!(release_left(false, false, true), Some(Left::SubmitBusy));
    }

    #[test]
    fn shadow_watch_marks_overlapping_reads() {
        // Not the submit thread here: only the windows build filters by thread.
        let id = arm(vec![(0x10_0000, 0x1_0000)]);
        note_touch(0x20_0000, 0x10);
        let untouched = !watch().iter().find(|a| a.id == id).unwrap().touched;
        #[cfg(not(windows))]
        note_touch(0x10_8000, 0x10);
        let touched = disarm(Site::PageMap, id, Skips { on: true, range: false });
        assert!(untouched);
        #[cfg(not(windows))]
        assert!(touched);
        let _ = touched;
        assert_eq!(ARMED.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn counter_lines_name_left_reasons() {
        let mut c = [0u64; SLOTS];
        c[WAITED] = 2;
        c[FIRST_LEFT + Left::OwnHeld as usize] = 2;
        c[QUIET] = 1;
        assert_eq!(line(&c), "skipped:0,would_skip:0,waited:2,wait_us:0,violations:0,quiet:1,left_own_held:2");
        c[RANGE_SKIP] = 3;
        c[FIRST_RANGE_WAIT + RangeWait::Dynamic as usize] = 1;
        assert_eq!(line(&c), "skipped:0,would_skip:0,waited:2,wait_us:0,violations:0,quiet:1,left_own_held:2,\
            held_sync_range_skip:3,held_sync_range_wait_pending:0,held_sync_range_wait_held:0,\
            held_sync_range_wait_dynamic:1,held_sync_range_violations:0,held_sync_range_gate_wait_us:0");
    }

    /// Shadow: each page mapping's wait lands in one `range` column (a
    /// would-skip whose pages the submit thread touched, a clean
    /// would-skip, a must-wait by reason), and they add up to `wait_us`.
    #[test]
    fn shadow_wait_time_splits_by_the_range_decision() {
        let total = |slot: usize| TOTALS[Site::PageMap as usize][slot].load(Ordering::Relaxed);
        let slots = [WAITED_US, RANGE_VIOLATIONS, RANGE_WAIT_US_VIOLATING, RANGE_WAIT_US_CLEAN,
            FIRST_RANGE_WAIT_US + RangeWait::Pending as usize, FIRST_RANGE_WAIT_US + RangeWait::Held as usize,
            FIRST_RANGE_WAIT_US + RangeWait::Dynamic as usize];
        let before = slots.map(total);
        let page = [(0x7_0000_0000usize, 0x1_0000usize)];
        // As `page_map_drain` does: the watch's verdict, then the time.
        let call = |wait: Option<RangeWait>, touch: bool, us: u64| {
            let id = arm(page.to_vec());
            if touch { note_touch(page[0].0 + 8, 8); }
            let touched = disarm(Site::PageMap, id, Skips { on: false, range: wait.is_none() });
            page_map_waited(None, Some((wait, touched)), us);
        };
        call(None, false, 100);
        call(Some(RangeWait::Dynamic), true, 7_000);
        call(Some(RangeWait::Pending), false, 20);
        call(Some(RangeWait::Held), false, 3);
        call(None, false, 400);
        page_map_waited(Some(Left::OwnHeld), None, 50_000); // no range decision (on, strict)
        let after = slots.map(total);
        let d: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
        #[cfg(not(windows))]
        {
            call(None, true, 9_000);
            let v = (total(RANGE_VIOLATIONS) - after[1], total(RANGE_WAIT_US_VIOLATING) - after[2]);
            assert_eq!(v, (1, 9_000), "a touched would-skip is a violation and its time is violating");
        }
        assert_eq!(&d[1..], [0, 0, 500, 20, 3, 7_000], "violations, violating, clean, pending, held, dynamic");
        assert_eq!(d[0], 57_523);
        assert_eq!(d[2..].iter().sum::<u64>(), d[0] - 50_000, "the columns sum to wait_us of the decided calls");
    }

    const P: usize = 64 << 10;
    const A: usize = 0x1000_0000;
    const B: usize = A + 4 * P;

    /// Loopy's `held_sync_range_bug_miss_dynamic`: item i3 reads page A by
    /// its recorded addresses and page B only once encoded (a `GuestMiss`
    /// retry). A remap of B while it is queued must drain.
    #[test]
    fn an_item_with_addresses_resolved_at_encode_blocks_every_skip() {
        let i3 = pending_va([Packet::Memory(A, 8), Packet::Commands, Packet::Fence]);
        assert_eq!(i3, PendingVa::Dynamic);
        let sync = RangeSync::new();
        let id = sync.register(i3);
        assert_eq!(sync.decide(&[(B, P)]), Some(RangeWait::Dynamic));
        sync.line_takes(id, 1);
        assert_eq!(sync.decide(&[(B, P)]), Some(RangeWait::Dynamic), "the line keeps it while encoding");
        sync.line_idle(1);
        assert_eq!(sync.decide(&[(B, P)]), None);
        let fences = pending_va([Packet::Fence, Packet::Memory(A, 4), Packet::Copy { dst: A + P, src: A + 2 * P, len: 16 }]);
        assert_eq!(fences, PendingVa::Ranges(vec![(A, 4), (A + 2 * P, 16), (A + P, 16)]));
    }

    #[test]
    fn a_line_that_takes_metal_commands_reads_every_page() {
        let mut line = PendingVa::Ranges(vec![(A, 8)]);
        line.join(PendingVa::Dynamic);
        assert_eq!(line, PendingVa::Dynamic);
        line.join(PendingVa::Ranges(vec![(B, 8)]));
        assert_eq!(line, PendingVa::Dynamic, "ranged work joining it changes nothing");
    }

    #[test]
    fn a_long_line_folds_its_ranges_into_one_that_spans_them() {
        let mut line = PendingVa::Ranges(Vec::new());
        for i in 0..=LINE_RANGES {
            line.join(PendingVa::Ranges(vec![(A + 2 * i * P, 8)]));
        }
        assert_eq!(line, PendingVa::Ranges(vec![(A, 2 * LINE_RANGES * P + 8)]));
        let sync = RangeSync::new();
        let id = sync.register(line);
        assert_eq!(sync.decide(&[(A + P, P)]), Some(RangeWait::Pending), "a page between two reads now counts");
        assert_eq!(sync.decide(&[(A + 2 * LINE_RANGES * P + P, P)]), None);
        sync.release(id);
    }

    /// The `queue.rs` protocol on a `RangeSync` of its own: an item's
    /// ticket, its packets reaching the line, the line going idle.
    #[test]
    fn a_ticket_follows_its_item_into_the_line_until_the_line_is_idle() {
        let sync = RangeSync::new();
        assert!(sync.ticket(false, || unreachable!("untracked: nothing is built")).is_none());
        let ticket = sync.ticket(true, || pending_va([Packet::Memory(A, 8)])).expect("tracked");
        assert_eq!(sync.decide(&[(A, P)]), Some(RangeWait::Pending));
        ticket.into_line(3);
        assert_eq!(sync.decide(&[(A, P)]), Some(RangeWait::Held), "the line reads what its item did");
        sync.line_idle(3);
        assert_eq!(sync.decide(&[(A, P)]), None);
        let dropped = sync.ticket(true, || PendingVa::Dynamic).expect("tracked");
        assert_eq!(sync.decide(&[(B, P)]), Some(RangeWait::Dynamic));
        drop(dropped);
        assert_eq!(sync.decide(&[(B, P)]), None, "an item processed without a line leaves the book");
    }

    #[test]
    fn a_range_page_map_drains_before_it_maps_only_when_something_reads_the_pages() {
        let sync = RangeSync::new();
        let order = std::cell::RefCell::new(Vec::new());
        let (mapped, wait) = range_page_map(&sync, &[(A, P)], || { order.borrow_mut().push("map"); 1 }, || order.borrow_mut().push("drain"));
        assert_eq!((mapped, wait, order.take()), (1, None, vec!["map"]));
        let ticket = sync.ticket(true, || pending_va([Packet::Memory(A, 8)]));
        let (mapped, wait) = range_page_map(&sync, &[(A, P)], || { order.borrow_mut().push("map"); 2 }, || order.borrow_mut().push("drain"));
        assert_eq!((mapped, wait, order.take()), (2, Some(RangeWait::Pending), vec!["drain", "map"]));
        drop(ticket);
    }

    #[test]
    fn queuing_counts_its_wait_for_a_skipped_mapping() {
        let sync = std::sync::Arc::new(RangeSync::new());
        let _ = sync.skip_or(&[(A, P)], || {
            let queue = {
                let sync = sync.clone();
                std::thread::spawn(move || sync.register(PendingVa::Ranges(Vec::new())))
            };
            std::thread::sleep(std::time::Duration::from_millis(20));
            queue
        }).map(|queue| queue.join().unwrap());
        let waited = sync.take_gate_wait_us();
        assert!(waited >= 10_000, "gate wait {waited} us");
        sync.register(PendingVa::Ranges(Vec::new()));
        assert_eq!(sync.take_gate_wait_us(), 0, "a free gate is not timed");
    }

    /// The Windows-only `range` wiring of `queue.rs`, pinned by its text:
    /// no host test compiles it (`#[cfg(windows)]`). Change a pin only with
    /// the protocol the tests above check.
    #[test]
    fn queue_wiring_is_pinned() {
        let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let queue = norm(include_str!("queue.rs"));
        let pins: [(&str, usize); 11] = [
            // Metal commands resolve at encode; held CPU writes and copies, memory waits by range.
            ("match self { MetalPacket::Metal(..) => Packet::Commands, \
              MetalPacket::Wait(..) | MetalPacket::MetalSignal { .. } => Packet::Fence, \
              MetalPacket::Value(wait) => { let (at, len) = wait.memory(); Packet::Memory(at, len) } \
              MetalPacket::MetalWrite { address, bytes, .. } => Packet::Memory(*address as usize, *bytes), \
              &MetalPacket::MetalCopy { dst, src, len } => Packet::Copy { dst, src, len }, }", 1),
            ("let ticket = crate::held_sync::packets_ticket(packets.iter().map(MetalPacket::reads));", 2),
            ("let ticket = crate::held_sync::present_ticket();", 1),
            ("append_metal_packets(queue.0 as This, packets, ticket);", 1),
            ("held.extend(packets.into_iter().map(Held::from)); \
              // Under the line's lock, where the drainer finds it idle. \
              if let Some(ticket) = ticket { ticket.into_line(this as usize); }", 1),
            ("if held.is_empty() { // Nothing of the line is queued or being encoded now. \
              crate::held_sync::line_emptied(q);", 1),
            ("crate::held_sync::line_emptied(", 2),
            ("crate::held_sync::line_presented(", 2),
            ("if mode == Mode::Range { let mut us = 0; \
              let (mapped, wait) = held::range_page_map(held::range(), &page_ranges(batches), map, || { \
              let start = std::time::Instant::now(); release_held_sync(Force::None); \
              us = start.elapsed().as_micros() as u64; }); \
              held::range_decided(wait); \
              if wait.is_none() { held::skipped(Site::PageMap); } else { held::page_map_waited(None, Some((wait, false)), us); } \
              return Ok(mapped); }", 1),
            // Shadow: the wait's time goes by the range decision and the watch's verdict.
            ("let range_skip = range_wait.is_some_and(|wait| wait.is_none());", 1),
            ("let touched = armed.is_some_and(|id| held::disarm(Site::PageMap, id, skips)); \
              held::page_map_waited(left, range_wait.map(|wait| (wait, touched)), start.elapsed().as_micros() as u64);", 1),
        ];
        for (pin, times) in pins {
            assert_eq!(queue.matches(&norm(pin)).count(), times, "queue.rs: {pin}");
        }
        for (other, times) in [("range().decide(", 1), ("line_idle(", 0), ("line_takes(", 0), ("drop(ticket)", 1)] {
            assert_eq!(queue.matches(other).count(), times, "queue.rs names {other}");
        }
    }

    /// Loopy's `held_sync_range_bug_skip_overlap`: a mapping never skips a
    /// drain while queued, held or encoding work reads one of its pages.
    #[test]
    fn a_mapping_over_a_queued_read_drains() {
        let sync = RangeSync::new();
        let i1 = sync.register(pending_va([Packet::Memory(A, 8)]));
        let i2 = sync.register(pending_va([Packet::Copy { dst: B + 8, src: B + P, len: 8 }]));
        assert_eq!(sync.decide(&[(A, P)]), Some(RangeWait::Pending));
        assert_eq!(sync.decide(&[(B, P)]), Some(RangeWait::Pending), "a copy's destination");
        assert_eq!(sync.decide(&[(B + P, 1)]), Some(RangeWait::Pending), "a copy's source");
        assert_eq!(sync.decide(&[(A + P, 2 * P)]), None, "pages nothing reads");
        assert_eq!(sync.decide(&[]), None, "a call that changes no page");
        sync.line_takes(i1, 7);
        assert_eq!(sync.decide(&[(A, P)]), Some(RangeWait::Held));
        sync.release(i2);
        assert_eq!(sync.decide(&[(B, P)]), None);
        sync.line_idle(7);
        assert_eq!(sync.decide(&[(A, P)]), None);
    }

    /// Loopy's `held_sync_range_bug_split_check`: while a mapping that
    /// skipped runs, no item can be queued (its check and the mapping are
    /// one step). The loom model (`held_sync_loom.rs`) explores the
    /// interleavings; this pins the blocking on real threads.
    #[test]
    fn no_item_is_queued_between_the_check_and_the_mapping() {
        use std::sync::atomic::AtomicBool;
        let sync = std::sync::Arc::new(RangeSync::new());
        let queued = std::sync::Arc::new(AtomicBool::new(false));
        let mapped = sync.skip_or(&[(A, P)], || {
            let enqueue = {
                let (sync, queued) = (sync.clone(), queued.clone());
                std::thread::spawn(move || {
                    sync.register(pending_va([Packet::Memory(A, 8)]));
                    queued.store(true, Ordering::SeqCst);
                })
            };
            std::thread::sleep(std::time::Duration::from_millis(100));
            (queued.load(Ordering::SeqCst), enqueue)
        });
        let Ok((queued_while_mapping, enqueue)) = mapped else { panic!("nothing was queued: the mapping skips") };
        enqueue.join().unwrap();
        assert!(!queued_while_mapping, "an item was queued between the check and the mapping");
        assert!(queued.load(Ordering::SeqCst));
        assert_eq!(sync.decide(&[(A, P)]), Some(RangeWait::Pending));
        let waited = sync.skip_or(&[(A, P)], || ());
        assert!(matches!(waited, Err((RangeWait::Pending, _))), "the mapping hands itself back to drain first");
    }

    /// Random queues against a page-level oracle: the decision skips
    /// exactly when nothing registered or in a line reads a mapped page
    /// and nothing reads addresses resolved at encode.
    mod book_props {
        use super::*;
        use proptest::prelude::*;

        #[derive(Clone, Debug)]
        enum Step {
            Queue(Vec<Packet>),
            ToLine(usize, usize),
            Release(usize),
            Idle(usize),
            Map(usize, usize),
        }

        fn packet() -> impl Strategy<Value = Packet> {
            let at = (0..8usize, 0..P).prop_map(|(page, off)| A + page * P + off);
            prop_oneof![
                1 => Just(Packet::Commands),
                2 => Just(Packet::Fence),
                4 => (at.clone(), 1..2 * P).prop_map(|(at, len)| Packet::Memory(at, len)),
                3 => (at.clone(), at, 1..P).prop_map(|(dst, src, len)| Packet::Copy { dst, src, len }),
            ]
        }

        fn step() -> impl Strategy<Value = Step> {
            prop_oneof![
                3 => prop::collection::vec(packet(), 0..4).prop_map(Step::Queue),
                2 => (0..8usize, 0..3usize).prop_map(|(i, l)| Step::ToLine(i, l)),
                1 => (0..8usize).prop_map(Step::Release),
                1 => (0..3usize).prop_map(Step::Idle),
                3 => (0..8usize, 1..4usize).prop_map(|(page, pages)| Step::Map(page, pages)),
            ]
        }

        /// Pages `[at, at + len)` touches, `None`: every page.
        fn pages(packets: &[Packet]) -> Option<std::collections::BTreeSet<usize>> {
            let mut out = std::collections::BTreeSet::new();
            let mut add = |at: usize, len: usize| out.extend((at - A) / P..=(at + len - 1 - A) / P);
            for &packet in packets {
                match packet {
                    Packet::Commands => return None,
                    Packet::Fence => {}
                    Packet::Memory(at, len) => add(at, len),
                    Packet::Copy { dst, src, len } => {
                        add(dst, len);
                        add(src, len);
                    }
                }
            }
            Some(out)
        }

        proptest! {
            #![proptest_config(ProptestConfig { cases: 2048, ..ProptestConfig::default() })]
            #[test]
            fn skips_exactly_when_nothing_queued_reads_the_pages(steps in prop::collection::vec(step(), 1..24)) {
                let sync = RangeSync::new();
                // The oracle: live items (ticket, pages) and lines' pages.
                let mut items: Vec<(u64, Option<std::collections::BTreeSet<usize>>)> = Vec::new();
                let mut lines: Vec<Option<std::collections::BTreeSet<usize>>> = vec![Some(Default::default()); 3];
                for step in steps {
                    match step {
                        Step::Queue(packets) => {
                            let id = sync.register(pending_va(packets.iter().copied()));
                            items.push((id, pages(&packets)));
                        }
                        Step::ToLine(i, l) if i < items.len() => {
                            let (id, read) = items.remove(i);
                            sync.line_takes(id, l);
                            lines[l] = match (lines[l].take(), read) {
                                (Some(mut mine), Some(more)) => { mine.extend(more); Some(mine) }
                                _ => None,
                            };
                        }
                        Step::Release(i) if i < items.len() => sync.release(items.remove(i).0),
                        Step::Idle(l) => {
                            sync.line_idle(l);
                            lines[l] = Some(Default::default());
                        }
                        Step::Map(page, n) => {
                            let mapped: std::collections::BTreeSet<usize> = (page..page + n).collect();
                            let reads = |read: &Option<std::collections::BTreeSet<usize>>|
                                read.as_ref().is_none_or(|read| !read.is_disjoint(&mapped));
                            let must_wait = items.iter().any(|(_, read)| reads(read)) || lines.iter().any(reads);
                            let decision = sync.decide(&[(A + page * P, n * P)]);
                            prop_assert_eq!(decision.is_some(), must_wait, "{:?} for pages {:?}", decision, mapped);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

#[cfg(all(test, loom))]
#[path = "held_sync_loom.rs"]
mod loom_tests;
