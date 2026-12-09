//! CPU writes and copies of guest queues that run after the queue's GPU
//! work. With events (whenever the submit thread drains) the Metal completion
//! worker runs them when their flight completes, and the line moves on:
//! timestamps always, and copies (copies Metal's blit refuses are
//! encoded as GPU byte copies). Else the
//! line stops at them until that work completes, as before. Other values
//! stay held: deferring them made the title stop issuing work for whole
//! characters (six-bets/d-submit-chain/underdraw).
//!
//! Command buffers begun after an attach wait on the GPU for the completion
//! worker's event (`metal_render::write_after`), and a line waiting for a
//! value finds a producer among the flights' CPU work ([`newest_producer`]).
//! The worker runs a flight's work without the flights lock while the
//! flight stays pending ([`CpuWork::take`]); a copy it makes marks title
//! textures over its destination for upload again, since the line did not
//! stand still for it ([`copy_written`]). A release of title memory waits
//! for the work that writes or reads it ([`newest_user`]); a write or copy
//! into memory released otherwise is skipped ([`Ran::Skipped`]). A failed
//! command buffer still runs its flight's work, as the held path does
//! ([`cpu_work_runs`]).
//!
//! Value writes into CPU-only title memory (`TitleRange::Host`) are the
//! exception: nothing reads them while encoding, only the title's CPU and
//! other queues' memory waits. They go to the completion worker as producers
//! of their cell ([`Front::HostValue`]), and the title pays for it instead of
//! the line: `PresentX(F + 1)` does not return before those issued in frames
//! up to `F` landed ([`HostLanding`], [`HOST_VALUE_LAG`]).
#![cfg_attr(not(windows), allow(dead_code))]

use super::Written;
use super::submit_events::Block;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// A CPU write or copy behind a guest queue's GPU work.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CpuOp {
    Write { address: u64, what: Written, bytes: usize },
    Copy { dst: usize, src: usize, len: usize },
}

impl CpuOp {
    /// The bytes it writes, `[start, end)`.
    pub(crate) fn target(&self) -> (u64, u64) {
        match *self {
            // `Written::write` stores 4 bytes or 8.
            Self::Write { address, bytes, .. } => (address, address.saturating_add(if bytes == 4 { 4 } else { 8 })),
            Self::Copy { dst, len, .. } => (dst as u64, (dst as u64).saturating_add(len as u64)),
        }
    }

    /// Whether it writes or reads `[at, end)`.
    fn touches(&self, at: u64, end: u64) -> bool {
        let (start, stop) = self.target();
        let source = match *self {
            Self::Copy { src, len, .. } => (src as u64, (src as u64).saturating_add(len as u64)),
            Self::Write { .. } => (0, 0),
        };
        [(start, stop), source].into_iter().any(|(start, stop)| start < end && at < stop)
    }

    /// `committed(at, len)`: whether the op may touch the range, as the
    /// held path asks before it copies. A write asks too: the title may have
    /// released the memory while the line moved on. `copied(dst, len)`
    /// follows each memmove made.
    fn run(self, committed: &impl Fn(usize, usize) -> bool, copied: &mut impl FnMut(usize, usize)) -> Ran {
        match self {
            Self::Write { address, what, bytes } => {
                let (start, end) = self.target();
                if !committed(start as usize, (end - start) as usize) { return Ran::Skipped; }
                what.write(address as *mut u8, bytes);
            }
            Self::Copy { dst, src, len } => {
                if !(committed(src, len) && committed(dst, len)) { return Ran::Skipped; }
                // SAFETY: both ranges are committed title memory and the
                // GPU work before the copy has completed. A memmove.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                copied(dst, len);
            }
        }
        Ran::Done
    }
}

/// Whether [`CpuOp::run`] touched memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ran {
    Done,
    /// Its range is no longer committed title memory.
    Skipped,
}

/// The ops a run skipped ([`Ran::Skipped`]), by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Skips {
    pub(crate) writes: u64,
    pub(crate) copies: u64,
    /// The value writes among `writes`.
    pub(crate) values: u64,
}

/// Whether a completed flight's CPU work runs: unless the device is lost.
/// A command buffer that failed without that runs it too, as the held path
/// does (it waits for the serial and stops only at device loss): a fence
/// behind the flight must not see the work missing for good.
pub(crate) const fn cpu_work_runs(device_lost: bool) -> bool {
    !device_lost
}

/// Runs `ops` in order ([`CpuWork::take`]). `ok`: [`cpu_work_runs`]; else
/// they are dropped.
pub(crate) fn run_ops(ops: &[CpuOp], ok: bool, committed: impl Fn(usize, usize) -> bool, mut copied: impl FnMut(usize, usize)) -> Skips {
    let mut skips = Skips::default();
    if !ok { return skips; }
    for &op in ops {
        if op.run(&committed, &mut copied) == Ran::Skipped {
            match op {
                CpuOp::Write { what, .. } => {
                    skips.writes += 1;
                    skips.values += u64::from(matches!(what, Written::Value(_)));
                }
                CpuOp::Copy { .. } => skips.copies += 1,
            }
        }
    }
    skips
}

/// Byte copies the GPU encoder refused, `(src, dst, len)`, as memmoves once
/// the submission's GPU work completed (`metal_render::copy_after_submission`):
/// committed ranges only, each made copy followed by `copied(dst, len)`.
/// True the first time this runs in the process (`first` latches): work
/// encoded after such a copy in its submission ran without it, worth a
/// warning once.
pub(crate) fn run_late_copies(
    copies: &[(usize, usize, usize)],
    first: &AtomicBool,
    committed: impl Fn(usize, usize) -> bool,
    copied: impl FnMut(usize, usize),
) -> bool {
    let ops: Vec<_> = copies.iter().map(|&(src, dst, len)| CpuOp::Copy { dst, src, len }).collect();
    run_ops(&ops, true, committed, copied);
    !ops.is_empty() && !first.swap(true, Ordering::Relaxed)
}

/// A worker memmove or a GPU byte copy wrote `[dst, dst + len)` after the
/// line moved on: buffer slots resolved over it resolve again at their next
/// use, as after a remap, and title textures the CPU staged from it upload
/// again. What was encoded before this saw the old bytes.
/// With `VICTORY_METAL_REFRESH_AHEAD=1` (R1, the current side's value
/// under `VICTORY_AB`) the slots stay: a copy changes the bytes under a
/// title range's one wrapper, not which buffer a slot names, and no
/// CPU-side copy of those bytes exists. Such copies are only counted.
/// `pool` keeps the bumps: pool stamps do not see them, and the general
/// path's Direct and guest slots must hold as without the helper.
pub(crate) fn copy_written(dst: usize, len: usize) {
    use crate::backend::metal_refresh_ahead::{self as ahead, Mode};
    if ahead::mode() == Mode::Buffers {
        ahead::note_copy_kept(len as u64);
    } else {
        crate::descriptor::slot_memory_changed_range(dst as u64, len as u64, ahead::BumpSource::Copy);
    }
    #[cfg(windows)]
    {
        crate::backend::metal::streamed_texture_bytes_written(dst as u64, len as u64);
        count(Count::CopyDirtyMark);
    }
}

/// Title ranges GPU byte copies wrote, by the submission that carries them:
/// marked written ([`CpuWork`]'s `copied`) once that submission completed,
/// as a worker memmove's destination is, so CPU-staged title textures there
/// are uploaded again.
#[derive(Default)]
pub(crate) struct GpuCopied {
    /// `(serial, dst, len)`, serials not decreasing.
    pending: std::collections::VecDeque<(u64, usize, usize)>,
}

impl GpuCopied {
    pub(crate) const fn new() -> Self {
        Self { pending: std::collections::VecDeque::new() }
    }

    pub(crate) fn push(&mut self, serial: u64, dst: usize, len: usize) {
        self.pending.push_back((serial, dst, len));
    }

    /// The ranges of submissions up to `serial`, oldest first.
    pub(crate) fn completed(&mut self, serial: u64) -> Vec<(usize, usize)> {
        let n = self.pending.iter().take_while(|&&(at, _, _)| at <= serial).count();
        self.pending.drain(..n).map(|(_, dst, len)| (dst, len)).collect()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// The CPU work of one flight, in the order it was attached. The completion
/// worker takes what is there ([`Self::take`]) and runs it without the
/// flights lock, then the rest ([`Self::run`]) under it. Taken ops stay
/// listed until then, so a memory wait still finds them as producers.
#[derive(Default)]
pub(crate) struct CpuWork {
    ops: Vec<CpuOp>,
    /// The first `taken` ops belong to the worker.
    taken: usize,
}

impl CpuWork {
    pub(crate) fn push(&mut self, op: CpuOp) {
        self.ops.push(op);
    }

    /// Nothing was attached since the last [`Self::run`].
    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Pending ops attached to this flight (including ones taken by the worker
    /// until the flight finishes).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn ops(&self) -> &[CpuOp] {
        &self.ops
    }

    /// The ops attached and not yet taken, for the worker to run (with
    /// [`run_ops`]) before anything attached after this call.
    pub(crate) fn take(&mut self) -> Vec<CpuOp> {
        let taken = self.ops[self.taken..].to_vec();
        self.taken = self.ops.len();
        taken
    }

    /// Runs the ops not taken, in order, and forgets all of them. `ok` and
    /// `copied` as [`run_ops`].
    pub(crate) fn run(&mut self, ok: bool, committed: impl Fn(usize, usize) -> bool, copied: impl FnMut(usize, usize)) -> Skips {
        let skips = run_ops(&self.ops[self.taken..], ok, committed, copied);
        self.ops.clear();
        self.taken = 0;
        skips
    }

    /// Whether an op attached here and not yet run writes or reads `[at, end)`.
    fn touches(&self, at: u64, end: u64) -> bool {
        self.ops.iter().any(|op| op.touches(at, end))
    }

    /// The newest op that writes into `[address, end)`: whether it leaves
    /// there a value `holds` accepts. Only a value write over the whole range
    /// can; a timestamp or a copy is not known before it runs.
    fn producer(&self, address: u64, end: u64, holds: &impl Fn(u64) -> bool) -> Option<bool> {
        self.ops.iter().rev().find_map(|op| {
            let (start, stop) = op.target();
            (start < end && address < stop).then(|| match *op {
                CpuOp::Write { what: Written::Value(value), .. } =>
                    start <= address && end <= stop && holds(value >> ((address - start) * 8)),
                _ => false,
            })
        })
    }
}

/// The newest producer of `[address, end)` among `flights`, newest first:
/// each flight's serial, its CPU work (`None`: not consulted) and its GPU
/// writes `(address, bytes, value)` in order. A flight's CPU work runs after
/// its GPU writes. `Some((holds, serial))`, as `metal_render::pending_memory_wait`.
pub(crate) fn newest_producer<'a, G: DoubleEndedIterator<Item = (u64, u64, u64)>>(
    flights: impl Iterator<Item = (u64, Option<&'a CpuWork>, G)>,
    address: u64,
    end: u64,
    holds: impl Fn(u64) -> bool,
) -> Option<(bool, u64)> {
    for (serial, cpu, gpu) in flights {
        if let Some(holds) = cpu.and_then(|cpu| cpu.producer(address, end, &holds)) {
            return Some((holds, serial));
        }
        for (start, bytes, value) in gpu.rev() {
            if start < end && address < start + bytes {
                let full = start <= address && end <= start + bytes;
                return Some((full && holds(value >> ((address - start) * 8)), serial));
            }
        }
    }
    None
}

/// The newest flight among `flights` whose CPU work writes or reads
/// `[at, end)`: a release of that memory waits for it. Taken work stays
/// listed until it ran ([`CpuWork::take`]).
pub(crate) fn newest_user<'a>(flights: impl Iterator<Item = (u64, &'a CpuWork)>, at: u64, end: u64) -> Option<u64> {
    flights.filter(|(_, work)| work.touches(at, end)).map(|(serial, _)| serial).max()
}

/// What a line does at a memory wait: the drain's rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValueStep {
    /// A flight writes the value: run behind that flight.
    Behind(u64),
    Block(Block),
    /// Memory holds it.
    Pass,
}

pub(crate) fn value_step(producer: Option<(bool, u64)>, met: impl FnOnce() -> bool) -> ValueStep {
    match producer {
        Some((true, serial)) => ValueStep::Behind(serial),
        Some((false, _)) => ValueStep::Block(Block::ValueRecorded),
        None if !met() => ValueStep::Block(Block::ValueUnrecorded),
        None => ValueStep::Pass,
    }
}

/// The kind of CPU work at the front of a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Front {
    Timestamp,
    Value,
    /// A value write into CPU-only title memory, deferred ([`value_goes`]).
    HostValue,
    Copy,
}

impl Front {
    /// `host`: the write was classed [`ValueGoes::Worker`] when issued.
    pub(crate) fn of(what: Written, host: bool) -> Self {
        match what {
            Written::Value(_) if host => Self::HostValue,
            Written::Value(_) => Self::Value,
            Written::GpuTimestamp | Written::SystemTimestamp => Self::Timestamp,
        }
    }

    fn block(self) -> Block {
        match self {
            Self::Timestamp => Block::WriteTimestamp,
            Self::Value | Self::HostValue => Block::WriteValue,
            Self::Copy => Block::Copy,
        }
    }
}

/// Where a value write the GPU did not take goes, by the memory it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValueGoes {
    /// CPU-only title memory (`TitleRange::Host`) with the switch on: to the
    /// completion worker as the producer of its cell; the title waits for it
    /// at a later present ([`HostLanding`]).
    Worker,
    /// CPU-only title memory, the switch off: held in its line, as before.
    HeldHost,
    /// Memory the GPU or encoding may read: held in its line whatever the switch.
    HeldOther,
}

/// `on`: host value deferral (default, `=0` off) with events. `host`: the write
/// lands in `TitleRange::Host`, which no descriptor, window or encoder reads.
pub(crate) const fn value_goes(on: bool, host: bool) -> ValueGoes {
    match (on, host) {
        (true, true) => ValueGoes::Worker,
        (false, true) => ValueGoes::HeldHost,
        (_, false) => ValueGoes::HeldOther,
    }
}

/// How many presents a host value write may trail: `PresentX(G)` returns
/// once those issued in frames up to `G - 1` landed. 0 would wait for the
/// frame's own; 2 is the deferral that made the title draw less.
pub(crate) const HOST_VALUE_LAG: u64 = 1;

/// Host value writes ([`ValueGoes::Worker`]) by frame, until they landed.
/// A write's frame is its place in the submit mailbox: issued before the
/// present of frame `F` was taken from it, it belongs to a frame up to `F`.
/// The submit thread [`Self::issue`]s it when it reaches a line, then it is
/// [`Self::deferred`] to a flight or [`Self::landed`] (run on that thread,
/// or dropped with its queue). The present's turn [`Self::close`]s its frame.
#[derive(Default)]
pub(crate) struct HostLanding {
    /// The newest frame whose present the submit thread took.
    closed: u64,
    frames: BTreeMap<u64, Pending>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Pending {
    /// Still in a line: neither attached to a flight nor run.
    held: u64,
    /// The newest flight a write was attached to.
    serial: u64,
}

/// What the writes of the frames up to some frame wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Due {
    Landed,
    /// The completion of this flight, whose worker writes them before it
    /// publishes the serial.
    Serial(u64),
    /// The frame's present was not taken yet, or a write is still in a line.
    Lines,
}

impl HostLanding {
    pub(crate) const fn new() -> Self {
        Self { closed: 0, frames: BTreeMap::new() }
    }

    /// A host value write reached a line: its frame.
    pub(crate) fn issue(&mut self) -> u64 {
        let frame = self.closed + 1;
        self.frames.entry(frame).or_default().held += 1;
        frame
    }

    /// Attached to the flight `serial`: it lands when that completes.
    pub(crate) fn deferred(&mut self, frame: u64, serial: u64) {
        if let Some(pending) = self.frames.get_mut(&frame) {
            pending.held = pending.held.saturating_sub(1);
            pending.serial = pending.serial.max(serial);
        }
    }

    /// Run on the submit thread, or dropped with its line.
    pub(crate) fn landed(&mut self, frame: u64) {
        if let Some(pending) = self.frames.get_mut(&frame) {
            pending.held = pending.held.saturating_sub(1);
        }
    }

    /// The submit thread took the present of `frame`: no write joins it later.
    pub(crate) fn close(&mut self, frame: u64) {
        self.closed = self.closed.max(frame);
    }

    /// What the writes of frames up to `through` wait for, `completed` the
    /// newest completed flight. Forgets them once landed.
    pub(crate) fn due(&mut self, through: u64, completed: u64) -> Due {
        if self.closed < through { return Due::Lines; }
        let mut newest = 0;
        for pending in self.frames.range(..=through).map(|(_, pending)| pending) {
            if pending.held != 0 { return Due::Lines; }
            newest = newest.max(pending.serial);
        }
        if newest > completed { return Due::Serial(newest); }
        self.frames.retain(|&frame, _| frame > through);
        Due::Landed
    }
}

/// What [`HostValues::wait_through`] needs from the GPU.
pub(crate) trait Completions {
    /// Shutdown was requested or the device is lost: nothing lands any more.
    fn stopping(&self) -> bool;
    fn completed(&self) -> u64;
    /// Blocks until the flight `serial` completed, or the device is lost.
    fn wait(&mut self, serial: u64);
}

/// [`HostLanding`] shared by the submit thread and the title's presents.
pub(crate) struct HostValues {
    state: Mutex<HostLanding>,
    changed: Condvar,
}

/// How long a title wait sleeps before it looks at the GPU's state again
/// (shutdown and device loss do not notify it).
const LANDING_RECHECK: Duration = Duration::from_millis(50);

impl HostValues {
    pub(crate) const fn new() -> Self {
        Self { state: Mutex::new(HostLanding::new()), changed: Condvar::new() }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HostLanding> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn issue(&self) -> u64 {
        self.lock().issue()
    }

    pub(crate) fn deferred(&self, frame: u64, serial: u64) {
        self.lock().deferred(frame, serial);
        self.changed.notify_all();
    }

    pub(crate) fn landed(&self, frame: u64) {
        self.lock().landed(frame);
        self.changed.notify_all();
    }

    pub(crate) fn close(&self, frame: u64) {
        self.lock().close(frame);
        self.changed.notify_all();
    }

    /// Blocks until the host value writes of frames up to `through` landed,
    /// or `gpu` is stopping. Takes no lock but its own, and none while it
    /// waits for a flight. Whether it had to wait.
    pub(crate) fn wait_through(&self, through: u64, gpu: &mut impl Completions) -> bool {
        let mut waited = false;
        loop {
            if gpu.stopping() { return waited; }
            let due = self.lock().due(through, gpu.completed());
            match due {
                Due::Landed => return waited,
                Due::Serial(serial) => gpu.wait(serial),
                Due::Lines => {
                    let gpu = &*gpu;
                    let state = self.lock();
                    let _ = self.changed.wait_timeout_while(state, LANDING_RECHECK,
                        |landing| !gpu.stopping() && landing.due(through, gpu.completed()) == Due::Lines);
                }
            }
            waited = true;
        }
    }
}

/// Why the completion worker did not take an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// A buffer is open: it began without the wait for the worker's event.
    OpenBuffer,
    /// No flight with the queue's serial is pending, or no event exists.
    Unattached,
}

/// What a drain does with CPU work at the front of a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Attached to the queue's flight: the line moves on.
    Deferred,
    /// The line stops until the queue's GPU work completes.
    Block(Block, Option<Refused>),
    /// Run on this thread now, after the queue's GPU work.
    Run,
}

/// The line's state for [`front_step`].
pub(crate) struct Line {
    /// Forced at a present (or by a drain of everything).
    pub(crate) forced: bool,
    /// Event wakes with chained command buffers: the completion worker may
    /// take CPU work, and a completion wakes the drain.
    pub(crate) events: bool,
    /// This kind of work goes to the completion worker.
    pub(crate) defers: bool,
}

/// `pending`: the queue's latest submission has not completed. `attach`:
/// leaves the op to the completion worker after that submission.
pub(crate) fn front_step(
    front: Front,
    line: Line,
    pending: impl Fn() -> bool,
    attach: impl FnOnce() -> Result<(), Refused>,
) -> Step {
    if line.forced || !pending() { return Step::Run; }
    if !line.events { return Step::Block(front.block(), None); }
    let refused = if line.defers {
        match attach() {
            Ok(()) => return Step::Deferred,
            Err(refused) => Some(refused),
        }
    } else {
        None
    };
    // As before: a copy waits for the completion that wakes the drain.
    if front == Front::Copy && !line.defers { return Step::Block(Block::Copy, None); }
    // Not attached because the flight completed meanwhile: run it now.
    if pending() { Step::Block(front.block(), refused) } else { Step::Run }
}

#[cfg(windows)]
pub(crate) use live::*;

#[cfg(windows)]
mod live {
    use super::{Front, Refused, Step};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Whether `front` goes to the completion worker when events are on.
    pub(crate) fn defers(front: Front) -> bool {
        match front {
            Front::Timestamp => true,
            Front::Value => false,
            Front::HostValue => host_values(),
            Front::Copy => defer_copies(),
        }
    }

    /// Whether `front`'s steps are counted: always.
    pub(crate) fn wanted(front: Front) -> bool {
        match front {
            Front::Timestamp | Front::Value | Front::HostValue => true,
            Front::Copy => true,
        }
    }

    /// Host value writes go to the completion worker ([`super::ValueGoes::Worker`])
    /// whenever the submit thread wakes on events (integ-c5-hv, 2026-11-30:
    /// +28-41% frames in one load group, no underdraw).
    pub(crate) fn host_values() -> bool {
        super::super::submit_events_enabled()
    }

    static HOST_VALUES: super::HostValues = super::HostValues::new();

    /// On the title thread, for a value write the GPU did not take: whether
    /// it goes to the completion worker. Looks up its memory class only when
    /// that or the counters need it.
    pub(crate) fn host_value_write(address: u64, what: crate::queue::Written, bytes: usize) -> bool {
        use crate::backend::metal_memory::TitleRange;
        let on = host_values();
        if !matches!(what, crate::queue::Written::Value(_)) { return false; }
        let len = if bytes == 4 { 4 } else { 8 };
        let host = crate::backend::title_memory::title_memory_resolve(address, len) == TitleRange::Host;
        match super::value_goes(on, host) {
            super::ValueGoes::Worker => return true,
            super::ValueGoes::HeldHost => count(Count::HeldHostValue),
            super::ValueGoes::HeldOther => count(Count::HeldValueNotHost),
        }
        false
    }

    /// On the submit thread: a host value write reached its line. Its frame.
    pub(crate) fn host_value_issued() -> u64 {
        HOST_VALUES.issue()
    }

    /// Attached to the flight `serial` ([`super::Step::Deferred`]).
    pub(crate) fn host_value_deferred(frame: u64, serial: u64) {
        HOST_VALUES.deferred(frame, serial);
    }

    /// Run on the submit thread, or dropped with its line.
    pub(crate) fn host_value_landed(frame: u64) {
        HOST_VALUES.landed(frame);
    }

    /// The submit thread took the present of `frame`.
    pub(crate) fn host_values_presented(frame: u64) {
        if host_values() { HOST_VALUES.close(frame); }
    }

    struct Gpu;

    impl super::Completions for Gpu {
        fn stopping(&self) -> bool {
            crate::backend::metal_shutdown::requested()
        }
        fn completed(&self) -> u64 {
            crate::backend::metal_render::completed_submission()
        }
        fn wait(&mut self, serial: u64) {
            crate::backend::metal_render::wait_submission(serial);
        }
    }

    /// On the title thread in `PresentX(frame)`, holding no lock: returns once
    /// the host value writes of frames up to `frame - lag` landed.
    pub(crate) fn wait_host_values(frame: u64) {
        use crate::backend::metal_frame_profile::{self as profile, Counter};
        if !host_values() { return; }
        let Some(through) = frame.checked_sub(super::HOST_VALUE_LAG).filter(|&through| through > 0) else { return };
        let start = std::time::Instant::now();
        if HOST_VALUES.wait_through(through, &mut Gpu) {
            let us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX).max(1);
            count(Count::HostValueWait);
            add(Count::HostValueWaitUs, us);
            profile::count(Counter::HostValueWaits, 1);
            profile::count(Counter::HostValueWaitUs, us);
        }
    }

    /// Copies with no window go to the completion worker.
    pub(crate) fn defer_copies() -> bool {
        super::super::submit_events_enabled()
    }

    /// Whether a flight's CPU work can hold more than timestamps: memory
    /// waits then look for producers there.
    pub(crate) fn producers_on_cpu() -> bool {
        defer_copies() || host_values()
    }

    /// The per-frame counters of the `MetalSubmitDefer` line.
    #[derive(Clone, Copy)]
    pub(crate) enum Count {
        DeferredValue,
        DeferredTimestamp,
        WorkerCopy,
        GpuByteCopy,
        GpuByteCopyScratch,
        ByteCopyTooLong,
        ByteCopyNoPipeline,
        ByteCopyEncodeFailed,
        ByteCopyCpuFallback,
        CopyDirtyMark,
        WorkerWriteSkip,
        WorkerCopySkip,
        HeldWrite,
        HeldCopy,
        WriteStopNoEvents,
        WriteStopOpenBuffer,
        WriteStopUnattached,
        CopyStopNoEvents,
        CopyStopOpenBuffer,
        CopyStopUnattached,
        ReleaseWait,
        ReleaseWaitUs,
        DeferredHostValue,
        HeldHostValue,
        HeldValueNotHost,
        HostValueWait,
        HostValueWaitUs,
        WorkerValueSkip,
    }

    const COUNTS: usize = Count::WorkerValueSkip as usize + 1;
    static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

    pub(crate) fn count(counter: Count) {
        add(counter, 1);
    }

    pub(crate) fn add(counter: Count, n: u64) {
        if n != 0 {
            COUNTERS[counter as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Counts what the completion worker skipped, and warns the first time:
    /// title memory released under a write or copy left to it.
    pub(crate) fn note_skips(skips: super::Skips) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if skips == super::Skips::default() { return; }
        add(Count::WorkerWriteSkip, skips.writes);
        add(Count::WorkerCopySkip, skips.copies);
        add(Count::WorkerValueSkip, skips.values);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(writes = skips.writes, copies = skips.copies,
                "Metal completion worker skipped CPU work into title memory no longer committed");
        }
    }

    /// A release of title memory waited `waited` for the CPU work of a
    /// flight that writes or reads it ([`super::newest_user`]).
    pub(crate) fn note_release_wait(waited: std::time::Duration) {
        add(Count::ReleaseWait, 1);
        add(Count::ReleaseWaitUs, u64::try_from(waited.as_micros()).unwrap_or(u64::MAX).max(1));
    }

    /// Counts what [`super::front_step`] decided for work whose switch is on.
    pub(crate) fn note_step(front: Front, step: Step) {
        let write = front != Front::Copy;
        match step {
            Step::Deferred => count(match front {
                Front::Value => Count::DeferredValue,
                Front::HostValue => {
                    crate::backend::metal_frame_profile::count(crate::backend::metal_frame_profile::Counter::HostValuesDeferred, 1);
                    Count::DeferredHostValue
                }
                Front::Timestamp => Count::DeferredTimestamp,
                Front::Copy => Count::WorkerCopy,
            }),
            Step::Block(_, refused) => count(match (write, refused) {
                (true, None) => Count::WriteStopNoEvents,
                (true, Some(Refused::OpenBuffer)) => Count::WriteStopOpenBuffer,
                (true, Some(Refused::Unattached)) => Count::WriteStopUnattached,
                (false, None) => Count::CopyStopNoEvents,
                (false, Some(Refused::OpenBuffer)) => Count::CopyStopOpenBuffer,
                (false, Some(Refused::Unattached)) => Count::CopyStopUnattached,
            }),
            Step::Run => {}
        }
    }

    pub(crate) fn finish_frame(frame: u64) {
        let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
        if crate::backend::metal_render::three_d_frame_count() == 0 { return; }
        let n = |counter: Count| counts[counter as usize];
        tracing::info!(
            frame,
            deferred_values = n(Count::DeferredValue),
            deferred_timestamps = n(Count::DeferredTimestamp),
            worker_copies = n(Count::WorkerCopy),
            gpu_byte_copies = n(Count::GpuByteCopy),
            gpu_byte_copies_scratch = n(Count::GpuByteCopyScratch),
            byte_copy_too_long = n(Count::ByteCopyTooLong),
            byte_copy_no_pipeline = n(Count::ByteCopyNoPipeline),
            byte_copy_encode_failed = n(Count::ByteCopyEncodeFailed),
            byte_copy_cpu_fallbacks = n(Count::ByteCopyCpuFallback),
            copy_dirty_marks = n(Count::CopyDirtyMark),
            worker_write_skips = n(Count::WorkerWriteSkip),
            worker_copy_skips = n(Count::WorkerCopySkip),
            held_writes = n(Count::HeldWrite),
            held_copies = n(Count::HeldCopy),
            write_stops_no_events = n(Count::WriteStopNoEvents),
            write_stops_open_buffer = n(Count::WriteStopOpenBuffer),
            write_stops_unattached = n(Count::WriteStopUnattached),
            copy_stops_no_events = n(Count::CopyStopNoEvents),
            copy_stops_open_buffer = n(Count::CopyStopOpenBuffer),
            copy_stops_unattached = n(Count::CopyStopUnattached),
            release_waits = n(Count::ReleaseWait),
            release_wait_us = n(Count::ReleaseWaitUs),
            deferred_host_values = n(Count::DeferredHostValue),
            held_host_values = n(Count::HeldHostValue),
            held_values_not_host = n(Count::HeldValueNotHost),
            host_value_waits = n(Count::HostValueWait),
            host_value_wait_us = n(Count::HostValueWaitUs),
            worker_value_skips = n(Count::WorkerValueSkip),
            "MetalSubmitDefer"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    /// Flights in submission order, each with its CPU work; the completion
    /// worker takes them from the front.
    #[derive(Default)]
    struct Flights {
        pending: VecDeque<(u64, CpuWork)>,
        completed: u64,
    }

    impl Flights {
        fn commit(&mut self, serial: u64) {
            self.pending.push_back((serial, CpuWork::default()));
        }

        /// `metal_render::write_after`.
        fn attach(&mut self, serial: u64, op: CpuOp) -> Result<(), Refused> {
            let (_, work) = self.pending.iter_mut().find(|(s, _)| *s == serial).ok_or(Refused::Unattached)?;
            work.push(op);
            Ok(())
        }

        /// `metal_render::complete_native`: the CPU work, then the serial.
        fn complete_oldest(&mut self) {
            self.complete_oldest_as(false, |_, _| true);
        }

        /// A completion with the device `lost` or not (a command buffer that
        /// failed without that runs its work too) over memory `committed`.
        fn complete_oldest_as(&mut self, lost: bool, committed: impl Fn(usize, usize) -> bool) -> Skips {
            let (serial, mut work) = self.pending.pop_front().expect("a pending flight");
            let skips = work.run(cpu_work_runs(lost), committed, |_, _| {});
            self.completed = serial;
            skips
        }

        fn producer(&self, address: u64, end: u64, holds: impl Fn(u64) -> bool) -> Option<(bool, u64)> {
            newest_producer(
                self.pending.iter().rev().map(|(serial, work)| (*serial, Some(work), std::iter::empty())),
                address, end, holds,
            )
        }
    }

    fn deferring(forced: bool) -> Line {
        Line { forced, events: true, defers: true }
    }

    fn write(at: &Cell<u64>, value: u64) -> CpuOp {
        CpuOp::Write { address: at.as_ptr() as u64, what: Written::Value(value), bytes: 8 }
    }

    #[test]
    fn two_deferred_writes_to_one_address_land_in_line_order() {
        let memory = Cell::new(0u64);
        let mut flights = Flights::default();
        flights.commit(1);
        // Both behind the queue's first flight, then the second behind a later one.
        for (serial, value) in [(1, 10), (1, 11), (2, 12)] {
            if serial == 2 { flights.commit(2); }
            let flights = RefCell::new(&mut flights);
            let step = front_step(Front::Value, deferring(false), || true,
                || flights.borrow_mut().attach(serial, write(&memory, value)));
            assert_eq!(step, Step::Deferred);
        }
        assert_eq!(memory.get(), 0, "nothing lands before its flight completes");
        flights.complete_oldest();
        assert_eq!(memory.get(), 11);
        flights.complete_oldest();
        assert_eq!(memory.get(), 12);
    }

    #[test]
    fn a_line_waiting_for_a_deferred_value_runs_behind_its_flight() {
        let memory = Cell::new(0u64);
        let address = memory.as_ptr() as u64;
        let mut flights = Flights::default();
        flights.commit(4);
        flights.commit(5);
        flights.attach(4, write(&memory, 7)).unwrap();
        let reached = |reference| move |value: u64| value >= reference;
        // The newest producer decides, though memory does not hold it yet.
        let met = Cell::new(false);
        let step = value_step(flights.producer(address, address + 8, reached(7)), || { met.set(true); false });
        assert_eq!(step, ValueStep::Behind(4));
        assert!(!met.get(), "a recorded producer settles the wait");
        // A later copy over the value: unknown until it runs.
        flights.attach(5, CpuOp::Copy { dst: address as usize, src: address as usize + 64, len: 4 }).unwrap();
        assert_eq!(value_step(flights.producer(address, address + 4, reached(7)), || true), ValueStep::Block(Block::ValueRecorded));
        // A value that does not hold, or covers half of the wait.
        let mut flights = Flights::default();
        flights.commit(6);
        flights.attach(6, write(&memory, 3)).unwrap();
        assert_eq!(flights.producer(address, address + 8, reached(7)), Some((false, 6)));
        flights.attach(6, CpuOp::Write { address: address + 4, what: Written::Value(9), bytes: 4 }).unwrap();
        assert_eq!(flights.producer(address, address + 8, reached(0)), Some((false, 6)));
        assert_eq!(flights.producer(address + 4, address + 8, |v| v == 9), Some((true, 6)));
        // Nothing recorded: memory decides.
        assert_eq!(value_step(None, || false), ValueStep::Block(Block::ValueUnrecorded));
        assert_eq!(value_step(None, || true), ValueStep::Pass);
    }

    #[test]
    fn cpu_work_runs_after_the_flights_gpu_writes() {
        let gpu = |writes: Vec<(u64, u64, u64)>| writes.into_iter();
        let mut cpu = CpuWork::default();
        cpu.push(CpuOp::Write { address: 0x100, what: Written::Value(2), bytes: 4 });
        let flights = [(9, Some(&cpu), gpu(vec![(0x100, 4, 1)])), (8, None, gpu(vec![(0x100, 4, 5)]))];
        assert_eq!(newest_producer(flights.into_iter(), 0x100, 0x104, |v| v == 2), Some((true, 9)));
        // Not consulted: the GPU write decides, as before.
        let flights = [(9, None, gpu(vec![(0x100, 4, 1)]))];
        assert_eq!(newest_producer(flights.into_iter(), 0x100, 0x104, |v| v == 2), Some((false, 9)));
    }

    #[test]
    fn a_present_still_forces_the_write_on_the_submit_thread() {
        let attached = Cell::new(false);
        let step = front_step(Front::Value, deferring(true), || true, || { attached.set(true); Ok(()) });
        assert_eq!(step, Step::Run);
        assert!(!attached.get());
        assert_eq!(front_step(Front::Copy, deferring(true), || true, || Ok(())), Step::Run);
    }

    #[test]
    fn without_the_switch_or_events_the_line_stops_as_before() {
        let never = || -> Result<(), Refused> { panic!("not attachable") };
        let off = Line { forced: false, events: true, defers: false };
        assert_eq!(front_step(Front::Value, off, || true, never), Step::Block(Block::WriteValue, None));
        assert_eq!(front_step(Front::Copy, Line { defers: false, ..deferring(false) }, || true, never), Step::Block(Block::Copy, None));
        let no_events = Line { forced: false, events: false, defers: true };
        assert_eq!(front_step(Front::Timestamp, no_events, || true, never), Step::Block(Block::WriteTimestamp, None));
        // Its GPU work is done: run it now.
        assert_eq!(front_step(Front::Value, deferring(false), || false, never), Step::Run);
    }

    #[test]
    fn a_refused_attach_stops_with_its_reason_or_runs_if_the_flight_completed() {
        let open = || Err(Refused::OpenBuffer);
        assert_eq!(front_step(Front::Value, deferring(false), || true, open), Step::Block(Block::WriteValue, Some(Refused::OpenBuffer)));
        let checks = Cell::new(0);
        let pending = || { checks.set(checks.get() + 1); checks.get() == 1 };
        assert_eq!(front_step(Front::Copy, deferring(false), pending, || Err(Refused::Unattached)), Step::Run);
    }

    #[test]
    fn taken_work_runs_first_and_later_appends_follow_in_order() {
        let memory = Cell::new(0u64);
        let address = memory.as_ptr() as u64;
        let mut work = CpuWork::default();
        work.push(write(&memory, 1));
        work.push(write(&memory, 2));
        // The worker takes what is attached, under the lock.
        let taken = work.take();
        assert_eq!(taken.len(), 2);
        // Still a producer for a memory wait while it runs unlocked.
        assert_eq!(work.producer(address, address + 8, &|v| v == 2), Some(true));
        // Attached while the worker runs the taken ops without the lock.
        work.push(write(&memory, 3));
        assert_eq!(work.producer(address, address + 8, &|v| v == 3), Some(true), "the newest decides");
        run_ops(&taken, true, |_, _| true, |_, _| {});
        assert_eq!(memory.get(), 2);
        // Back under the lock: only what was appended runs, after.
        work.run(true, |_, _| true, |_, _| {});
        assert_eq!(memory.get(), 3);
        assert!(work.is_empty());
        assert!(work.take().is_empty());
        // A second take hands over only what came after the first.
        work.push(write(&memory, 4));
        assert_eq!(work.take().len(), 1);
        work.push(write(&memory, 5));
        assert_eq!(work.take().len(), 1);
        work.run(true, |_, _| true, |_, _| panic!("no copy"));
        assert_eq!(memory.get(), 3, "taken ops are the worker's to run");
    }

    #[test]
    fn a_failed_command_buffer_still_runs_its_work_unless_the_device_is_lost() {
        let memory = Cell::new(0u64);
        let mut work = CpuWork::default();
        work.push(write(&memory, 1));
        let taken = work.take();
        work.push(write(&memory, 2));
        // The flight's command buffer failed and the device lives: the held
        // path would wait for the serial and write, so the worker writes.
        assert!(cpu_work_runs(false));
        assert_eq!(run_ops(&taken, cpu_work_runs(false), |_, _| true, |_, _| {}), Skips::default());
        assert_eq!(memory.get(), 1);
        work.run(cpu_work_runs(false), |_, _| true, |_, _| {});
        assert_eq!(memory.get(), 2);
        // A lost device drops taken and appended work alike.
        work.push(write(&memory, 6));
        let taken = work.take();
        work.push(write(&memory, 7));
        run_ops(&taken, cpu_work_runs(true), |_, _| true, |_, _| {});
        work.run(cpu_work_runs(true), |_, _| true, |_, _| {});
        assert_eq!(memory.get(), 2);
        assert!(work.is_empty());
    }

    #[test]
    fn a_release_waits_for_the_flight_whose_work_writes_or_reads_its_range() {
        let mut memory = [1u8, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0];
        let base = memory.as_mut_ptr() as usize;
        let mut flights = Flights::default();
        for serial in 1..=3 { flights.commit(serial); }
        flights.attach(1, CpuOp::Write { address: (base + 12) as u64, what: Written::Value(0x0909_0909), bytes: 4 }).unwrap();
        flights.attach(2, CpuOp::Copy { dst: base + 8, src: base, len: 4 }).unwrap();
        let user = |flights: &Flights, at: usize, len: usize| newest_user(
            flights.pending.iter().map(|(serial, work)| (*serial, work)), at as u64, (at + len) as u64);
        // Its destination, its source, a write: the newest flight touching the range.
        assert_eq!(user(&flights, base + 8, 8), Some(2));
        assert_eq!(user(&flights, base + 2, 1), Some(2));
        assert_eq!(user(&flights, base + 12, 4), Some(1));
        assert_eq!(user(&flights, base + 4, 4), None, "nothing touches it: no wait");
        // `metal_render::wait_cpu_work_over`, then the release, then the
        // title allocates the same address again.
        let release = |flights: &mut Flights, memory: *mut u8, at: usize, len: usize| {
            if let Some(serial) = user(flights, at, len) {
                while flights.completed < serial { flights.complete_oldest(); }
            }
            // SAFETY: `at..at + len` lies in `memory`, which outlives this.
            unsafe { std::ptr::write_bytes(memory.add(at - base), 0xee, len) };
        };
        release(&mut flights, memory.as_mut_ptr(), base + 8, 8);
        assert_eq!(flights.completed, 2, "the flights up to the copy's completed first");
        while !flights.pending.is_empty() { flights.complete_oldest(); }
        assert_eq!(memory[8..], [0xee; 8], "the copy and the write landed before the release, not over the new contents");
        // Taken by the worker and running without the lock: still waited for.
        let mut work = CpuWork::default();
        work.push(CpuOp::Copy { dst: base, src: base + 8, len: 4 });
        let _taken = work.take();
        assert_eq!(newest_user([(4, &work)].into_iter(), base as u64, base as u64 + 1), Some(4));
        work.run(true, |_, _| true, |_, _| panic!("taken"));
        assert_eq!(newest_user([(4, &work)].into_iter(), base as u64, base as u64 + 1), None);
    }

    #[test]
    fn copies_after_the_line_moved_on_stale_buffer_slots_over_their_destination() {
        use crate::descriptor::SlotMemory;
        let wrappers = |at: usize, len: usize| SlotMemory::for_range(at as u64, len as u64).wrappers;
        // A worker memmove.
        let mut memory = [7u8; 16];
        let base = memory.as_mut_ptr() as usize;
        let before = wrappers(base + 8, 8);
        let mut work = CpuWork::default();
        work.push(CpuOp::Copy { dst: base + 8, src: base, len: 8 });
        run_ops(&work.take(), true, |_, _| true, copy_written);
        assert_ne!(wrappers(base + 8, 8), before, "a slot resolved over the destination resolves again");
        // A GPU byte copy, once its submission completed. A 4 MiB bucket no
        // other test notes.
        let (dst, len) = (0x5_1234_0010_usize, 24);
        let before = wrappers(dst, len);
        let mut copied = GpuCopied::default();
        copied.push(7, dst, len);
        copied.completed(6).into_iter().for_each(|(dst, len)| copy_written(dst, len));
        assert_eq!(wrappers(dst, len), before, "not before it completed");
        copied.completed(7).into_iter().for_each(|(dst, len)| copy_written(dst, len));
        assert_ne!(wrappers(dst, len), before);
    }

    #[test]
    fn a_worker_write_into_released_memory_is_skipped_and_counted() {
        let memory = Cell::new(0u64);
        let address = memory.as_ptr() as u64;
        let released = address as usize + 4;
        let committed = |at: usize, len: usize| at + len <= released;
        let mut work = CpuWork::default();
        // An 8-byte timestamp over the released half, a 4-byte value before it.
        work.push(CpuOp::Write { address, what: Written::GpuTimestamp, bytes: 8 });
        work.push(CpuOp::Write { address, what: Written::Value(5), bytes: 4 });
        work.push(CpuOp::Write { address: address + 4, what: Written::Value(6), bytes: 4 });
        let taken = work.take();
        let skips = run_ops(&taken, true, committed, |_, _| panic!("no copy"));
        assert_eq!(skips, Skips { writes: 2, copies: 0, values: 1 });
        assert_eq!(memory.get(), 5, "only the write inside committed memory lands");
        // The same rule under the lock, for copies too.
        work.push(CpuOp::Write { address: address + 4, what: Written::SystemTimestamp, bytes: 8 });
        work.push(CpuOp::Copy { dst: released, src: address as usize, len: 4 });
        assert_eq!(work.run(true, committed, |_, _| panic!("no copy")), Skips { writes: 1, copies: 1, values: 0 });
        assert_eq!(memory.get(), 5);
        // A lost device drops its work without counting it as skipped.
        work.push(CpuOp::Write { address: address + 4, what: Written::Value(7), bytes: 4 });
        assert_eq!(work.run(cpu_work_runs(true), committed, |_, _| {}), Skips::default());
    }

    #[test]
    fn gpu_byte_copies_mark_their_destination_once_their_submission_completed() {
        let mut copied = GpuCopied::default();
        copied.push(3, 0x1000, 5);
        copied.push(3, 0x2001, 7);
        copied.push(4, 0x3003, 1);
        assert!(copied.completed(2).is_empty(), "nothing marked before its submission completes");
        assert_eq!(copied.completed(3), [(0x1000, 5), (0x2001, 7)]);
        assert!(!copied.is_empty());
        // A later completion covers every earlier serial.
        copied.push(6, 0x4000, 2);
        assert_eq!(copied.completed(9), [(0x3003, 1), (0x4000, 2)]);
        assert!(copied.is_empty());
    }

    #[test]
    fn a_late_byte_copy_is_a_marked_memmove_and_warns_once() {
        let mut memory = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let base = memory.as_mut_ptr() as usize;
        let first = AtomicBool::new(false);
        let mut marked = Vec::new();
        // Overlapping by one byte, unaligned: a memmove; one range released.
        let copies = [(base + 1, base + 2, 5), (base, base + 12, 4)];
        let warn = run_late_copies(&copies, &first, |at, _| at != base + 12, |dst, len| marked.push((dst, len)));
        assert!(warn, "the first late copy warns");
        assert_eq!(memory, [1, 2, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(marked, [(base + 2, 5)], "the made copy is marked written, the skipped one is not");
        let warn = run_late_copies(&[(base, base + 8, 1)], &first, |_, _| true, |dst, len| marked.push((dst, len)));
        assert!(!warn, "later ones do not");
        assert_eq!(memory[8], 1);
        assert_eq!(marked.len(), 2);
        assert!(!run_late_copies(&[], &AtomicBool::new(false), |_, _| true, |_, _| {}), "nothing ran");
    }

    #[test]
    fn a_deferred_copy_is_a_memmove_after_earlier_writes() {
        let mut memory = [1u8, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0];
        let base = memory.as_mut_ptr() as usize;
        let mut work = CpuWork::default();
        work.push(CpuOp::Write { address: base as u64, what: Written::Value(0x0909_0909), bytes: 4 });
        work.push(CpuOp::Copy { dst: base + 1, src: base, len: 8 });
        // A range the held path would skip stays as it was.
        work.push(CpuOp::Copy { dst: base + 12, src: base, len: 4 });
        let mut copied = Vec::new();
        work.run(true, |at, _| at != base + 12, |dst, len| copied.push((dst, len)));
        assert_eq!(memory, [9, 9, 9, 9, 9, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(copied, [(base + 1, 8)], "only a copy made is marked");
        let mut failed = CpuWork::default();
        failed.push(CpuOp::Copy { dst: base, src: base + 8, len: 8 });
        failed.run(false, |_, _| true, |_, _| panic!("nothing copied"));
        assert!(failed.is_empty());
        assert_eq!(memory[0], 9);
    }

    #[test]
    fn only_values_into_host_memory_go_to_the_worker_and_only_with_the_switch() {
        assert_eq!(value_goes(true, true), ValueGoes::Worker);
        assert_eq!(value_goes(false, true), ValueGoes::HeldHost);
        assert_eq!(value_goes(true, false), ValueGoes::HeldOther);
        assert_eq!(value_goes(false, false), ValueGoes::HeldOther);
        assert_eq!(Front::of(Written::Value(1), true), Front::HostValue);
        assert_eq!(Front::of(Written::Value(1), false), Front::Value);
        assert_eq!(Front::of(Written::GpuTimestamp, true), Front::Timestamp);
        // A host value the switch does not defer stops the line as any value does.
        let never = || -> Result<(), Refused> { panic!("not attachable") };
        let off = Line { forced: false, events: true, defers: false };
        assert_eq!(front_step(Front::HostValue, off, || true, never), Step::Block(Block::WriteValue, None));
        assert_eq!(front_step(Front::HostValue, deferring(true), || true, never), Step::Run, "a present forces it");
    }

    #[test]
    fn a_wait_for_a_host_value_runs_behind_the_flight_it_went_to() {
        let memory = Cell::new(0u64);
        let address = memory.as_ptr() as u64;
        let mut flights = Flights::default();
        flights.commit(3);
        flights.commit(4);
        let mut landing = HostLanding::new();
        let frame = landing.issue();
        let step = {
            let flights = RefCell::new(&mut flights);
            front_step(Front::HostValue, deferring(false), || true, || flights.borrow_mut().attach(3, write(&memory, 5)))
        };
        assert_eq!(step, Step::Deferred);
        landing.deferred(frame, 3);
        // Another queue waits for the cell to reach 5: behind flight 3, not blocked.
        let met = Cell::new(false);
        let step = value_step(flights.producer(address, address + 8, |v| v >= 5), || { met.set(true); false });
        assert_eq!(step, ValueStep::Behind(3));
        assert!(!met.get());
        assert_eq!(landing.due(frame, 2), Due::Lines, "its present was not taken yet");
        landing.close(frame);
        assert_eq!(landing.due(frame, 2), Due::Serial(3));
        flights.complete_oldest();
        assert_eq!(memory.get(), 5, "written before the serial is published");
        assert_eq!(landing.due(frame, flights.completed), Due::Landed);
    }

    /// A GPU that completes flights in order, only when someone waits for
    /// them. A flight that fails without device loss completes the same way
    /// (`complete_native`: its work runs, then its serial is published).
    struct Lazy<'a> {
        flights: &'a mut Flights,
        lost: bool,
    }

    impl Completions for Lazy<'_> {
        fn stopping(&self) -> bool { self.lost }
        fn completed(&self) -> u64 { self.flights.completed }
        fn wait(&mut self, serial: u64) {
            while self.flights.completed < serial && !self.lost {
                self.flights.complete_oldest_as(self.lost, |_, _| true);
            }
        }
    }

    /// `frames` title frames: each issues GPU work (one or two flights) and
    /// a host value write behind its last flight, then presents. `PresentX(G)`
    /// waits through `G - lag`. Per present, the frames whose write had
    /// landed when it returned.
    fn title(lag: u64, frames: u64) -> Vec<Vec<u64>> {
        let cells: Vec<Cell<u64>> = (0..=frames).map(|_| Cell::new(0)).collect();
        let host = HostValues::new();
        let mut flights = Flights::default();
        let mut serial = 0;
        let mut seen = Vec::new();
        for frame in 1..=frames {
            for _ in 0..1 + frame % 2 {
                serial += 1;
                flights.commit(serial);
            }
            // The submit thread takes the write into its line, then defers it.
            let issued = host.issue();
            assert_eq!(issued, frame);
            flights.attach(serial, write(&cells[frame as usize], frame)).unwrap();
            host.deferred(issued, serial);
            // It takes the present; the title waits in PresentX(frame).
            host.close(frame);
            if let Some(through) = frame.checked_sub(lag).filter(|&through| through > 0) {
                host.wait_through(through, &mut Lazy { flights: &mut flights, lost: false });
            }
            seen.push((1..=frames).filter(|&f| cells[f as usize].get() == f).collect());
        }
        seen
    }

    #[test]
    fn with_lag_one_present_g_returns_once_every_host_value_up_to_g_minus_one_landed() {
        for (at, landed) in title(1, 6).into_iter().enumerate() {
            let present = at as u64 + 1;
            assert_eq!(landed, (1..present).collect::<Vec<_>>(), "PresentX({present})");
        }
        // Lag 0: the frame's own write too.
        for (at, landed) in title(0, 4).into_iter().enumerate() {
            assert_eq!(landed, (1..=at as u64 + 1).collect::<Vec<_>>());
        }
    }

    #[test]
    fn lag_two_lets_present_g_return_before_frame_g_minus_one_landed() {
        // The control: the bound the deferral that made the title draw less had.
        let seen = title(2, 5);
        assert_eq!(seen[2], [1], "PresentX(3) returns with frame 2's value still out");
        assert_eq!(seen[4], [1, 2, 3], "PresentX(5): frame 4's still out");
    }

    #[test]
    fn a_host_value_into_released_memory_is_skipped_and_ends_the_wait() {
        let memory = Cell::new(0u64);
        let address = memory.as_ptr() as usize;
        let host = HostValues::new();
        let mut flights = Flights::default();
        flights.commit(1);
        let frame = host.issue();
        flights.attach(1, write(&memory, 9)).unwrap();
        host.deferred(frame, 1);
        host.close(frame);
        // The title released the page before the flight completed.
        let skips = flights.complete_oldest_as(false, |at, _| at != address);
        assert_eq!(skips, Skips { writes: 1, copies: 0, values: 1 });
        assert_eq!(memory.get(), 0);
        assert!(!host.wait_through(frame, &mut Lazy { flights: &mut flights, lost: false }), "landed: nothing to wait for");
    }

    #[test]
    fn a_held_host_value_or_an_untaken_present_holds_the_wait_until_the_submit_thread_moves() {
        use std::sync::atomic::AtomicU64;
        struct Idle(AtomicU64);
        impl Completions for Idle {
            fn stopping(&self) -> bool { false }
            fn completed(&self) -> u64 { self.0.load(Ordering::Relaxed) }
            fn wait(&mut self, serial: u64) { self.0.fetch_max(serial, Ordering::Relaxed); }
        }
        let host = HostValues::new();
        let frame = host.issue();
        let returned = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(host.wait_through(frame, &mut Idle(AtomicU64::new(0))));
                returned.store(true, Ordering::Release);
            });
            std::thread::sleep(Duration::from_millis(20));
            host.close(frame);
            std::thread::sleep(Duration::from_millis(20));
            assert!(!returned.load(Ordering::Acquire), "the write is still in its line");
            // Run on the submit thread, or dropped with its queue.
            host.landed(frame);
        });
        assert!(returned.load(Ordering::Acquire));
    }

    #[test]
    fn device_loss_or_shutdown_ends_the_wait() {
        // A flight that never completes: the device is lost.
        let mut flights = Flights::default();
        flights.commit(1);
        let host = HostValues::new();
        let frame = host.issue();
        host.deferred(frame, 1);
        host.close(frame);
        assert!(!host.wait_through(frame, &mut Lazy { flights: &mut flights, lost: true }));
        assert_eq!(flights.completed, 0);
        // A write still in its line and a present not taken, then a loss
        // nobody notifies the wait of: it looks again within the recheck.
        struct Losing<'a>(&'a AtomicBool);
        impl Completions for Losing<'_> {
            fn stopping(&self) -> bool { self.0.load(Ordering::Acquire) }
            fn completed(&self) -> u64 { 0 }
            fn wait(&mut self, _: u64) {}
        }
        let host = HostValues::new();
        host.issue();
        let lost = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| {
                let start = std::time::Instant::now();
                host.wait_through(1, &mut Losing(&lost));
                start.elapsed()
            });
            std::thread::sleep(Duration::from_millis(10));
            lost.store(true, Ordering::Release);
            assert!(waiting.join().unwrap() < Duration::from_secs(1));
        });
    }

    #[test]
    fn a_frame_is_due_only_with_every_earlier_frame() {
        let mut landing = HostLanding::new();
        let one = landing.issue();
        landing.deferred(one, 7);
        landing.close(1);
        let two = landing.issue();
        assert_eq!(two, 2);
        assert_eq!(landing.due(1, 7), Due::Landed, "a later frame's write does not hold an earlier one");
        landing.close(2);
        assert_eq!(landing.due(2, 7), Due::Lines);
        landing.deferred(two, 9);
        assert_eq!(landing.due(2, 8), Due::Serial(9));
        assert_eq!(landing.due(2, 9), Due::Landed);
        // Presents taken out of order keep the newest.
        landing.close(1);
        assert_eq!(landing.issue(), 3);
    }
}
