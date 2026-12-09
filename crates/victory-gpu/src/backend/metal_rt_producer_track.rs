//! `VICTORY_METAL_RT_TARGETED_SETTLE=1|shadow` (W12-192), with
//! `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1` on: the RT read's CPU settle
//! (`metal_async_queue::settle_lanes`) waits only up to the newest committed
//! command buffer that could have written title memory, not up to the newest
//! committed buffer of either lane.
//!
//! What a TLAS run reads on the CPU (instance tables, pointer arrays, BLAS
//! geometry, BLAS addresses) lives in title memory. A committed buffer is a
//! producer when it could write any of it:
//! - every compute-lane buffer ([`Producers::compute`]);
//! - a direct-lane buffer unless the submission path proved it writes no
//!   buffer memory ([`Producers::direct_write`]). The proof is an exhaustive
//!   match over the ops of every submission encoded into it
//!   ([`submission_writes`]): a dispatch, a draw whose shaders store or write
//!   images (`writes_shader_memory`: bindless stores, typed buffer views,
//!   attachmentless UAV passes), a buffer copy or write, a texture readback
//!   into a buffer, an RT build, MetalFX, the skin fill all count, and so do
//!   the value writes, UAV writebacks and readbacks its commit carries. A
//!   buffer committed by any other path (presents, splash, side buffers) has
//!   no proof and counts as a producer ([`take_proof`]), as does one whose
//!   recording failed;
//! - a committed buffer of either lane the guest queue attached a deferred
//!   CPU write or copy to (`metal_render::write_after`, [`attached`]): the
//!   completion worker runs it before the buffer counts as complete.
//!
//! Completion follows commit order across both lanes, so a wait for the
//! newest producer covers every producer before it; the buffers it skips
//! are direct-lane buffers committed after it that only draw, clear, resolve
//! or copy textures. The wait keeps `W12-169c`'s safety unchanged: it is the
//! same bounded wait (`wait_bounded`: budget, shutdown, lost device,
//! stalled-serial fast fail), a timeout still reads nothing (`TimedOut`), and
//! the producer serials are atomics set inside the commit closure, with no
//! Metal call under `FLIGHTS`.
//!
//! Address-level narrowing (settling only up to the newest producer whose
//! writes can overlap the TLAS ranges) is not done: almost every producer is
//! a bindless dispatch whose write set is unknown, which would fail closed
//! to the same serial.
//!
//! `shadow` keeps the full settle and counts what the targeted one would have
//! saved: one `[vm-rt-settle]` line every [`LOG_PERIOD`] frames with RT
//! settles (`stalls_avoided`: waits the targeted settle skips outright,
//! `narrowed`: waits it ends earlier, `target_serial_delta`: serials it does
//! not wait for, `mismatch`: targets past the full one, always 0).

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_async_queue::Lane;

/// Frames per `[vm-rt-settle]` line.
pub(crate) const LOG_PERIOD: u64 = 60;

/// `VICTORY_METAL_RT_TARGETED_SETTLE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset or anything else: the full settle, nothing tracked.
    #[default]
    Off,
    /// `shadow`: the full settle, the targeted one counted.
    Shadow,
    /// `1`: the targeted settle.
    On,
}

impl Mode {
    pub(crate) fn parse(value: Option<&OsStr>) -> Self {
        match value.and_then(OsStr::to_str) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var_os("VICTORY_METAL_RT_TARGETED_SETTLE").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Metal RT: targeted settle (VICTORY_METAL_RT_TARGETED_SETTLE)");
        }
        mode
    })
}

/// Whether producers are tracked at all: off, the hooks do nothing.
/// `VICTORY_METAL_RT_ORDERED_SETTLE` reads the direct-lane producer too.
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off || super::metal_rt_ordered_settle::enabled()
}

/// The newest committed serial of each kind of producer (0: none).
#[derive(Debug, Default)]
pub(crate) struct Producers {
    /// Newest committed compute-lane buffer.
    pub(crate) compute: AtomicU64,
    /// Newest committed direct-lane buffer that may write buffer memory.
    pub(crate) direct_write: AtomicU64,
    /// Newest committed buffer of either lane a CPU write or copy was
    /// attached to (`write_after`): `VICTORY_METAL_RT_ORDERED_SETTLE=skip`
    /// still waits for it.
    pub(crate) cpu: AtomicU64,
}

impl Producers {
    pub(crate) const fn new() -> Self {
        Self { compute: AtomicU64::new(0), direct_write: AtomicU64::new(0), cpu: AtomicU64::new(0) }
    }

    /// Buffer `serial` of `lane` was committed (or retired unrecorded);
    /// `writes`: it may write buffer memory ([`take_proof`]).
    pub(crate) fn committed(&self, lane: Lane, serial: u64, writes: bool) {
        match lane {
            Lane::Compute => { self.compute.fetch_max(serial, Ordering::Release); }
            Lane::Direct if writes => { self.direct_write.fetch_max(serial, Ordering::Release); }
            Lane::Direct => {}
        }
    }

    /// A deferred CPU write or copy was attached to the committed buffer
    /// `serial`: it writes once that buffer completes, so it is a producer.
    pub(crate) fn attached(&self, serial: u64) {
        self.direct_write.fetch_max(serial, Ordering::Release);
        self.cpu.fetch_max(serial, Ordering::Release);
    }

    /// The newest committed producer of either kind.
    pub(crate) fn newest(&self) -> u64 {
        self.compute.load(Ordering::Acquire).max(self.direct_write.load(Ordering::Acquire))
    }
}

/// The targeted settle target: `full` (the newest committed buffer, if not
/// complete) narrowed to the newest producer; `None` once that completed.
/// Never past `full`, so never the buffer being encoded.
pub(crate) fn targeted(full: Option<u64>, producer: u64, completed: u64) -> Option<u64> {
    let target = producer.min(full?);
    (target > completed).then_some(target)
}

/// What the targeted settle saved against the full one, since the last line.
#[derive(Debug, Default)]
pub(crate) struct Stats {
    pub(crate) settles: AtomicU64,
    pub(crate) stalls_avoided: AtomicU64,
    pub(crate) narrowed: AtomicU64,
    pub(crate) target_serial_delta: AtomicU64,
    pub(crate) mismatch: AtomicU64,
}

impl Stats {
    pub(crate) const fn new() -> Self {
        Self {
            settles: AtomicU64::new(0),
            stalls_avoided: AtomicU64::new(0),
            narrowed: AtomicU64::new(0),
            target_serial_delta: AtomicU64::new(0),
            mismatch: AtomicU64::new(0),
        }
    }

    fn note(&self, full: Option<u64>, targeted: Option<u64>, completed: u64) {
        let Some(full) = full else {
            if targeted.is_some() { self.mismatch.fetch_add(1, Ordering::Relaxed); }
            return;
        };
        self.settles.fetch_add(1, Ordering::Relaxed);
        match targeted {
            None => {
                self.stalls_avoided.fetch_add(1, Ordering::Relaxed);
                self.target_serial_delta.fetch_add(full - completed, Ordering::Relaxed);
            }
            Some(t) if t > full => { self.mismatch.fetch_add(1, Ordering::Relaxed); }
            Some(t) if t < full => {
                self.narrowed.fetch_add(1, Ordering::Relaxed);
                self.target_serial_delta.fetch_add(full - t, Ordering::Relaxed);
            }
            Some(_) => {}
        }
    }

    /// `[settles, stalls_avoided, narrowed, target_serial_delta, mismatch]`, reset.
    pub(crate) fn take(&self) -> [u64; 5] {
        [&self.settles, &self.stalls_avoided, &self.narrowed, &self.target_serial_delta, &self.mismatch]
            .map(|c| c.swap(0, Ordering::Relaxed))
    }
}

/// The target `settle_lanes` waits for under `mode`: `full` off and in
/// shadow (which counts the targeted one in `stats`), the targeted one on.
pub(crate) fn choose(mode: Mode, full: Option<u64>, producers: &Producers, completed: u64, stats: &Stats) -> Option<u64> {
    if mode == Mode::Off { return full; }
    let targeted = targeted(full, producers.newest(), completed);
    stats.note(full, targeted, completed);
    if mode == Mode::On { targeted } else { full }
}

pub(crate) static PRODUCERS: Producers = Producers::new();
pub(crate) static STATS: Stats = Stats::new();

/// The settle target for `settle_lanes`: [`choose`] on the live state.
pub(crate) fn settle_target(full: Option<u64>, completed: u64) -> Option<u64> {
    choose(mode(), full, &PRODUCERS, completed, &STATS)
}

/// From the commit closure: buffer `serial` of `lane` got its serial.
pub(crate) fn committed(lane: Lane, serial: u64, writes: bool) {
    if enabled() { PRODUCERS.committed(lane, serial, writes); }
}

/// Under the flights lock, before `write_after` returns: a CPU write or
/// copy rides on the committed buffer `serial`.
pub(crate) fn attached(serial: u64) {
    if enabled() { PRODUCERS.attached(serial); }
}

/// The `[vm-rt-settle]` line for `frame`, if one is due.
pub(crate) fn line(frame: u64, mode: Mode, stats: &Stats) -> Option<String> {
    if mode == Mode::Off || !frame.is_multiple_of(LOG_PERIOD) { return None; }
    let [settles, stalls_avoided, narrowed, delta, mismatch] = stats.take();
    let mode = if mode == Mode::On { "on" } else { "shadow" };
    Some(format!("[vm-rt-settle] frame={frame} mode={mode} settles={settles} stalls_avoided={stalls_avoided} \
        narrowed={narrowed} target_serial_delta={delta} mismatch={mismatch}"))
}

/// At a present (lanes on).
pub(crate) fn frame_done(frame: u64) {
    if let Some(line) = line(frame, mode(), &STATS) {
        tracing::info!("{line}");
    }
}

/// Whether the command buffer the submission path records may write buffer
/// memory, from the submissions encoded into it so far. A fresh buffer
/// starts with `Proof::default()` (nothing encoded).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Proof {
    pub(crate) writes: bool,
}

impl Proof {
    /// A submission whose ops [`submission_writes`] classified went into it.
    pub(crate) fn with(self, writes: bool) -> Self {
        Self { writes: self.writes || writes }
    }
}

thread_local! {
    /// The proof for the very next `commit_native` on this thread, set by
    /// the submission path just before it commits ([`vouch`]).
    static VOUCHED: Cell<Option<Proof>> = const { Cell::new(None) };
}

/// The submission path commits a buffer it recorded with `proof`.
pub(crate) fn vouch(proof: Proof) {
    VOUCHED.set(Some(proof));
}

/// At the start of `commit_native`: whether the buffer may write buffer
/// memory. No proof (any other commit path) counts as a write, and so do
/// the value writes, writebacks and readbacks of the commit (`carries`).
pub(crate) fn take_proof(carries: bool) -> bool {
    VOUCHED.take().is_none_or(|proof| proof.writes) || carries
}

/// Whether any op of a submission may write buffer memory. An exhaustive
/// match: a new op kind does not compile until it is classified.
#[cfg(windows)]
pub(crate) fn submission_writes(ops: &[&super::metal_render::MetalOp]) -> bool {
    use super::metal_render::MetalOp;
    enabled() && ops.iter().any(|op| match op {
        // Shader stores, image stores (typed buffer views), attachmentless
        // UAV passes: bindless, so any title address.
        MetalOp::Draw(draw) => draw.pso.writes_shader_memory || !draw.trace_uavs.is_empty(),
        MetalOp::Compute(_)
        | MetalOp::SkinFill(_)
        | MetalOp::Upscale(_)
        | MetalOp::Rt(_)
        | MetalOp::Write { .. }
        | MetalOp::WriteBuffer { .. }
        | MetalOp::CopyTextureToBuffer { .. }
        | MetalOp::CopyMemory { .. }
        | MetalOp::CopyBuffer { .. } => true,
        // Textures only (render targets, depth, resolves, texture copies
        // and uploads), or nothing on the GPU.
        MetalOp::Wait(_)
        | MetalOp::DepthToNative { .. }
        | MetalOp::UavBarrier(_)
        | MetalOp::ClearRtv { .. }
        | MetalOp::ClearDsv { .. }
        | MetalOp::ClearRects { .. }
        | MetalOp::Resolve { .. }
        | MetalOp::Discard { .. }
        | MetalOp::ResolveUnread { .. }
        | MetalOp::CopyTexture { .. }
        | MetalOp::CopyBufferToTexture { .. } => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_one_and_shadow_only() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("1"))), Mode::On);
        assert_eq!(Mode::parse(Some(OsStr::new("shadow"))), Mode::Shadow);
        for off in ["", "0", "true", " 1", "Shadow", "on"] {
            assert_eq!(Mode::parse(Some(OsStr::new(off))), Mode::Off, "{off:?}");
        }
    }

    #[test]
    fn only_writing_direct_buffers_and_every_compute_buffer_are_producers() {
        let p = Producers::new();
        p.committed(Lane::Direct, 3, true);
        p.committed(Lane::Direct, 4, false);
        assert_eq!(p.newest(), 3);
        p.committed(Lane::Compute, 5, false);
        assert_eq!(p.newest(), 5);
        p.committed(Lane::Direct, 6, false);
        assert_eq!(p.newest(), 5);
        p.committed(Lane::Direct, 7, true);
        assert_eq!(p.newest(), 7);
        // Out-of-order records never move a serial back.
        p.committed(Lane::Direct, 2, true);
        assert_eq!(p.newest(), 7);
    }

    #[test]
    fn a_cpu_write_attached_after_commit_makes_a_graphics_only_buffer_a_producer() {
        let p = Producers::new();
        p.committed(Lane::Direct, 9, true);
        p.committed(Lane::Direct, 10, false);
        assert_eq!(targeted(Some(10), p.newest(), 8), Some(9));
        assert_eq!(p.cpu.load(Ordering::Relaxed), 0, "GPU producers carry no CPU write");
        p.attached(10);
        // W12-215 skip waits for it, and for nothing GPU-only.
        assert_eq!(p.cpu.load(Ordering::Relaxed), 10);
        assert_eq!(targeted(Some(10), p.newest(), 8), Some(10));
        assert_eq!(targeted(Some(10), p.newest(), 9), Some(10), "the attached write still runs");
        // An older attach never moves the producer back.
        p.attached(4);
        assert_eq!((p.newest(), p.cpu.load(Ordering::Relaxed)), (10, 10));
    }

    #[test]
    fn targeted_settle_never_passes_the_full_target_and_skips_completed_producers() {
        // Graphics-only buffers 6..=9 after producer 5: wait for 5 only.
        assert_eq!(targeted(Some(9), 5, 2), Some(5));
        // Producer complete: no wait although 9 runs.
        assert_eq!(targeted(Some(9), 5, 5), None);
        // Nothing in flight: nothing to wait for.
        assert_eq!(targeted(None, 5, 9), None);
        // A producer past `full` (not possible: both from the same commit)
        // is clamped to it, never the buffer being encoded.
        assert_eq!(targeted(Some(9), 12, 2), Some(9));
    }

    #[test]
    fn shadow_waits_in_full_and_counts_the_savings() {
        let p = Producers::new();
        let s = Stats::new();
        p.committed(Lane::Direct, 4, true);
        assert_eq!(choose(Mode::Shadow, Some(9), &p, 2, &s), Some(9));
        assert_eq!(choose(Mode::Shadow, Some(9), &p, 4, &s), Some(9));
        assert_eq!(choose(Mode::Shadow, None, &p, 9, &s), None);
        assert_eq!(s.take(), [2, 1, 1, 5 + 5, 0]);
        assert_eq!(choose(Mode::On, Some(9), &p, 2, &s), Some(4));
        assert_eq!(choose(Mode::On, Some(9), &p, 4, &s), None);
        assert_eq!(choose(Mode::Off, Some(9), &p, 4, &s), Some(9));
        assert_eq!(s.take(), [2, 1, 1, 10, 0]);
    }

    #[test]
    fn unproven_buffers_and_commit_carried_writes_are_producers() {
        assert!(take_proof(false), "no proof: another commit path");
        vouch(Proof::default());
        assert!(!take_proof(false), "a proven graphics-only buffer");
        assert!(take_proof(false), "a proof is used once");
        vouch(Proof::default());
        assert!(take_proof(true), "its commit carries value writes, writebacks or readbacks");
        vouch(Proof::default().with(false).with(false));
        assert!(!take_proof(false), "graphics-only submissions only");
        vouch(Proof::default().with(false).with(true).with(false));
        assert!(take_proof(false), "one writing submission makes the buffer a producer");
    }

    #[test]
    fn line_is_due_every_period_and_resets() {
        let s = Stats::new();
        s.note(Some(9), None, 3);
        assert_eq!(line(1, Mode::Shadow, &s), None);
        assert_eq!(line(LOG_PERIOD, Mode::Off, &s), None);
        let text = line(LOG_PERIOD, Mode::Shadow, &s).unwrap();
        assert!(text.contains("mode=shadow settles=1 stalls_avoided=1 narrowed=0 target_serial_delta=6 mismatch=0"), "{text}");
        assert!(line(2 * LOG_PERIOD, Mode::On, &s).unwrap().contains("settles=0"));
    }
}
