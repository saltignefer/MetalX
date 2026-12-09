//! Frames-in-flight pacing of `PresentX`.
//!
//! A present used to wait for the frame it had just submitted: a queue that
//! still held work behind a bottom-of-pipe write or a memory wait was run to
//! its end first, with one wait for the whole GPU per held part. A present
//! now goes into its queue's line behind that work, the title records the
//! next frame meanwhile, and the present waits only for the frame `limit`
//! presents before it.

use std::collections::VecDeque;
use std::sync::Mutex;

/// A `CAMetalLayer` hands out three drawables, one of them on glass.
const LAYER_DRAWABLES: usize = 3;
/// The most presented frames the GPU may still owe. One more would wait in
/// `nextDrawable`, and the staging rings have a slot per frame in flight
/// plus the one being encoded.
pub(crate) const MAX_IN_FLIGHT: usize = LAYER_DRAWABLES - 1;

/// With MetalFX frame generation a frame takes two drawables (the made-up
/// one and its own), so only one frame fits in flight beside the one on glass.
pub(crate) const MAX_IN_FLIGHT_FRAMEGEN: usize = 1;

/// `VICTORY_METAL_MAX_IN_FLIGHT`: how many presented frames the GPU may
/// still owe when the next one is presented. `0` drains the frame at its own
/// present, as before. `framegen` (`VICTORY_METALFX_FG=1`) caps it at
/// [`MAX_IN_FLIGHT_FRAMEGEN`].
pub(crate) fn in_flight(value: Option<&str>, framegen: bool) -> usize {
    let most = if framegen { MAX_IN_FLIGHT_FRAMEGEN } else { MAX_IN_FLIGHT };
    value.and_then(|v| v.trim().parse::<usize>().ok()).map_or(most, |n| n.min(most))
}

struct Frame {
    frame: u64,
    /// Queue lines that still hold work from before the frame's present.
    held: u32,
    /// The frame's last submission, once its present has been shown.
    serial: u64,
}

/// What a present waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    Open,
    /// A queue line still holds work of this frame.
    Held(u64),
    /// The frame is on the GPU up to this submission.
    Submitted(u64),
}

/// The presented frames that have not finished, oldest first.
pub(crate) struct Pacer {
    frames: VecDeque<Frame>,
}

impl Pacer {
    pub(crate) const fn new() -> Self {
        Self { frames: VecDeque::new() }
    }

    /// `frame` was presented while `held` queue lines held work from before it.
    pub(crate) fn presented(&mut self, frame: u64, held: u32) {
        self.frames.push_back(Frame { frame, held, serial: 0 });
    }

    /// A queue line ran everything it held from before the frame's present.
    pub(crate) fn reached(&mut self, frame: u64) {
        if let Some(found) = self.frames.iter_mut().find(|f| f.frame == frame) {
            found.held = found.held.saturating_sub(1);
        }
    }

    /// The frame's present was shown; `serial` is the last submission before
    /// the next frame's.
    pub(crate) fn submitted(&mut self, frame: u64, serial: u64) {
        if let Some(found) = self.frames.iter_mut().find(|f| f.frame == frame) {
            found.serial = found.serial.max(serial);
        }
    }

    /// Whether a queue line still holds work from before a present.
    pub(crate) fn outstanding(&self) -> bool {
        self.frames.iter().any(|f| f.held != 0)
    }

    fn gate(&mut self, frame: u64, limit: usize, completed: u64) -> Gate {
        while self.frames.front().is_some_and(|f| f.held == 0 && f.serial <= completed) {
            self.frames.pop_front();
        }
        match self.frames.front() {
            Some(oldest) if oldest.frame.saturating_add(limit as u64) <= frame => {
                if oldest.held != 0 { Gate::Held(oldest.frame) } else { Gate::Submitted(oldest.serial) }
            }
            _ => Gate::Open,
        }
    }

    /// Stops waiting for the frames up to `through`: their marks went with a
    /// released queue, or the GPU is shutting down.
    fn abandon(&mut self, through: u64) {
        self.frames.retain(|f| f.frame > through);
    }
}

/// What pacing needs from the GPU and the guest queues.
pub(crate) trait Flights {
    /// Shutdown was requested or the device is lost.
    fn stopping(&self) -> bool;
    fn completed(&self) -> u64;
    fn latest(&self) -> u64;
    /// Blocks until the submission has run on the GPU.
    fn wait(&mut self, serial: u64);
    /// Runs what the queues hold as far as it is free to run. `presented`
    /// also forces what they held at a present, whatever it waits for.
    fn release(&mut self, presented: bool);
}

fn lock(pacer: &Mutex<Pacer>) -> std::sync::MutexGuard<'_, Pacer> {
    pacer.lock().unwrap_or_else(|e| e.into_inner())
}

/// Before `frame` is presented: waits for the frame `limit` presents before
/// it and for nothing later. Returns how often a queue line of that frame
/// had to be waited for.
pub(crate) fn pace(pacer: &Mutex<Pacer>, limit: usize, frame: u64, flights: &mut impl Flights) -> u32 {
    let mut drains = 0;
    loop {
        if flights.stopping() {
            lock(pacer).abandon(frame);
            return drains;
        }
        let completed = flights.completed();
        let gate = lock(pacer).gate(frame, limit, completed);
        match gate {
            Gate::Open => return drains,
            Gate::Submitted(serial) => flights.wait(serial),
            // The next submission to finish may be what the line waits for.
            Gate::Held(_) if flights.latest() > completed => {
                drains += 1;
                flights.wait(completed + 1);
                flights.release(false);
            }
            // Nothing on the GPU will free it.
            Gate::Held(held) => {
                flights.release(true);
                let mut pacer = lock(pacer);
                if pacer.gate(frame, limit, flights.completed()) == Gate::Held(held) {
                    pacer.abandon(held);
                }
            }
        }
    }
}

/// Runs what the queues hold. Work held since a present that no submission
/// in flight can free is forced, as a present used to force it: a wait is
/// not kept across frames. Returns whether it was.
pub(crate) fn settle(pacer: &Mutex<Pacer>, flights: &mut impl Flights) -> bool {
    let before = flights.latest();
    let idle = before <= flights.completed();
    flights.release(false);
    let forced = idle && flights.latest() == before && lock(pacer).outstanding();
    if forced {
        flights.release(true);
    }
    forced
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU that finishes a submission only when it is waited for, and
    /// queue lines that free a frame once a given submission has finished.
    #[derive(Default)]
    struct Gpu {
        completed: u64,
        latest: u64,
        stopping: bool,
        waits: Vec<u64>,
        forced: u32,
        /// `(frame, the submission its line waits for, its present's submission)`.
        lines: Vec<(u64, u64, u64)>,
    }

    struct Run<'a>(&'a Mutex<Pacer>, &'a mut Gpu);

    impl Flights for Run<'_> {
        fn stopping(&self) -> bool {
            self.1.stopping
        }
        fn completed(&self) -> u64 {
            self.1.completed
        }
        fn latest(&self) -> u64 {
            self.1.latest
        }
        fn wait(&mut self, serial: u64) {
            self.1.waits.push(serial);
            self.1.completed = self.1.completed.max(serial);
        }
        fn release(&mut self, presented: bool) {
            let gpu = &mut *self.1;
            gpu.forced += u32::from(presented);
            let completed = gpu.completed;
            let mut pacer = lock(self.0);
            gpu.lines.retain(|&(frame, needs, serial)| {
                let free = presented || needs <= completed;
                if free {
                    pacer.submitted(frame, serial);
                    pacer.reached(frame);
                    gpu.latest = gpu.latest.max(serial);
                }
                !free
            });
        }
    }

    /// Presents `frame` with its work on the GPU up to `serial`.
    fn present(pacer: &Mutex<Pacer>, gpu: &mut Gpu, limit: usize, frame: u64, serial: u64) -> u32 {
        let drains = pace(pacer, limit, frame, &mut Run(pacer, gpu));
        gpu.latest = gpu.latest.max(serial);
        let mut pacer = lock(pacer);
        pacer.presented(frame, 0);
        pacer.submitted(frame, serial);
        drains
    }

    #[test]
    fn two_frames_are_presented_without_a_wait_and_the_third_waits_for_the_first() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu::default();
        assert_eq!(present(&pacer, &mut gpu, 2, 1, 10), 0);
        assert_eq!(present(&pacer, &mut gpu, 2, 2, 20), 0);
        assert!(gpu.waits.is_empty(), "no frame waits for itself or the one before");
        assert_eq!(present(&pacer, &mut gpu, 2, 3, 30), 0);
        assert_eq!(gpu.waits, [10]);
        assert_eq!(present(&pacer, &mut gpu, 2, 4, 40), 0);
        assert_eq!(gpu.waits, [10, 20]);
        assert_eq!(gpu.forced, 0);
    }

    #[test]
    fn one_frame_in_flight_waits_for_the_previous_frame() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu::default();
        present(&pacer, &mut gpu, 1, 1, 10);
        assert!(gpu.waits.is_empty());
        present(&pacer, &mut gpu, 1, 2, 20);
        assert_eq!(gpu.waits, [10]);
    }

    #[test]
    fn a_frame_the_gpu_finished_is_not_waited_for() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu::default();
        present(&pacer, &mut gpu, 2, 1, 10);
        present(&pacer, &mut gpu, 2, 2, 20);
        gpu.completed = 10;
        present(&pacer, &mut gpu, 2, 3, 30);
        assert!(gpu.waits.is_empty());
    }

    /// A present behind held work stays in its queue's line: neither its own
    /// frame nor the next one waits for it, and the frame after waits one
    /// submission at a time until the line is free.
    #[test]
    fn a_held_present_is_waited_for_two_frames_later_and_only_as_far_as_its_line() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu { latest: 5, ..Gpu::default() };
        assert_eq!(pace(&pacer, 2, 1, &mut Run(&pacer, &mut gpu)), 0);
        lock(&pacer).presented(1, 1);
        gpu.lines.push((1, 2, 6));
        assert!(!settle(&pacer, &mut Run(&pacer, &mut gpu)), "the GPU may still free the line");
        assert_eq!(present(&pacer, &mut gpu, 2, 2, 7), 0);
        assert!(gpu.waits.is_empty());

        assert_eq!(present(&pacer, &mut gpu, 2, 3, 8), 2);
        // Submissions 1 and 2 free the line; then the frame's own present.
        assert_eq!(gpu.waits, [1, 2, 6]);
        assert_eq!(gpu.forced, 0);
    }

    #[test]
    fn work_no_flight_can_free_is_forced_once_the_gpu_is_idle() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu { completed: 4, latest: 4, ..Gpu::default() };
        lock(&pacer).presented(1, 1);
        gpu.lines.push((1, u64::MAX, 4));
        assert!(settle(&pacer, &mut Run(&pacer, &mut gpu)));
        assert!(gpu.lines.is_empty() && !lock(&pacer).outstanding());
        // Nothing was held at a present: an idle GPU forces nothing.
        assert!(!settle(&pacer, &mut Run(&pacer, &mut gpu)));
        assert_eq!(gpu.forced, 1);
        assert!(gpu.waits.is_empty());
    }

    #[test]
    fn a_present_forces_a_stuck_frame_when_it_falls_out_of_the_window() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu::default();
        lock(&pacer).presented(1, 1);
        gpu.lines.push((1, u64::MAX, 0));
        present(&pacer, &mut gpu, 2, 2, 0);
        assert_eq!(gpu.forced, 0);
        assert_eq!(present(&pacer, &mut gpu, 2, 3, 0), 0);
        assert_eq!((gpu.forced, gpu.waits.len()), (1, 0));
    }

    /// A queue released with its marks leaves a frame nothing will reach.
    #[test]
    fn a_frame_whose_marks_are_lost_is_abandoned() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu::default();
        lock(&pacer).presented(1, 1);
        assert_eq!(pace(&pacer, 2, 3, &mut Run(&pacer, &mut gpu)), 0);
        assert!(lock(&pacer).frames.is_empty());
        assert_eq!(gpu.forced, 1);
    }

    #[test]
    fn shutdown_ends_pacing_without_a_wait() {
        let pacer = Mutex::new(Pacer::new());
        let mut gpu = Gpu::default();
        present(&pacer, &mut gpu, 2, 1, 10);
        lock(&pacer).presented(2, 1);
        gpu.latest = 30;
        gpu.stopping = true;
        assert_eq!(pace(&pacer, 2, 3, &mut Run(&pacer, &mut gpu)), 0);
        assert!(gpu.waits.is_empty() && gpu.forced == 0);
        assert!(lock(&pacer).frames.is_empty(), "nothing is left to wait for after shutdown");
    }

    #[test]
    fn the_limit_follows_the_layer_unless_set() {
        assert_eq!(in_flight(None, false), 2);
        assert_eq!(in_flight(Some("1"), false), 1);
        assert_eq!(in_flight(Some(" 2 "), false), 2);
        assert_eq!(in_flight(Some("3"), false), 2, "a fourth drawable does not exist");
        assert_eq!(in_flight(Some("0"), false), 0);
        assert_eq!(in_flight(Some("many"), false), 2);
        // Frame generation: two drawables a frame.
        assert_eq!(in_flight(None, true), 1);
        assert_eq!(in_flight(Some("2"), true), 1);
        assert_eq!(in_flight(Some("many"), true), 1);
        assert_eq!(in_flight(Some("0"), true), 0, "the old drain stays available");
    }
}
