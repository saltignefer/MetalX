//! `fence_wait` by call site (W12-206), with `VICTORY_METAL_FRAME_PROFILE=1`:
//! one `[vm-fence-wait]` line per present splits the frame profile's
//! `fence_wait` stage into the waits that charge it, so a jump in that stage
//! names its caller instead of being guessed.
//!
//! A site guard measures only where the frame profile charges `fence_wait`
//! (a thread inside a profile scope, `metal_frame_profile::charged`), and
//! only the outermost guard of a thread counts: a held CPU write that waits
//! through `wait_submission` is one `held_write` wait, not a `held_write`
//! and a `submission` one. The sites then sum to the stage's time, up to the
//! profile's own nesting. Off, a guard is one relaxed `OnceLock` load.

#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// A CPU wait that charges `fence_wait`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// `queue.rs` `Held::MetalWrite`: a guest queue's value write waits for its queue's flight.
    HeldWrite,
    /// `queue.rs` `Held::MetalCopy`: a guest queue's CPU copy waits for its queue's flight.
    HeldCopy,
    /// `MetalBackend::wait_for_gpu`: one command buffer's `waitUntilCompleted`.
    GpuWait,
    /// `MetalBackend::reclaim_retired`: the retired-texture backstop.
    Reclaim,
    /// The RT read's settle before a TLAS instance read (`metal_async_queue::settle_lanes`).
    RtSettle,
    /// An RT ring partition reused mid-frame (`metal_async_queue::settle_serial`).
    RtRing,
    /// The texture-upload budget (`commit_texture_uploads`).
    UploadBudget,
    /// Any other `wait_submission` caller.
    Submission,
    /// Any other `wait_submission_bounded` caller.
    Bounded,
}

pub(crate) const SITES: usize = 9;

impl Site {
    pub(crate) const ALL: [Self; SITES] = [
        Self::HeldWrite,
        Self::HeldCopy,
        Self::GpuWait,
        Self::Reclaim,
        Self::RtSettle,
        Self::RtRing,
        Self::UploadBudget,
        Self::Submission,
        Self::Bounded,
    ];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::HeldWrite => "held_write",
            Self::HeldCopy => "held_copy",
            Self::GpuWait => "gpu_wait",
            Self::Reclaim => "reclaim",
            Self::RtSettle => "rt_settle",
            Self::RtRing => "rt_ring",
            Self::UploadBudget => "upload_budget",
            Self::Submission => "submission",
            Self::Bounded => "bounded",
        }
    }
}

/// Waits and their wall microseconds per site, since the last line.
#[derive(Debug)]
pub(crate) struct Sites {
    waits: [AtomicU64; SITES],
    us: [AtomicU64; SITES],
}

impl Sites {
    pub(crate) const fn new() -> Self {
        Self { waits: [const { AtomicU64::new(0) }; SITES], us: [const { AtomicU64::new(0) }; SITES] }
    }

    pub(crate) fn add(&self, site: Site, us: u64) {
        self.waits[site as usize].fetch_add(1, Ordering::Relaxed);
        self.us[site as usize].fetch_add(us, Ordering::Relaxed);
    }

    /// `(waits, us)` per site, reset.
    pub(crate) fn take(&self) -> [(u64, u64); SITES] {
        std::array::from_fn(|i| (self.waits[i].swap(0, Ordering::Relaxed), self.us[i].swap(0, Ordering::Relaxed)))
    }

    /// The `[vm-fence-wait]` line for `frame`: `<site>_us` and `<site>_n`
    /// per site, in [`Site::ALL`] order, and their total.
    pub(crate) fn line(&self, frame: u64) -> String {
        use std::fmt::Write;
        let taken = self.take();
        let mut line = format!("[vm-fence-wait] frame={frame} total_us={}", taken.iter().map(|&(_, us)| us).sum::<u64>());
        for (site, (waits, us)) in Site::ALL.into_iter().zip(taken) {
            let _ = write!(line, " {}_us={us} {}_n={waits}", site.name(), site.name());
        }
        line
    }
}

thread_local! {
    /// Site guards open on this thread: only the outermost one counts.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Measures until dropped; inert unless [`Guard::outermost`] measured.
#[must_use]
pub(crate) struct Guard {
    open: bool,
    measure: Option<(Site, std::time::Instant)>,
}

impl Guard {
    /// A guard for `site` on this thread; `measure`: the profile charges here.
    fn outermost(site: Site, measure: bool) -> Self {
        if !measure {
            return Self { open: false, measure: None };
        }
        let depth = DEPTH.get();
        DEPTH.set(depth + 1);
        Self { open: true, measure: (depth == 0).then(|| (site, std::time::Instant::now())) }
    }

    fn close(&mut self) -> Option<(Site, u64)> {
        if !std::mem::take(&mut self.open) {
            return None;
        }
        DEPTH.set(DEPTH.get().saturating_sub(1));
        self.measure.take().map(|(site, start)| (site, start.elapsed().as_micros() as u64))
    }
}

pub(crate) static SITES_SEEN: Sites = Sites::new();

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some((site, us)) = self.close() {
            SITES_SEEN.add(site, us);
        }
    }
}

/// A wait at `site` begins (inert with the frame profile off, or on a thread
/// it does not charge).
#[cfg(windows)]
pub(crate) fn guard(site: Site) -> Guard {
    Guard::outermost(site, super::metal_frame_profile::charged())
}

/// At a present, with the frame profile on.
#[cfg(windows)]
pub(crate) fn frame_done(frame: u64) {
    if super::metal_frame_profile::enabled() {
        tracing::info!("{}", SITES_SEEN.line(frame));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_outermost_guard_of_a_thread_counts() {
        let sites = Sites::new();
        {
            let mut outer = Guard::outermost(Site::HeldWrite, true);
            let mut inner = Guard::outermost(Site::Submission, true);
            assert!(inner.close().is_none(), "the nested wait is the outer site's");
            let (site, _) = outer.close().expect("outermost measures");
            sites.add(site, 7);
        }
        assert_eq!(DEPTH.get(), 0);
        let taken = sites.take();
        assert_eq!(taken[Site::HeldWrite as usize], (1, 7));
        assert_eq!(taken[Site::Submission as usize], (0, 0));
        // A later guard on the same thread is outermost again.
        let mut next = Guard::outermost(Site::RtSettle, true);
        assert_eq!(next.close().map(|(site, _)| site), Some(Site::RtSettle));
    }

    #[test]
    fn an_uncharged_guard_neither_measures_nor_hides_a_later_one() {
        let mut off = Guard::outermost(Site::HeldCopy, false);
        let mut on = Guard::outermost(Site::RtSettle, true);
        assert_eq!(on.close().map(|(site, _)| site), Some(Site::RtSettle));
        assert!(off.close().is_none());
        assert_eq!(DEPTH.get(), 0);
    }

    #[test]
    fn the_line_names_every_site_and_resets() {
        let sites = Sites::new();
        sites.add(Site::RtSettle, 12_500);
        sites.add(Site::HeldWrite, 300);
        sites.add(Site::HeldWrite, 60);
        let line = sites.line(42);
        assert!(line.starts_with("[vm-fence-wait] frame=42 total_us=12860 held_write_us=360 held_write_n=2 "), "{line}");
        assert!(line.contains(" rt_settle_us=12500 rt_settle_n=1 "), "{line}");
        for site in Site::ALL {
            assert!(line.contains(&format!(" {}_us=", site.name())), "{line}");
        }
        assert!(sites.line(43).contains("total_us=0 "), "taken");
        let names: std::collections::HashSet<_> = Site::ALL.into_iter().map(Site::name).collect();
        assert_eq!(names.len(), SITES);
    }
}
