use std::sync::atomic::{AtomicU64, Ordering};

/// Current presented frame number (for one-frame op logging).
pub(crate) static CURRENT_FRAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static THREE_D_FRAMES: AtomicU64 = AtomicU64::new(0);

/// A present while the backend is a null sink (`crate::free_run`): nothing
/// is encoded or shown, the window keeps the last picture. Every present
/// counts as a 3D frame (the sink opens in 3D), so the 3D frame target and
/// the `Metal native present` marks the run tools read go on.
pub(crate) fn null_present(frame: u64) -> bool {
    let frames_3d = THREE_D_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    crate::ab::presented_3d(frames_3d, crate::ab::FrameWork::default());
    #[cfg(windows)]
    if super::metal_submit_trace::active() {
        super::metal_submit_trace::on_present_end(frame, Some(frames_3d));
    }
    CURRENT_FRAME.store(frame, Ordering::Relaxed);
    if frame.is_power_of_two() || frame.is_multiple_of(120) || crate::queue::live_stats() {
        tracing::info!(frame, planes = 0, frames_3d, draws = 0, null = true, ok = true, "Metal native present");
    }
    true
}
