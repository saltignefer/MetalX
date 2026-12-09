//! The title's console shutdown handler and opt-in limits.

use std::time::Duration;

#[cfg(any(windows, test))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(windows)]
use anyhow::{Context, Result};

/// Handle console control events on the Win32 callback thread.
#[cfg(windows)]
pub fn install_console_handler() -> Result<()> {
    use windows_sys::Win32::System::Console::{
        CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, SetConsoleCtrlHandler,
    };

    unsafe extern "system" fn handle(event: u32) -> i32 {
        match event {
            CTRL_C_EVENT | CTRL_BREAK_EVENT => exit_after_shutdown(130, true),
            CTRL_CLOSE_EVENT => exit_after_shutdown(0, true),
            _ => 0,
        }
    }

    // SAFETY: the callback has the Win32 signature and lives for the process.
    if unsafe { SetConsoleCtrlHandler(Some(handle), 1) } == 0 {
        return Err(std::io::Error::last_os_error()).context("installing victory console handler");
    }
    Ok(())
}

#[cfg(windows)]
fn exit_after_shutdown(code: i32, force_if_pending: bool) -> i32 {
    static SHUTDOWN: AtomicBool = AtomicBool::new(false);
    if claim_shutdown(&SHUTDOWN) {
        victory_hle::request_graceful_shutdown();
        write_pgo_profile();
        std::process::exit(code);
    }
    if force_if_pending {
        write_pgo_profile();
        std::process::exit(code);
    }
    1
}

/// `std::process::exit` is `ExitProcess` on MSVC and skips the CRT `atexit`
/// hook where the LLVM profiler writes its `.profraw`, so a `-Cprofile-generate`
/// build (`--cfg victory_pgo_gen`) writes it here. Other builds compile nothing.
#[cfg(windows)]
#[allow(unexpected_cfgs)]
fn write_pgo_profile() {
    #[cfg(victory_pgo_gen)]
    {
        unsafe extern "C" {
            fn __llvm_profile_write_file() -> core::ffi::c_int;
        }
        // SAFETY: the profiler runtime links this symbol under -Cprofile-generate.
        let rc = unsafe { __llvm_profile_write_file() };
        eprintln!("victory: pgo profile write rc={rc}");
    }
}

/// A `-Cprofile-generate` build zeroes the profiler counters once, at the
/// `PGO_RESET_AT_3D_FRAME`th presented 3D frame, so the `.profraw` holds only
/// steady 3D frames and not the boot, shader loading and the first frames.
#[cfg(windows)]
#[allow(unexpected_cfgs)]
const PGO_GEN: bool = cfg!(victory_pgo_gen);
#[cfg(windows)]
const PGO_RESET_AT_3D_FRAME: u64 = 15;

#[cfg(windows)]
#[allow(unexpected_cfgs)]
fn reset_pgo_counters(observed: u64) {
    #[cfg(victory_pgo_gen)]
    {
        unsafe extern "C" {
            fn __llvm_profile_reset_counters();
        }
        // SAFETY: the profiler runtime links this symbol under -Cprofile-generate.
        unsafe { __llvm_profile_reset_counters() };
        eprintln!("victory: pgo counters reset at 3d_frame={observed}");
    }
    #[cfg(not(victory_pgo_gen))]
    let _ = observed;
}

#[cfg(any(windows, test))]
fn claim_shutdown(shutdown: &AtomicBool) -> bool {
    !shutdown.swap(true, Ordering::AcqRel)
}

#[cfg(test)]
#[test]
fn only_first_shutdown_request_claims_the_drain() {
    let shutdown = AtomicBool::new(false);
    assert!(claim_shutdown(&shutdown));
    assert!(!claim_shutdown(&shutdown));
}

/// Starts the watchdog when any configured limit is a positive integer.
/// `after_3d_seconds` (`VICTORY_EXIT_AFTER_3D_SECS`) counts from the first
/// presented 3D frame: the FHD route is a time-driven cutscene, so a fixed
/// 3D time covers the same stretch of it in fast and slow arms, where a
/// fixed frame count does not (K/operator/AB.md).
#[cfg(windows)]
pub fn start_watchdog(seconds: Option<&str>, frames: Option<&str>, after_3d_seconds: Option<&str>) -> Result<()> {
    let limits = ShutdownLimits {
        timeout: positive_u64(seconds).map(Duration::from_secs),
        frames: positive_u64(frames),
        after_3d: positive_u64(after_3d_seconds).map(Duration::from_secs),
    };
    if limits.timeout.is_none() && limits.frames.is_none() && limits.after_3d.is_none() {
        return Ok(());
    }

    std::thread::Builder::new()
        .name("victory shutdown watchdog".into())
        .spawn(move || {
            let started = std::time::Instant::now();
            let mut first_3d: Option<std::time::Instant> = None;
            let mut pgo_reset_pending = PGO_GEN;
            let poll_interval = if limits.after_3d.is_some() {
                Duration::from_millis(50)
            } else if limits.frames.is_some() || PGO_GEN {
                Duration::from_millis(250)
            } else {
                Duration::MAX
            };
            let counts_frames = limits.frames.is_some() || limits.after_3d.is_some() || PGO_GEN;
            let (reason, observed, elapsed) = loop {
                let observed = if counts_frames { victory_hle::metal_3d_frames() } else { 0 };
                if first_3d.is_none() && observed > 0 {
                    first_3d = Some(std::time::Instant::now());
                }
                if pgo_reset_pending && observed >= PGO_RESET_AT_3D_FRAME {
                    pgo_reset_pending = false;
                    reset_pgo_counters(observed);
                }
                let elapsed = started.elapsed();
                let since_3d = first_3d.map(|first| first.elapsed());
                if let Some(reason) = limits.reached(elapsed, observed, since_3d) {
                    break (reason, observed, elapsed);
                }
                let wait = limits.timeout.map_or(poll_interval, |timeout| {
                    poll_interval.min(timeout.saturating_sub(elapsed))
                });
                std::thread::sleep(wait);
            };
            match reason {
                ShutdownReason::Seconds(seconds) => {
                    tracing::info!(
                        seconds,
                        "graceful shutdown requested after VICTORY_EXIT_AFTER_SECS"
                    );
                }
                ShutdownReason::Frames(frames) => {
                    tracing::info!(
                        frames,
                        observed,
                        elapsed_secs = elapsed.as_secs_f64(),
                        "graceful shutdown requested after VICTORY_EXIT_AFTER_3D_FRAMES"
                    );
                }
                ShutdownReason::After3dSeconds(seconds) => {
                    tracing::info!(
                        seconds,
                        observed,
                        elapsed_secs = elapsed.as_secs_f64(),
                        "graceful shutdown requested after VICTORY_EXIT_AFTER_3D_SECS"
                    );
                }
            }
            exit_after_shutdown(0, false);
        })
        .context("starting victory shutdown watchdog")?;
    Ok(())
}

struct ShutdownLimits {
    timeout: Option<Duration>,
    frames: Option<u64>,
    /// Time since the first presented 3D frame.
    after_3d: Option<Duration>,
}

#[derive(Debug, PartialEq, Eq)]
enum ShutdownReason {
    Seconds(u64),
    Frames(u64),
    After3dSeconds(u64),
}

impl ShutdownLimits {
    fn reached(&self, elapsed: Duration, observed: u64, since_3d: Option<Duration>) -> Option<ShutdownReason> {
        if let Some(timeout) = self.timeout.filter(|&timeout| elapsed >= timeout) {
            return Some(ShutdownReason::Seconds(timeout.as_secs()));
        }
        if let Some(after) = self.after_3d.filter(|&after| since_3d.is_some_and(|since| since >= after)) {
            return Some(ShutdownReason::After3dSeconds(after.as_secs()));
        }
        self.frames
            .filter(|&frames| observed >= frames)
            .map(ShutdownReason::Frames)
    }
}

fn positive_u64(value: Option<&str>) -> Option<u64> {
    value?.parse().ok().filter(|&value| value > 0)
}

#[cfg(test)]
#[test]
fn shutdown_limits_accept_only_positive_u64_values() {
    for value in [
        None,
        Some(""),
        Some("0"),
        Some("-1"),
        Some("1.5"),
        Some("18446744073709551616"),
    ] {
        assert_eq!(positive_u64(value), None, "{value:?}");
    }
    assert_eq!(positive_u64(Some("1")), Some(1));
    assert_eq!(positive_u64(Some("18446744073709551615")), Some(u64::MAX));
}

#[cfg(test)]
#[test]
fn shutdown_limits_trigger_independently() {
    let timeout = Duration::from_secs(10);
    let frame_only = ShutdownLimits {
        timeout: None,
        frames: Some(64),
        after_3d: None,
    };
    assert_eq!(frame_only.reached(timeout, 63, None), None);
    assert_eq!(
        frame_only.reached(timeout, 64, None),
        Some(ShutdownReason::Frames(64))
    );

    let time_only = ShutdownLimits {
        timeout: Some(timeout),
        frames: None,
        after_3d: None,
    };
    assert_eq!(time_only.reached(Duration::from_secs(9), u64::MAX, None), None);
    assert_eq!(
        time_only.reached(timeout, 0, None),
        Some(ShutdownReason::Seconds(10))
    );
}

#[cfg(test)]
#[test]
fn shutdown_limits_fire_the_first_observed_trigger() {
    let timeout = Duration::from_secs(10);
    let before = timeout - Duration::from_millis(1);
    let limits = ShutdownLimits {
        timeout: Some(timeout),
        frames: Some(64),
        after_3d: None,
    };
    assert_eq!(limits.reached(before, 63, None), None);
    assert_eq!(limits.reached(before, 66, None), Some(ShutdownReason::Frames(64)));
    assert_eq!(
        limits.reached(timeout, 63, None),
        Some(ShutdownReason::Seconds(10))
    );
    assert_eq!(
        limits.reached(timeout, 64, None),
        Some(ShutdownReason::Seconds(10))
    );
}

#[cfg(test)]
#[test]
fn shutdown_after_3d_seconds_counts_from_the_first_3d_frame() {
    let limits = ShutdownLimits { timeout: None, frames: Some(240), after_3d: Some(Duration::from_secs(24)) };
    let long = Duration::from_secs(600);
    assert_eq!(limits.reached(long, 0, None), None, "no 3D frame yet: the loading time does not count");
    assert_eq!(limits.reached(long, 200, Some(Duration::from_millis(23_999))), None);
    assert_eq!(limits.reached(long, 200, Some(Duration::from_secs(24))), Some(ShutdownReason::After3dSeconds(24)));
    assert_eq!(limits.reached(long, 240, Some(Duration::from_secs(20))), Some(ShutdownReason::Frames(240)),
               "a frame limit still stops a fast arm first");
}
