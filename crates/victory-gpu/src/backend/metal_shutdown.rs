//! Orders shutdown against command buffer commits and retains the in-flight
//! handles long enough to check their GPU completion status.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

struct Submissions<T> {
    requested: AtomicBool,
    device_lost: AtomicBool,
    pending: Mutex<Vec<Weak<T>>>,
}

impl<T> Submissions<T> {
    const fn new() -> Self {
        Self {
            requested: AtomicBool::new(false),
            device_lost: AtomicBool::new(false),
            pending: Mutex::new(Vec::new()),
        }
    }

    fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire) || self.device_lost.load(Ordering::Acquire)
    }

    /// `all`: also stop on errors a title may survive (see [`fatal_code`]).
    fn mark_lost(&self, error: &str, all: bool) -> bool {
        let fatal = error.split("MTLCommandBufferErrorDomain Code=").nth(1)
            .and_then(|code| code.split(|ch: char| !ch.is_ascii_digit()).next())
            .and_then(|code| code.parse::<u32>().ok())
            .is_some_and(|code| fatal_code(code, all));
        fatal && !self.device_lost.swap(true, Ordering::AcqRel)
    }

    fn submit(&self, buffer: T, commit: impl FnOnce(&T)) -> Option<Arc<T>> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if self.requested() {
            return None;
        }
        let buffer = Arc::new(buffer);
        pending.retain(|buffer| buffer.strong_count() != 0);
        pending.push(Arc::downgrade(&buffer));
        // Shutdown tracks this buffer even if the native commit is still in progress.
        drop(pending);
        if self.device_lost.load(Ordering::Acquire) { return None; }
        commit(&buffer);
        Some(buffer)
    }

    fn close(&self) -> Option<Vec<Arc<T>>> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if self.requested.swap(true, Ordering::AcqRel) {
            return None;
        }
        Some(
            pending
                .drain(..)
                .filter_map(|buffer| buffer.upgrade())
                .collect(),
        )
    }
}

/// A page fault can leave published GPU state incomplete. Metal may then
/// ignore further submissions (4). Both end submissions, as do 8 and 11.
/// Other command-buffer errors opt in via `VICTORY_METAL_FAIL_FAST_ALL=1`.
fn fatal_code(code: u32, all: bool) -> bool {
    matches!(code, 3 | 4 | 8 | 11) || (all && matches!(code, 1 | 2 | 7 | 9 | 12))
}

fn fail_fast_all(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

/// The three archive shutdown deadlines, measured from the start of
/// shutdown. Unset keeps 4 / 7 / 11 s. `VICTORY_METAL_ARCHIVE_SHUTDOWN_SECS=N`
/// (N > 0) scales them in the same ratio so the last one is N s: a cold seed
/// run has far more pipelines to write than 11 s allow. N is capped at one hour.
pub(crate) fn archive_deadlines(secs: Option<&str>) -> [std::time::Duration; 3] {
    const DEFAULT_MS: [u64; 3] = [4_000, 7_000, 11_000];
    let total_ms = secs.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0)
        .map_or(DEFAULT_MS[2], |n| n.min(3_600) * 1_000);
    DEFAULT_MS.map(|ms| std::time::Duration::from_millis(ms * total_ms / DEFAULT_MS[2]))
}

#[cfg(windows)]
mod native {
    use super::*;
    use std::time::{Duration, Instant};
    use victory_metal::CommandBuffer;
    use victory_metal::sys::{self, WMTCommandBufferStatus as Status};

    static SUBMISSIONS: Submissions<CommandBuffer> = Submissions::new();

    pub(crate) fn requested() -> bool {
        SUBMISSIONS.requested()
    }

    pub(crate) fn device_lost() -> bool {
        SUBMISSIONS.device_lost.load(Ordering::Acquire)
    }

    pub(crate) fn mark_lost(error: &str) -> bool {
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let all = *ALL.get_or_init(|| fail_fast_all(std::env::var_os("VICTORY_METAL_FAIL_FAST_ALL").as_deref()));
        let lost = SUBMISSIONS.mark_lost(error, all);
        if lost {
            super::super::metal_tex_observation::finish(true);
            // Batches not encoded yet are settled as failed: no wait outlasts the loss.
            victory_metal::encode_thread::abandon();
            // Kept resolve views and scratch die with the device.
            victory_metal::clear_resolve::drain_resolve_cache();
        }
        lost
    }

    pub(crate) fn commit(buffer: CommandBuffer) -> Option<Arc<CommandBuffer>> {
        SUBMISSIONS.submit(buffer, CommandBuffer::commit)
    }

    pub(crate) fn request() {
        let Some(mut pending) = SUBMISSIONS.close() else {
            return;
        };
        // No buffer is committed from here: signals parked on the open one complete now.
        super::super::metal_render::release_parked_at_shutdown();
        // (no translation outlives the request: `metal::flush_archive_for_shutdown`)
        victory_shader::budget::cancel_translations();
        // Later batches encode in place; queued ones are still replayed.
        victory_metal::encode_thread::close();
        super::super::metal_tex_observation::finish(true);
        victory_metal::events::wake_all_events();
        super::super::metal_compile_hud::close();
        super::super::metal_e5_parallel_compute::notify_shutdown();
        super::super::metal_parallel_sync_heap::notify_shutdown();
        super::super::metal_e5_parallel_draw::notify_shutdown();
        super::super::metal_par_submit::shutdown();
        let started = Instant::now();
        let deadline = started + if device_lost() { Duration::from_millis(500) } else { Duration::from_secs(20) };
        drain_until(&mut pending, (started + Duration::from_secs(5)).min(deadline));
        if !pending.is_empty() && !device_lost() {
            tracing::info!(buffers = pending.len(), "waiting for Metal command buffers during shutdown");
            drain_until(&mut pending, deadline);
        }
        if !pending.is_empty() && !device_lost() {
            tracing::warn!(buffers = pending.len(), "Metal GPU drain timed out");
        }
        if !device_lost() {
            super::super::metal_render::drain_completion_worker(deadline);
        }
        // No resolve encodes after the close: release kept views and scratch.
        victory_metal::clear_resolve::drain_resolve_cache();
        if let Some(Some(backend)) = super::super::metal::BACKEND.get()
            && let Some(spares) = &backend.spare_heaps
        {
            spares.close(pending.is_empty());
        }
        // Only remove residency once the tracked command buffers are idle.
        if pending.is_empty()
            && let Some(Some(backend)) = super::super::metal::BACKEND.get()
        {
            let _pool = victory_metal::Pool::new();
            loop {
                match backend.chunks.try_lock() {
                    Ok(chunks) => {
                        chunks.residency().clear_all_for_shutdown();
                        break;
                    }
                    Err(std::sync::TryLockError::Poisoned(error)) => {
                        let chunks = error.into_inner();
                        chunks.residency().clear_all_for_shutdown();
                        break;
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {}
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    tracing::warn!("Metal residency clear timed out waiting for chunks");
                    break;
                }
                std::thread::sleep(remaining.min(Duration::from_millis(10)));
            }
            super::super::metal_pool::clear_for_shutdown();
        }
        super::super::metal::flush_archive_for_shutdown();
    }

    fn drain_until(pending: &mut Vec<Arc<CommandBuffer>>, mut deadline: Instant) {
        while !pending.is_empty() {
            if device_lost() {
                deadline = deadline.min(Instant::now() + Duration::from_millis(500));
            }
            pending.retain(|buffer| {
                // SAFETY: the registry retains a live command buffer.
                let status = unsafe { sys::MTLCommandBuffer_status(buffer.handle()) };
                !matches!(
                    status,
                    Status::WMTCommandBufferStatusCompleted | Status::WMTCommandBufferStatusError
                )
            });
            if pending.is_empty() {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep(remaining.min(Duration::from_millis(10)));
        }
    }
}

#[cfg(windows)]
pub(crate) use native::{commit, request, requested, device_lost, mark_lost};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_deadlines_keep_the_default_and_scale_with_the_variable() {
        use std::time::Duration;
        let secs = |s: [u64; 3]| s.map(Duration::from_secs);
        assert_eq!(archive_deadlines(None), secs([4, 7, 11]));
        for bad in ["", "0", "-5", "x", "1.5"] {
            assert_eq!(archive_deadlines(Some(bad)), secs([4, 7, 11]), "{bad:?}");
        }
        assert_eq!(archive_deadlines(Some("11")), secs([4, 7, 11]));
        assert_eq!(archive_deadlines(Some(" 22 ")), secs([8, 14, 22]));
        let ninety = archive_deadlines(Some("90"));
        assert_eq!(ninety[2], Duration::from_secs(90));
        assert!(ninety[0] < ninety[1] && ninety[1] < ninety[2]);
        assert_eq!(ninety[0], Duration::from_millis(32_727));
        assert_eq!(archive_deadlines(Some(&u64::MAX.to_string()))[2], Duration::from_secs(3_600));
    }

    #[test]
    fn first_fatal_command_error_rejects_new_commits() {
        let submissions = Submissions::new();
        let pending = submissions.submit(1, |_| {}).unwrap();
        assert!(!submissions.mark_lost("MTLCommandBufferErrorDomain Code=80", false));
        assert!(submissions.mark_lost("MTLCommandBufferErrorDomain Code=8 OutOfMemory", false));
        assert!(!submissions.mark_lost("MTLCommandBufferErrorDomain Code=8", false));
        assert!(submissions.requested());
        assert!(submissions.submit(2, |_| panic!("committed after device loss")).is_none());
        assert_eq!(submissions.close().unwrap(), [pending]);
    }

    #[test]
    fn address_faults_and_ignored_submissions_reject_future_commits() {
        for code in [3, 4] {
            let submissions = Submissions::new();
            let in_flight = submissions.submit(1, |_| {}).unwrap();
            let error = format!("command buffer status 5: Error Domain=MTLCommandBufferErrorDomain Code={code} \"GPU error\" UserInfo={{underlying Code=11}}");
            assert!(submissions.mark_lost(&error, false));
            assert!(!submissions.mark_lost(&error, false));
            assert!(submissions.submit(2, |_| panic!("committed after GPU failure")).is_none());
            assert_eq!(submissions.close().unwrap(), [in_flight]);
        }
    }

    #[test]
    fn fail_fast_all_also_stops_on_other_command_errors() {
        let submissions = Submissions::<u32>::new();
        for code in [1, 2, 7, 9, 12] {
            assert!(!submissions.mark_lost(&format!("MTLCommandBufferErrorDomain Code={code}"), false), "code {code}");
        }
        assert!(!submissions.requested());
        assert!(submissions.mark_lost("MTLCommandBufferErrorDomain Code=11 (Removed)", false));
        assert!(submissions.requested());

        let opted_in = Submissions::<u32>::new();
        assert!(opted_in.mark_lost("MTLCommandBufferErrorDomain Code=2 (Timeout)", true));
        for code in [1, 2, 3, 4, 7, 8, 9, 11, 12] {
            assert!(fatal_code(code, true), "code {code}");
        }
        assert!(!fatal_code(10, true) && !fatal_code(80, true));
        assert!(fail_fast_all(Some("1".as_ref())));
        assert!(!fail_fast_all(Some("0".as_ref())) && !fail_fast_all(None));
    }

    #[test]
    fn shutdown_tracks_live_submissions_and_rejects_new_commits() {
        let submissions = Submissions::new();
        assert!(!submissions.requested());
        let completed = submissions.submit(1, |_| {}).unwrap();
        let in_flight = submissions.submit(2, |id| assert_eq!(*id, 2)).unwrap();
        drop(completed);

        let pending = submissions.close().unwrap();
        assert!(submissions.requested());
        assert_eq!(pending, [in_flight]);
        assert!(
            submissions
                .submit(3, |_| panic!("committed during shutdown"))
                .is_none()
        );
        assert!(submissions.close().is_none());
    }

    #[test]
    fn shutdown_sees_a_submission_while_its_commit_is_in_progress() {
        use std::sync::mpsc::channel;
        use std::time::Duration;

        let submissions = Arc::new(Submissions::new());
        let (entered, entering) = channel();
        let (finish, finishing) = channel();
        let submitter = {
            let submissions = Arc::clone(&submissions);
            std::thread::spawn(move || {
                submissions
                    .submit(1, |_| {
                        entered.send(()).unwrap();
                        finishing.recv_timeout(Duration::from_secs(5)).unwrap();
                    })
                    .unwrap()
            })
        };

        entering.recv_timeout(Duration::from_secs(5)).unwrap();
        let pending = submissions.close().unwrap();
        finish.send(()).unwrap();
        assert_eq!(pending, [submitter.join().unwrap()]);
    }
}
