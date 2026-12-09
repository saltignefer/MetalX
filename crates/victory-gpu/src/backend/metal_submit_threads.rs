//! The submit thread's helpers:
//!
//! - `VICTORY_METAL_ENCODE_THREAD=1` (off by default): the submit thread's
//!   pass batches are encoded on a thread of their own
//!   (`victory_metal::encode_thread`).
//! - `THREAD_PRIORITY_TIME_CRITICAL` on the submit thread and on the encode
//!   thread (in-run A/B ab-prio-tc, 2026-12-01: interval -6.2 +-1.7 ms,
//!   submit CPI -8%). Each thread logs once what `GetThreadPriority` reports.
//! - The start order of our priority-setting threads ([`own_thread_started`]):
//!   the priority first, the QoS class (`VICTORY_METAL_THREAD_QOS`) second,
//!   since wineserver rewrites both Mach tiers on every priority change and
//!   would undo the tiers `VICTORY_METAL_THREAD_QOS_FALLBACK=1` sets.

/// `VICTORY_METAL_ENCODE_THREAD`: only "1" turns it on.
pub(crate) fn encode_thread_wanted(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

/// One of our threads that sets its own Windows priority at its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnThread {
    /// `metal-submit`: TIME_CRITICAL.
    Submit,
    /// `metal-encode`: TIME_CRITICAL.
    Encode,
    /// `metal-refresh-ahead`: HIGHEST under `VICTORY_THREAD_PRECEDENCE` `1`
    /// and `2`, else unchanged.
    RefreshAhead,
}

impl OwnThread {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Submit => "metal-submit",
            Self::Encode => "metal-encode",
            Self::RefreshAhead => "metal-refresh-ahead",
        }
    }
}

/// The steps of [`own_thread_started`].
pub(crate) trait StartSteps {
    /// TIME_CRITICAL, logged.
    fn time_critical(&mut self, thread: &'static str);
    /// [`crate::thread_precedence::own_thread_highest`].
    fn precedence(&mut self, thread: &'static str);
    /// `victory_metal::thread_qos::own_thread_start`.
    fn qos(&mut self);
}

/// The live steps.
pub(crate) struct Live;

impl StartSteps for Live {
    fn time_critical(&mut self, thread: &'static str) {
        #[cfg(windows)]
        live::time_critical(thread);
        #[cfg(not(windows))]
        let _ = thread;
    }

    fn precedence(&mut self, thread: &'static str) {
        crate::thread_precedence::own_thread_highest(thread);
    }

    fn qos(&mut self) {
        #[cfg(windows)]
        victory_metal::thread_qos::own_thread_start();
    }
}

/// Runs first on `thread`: its priority, then its QoS class.
pub(crate) fn own_thread_started(thread: OwnThread, steps: &mut impl StartSteps) {
    match thread {
        OwnThread::Submit | OwnThread::Encode => steps.time_critical(thread.name()),
        OwnThread::RefreshAhead => steps.precedence(thread.name()),
    }
    steps.qos();
}

#[cfg(windows)]
mod live {
    use super::{Live, OwnThread, own_thread_started};

    /// Makes the calling thread time-critical and logs it.
    pub(super) fn time_critical(thread: &'static str) {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
        // SAFETY: the pseudo-handle names the calling thread.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) } != 0;
        // SAFETY: as above.
        let reported = unsafe { GetThreadPriority(GetCurrentThread()) };
        tracing::info!(thread, level = THREAD_PRIORITY_TIME_CRITICAL, set, reported, "Metal thread priority");
    }

    fn encode_thread_started() {
        own_thread_started(OwnThread::Encode, &mut Live);
    }

    /// Runs first on the `metal-submit` thread.
    pub(crate) fn submit_thread_started() {
        own_thread_started(OwnThread::Submit, &mut Live);
        crate::ab::note_submit_thread();
        if !super::encode_thread_wanted(std::env::var_os("VICTORY_METAL_ENCODE_THREAD").as_deref()) {
            return;
        }
        if victory_metal::encode_thread::start(Some(encode_thread_started)) {
            victory_metal::encode_thread::attach_current_thread();
            tracing::info!(capacity = victory_metal::encode_thread::DEFAULT_CAPACITY, "Metal encode thread on (VICTORY_METAL_ENCODE_THREAD=1)");
        }
    }
}

#[cfg(windows)]
pub(crate) use live::submit_thread_started;

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn the_encode_thread_is_opt_in() {
        assert!(!encode_thread_wanted(None));
        assert!(!encode_thread_wanted(Some(OsStr::new("0"))));
        assert!(!encode_thread_wanted(Some(OsStr::new("yes"))));
        assert!(encode_thread_wanted(Some(OsStr::new("1"))));
    }

    #[derive(Default)]
    struct Recorded(Vec<String>);

    impl StartSteps for Recorded {
        fn time_critical(&mut self, thread: &'static str) {
            self.0.push(format!("time_critical {thread}"));
        }

        fn precedence(&mut self, thread: &'static str) {
            self.0.push(format!("precedence {thread}"));
        }

        fn qos(&mut self) {
            self.0.push("qos".into());
        }
    }

    #[test]
    fn each_thread_sets_its_priority_before_its_qos_class() {
        let cases = [
            (OwnThread::Submit, ["time_critical metal-submit", "qos"]),
            (OwnThread::Encode, ["time_critical metal-encode", "qos"]),
            (OwnThread::RefreshAhead, ["precedence metal-refresh-ahead", "qos"]),
        ];
        for (thread, want) in cases {
            let mut steps = Recorded::default();
            own_thread_started(thread, &mut steps);
            assert_eq!(steps.0, want, "{thread:?}");
        }
    }
}
