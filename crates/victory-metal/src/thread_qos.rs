//! `VM_ThreadQos` (`native/victorymetal/src/winemetal_thunks.h`): a thread's
//! macOS QoS class, read and optionally set on the thread itself, with the
//! Mach tiers Wine's server gives it and the process's role (frontmost
//! application or not).
//!
//! Wine starts every thread with plain pthreads and no QoS class; its
//! server maps the Windows priority to Mach latency and throughput tiers
//! only. Two switches ask for a class at thread start, both
//! `user-interactive` by default (`r4k-qos-tier-ab`, 2026-12-09):
//! - `VICTORY_METAL_THREAD_QOS`: our own backend threads ([`own_thread_start`]);
//! - `VICTORY_TITLE_THREAD_QOS`: the title's threads ([`title_thread_start`]).
//!
//! Values: unset or empty `user-interactive`; `user-interactive`,
//! `user-initiated`, `utility`; `0`, `off` or `default` ask for nothing (no
//! bridge call, the behaviour before the default). A bridge without the call
//! (an older victorymetal.dll) refuses it: one warning, nothing changes.

/// `struct vm_thread_qos_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThreadQosParams {
    pub set_class: u32,
    pub before: u32,
    pub before_relpri: i32,
    pub after: u32,
    pub after_relpri: i32,
    pub set_error: i32,
    pub sched_policy: i32,
    pub sched_priority: i32,
    pub latency_tier: i32,
    pub throughput_tier: i32,
    pub task_role: i32,
    pub valid: u32,
    pub thread_id: u64,
}

/// `VM_THREAD_QOS_*`.
pub const VALID_SCHED: u32 = 1;
pub const VALID_TIERS: u32 = 2;
pub const VALID_TASK_ROLE: u32 = 4;
/// The class was refused (EPERM) and its Mach tiers were set instead
/// (`VICTORY_METAL_THREAD_QOS_FALLBACK`, on unless `0`/`off`).
pub const VALID_TIER_FALLBACK: u32 = 8;

/// `qos_class_t` values (`sys/qos.h`).
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
const QOS_CLASS_USER_INITIATED: u32 = 0x19;
const QOS_CLASS_DEFAULT: u32 = 0x15;
const QOS_CLASS_UTILITY: u32 = 0x11;
const QOS_CLASS_BACKGROUND: u32 = 0x09;
const QOS_CLASS_UNSPECIFIED: u32 = 0;

/// A class the switches can ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QosClass {
    UserInteractive,
    UserInitiated,
    Utility,
}

impl QosClass {
    /// The switch's value: unset and empty are `user-interactive`; `0`,
    /// `off` and `default` ask for nothing; `Err` carries a value it does
    /// not know.
    pub fn parse(value: Option<&std::ffi::OsStr>) -> Result<Option<Self>, String> {
        let Some(value) = value else { return Ok(Some(Self::UserInteractive)) };
        match value.to_string_lossy().trim() {
            "" => Ok(Some(Self::UserInteractive)),
            "0" | "off" | "default" => Ok(None),
            "user-interactive" => Ok(Some(Self::UserInteractive)),
            "user-initiated" => Ok(Some(Self::UserInitiated)),
            "utility" => Ok(Some(Self::Utility)),
            other => Err(other.to_owned()),
        }
    }

    pub fn raw(self) -> u32 {
        match self {
            Self::UserInteractive => QOS_CLASS_USER_INTERACTIVE,
            Self::UserInitiated => QOS_CLASS_USER_INITIATED,
            Self::Utility => QOS_CLASS_UTILITY,
        }
    }
}

/// A `qos_class_t` by name.
pub fn class_name(raw: u32) -> &'static str {
    match raw {
        QOS_CLASS_USER_INTERACTIVE => "user-interactive",
        QOS_CLASS_USER_INITIATED => "user-initiated",
        QOS_CLASS_DEFAULT => "default",
        QOS_CLASS_UTILITY => "utility",
        QOS_CLASS_BACKGROUND => "background",
        QOS_CLASS_UNSPECIFIED => "unspecified",
        _ => "other",
    }
}

/// A `task_role_t` by name (`mach/task_policy.h`): `foreground` is the
/// frontmost application, `background` a UI application behind it.
pub fn role_name(role: i32) -> &'static str {
    match role {
        -1 => "reniced",
        0 => "unspecified",
        1 => "foreground",
        2 => "background",
        3 => "control",
        4 => "graphics-server",
        5 => "throttle",
        6 => "non-ui",
        7 => "default",
        8 => "darwin-bg",
        9 => "user-init",
        _ => "other",
    }
}

/// A Mach latency or throughput tier (`LATENCY_QOS_TIER_n` is
/// `0xFF0000 | (n + 1)`, `THROUGHPUT_QOS_TIER_n` `0xFE0000 | (n + 1)`, 0
/// unspecified) as its number, -1 for unspecified.
pub fn tier(raw: i32) -> i32 {
    if raw == 0 { -1 } else { (raw & 0xff) - 1 }
}

/// The bridge call: fills the params, 1 on success, 0 without the call.
pub type Query = unsafe extern "C" fn(*mut ThreadQosParams) -> i32;

/// One call through `query`, setting `set` if given; `None` if the bridge
/// has no such call (`query` is `None`) or refused it.
pub fn call(query: Option<Query>, set: Option<QosClass>) -> Option<ThreadQosParams> {
    let f = query?;
    let mut params = ThreadQosParams { set_class: set.map_or(0, QosClass::raw), ..ThreadQosParams::default() };
    // SAFETY: a writable struct of the C layout.
    (unsafe { f(&mut params) } != 0).then_some(params)
}

/// The fields of one reading for a log line.
#[derive(Debug, PartialEq, Eq)]
pub struct Reading {
    pub before: &'static str,
    pub after: &'static str,
    pub set_error: i32,
    /// [`VALID_TIER_FALLBACK`].
    pub tier_fallback: bool,
    pub sched_policy: Option<i32>,
    pub sched_priority: Option<i32>,
    pub latency_tier: Option<i32>,
    pub throughput_tier: Option<i32>,
    pub role: Option<&'static str>,
    pub tid: u64,
}

impl From<&ThreadQosParams> for Reading {
    fn from(p: &ThreadQosParams) -> Self {
        let sched = p.valid & VALID_SCHED != 0;
        let tiers = p.valid & VALID_TIERS != 0;
        Self {
            before: class_name(p.before),
            after: class_name(p.after),
            set_error: p.set_error,
            tier_fallback: p.valid & VALID_TIER_FALLBACK != 0,
            sched_policy: sched.then_some(p.sched_policy),
            sched_priority: sched.then_some(p.sched_priority),
            latency_tier: tiers.then(|| tier(p.latency_tier)),
            throughput_tier: tiers.then(|| tier(p.throughput_tier)),
            role: (p.valid & VALID_TASK_ROLE != 0).then(|| role_name(p.task_role)),
            tid: p.thread_id,
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::sync::{Once, OnceLock};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{QosClass, Query, Reading, call, class_name};

    fn export() -> Option<Query> {
        static F: OnceLock<usize> = OnceLock::new();
        let f = *F.get_or_init(|| crate::sys::symbol(b"VM_ThreadQos\0") as usize);
        // SAFETY: winemetal_thunks.h's signature.
        (f != 0).then(|| unsafe { core::mem::transmute::<usize, Query>(f) })
    }

    /// [`call`] on the bridge, with one warning for the whole process when
    /// it lacks the call.
    fn query(set: Option<QosClass>) -> Option<Reading> {
        let reading = call(export(), set);
        if reading.is_none() {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| tracing::warn!("Metal: victorymetal has no VM_ThreadQos (an older bridge); thread QoS stays as Wine set it"));
        }
        reading.as_ref().map(Reading::from)
    }

    fn switch(name: &'static str, cell: &'static OnceLock<Option<QosClass>>) -> Option<QosClass> {
        *cell.get_or_init(|| match QosClass::parse(std::env::var_os(name).as_deref()) {
            Ok(class) => class,
            Err(value) => {
                tracing::warn!(switch = name, value, "unknown thread QoS class (user-interactive, user-initiated, utility; 0/off/default for none); no QoS is set");
                None
            }
        })
    }

    /// `VICTORY_METAL_THREAD_QOS`.
    pub fn own_switch() -> Option<QosClass> {
        static CELL: OnceLock<Option<QosClass>> = OnceLock::new();
        switch("VICTORY_METAL_THREAD_QOS", &CELL)
    }

    /// `VICTORY_TITLE_THREAD_QOS`.
    pub fn title_switch() -> Option<QosClass> {
        static CELL: OnceLock<Option<QosClass>> = OnceLock::new();
        switch("VICTORY_TITLE_THREAD_QOS", &CELL)
    }

    fn log(thread: &str, when: &'static str, r: &Reading) {
        tracing::info!(thread, when, before = r.before, after = r.after, set_error = r.set_error, tier_fallback = r.tier_fallback,
            sched_policy = ?r.sched_policy, sched_priority = ?r.sched_priority, latency_tier = ?r.latency_tier,
            throughput_tier = ?r.throughput_tier, role = r.role.unwrap_or("unread"), tid = r.tid, "Metal thread QoS");
    }

    /// At the start of one of our backend threads: sets the class
    /// `VICTORY_METAL_THREAD_QOS` asks for and logs before and after under
    /// the thread's name. Unset: nothing, no bridge call.
    pub fn own_thread_start() {
        let Some(class) = own_switch() else { return };
        if let Some(r) = query(Some(class)) {
            log(std::thread::current().name().unwrap_or("unnamed"), "start", &r);
        }
    }

    /// Before the title starts, on the thread that starts it: whether
    /// `VICTORY_TITLE_THREAD_QOS` asks for a class. If so, the bridge's
    /// export is looked up now, so [`title_thread_start`], which runs in the
    /// loader's thread notice, loads no library there.
    pub fn prepare_title_threads() -> bool {
        let asked = title_switch().is_some();
        if asked {
            let _ = export();
        }
        asked
    }

    /// At the start of a title thread (`victory_loader::on_title_thread_start`):
    /// sets the class `VICTORY_TITLE_THREAD_QOS` asks for. Logs the first 32
    /// and then at power-of-two counts.
    pub fn title_thread_start() {
        let Some(class) = title_switch() else { return };
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let Some(r) = query(Some(class)) else { return };
        let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            tracing::info!(n, before = r.before, after = r.after, set_error = r.set_error, tier_fallback = r.tier_fallback,
                sched_policy = ?r.sched_policy, sched_priority = ?r.sched_priority, latency_tier = ?r.latency_tier,
                throughput_tier = ?r.throughput_tier, role = r.role.unwrap_or("unread"), tid = r.tid, "title thread QoS");
        }
    }

    /// On a title thread right after its `SetThreadPriority` (wineserver
    /// rewrote both Mach tiers then): the class `VICTORY_TITLE_THREAD_QOS`
    /// asks for, set again (`VICTORY_THREAD_PRECEDENCE=1` with
    /// `VICTORY_METAL_THREAD_QOS_FALLBACK=1`). Logs as [`title_thread_start`].
    pub fn title_thread_after_priority() {
        let Some(class) = title_switch() else { return };
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let Some(r) = query(Some(class)) else { return };
        let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            tracing::info!(n, before = r.before, after = r.after, set_error = r.set_error, tier_fallback = r.tier_fallback,
                latency_tier = ?r.latency_tier, throughput_tier = ?r.throughput_tier, tid = r.tid,
                "title thread QoS after priority");
        }
    }

    /// Reads the calling thread's class and the process's role without
    /// changing them, for a log line (`when`: `first_3d`, `exit`). Independent
    /// of the switches.
    pub fn observe(when: &'static str) {
        if let Some(r) = query(None) {
            log(std::thread::current().name().unwrap_or("unnamed"), when, &r);
        }
    }

    fn apply_qos(class: QosClass, reason: &'static str) {
        if let Some(r) = query(Some(class))
            && r.set_error != 0
            && !r.tier_fallback
        {
            tracing::warn!(
                thread = std::thread::current().name().unwrap_or("unnamed"),
                reason,
                target = class_name(class.raw()),
                before = r.before,
                after = r.after,
                set_error = r.set_error,
                tid = r.tid,
                "Metal thread QoS change failed"
            );
        }
    }

    /// Lowers the calling background worker thread to `QOS_CLASS_UTILITY`
    /// (`0x11`) so post-splash prewarm work runs on efficiency cores instead
    /// of competing with live submit/draw threads on performance cores.
    pub fn apply_utility_qos() {
        apply_qos(QosClass::Utility, "utility_prewarm");
    }

    /// Boosts a utility background worker thread to `QOS_CLASS_USER_INITIATED`
    /// (`0x19`) when a live draw/dispatch joins its in-flight prewarm job.
    pub fn apply_user_initiated_qos() {
        apply_qos(QosClass::UserInitiated, "promoted_live");
    }
}

#[cfg(windows)]
pub use imp::*;

/// Off Windows (host tests) there is no bridge: the thread starts that call
/// these compile and do nothing.
#[cfg(not(windows))]
pub fn own_thread_start() {}
#[cfg(not(windows))]
pub fn title_thread_start() {}
#[cfg(not(windows))]
pub fn title_thread_after_priority() {}
#[cfg(not(windows))]
pub fn observe(_when: &'static str) {}
#[cfg(not(windows))]
pub fn apply_utility_qos() {}
#[cfg(not(windows))]
pub fn apply_user_initiated_qos() {}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;
    use std::ffi::OsStr;

    /// Field for field the C struct (its `_Static_assert` checks the size).
    #[test]
    fn params_match_the_c_layout() {
        assert_eq!(size_of::<ThreadQosParams>(), 56);
        assert_eq!(offset_of!(ThreadQosParams, after), 12);
        assert_eq!(offset_of!(ThreadQosParams, set_error), 20);
        assert_eq!(offset_of!(ThreadQosParams, latency_tier), 32);
        assert_eq!(offset_of!(ThreadQosParams, task_role), 40);
        assert_eq!(offset_of!(ThreadQosParams, valid), 44);
        assert_eq!(offset_of!(ThreadQosParams, thread_id), 48);
        let header = include_str!("../../../native/victorymetal/src/winemetal_thunks.h");
        assert!(header.contains("_Static_assert(sizeof(struct vm_thread_qos_params) == 56"));
        for (name, bit) in [("VM_THREAD_QOS_SCHED", VALID_SCHED), ("VM_THREAD_QOS_TIERS", VALID_TIERS),
            ("VM_THREAD_QOS_TASK_ROLE", VALID_TASK_ROLE), ("VM_THREAD_QOS_TIER_FALLBACK", VALID_TIER_FALLBACK)]
        {
            let line = header.lines().find(|l| l.starts_with(&format!("#define {name} "))).expect(name);
            assert_eq!(line.split_whitespace().nth(2), Some(bit.to_string().as_str()), "{name}");
        }
    }

    #[test]
    fn switch_values() {
        // On by default: unset and empty are user-interactive.
        assert_eq!(QosClass::parse(None), Ok(Some(QosClass::UserInteractive)));
        for unset in ["", " ", "\n"] {
            assert_eq!(QosClass::parse(Some(OsStr::new(unset))), Ok(Some(QosClass::UserInteractive)), "{unset:?}");
        }
        for off in ["0", "off", "default", " 0 ", "off\n"] {
            assert_eq!(QosClass::parse(Some(OsStr::new(off))), Ok(None), "{off:?}");
        }
        assert_eq!(QosClass::parse(Some(OsStr::new("user-interactive"))), Ok(Some(QosClass::UserInteractive)));
        assert_eq!(QosClass::parse(Some(OsStr::new("user-initiated"))), Ok(Some(QosClass::UserInitiated)));
        assert_eq!(QosClass::parse(Some(OsStr::new("utility"))), Ok(Some(QosClass::Utility)));
        assert_eq!(QosClass::parse(Some(OsStr::new("1"))), Err("1".to_owned()));
        assert_eq!(QosClass::parse(Some(OsStr::new("background"))), Err("background".to_owned()));
        assert_eq!(QosClass::UserInteractive.raw(), 0x21);
        assert_eq!(QosClass::UserInitiated.raw(), 0x19);
        assert_eq!(QosClass::Utility.raw(), 0x11);
        assert_eq!(class_name(0x21), "user-interactive");
        assert_eq!(class_name(0x11), "utility");
        assert_eq!(class_name(0), "unspecified");
        assert_eq!(class_name(0x15), "default");
        apply_utility_qos();
        apply_user_initiated_qos();
    }

    #[test]
    fn an_old_bridge_refuses_and_changes_nothing() {
        // No export: no call at all.
        assert_eq!(call(None, Some(QosClass::UserInteractive)), None);
        // An export whose unix side lacks the call returns 0.
        unsafe extern "C" fn refused(p: *mut ThreadQosParams) -> i32 {
            // SAFETY: the caller's params.
            unsafe { (*p).after = 0x21 };
            0
        }
        assert_eq!(call(Some(refused), Some(QosClass::UserInteractive)), None);
    }

    #[test]
    fn a_reading_carries_the_asked_class_and_names_what_came_back() {
        unsafe extern "C" fn bridge(p: *mut ThreadQosParams) -> i32 {
            // SAFETY: the caller's params.
            let p = unsafe { &mut *p };
            assert_eq!(p.set_class, 0x19);
            p.before = 0;
            p.after = p.set_class;
            p.sched_policy = 1;
            p.sched_priority = 31;
            p.latency_tier = 0xFF0002;
            p.throughput_tier = 0xFE0002;
            p.task_role = 2;
            p.valid = VALID_SCHED | VALID_TIERS | VALID_TASK_ROLE;
            p.thread_id = 77;
            1
        }
        let params = call(Some(bridge), Some(QosClass::UserInitiated)).expect("a reading");
        let r = Reading::from(&params);
        assert_eq!(r, Reading { before: "unspecified", after: "user-initiated", set_error: 0, tier_fallback: false,
            sched_policy: Some(1),
            sched_priority: Some(31), latency_tier: Some(1), throughput_tier: Some(1), role: Some("background"), tid: 77 });
        let unread = Reading::from(&ThreadQosParams { task_role: 1, ..ThreadQosParams::default() });
        assert_eq!((unread.role, unread.latency_tier, unread.sched_policy), (None, None, None));
        assert_eq!(tier(0), -1);
        assert_eq!(role_name(1), "foreground");
        let refused = Reading::from(&ThreadQosParams { set_error: 1, valid: VALID_TIER_FALLBACK, ..ThreadQosParams::default() });
        assert_eq!((refused.set_error, refused.tier_fallback), (1, true));
    }
}
