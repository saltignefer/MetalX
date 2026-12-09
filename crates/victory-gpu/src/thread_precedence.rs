//! `VICTORY_THREAD_PRECEDENCE` (`0 | census | 1 | 2`, unset `0`): the
//! Windows priority of the title's threads and of `metal-refresh-ahead`.
//!
//! A Wine thread on macOS has no QoS class; its scheduling priority comes
//! from the Mach precedence wineserver sets from the Windows priority alone
//! (see `victory_metal::thread_qos`). Under `1`:
//! - a title `SetThreadPriority` asking NORMAL or more gets at least HIGHEST
//!   ([`applied`]; IDLE..LOWEST still become BELOW_NORMAL);
//! - a title thread still at NORMAL or ABOVE_NORMAL when it starts gets
//!   HIGHEST ([`title_thread_created`]; one its creator set before keeps it);
//! - `metal-refresh-ahead` runs at HIGHEST ([`own_thread_highest`]).
//!
//! `2` is `1` with BELOW_NORMAL lifted too: a title asking BELOW_NORMAL gets
//! HIGHEST, IDLE..LOWEST still BELOW_NORMAL. The lift reads the value the
//! title asked for, never the mapped one, so a streaming thread asking IDLE
//! stays at BELOW_NORMAL. A thread's start lifts as under `1`: a BELOW_NORMAL
//! it already has at its start came from IDLE..LOWEST (a BELOW_NORMAL asked
//! for is HIGHEST by then) or from outside the title's imports, and stays.
//!
//! `census` changes nothing and logs what `1` logs: one INFO line per title
//! `SetThreadPriority` and per title thread start. Other values run as `0`
//! with a warning.
//!
//! Wineserver rewrites both Mach tiers on every priority change, the tiers
//! `VICTORY_METAL_THREAD_QOS_FALLBACK=1` sets in place of a refused QoS
//! class. With both on, a title thread's QoS (`VICTORY_TITLE_THREAD_QOS`)
//! goes after its priority: at its start after [`title_thread_created`], and
//! again after each of its own `SetThreadPriority` calls
//! ([`qos_after_priority`]). Our own threads set their priority first and
//! their class second as well (`backend::metal_submit_threads`).

/// `THREAD_PRIORITY_IDLE`.
pub const IDLE: i32 = -15;
/// `THREAD_PRIORITY_LOWEST`.
pub const LOWEST: i32 = -2;
/// `THREAD_PRIORITY_BELOW_NORMAL`.
pub const BELOW_NORMAL: i32 = -1;
/// `THREAD_PRIORITY_NORMAL`.
pub const NORMAL: i32 = 0;
/// `THREAD_PRIORITY_HIGHEST`.
pub const HIGHEST: i32 = 2;
/// `THREAD_PRIORITY_TIME_CRITICAL`.
pub const TIME_CRITICAL: i32 = 15;

/// The switch's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Census,
    /// `1`.
    On,
    /// `2`: [`Mode::On`] and BELOW_NORMAL.
    Wide,
}

impl Mode {
    /// Unset, empty and `0` are off; `Err` carries a value it does not know.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "0") => Ok(Self::Off),
            Some("census") => Ok(Self::Census),
            Some("1") => Ok(Self::On),
            Some("2") => Ok(Self::Wide),
            Some(other) => Err(other.to_owned()),
        }
    }

    /// Whether title priorities and thread starts are logged.
    pub fn logs(self) -> bool {
        self != Self::Off
    }

    /// Whether priorities change (`1`, `2`).
    pub fn raises(self) -> bool {
        matches!(self, Self::On | Self::Wide)
    }
}

/// The priority a title thread asking `asked` gets. In every mode IDLE..LOWEST
/// become BELOW_NORMAL (from AnyXboxX, `kernel.rs` `title_priority`: six of
/// the title's threads run at idle, the streaming pager's among them; on the
/// console they get what the rest of the title leaves of its cores, on a
/// busy host such a thread ran about once in four seconds and the loading
/// that waits for it with it, run stream-3: loads 1.1 s late on average,
/// 4.8 s at worst; under Wine on macOS an idle thread can also drop to a
/// background QoS class and the efficiency cores). Then [`Mode::On`] lifts
/// NORMAL and ABOVE_NORMAL to HIGHEST, [`Mode::Wide`] BELOW_NORMAL as well,
/// decided on `asked`, so IDLE..LOWEST stay BELOW_NORMAL. HIGHEST,
/// TIME_CRITICAL, the values between, the background-mode values and
/// anything else are kept.
pub fn applied(asked: i32, mode: Mode) -> i32 {
    let lift_from = match mode {
        Mode::On => NORMAL,
        Mode::Wide => BELOW_NORMAL,
        Mode::Off | Mode::Census => HIGHEST,
    };
    match asked {
        IDLE..=LOWEST => BELOW_NORMAL,
        p if (lift_from..HIGHEST).contains(&p) => HIGHEST,
        other => other,
    }
}

/// What a title thread's start sets once it runs at `before` (its creator
/// may have set it while the thread was suspended): under `1` and `2`
/// HIGHEST for NORMAL and ABOVE_NORMAL. Anything else, including
/// BELOW_NORMAL and `GetThreadPriority`'s error value, is kept; `census` and
/// `0` set nothing.
pub fn at_start(before: i32, mode: Mode) -> Option<i32> {
    (mode.raises() && (NORMAL..HIGHEST).contains(&before)).then_some(HIGHEST)
}

/// Whether a title thread's QoS class is set again after its priority:
/// only when this switch is `1` or `2`, `VICTORY_METAL_THREAD_QOS_FALLBACK`
/// is on ([`qos_fallback_on`]) and `VICTORY_TITLE_THREAD_QOS` asks for a class.
pub fn qos_after_priority(mode: Mode, fallback: bool, title_qos: bool) -> bool {
    mode.raises() && fallback && title_qos
}

/// `VICTORY_THREAD_PRECEDENCE`, read once.
pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        Mode::parse(victory_flags::flag_var!("VICTORY_THREAD_PRECEDENCE").as_deref()).unwrap_or_else(|value| {
            tracing::warn!(value, "VICTORY_THREAD_PRECEDENCE not understood (0, census, 1, 2): off");
            Mode::Off
        })
    })
}

/// `VICTORY_METAL_THREAD_QOS_FALLBACK` as the bridge reads it
/// (`winemetal_unix.c` `thread_qos_fallback_enabled`): on by default, so on
/// unset, empty or exactly `1`; `0`, `off` and any other value off.
pub fn qos_fallback_on(value: Option<&str>) -> bool {
    matches!(value, None | Some("" | "1"))
}

/// [`qos_fallback_on`] of the process's `VICTORY_METAL_THREAD_QOS_FALLBACK`.
pub fn qos_fallback() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| qos_fallback_on(victory_flags::flag_var!("VICTORY_METAL_THREAD_QOS_FALLBACK").as_deref()))
}

#[cfg(windows)]
mod live {
    use std::ffi::c_void;

    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, GetThreadId, GetThreadPriority, SetThreadPriority,
    };

    use super::{HIGHEST, at_start, mode, qos_after_priority, qos_fallback};

    fn title_qos() -> bool {
        victory_metal::thread_qos::title_switch().is_some()
    }

    /// Under `1` and `2`, at the start of one of our threads: HIGHEST, logged
    /// as the submit thread's priority is.
    pub fn own_thread_highest(thread: &'static str) {
        if !mode().raises() {
            return;
        }
        // SAFETY: the pseudo-handle names the calling thread.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), HIGHEST) } != 0;
        // SAFETY: as above.
        let reported = unsafe { GetThreadPriority(GetCurrentThread()) };
        tracing::info!(thread, level = HIGHEST, set, reported, "Metal thread priority");
    }

    /// At the start of a title thread, before its QoS class: under `1` and
    /// `2` [`at_start`] of the priority it already has; under `census`, `1`
    /// and `2` one line.
    pub fn title_thread_created() {
        let mode = mode();
        if !mode.logs() {
            return;
        }
        // SAFETY: the pseudo-handle names the calling thread.
        let thread = unsafe { GetCurrentThread() };
        // SAFETY: as above.
        let before = unsafe { GetThreadPriority(thread) };
        // SAFETY: no arguments.
        let tid = unsafe { GetCurrentThreadId() };
        // SAFETY: as above.
        let set = at_start(before, mode).is_some_and(|want| unsafe { SetThreadPriority(thread, want) } != 0);
        // SAFETY: as above.
        let applied = if set { unsafe { GetThreadPriority(thread) } } else { before };
        tracing::info!(?mode, tid, before, applied, set, "title thread priority at start");
    }

    /// After a title `SetThreadPriority(thread, asked)` that set `applied`
    /// (`set`): one line; then, on the calling thread itself and if
    /// [`qos_after_priority`], its QoS class again.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn title_priority_set(thread: *mut c_void, asked: i32, applied: i32, set: bool) {
        let mode = mode();
        if !mode.logs() {
            return;
        }
        // SAFETY: a handle the title passed; 0 for one that names no thread.
        let tid = unsafe { GetThreadId(thread) };
        // SAFETY: no arguments.
        let own = tid != 0 && tid == unsafe { GetCurrentThreadId() };
        let qos_again = own && set && qos_after_priority(mode, qos_fallback(), title_qos());
        tracing::info!(?mode, tid, asked, applied, set, own, qos_again, "title thread priority");
        if qos_again {
            victory_metal::thread_qos::title_thread_after_priority();
        }
    }
}

#[cfg(windows)]
pub use live::{own_thread_highest, title_priority_set, title_thread_created};

/// Off Windows (host tests) there are no thread priorities.
#[cfg(not(windows))]
pub fn own_thread_highest(_thread: &'static str) {}
#[cfg(not(windows))]
pub fn title_thread_created() {}
#[cfg(not(windows))]
pub fn title_priority_set(_thread: *mut std::ffi::c_void, _asked: i32, _applied: i32, _set: bool) {}

#[cfg(test)]
mod tests {
    use super::*;

    const MODES: [Mode; 4] = [Mode::Off, Mode::Census, Mode::On, Mode::Wide];

    #[test]
    fn switch_values() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(Mode::parse(off), Ok(Mode::Off), "{off:?}");
        }
        assert_eq!(Mode::parse(Some("census")), Ok(Mode::Census));
        assert_eq!(Mode::parse(Some("1")), Ok(Mode::On));
        assert_eq!(Mode::parse(Some(" 1\n")), Ok(Mode::On));
        assert_eq!(Mode::parse(Some("2")), Ok(Mode::Wide));
        assert_eq!(Mode::parse(Some(" 2\n")), Ok(Mode::Wide));
        for unknown in ["on", "3", "Census", "shadow", "true", "wide"] {
            assert_eq!(Mode::parse(Some(unknown)), Err(unknown.to_owned()), "{unknown}");
        }
        assert!(!Mode::Off.logs());
        assert!(Mode::Census.logs() && Mode::On.logs() && Mode::Wide.logs());
        assert!(!Mode::Off.raises() && !Mode::Census.raises());
        assert!(Mode::On.raises() && Mode::Wide.raises());
    }

    /// `kernel.rs`'s mapping and `raised` before `2`, kept here to pin
    /// `0`, `census` and `1` to their old results.
    fn before_two(asked: i32, mode: Mode) -> i32 {
        let mapped = if (-15..=-2).contains(&asked) { -1 } else { asked };
        match mode {
            Mode::On if (0..=15).contains(&mapped) => mapped.max(2),
            _ => mapped,
        }
    }

    #[test]
    fn applied_table() {
        const MAX: i32 = i32::MAX;
        // asked -> (0, census, 1, 2)
        let table: [(i32, [i32; 4]); 9] = [
            (-15, [-1, -1, -1, -1]),
            (-2, [-1, -1, -1, -1]),
            (-1, [-1, -1, -1, 2]),
            (0, [0, 0, 2, 2]),
            (1, [1, 1, 2, 2]),
            (2, [2, 2, 2, 2]),
            (15, [15, 15, 15, 15]),
            (0x1_0000, [0x1_0000; 4]),
            (MAX, [MAX; 4]),
        ];
        for (asked, want) in table {
            let given = MODES.map(|mode| applied(asked, mode));
            assert_eq!(given, want, "{asked}");
        }
    }

    #[test]
    fn off_census_and_one_keep_their_old_results() {
        for mode in [Mode::Off, Mode::Census, Mode::On] {
            for p in (-40..=40).chain([0x1_0000, 0x2_0000, i32::MIN, i32::MAX]) {
                assert_eq!(applied(p, mode), before_two(p, mode), "{mode:?} {p}");
            }
        }
    }

    #[test]
    fn two_lifts_below_normal_as_asked_never_idle_or_lowest() {
        for p in -15..=-2 {
            assert_eq!(applied(p, Mode::Wide), BELOW_NORMAL, "{p}");
        }
        // Past the table: every other value is `1`'s.
        for p in (-40..=40).filter(|&p| p != BELOW_NORMAL).chain([-31, 0x2_0000, i32::MIN]) {
            assert_eq!(applied(p, Mode::Wide), applied(p, Mode::On), "{p}");
        }
    }

    #[test]
    fn qos_goes_after_priority_only_with_both_switches_and_a_title_class() {
        for mode in MODES {
            for fallback in [false, true] {
                for title_qos in [false, true] {
                    let again = qos_after_priority(mode, fallback, title_qos);
                    assert_eq!(again, mode.raises() && fallback && title_qos, "{mode:?} {fallback} {title_qos}");
                }
            }
        }
        assert!(qos_after_priority(Mode::Wide, true, true));
    }

    #[test]
    fn a_start_keeps_a_priority_set_before_it_and_lifts_only_normal_to_highest() {
        // `GetThreadPriority`'s error value is THREAD_PRIORITY_ERROR_RETURN (0x7fffffff).
        let cases = [(-15, None), (-2, None), (-1, None), (0, Some(HIGHEST)), (1, Some(HIGHEST)), (2, None), (15, None), (0x7fff_ffff, None)];
        for (before, want) in cases {
            // `2` as `1`: a BELOW_NORMAL at the start came from IDLE..LOWEST, never asked for.
            for raising in [Mode::On, Mode::Wide] {
                assert_eq!(at_start(before, raising), want, "{raising:?} {before}");
            }
            for quiet in [Mode::Off, Mode::Census] {
                assert_eq!(at_start(before, quiet), None, "{quiet:?} {before}");
            }
        }
    }

    #[test]
    fn the_qos_fallback_is_on_unless_set_otherwise() {
        for on in [None, Some(""), Some("1")] {
            assert!(qos_fallback_on(on), "{on:?}");
        }
        // As the bridge's strcmp: untrimmed, so " 1" is off as there.
        for off in ["0", "off", " 1", "1\n", "on", "true", "2"] {
            assert!(!qos_fallback_on(Some(off)), "{off}");
        }
    }
}
