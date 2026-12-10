//! Translation switches set for one thread only (`VICTORY_AB` shader levers in
//! `victory-gpu`): [`with_overrides`] runs a translation as if the
//! [`Switch`]es named had other values, while other threads translate under the
//! process's own. A switch's getter asks [`get`] before its once-read
//! environment value:
//!
//! ```ignore
//! if let Some(value) = crate::emit::overrides::get(Switch::X) { return parse(value.as_deref()); }
//! ```
//!
//! Wiring another switch: its name in [`NAMES`], a [`Switch`] variant at the same
//! index, and that line in its getter (and in any getter that caches a value
//! derived from it).
//!
//! Until the first [`with_overrides`] in the process, [`get`] is one relaxed
//! load and answers `None`, so a run without overrides reads every switch as
//! before.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The names of the [`Switch`]es, in their order.
pub const NAMES: [&str; 9] = [
    "VICTORY_SHADER_PS_OPT_V1",
    "VICTORY_SHADER_REMAT_V3",
    "VICTORY_SHADER_CVT_LEAN",
    "VICTORY_SHADER_POISON_BOUNDS",
    "VICTORY_SHADER_ZERO_SIGN",
    "VICTORY_SHADER_OWN_INDEX_WATERFALL",
    "VICTORY_SHADER_RT_M2_PROVE_V2",
    "VICTORY_SHADER_RT_M2_FORCE",
    "VICTORY_SHADER_RT_FIRST_HIT",
];

/// A translator switch a thread can override: its getter reads [`get`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    PsOptV1 = 0,
    RematV3 = 1,
    CvtLean = 2,
    PoisonBounds = 3,
    ZeroSign = 4,
    OwnIndexWaterfall = 5,
    RtM2ProveV2 = 6,
    RtM2Force = 7,
    RtFirstHit = 8,
}

impl Switch {
    pub const ALL: [Switch; 9] = [
        Switch::PsOptV1,
        Switch::RematV3,
        Switch::CvtLean,
        Switch::PoisonBounds,
        Switch::ZeroSign,
        Switch::OwnIndexWaterfall,
        Switch::RtM2ProveV2,
        Switch::RtM2Force,
        Switch::RtFirstHit,
    ];

    pub fn name(self) -> &'static str {
        NAMES[self as usize]
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|switch| switch.name() == name)
    }
}

/// Whether any thread ever installed an override.
static USED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The installed sets, innermost last: `(name, value)`, `None` for unset.
    static STACK: RefCell<Vec<(Switch, Option<Box<str>>)>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` on this thread with each `(name, value)` of `set` read as that
/// value (`None`: as unset). Nested calls stack, the innermost winning;
/// every set is taken off again when `f` returns or unwinds.
pub fn with_overrides<R>(set: &[(Switch, Option<&str>)], f: impl FnOnce() -> R) -> R {
    struct Pop(usize);
    impl Drop for Pop {
        fn drop(&mut self) {
            STACK.with(|stack| stack.borrow_mut().truncate(self.0));
        }
    }
    if set.is_empty() {
        return f();
    }
    USED.store(true, Ordering::Relaxed);
    let depth = STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        let depth = stack.len();
        stack.extend(set.iter().map(|&(switch, value)| (switch, value.map(Box::from))));
        depth
    });
    let _pop = Pop(depth);
    f()
}

/// The value `switch` has on this thread under [`with_overrides`]:
/// `Some(value)` (`Some(None)`: overridden as unset), or `None` when no set
/// on this thread names it.
pub fn get(switch: Switch) -> Option<Option<String>> {
    if !USED.load(Ordering::Relaxed) {
        return None;
    }
    STACK.with(|stack| {
        stack.borrow().iter().rev().find(|(s, _)| *s == switch).map(|(_, value)| value.as_deref().map(str::to_owned))
    })
}

/// [`get`] by name, for keys that read switches by name (`victory-gpu`'s shader cache).
pub fn get_by_name(name: &str) -> Option<Option<String>> {
    Switch::from_name(name).and_then(get)
}

/// Whether this thread runs under any override now.
pub fn active() -> bool {
    USED.load(Ordering::Relaxed) && STACK.with(|stack| !stack.borrow().is_empty())
}

/// The overrides in force on this thread, outermost first, for keys that
/// must tell translations under them apart.
pub fn current() -> Vec<(Switch, Option<String>)> {
    if !USED.load(Ordering::Relaxed) {
        return Vec::new();
    }
    STACK.with(|stack| stack.borrow().iter().map(|(s, v)| (*s, v.as_deref().map(str::to_owned))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setter_levers_read_their_override() {
        use crate::emit;
        let on = [
            (Switch::CvtLean, Some("1")),
            (Switch::PoisonBounds, Some("1")),
            (Switch::ZeroSign, Some("on")),
            (Switch::OwnIndexWaterfall, Some("1")),
            (Switch::RtM2ProveV2, Some("1")),
            (Switch::RtM2Force, Some("opaque")),
            (Switch::RtFirstHit, Some("1")),
        ];
        with_overrides(&on, || {
            assert!(emit::cvt_lean() && emit::poison_bounds() && emit::zero_sign());
            assert!(emit::own_index_waterfall::on() && emit::rt_m2_prove_v2() && emit::rt_m2_force());
            assert!(emit::rt_first_hit());
        });
        let off: Vec<_> = on.iter().map(|&(switch, _)| (switch, Some("0"))).collect();
        with_overrides(&off, || {
            assert!(!emit::cvt_lean() && !emit::poison_bounds() && !emit::zero_sign());
            assert!(!emit::own_index_waterfall::on() && !emit::rt_m2_prove_v2() && !emit::rt_m2_force());
            assert!(!emit::rt_first_hit());
        });
        for (i, switch) in Switch::ALL.into_iter().enumerate() {
            assert_eq!(switch as usize, i);
            assert_eq!(Switch::from_name(NAMES[i]), Some(switch));
        }
    }

    #[test]
    fn nested_overrides_restore_and_stay_on_their_thread() {
        const K: Switch = Switch::PsOptV1;
        assert_eq!(Switch::from_name(K.name()), Some(K));
        assert_eq!(get_by_name("VICTORY_SHADER_NOT_A_SWITCH"), None);
        assert_eq!(get(K), None);
        with_overrides(&[(K, Some("1"))], || {
            assert_eq!(get(K), Some(Some("1".into())));
            assert!(active());
            with_overrides(&[(K, None)], || assert_eq!(get(K), Some(None)));
            assert_eq!(get(K), Some(Some("1".into())));
            std::thread::spawn(|| {
                assert_eq!(get(K), None, "another thread keeps its own switches");
                assert!(!active());
            })
            .join()
            .unwrap();
        });
        assert_eq!(get(K), None);
        assert!(!active());
        let unwound = std::panic::catch_unwind(|| with_overrides(&[(K, Some("2"))], || panic!("unwind")));
        assert!(unwound.is_err());
        assert_eq!(get(K), None, "an unwinding translation takes its set off");
    }

    /// The wired getters read the thread's override, two threads at once under different values.
    #[test]
    fn wired_getters_follow_each_threads_override() {
        use crate::emit::bitcode::opt::{RematV3, remat_v3};
        let side = |v3: Option<&'static str>, ps: Option<&'static str>| {
            std::thread::spawn(move || {
                let set = [(Switch::RematV3, v3), (Switch::PsOptV1, ps)];
                with_overrides(&set, || {
                    (0..200).map(|_| (remat_v3(), crate::emit::ps_opt_v1())).collect::<Vec<_>>()
                })
            })
        };
        let (a, b) = (side(None, Some("0")), side(Some("remat"), Some("on")));
        let (a, b) = (a.join().unwrap(), b.join().unwrap());
        assert!(a.iter().all(|&(v3, ps)| v3 == RematV3::Off && !ps));
        assert!(b.iter().all(|&(v3, ps)| v3 == RematV3::Remat && ps));
    }
}
