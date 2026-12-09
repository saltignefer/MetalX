//! Where one translation spends its time, per phase, on this thread: for the
//! `shader translated slowly` line, which needs to tell a structurisation that
//! blew up from a lowering retried many times.
//!
//! Phases nest where the code does: `lower_us` includes `opt_us`.
//!
//! Only a [`Scope`] begun with recording on keeps anything: outside one (or
//! inside one begun off, or within [`outside`]) a timer reads no clock and
//! touches no thread-local total.

use std::cell::Cell;
use std::time::Instant;

/// Times in microseconds, summed over every run of the phase inside one
/// [`Scope`] on this thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Phases {
    pub spill_us: u64,
    pub structure_us: u64,
    /// Largest [`crate::structure::Bools`] made (nodes, the constants included).
    pub nodes: u64,
    pub resource_us: u64,
    pub io_us: u64,
    pub lower_us: u64,
    /// Lowerings started; past the first, each is a retry: another form, or
    /// the same form again after a phi or the exchange banks stopped it.
    pub lowers: u64,
    pub opt_us: u64,
}

impl Phases {
    /// Lowerings after the first.
    pub fn retries(&self) -> u64 {
        self.lowers.saturating_sub(1)
    }
}

thread_local! {
    static PHASES: Cell<Phases> = const {
        Cell::new(Phases {
            spill_us: 0,
            structure_us: 0,
            nodes: 0,
            resource_us: 0,
            io_us: 0,
            lower_us: 0,
            lowers: 0,
            opt_us: 0,
        })
    };
    /// Whether the innermost [`Scope`] on this thread records.
    static RECORDING: Cell<bool> = const { Cell::new(false) };
}

/// The phases of what runs on this thread while it lives. Begun with `on`
/// false (no one will read them, e.g. the logging they are for is off), it
/// keeps nothing and timers read no clock. A scope inside another hides its
/// phases from the outer one, which gets its own back when the inner ends.
pub struct Scope {
    active: bool,
    was: bool,
    outer: Phases,
    /// Not `Send`: it restores this thread's state.
    _thread: std::marker::PhantomData<*const ()>,
}

impl Scope {
    pub fn begin(on: bool) -> Scope {
        let was = RECORDING.get();
        if !was && !on {
            return Scope {
                active: false,
                was: false,
                outer: Phases::default(),
                _thread: std::marker::PhantomData,
            };
        }
        RECORDING.set(on);
        Scope {
            active: true,
            was,
            outer: PHASES.take(),
            _thread: std::marker::PhantomData,
        }
    }

    /// What was spent inside the scope (all zero when it was begun off).
    pub fn finish(self) -> Phases {
        if !self.active {
            return Phases::default();
        }
        PHASES.get()
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        RECORDING.set(self.was);
        PHASES.set(self.outer);
    }
}

/// Runs `f` with recording off: work in the scope that is not the
/// translation's (the depth-image binding analysis runs structurisation and
/// resource tracking again) stays out of its phases.
pub fn outside<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            RECORDING.set(self.0);
        }
    }
    let _restore = Restore(RECORDING.replace(false));
    f()
}

fn recording() -> bool {
    RECORDING.get()
}

fn update(f: impl FnOnce(&mut Phases)) {
    PHASES.with(|cell| {
        let mut phases = cell.get();
        f(&mut phases);
        cell.set(phases);
    });
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Phase {
    Spill,
    Structure,
    Resource,
    Io,
    Lower,
    Opt,
}

/// Adds the time until it is dropped to its phase, when started while
/// recording.
pub(crate) struct Timer {
    phase: Phase,
    start: Option<Instant>,
}

impl Timer {
    pub(crate) fn start(phase: Phase) -> Self {
        if !recording() {
            return Timer { phase, start: None };
        }
        if let Phase::Lower = phase {
            update(|p| p.lowers += 1);
        }
        Timer { phase, start: Some(Instant::now()) }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        let us = start.elapsed().as_micros() as u64;
        update(|p| {
            let field = match self.phase {
                Phase::Spill => &mut p.spill_us,
                Phase::Structure => &mut p.structure_us,
                Phase::Resource => &mut p.resource_us,
                Phase::Io => &mut p.io_us,
                Phase::Lower => &mut p.lower_us,
                Phase::Opt => &mut p.opt_us,
            };
            *field += us;
        });
    }
}

/// A lowering runs again inside the one timed ([`Phases::lowers`]).
pub(crate) fn lower_again() {
    if recording() {
        update(|p| p.lowers += 1);
    }
}

/// A structurisation made `nodes` nodes.
pub(crate) fn nodes(nodes: usize) {
    if recording() {
        update(|p| p.nodes = p.nodes.max(nodes as u64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_add_up_inside_a_scope_and_nothing_is_kept_outside_one() {
        // Outside any scope: no clock, no total.
        let idle = Timer::start(Phase::Lower);
        assert!(idle.start.is_none());
        drop(idle);
        nodes(9);
        assert_eq!(PHASES.get(), Phases::default());

        let scope = Scope::begin(true);
        {
            let _lower = Timer::start(Phase::Lower);
            let _opt = Timer::start(Phase::Opt);
        }
        let again = Timer::start(Phase::Lower);
        drop(again);
        lower_again();
        nodes(7);
        nodes(3);
        outside(|| {
            let skipped = Timer::start(Phase::Structure);
            assert!(skipped.start.is_none());
            nodes(100);
        });
        let inner = Scope::begin(true);
        lower_again();
        assert_eq!(inner.finish().lowers, 1);
        let p = scope.finish();
        assert_eq!((p.lowers, p.retries(), p.nodes), (3, 2, 7));
        assert!(!recording());
        assert_eq!(PHASES.get(), Phases::default());

        let off = Scope::begin(false);
        let quiet = Timer::start(Phase::Spill);
        assert!(quiet.start.is_none());
        drop(quiet);
        lower_again();
        assert_eq!(off.finish(), Phases::default());
    }
}
