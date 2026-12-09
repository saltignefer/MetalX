//! Exclusive ownership of the native encoding state, and the gate that
//! retirement checks against it.
//!
//! The state (staging slots, indirect arena, ambient state and the open
//! command buffer) is owned by whoever holds the slot's lock, for as long as
//! the [`NativeGuard`] lives. A second owner waits; it never gets an empty
//! stand-in that would drop the open command buffer when restored. Taking
//! the slot again on a thread that already holds it is a bug and panics,
//! instead of deadlocking.
//!
//! `uncommitted` is set while a command buffer of native work exists that
//! has not been committed: one being encoded, or one left open between
//! submissions. Its serial is not in `latest_submission()` yet, so nothing
//! may be sealed for retirement behind `latest` while it is set.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

thread_local! {
    /// The slots this thread holds (their addresses).
    static HELD: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

pub(crate) struct NativeSlot<T> {
    state: Mutex<Option<T>>,
    uncommitted: AtomicBool,
}

pub(crate) struct NativeGuard<'a, T: Default> {
    slot: &'a NativeSlot<T>,
    state: MutexGuard<'a, Option<T>>,
}

impl<T> NativeSlot<T> {
    pub(crate) const fn new() -> Self {
        Self { state: Mutex::new(None), uncommitted: AtomicBool::new(false) }
    }

    fn key(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    /// Whether the calling thread owns the state now.
    pub(crate) fn held_here(&self) -> bool {
        let key = self.key();
        HELD.with(|held| held.borrow().contains(&key))
    }

    /// Whether native work exists that is not committed yet.
    pub(crate) fn uncommitted(&self) -> bool {
        self.uncommitted.load(Ordering::Acquire)
    }

    /// Marks native work as uncommitted (a command buffer was taken or
    /// created) or as committed (none is left).
    pub(crate) fn set_uncommitted(&self, uncommitted: bool) {
        self.uncommitted.store(uncommitted, Ordering::Release);
    }

    fn mark_held(&self) {
        let key = self.key();
        HELD.with(|held| held.borrow_mut().push(key));
    }
}

impl<T: Default> NativeSlot<T> {
    /// Waits for exclusive ownership of the state.
    pub(crate) fn take(&self) -> NativeGuard<'_, T> {
        assert!(
            !self.held_here(),
            "native Metal state taken twice on one thread: the open command buffer would be lost",
        );
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.own(state)
    }

    /// Ownership if nobody holds the state (this thread included).
    pub(crate) fn try_take(&self) -> Option<NativeGuard<'_, T>> {
        if self.held_here() {
            return None;
        }
        let state = match self.state.try_lock() {
            Ok(state) => state,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some(self.own(state))
    }

    fn own<'a>(&'a self, mut state: MutexGuard<'a, Option<T>>) -> NativeGuard<'a, T> {
        state.get_or_insert_with(T::default);
        self.mark_held();
        NativeGuard { slot: self, state }
    }

    /// A retirement boundary for callers that cannot commit an open buffer.
    pub(crate) fn try_committed<R>(&self, run: impl FnOnce() -> R) -> Option<R> {
        self.boundary(|_| {}, run)
    }

    /// Runs `seal` at a retirement boundary: with no uncommitted native
    /// work, while no other thread can start any. Uncommitted work is first
    /// committed by `flush` when the state is free; inside an encode (this
    /// thread holds the state) or while another thread encodes, the
    /// boundary holds back instead of waiting, so it never deadlocks with
    /// the encoder's own locks. `None`: held back, nothing sealed.
    pub(crate) fn boundary<R>(&self, flush: impl FnOnce(&mut T), seal: impl FnOnce() -> R) -> Option<R> {
        if self.held_here() {
            return (!self.uncommitted()).then(seal);
        }
        let mut guard = self.try_take()?;
        if self.uncommitted() {
            flush(&mut guard);
            if self.uncommitted() {
                return None;
            }
        }
        Some(seal())
    }
}

impl<T: Default> std::ops::Deref for NativeGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.state.as_ref().expect("initialized when taken")
    }
}

impl<T: Default> std::ops::DerefMut for NativeGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.state.as_mut().expect("initialized when taken")
    }
}

impl<T: Default> Drop for NativeGuard<'_, T> {
    fn drop(&mut self) {
        let key = self.slot.key();
        HELD.with(|held| {
            let mut held = held.borrow_mut();
            if let Some(at) = held.iter().rposition(|&k| k == key) {
                held.swap_remove(at);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::NativeSlot;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    #[derive(Default)]
    struct State {
        /// Stands in for the open command buffer: work no owner may lose.
        open: Option<u64>,
        appended: u64,
    }

    #[test]
    fn concurrent_owners_are_serialized_and_never_see_an_empty_stand_in() {
        static SLOT: NativeSlot<State> = NativeSlot::new();
        SLOT.take().open = Some(0);
        const THREADS: usize = 8;
        const ROUNDS: u64 = 500;
        let inside = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS).map(|_| {
            let (inside, start) = (Arc::clone(&inside), Arc::clone(&start));
            std::thread::spawn(move || {
                start.wait();
                for _ in 0..ROUNDS {
                    let mut state = SLOT.take();
                    assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0, "two owners at once");
                    // The open buffer is always there to append to.
                    let open = state.open.take().expect("open buffer lost to a concurrent take");
                    std::thread::yield_now();
                    state.open = Some(open + 1);
                    state.appended += 1;
                    inside.fetch_sub(1, Ordering::SeqCst);
                }
            })
        }).collect();
        for thread in threads {
            thread.join().unwrap();
        }
        let state = SLOT.take();
        assert_eq!(state.open, Some(THREADS as u64 * ROUNDS));
        assert_eq!(state.appended, THREADS as u64 * ROUNDS);
    }

    #[test]
    fn a_second_take_on_the_owning_thread_panics_instead_of_losing_state() {
        static SLOT: NativeSlot<State> = NativeSlot::new();
        let outer = SLOT.take();
        assert!(SLOT.held_here());
        assert!(SLOT.try_take().is_none());
        let reentered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(SLOT.take())));
        assert!(reentered.is_err());
        drop(outer);
        assert!(!SLOT.held_here());
        // Ownership is released on unwind too.
        let _ = std::panic::catch_unwind(|| {
            let _state = SLOT.take();
            panic!("encode failed");
        });
        assert!(!SLOT.held_here());
        assert!(SLOT.try_take().is_some());
    }

    #[test]
    fn the_boundary_commits_an_open_buffer_before_sealing() {
        static SLOT: NativeSlot<State> = NativeSlot::new();
        {
            let mut state = SLOT.take();
            state.open = Some(7);
            SLOT.set_uncommitted(true);
        }
        let sealed = SLOT.boundary(
            |state| {
                assert_eq!(state.open.take(), Some(7));
                SLOT.set_uncommitted(false);
            },
            || {
                assert!(!SLOT.uncommitted(), "sealed behind an uncommitted buffer");
                "sealed"
            },
        );
        assert_eq!(sealed, Some("sealed"));
        assert_eq!(SLOT.take().open, None);
    }

    #[test]
    fn the_boundary_holds_back_when_the_buffer_cannot_be_committed() {
        static SLOT: NativeSlot<State> = NativeSlot::new();
        SLOT.set_uncommitted(true);
        // A flush that fails to commit leaves the gate closed.
        assert_eq!(SLOT.boundary(|_| {}, || unreachable!("sealed while uncommitted")), None::<()>);
        // Inside an encode (this thread holds the state), it cannot flush.
        {
            let _encoding = SLOT.take();
            assert_eq!(
                SLOT.boundary(|_| unreachable!("flushed inside an encode"), || unreachable!("sealed inside an encode")),
                None::<()>,
            );
        }
        // The encode's own pre-buffer reclaim, with nothing uncommitted.
        SLOT.set_uncommitted(false);
        {
            let _encoding = SLOT.take();
            assert_eq!(SLOT.boundary(|_| unreachable!(), || 1), Some(1));
        }
    }

    #[test]
    fn pressure_eviction_keeps_backing_resident_through_open_buffer_completion() {
        let slot = NativeSlot::<State>::new();
        let mut retired = victory_metal::retire::Retirement::new();
        let mut latest = 6;
        {
            let mut state = slot.take();
            state.open = Some(7);
            slot.set_uncommitted(true);
        }
        let mut backing = Some("wrapper");
        let mut evict = |latest| {
            retired.retire(backing.take().unwrap(), 1);
            retired.seal(latest);
        };

        assert_eq!(slot.try_committed(|| evict(latest)), None);
        slot.boundary(|state| {
            latest = state.open.take().unwrap();
            slot.set_uncommitted(false);
        }, || ()).unwrap();
        assert_eq!(slot.try_committed(|| evict(latest)), Some(()));
        assert!(retired.take(6).is_empty());
        assert_eq!(retired.take(7), ["wrapper"]);
    }

    #[test]
    fn the_boundary_never_waits_for_another_encoder() {
        static SLOT: NativeSlot<State> = NativeSlot::new();
        let (held, ready) = std::sync::mpsc::channel();
        let (release, done) = std::sync::mpsc::channel::<()>();
        let encoder = std::thread::spawn(move || {
            let _state = SLOT.take();
            SLOT.set_uncommitted(true);
            held.send(()).unwrap();
            done.recv().unwrap();
            SLOT.set_uncommitted(false);
        });
        ready.recv().unwrap();
        assert_eq!(SLOT.boundary(|_| unreachable!(), || unreachable!()), None::<()>);
        release.send(()).unwrap();
        encoder.join().unwrap();
        assert_eq!(SLOT.boundary(|_| unreachable!(), || 2), Some(2));
    }
}
