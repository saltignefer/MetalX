use std::sync::{Condvar, Mutex, MutexGuard, TryLockError};

/// The submit lock makes publication follow Metal queue order. The completion
/// worker needs only the state lock and can retire earlier work during commit.
pub(super) struct FlightQueue<T> {
    submit: Mutex<()>,
    state: Mutex<T>,
    pub(super) changed: Condvar,
}

impl<T> FlightQueue<T> {
    pub(super) const fn new(state: T) -> Self {
        Self { submit: Mutex::new(()), state: Mutex::new(state), changed: Condvar::new() }
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, T> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Check under the state lock so a drain cannot miss the submitter's wake.
    pub(super) fn committing(&self) -> bool {
        matches!(self.submit.try_lock(), Err(TryLockError::WouldBlock))
    }

    pub(super) fn commit<C, R>(
        &self,
        commit: impl FnOnce() -> Option<C>,
        publish: impl FnOnce(&mut T, C) -> R,
    ) -> Option<R> {
        let submit = self.submit.lock().unwrap_or_else(|e| e.into_inner());
        let Some(committed) = commit() else {
            // Refused: wake under the state lock (a drain checks `committing()`
            // under it), then drop `publish` (it may own a drawable) unlocked.
            drop(submit);
            let state = self.lock();
            self.changed.notify_all();
            drop(state);
            drop(publish);
            return None;
        };
        let mut state = self.lock();
        let published = publish(&mut state, committed);
        drop(submit);
        self.changed.notify_all();
        drop(state);
        Some(published)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::metal_texture_upload_budget::{Admission, CAPACITY, SLAB_BYTES, SlabPool, UploadBudget};
    use std::collections::VecDeque;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Duration;

    #[test]
    fn completion_recycles_only_published_work_while_the_next_commit_is_blocked() {
        let bytes = SLAB_BYTES / 2;
        let mut slabs = SlabPool::new(1);
        let older = slabs.reserve(bytes, Some).unwrap();
        let staged = slabs.reserve(bytes, Some).unwrap();
        let queue = FlightQueue::new((VecDeque::new(), UploadBudget::new()));
        let publish = |(pending, budget): &mut (VecDeque<_>, UploadBudget), upload| {
            budget.submitted(bytes as u64);
            pending.push_back(upload);
        };
        queue.commit(|| Some(older), publish).unwrap();

        let timeout = Duration::from_secs(5);
        let (started, in_commit) = channel();
        let (resume, finish) = channel();
        let (retired, older_done) = channel();
        std::thread::scope(|threads| {
            let submit = threads.spawn(|| queue.commit(move || {
                started.send(()).unwrap();
                finish.recv_timeout(timeout).unwrap();
                Some(staged)
            }, publish));
            in_commit.recv_timeout(timeout).unwrap();
            let completion = threads.spawn(|| {
                let (pending, budget) = &mut *queue.lock();
                let older = pending.pop_front().unwrap();
                assert_eq!(older.offset(), 0);
                drop(older);
                budget.retire_oldest();
                assert!(pending.is_empty());
                assert_eq!(budget.admission(CAPACITY), Admission::Fits);
                assert!(queue.committing());
                retired.send(()).unwrap();
            });
            older_done.recv_timeout(timeout).expect("older work must retire during commit");
            assert!(slabs.reserve(SLAB_BYTES, Some).is_none());
            assert_eq!(slabs.reserve(bytes, Some).unwrap().offset(), 0);
            resume.send(()).unwrap();
            submit.join().unwrap().unwrap();
            completion.join().unwrap();
        });

        let (pending, budget) = &mut *queue.lock();
        assert!(!queue.committing());
        assert_eq!(budget.admission(CAPACITY), Admission::Wait);
        assert_eq!(pending.pop_front().unwrap().offset(), bytes);
        budget.retire_oldest();
        assert!(pending.is_empty());
        assert_eq!(budget.admission(CAPACITY), Admission::Fits);
        assert!(slabs.reserve(SLAB_BYTES, Some).is_some());
    }

    /// W12-169d P1 #1: a refused commit drops `publish`, which may own a
    /// Metal drawable (its release may take Metal's own locks), with the
    /// state (`FLIGHTS`) and submit locks released.
    #[test]
    fn refused_commit_drops_publish_unlocked() {
        struct Observer<'a>(&'a FlightQueue<()>, &'a std::cell::Cell<Option<bool>>);
        impl Drop for Observer<'_> {
            fn drop(&mut self) {
                let unlocked = self.0.state.try_lock().is_ok() && self.0.submit.try_lock().is_ok();
                self.1.set(Some(unlocked));
            }
        }
        let queue = FlightQueue::new(());
        let seen = std::cell::Cell::new(None);
        let observer = Observer(&queue, &seen);
        assert!(queue.commit(|| None::<()>, move |_, ()| drop(observer)).is_none());
        assert_eq!(seen.get(), Some(true), "publish dropped under a lock");
    }

    /// W12-169e: a drain that saw `committing()` under the state lock and
    /// reaches `wait` late is still woken by a refused commit, and `publish`
    /// drops only after the drain released the state lock.
    #[test]
    fn refused_commit_wakes_a_late_drain() {
        struct Observer<'a>(&'a FlightQueue<()>, Receiver<()>, Sender<bool>);
        impl Drop for Observer<'_> {
            fn drop(&mut self) {
                self.1.recv_timeout(Duration::from_secs(5)).unwrap();
                let unlocked = self.0.state.try_lock().is_ok() && self.0.submit.try_lock().is_ok();
                self.2.send(unlocked).unwrap();
            }
        }
        let queue = FlightQueue::new(());
        let timeout = Duration::from_secs(5);
        let (started, in_commit) = channel();
        let (refuse, refused) = channel();
        let (released, drain_released) = channel();
        let (seen, unlocked) = channel();
        let observer = Observer(&queue, drain_released, seen);
        std::thread::scope(|threads| {
            let submit = threads.spawn(|| queue.commit(move || {
                started.send(()).unwrap();
                refused.recv_timeout(timeout).unwrap();
                None::<()>
            }, move |_, ()| drop(observer)));
            in_commit.recv_timeout(timeout).unwrap();
            let state = queue.lock();
            assert!(queue.committing());
            refuse.send(()).unwrap();
            while queue.committing() {
                std::thread::yield_now();
            }
            // Late to `wait`: an unsynchronized notify would be lost by now.
            std::thread::sleep(Duration::from_millis(50));
            let (state, wait) = queue.changed.wait_timeout(state, timeout).unwrap();
            assert!(!wait.timed_out(), "the refused commit's wake was lost");
            drop(state);
            released.send(()).unwrap();
            assert!(submit.join().unwrap().is_none());
        });
        assert_eq!(unlocked.recv_timeout(timeout), Ok(true), "publish dropped under a lock");
    }

    #[test]
    fn refused_commit_leaves_the_batch_for_retry() {
        let queue = FlightQueue::new((VecDeque::new(), UploadBudget::new()));
        let mut staged = vec![42];
        let mut publish = |(pending, budget): &mut (VecDeque<_>, UploadBudget), ()| {
            budget.submitted(CAPACITY);
            pending.push_back(std::mem::take(&mut staged));
        };
        assert!(queue.commit(|| None, &mut publish).is_none());
        {
            let (pending, budget) = &*queue.lock();
            assert!(pending.is_empty());
            assert_eq!(budget.admission(CAPACITY), Admission::Fits);
            assert!(!queue.committing());
        }
        queue.commit(|| Some(()), publish).unwrap();
        let (pending, budget) = &*queue.lock();
        assert_eq!(pending.front().unwrap(), &[42]);
        assert_eq!(budget.admission(CAPACITY), Admission::Wait);
    }
}
