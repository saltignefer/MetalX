use std::io;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

#[derive(Default)]
struct State {
    worker: Option<JoinHandle<()>>,
    pending: bool,
    stopped: bool,
}

#[derive(Default)]
struct Signal {
    state: Mutex<State>,
    wake: Condvar,
}

#[derive(Default)]
pub(super) struct ArchiveSaver {
    signal: Arc<Signal>,
    joined: OnceLock<()>,
}

impl ArchiveSaver {
    pub(super) fn request<F>(&self, start: impl FnOnce() -> F) -> io::Result<()>
    where
        F: FnMut() + Send + 'static,
    {
        let mut state = self.signal.state.lock().unwrap();
        if state.stopped {
            return Ok(());
        }
        if state.worker.is_none() {
            let signal = Arc::clone(&self.signal);
            let save = start();
            state.worker = Some(
                thread::Builder::new()
                    .name("Metal archive saver".into())
                    .spawn(move || { victory_metal::thread_qos::own_thread_start(); Self::run(signal, save) })?,
            );
        }
        state.pending = true;
        self.signal.wake.notify_one();
        Ok(())
    }

    fn run(signal: Arc<Signal>, mut save: impl FnMut()) {
        loop {
            let state = signal.state.lock().unwrap();
            let mut state = signal
                .wake
                .wait_while(state, |state| !state.pending && !state.stopped)
                .unwrap();
            if state.stopped {
                return;
            }
            state.pending = false;
            drop(state);
            save();
        }
    }

    pub(super) fn stop_and_join(&self) {
        self.joined.get_or_init(|| {
            let worker = {
                let mut state = self.signal.state.lock().unwrap();
                state.stopped = true;
                self.signal.wake.notify_one();
                state.worker.take()
            };
            if let Some(worker) = worker
                && worker.join().is_err()
            {
                tracing::warn!("Metal archive saver panicked");
            }
        });
    }
}

impl Drop for ArchiveSaver {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    const WAIT: Duration = Duration::from_secs(5);

    #[test]
    fn requests_during_a_save_coalesce_into_one_pass_on_the_same_thread() {
        let saver = ArchiveSaver::default();
        let (started, passes) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        saver
            .request(|| {
                move || {
                    started.send(thread::current().id()).unwrap();
                    blocked.recv_timeout(WAIT).unwrap();
                }
            })
            .unwrap();
        let worker = passes.recv_timeout(WAIT).unwrap();
        assert_ne!(worker, thread::current().id());

        for _ in 0..10 {
            saver
                .request::<fn()>(|| panic!("started another saver"))
                .unwrap();
        }
        release.send(()).unwrap();
        assert_eq!(passes.recv_timeout(WAIT).unwrap(), worker);
        release.send(()).unwrap();
        assert_eq!(
            passes.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        saver.stop_and_join();
        assert_eq!(passes.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    }

    #[test]
    fn shutdown_joins_active_save_and_discards_pending_requests() {
        let saver = ArchiveSaver::default();
        let (started, passes) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        saver
            .request(|| {
                move || {
                    started.send(()).unwrap();
                    blocked.recv_timeout(WAIT).unwrap();
                }
            })
            .unwrap();
        passes.recv_timeout(WAIT).unwrap();
        saver
            .request::<fn()>(|| panic!("started another saver"))
            .unwrap();

        thread::scope(|scope| {
            let (finished, shutdown) = mpsc::channel();
            let saver = &saver;
            let join = scope.spawn(move || {
                saver.stop_and_join();
                finished.send(()).unwrap();
            });
            let deadline = Instant::now() + WAIT;
            while !saver.signal.state.lock().unwrap().stopped {
                assert!(
                    Instant::now() < deadline,
                    "shutdown did not signal the worker"
                );
                thread::yield_now();
            }
            assert_eq!(shutdown.try_recv(), Err(mpsc::TryRecvError::Empty));
            saver
                .request::<fn()>(|| panic!("restarted stopped saver"))
                .unwrap();

            release.send(()).unwrap();
            shutdown.recv_timeout(WAIT).unwrap();
            join.join().unwrap();
            assert_eq!(passes.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        });
    }

    #[test]
    fn shutdown_before_the_first_request_leaves_the_saver_stopped() {
        let saver = ArchiveSaver::default();
        saver.stop_and_join();
        saver
            .request::<fn()>(|| panic!("started stopped saver"))
            .unwrap();
    }
}
