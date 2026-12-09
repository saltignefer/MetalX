use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Mutex, OnceLock};

type BuildResult<V, E> = Result<(Arc<V>, usize), E>;
type Flight<V, E> = Arc<OnceLock<BuildResult<V, E>>>;

struct Entries<K, V, E> {
    ready: HashMap<K, (Arc<V>, usize)>,
    pending: HashMap<K, Flight<V, E>>,
    oldest: VecDeque<K>,
    bytes: usize,
}

/// FIFO for completed builds and single-flight for misses. The budget covers
/// the cache's own references; callers can keep evicted values alive.
pub(super) struct BuildCache<K, V, E> {
    budget: usize,
    entries: Mutex<Entries<K, V, E>>,
}

impl<K: Copy + Eq + Hash, V, E: Clone> BuildCache<K, V, E> {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            budget,
            entries: Mutex::new(Entries {
                ready: HashMap::new(),
                pending: HashMap::new(),
                oldest: VecDeque::new(),
                bytes: 0,
            }),
        }
    }

    pub(super) fn get_or_build(
        &self,
        key: K,
        build: impl FnOnce() -> Result<(V, usize), E>,
    ) -> Result<Arc<V>, E> {
        let flight = {
            let mut entries = self.entries.lock().unwrap();
            if let Some((value, _)) = entries.ready.get(&key) {
                return Ok(Arc::clone(value));
            }
            Arc::clone(entries.pending.entry(key).or_default())
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            flight
                .get_or_init(|| build().map(|(value, bytes)| (Arc::new(value), bytes.max(1))))
                .clone()
        }));

        let mut evicted = Vec::new();
        {
            let mut entries = self.entries.lock().unwrap();
            // Only the current flight can publish. On panic, OnceLock lets a
            // waiter retry. Remove a panic-only flight when its last caller leaves.
            if entries
                .pending
                .get(&key)
                .is_some_and(|active| Arc::ptr_eq(active, &flight))
                && (result.is_ok() || Arc::strong_count(&flight) == 2)
            {
                entries.pending.remove(&key);
                if let Ok(Ok((value, bytes))) = &result
                    && *bytes <= self.budget
                {
                    while entries.bytes > self.budget - bytes {
                        let oldest = entries.oldest.pop_front().unwrap();
                        let (value, size) = entries.ready.remove(&oldest).unwrap();
                        entries.bytes -= size;
                        evicted.push(value);
                    }
                    entries.ready.insert(key, (Arc::clone(value), *bytes));
                    entries.oldest.push_back(key);
                    entries.bytes += bytes;
                }
            }
            drop(flight);
        }
        // Evicting a Metal library can cross the native bridge on drop.
        drop(evicted);
        match result {
            Ok(result) => result.map(|(value, _)| value),
            Err(panic) => resume_unwind(panic),
        }
    }

    /// Drops `key`'s cached value if it is still `value`, so the next
    /// [`Self::get_or_build`] builds it again. Returns whether it did.
    pub(super) fn evict(&self, key: K, value: &Arc<V>) -> bool {
        let evicted = {
            let mut entries = self.entries.lock().unwrap();
            if !entries.ready.get(&key).is_some_and(|(cached, _)| Arc::ptr_eq(cached, value)) {
                return false;
            }
            let (evicted, bytes) = entries.ready.remove(&key).unwrap();
            entries.bytes -= bytes;
            entries.oldest.retain(|k| *k != key);
            evicted
        };
        drop(evicted);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    const WAIT: Duration = Duration::from_secs(5);

    #[test]
    fn library_cache_reuses_identical_bytes_and_evicts_oldest_by_size() {
        let cache = BuildCache::<_, _, ()>::new(6);
        let load = |bytes: &[u8], id| {
            cache
                .get_or_build(blake3::hash(bytes), || Ok((id, bytes.len())))
                .unwrap()
        };
        let a = load(b"aaa", 1);
        let b = load(b"bb", 2);
        assert!(Arc::ptr_eq(&a, &load(b"aaa", 3)));
        let c = load(b"cccc", 4);
        assert!(Arc::ptr_eq(&b, &load(b"bb", 5)));
        assert!(Arc::ptr_eq(&c, &load(b"cccc", 6)));
        assert_eq!(*load(b"aaa", 7), 7);
        assert_eq!(*a, 1);
        assert_eq!(*load(b"bb", 8), 8);
    }

    #[test]
    fn evict_drops_only_the_value_it_names() {
        let cache = BuildCache::<_, _, ()>::new(4);
        let first = cache.get_or_build(1, || Ok((1, 2))).unwrap();
        let other = Arc::new(1);
        assert!(!cache.evict(1, &other));
        assert!(Arc::ptr_eq(&first, &cache.get_or_build(1, || panic!("cache miss")).unwrap()));
        assert!(cache.evict(1, &first));
        assert!(!cache.evict(1, &first));
        assert_eq!(*cache.get_or_build(1, || Ok((2, 2))).unwrap(), 2);
        // The evicted bytes left the budget: two more fit beside it.
        cache.get_or_build(2, || Ok((3, 2))).unwrap();
        let kept = cache.get_or_build(1, || panic!("evicted by budget")).unwrap();
        assert_eq!(*kept, 2);
    }

    #[test]
    fn oversized_library_is_returned_without_evicting_cached_libraries() {
        let cache = BuildCache::<_, _, ()>::new(3);
        let load = |bytes: &[u8], id| {
            cache
                .get_or_build(blake3::hash(bytes), || Ok((id, bytes.len())))
                .unwrap()
        };
        let keep = load(b"aaa", 1);
        assert_eq!(*load(b"bbbb", 2), 2);
        assert_eq!(*load(b"bbbb", 3), 3);
        assert!(Arc::ptr_eq(&keep, &load(b"aaa", 4)));
    }

    fn wait_for_follower<K: Eq + Hash, V, E>(cache: &BuildCache<K, V, E>, key: K) {
        let deadline = Instant::now() + WAIT;
        while cache
            .entries
            .lock()
            .unwrap()
            .pending
            .get(&key)
            .is_none_or(|flight| Arc::strong_count(flight) < 3)
        {
            assert!(
                Instant::now() < deadline,
                "second caller did not join the build"
            );
            thread::yield_now();
        }
    }

    #[test]
    fn simultaneous_conversions_share_one_artifact_and_allow_other_keys() {
        let cache = BuildCache::<_, _, ()>::new(64);
        let key = (blake3::hash(b"same DXIL and signature"), 1);
        thread::scope(|scope| {
            let (started, ready) = mpsc::channel();
            let (release, blocked) = mpsc::channel();
            let first = scope.spawn(|| {
                cache
                    .get_or_build(key, move || {
                        started.send(()).unwrap();
                        blocked.recv_timeout(WAIT).unwrap();
                        Ok((vec![123], 1))
                    })
                    .unwrap()
            });
            ready.recv_timeout(WAIT).unwrap();
            let second = scope.spawn(|| {
                cache
                    .get_or_build(key, || panic!("duplicate conversion"))
                    .unwrap()
            });
            wait_for_follower(&cache, key);
            let other = cache
                .get_or_build((key.0, 2), || Ok((vec![42], 1)))
                .unwrap();
            assert_eq!(*other, [42]);
            release.send(()).unwrap();

            let artifact = first.join().unwrap();
            assert!(Arc::ptr_eq(&artifact, &second.join().unwrap()));
            assert!(Arc::ptr_eq(
                &artifact,
                &cache.get_or_build(key, || panic!("cache miss")).unwrap()
            ));
        });
    }

    #[test]
    fn simultaneous_library_loads_share_failure_and_can_retry() {
        let cache = BuildCache::<_, u32, _>::new(4);
        let key = blake3::hash(b"metallib");
        thread::scope(|scope| {
            let (started, ready) = mpsc::channel();
            let (release, blocked) = mpsc::channel();
            let first = scope.spawn(|| {
                cache.get_or_build(key, move || {
                    started.send(()).unwrap();
                    blocked.recv_timeout(WAIT).unwrap();
                    Err("library creation failed")
                })
            });
            ready.recv_timeout(WAIT).unwrap();
            let second =
                scope.spawn(|| cache.get_or_build(key, || panic!("duplicate library load")));
            wait_for_follower(&cache, key);
            release.send(()).unwrap();
            assert_eq!(first.join().unwrap(), Err("library creation failed"));
            assert_eq!(second.join().unwrap(), Err("library creation failed"));
        });
        assert_eq!(*cache.get_or_build(key, || Ok((1, 4))).unwrap(), 1);
    }

    #[test]
    fn a_waiter_can_retry_after_a_builder_panics() {
        let cache = BuildCache::<_, _, ()>::new(4);
        thread::scope(|scope| {
            let (started, ready) = mpsc::channel();
            let (release, blocked) = mpsc::channel();
            let first = scope.spawn(|| {
                cache.get_or_build(1, move || {
                    started.send(()).unwrap();
                    blocked.recv_timeout(WAIT).unwrap();
                    panic!("builder failed");
                })
            });
            ready.recv_timeout(WAIT).unwrap();
            let retry = scope.spawn(|| cache.get_or_build(1, || Ok((42, 1))).unwrap());
            wait_for_follower(&cache, 1);
            release.send(()).unwrap();
            assert!(first.join().is_err());
            let artifact = retry.join().unwrap();
            assert_eq!(*artifact, 42);
            assert!(Arc::ptr_eq(
                &artifact,
                &cache.get_or_build(1, || panic!("cache miss")).unwrap()
            ));
        });
    }
}
