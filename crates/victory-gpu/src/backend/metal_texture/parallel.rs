//! CPU work of one texture upload batch (detiling title textures into their
//! staging) spread over a few scoped threads. A heap sync that binds a few
//! hundred new textures otherwise detiles them one after another on the
//! binding thread, under the heaps lock every other binder waits for.

use std::sync::{Mutex, OnceLock};

/// Total weight below which the jobs run on the calling thread: starting
/// threads costs more than detiling a few small textures.
pub(crate) const MIN_PARALLEL_WEIGHT: u64 = 1 << 20;

/// Threads a batch may use, the calling one included
/// (`VICTORY_METAL_DETILE_THREADS`, default up to 8; 1 turns it off).
pub(crate) fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("VICTORY_METAL_DETILE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
            .max(1)
    })
}

/// Runs `work` once on every job, on up to `threads` threads (this one
/// among them) when the jobs' total `weight` reaches `min_weight`, the
/// heaviest first; else in order on this thread. Returns the threads used.
pub(crate) fn for_each<T: Send>(
    jobs: &mut [T],
    threads: usize,
    min_weight: u64,
    weight: impl Fn(&T) -> u64,
    work: impl Fn(&mut T) + Sync,
) -> usize {
    let threads = threads.min(jobs.len()).max(1);
    if threads == 1 || jobs.iter().map(&weight).sum::<u64>() < min_weight {
        jobs.iter_mut().for_each(work);
        return 1;
    }
    let mut order: Vec<&mut T> = jobs.iter_mut().collect();
    order.sort_by_key(|job| std::cmp::Reverse(weight(job)));
    let queue = Mutex::new(order.into_iter());
    let next = || queue.lock().unwrap_or_else(|e| e.into_inner()).next();
    let drain = || {
        while let Some(job) = next() {
            work(job);
        }
    };
    std::thread::scope(|scope| {
        let mut started = 1;
        for _ in 1..threads {
            // A thread that does not start leaves its share to the others.
            if std::thread::Builder::new().name("Metal detile".into()).spawn_scoped(scope, drain).is_ok() {
                started += 1;
            }
        }
        drain();
        started
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn disjoint_staging_slices_can_be_filled_in_parallel() {
        use super::super::metal_texture_upload_budget::{SlabPool, SLAB_ALIGNMENT, SLAB_COUNT};
        let mut pool = SlabPool::new(SLAB_COUNT);
        let mut bytes = vec![0u8; 32 * SLAB_ALIGNMENT];
        let base = bytes.as_mut_ptr() as usize;
        let mut jobs: Vec<_> = (0..32).map(|index| (index, pool.reserve(SLAB_ALIGNMENT, |_| Some(base)).unwrap())).collect();
        for_each(&mut jobs, 4, 0, |_| 1, |(index, lease)| {
            assert_eq!(lease.offset(), *index * SLAB_ALIGNMENT);
            // SAFETY: the lease exclusively owns this range of the backing
            // vector, which stays alive until all worker threads have joined.
            let slice = unsafe { std::slice::from_raw_parts_mut(
                (*lease.backing() as *mut u8).add(lease.offset()), lease.len(),
            ) };
            slice.fill(*index as u8 + 1);
        });
        for (index, chunk) in bytes.chunks_exact(SLAB_ALIGNMENT).enumerate() {
            assert!(chunk.iter().all(|byte| *byte == index as u8 + 1));
        }
    }

    #[test]
    fn light_batches_stay_on_the_calling_thread_in_order() {
        let me = std::thread::current().id();
        let mut jobs: Vec<(u64, Option<std::thread::ThreadId>)> = (0..5).map(|i| (i, None)).collect();
        let order = Mutex::new(Vec::new());
        let used = for_each(&mut jobs, 8, 1 << 20, |job| job.0, |job| {
            job.1 = Some(std::thread::current().id());
            order.lock().unwrap().push(job.0);
        });
        assert_eq!(used, 1);
        assert!(jobs.iter().all(|job| job.1 == Some(me)));
        assert_eq!(order.into_inner().unwrap(), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn heavy_batches_run_every_job_once_across_threads() {
        let mut jobs: Vec<(u64, usize, Option<std::thread::ThreadId>)> = (0..64).map(|i| (1 << 16, i, None)).collect();
        let runs = AtomicUsize::new(0);
        let used = for_each(&mut jobs, 4, 1 << 20, |job| job.0, |job| {
            runs.fetch_add(1, Ordering::Relaxed);
            job.2 = Some(std::thread::current().id());
            // Long enough that every thread takes some jobs.
            std::thread::sleep(std::time::Duration::from_millis(2));
        });
        assert_eq!(used, 4);
        assert_eq!(runs.into_inner(), 64);
        let threads: HashSet<_> = jobs.iter().map(|job| job.2.expect("every job ran")).collect();
        assert!(threads.len() > 1, "{threads:?}");
    }

    #[test]
    fn one_job_or_one_thread_never_spawns() {
        let me = std::thread::current().id();
        let mut one = [(u64::MAX, None)];
        assert_eq!(for_each(&mut one, 8, 0, |job| job.0, |job| job.1 = Some(std::thread::current().id())), 1);
        assert_eq!(one[0].1, Some(me));
        let mut many: Vec<(u64, Option<std::thread::ThreadId>)> = (0..8).map(|_| (u64::MAX / 16, None)).collect();
        assert_eq!(for_each(&mut many, 1, 0, |job| job.0, |job| job.1 = Some(std::thread::current().id())), 1);
        assert!(many.iter().all(|job| job.1 == Some(me)));
    }
}
