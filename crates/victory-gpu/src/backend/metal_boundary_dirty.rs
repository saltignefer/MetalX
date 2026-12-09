//! `VICTORY_METAL_DIRTY_HEAP_BOUNDARY` (on by default; `0` turns it off): a submission
//! boundary skips the fixed work of a per-boundary sweep whose inputs have
//! not changed since that sweep last ran.
//!
//! What each sweep of `MetalBackend::boundary_slots` checks before doing
//! anything, and what this flag adds:
//!
//! - Texture remap eviction (`evict_remapped_textures`, `hs_evict_remapped_us`):
//!   always locked `texture_remaps`, which every title page-mapping call
//!   also locks (`title_memory_changed`), to take an empty queue. Each push
//!   bumps `texture_remap_seq` under that lock first; with the flag, the
//!   producer also announces itself ([`RemapGate::announce`]) before it
//!   locks. A boundary that sees no producer announced and reads the
//!   sequence number the last take recorded ([`RemapGate`]) knows the queue
//!   is empty and does not take the lock. A producer that holds the lock
//!   but has not bumped the number yet is announced, so the boundary waits
//!   for it on the lock as without the flag.
//!   The rest of the function (held texture release, kept-texture expiry,
//!   format-upgrade evictions) runs as before: it depends on time and
//!   submissions, not the queue.
//! - Idle texture eviction (`evict_idle_textures`, `hs_evict_idle_us`): the
//!   sweep runs at most every `SWEEP_INTERVAL_MS`, but every boundary still
//!   took the native encoding slot (`try_committed_native_boundary`) to ask
//!   `sweep_due`. With the flag, a boundary that is not yet due
//!   ([`interval_elapsed`]) returns after the observation bookkeeping.
//!   The warm-up and breaker skip counters then count due checks, not
//!   boundaries.
//! - Alias reconciliation (`refresh_texture_aliases_locked`) and pending
//!   slot drains: already O(1) on a clean boundary (`ChangedTextureAddresses`
//!   flags, `Heap::metal_clean`). Nothing added.
//!
//! Off (`0`, `off`, any other value): every boundary runs every sweep's checks as before.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Whether `value` turns the flag on: unset, empty, `1`, `on`.
pub(crate) fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1" | "on"))
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_DIRTY_HEAP_BOUNDARY").ok().as_deref());
        if on {
            tracing::info!("Metal: boundary sweeps skipped while their inputs are unchanged (VICTORY_METAL_DIRTY_HEAP_BOUNDARY)");
        }
        on
    })
}

/// Whether a sweep last claimed at `last` (0: never) is due at `now`, as
/// `metal_tex_evict::sweep_due` decides before claiming it.
pub(crate) fn interval_elapsed(last: u64, now: u64, interval: u64) -> bool {
    last == 0 || now.saturating_sub(last) >= interval
}

/// The newest remap sequence number whose queue entry a take has emptied,
/// and the producers between announcing a push and finishing it.
///
/// Producers announce themselves, then bump the sequence number and push
/// under the queue lock, and withdraw after unlocking. A taker reads the
/// number before it locks, so its take holds every entry numbered up to
/// what it read. A boundary that sees no producer announced and reads a
/// number no newer than the recorded one has an empty queue to take.
///
/// Why the announcement: a producer may hold the lock without having
/// bumped the number yet. Unflagged, the boundary waits for it on the lock
/// and takes its push; the announcement makes the flagged boundary do the
/// same. The boundary reads the count (SeqCst) before the number
/// (Acquire): a count of 0 is either from before the producer announced
/// (the boundary came first, as if it had locked first) or from its
/// withdrawal (Release), after which the number read is the bumped one.
#[derive(Debug, Default)]
pub(crate) struct RemapGate {
    taken: AtomicU64,
    in_flight: AtomicU32,
}

/// A producer announced to [`RemapGate`]; withdraws on drop, unwinding too.
#[must_use = "the producer is announced only while the guard lives"]
pub(crate) struct Announced<'a>(&'a RemapGate);

impl Drop for Announced<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Release);
    }
}

impl RemapGate {
    /// Before a producer locks the queue. Keep the guard until after the
    /// sequence bump and the unlock.
    pub(crate) fn announce(&self) -> Announced<'_> {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        Announced(self)
    }

    /// At a boundary, before any take: `None` when the queue is empty (no
    /// lock needed), otherwise the sequence number to [`note_taken`] after
    /// the take. Sequence number 0: nothing was ever queued.
    ///
    /// [`note_taken`]: Self::note_taken
    pub(crate) fn take_at(&self, seq: &AtomicU64) -> Option<u64> {
        let busy = self.in_flight.load(Ordering::SeqCst) != 0;
        let seq = seq.load(Ordering::Acquire);
        (busy || seq > self.taken.load(Ordering::Acquire)).then_some(seq)
    }

    /// After a take that locked the queue having read `seq` before it.
    /// Monotonic: a slower taker cannot move the mark back.
    pub(crate) fn note_taken(&self, seq: u64) {
        self.taken.fetch_max(seq, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// The backend's remap queue, its sequence number and the boundary's take.
    #[derive(Default)]
    struct Queue {
        items: Mutex<Vec<u64>>,
        seq: AtomicU64,
        gate: RemapGate,
    }

    impl Queue {
        /// As `title_memory_changed`: announce, lock, bump, push, unlock, withdraw.
        fn push(&self) {
            let _announced = self.gate.announce();
            let mut items = self.items.lock().unwrap();
            let seq = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
            items.push(seq);
        }

        /// `None`: skipped without locking; `gated` off: the baseline take.
        fn boundary(&self, gated: bool) -> Option<Vec<u64>> {
            if !gated {
                return Some(std::mem::take(&mut *self.items.lock().unwrap()));
            }
            let seq = self.seq.load(Ordering::Acquire);
            let Some(take_at) = self.gate.take_at(&self.seq) else {
                // Only pushes announced after the check may wait in the queue.
                assert!(self.items.lock().unwrap().iter().all(|&queued| queued > seq), "skipped a queued remap");
                return None;
            };
            let taken = std::mem::take(&mut *self.items.lock().unwrap());
            self.gate.note_taken(take_at);
            Some(taken)
        }
    }

    #[test]
    fn parses_flag() {
        assert!(parse(None), "unset is on");
        assert!(parse(Some("")), "empty is on");
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(!parse(Some("shadow")));
        assert!(parse(Some("1")));
        assert!(parse(Some(" on ")));
    }

    #[test]
    fn clean_queue_skips_boundaries_after_the_first_take() {
        let queue = Queue::default();
        // Nothing ever queued: sequence 0 is clean from the start.
        assert_eq!(queue.boundary(true), None);
        queue.push();
        assert_eq!(queue.boundary(true), Some(vec![1]));
        for _ in 2..=51 {
            assert_eq!(queue.boundary(true), None);
        }
    }

    #[test]
    fn any_remap_wakes_the_next_boundary() {
        let queue = Queue::default();
        for round in 1..=20u64 {
            queue.push();
            queue.push();
            assert_eq!(queue.boundary(true), Some(vec![2 * round - 1, 2 * round]));
            assert_eq!(queue.boundary(true), None);
        }
    }

    #[test]
    fn off_always_takes() {
        let queue = Queue::default();
        for _ in 0..51 {
            assert_eq!(queue.boundary(false), Some(vec![]));
        }
        queue.push();
        assert_eq!(queue.boundary(false), Some(vec![1]));
    }

    #[test]
    fn a_push_between_read_and_take_is_taken_and_rechecked() {
        let queue = Queue::default();
        queue.push();
        // The boundary reads 1, then a push lands before its lock.
        let seq = queue.gate.take_at(&queue.seq).expect("1 is newer than the mark");
        queue.push();
        let taken = std::mem::take(&mut *queue.items.lock().unwrap());
        queue.gate.note_taken(seq);
        assert_eq!(taken, [1, 2]);
        // Sequence 2 is newer than the mark: one more (empty) take, then clean.
        assert_eq!(queue.boundary(true), Some(vec![]));
        assert_eq!(queue.boundary(true), None);
    }

    #[test]
    fn mark_never_moves_back() {
        let gate = RemapGate::default();
        gate.note_taken(7);
        gate.note_taken(3);
        assert_eq!(gate.take_at(&AtomicU64::new(7)), None);
        assert_eq!(gate.take_at(&AtomicU64::new(8)), Some(8));
    }

    /// A producer holds the queue lock but has not bumped the sequence
    /// number yet: the boundary must not skip, but wait on the lock and
    /// take that push, as the unflagged boundary does.
    #[test]
    fn producer_holding_the_lock_before_its_bump_is_not_skipped() {
        use std::sync::mpsc::channel;
        let queue = std::sync::Arc::new(Queue::default());
        // A clean queue: the first boundary skips.
        assert_eq!(queue.boundary(true), None);
        let (locked_tx, locked_rx) = channel();
        let (go_tx, go_rx) = channel::<()>();
        let producer = {
            let queue = std::sync::Arc::clone(&queue);
            std::thread::spawn(move || {
                let _announced = queue.gate.announce();
                let mut items = queue.items.lock().unwrap();
                locked_tx.send(()).unwrap();
                // Preempted here, before the bump.
                go_rx.recv().unwrap();
                let seq = queue.seq.fetch_add(1, Ordering::AcqRel) + 1;
                items.push(seq);
            })
        };
        locked_rx.recv().unwrap();
        // The number still reads as taken; the announcement wakes the take.
        assert_eq!(queue.seq.load(Ordering::Acquire), 0);
        let take_at = queue.gate.take_at(&queue.seq);
        assert_eq!(take_at, Some(0), "skipped a producer holding the lock");
        go_tx.send(()).unwrap();
        // The take waits for the producer's unlock and holds its push.
        let taken = std::mem::take(&mut *queue.items.lock().unwrap());
        queue.gate.note_taken(take_at.unwrap());
        assert_eq!(taken, [1]);
        producer.join().unwrap();
        // Withdrawn, and 1 is newer than the mark: one more (empty) take, then clean.
        assert_eq!(queue.boundary(true), Some(vec![]));
        assert_eq!(queue.boundary(true), None);
    }

    #[test]
    fn announcement_withdraws_on_unwind() {
        let gate = std::sync::Arc::new(RemapGate::default());
        let seq = AtomicU64::new(0);
        let panicked = {
            let gate = std::sync::Arc::clone(&gate);
            std::thread::spawn(move || {
                let _announced = gate.announce();
                panic!("producer unwinds");
            }).join()
        };
        assert!(panicked.is_err());
        assert_eq!(gate.take_at(&seq), None);
    }

    #[test]
    fn concurrent_pushes_are_never_skipped() {
        let queue = std::sync::Arc::new(Queue::default());
        let pushers: Vec<_> = (0..4).map(|_| {
            let queue = std::sync::Arc::clone(&queue);
            std::thread::spawn(move || {
                for _ in 0..2_000 { queue.push(); }
            })
        }).collect();
        let mut seen = Vec::new();
        while pushers.iter().any(|p| !p.is_finished()) {
            seen.extend(queue.boundary(true).into_iter().flatten());
        }
        for pusher in pushers { pusher.join().unwrap(); }
        seen.extend(queue.boundary(true).into_iter().flatten());
        assert_eq!(queue.boundary(true), None);
        seen.sort_unstable();
        assert_eq!(seen, (1..=8_000).collect::<Vec<u64>>());
    }

    #[test]
    fn idle_sweep_wakes_on_interval_only() {
        const INTERVAL: u64 = 500;
        // Never swept: due at once.
        assert!(interval_elapsed(0, 1, INTERVAL));
        let last = 1_000;
        // 51 boundaries within one frame: not due.
        for now in last..last + 33 {
            assert!(!interval_elapsed(last, now, INTERVAL));
        }
        assert!(interval_elapsed(last, last + INTERVAL, INTERVAL));
        // A clock behind the claim (another thread claimed later) is not due.
        assert!(!interval_elapsed(last, last - 1, INTERVAL));
    }
}
