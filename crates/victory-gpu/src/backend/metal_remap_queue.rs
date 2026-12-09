//! The queues of remapped title ranges that every page mapping call fills
//! (`metal::title_memory_changed`, under the caller's xmem records lock)
//! and the submit thread empties at its submission boundaries: textures to
//! evict (`texture_remaps`) and guest wrappers to rewrap (`guest_remaps`).
//!
//! A queue is merged (sorted, touching ranges joined) amortized: after a
//! merge, the next one waits until the queue has grown to twice what the
//! merge left (never under [`FLOOR`]); emptying the queue sets the bar back
//! to [`FLOOR`]. Merging whenever a queue holds [`FLOOR`] entries sorted a
//! queue that stayed above [`FLOOR`] distinct ranges (pages a page apart,
//! while no boundary empties it) again on every push, inside the title's
//! mapping call (remap-queue-2 on main-tc 2026-12-01: null-submit free run
//! mean 52.3 -> 31.6 ms, p90 83 -> 39 ms, real frames unchanged, cull gate
//! same).
//!
//! `VICTORY_REMAP_QUEUE=verify`: each queue also keeps a shadow merged at
//! [`FLOOR`]; at each take both are merged and compared (`remap queue
//! verify` line, mismatches counted; the queue itself is what the backend
//! uses).
//!
//! The consumers merge what they take anyway, so a queue's merged ranges,
//! not its entries, are what they act on: merging is associative (touching
//! ranges joined, a texture range keeping its newest sequence), so when the
//! queue is merged does not change what is taken [inferred; `verify` checks].

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::free_run::xmem::{self, Queue};

/// The size at which the `verify` shadow is merged, and the least
/// bar of the amortized rule.
pub(crate) const FLOOR: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    On,
    Verify,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("verify") => Mode::Verify,
        _ => Mode::On,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: LazyLock<Mode> = LazyLock::new(|| {
        let mode = parse(std::env::var("VICTORY_REMAP_QUEUE").ok().as_deref());
        if mode == Mode::Verify {
            tracing::info!(floor = FLOOR, "remap queues checked against merging at the floor (VICTORY_REMAP_QUEUE=verify)");
        }
        mode
    });
    *MODE
}

/// One queue of remapped ranges, and when to merge it.
#[derive(Debug)]
pub(crate) struct RemapQueue<T> {
    items: Vec<T>,
    /// Merge once `items` holds this many (amortized rule).
    next: usize,
    /// `verify`: the same pushes, merged at [`FLOOR`].
    shadow: Option<Vec<T>>,
}

impl<T> Default for RemapQueue<T> {
    fn default() -> Self {
        Self { items: Vec::new(), next: FLOOR, shadow: None }
    }
}

impl<T> std::ops::Deref for RemapQueue<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items
    }
}

impl<T: Clone + PartialEq + std::fmt::Debug> RemapQueue<T> {
    /// Adds a range with `add` (which may grow the last entry instead),
    /// then merges with `merge` when due under `mode`.
    pub(crate) fn push(&mut self, which: Queue, mode: Mode, add: impl Fn(&mut Vec<T>), merge: fn(Vec<T>) -> Vec<T>) {
        add(&mut self.items);
        if self.items.len() >= self.next.max(FLOOR) {
            merge_now(which, &mut self.items, merge);
            self.next = (2 * self.items.len()).max(FLOOR);
        }
        if mode == Mode::Verify {
            let shadow = self.shadow.get_or_insert_with(Vec::new);
            add(shadow);
            if shadow.len() >= FLOOR {
                *shadow = merge(std::mem::take(shadow));
            }
        }
    }

    /// Everything queued, leaving the queue empty; `verify` compares the
    /// queue with its shadow, both merged.
    pub(crate) fn take(&mut self, which: Queue, merge: fn(Vec<T>) -> Vec<T>) -> Vec<T> {
        self.next = FLOOR;
        let items = std::mem::take(&mut self.items);
        if let Some(shadow) = self.shadow.take() {
            verify(which, merge(items.clone()), merge(shadow));
        }
        items
    }
}

fn merge_now<T>(which: Queue, items: &mut Vec<T>, merge: fn(Vec<T>) -> Vec<T>) {
    let timer = xmem::timer();
    let sorted = items.len();
    *items = merge(std::mem::take(items));
    xmem::merged(which, sorted, items.len(), timer);
}

static TAKES: AtomicU64 = AtomicU64::new(0);
static RANGES: AtomicU64 = AtomicU64::new(0);
static MISMATCHES: AtomicU64 = AtomicU64::new(0);
const SAY_EVERY: u64 = 4096;

fn verify<T: PartialEq + std::fmt::Debug>(which: Queue, queue: Vec<T>, shadow: Vec<T>) {
    let takes = TAKES.fetch_add(1, Ordering::Relaxed) + 1;
    RANGES.fetch_add(queue.len() as u64, Ordering::Relaxed);
    if queue != shadow {
        let n = MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 {
            let first = queue.iter().zip(&shadow).position(|(a, b)| a != b).unwrap_or(queue.len().min(shadow.len()));
            tracing::warn!(?which, queue = queue.len(), shadow = shadow.len(), first,
                at_queue = ?queue.get(first), at_shadow = ?shadow.get(first),
                "remap queue verify: merged queue differs from merging at the floor (VICTORY_REMAP_QUEUE=verify)");
        }
    }
    if takes.is_multiple_of(SAY_EVERY) {
        say();
    }
}

fn say() {
    tracing::info!(
        takes = TAKES.load(Ordering::Relaxed),
        ranges = RANGES.load(Ordering::Relaxed),
        mismatches = MISMATCHES.load(Ordering::Relaxed),
        "remap queue verify (VICTORY_REMAP_QUEUE=verify), since the start"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::metal_retire::{coalesce_remaps, coalesce_texture_remaps};

    const PAGE: u64 = 0x1000;

    fn add_page(at: u64) -> impl Fn(&mut Vec<(u64, u64)>) {
        move |q: &mut Vec<(u64, u64)>| q.push((at, PAGE))
    }

    #[test]
    fn parses_the_switch() {
        assert_eq!(parse(None), Mode::On);
        assert_eq!(parse(Some("0")), Mode::On);
        assert_eq!(parse(Some(" verify ")), Mode::Verify);
    }

    /// Pages a page apart never touch: after the first merge the queue
    /// stays over the floor. Merging at the floor would then merge on every
    /// push; the amortized rule about once per doubling.
    fn merges(mode: Mode, pushes: u64) -> (usize, RemapQueue<(u64, u64)>) {
        thread_local! { static MERGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
        fn counted(ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
            MERGES.with(|m| m.set(m.get() + 1));
            coalesce_remaps(ranges)
        }
        MERGES.with(|m| m.set(0));
        let mut queue = RemapQueue::default();
        for i in 0..pushes {
            queue.push(Queue::Guest, mode, add_page((i % 3000) * 2 * PAGE), counted);
        }
        (MERGES.with(|m| m.get()), queue)
    }

    #[test]
    fn amortized_merges_once_per_doubling_not_per_push() {
        let (amortized, mut queue) = merges(Mode::On, 6000);
        assert!(amortized <= 4, "amortized: {amortized}");
        assert_eq!(coalesce_remaps(queue.take(Queue::Guest, coalesce_remaps)).len(), 3000);
        // Emptied: the bar is back at the floor.
        assert_eq!(queue.next, FLOOR);
        assert!(queue.is_empty());
    }

    #[test]
    fn verify_keeps_a_shadow_and_finds_no_difference() {
        let before = MISMATCHES.load(Ordering::Relaxed);
        let (_, mut queue) = merges(Mode::Verify, 5000);
        assert!(queue.shadow.is_some());
        let taken = queue.take(Queue::Guest, coalesce_remaps);
        assert!(queue.shadow.is_none() && queue.is_empty());
        assert_eq!(coalesce_remaps(taken).len(), 3000);
        assert_eq!(MISMATCHES.load(Ordering::Relaxed), before);
    }

    #[test]
    fn texture_ranges_keep_the_newest_sequence_either_way() {
        let run = |mode| {
            let mut queue = RemapQueue::default();
            for i in 0..5000u64 {
                let at = (i % 2048) * 2 * PAGE;
                queue.push(Queue::Texture, mode, move |q: &mut Vec<(u64, u64, u64)>| q.push((at, PAGE, i + 1)), coalesce_texture_remaps);
            }
            coalesce_texture_remaps(queue.take(Queue::Texture, coalesce_texture_remaps))
        };
        // The shadow merges at the floor: no difference from it.
        let before = MISMATCHES.load(Ordering::Relaxed);
        let new = run(Mode::Verify);
        assert_eq!(MISMATCHES.load(Ordering::Relaxed), before);
        assert_eq!(new.len(), 2048);
        assert!(new.iter().all(|&(_, len, seq)| len == PAGE && seq > 5000 - 2048));
    }
}
