//! Staged-constant reuse inside one encoder (`VICTORY_METAL_STAGE_DEDUP`,
//! default on since the Wave 8 Series S ABBA `wave8-1b-ss-clean-pack-abba`;
//! `0`, `off` or `false` turns it off).
//!
//! The encoder state filters (`RenderPassState`, `ComputePassState`) skip a
//! `set*Buffer` only when handle and offset repeat. Every staged constant
//! takes a fresh offset in the data ring, so the filters never hit on them:
//! - every non-mesh draw pushes its 2-byte IR index type (one of three
//!   values) and rebinds `UNIFORMS_BIND_POINT`;
//! - a draw or dispatch whose top-level buffer has the same inputs as the
//!   previous one of its stage rebinds `ARGUMENT_BUFFER_BIND_POINT`.
//!
//! With the switch on, a pass stages each such constant once and hands the
//! earlier offset back. The ring range stays untouched until the command
//! buffer completes, nothing writes a staged constant after staging, and
//! the shaders only read it. A top-level buffer is reused only when its
//! bytes, descriptor tables and constant windows all equal the earlier
//! one's: staging patches tables and windows from those inputs and from the
//! submission's window snapshot, which does not change inside a pass, so the
//! reused copy holds what a fresh copy would (table addresses point at equal
//! entries). The bound bytes are the same; only the record count drops.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_STAGE_DEDUP").ok().as_deref());
        if on {
            tracing::info!("Metal staged-constant reuse on (VICTORY_METAL_STAGE_DEDUP)");
        }
        on
    })
}

fn parse(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// Which top-level buffer a reuse belongs to. Each keeps its own last entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TopKind {
    Primary = 0,
    Pixel = 1,
    Compute = 2,
}

struct LastTop<'a, E, W> {
    top: &'a [u8],
    tables: &'a [(u32, E)],
    windows: &'a W,
    offset: u64,
}

/// Reuse within one pass. Create one per pass, after the ring range it
/// stages into is fixed.
pub(crate) struct StageDedup<'a, E, W> {
    on: bool,
    index_types: [Option<u64>; 3],
    tops: [Option<LastTop<'a, E, W>>; 3],
    index_hits: u64,
    top_hits: u64,
    bytes_saved: u64,
}

impl<'a, E: PartialEq, W: PartialEq> StageDedup<'a, E, W> {
    pub(crate) fn new(on: bool) -> Self {
        Self { on, index_types: [None; 3], tops: [None, None, None], index_hits: 0, top_hits: 0, bytes_saved: 0 }
    }

    /// The offset of the 2-byte IR index type `value`; `push` stages bytes.
    pub(crate) fn index_type(&mut self, value: u16, push: impl FnOnce(&[u8]) -> Option<u64>) -> Option<u64> {
        let bytes = value.to_le_bytes();
        let Some(slot) = self.index_types.get_mut(value as usize).filter(|_| self.on) else {
            return push(&bytes);
        };
        if slot.is_some() {
            self.index_hits += 1;
            self.bytes_saved += 16;
            return *slot;
        }
        *slot = push(&bytes);
        *slot
    }

    /// The offset of a top-level buffer; `stage` stages it (bytes, tables,
    /// windows) and returns its offset. `eligible` false always stages and
    /// forgets the last entry of `kind`.
    pub(crate) fn top(
        &mut self, kind: TopKind, eligible: bool, top: &'a [u8], tables: &'a [(u32, E)], windows: &'a W,
        stage: impl FnOnce() -> Option<u64>,
    ) -> Option<u64> {
        let last = &mut self.tops[kind as usize];
        if !self.on || !eligible || top.is_empty() {
            *last = None;
            return stage();
        }
        if let Some(previous) = last.as_ref()
            && previous.top == top
            && previous.tables == tables
            && previous.windows == windows
        {
            self.top_hits += 1;
            self.bytes_saved += top.len().max(16).next_multiple_of(16) as u64;
            return Some(previous.offset);
        }
        let offset = stage();
        *last = offset.map(|offset| LastTop { top, tables, windows, offset });
        offset
    }
}

impl<E, W> Drop for StageDedup<'_, E, W> {
    fn drop(&mut self) {
        if self.index_hits | self.top_hits != 0 {
            INDEX_HITS.fetch_add(self.index_hits, Relaxed);
            TOP_HITS.fetch_add(self.top_hits, Relaxed);
            BYTES_SAVED.fetch_add(self.bytes_saved, Relaxed);
        }
    }
}

static INDEX_HITS: AtomicU64 = AtomicU64::new(0);
static TOP_HITS: AtomicU64 = AtomicU64::new(0);
static BYTES_SAVED: AtomicU64 = AtomicU64::new(0);

/// Records dedup hits and ring bytes saved from parallel draw pre-encode (`E5_PARALLEL_DRAW=On`).
#[cfg(windows)]
pub(crate) fn note_hits(index_hits: u64, top_hits: u64, bytes_saved: u64) {
    if index_hits | top_hits != 0 {
        INDEX_HITS.fetch_add(index_hits, Relaxed);
        TOP_HITS.fetch_add(top_hits, Relaxed);
        BYTES_SAVED.fetch_add(bytes_saved, Relaxed);
    }
}

/// Cumulative `(index_type_hits, top_hits, ring_bytes_saved)`.
pub(crate) fn counts() -> (u64, u64, u64) {
    (INDEX_HITS.load(Relaxed), TOP_HITS.load(Relaxed), BYTES_SAVED.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// A ring that hands out 16-byte aligned offsets and keeps the bytes.
    #[derive(Default)]
    struct Ring {
        bytes: RefCell<Vec<u8>>,
    }

    impl Ring {
        fn push(&self, bytes: &[u8]) -> Option<u64> {
            let mut ring = self.bytes.borrow_mut();
            let at = ring.len().next_multiple_of(16);
            ring.resize(at, 0);
            ring.extend_from_slice(bytes);
            ring.resize(at + bytes.len().max(16), 0);
            Some(at as u64)
        }

        fn read(&self, offset: Option<u64>, len: usize) -> Vec<u8> {
            let at = offset.expect("staged") as usize;
            self.bytes.borrow()[at..at + len].to_vec()
        }

        fn used(&self) -> usize {
            self.bytes.borrow().len()
        }
    }

    type Windows = Vec<u32>;

    #[test]
    fn switch_is_on_unless_turned_off() {
        for value in [Some("0"), Some(" 0 "), Some("off"), Some("false")] {
            assert!(!parse(value), "{value:?}");
        }
        for value in [None, Some(""), Some("1"), Some("on"), Some(" true "), Some("2")] {
            assert!(parse(value), "{value:?}");
        }
    }

    #[test]
    fn off_stages_every_constant_like_before() {
        let ring = Ring::default();
        let windows = Windows::new();
        let top = [1u8; 24];
        let mut dedup = StageDedup::<'_, u64, Windows>::new(false);
        let a = dedup.index_type(2, |b| ring.push(b));
        let b = dedup.index_type(2, |b| ring.push(b));
        assert_ne!(a, b);
        let c = dedup.top(TopKind::Primary, true, &top, &[], &windows, || ring.push(&top));
        let d = dedup.top(TopKind::Primary, true, &top, &[], &windows, || ring.push(&top));
        assert_ne!(c, d);
        // 16 + 16, then 24 bytes at 32 and at 64.
        assert_eq!(ring.used(), 88);
        assert_eq!((dedup.index_hits, dedup.top_hits), (0, 0));
    }

    #[test]
    fn index_types_are_staged_once_per_value() {
        let ring = Ring::default();
        let mut dedup = StageDedup::<'_, u64, Windows>::new(true);
        let draws = [2u16, 2, 1, 2, 0, 1, 0, 2];
        let offsets: Vec<_> = draws.iter().map(|&v| dedup.index_type(v, |b| ring.push(b))).collect();
        for (value, offset) in draws.iter().zip(&offsets) {
            // Bit-exact: each draw reads the bytes a fresh push would hold.
            assert_eq!(ring.read(*offset, 2), value.to_le_bytes());
        }
        assert_eq!(ring.used(), 3 * 16);
        assert_eq!(dedup.index_hits, 5);
        // Same value, same offset: the encoder filter now skips the rebind.
        assert_eq!(offsets[0], offsets[1]);
        assert_eq!(offsets[0], offsets[7]);
    }

    #[test]
    fn index_type_outside_the_three_values_is_always_staged() {
        let ring = Ring::default();
        let mut dedup = StageDedup::<'_, u64, Windows>::new(true);
        let a = dedup.index_type(7, |b| ring.push(b));
        let b = dedup.index_type(7, |b| ring.push(b));
        assert_ne!(a, b);
    }

    #[test]
    fn failed_push_is_not_remembered() {
        let ring = Ring::default();
        let windows = Windows::new();
        let top = [3u8; 8];
        let mut dedup = StageDedup::<'_, u64, Windows>::new(true);
        assert_eq!(dedup.index_type(1, |_| None), None);
        assert!(dedup.index_type(1, |b| ring.push(b)).is_some());
        assert_eq!(dedup.top(TopKind::Pixel, true, &top, &[], &windows, || None), None);
        assert!(dedup.top(TopKind::Pixel, true, &top, &[], &windows, || ring.push(&top)).is_some());
        assert_eq!(dedup.top_hits, 0);
    }

    #[test]
    fn hit_needs_no_budget_after_the_last_copy_spends_it() {
        let ring = Ring::default();
        let windows = Windows::new();
        let top = [4u8; 64];
        let other = [5u8; 64];
        // Room for exactly one 64-byte copy, gated inside `stage` as the
        // compute pass does.
        let budget = std::cell::Cell::new(64usize);
        let stage = || {
            if 64 > budget.get() {
                return None;
            }
            budget.set(budget.get() - 64);
            ring.push(&top)
        };
        let mut dedup = StageDedup::<'_, u64, Windows>::new(true);
        let first = dedup.top(TopKind::Compute, true, &top, &[], &windows, stage);
        assert!(first.is_some());
        assert_eq!(budget.get(), 0);
        // Identical next top: reused at no cost although the budget is spent.
        assert_eq!(dedup.top(TopKind::Compute, true, &top, &[], &windows, stage), first);
        assert_eq!((dedup.top_hits, ring.used(), budget.get()), (1, 64, 0));
        // A different top misses and finds no budget left.
        assert_eq!(dedup.top(TopKind::Compute, true, &other, &[], &windows, stage), None);
        assert_eq!(ring.used(), 64);
    }

    #[test]
    fn tops_reuse_only_on_equal_bytes_tables_and_windows() {
        let ring = Ring::default();
        let top_a = [1u8; 32];
        let top_b = [2u8; 32];
        let tables_a = [(8u32, 100u64)];
        let tables_b = [(8u32, 101u64)];
        let no_windows = Windows::new();
        let windows = vec![5u32];
        let stage = |top: &[u8]| ring.push(top);
        let mut dedup = StageDedup::<'_, u64, Windows>::new(true);

        let first = dedup.top(TopKind::Primary, true, &top_a, &tables_a, &no_windows, || stage(&top_a));
        let same = dedup.top(TopKind::Primary, true, &top_a, &tables_a, &no_windows, || stage(&top_a));
        assert_eq!(first, same);
        // Any differing input stages anew.
        let bytes = dedup.top(TopKind::Primary, true, &top_b, &tables_a, &no_windows, || stage(&top_b));
        assert_ne!(bytes, same);
        let tables = dedup.top(TopKind::Primary, true, &top_b, &tables_b, &no_windows, || stage(&top_b));
        assert_ne!(tables, bytes);
        let wins = dedup.top(TopKind::Primary, true, &top_b, &tables_b, &windows, || stage(&top_b));
        assert_ne!(wins, tables);
        // Only the last entry counts: A after B is staged again.
        let back = dedup.top(TopKind::Primary, true, &top_a, &tables_a, &no_windows, || stage(&top_a));
        assert_ne!(back, first);
        assert_eq!(dedup.top_hits, 1);
        assert_eq!(ring.read(back, 32), top_a);
    }

    #[test]
    fn kinds_are_tracked_apart_and_ineligible_draws_reset_their_kind() {
        let ring = Ring::default();
        let windows = Windows::new();
        let top = [9u8; 16];
        let mut dedup = StageDedup::<'_, u64, Windows>::new(true);
        let p = dedup.top(TopKind::Primary, true, &top, &[], &windows, || ring.push(&top));
        // Same bytes for the pixel stage: its own entry, staged once.
        let f = dedup.top(TopKind::Pixel, true, &top, &[], &windows, || ring.push(&top));
        assert_ne!(p, f);
        assert_eq!(dedup.top(TopKind::Pixel, true, &top, &[], &windows, || ring.push(&top)), f);
        assert_eq!(dedup.top(TopKind::Primary, true, &top, &[], &windows, || ring.push(&top)), p);
        // An ineligible (geometry) draw stages and forgets the primary entry.
        let g = dedup.top(TopKind::Primary, false, &top, &[], &windows, || ring.push(&top));
        assert_ne!(g, p);
        let after = dedup.top(TopKind::Primary, true, &top, &[], &windows, || ring.push(&top));
        assert_ne!(after, p);
        assert_ne!(after, g);
        // Empty tops are never remembered.
        assert_eq!(dedup.top(TopKind::Compute, true, &[], &[], &windows, || None), None);
        assert_eq!(dedup.top_hits, 2);
    }
}
