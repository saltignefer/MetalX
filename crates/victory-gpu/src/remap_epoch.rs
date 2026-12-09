//! Generations of title memory mappings ([`crate::watch`]). A change the
//! runtime reports with its range bumps that range's 4 MiB buckets; one
//! without a range bumps the unscoped generation, which every range sees.
//! The global generation counts every change, ranged or not.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const RANGE_BUCKET_SHIFT: u32 = 22; // 4 MiB buckets
const RANGE_BUCKETS: usize = 512;

pub(crate) struct Epochs {
    /// Any change, with or without a range (`note_memory_changed`).
    global: AtomicU64,
    /// Changes whose range is unknown.
    unscoped: AtomicU64,
    ranges: [AtomicU64; RANGE_BUCKETS],
    /// Whether notes are counted in `changes` / `in_flight` ([`Self::changes`]).
    counted: bool,
    /// Every finished note of any kind, bumped after the epochs it moves.
    changes: AtomicU64,
    /// Notes begun and not finished: raised before a note moves its first
    /// epoch, lowered after it bumps `changes` (also on unwind).
    in_flight: AtomicU32,
}

#[cfg(windows)]
pub(crate) static EPOCHS: Epochs = Epochs::new();

/// A note under way ([`Epochs::begin_note`]); dropping it finishes the note.
pub(crate) struct Note<'a>(Option<&'a Epochs>);

impl Drop for Note<'_> {
    fn drop(&mut self) {
        if let Some(epochs) = self.0 {
            epochs.changes.fetch_add(1, Ordering::Release);
            epochs.in_flight.fetch_sub(1, Ordering::Release);
        }
    }
}

impl Epochs {
    /// Epochs whose notes are counted ([`Self::changes`]).
    pub(crate) const fn new() -> Self {
        Self::with_counts(true)
    }

    /// Epochs nobody asks [`Self::changes`] of: notes skip the counts.
    pub(crate) const fn uncounted() -> Self {
        Self::with_counts(false)
    }

    const fn with_counts(counted: bool) -> Self {
        Self {
            global: AtomicU64::new(1),
            unscoped: AtomicU64::new(1),
            ranges: [const { AtomicU64::new(1) }; RANGE_BUCKETS],
            counted,
            changes: AtomicU64::new(0),
            in_flight: AtomicU32::new(0),
        }
    }

    /// Begins a note: counted in flight (SeqCst, before any epoch moves)
    /// until the returned guard drops, which bumps `changes` first.
    fn begin_note(&self) -> Note<'_> {
        if !self.counted {
            return Note(None);
        }
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        Note(Some(self))
    }

    /// For VM-region caches: changes anywhere, or of mappings in
    /// `[start, start + len)`.
    pub(crate) fn range_epoch(&self, start: usize, len: usize) -> u64 {
        self.mix(self.global.load(Ordering::Acquire), start, len)
    }

    /// Every change of title mappings or protections, ranged or not.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn global(&self) -> u64 {
        self.global.load(Ordering::Acquire)
    }

    /// For writes into title memory: changes of mappings that may overlap
    /// `[start, start + len)`. Ranged changes elsewhere leave it alone.
    pub(crate) fn overlap_epoch(&self, start: usize, len: usize) -> u64 {
        self.mix(self.unscoped.load(Ordering::Acquire), start, len)
    }

    fn mix(&self, base: u64, start: usize, len: usize) -> u64 {
        let mut mix = base.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for idx in buckets(start, len) {
            mix = mix.rotate_left(7) ^ self.ranges[idx].load(Ordering::Acquire);
        }
        mix.max(1)
    }

    /// Mappings covering `[at, at + len)` changed (counted in the range only).
    pub(crate) fn note_range(&self, at: usize, len: usize) {
        let _note = self.begin_note();
        self.bump_ranges(at, len);
    }

    fn bump_ranges(&self, at: usize, len: usize) {
        for idx in buckets(at, len) {
            self.ranges[idx].fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Mappings or protections changed somewhere unknown.
    pub(crate) fn note_changed(&self) {
        let _note = self.begin_note();
        self.global.fetch_add(1, Ordering::AcqRel);
        self.unscoped.fetch_add(1, Ordering::AcqRel);
    }

    /// Mappings or protections changed in `[at, at + len)`.
    pub(crate) fn note_changed_range(&self, at: usize, len: usize) {
        if len == 0 {
            return self.note_changed();
        }
        let _note = self.begin_note();
        self.bump_ranges(at, len);
        self.global.fetch_add(1, Ordering::AcqRel);
    }

    /// How many notes of any kind finished, if none is under way (`None`
    /// also for [`Self::uncounted`] epochs). Monotonic. Two equal answers
    /// mean no epoch here moved between the two reads: a note raises
    /// `in_flight` (SeqCst) before it moves an epoch and bumps the count
    /// before lowering it, so a read that sees nothing in flight (SeqCst)
    /// either precedes the note's first move or sees its count. The count
    /// is read on both sides of that check and must agree, so a note that
    /// began and finished around the check is seen too.
    pub(crate) fn changes(&self) -> Option<u64> {
        if !self.counted {
            return None;
        }
        let before = self.changes.load(Ordering::SeqCst);
        if self.in_flight.load(Ordering::SeqCst) != 0 {
            return None;
        }
        let after = self.changes.load(Ordering::SeqCst);
        (before == after).then_some(after)
    }

    /// Test hook: [`Self::note_range`] paused after its buckets moved and
    /// before it is counted; dropping the guard finishes it.
    #[cfg(test)]
    pub(crate) fn note_range_paused(&self, at: usize, len: usize) -> Note<'_> {
        let note = self.begin_note();
        self.bump_ranges(at, len);
        note
    }
}

/// The buckets `[start, start + len)` falls in, as every epoch here counts them.
pub(crate) fn buckets(start: usize, len: usize) -> impl Iterator<Item = usize> {
    let span = if len == 0 {
        0
    } else {
        let first = start >> RANGE_BUCKET_SHIFT;
        let last = start.saturating_add(len - 1) >> RANGE_BUCKET_SHIFT;
        (last - first + 1).min(RANGE_BUCKETS)
    };
    let first = start >> RANGE_BUCKET_SHIFT;
    (0..span).map(move |b| (first + b) & (RANGE_BUCKETS - 1))
}

/// Which kind of change last bumped each bucket of an [`Epochs`]: for
/// attributing a stale range to a cause (`metal_refresh_ahead`). Each tag
/// is `sequence << 8 | kind`, so the latest bump over several buckets wins.
pub(crate) struct Tags {
    sequence: AtomicU64,
    last: AtomicU64,
    buckets: [AtomicU64; RANGE_BUCKETS],
}

impl Tags {
    pub(crate) const fn new() -> Self {
        Self { sequence: AtomicU64::new(0), last: AtomicU64::new(0), buckets: [const { AtomicU64::new(0) }; RANGE_BUCKETS] }
    }

    /// `[at, at + len)` changed by a change of `kind` (below 255).
    pub(crate) fn note(&self, at: usize, len: usize, kind: u8) {
        let tag = (self.sequence.fetch_add(1, Ordering::Relaxed) + 1) << 8 | u64::from(kind);
        self.last.store(tag, Ordering::Relaxed);
        for idx in buckets(at, len) {
            self.buckets[idx].fetch_max(tag, Ordering::Relaxed);
        }
    }

    /// The kind of the latest change noted over `[at, at + len)`.
    pub(crate) fn latest(&self, at: usize, len: usize) -> Option<u8> {
        let tag = buckets(at, len).map(|idx| self.buckets[idx].load(Ordering::Relaxed)).max()?;
        (tag != 0).then_some(tag as u8)
    }

    /// The kind of the latest change noted anywhere.
    pub(crate) fn last(&self) -> Option<u8> {
        let tag = self.last.load(Ordering::Relaxed);
        (tag != 0).then_some(tag as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::{Epochs, Tags};

    #[test]
    fn tags_name_the_latest_change_over_a_range() {
        let tags = Tags::new();
        assert_eq!(tags.latest(0x2_4000_0000, 4096), None);
        assert_eq!(tags.last(), None);
        tags.note(0x2_4000_0000, 4096, 1);
        tags.note(0x2_4000_0000 + 4 * MIB, 4096, 2);
        // The first bucket only saw kind 1, the range over both sees 2.
        assert_eq!(tags.latest(0x2_4000_0000, 4096), Some(1));
        assert_eq!(tags.latest(0x2_4000_0000, 8 * MIB), Some(2));
        tags.note(0x2_4000_0000, 64, 3);
        assert_eq!(tags.latest(0x2_4000_0000, 8 * MIB), Some(3));
        assert_eq!(tags.last(), Some(3));
        // Another 4 MiB bucket that no change touched.
        assert_eq!(tags.latest(0x2_4000_0000 + 16 * MIB, 4096), None);
    }

    const MIB: usize = 1 << 20;

    #[test]
    fn an_unrelated_alloc_or_free_keeps_a_writeback_publishable() {
        let epochs = Epochs::new();
        let (texture, len) = (0x2_4000_0000, 512 << 10);
        let taken = epochs.overlap_epoch(texture, len);
        let cache = epochs.range_epoch(texture, len);
        // An allocation and a free elsewhere, as xmem reports them.
        epochs.note_changed_range(0x3_0000_0000, 64 * MIB);
        epochs.note_changed_range(0x2_4000_0000 + 8 * MIB, 64 << 10);
        assert_eq!(epochs.overlap_epoch(texture, len), taken);
        // VM-region caches still see every change.
        assert_ne!(epochs.range_epoch(texture, len), cache);
    }

    #[test]
    fn an_overlapping_or_unscoped_remap_cancels_a_writeback() {
        let epochs = Epochs::new();
        let (texture, len) = (0x2_4000_0000, 512 << 10);
        let taken = epochs.overlap_epoch(texture, len);
        epochs.note_changed_range(texture + len - 1, 2 * MIB);
        let overlapped = epochs.overlap_epoch(texture, len);
        assert_ne!(overlapped, taken);
        epochs.note_range(texture - (64 << 10), 128 << 10);
        let remapped = epochs.overlap_epoch(texture, len);
        assert_ne!(remapped, overlapped);
        // A change of unknown extent may be anywhere.
        epochs.note_changed();
        assert_ne!(epochs.overlap_epoch(texture, len), remapped);
        epochs.note_changed_range(texture, 0);
        assert_ne!(epochs.overlap_epoch(texture, len), remapped);
    }

    #[test]
    fn no_change_count_while_a_note_is_under_way() {
        let epochs = Epochs::new();
        let (at, len) = (0x2_4000_0000, 64 << 10);
        let before = epochs.changes().unwrap();
        let epoch = epochs.overlap_epoch(at, len);
        // Paused between its bucket bump and its count: the epoch moved, the
        // count did not, so no count answers.
        let paused = epochs.note_range_paused(at, len);
        assert_ne!(epochs.overlap_epoch(at, len), epoch);
        assert_eq!(epochs.changes(), None);
        // Overlapping notes: none until the last one finishes.
        let other = epochs.note_range_paused(at + 8 * MIB, len);
        drop(paused);
        assert_eq!(epochs.changes(), None);
        drop(other);
        assert_eq!(epochs.changes(), Some(before + 2));
        epochs.note_changed();
        epochs.note_changed_range(at, len);
        epochs.note_changed_range(at, 0);
        assert_eq!(epochs.changes(), Some(before + 5));
        // A note that unwinds still finishes.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _note = epochs.note_range_paused(at, len);
            panic!("unwind");
        }));
        assert!(unwound.is_err());
        assert_eq!(epochs.changes(), Some(before + 6));
        // Uncounted epochs move as ever and answer no count.
        let uncounted = Epochs::uncounted();
        let epoch = uncounted.overlap_epoch(at, len);
        uncounted.note_range(at, len);
        assert_ne!(uncounted.overlap_epoch(at, len), epoch);
        assert_eq!(uncounted.changes(), None);
    }

    #[test]
    fn huge_and_wrapping_ranges_cover_every_bucket() {
        let epochs = Epochs::new();
        let taken = epochs.overlap_epoch(0, usize::MAX);
        epochs.note_range(usize::MAX - 10, 100);
        assert_ne!(epochs.overlap_epoch(0, usize::MAX), taken);
        assert_eq!(super::buckets(0, 0).count(), 0);
        assert_eq!(super::buckets(4 * MIB - 1, 2).collect::<Vec<_>>(), [0, 1]);
    }
}
