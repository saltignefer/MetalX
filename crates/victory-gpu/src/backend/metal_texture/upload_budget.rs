use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex};

pub(super) const SLAB_BYTES: usize = 32 << 20;
pub(super) const SLAB_COUNT: usize = 8;
pub(super) const SLAB_ALIGNMENT: usize = 256;

/// A lease owns a disjoint range until it is dropped by the completion
/// worker (or before submission if staging fails). Returning and acquiring
/// ranges under the same mutex also synchronizes CPU writes across workers.
pub(super) struct SlabPool<T> {
    slabs: Vec<Arc<Slab<T>>>,
    limit: usize,
}

struct Slab<T> {
    backing: T,
    free: Mutex<Vec<Range<usize>>>,
}

impl<T> Slab<T> {
    fn reserve(self: &Arc<Self>, len: usize) -> Option<SlabSlice<T>> {
        let aligned = len.next_multiple_of(SLAB_ALIGNMENT);
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let index = free.iter().position(|range| range.len() >= aligned)?;
        let offset = free[index].start;
        free[index].start += aligned;
        if free[index].is_empty() { free.remove(index); }
        Some(SlabSlice { slab: Arc::clone(self), offset, len })
    }
}

pub(super) struct SlabSlice<T> {
    slab: Arc<Slab<T>>,
    offset: usize,
    len: usize,
}

impl<T> SlabSlice<T> {
    pub(super) fn backing(&self) -> &T { &self.slab.backing }
    pub(super) fn offset(&self) -> usize { self.offset }
    pub(super) fn len(&self) -> usize { self.len }
}

impl<T> Drop for SlabSlice<T> {
    fn drop(&mut self) {
        if self.len > SLAB_BYTES { return; }
        let mut free = self.slab.free.lock().unwrap_or_else(|e| e.into_inner());
        let start = self.offset;
        let end = start + self.len.next_multiple_of(SLAB_ALIGNMENT);
        let index = free.partition_point(|range| range.start < start);
        free.insert(index, start..end);
        if index + 1 < free.len() && free[index].end == free[index + 1].start {
            free[index].end = free.remove(index + 1).end;
        }
        if index > 0 && free[index - 1].end == free[index].start {
            free[index - 1].end = free.remove(index).end;
        }
    }
}

impl<T> SlabPool<T> {
    pub(super) const fn new(limit: usize) -> Self { Self { slabs: Vec::new(), limit } }

    /// Bytes of the slabs made so far (they live as long as the pool).
    pub(super) fn held_bytes(&self) -> u64 { (self.slabs.len() * SLAB_BYTES) as u64 }

    pub(super) fn reserve(&mut self, len: usize, create: impl FnOnce(usize) -> Option<T>) -> Option<SlabSlice<T>> {
        if len == 0 { return None; }
        if len > SLAB_BYTES {
            let slab = Arc::new(Slab { backing: create(len)?, free: Mutex::new(Vec::new()) });
            return Some(SlabSlice { slab, offset: 0, len });
        }
        for slab in &self.slabs {
            if let Some(slice) = slab.reserve(len) { return Some(slice); }
        }
        if self.slabs.len() == self.limit { return None; }
        let slab = Arc::new(Slab { backing: create(SLAB_BYTES)?, free: Mutex::new(vec![0..SLAB_BYTES]) });
        let slice = slab.reserve(len)?;
        self.slabs.push(slab);
        Some(slice)
    }
}

pub(super) fn snapshot_hash(src: &[u8], dst: &mut [u8], hash: impl FnOnce(&[u8]) -> u64) -> u64 {
    dst.copy_from_slice(src);
    hash(dst).max(1)
}

/// What a texture staging knows when it picks its hashes (`stage_texture`).
#[derive(Clone, Copy, Debug)]
pub(super) struct StageHashFacts {
    /// The guest bytes are copied into a snapshot (a deferred detile or a
    /// decoder plane refreshed on sample).
    pub(super) snapshot: bool,
    /// Only the snapshot is read: no immediate upload from the guest bytes.
    pub(super) deferred: bool,
    /// A completed write names the dirty mips: its upload publishes hash 0.
    pub(super) targeted: bool,
    /// The published hash can be compared, now or by a later staging: the
    /// texture keeps refreshing, or is eligible to (`keep_refreshing ||
    /// refresh_eligible`). Others reach `stage_texture` only when an upload
    /// is due, so their hash is never compared.
    pub(super) comparable: bool,
    /// This staging can find the published content unchanged (`!dirty`,
    /// the same finest mip, a nonzero published hash).
    pub(super) could_match: bool,
    /// The last staging of this texture found its bytes changed.
    pub(super) changed_last: bool,
}

/// Which bytes a staging hashes: the guest bytes in place, its snapshot, or
/// neither (the upload publishes hash 0, which never matches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StageHashes {
    pub(super) in_place: bool,
    pub(super) snapshot: bool,
}

/// The hashes of one staging. With `skip_dead`
/// (`VICTORY_METAL_TEX_STAGE_SKIP_DEAD_HASH=1`) a texture that is not
/// comparable is not hashed, and a snapshot that changed last time is hashed
/// once, as copied, without first hashing the guest bytes in place.
pub(super) fn stage_hashes(skip_dead: bool, f: StageHashFacts) -> StageHashes {
    if !skip_dead {
        return StageHashes { in_place: !f.deferred && !f.targeted, snapshot: f.snapshot };
    }
    let in_place = !f.deferred && !f.targeted && f.comparable
        && (!f.snapshot || (f.could_match && !f.changed_last));
    StageHashes { in_place, snapshot: f.snapshot && f.comparable }
}

/// Whether hashed bytes match the published content. Hash 0 (not hashed)
/// never matches: such a staging always uploads.
pub(super) fn stage_unchanged(dirty: bool, first_mip: u32, published_first_mip: u32, published_hash: u64, hash: u64) -> bool {
    !dirty && hash != 0 && first_mip == published_first_mip && published_hash == hash
}

pub(super) const CAPACITY: u64 = 128 << 20;

/// The guest span of each requested suffix. A streamed texture occupies only
/// the bytes of the mips being requested, even when its full layout is larger.
pub(super) fn mip_spans(layout: &victory_formats::texture::Layout) -> Box<[u64]> {
    (0..layout.desc.mips).map(|mip| layout.bytes_from(mip)).collect()
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Admission {
    Empty,
    Fits,
    Wait,
    Oversized,
}

pub(super) struct UploadBudget {
    pending: VecDeque<u64>,
    bytes: u64,
}

impl UploadBudget {
    pub(super) const fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            bytes: 0,
        }
    }

    pub(super) fn admission(&self, bytes: u64) -> Admission {
        match bytes {
            0 => Admission::Empty,
            bytes if bytes > CAPACITY => Admission::Oversized,
            bytes if bytes > CAPACITY - self.bytes => Admission::Wait,
            _ => Admission::Fits,
        }
    }

    pub(super) fn submitted(&mut self, bytes: u64) {
        if self.admission(bytes) == Admission::Empty {
            return;
        }
        assert_eq!(self.admission(bytes), Admission::Fits);
        self.pending.push_back(bytes);
        self.bytes += bytes;
    }

    pub(super) fn retire_oldest(&mut self) {
        self.bytes -= self.pending.pop_front().expect("a submitted upload batch");
    }
}

/// A worker may finish staging an older movie frame after the foreground
/// has uploaded a newer one. Compare under the upload lock before encoding.
pub(crate) fn refresh_is_current(staged_version: (u64, u64), published_version: (u64, u64), staged_mip: u32, published_mip: u32, monitored: bool) -> bool {
    staged_version == published_version && (staged_mip < published_mip || monitored && staged_mip == published_mip)
}

#[cfg(test)]
#[test]
fn stale_or_coarser_refresh_cannot_overwrite_a_new_movie_plane() {
    assert!(!refresh_is_current((4, 1), (4, 2), 0, 0, true));
    assert!(!refresh_is_current((3, 1), (4, 1), 0, 0, true));
    assert!(!refresh_is_current((4, 1), (4, 1), 2, 0, true));
    assert!(refresh_is_current((4, 1), (4, 1), 0, 0, true));
    assert!(!refresh_is_current((4, 1), (4, 1), 0, 0, false));
    assert!(refresh_is_current((4, 1), (4, 1), 0, 2, false));
}

#[cfg(test)]
mod stage_hash_tests {
    use super::*;

    /// A texture as `stage_texture` sees it: what was published, what the
    /// GPU holds, and the KiB hashed so far (`TexStageHashedKib`).
    struct Staged {
        hash: u64,
        first_mip: u32,
        gpu: Vec<u8>,
        changed_last: bool,
        hashes: u32,
        hashed_kib: u64,
    }

    impl Staged {
        fn new() -> Self {
            // A new texture publishes past its last mip, with hash 0.
            Self { hash: 0, first_mip: 1, gpu: Vec::new(), changed_last: false, hashes: 0, hashed_kib: 0 }
        }

        fn hash_bytes(&mut self, bytes: &[u8]) -> u64 {
            self.hashes += 1;
            self.hashed_kib += (bytes.len() >> 10) as u64;
            fnv(bytes).max(1)
        }

        /// One staging of mip 0, in `stage_texture`'s order; true when it uploads.
        fn stage(&mut self, skip_dead: bool, guest: &[u8], snapshot: bool, deferred: bool, comparable: bool) -> bool {
            let dirty = false;
            let facts = StageHashFacts {
                snapshot, deferred, targeted: false, comparable,
                could_match: !dirty && self.first_mip == 0 && self.hash != 0,
                changed_last: self.changed_last,
            };
            let plan = stage_hashes(skip_dead, facts);
            let direct = plan.in_place.then(|| self.hash_bytes(guest));
            if direct.is_some_and(|h| stage_unchanged(dirty, 0, self.first_mip, self.hash, h)) {
                self.changed_last = false;
                return false;
            }
            let hash = if snapshot {
                let mut copy = vec![0; guest.len()];
                let hash = if plan.snapshot {
                    self.hashes += 1;
                    self.hashed_kib += (guest.len() >> 10) as u64;
                    snapshot_hash(guest, &mut copy, fnv)
                } else {
                    copy.copy_from_slice(guest);
                    0
                };
                if stage_unchanged(dirty, 0, self.first_mip, self.hash, hash) {
                    self.changed_last = false;
                    return false;
                }
                self.gpu = copy;
                hash
            } else {
                self.gpu = guest.to_vec();
                direct.unwrap_or(0)
            };
            self.changed_last = true;
            self.hash = hash;
            self.first_mip = 0;
            true
        }
    }

    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    }

    fn all_facts() -> impl Iterator<Item = StageHashFacts> {
        (0..64u32).map(|bits| {
            let bit = |i: u32| bits & (1 << i) != 0;
            StageHashFacts {
                snapshot: bit(0), deferred: bit(1), targeted: bit(2),
                comparable: bit(3), could_match: bit(4), changed_last: bit(5),
            }
        })
    }

    #[test]
    fn switch_off_hashes_exactly_as_before() {
        for f in all_facts() {
            assert_eq!(stage_hashes(false, f), StageHashes { in_place: !f.deferred && !f.targeted, snapshot: f.snapshot }, "{f:?}");
        }
    }

    #[test]
    fn skip_never_hashes_more_and_keeps_every_comparable_hash() {
        for f in all_facts() {
            let (on, off) = (stage_hashes(true, f), stage_hashes(false, f));
            assert!((!on.in_place || off.in_place) && (!on.snapshot || off.snapshot), "{f:?}");
            if !f.comparable {
                assert_eq!(on, StageHashes { in_place: false, snapshot: false }, "{f:?}");
            } else if f.snapshot {
                // The uploaded snapshot is always hashed as copied.
                assert!(on.snapshot, "{f:?}");
            } else if !f.targeted && !f.deferred {
                assert!(on.in_place, "{f:?}");
            }
        }
    }

    #[test]
    fn zero_hash_never_matches() {
        assert!(!stage_unchanged(false, 0, 0, 0, 0));
        assert!(!stage_unchanged(false, 0, 0, 7, 0));
        assert!(!stage_unchanged(false, 0, 0, 0, 7));
        assert!(!stage_unchanged(true, 0, 0, 7, 7));
        assert!(!stage_unchanged(false, 0, 1, 7, 7));
        assert!(stage_unchanged(false, 0, 0, 7, 7));
    }

    #[test]
    fn streamed_texture_skips_the_hash_and_publishes_zero() {
        let guest = vec![0x5a; 64 << 10];
        for (snapshot, deferred) in [(false, false), (true, true)] {
            let mut t = Staged::new();
            assert!(t.stage(true, &guest, snapshot, deferred, false));
            assert_eq!((t.hash, t.hashes, t.hashed_kib), (0, 0, 0));
            assert_eq!(t.gpu, guest, "the same bytes reach the GPU");
            // The baseline hashed the same upload.
            let mut base = Staged::new();
            assert!(base.stage(false, &guest, snapshot, deferred, false));
            assert_eq!((base.hashes, base.hashed_kib), (1, 64));
            assert_eq!(base.gpu, t.gpu);
        }
    }

    #[test]
    fn refreshing_later_misses_the_zero_hash_and_uploads() {
        let mut t = Staged::new();
        assert!(t.stage(true, &[1; 4096], false, false, false));
        assert_eq!(t.hash, 0);
        // The title rewrites the memory, then the texture starts refreshing.
        let changed = vec![2; 4096];
        assert!(t.stage(true, &changed, false, false, true), "hash 0 never vouches for the old upload");
        assert_eq!(t.gpu, changed);
        assert_ne!(t.hash, 0);
        // Even unchanged memory uploads once after a zero hash, then compares.
        let mut same = Staged::new();
        assert!(same.stage(true, &[3; 4096], false, false, false));
        assert!(same.stage(true, &[3; 4096], false, false, true));
        assert!(!same.stage(true, &[3; 4096], false, false, true));
        assert!(same.stage(true, &[4; 4096], false, false, true));
        assert_eq!(same.gpu, vec![4; 4096]);
    }

    #[test]
    fn comparable_texture_still_detects_unchanged_and_changed_bytes() {
        for skip_dead in [false, true] {
            for (snapshot, deferred) in [(false, false), (true, false), (true, true)] {
                let mut t = Staged::new();
                assert!(t.stage(skip_dead, &[7; 2048], snapshot, deferred, true));
                assert!(!t.stage(skip_dead, &[7; 2048], snapshot, deferred, true), "{skip_dead} {snapshot} {deferred}");
                assert!(!t.stage(skip_dead, &[7; 2048], snapshot, deferred, true));
                assert!(t.stage(skip_dead, &[8; 2048], snapshot, deferred, true));
                assert_eq!(t.gpu, vec![8; 2048]);
                assert!(!t.stage(skip_dead, &[8; 2048], snapshot, deferred, true));
            }
        }
    }

    #[test]
    fn refresh_on_sample_hashes_a_changing_plane_once() {
        let frames: Vec<Vec<u8>> = (0..8u8).map(|i| vec![i; 8 << 10]).collect();
        let play = |skip_dead| {
            let mut t = Staged::new();
            for frame in &frames {
                assert!(t.stage(skip_dead, frame, true, false, true));
                assert_eq!(&t.gpu, frame);
            }
            (t.hashes, t.hashed_kib)
        };
        // Before: an in-place check, then the snapshot, every changed frame.
        assert_eq!(play(false), (16, 16 * 8));
        // Skip: one hash per frame, and the KiB counted once per hash.
        assert_eq!(play(true), (8, 8 * 8));

        // Paused, then resumed: one snapshot hash finds the pause, then
        // in-place checks avoid the copy; the frame that resumes hashes twice.
        let mut t = Staged::new();
        assert!(t.stage(true, &frames[0], true, false, true));
        assert!(t.stage(true, &frames[1], true, false, true));
        let before = t.hashes;
        assert!(!t.stage(true, &frames[1], true, false, true));
        assert_eq!(t.hashes - before, 1);
        assert!(!t.stage(true, &frames[1], true, false, true));
        assert_eq!(t.hashes - before, 2);
        assert!(t.stage(true, &frames[2], true, false, true));
        assert_eq!(t.hashes - before, 4);
        assert_eq!(t.gpu, frames[2]);
        assert_eq!(t.hashed_kib, u64::from(t.hashes) * 8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_ranges_are_aligned_and_recycled_only_after_completion() {
        let mut pool = SlabPool::new(SLAB_COUNT);
        let first = pool.reserve(257, Some).unwrap();
        let second = pool.reserve(1, |_| panic!("already wrapped")).unwrap();
        assert_eq!(first.offset(), 0);
        assert_eq!(second.offset(), 512);
        let remaining = pool.reserve(SLAB_BYTES - 768, |_| panic!("already wrapped")).unwrap();
        assert_eq!(remaining.offset(), 768);
        let mut in_flight = Vec::new();
        for _ in 1..SLAB_COUNT { in_flight.push(pool.reserve(SLAB_BYTES, Some).unwrap()); }
        assert!(pool.reserve(1, |_| panic!("pool limit")).is_none());
        // The completion worker releases the first lease after the fence.
        drop(first);
        let reused = pool.reserve(512, |_| panic!("already wrapped")).unwrap();
        assert_eq!(reused.offset(), 0);
        assert_eq!(*reused.backing(), SLAB_BYTES);
        drop(reused);
        drop(second);
        drop(remaining);
        assert_eq!(pool.reserve(SLAB_BYTES, |_| panic!("coalesced slab")).unwrap().offset(), 0);
    }

    #[test]
    fn oversized_staging_is_standalone() {
        let mut pool = SlabPool::new(SLAB_COUNT);
        let bytes = SLAB_BYTES + 1;
        let oversized = pool.reserve(bytes, Some).unwrap();
        assert_eq!(*oversized.backing(), bytes);
        assert_eq!(oversized.len(), bytes);
        assert!(pool.slabs.is_empty());
        assert_eq!(pool.held_bytes(), 0, "the census counts slabs, not oversized buffers");
        assert_eq!(*pool.reserve(1, Some).unwrap().backing(), SLAB_BYTES);
        assert_eq!(pool.held_bytes(), SLAB_BYTES as u64, "a slab stays after its lease");
    }

    #[test]
    fn snapshot_hash_matches_original_bytes_and_hash() {
        #[cfg(windows)]
        let hash = xxhash_rust::xxh3::xxh3_64;
        #[cfg(not(windows))]
        let hash = |bytes: &[u8]| u64::from_le_bytes(blake3::hash(bytes).as_bytes()[..8].try_into().unwrap());
        for len in [1, 31, 256, 4096, 65537] {
            let source: Vec<_> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
            let mut snapshot = vec![0; len];
            let old_hash = hash(&source).max(1);
            assert_eq!(snapshot_hash(&source, &mut snapshot, |bytes| {
                assert_eq!(bytes, source);
                hash(bytes)
            }), old_hash);
            assert_eq!(source, snapshot);
        }
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 128, height: 128, depth: 1,
            mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_4KB_S,
        }).unwrap();
        let tiled: Vec<_> = (0..layout.size).map(|i| (i % 251) as u8).collect();
        let mut snapshot = vec![0; tiled.len()];
        let mut old = vec![0; 128 * 128 * 4];
        let mut new = vec![0; old.len()];
        assert_eq!(snapshot_hash(&tiled, &mut snapshot, hash), hash(&tiled).max(1));
        layout.detile(&tiled, 0, 0, &mut old, 128 * 4, 128 * 128 * 4).unwrap();
        layout.detile(&snapshot, 0, 0, &mut new, 128 * 4, 128 * 128 * 4).unwrap();
        assert_eq!(old, new);
    }

    #[test]
    fn streamed_tail_refresh_does_not_cover_its_neighbor() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 512,
            depth: 1,
            mips: 8,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        }).unwrap();
        let spans = mip_spans(&layout);
        let at = 0x10000;
        let neighbor = at + 0x2000;
        assert_eq!(at + spans[3], neighbor);
        assert!(at + spans[1] > neighbor, "finer mips really extend into the neighbor");
        assert!(at + spans[5] <= neighbor);
    }

    #[test]
    fn resident_refresh_can_submit_after_new_uploads_fill_the_staging_budget() {
        let mut budget = UploadBudget::new();
        budget.submitted(CAPACITY);
        let refresh = 8 << 20;
        assert_eq!(budget.admission(refresh), Admission::Wait);
        budget.retire_oldest();
        assert_eq!(budget.admission(refresh), Admission::Fits);
        budget.submitted(refresh);
        assert_eq!(budget.admission(CAPACITY - refresh), Admission::Fits);
    }

    #[test]
    fn accounts_for_all_in_flight_staging_bytes() {
        let mut budget = UploadBudget::new();
        budget.submitted(48 << 20);
        budget.submitted(80 << 20);
        assert_eq!(budget.admission(1), Admission::Wait);
        budget.retire_oldest();
        assert_eq!(budget.admission(48 << 20), Admission::Fits);
        assert_eq!(budget.admission((48 << 20) + 1), Admission::Wait);
        budget.retire_oldest();
        assert_eq!(budget.admission(CAPACITY), Admission::Fits);
    }

    #[test]
    fn overflow_waits_for_only_as_many_oldest_batches_as_needed() {
        let mut budget = UploadBudget::new();
        budget.submitted(16 << 20);
        budget.submitted(64 << 20);
        budget.submitted(48 << 20);
        assert_eq!(budget.admission(64 << 20), Admission::Wait);
        budget.retire_oldest();
        assert_eq!(budget.admission(64 << 20), Admission::Wait);
        budget.retire_oldest();
        assert_eq!(budget.admission(64 << 20), Admission::Fits);
        assert_eq!(budget.admission(81 << 20), Admission::Wait);
    }

    #[test]
    fn oversized_upload_cannot_enter_async_budget_even_when_empty() {
        let budget = UploadBudget::new();
        assert_eq!(budget.admission(CAPACITY + 1), Admission::Oversized);
        assert_eq!(budget.admission(u64::MAX), Admission::Oversized);
    }

    #[test]
    fn empty_batch_consumes_no_space_or_retirement_slot() {
        let mut budget = UploadBudget::new();
        budget.submitted(0);
        budget.submitted(CAPACITY);
        assert_eq!(budget.admission(0), Admission::Empty);
        budget.submitted(0);
        budget.retire_oldest();
        assert_eq!(budget.admission(CAPACITY), Admission::Fits);
    }
}
