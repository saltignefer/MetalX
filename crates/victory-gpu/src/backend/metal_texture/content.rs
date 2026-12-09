//! Validity and ownership of the subresources visible through sampled Metal views.

use std::ops::Range;
use victory_formats::texture::{Dimension, Layout};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TexelBox {
    pub origin: [u64; 3],
    pub end: [u64; 3],
}

impl TexelBox {
    pub fn new(origin: [u64; 3], size: [u64; 3]) -> Self {
        Self {
            origin,
            end: std::array::from_fn(|i| origin[i] + size[i]),
        }
    }

    pub fn size(self) -> [u64; 3] {
        std::array::from_fn(|i| self.end[i] - self.origin[i])
    }

    pub fn cover_blocks(mut self, block: [u32; 2], extent: [u64; 3]) -> Self {
        for (i, b) in block.into_iter().enumerate() {
            let b = u64::from(b.max(1));
            self.origin[i] = self.origin[i] / b * b;
            self.end[i] = self.end[i].next_multiple_of(b).min(extent[i]);
        }
        self
    }

    /// Disjoint slabs outside a GPU write. The remaining core after the third cut is the overlap.
    fn subtract(mut self, cut: Self, out: &mut Vec<Self>) {
        if (0..3).any(|i| self.end[i] <= cut.origin[i] || cut.end[i] <= self.origin[i]) {
            out.push(self);
            return;
        }
        for i in 0..3 {
            if self.origin[i] < cut.origin[i] {
                let mut slab = self;
                slab.end[i] = cut.origin[i];
                out.push(slab);
                self.origin[i] = cut.origin[i];
            }
            if cut.end[i] < self.end[i] {
                let mut slab = self;
                slab.origin[i] = cut.end[i];
                out.push(slab);
                self.end[i] = cut.end[i];
            }
        }
    }
}

#[derive(Clone, Default)]
struct Subresource {
    initialized: bool,
    /// Initialized, but kept across a title remap and not yet found to hold
    /// what the new mapping shows (`VICTORY_METAL_REMAP_KEEP`): no view
    /// shows it until a check confirms its hash or an upload replaces it.
    unverified: bool,
    dirty: bool,
    last_upload: u64,
    // None until the first GPU write. An empty list means the GPU owns the whole subresource.
    cpu_regions: Option<Vec<TexelBox>>,
}

#[derive(Clone, Default)]
pub(super) struct Validity {
    mip_ranges: Vec<Range<u64>>,
    slice_bytes: u64,
    volume: bool,
    subs: Vec<Subresource>,
    pub generation: u64,
}

impl Validity {
    pub fn new(layout: &Layout, slices: u32) -> Self {
        let mip_ranges = layout
            .mips
            .iter()
            .map(|m| {
                // Tail mips share one swizzled block, including its pipe XOR.
                let bytes = if m.tail.is_some() {
                    layout.alignment
                } else {
                    u64::from(m.pitch)
                        * u64::from(m.rows)
                        * u64::from(layout.desc.element_bytes)
                        * u64::from(layout.block[2])
                        * u64::from(layout.desc.samples)
                };
                m.offset..(m.offset + bytes).min(layout.slice_size)
            })
            .collect();
        Self {
            mip_ranges,
            slice_bytes: layout.slice_size,
            volume: layout.desc.dimension == Dimension::Tex3d,
            subs: (0..layout.mips.len() * slices as usize)
                .map(|_| Subresource::default())
                .collect(),
            generation: 0,
        }
    }

    fn index(&self, mip: u32, slice: u32) -> usize {
        self.mip_ranges.len() * slice as usize + mip as usize
    }

    /// Subresources, and the index of `(mip, slice)` among them.
    pub fn subresources(&self) -> usize {
        self.subs.len()
    }

    pub fn sub_index(&self, mip: u32, slice: u32) -> usize {
        self.index(mip, slice)
    }

    /// The title bytes `(mip, slice)` is filled from, from the start of the
    /// texture's memory. `None` for a volume (its depth slabs share one
    /// subresource) or a subresource it does not have.
    pub fn sub_range(&self, mip: u32, slice: u32) -> Option<Range<u64>> {
        if self.volume || self.index(mip, slice) >= self.subs.len() {
            return None;
        }
        let range = self.mip_ranges.get(mip as usize)?;
        let base = u64::from(slice) * self.slice_bytes;
        Some(base + range.start..base + range.end)
    }

    /// The title bytes the `planned` `(mip, slice)` pairs are filled from,
    /// sorted and merged, when no byte of them is also another subresource's
    /// (a mip tail shared with a mip left out). `None` otherwise, and for a
    /// volume. A copy of these bands alone reads nothing a concurrent title
    /// write into an unplanned subresource may be filling (W12-109).
    pub fn isolated_bands(&self, planned: &[(u32, u32)]) -> Option<Vec<Range<u64>>> {
        let mips = self.mip_ranges.len() as u32;
        if self.volume || mips == 0 {
            return None;
        }
        let mut bands = planned.iter().map(|&(mip, slice)| self.sub_range(mip, slice)).collect::<Option<Vec<_>>>()?;
        let slices = self.subs.len() as u32 / mips;
        for slice in 0..slices {
            for mip in (0..mips).filter(|&mip| !planned.contains(&(mip, slice))) {
                let other = self.sub_range(mip, slice)?;
                if bands.iter().any(|band| band.start < other.end && other.start < band.end) {
                    return None;
                }
            }
        }
        bands.sort_by_key(|band| band.start);
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(bands.len());
        for band in bands {
            match merged.last_mut() {
                Some(last) if band.start <= last.end => last.end = last.end.max(band.end),
                _ => merged.push(band),
            }
        }
        Some(merged)
    }

    /// Whether `(mip, slice)` waits for an upload because it is dirty.
    pub fn sub_dirty(&self, mip: u32, slice: u32) -> bool {
        self.subs[self.index(mip, slice)].dirty
    }

    /// `(mip, slice)` was found to hold the bytes its memory shows: it is
    /// clean again, its last upload unchanged (`VICTORY_METAL_REMAP_KEEP`).
    /// True when views may show it again (it was hidden as unverified): the
    /// caller moves the heap epoch, so slots left null for it are made again.
    pub fn verified(&mut self, mip: u32, slice: u32) -> bool {
        let index = self.index(mip, slice);
        let sub = &mut self.subs[index];
        if sub.initialized && sub.cpu_regions.is_none() {
            sub.dirty = false;
            return std::mem::take(&mut sub.unverified);
        }
        false
    }

    /// `(mip, slice)` holds the previous mapping's pixels, not yet checked
    /// ([`Self::kept_on_remap`]): no view shows it and no copy reads it.
    #[cfg(test)]
    pub fn unverified(&self, mip: u32, slice: u32) -> bool {
        (mip as usize) < self.mip_ranges.len()
            && self.subs.get(self.index(mip, slice)).is_some_and(|sub| sub.unverified)
    }

    /// Whether a GPU copy may read `(mip, slice)`: it holds what its memory
    /// showed when last uploaded, or the GPU wrote all of it. Not while it
    /// is unverified (a kept remap's previous pixels) or uninitialized:
    /// [`Self::withdrawn`] and [`Self::failed`] leave the old pixels in the
    /// texture, and a copy of them would show them elsewhere.
    pub fn copy_readable(&self, mip: u32, slice: u32) -> bool {
        (mip as usize) < self.mip_ranges.len()
            && self.subs.get(self.index(mip, slice)).is_some_and(|sub| {
                !sub.unverified && (sub.initialized || sub.cpu_regions.as_ref().is_some_and(Vec::is_empty))
            })
    }

    /// A GPU copy into `(mip, slice)` ([`Self::gpu_write`]) whose source was
    /// found [`Self::copy_readable`] or not: a copy left out writes nothing,
    /// so the destination stays the CPU's and later title writes upload.
    pub fn copied_into(&mut self, source_readable: bool, mip: u32, slice: u32, extent: [u64; 3], written: TexelBox) -> bool {
        source_readable && self.gpu_write(mip, slice, extent, written)
    }

    /// A title remap kept the texture over `bytes` (`VICTORY_METAL_REMAP_KEEP`):
    /// every subresource at `mip >= first_mip` there is written, as a title
    /// write marks it, and an initialized one is hidden from views
    /// ([`Self::filled_from`]) until [`Self::verified`] or [`Self::uploaded`]:
    /// it holds the previous mapping's pixels.
    pub fn kept_on_remap(&mut self, bytes: Range<u64>, first_mip: u32) -> bool {
        let changed = self.written_from(bytes, first_mip);
        let mips = self.mip_ranges.len();
        for (index, sub) in self.subs.iter_mut().enumerate() {
            if index % mips >= first_mip as usize && sub.dirty && sub.initialized && sub.cpu_regions.is_none() {
                sub.unverified = true;
            }
        }
        changed
    }

    /// `(mip, slice)` holds bytes its memory may no longer show and cannot
    /// be checked now: views stop showing it until it is uploaded again.
    pub fn withdrawn(&mut self, mip: u32, slice: u32) {
        let index = self.index(mip, slice);
        let sub = &mut self.subs[index];
        if sub.cpu_regions.is_none() {
            sub.initialized = false;
            sub.unverified = false;
            sub.dirty = true;
        }
    }

    #[cfg(test)]
    pub fn written(&mut self, bytes: Range<u64>) -> bool {
        self.written_from(bytes, 0)
    }

    /// Mark subresources at `mip >= first_mip` overlapped by `bytes` dirty.
    /// Writes landing only in unallocated levels `< first_mip` do not set dirty.
    pub fn written_from(&mut self, bytes: Range<u64>, first_mip: u32) -> bool {
        if bytes.is_empty() || self.slice_bytes == 0 {
            return false;
        }
        let mut changed = false;
        let mips = self.mip_ranges.len();
        let first_mip = first_mip as usize;
        for slab in bytes.start / self.slice_bytes..=(bytes.end - 1) / self.slice_bytes {
            let base = slab * self.slice_bytes;
            let slice = if self.volume { 0 } else { slab as usize };
            if slice.saturating_mul(mips) >= self.subs.len() {
                break;
            }
            for (mip, range) in self.mip_ranges.iter().enumerate().skip(first_mip) {
                if base + range.start < bytes.end && bytes.start < base + range.end {
                    let sub = &mut self.subs[slice * mips + mip];
                    if sub.cpu_regions.as_ref().is_none_or(|r| !r.is_empty()) {
                        changed = true;
                        sub.dirty = true;
                    }
                }
            }
        }
        if changed {
            self.generation += 1;
        }
        changed
    }

    pub fn needs_upload(&self, mip: u32, slice: u32, poll: bool) -> bool {
        let sub = &self.subs[self.index(mip, slice)];
        (poll || sub.dirty || !sub.initialized)
            && sub.cpu_regions.as_ref().is_none_or(|r| !r.is_empty())
    }

    pub fn any_upload(&self, first_mip: u32, mips: u32, slices: u32, poll: bool) -> bool {
        (0..slices).any(|slice| (first_mip..mips).any(|mip| self.needs_upload(mip, slice, poll)))
    }

    pub fn cpu_regions(&self, mip: u32, slice: u32) -> Option<&[TexelBox]> {
        self.subs[self.index(mip, slice)].cpu_regions.as_deref()
    }

    pub fn has_gpu_writes(&self) -> bool {
        self.subs.iter().any(|s| s.cpu_regions.is_some())
    }

    pub fn complete(&self) -> bool {
        self.subs.iter().all(|s| s.initialized && !s.unverified)
    }

    #[cfg(test)]
    pub fn dirty(&self) -> bool {
        self.dirty_from(0)
    }

    /// Whether any allocated subresource (`mip >= first_mip`) is dirty.
    pub fn dirty_from(&self, first_mip: u32) -> bool {
        let mips = self.mip_ranges.len();
        if mips == 0 {
            return false;
        }
        let start = (first_mip as usize).min(mips);
        self.subs
            .chunks_exact(mips)
            .any(|slice| slice[start..].iter().any(|s| s.dirty))
    }

    /// Clean initialized or GPU-written `(slice, guest_mip)` pairs in
    /// `from_mip..mips` that must be copied on GPU when regrowing a trimmed
    /// texture. Dirty subresources are excluded because `stage_texture`
    /// re-uploads them in the same blit encoder.
    pub fn regrow_copies(&self, from_mip: u32, slices: u32) -> Vec<(u32, u32)> {
        let mips = self.mip_ranges.len() as u32;
        let mut copies = Vec::new();
        for slice in 0..slices {
            for mip in from_mip..mips {
                let sub = &self.subs[self.index(mip, slice)];
                if !sub.dirty && (sub.initialized || sub.cpu_regions.is_some()) {
                    copies.push((slice, mip));
                }
            }
        }
        copies
    }

    /// What a GPU copy of the texture holds, `self` read before the copy
    /// was committed and `now` after it ran. A subresource is initialized
    /// in the copy only if it is in both, and clean only if nothing reached
    /// it since `self`: no title write, failure, remap, and no upload (one
    /// published after `self` may run after the copy).
    pub fn copied_since(mut self, now: &Self) -> Self {
        debug_assert_eq!(self.subs.len(), now.subs.len());
        for (sub, now) in self.subs.iter_mut().zip(&now.subs) {
            sub.initialized &= now.initialized;
            sub.unverified |= now.unverified;
            sub.dirty |= now.dirty || now.last_upload != sub.last_upload;
        }
        self.generation = self.generation.max(now.generation);
        self
    }

    /// Clones validity for a finer replacement,
    /// clearing `initialized` on dirty tail subresources skipped by [`Self::regrow_copies`].
    pub fn clone_for_regrow(&self, from_mip: u32, slices: u32) -> (Self, Vec<(u32, u32)>) {
        let copies = self.regrow_copies(from_mip, slices);
        let mut next = self.clone();
        let mips = next.mip_ranges.len() as u32;
        for slice in 0..slices {
            for mip in from_mip..mips {
                let index = next.index(mip, slice);
                let sub = &mut next.subs[index];
                if sub.dirty {
                    sub.initialized = false;
                }
            }
        }
        (next, copies)
    }

    pub fn uploaded(&mut self, mip: u32, slice: u32, version: u64) {
        let index = self.index(mip, slice);
        let sub = &mut self.subs[index];
        sub.initialized = true;
        sub.unverified = false;
        sub.dirty = false;
        sub.last_upload = version;
    }

    pub fn failed(&mut self, mip: u32, slice: u32, version: u64) -> bool {
        let index = self.index(mip, slice);
        let sub = &mut self.subs[index];
        if sub.last_upload != version || sub.cpu_regions.as_ref().is_some_and(Vec::is_empty) {
            return false;
        }
        sub.initialized = false;
        sub.dirty = true;
        self.generation += 1;
        true
    }

    /// Marks a subresource whose GPU regrow tail copy failed uninitialized and
    /// dirty unless a newer upload (`last_upload > version`) superseded it.
    pub fn regrow_failed(&mut self, mip: u32, slice: u32, version: u64) -> bool {
        let index = self.index(mip, slice);
        let sub = &mut self.subs[index];
        if sub.last_upload > version || sub.cpu_regions.as_ref().is_some_and(Vec::is_empty) {
            return false;
        }
        sub.initialized = false;
        sub.dirty = true;
        self.generation += 1;
        true
    }

    pub fn gpu_write(&mut self, mip: u32, slice: u32, extent: [u64; 3], written: TexelBox) -> bool {
        let index = self.index(mip, slice);
        let sub = &mut self.subs[index];
        let whole = TexelBox::new([0; 3], extent);
        let before = sub
            .cpu_regions
            .as_deref()
            .unwrap_or(std::slice::from_ref(&whole));
        if before.is_empty() {
            return false;
        }
        let mut remaining = Vec::new();
        for rect in before {
            rect.subtract(written, &mut remaining);
        }
        if before == remaining {
            return false;
        }
        if remaining.is_empty() {
            // The GPU wrote all of it: no pixel of the previous mapping is left.
            sub.dirty = false;
            sub.unverified = false;
        }
        sub.cpu_regions = Some(remaining);
        self.generation += 1;
        true
    }

    /// A minimum-LOD clamp can expose only a contiguous suffix valid across every requested slice.
    pub fn filled_from(&self, levels: (u32, u32), slices: (u32, u32)) -> u32 {
        let end = levels.0 + levels.1;
        (levels.0..end)
            .rev()
            .find(|&mip| {
                (slices.0..slices.0 + slices.1)
                    .any(|slice| {
                        let sub = &self.subs[self.index(mip, slice)];
                        !sub.initialized || sub.unverified
                    })
            })
            .map_or(levels.0, |mip| mip + 1)
    }
}

/// The texture copies of one submission whose source level was not
/// [`Validity::copy_readable`] when `prepare_texture_writes` reached them, by
/// op index. The encoder leaves out exactly these: a later op of the same
/// submission may make the level readable, but the copy runs before it.
/// Made anew for each submission, so a replayed list is decided again.
#[derive(Debug, Default)]
pub(super) struct UnreadyCopies(Vec<usize>);

impl UnreadyCopies {
    /// Op `index` (ascending across calls) copies from a level that is `readable` or not; returns `readable`.
    pub fn decide(&mut self, index: usize, readable: bool) -> bool {
        debug_assert!(self.0.last().is_none_or(|&last| last < index));
        if !readable { self.0.push(index); }
        readable
    }

    /// Whether the encoder issues op `index`'s copy.
    pub fn encodes(&self, index: usize) -> bool {
        self.0.binary_search(&index).is_err()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Swizzle};

    fn bc7(slices: u32) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: slices,
            mips: 5,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap()
    }

    #[test]
    fn a_copy_read_before_its_commit_leaves_every_level_reached_since_to_stage() {
        let mut old = Validity::new(&bc7(1), 1);
        for mip in 2..5 { old.uploaded(mip, 0, 1); }
        // Read before the copy is committed; then an upload of mips 0..3,
        // committed behind the copy, publishes, and a title write lands.
        let before = old.clone();
        for mip in 0..3 { old.uploaded(mip, 0, 2); }
        let start = old.sub_range(0, 0).unwrap().start;
        assert!(old.written(start..start + 16));
        let copied = before.copied_since(&old);
        assert_eq!(copied.filled_from((0, 5), (0, 1)), 2, "no view shows mips 0 and 1");
        for mip in 0..3 { assert!(copied.needs_upload(mip, 0, false), "mip {mip} stages again"); }
        for mip in 3..5 { assert!(!copied.needs_upload(mip, 0, false), "mip {mip} untouched: copied"); }
        assert!(copied.dirty_from(0) && !copied.complete());
        assert_eq!(copied.generation, old.generation);
        // An upload the read showed failed since: its level is a hole again.
        let before = old.clone();
        assert!(old.failed(4, 0, 1));
        assert_eq!(before.copied_since(&old).filled_from((0, 5), (0, 1)), 5);
    }

    #[test]
    fn a_remap_check_cleans_only_what_it_verified() {
        let layout = bc7(2);
        let mut valid = Validity::new(&layout, 2);
        assert_eq!(valid.subresources(), 10);
        assert_eq!(valid.sub_index(3, 1), 8);
        let range = valid.sub_range(2, 1).unwrap();
        assert_eq!(range.start, layout.slice_size + valid.mip_ranges[2].start);
        assert!(range.end <= 2 * layout.slice_size);
        assert_eq!(valid.sub_range(0, 2), None, "no third slice");
        valid.verified(1, 0);
        assert!(!valid.sub_dirty(1, 0) && valid.needs_upload(1, 0, false), "never uploaded stays to upload");
        for slice in 0..2 {
            for mip in 0..5 { valid.uploaded(mip, slice, 1); }
        }
        let generation = valid.generation;
        assert!(valid.written_from(0..2 * layout.slice_size, 0));
        assert!(valid.generation > generation);
        assert!(valid.sub_dirty(2, 1) && valid.sub_dirty(0, 0));
        valid.verified(2, 1);
        assert!(!valid.sub_dirty(2, 1) && !valid.needs_upload(2, 1, false));
        assert!(valid.dirty(), "the rest still upload");
        // Unreadable at the check: no longer shown, uploaded once readable.
        valid.withdrawn(0, 1);
        assert_eq!(valid.filled_from((0, 5), (1, 1)), 1);
        assert!(valid.needs_upload(0, 1, false));
        valid.uploaded(0, 1, 2);
        assert_eq!(valid.filled_from((0, 5), (1, 1)), 0);
        // A GPU-written subresource is never cleaned by a check.
        assert!(valid.gpu_write(4, 0, [16, 16, 1], TexelBox::new([0; 3], [4, 4, 1])));
        assert!(valid.written_from(0..layout.slice_size, 0));
        valid.verified(4, 0);
        assert!(valid.sub_dirty(4, 0));
        let mut volume = Validity::new(&bc7(1), 1);
        volume.volume = true;
        assert_eq!(volume.sub_range(0, 0), None);
    }

    #[test]
    fn a_kept_remap_hides_old_levels_until_a_hash_match_or_an_upload() {
        let layout = bc7(2);
        let uploaded_all = || {
            let mut valid = Validity::new(&layout, 2);
            for slice in 0..2 {
                for mip in 0..5 { valid.uploaded(mip, slice, 1); }
            }
            valid
        };
        let mut valid = uploaded_all();
        assert_eq!(valid.filled_from((0, 5), (0, 2)), 0);
        assert!(valid.complete());
        assert!(valid.kept_on_remap(0..2 * layout.slice_size, 0));
        // The check is deferred (title mapping busy): nothing of the old
        // mapping is shown, every level waits for its check or upload.
        assert_eq!(valid.filled_from((0, 5), (0, 2)), 5, "no level shown");
        assert_eq!(valid.filled_from((2, 3), (1, 1)), 5);
        assert!(!valid.complete());
        assert!(valid.needs_upload(0, 0, false) && valid.sub_dirty(4, 1));
        // A hash mismatch changes nothing: still hidden, still dirty.
        assert_eq!(valid.filled_from((0, 5), (0, 1)), 5);
        // A hash match shows exactly that level again.
        valid.verified(4, 0);
        assert_eq!(valid.filled_from((0, 5), (0, 1)), 4);
        assert_eq!(valid.filled_from((0, 5), (1, 1)), 5, "slice 1 still unchecked");
        assert!(!valid.needs_upload(4, 0, false));
        // An upload published over a mismatched level shows it too.
        valid.uploaded(3, 0, 2);
        assert_eq!(valid.filled_from((0, 5), (0, 1)), 3);
        // Withdrawn (unreadable at the check): uninitialized, never shown
        // until it is uploaded.
        valid.withdrawn(2, 0);
        valid.verified(2, 0);
        assert_eq!(valid.filled_from((0, 5), (0, 1)), 3);
        for mip in 0..3 { valid.uploaded(mip, 0, 3); }
        for mip in 0..5 { valid.verified(mip, 1); }
        assert_eq!(valid.filled_from((0, 5), (0, 2)), 0);
        assert!(valid.complete());
        // Levels below the allocated first mip are left alone.
        let mut trimmed = uploaded_all();
        trimmed.kept_on_remap(0..2 * layout.slice_size, 2);
        assert_eq!(trimmed.filled_from((0, 2), (0, 2)), 0);
        assert_eq!(trimmed.filled_from((2, 3), (0, 2)), 5);
    }

    #[test]
    fn a_withdrawn_kept_level_is_no_copy_source_and_a_skipped_copy_leaves_its_destination_to_the_cpu() {
        let layout = bc7(1);
        let mut src = Validity::new(&layout, 1);
        assert!(!src.copy_readable(0, 0), "never uploaded: nothing to copy");
        for mip in 0..5 { src.uploaded(mip, 0, 1); }
        assert!((0..5).all(|mip| src.copy_readable(mip, 0)), "uploaded levels copy");
        assert!(!src.copy_readable(9, 0) && !src.copy_readable(0, 3), "out of range is no level");
        // A kept remap whose check could not read the mapping: unverified,
        // then withdrawn. The old pixels stay in the texture either way.
        src.kept_on_remap(0..layout.slice_size, 0);
        assert!(!src.copy_readable(1, 0), "unchecked");
        src.withdrawn(1, 0);
        assert!(!src.unverified(1, 0), "withdrawn clears unverified ...");
        assert!(!src.copy_readable(1, 0), "... and is still no copy source");
        // Its staging failed too: still none.
        src.uploaded(1, 0, 2);
        assert!(src.failed(1, 0, 2));
        assert!(!src.copy_readable(1, 0));
        // Uploaded again: it copies.
        src.uploaded(1, 0, 3);
        assert!(src.copy_readable(1, 0));
        // A level the GPU wrote whole copies though it was never uploaded.
        let mut gpu = Validity::new(&layout, 1);
        assert!(gpu.gpu_write(0, 0, [256, 256, 1], TexelBox::new([0; 3], [256, 256, 1])));
        assert!(gpu.copy_readable(0, 0));
        // CopyTexture from the withdrawn level: the encoder leaves it out, so
        // its destination is not marked GPU-written and title writes to it
        // still upload.
        src.withdrawn(2, 0);
        let mut dst = Validity::new(&layout, 1);
        for mip in 0..5 { dst.uploaded(mip, 0, 1); }
        let generation = dst.generation;
        let whole = TexelBox::new([0; 3], [64, 64, 1]);
        assert!(!dst.copied_into(src.copy_readable(2, 0), 2, 0, [64, 64, 1], whole));
        assert!(dst.cpu_regions(2, 0).is_none() && !dst.has_gpu_writes());
        assert_eq!(dst.generation, generation);
        assert!(dst.written_from(0..layout.slice_size, 0));
        assert!(dst.needs_upload(2, 0, false), "a later CPU upload still lands");
        // A copy from a ready level (its check matched) takes the destination from the CPU.
        src.verified(3, 0);
        assert!(dst.copied_into(src.copy_readable(3, 0), 2, 0, [64, 64, 1], whole));
        assert!(dst.cpu_regions(2, 0).is_some_and(<[_]>::is_empty));
        assert!(!dst.needs_upload(2, 0, false));
    }

    const LEVEL: [u64; 3] = [256, 256, 1];

    /// Mip 0 of a kept remap's level withdrawn, whose staging then failed: no copy source.
    fn withdrawn_source(layout: &Layout) -> Validity {
        let mut src = Validity::new(layout, 1);
        for mip in 0..5 { src.uploaded(mip, 0, 1); }
        src.kept_on_remap(0..layout.slice_size, 0);
        src.withdrawn(0, 0);
        src.uploaded(0, 0, 2);
        assert!(src.failed(0, 0, 2));
        assert!(!src.copy_readable(0, 0));
        src
    }

    /// A copy from mip 0 of `src` as `prepare_texture_writes` takes op
    /// `index`: decided in submission order, its texture destination
    /// (`dst`) taken from the CPU only when it runs.
    fn prepare_copy(unready: &mut UnreadyCopies, index: usize, src: &Validity, dst: Option<&mut Validity>) -> bool {
        let ready = unready.decide(index, src.copy_readable(0, 0));
        if let Some(dst) = dst { dst.copied_into(ready, 0, 0, LEVEL, TexelBox::new([0; 3], LEVEL)); }
        ready
    }

    #[test]
    fn a_copy_texture_from_a_withdrawn_level_stays_out_though_a_later_op_of_its_submission_writes_the_level() {
        let layout = bc7(1);
        let mut a = withdrawn_source(&layout);
        let mut b = Validity::new(&layout, 1);
        for mip in 0..5 { b.uploaded(mip, 0, 1); }
        let mut unready = UnreadyCopies::default();
        // Op 0: CopyTexture A -> B. Op 1: a write to all of A.
        assert!(!prepare_copy(&mut unready, 0, &a, Some(&mut b)));
        assert!(a.copied_into(true, 0, 0, LEVEL, TexelBox::new([0; 3], LEVEL)));
        assert!(a.copy_readable(0, 0), "A is ready when the encoder reaches op 0 ...");
        assert!(!unready.encodes(0), "... which it still leaves out, as prepare did");
        assert!(unready.encodes(1));
        assert!(b.cpu_regions(0, 0).is_none() && !b.has_gpu_writes(), "B stays the CPU's");
        assert!(b.written_from(0..layout.slice_size, 0));
        assert!(b.needs_upload(0, 0, false), "a later CPU upload of B still lands");
        // The list replayed: decided anew from A as it is now.
        let mut replay = UnreadyCopies::default();
        assert!(prepare_copy(&mut replay, 0, &a, Some(&mut b)));
        assert!(replay.encodes(0));
        assert!(b.cpu_regions(0, 0).is_some_and(<[_]>::is_empty));
    }

    #[test]
    fn a_copy_texture_to_buffer_from_a_withdrawn_level_stays_out_though_a_later_op_of_its_submission_writes_the_level() {
        let layout = bc7(1);
        let mut a = withdrawn_source(&layout);
        let mut unready = UnreadyCopies::default();
        // Op 0: CopyTextureToBuffer A -> buffer. Op 1: a write to all of A.
        assert!(!prepare_copy(&mut unready, 0, &a, None));
        assert!(a.copied_into(true, 0, 0, LEVEL, TexelBox::new([0; 3], LEVEL)));
        assert!(a.copy_readable(0, 0));
        assert!(!unready.encodes(0), "the withdrawn pixels never reach the buffer");
        // Replayed after the write: it copies.
        let mut replay = UnreadyCopies::default();
        assert!(prepare_copy(&mut replay, 0, &a, None));
        assert!(replay.encodes(0));
    }

    #[test]
    fn a_copy_texture_after_a_write_to_all_of_its_source_in_the_same_submission_runs() {
        let layout = bc7(1);
        let mut a = withdrawn_source(&layout);
        let mut b = Validity::new(&layout, 1);
        for mip in 0..5 { b.uploaded(mip, 0, 1); }
        let mut unready = UnreadyCopies::default();
        // Op 0: a write to all of A (a copy from a ready source). Op 1: CopyTexture A -> B.
        assert!(unready.decide(0, true));
        assert!(a.copied_into(true, 0, 0, LEVEL, TexelBox::new([0; 3], LEVEL)));
        assert!(prepare_copy(&mut unready, 1, &a, Some(&mut b)));
        assert!(unready.encodes(0) && unready.encodes(1));
        assert!(b.cpu_regions(0, 0).is_some_and(<[_]>::is_empty), "B is the GPU's");
        assert!(!b.needs_upload(0, 0, false));
    }

    #[test]
    fn an_unchecked_kept_level_is_no_copy_source_and_its_match_moves_the_epoch() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let layout = bc7(1);
        let mut valid = Validity::new(&layout, 1);
        for mip in 0..5 { valid.uploaded(mip, 0, 1); }
        assert!(!valid.unverified(0, 0), "uploaded levels copy");
        valid.kept_on_remap(0..layout.slice_size, 0);
        // The staging found the mapping busy: no check ran, so a copy out of
        // the texture must not read the previous mapping's pixels.
        assert!((0..5).all(|mip| valid.unverified(mip, 0)));
        assert!(!valid.unverified(9, 0) && !valid.unverified(0, 3), "out of range is no level");
        let epoch = AtomicU64::new(7);
        // A hash match shows level 4 again: the epoch moves once.
        let shown = valid.verified(4, 0);
        assert!(shown && !valid.unverified(4, 0));
        super::super::metal_remap_keep::after_check(&epoch, shown);
        assert_eq!(epoch.load(Ordering::Acquire), 8);
        // Matching a level already shown moves nothing.
        let shown = valid.verified(4, 0);
        assert!(!shown);
        super::super::metal_remap_keep::after_check(&epoch, shown);
        assert_eq!(epoch.load(Ordering::Acquire), 8);
        // An upload or a whole GPU write replaces the old pixels too.
        valid.uploaded(3, 0, 2);
        assert!(!valid.unverified(3, 0));
        let extent = [64, 64, 1];
        assert!(valid.gpu_write(2, 0, extent, TexelBox::new([0; 3], extent)));
        assert!(!valid.unverified(2, 0));
        assert!(valid.unverified(1, 0) && valid.unverified(0, 0));
    }

    #[test]
    fn readable_suffix_observes_new_writes_on_every_slice() {
        let layout = bc7(2);
        let mut valid = Validity::new(&layout, 2);
        for slice in 0..2 {
            for mip in 1..5 { valid.uploaded(mip, slice, 1); }
        }
        assert!(!valid.any_upload(1, 5, 2, false));
        assert!(valid.any_upload(0, 5, 2, false));
        assert!(valid.any_upload(1, 5, 2, true));
        assert!(valid.failed(3, 1, 1));
        assert!(valid.any_upload(1, 5, 2, false));
        valid.uploaded(3, 1, 2);
        assert!(!valid.any_upload(1, 5, 2, false));
    }

    #[test]
    fn an_in_place_bc7_write_refreshes_only_its_published_mip_and_slice() {
        let layout = bc7(2);
        let mut memory = vec![0; layout.size as usize];
        let mut valid = Validity::new(&layout, 2);
        for slice in 0..2 {
            for mip in 0..5 {
                valid.uploaded(mip, slice, 1);
            }
        }
        let block = layout.offset(0, 0, 0, 1).unwrap();
        for byte in [0x93, 0] {
            memory[block as usize..block as usize + 16].fill(byte);
            let old = valid.generation;
            assert!(valid.written(block..block + 16));
            assert_ne!(valid.generation, old);
            assert_eq!(valid.filled_from((0, 5), (1, 1)), 0);
            let refresh: Vec<_> = (0..2)
                .flat_map(|slice| (0..5).map(move |mip| (mip, slice)))
                .filter(|&(mip, slice)| valid.needs_upload(mip, slice, false))
                .collect();
            assert_eq!(refresh, [(0, 1)]);
            let mut linear = vec![0; 65536];
            layout
                .detile(&memory, 0, 1, &mut linear, 1024, 65536)
                .unwrap();
            assert_eq!(&linear[..16], &[byte; 16]);
            valid.uploaded(0, 1, 2);
            assert!(!valid.dirty());
        }
    }

    #[test]
    fn a_cube_face_copy_opens_only_the_written_face_and_level() {
        let mut valid = Validity::new(&bc7(6), 6);
        let size = [64, 64, 1];
        valid.uploaded(2, 3, 1); // the submission initialized this face
        valid.gpu_write(2, 3, size, TexelBox::new([0; 3], size));
        for slice in 0..6 {
            assert_eq!(
                valid.filled_from((2, 1), (slice, 1)),
                if slice == 3 { 2 } else { 3 }
            );
        }
        assert!(valid.has_gpu_writes());
        assert!(!valid.complete());
        assert_eq!(valid.filled_from((2, 1), (0, 6)), 3);
        assert_eq!(valid.filled_from((1, 1), (3, 1)), 2);
        assert!(!valid.needs_upload(2, 3, true));
    }

    #[test]
    fn overlapping_atlas_copies_preserve_gpu_texels_during_cpu_refresh() {
        let mut valid = Validity::new(&bc7(1), 1);
        let size = [7, 5, 1];
        valid.uploaded(0, 0, 1);
        let mut pixels = [3; 35];
        let copies = [([1, 1, 0], [4, 2, 1]), ([3, 2, 0], [3, 2, 1])];
        for (origin, extent) in copies {
            let rect = TexelBox::new(origin, extent);
            valid.gpu_write(0, 0, size, rect);
            for y in origin[1]..rect.end[1] {
                for x in origin[0]..rect.end[0] {
                    pixels[(7 * y + x) as usize] = 9;
                }
            }
        }
        assert_eq!(valid.filled_from((0, 1), (0, 1)), 0);
        let before = pixels;
        for rect in valid.cpu_regions(0, 0).unwrap() {
            for y in rect.origin[1]..rect.end[1] {
                for x in rect.origin[0]..rect.end[0] {
                    let p = &mut pixels[(7 * y + x) as usize];
                    assert_eq!(*p, 3);
                    *p = 4;
                }
            }
        }
        assert_eq!(pixels, before.map(|c| if c == 9 { 9 } else { 4 }));
    }

    #[test]
    fn partial_copy_with_missing_baseline_waits_until_untouched_texels_are_filled() {
        let mut valid = Validity::new(&bc7(1), 1);
        valid.gpu_write(0, 0, [8, 8, 1], TexelBox::new([0; 3], [4, 8, 1]));
        assert_eq!(valid.filled_from((0, 1), (0, 1)), 1);
        valid.uploaded(0, 0, 4);
        assert_eq!(valid.filled_from((0, 1), (0, 1)), 0);
        assert!(!valid.failed(0, 0, 3));
        assert!(valid.failed(0, 0, 4));
        assert_eq!(valid.filled_from((0, 1), (0, 1)), 1);
        assert_eq!(
            valid.cpu_regions(0, 0).unwrap(),
            [TexelBox::new([4, 0, 0], [4, 8, 1])]
        );
    }

    #[test]
    fn reserving_a_full_copy_after_a_failed_baseline_does_not_publish_a_slot() {
        let mut valid = Validity::new(&bc7(1), 1);
        let size = [256, 256, 1];
        assert!(valid.gpu_write(0, 0, size, TexelBox::new([0; 3], size)));
        assert_eq!(valid.filled_from((0, 1), (0, 1)), 1);
    }

    #[test]
    fn partial_bc_edge_protects_every_touched_block() {
        let rect = TexelBox::new([5, 5, 0], [2, 3, 1]);
        let touched = rect.cover_blocks([4, 4], [7, 11, 1]);
        assert_eq!(touched.origin, [4, 4, 0]);
        assert_eq!(touched.size(), [3, 4, 1]);
    }

    #[test]
    fn dirty_from_and_written_from_ignore_unallocated_finer_mips() {
        let layout = bc7(2);
        let mut valid = Validity::new(&layout, 2);
        for slice in 0..2 {
            for mip in 2..5 {
                valid.uploaded(mip, slice, 1);
            }
        }
        // A guest write into unallocated mip 0 or mip 1 must not mark a k=2 texture dirty.
        let mip0_off = layout.offset(0, 0, 0, 0).unwrap();
        let mip1_off = layout.offset(1, 0, 0, 1).unwrap();
        let gen_before = valid.generation;
        assert!(!valid.written_from(mip0_off..mip0_off + 16, 2));
        assert!(!valid.written_from(mip1_off..mip1_off + 16, 2));
        assert_eq!(valid.generation, gen_before);
        assert!(!valid.dirty_from(2));
        assert!(!valid.dirty());

        // Even if mip 0 is dirtied via full-chain written(), dirty_from(2) stays false.
        assert!(valid.written(mip0_off..mip0_off + 16));
        assert!(valid.dirty());
        assert!(valid.dirty_from(0));
        assert!(!valid.dirty_from(2));

        // Writing into allocated mip 2 dirties mip 2 and dirty_from(2).
        let mip2_off = layout.offset(2, 0, 0, 0).unwrap();
        assert!(valid.written_from(mip2_off..mip2_off + 16, 2));
        assert!(valid.dirty_from(2));
        assert!(valid.needs_upload(2, 0, false));
        assert!(!valid.needs_upload(3, 0, false));

        // regrow_copies collects clean initialized and GPU-written subresources in [2..5),
        // skipping dirty (0, 2) which stage_texture re-uploads.
        assert_eq!(
            valid.regrow_copies(2, 2),
            [(0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]
        );
    }

    fn chain(element_bytes: u32, block: u32, mips: u32, slices: u32, swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 256, height: 256, depth: slices, mips,
            element_bytes, block, samples: 1, swizzle,
        })
        .unwrap()
    }

    /// W12-109: every element the CPU detile or the GPU kernel reads for
    /// `(mip, slice)` (`Layout::offset`, which the kernel replicates) lies in
    /// that subresource's band, so a banded snapshot holds all it reads.
    #[test]
    fn detile_reads_stay_in_the_subresource_band() {
        for layout in [chain(16, 4, 7, 2, Swizzle::SW_4KB_S), chain(4, 1, 9, 2, Swizzle::SW_64KB_S), chain(4, 1, 9, 1, Swizzle::LINEAR)] {
            let slices = layout.slices;
            let valid = Validity::new(&layout, slices);
            let n = u64::from(layout.desc.element_bytes);
            for slice in 0..slices {
                for (mip, m) in layout.mips.iter().enumerate() {
                    let band = valid.sub_range(mip as u32, slice).unwrap();
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let at = layout.offset(mip as u32, x, y, slice).unwrap();
                            assert!(band.start <= at && at + n <= band.end, "{:?} mip {mip} slice {slice} ({x}, {y}) at {at} outside {band:?}", layout.desc.swizzle);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn isolated_bands_refuse_a_shared_tail_and_volumes() {
        let layout = chain(16, 4, 7, 2, Swizzle::SW_4KB_S);
        let valid = Validity::new(&layout, 2);
        let tail = layout.first_tail_mip;
        assert!((2..=5).contains(&tail), "the chain must have mips before a shared tail (first tail mip {tail})");
        // A mip outside the tail is isolated, alone or with its other slice.
        assert_eq!(valid.isolated_bands(&[(0, 1)]), Some(vec![valid.sub_range(0, 1).unwrap()]));
        let full = tail - 1;
        let both = valid.isolated_bands(&[(full, 0), (full, 1)]).unwrap();
        assert_eq!(both, [valid.sub_range(full, 0).unwrap(), valid.sub_range(full, 1).unwrap()]);
        // One tail mip shares its block with the others: never banded alone.
        assert_eq!(valid.isolated_bands(&[(tail, 0)]), None);
        assert_eq!(valid.isolated_bands(&[(0, 0), (tail + 1, 1)]), None);
        // The whole tail of a slice is, merged into one band.
        let whole: Vec<_> = (tail..7).map(|mip| (mip, 0)).collect();
        assert_eq!(valid.isolated_bands(&whole), Some(vec![valid.sub_range(tail, 0).unwrap()]));
        let volume = Layout::new(&Desc {
            dimension: Dimension::Tex3d, width: 64, height: 64, depth: 8, mips: 1,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S,
        }).unwrap();
        assert_eq!(Validity::new(&volume, 1).isolated_bands(&[(0, 0)]), None);
    }
}
