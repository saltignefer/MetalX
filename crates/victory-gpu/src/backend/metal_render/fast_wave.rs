//! F1 of `VICTORY_METAL_FAST_COMPUTE_PLAN` ([`crate::backend::metal_fast_plan`]):
//! an index over the accesses of a hazard wave or a hoist guard. The
//! accesses stay where they are, in the order the default keeps them; the
//! index only finds them, so every decision, the first conflicting pair a
//! diagnostic names and the joined list are the scans'.
//!
//! `VICTORY_METAL_ENCODE_LOOP_FAST` (W12-158, off by default) makes the
//! hazard wave's index lazy ([`LoopFast`]): a wave scans until it holds
//! [`LAZY_INDEX_AT`] accesses and only then indexes them, in list order,
//! into an index it keeps across barriers. Most waves end at a barrier
//! after one to three dispatches; indexing those costs twice the scan
//! (`encode_loop_bench_tests`). The answers are the scan's either way.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Access, DispatchAccess, Found, Kind};
use crate::backend::metal_fast_plan::RangeIndex;

/// `VICTORY_METAL_ENCODE_LOOP_FAST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoopFast {
    Off,
    /// `1`, `on`, `true`: every hazard wave indexes lazily.
    On,
    /// `shadow`: waves plan as with the switch off, and a lazy twin of each
    /// plans beside it; every decision, conflict and wave list is compared
    /// (`[vm-encode-loop-fast]`, `mismatch=0` expected).
    Shadow,
}

impl LoopFast {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(crate) fn get() -> Self {
        static MODE: OnceLock<LoopFast> = OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_ENCODE_LOOP_FAST").ok().as_deref());
            if mode != Self::Off {
                tracing::info!("Metal hazard waves index lazily (VICTORY_METAL_ENCODE_LOOP_FAST={mode:?})");
            }
            mode
        })
    }
}

static SHADOW_CHECKED: AtomicU64 = AtomicU64::new(0);
static SHADOW_MISMATCH: AtomicU64 = AtomicU64::new(0);

/// One decision of a wave and its lazy twin (`shadow`): `same`, whether the
/// twin's decision, conflict and wave list are the wave's. Logs
/// `[vm-encode-loop-fast]` at each power of two of the decisions checked,
/// and at once on a mismatch.
pub(super) fn note_shadow(same: bool) {
    let checked = SHADOW_CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    let mismatch = SHADOW_MISMATCH.fetch_add(u64::from(!same), Ordering::Relaxed) + u64::from(!same);
    if !same {
        tracing::warn!("[vm-encode-loop-fast] shadow checked={checked} mismatch={mismatch}");
    } else if checked.is_power_of_two() {
        tracing::info!("[vm-encode-loop-fast] shadow checked={checked} mismatch={mismatch}");
    }
}

/// `(checked, mismatch)` of the shadow so far.
#[cfg(test)]
pub(super) fn shadow_counts() -> (u64, u64) {
    (SHADOW_CHECKED.load(Ordering::Relaxed), SHADOW_MISMATCH.load(Ordering::Relaxed))
}

/// The wave size (accesses) from which a lazy wave indexes. Below it the
/// scan is faster than the index's inserts and its queries: the crossover
/// of `encode_loop_bench` lies between 224 and 448 (waves of 16 and 32
/// dispatches of 14 accesses).
pub(super) const LAZY_INDEX_AT: usize = 256;

/// `index` (cleared, its buckets kept) over `accesses` as joins in list
/// order would have built it: each position under its ranges and key, the
/// indirect ones in the indirect ranges too. A query reads the set of
/// (range, position) pairs and the ascending positions of each key, not
/// the order of a bucket, so it answers as the incremental index does.
pub(crate) fn index_of(mut index: WaveIndex, accesses: &[Access]) -> WaveIndex {
    index.clear();
    index.keys.reserve(accesses.len());
    for (pos, access) in accesses.iter().enumerate() {
        index.add_unsorted(access, u32::try_from(pos).expect("wave accesses fit u32"));
    }
    index.finish_bulk();
    index
}

/// What [`Access`] equality compares, the atomic map aside (compared on a
/// hit).
type Key = (u64, u64, u64, u64, u8);

/// Inline-first position list for `WaveIndex::keys`: avoids per-key `Vec<u32>`
/// heap allocation in the overwhelming 1-position case.
#[derive(Clone, Debug)]
enum KeyPositions {
    One(u32),
    Many(Vec<u32>),
}

impl KeyPositions {
    #[inline]
    fn push(&mut self, pos: u32) {
        match self {
            Self::One(first) => {
                let f = *first;
                *self = Self::Many(vec![f, pos]);
            }
            Self::Many(v) => v.push(pos),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(p) => std::slice::from_ref(p),
            Self::Many(v) => v.as_slice(),
        }
    }
}

fn key(access: &Access) -> Key {
    let kind = match access.kind {
        Kind::Read => 0,
        Kind::Write => 1,
        Kind::Atomic(_) => 2,
    };
    (access.gpu.start, access.gpu.end, access.title.start, access.title.end, kind)
}

/// The accesses of one [`DispatchAccess`] by Metal range, by title range and
/// by proven backing ([`Access::backing`], when there is one; positions in
/// its list), those also named as indirect argument reads apart, and by
/// [`Key`].
#[derive(Clone, Debug, Default)]
pub(crate) struct WaveIndex {
    gpu: RangeIndex,
    title: RangeIndex,
    backing: RangeIndex,
    indirect_gpu: RangeIndex,
    indirect_title: RangeIndex,
    indirect_backing: RangeIndex,
    keys: HashMap<Key, KeyPositions>,
}

impl WaveIndex {
    pub(super) fn clear(&mut self) {
        self.gpu.clear();
        self.title.clear();
        self.backing.clear();
        self.indirect_gpu.clear();
        self.indirect_title.clear();
        self.indirect_backing.clear();
        self.keys.clear();
    }

    #[inline]
    fn insert_key(&mut self, access: &Access, pos: u32) {
        self.keys
            .entry(key(access))
            .and_modify(|e| e.push(pos))
            .or_insert(KeyPositions::One(pos));
    }

    fn add(&mut self, access: &Access, pos: u32) {
        self.gpu.insert(access.gpu.start, access.gpu.end, pos);
        self.title.insert(access.title.start, access.title.end, pos);
        if let Some(backing) = access.backing {
            self.backing.insert(backing.start, backing.end, pos);
        }
        self.insert_key(access, pos);
        if access.indirect {
            self.add_indirect(access, pos);
        }
    }

    fn add_unsorted(&mut self, access: &Access, pos: u32) {
        self.gpu.insert_unsorted(access.gpu.start, access.gpu.end, pos);
        self.title.insert_unsorted(access.title.start, access.title.end, pos);
        if let Some(backing) = access.backing {
            self.backing.insert_unsorted(backing.start, backing.end, pos);
        }
        self.insert_key(access, pos);
        if access.indirect {
            self.indirect_gpu.insert_unsorted(access.gpu.start, access.gpu.end, pos);
            self.indirect_title.insert_unsorted(access.title.start, access.title.end, pos);
            if let Some(backing) = access.backing {
                self.indirect_backing.insert_unsorted(backing.start, backing.end, pos);
            }
        }
    }

    fn finish_bulk(&mut self) {
        self.gpu.finish_bulk();
        self.title.finish_bulk();
        self.backing.finish_bulk();
        self.indirect_gpu.finish_bulk();
        self.indirect_title.finish_bulk();
        self.indirect_backing.finish_bulk();
    }

    fn add_indirect(&mut self, access: &Access, pos: u32) {
        self.indirect_gpu.insert(access.gpu.start, access.gpu.end, pos);
        self.indirect_title.insert(access.title.start, access.title.end, pos);
        if let Some(backing) = access.backing {
            self.indirect_backing.insert(backing.start, backing.end, pos);
        }
    }

    /// The lowest position `keep` holds for among the accesses that
    /// overlap `next` ([`Access::overlaps`]: by Metal range, by title range,
    /// or by backing when both have one).
    fn first(
        gpu: &RangeIndex, title: &RangeIndex, backing: &RangeIndex, next: &Access, mut keep: impl FnMut(u32) -> bool,
    ) -> Option<u32> {
        let by_gpu = gpu.first(next.gpu.start, next.gpu.end, &mut keep);
        let by_title = title.first(next.title.start, next.title.end, |pos| by_gpu.is_none_or(|first| pos < first) && keep(pos));
        let best = by_title.or(by_gpu);
        let by_backing = next.backing.and_then(|bytes| {
            backing.first(bytes.start, bytes.end, |pos| best.is_none_or(|first| pos < first) && keep(pos))
        });
        by_backing.or(best)
    }

    fn any(
        gpu: &RangeIndex, title: &RangeIndex, backing: &RangeIndex, next: &Access, mut keep: impl FnMut(u32) -> bool,
    ) -> bool {
        gpu.any(next.gpu.start, next.gpu.end, &mut keep)
            || title.any(next.title.start, next.title.end, &mut keep)
            || next.backing.is_some_and(|bytes| backing.any(bytes.start, bytes.end, keep))
    }

    /// [`DispatchAccess::find_conflict`]'s buffer pair over `wave`, the
    /// list this index is kept over: the first access of `next` (in order)
    /// that meets one of `wave` it does not commute with, and the first
    /// such access of `wave`.
    pub(super) fn first_buffer_conflict<'a>(&self, wave: &'a [Access], next: &'a [Access]) -> Option<Found<'a>> {
        next.iter().find_map(|n| {
            Self::first(&self.gpu, &self.title, &self.backing, n, |pos| !n.commutes(&wave[pos as usize]))
                .map(|pos| Found::Buffer(&wave[pos as usize], n))
        })
    }

    /// Whether an access of `wave` named as an indirect argument read meets
    /// one of `next` it does not commute with (`can_elide_batch`'s first
    /// direction).
    pub(super) fn wave_indirect_conflict(&self, wave: &[Access], next: &[Access]) -> bool {
        next.iter().any(|n| Self::any(&self.indirect_gpu, &self.indirect_title, &self.indirect_backing, n, |pos| !wave[pos as usize].commutes(n)))
    }

    /// Whether an access of `next` named as an indirect argument read meets
    /// one of `wave` it does not commute with (the second direction).
    pub(super) fn next_indirect_conflict(&self, wave: &[Access], next: &[Access]) -> bool {
        next.iter().filter(|n| n.indirect)
            .any(|n| Self::any(&self.gpu, &self.title, &self.backing, n, |pos| !n.commutes(&wave[pos as usize])))
    }

    /// [`super::HoistGuard::overlaps`]: whether an access of `earlier`
    /// other than a read overlaps one of `args`.
    pub(super) fn writes_overlap(&self, earlier: &[Access], args: &[Access]) -> bool {
        args.iter().any(|a| Self::any(&self.gpu, &self.title, &self.backing, a, |pos| earlier[pos as usize].kind != Kind::Read))
    }
}

impl DispatchAccess {
    /// [`Self::join`], keeping `index` over `self.accesses`.
    pub(super) fn join_indexed(&mut self, next: &Self, index: &mut WaveIndex) {
        self.dedup.forget();
        self.unknown |= next.unknown;
        self.any_read |= next.any_read;
        self.why |= next.why;
        self.counter |= next.counter;
        self.texture_read |= next.texture_read;
        self.texture_write |= next.texture_write;
        self.typed_buffer |= next.typed_buffer;
        for texture in &next.textures {
            self.note_texture(*texture);
        }
        for access in &next.accesses {
            let found = index.keys.get(&key(access))
                .and_then(|positions| positions.as_slice().iter().copied().find(|&pos| self.accesses[pos as usize] == *access));
            match found {
                Some(pos) => {
                    let existing = &mut self.accesses[pos as usize];
                    existing.store_only &= access.store_only;
                    if access.indirect && !existing.indirect {
                        existing.indirect = true;
                        index.add_indirect(existing, pos);
                    }
                }
                None => {
                    let pos = u32::try_from(self.accesses.len()).expect("wave accesses fit u32");
                    self.accesses.push(*access);
                    index.add(access, pos);
                }
            }
        }
    }
}
