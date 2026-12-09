use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_depth_access::{ReadPart, ShadowPart};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum DepthFreshness {
    #[default]
    Native,
    Shadow,
    Both,
}

impl DepthFreshness {
    pub(super) fn needs_copy(self, to: Self) -> bool {
        self != Self::Both && self != to
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct DepthSubresource {
    pub(crate) texture: u64,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    pub(crate) plane: usize,
}

#[derive(Clone)]
pub(super) struct DepthPass<T> {
    pub(super) native: DepthMap<T>,
    pub(super) shadow: DepthMap<T>,
    pub(super) writes: BTreeMap<DepthSubresource, T>,
    /// The writes some command names through a resolved descriptor slot;
    /// the others come only from heaps' unresolved slots.
    pub(super) resolved_writes: BTreeSet<DepthSubresource>,
}

impl<T> Default for DepthPass<T> {
    fn default() -> Self {
        Self::with_maps(DepthMap::default)
    }
}

impl<T> DepthPass<T> {
    /// A pass whose native and shadow maps start as `map()`.
    pub(super) fn with_maps(map: impl Fn() -> DepthMap<T>) -> Self {
        Self {
            native: map(),
            shadow: map(),
            writes: BTreeMap::new(),
            resolved_writes: BTreeSet::new(),
        }
    }

    /// Clears all subresource maps while retaining allocated capacity for reuse.
    pub(super) fn clear(&mut self) {
        self.native.clear();
        self.shadow.clear();
        self.writes.clear();
        self.resolved_writes.clear();
    }
}

/// Subresources with their targets, in key order, each key once: the native
/// or shadow reads of a [`DepthPass`]. `Tree` is a `BTreeMap`; `Sorted`
/// (`VICTORY_METAL_DEPTHPASS_VEC`) is a vector sorted by key, which a settle
/// takes over without node allocations. Both answer every query the same.
#[derive(Clone)]
pub(crate) enum DepthMap<T> {
    Tree(BTreeMap<DepthSubresource, T>),
    Sorted(Vec<(DepthSubresource, T)>),
}

impl<T> Default for DepthMap<T> {
    fn default() -> Self {
        Self::Tree(BTreeMap::new())
    }
}

impl<T> From<BTreeMap<DepthSubresource, T>> for DepthMap<T> {
    fn from(map: BTreeMap<DepthSubresource, T>) -> Self {
        Self::Tree(map)
    }
}

impl<T> DepthMap<T> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Tree(map) => map.len(),
            Self::Sorted(list) => list.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn clear(&mut self) {
        match self {
            Self::Tree(map) => map.clear(),
            Self::Sorted(list) => list.clear(),
        }
    }

    pub(crate) fn contains_key(&self, key: &DepthSubresource) -> bool {
        match self {
            Self::Tree(map) => map.contains_key(key),
            Self::Sorted(list) => list.binary_search_by(|(k, _)| k.cmp(key)).is_ok(),
        }
    }

    /// As `BTreeMap::insert`: a present key keeps its place and takes `value`.
    pub(crate) fn insert(&mut self, key: DepthSubresource, value: T) {
        match self {
            Self::Tree(map) => {
                map.insert(key, value);
            }
            Self::Sorted(list) => match list.binary_search_by(|(k, _)| k.cmp(&key)) {
                Ok(at) => list[at].1 = value,
                Err(at) => list.insert(at, (key, value)),
            },
        }
    }

    pub(crate) fn iter(&self) -> DepthMapIter<'_, T> {
        match self {
            Self::Tree(map) => DepthMapIter::Tree(map.iter()),
            Self::Sorted(list) => DepthMapIter::Sorted(list.iter()),
        }
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &DepthSubresource> + Clone {
        self.iter().map(|(key, _)| key)
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &T> + Clone {
        self.iter().map(|(_, value)| value)
    }

    /// Moves `sorted` (sorted by key, each key once) into the map, as
    /// `extend` would: a key already present takes the value from `sorted`.
    /// An empty `Sorted` map takes the vector itself; a non-empty one
    /// merges in one pass.
    pub(super) fn settle(&mut self, sorted: &mut Vec<(DepthSubresource, T)>) {
        debug_assert!(sorted.is_sorted_by(|a, b| a.0 < b.0), "settle takes sorted, deduplicated keys");
        match self {
            Self::Tree(map) if map.is_empty() => *map = sorted.drain(..).collect(),
            Self::Tree(map) => map.extend(sorted.drain(..)),
            Self::Sorted(list) if list.is_empty() => *list = std::mem::take(sorted),
            Self::Sorted(list) => *list = merge_sorted(std::mem::take(list), std::mem::take(sorted)),
        }
    }
}

/// The union of two key-sorted lists with unique keys, sorted; on an equal
/// key the entry of `newer` wins.
pub(super) fn merge_sorted<T>(older: Vec<(DepthSubresource, T)>, newer: Vec<(DepthSubresource, T)>) -> Vec<(DepthSubresource, T)> {
    let mut out = Vec::with_capacity(older.len() + newer.len());
    let (mut older, mut newer) = (older.into_iter().peekable(), newer.into_iter().peekable());
    loop {
        let take_newer = match (older.peek(), newer.peek()) {
            (Some(a), Some(b)) => match a.0.cmp(&b.0) {
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => {
                    older.next();
                    true
                }
                std::cmp::Ordering::Greater => true,
            },
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (None, None) => return out,
        };
        out.extend(if take_newer { newer.next() } else { older.next() });
    }
}

pub(crate) enum DepthMapIter<'m, T> {
    Tree(std::collections::btree_map::Iter<'m, DepthSubresource, T>),
    Sorted(std::slice::Iter<'m, (DepthSubresource, T)>),
}

impl<T> Clone for DepthMapIter<'_, T> {
    fn clone(&self) -> Self {
        match self {
            Self::Tree(iter) => Self::Tree(iter.clone()),
            Self::Sorted(iter) => Self::Sorted(iter.clone()),
        }
    }
}

impl<'m, T> Iterator for DepthMapIter<'m, T> {
    type Item = (&'m DepthSubresource, &'m T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Tree(iter) => iter.next(),
            Self::Sorted(iter) => iter.next().map(|(key, value)| (key, value)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Tree(iter) => iter.size_hint(),
            Self::Sorted(iter) => iter.size_hint(),
        }
    }
}

impl<'m, T> IntoIterator for &'m DepthMap<T> {
    type Item = (&'m DepthSubresource, &'m T);
    type IntoIter = DepthMapIter<'m, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub(crate) enum DepthMapIntoIter<T> {
    Tree(std::collections::btree_map::IntoIter<DepthSubresource, T>),
    Sorted(std::vec::IntoIter<(DepthSubresource, T)>),
}

impl<T> Iterator for DepthMapIntoIter<T> {
    type Item = (DepthSubresource, T);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Tree(iter) => iter.next(),
            Self::Sorted(iter) => iter.next(),
        }
    }
}

impl<T> IntoIterator for DepthMap<T> {
    type Item = (DepthSubresource, T);
    type IntoIter = DepthMapIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Tree(map) => DepthMapIntoIter::Tree(map.into_iter()),
            Self::Sorted(list) => DepthMapIntoIter::Sorted(list.into_iter()),
        }
    }
}

impl<T> Extend<(DepthSubresource, T)> for DepthMap<T> {
    fn extend<I: IntoIterator<Item = (DepthSubresource, T)>>(&mut self, entries: I) {
        match self {
            Self::Tree(map) => map.extend(entries),
            Self::Sorted(_) => entries.into_iter().for_each(|(key, value)| self.insert(key, value)),
        }
    }
}

impl<T: PartialEq> PartialEq for DepthMap<T> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for DepthMap<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

/// The per-command merge `metal_depth_access::DepthBatch` replaces, kept as
/// the reference its tests compare against.
#[cfg(test)]
impl<T> DepthPass<T> {
    pub(super) fn try_extend(&mut self, next: Self) -> bool {
        // Native views cannot see shadow writes until a blit can run.
        if next.native.keys().any(|key| self.writes.contains_key(key)) {
            return false;
        }
        self.native.extend(next.native);
        self.shadow.extend(next.shadow);
        self.writes.extend(next.writes);
        self.resolved_writes.extend(next.resolved_writes);
        true
    }
}

/// Counts the changes that can make a depth subresource need a copy: a
/// freshness change, and a shadow plane created or dropped.
static DEPTH_STATE_GENERATION: AtomicU64 = AtomicU64::new(0);

pub(super) fn depth_state_generation() -> u64 {
    DEPTH_STATE_GENERATION.load(Ordering::SeqCst)
}

/// Called after the change, so a synchronization that read the generation
/// before it sees either the change or a new generation.
pub(super) fn depth_state_changed() {
    DEPTH_STATE_GENERATION.fetch_add(1, Ordering::SeqCst);
}

/// `VICTORY_METAL_DEPTH_DIRTY_PLAN`: how a depth synchronization finds the
/// subresources it must copy.
/// - `0`, `off` or empty: `Off`, every requested subresource is
///   looked up (each under its texture's lock), with the clean-request
///   shortcut ([`CleanDepthRequest`]);
/// - unset, `1` or `on` (default since 2026-12-01, depth-dirty-plan-2:
///   100,265 and 102,595 compared plans, 0 mismatches; depth_sync −1.7..−2.1 ms):
///   `On`, the requested subresources are taken texture by
///   texture; a texture whose planes are all clean ([`DepthPlaneState::dirty`])
///   is passed over without looking at its subresources;
/// - `compare`: `Off` decides and encodes; `On` plans beside it on every
///   synchronization, and a different list of copies is counted and the
///   first one logged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DirtyPlan {
    Off,
    On,
    Compare,
}

impl DirtyPlan {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "") => Self::Off,
            Some("compare") => Self::Compare,
            _ => Self::On,
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Compare => "compare",
        }
    }
}

#[cfg(windows)]
pub(crate) fn dirty_plan() -> DirtyPlan {
    // VICTORY_AB switching it: the value of the current side, read at every
    // synchronization (both plans give the same copies; `compare` proved it).
    if let Some(value) = crate::ab::value(crate::ab::Lever::DepthDirtyPlan) {
        return DirtyPlan::parse(Some(value));
    }
    static MODE: std::sync::OnceLock<DirtyPlan> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = DirtyPlan::parse(std::env::var("VICTORY_METAL_DEPTH_DIRTY_PLAN").ok().as_deref());
        if mode != DirtyPlan::Off {
            tracing::info!(mode = mode.name(), "Metal depth copies planned by dirty planes (VICTORY_METAL_DEPTH_DIRTY_PLAN)");
        }
        mode
    })
}

/// `VICTORY_METAL_DEPTH_FORCE_EXITS=1` (test): at every present, each texture
/// with a shadow write waiting for an exit ([`FallbackMark::Deferred`]) is
/// treated as moved out of UNORDERED_ACCESS, so its waiting writes become
/// due and the next native access copies them. A due write only ever copies
/// a shadow that is in sync or newer, so the picture is unchanged.
#[cfg(windows)]
pub(crate) fn force_exits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::queue::opt_in(std::env::var_os("VICTORY_METAL_DEPTH_FORCE_EXITS").as_deref()))
}

/// The default depth path, with an optional comparison against the previous path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Lever {
    On,
    Compare,
}

impl Lever {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("compare") => Self::Compare,
            _ => Self::On,
        }
    }
}

#[cfg(windows)]
fn lever(name: &'static str, cell: &'static std::sync::OnceLock<Lever>) -> Lever {
    *cell.get_or_init(|| {
        let lever = match std::env::var(name) {
            Ok(value) => Lever::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Lever::parse(None),
            Err(std::env::VarError::NotUnicode(_)) => Lever::On,
        };
        tracing::info!(name, ?lever, "Metal depth switch");
        lever
    })
}

/// `VICTORY_METAL_DEPTH_TEXTURE_FLAG` (step 1b): the plan by planes passes a
/// texture whose planes are all clean ([`any_dirty`], kept in the texture's
/// flag under its planes' lock) without taking that lock.
#[cfg(windows)]
pub(crate) fn texture_flag() -> Lever {
    static CELL: std::sync::OnceLock<Lever> = std::sync::OnceLock::new();
    lever("VICTORY_METAL_DEPTH_TEXTURE_FLAG", &CELL)
}

/// `VICTORY_METAL_DEPTH_SHADOW_ORDER` (step 2b): [`ShadowOrdering`] keeps the
/// shadow reads since the last barrier as sorted runs merged in bulk instead
/// of a set filled one key at a time. Same reads, same barriers.
#[cfg(windows)]
pub(crate) fn shadow_order() -> Lever {
    static CELL: std::sync::OnceLock<Lever> = std::sync::OnceLock::new();
    lever("VICTORY_METAL_DEPTH_SHADOW_ORDER", &CELL)
}

/// Whether any of a texture's planes may need a copy ([`DepthPlaneState::dirty`]).
/// `false`: no request of any of its subresources within the plane dimensions needs one.
/// Keys outside the plane dimensions are not covered by this flag.
pub(super) fn any_dirty<'a>(planes: impl IntoIterator<Item = &'a DepthPlaneState>) -> bool {
    planes.into_iter().any(DepthPlaneState::dirty)
}

/// Whether any of a texture's planes may need a copy to the native side
/// ([`DepthPlaneState::native_dirty`]). `false`: no native request of any of
/// its subresources, inside the plane dimensions or not, needs one.
pub(super) fn any_native_dirty<'a>(planes: impl IntoIterator<Item = &'a DepthPlaneState>) -> bool {
    planes.into_iter().any(DepthPlaneState::native_dirty)
}

/// Whether any of a texture's planes may need a copy to the shadow side
/// ([`DepthPlaneState::shadow_dirty`]). `false`: no shadow request of any of
/// its subresources inside the plane dimensions ([`texture_covers`]) needs one.
pub(super) fn any_shadow_dirty<'a>(planes: impl IntoIterator<Item = &'a DepthPlaneState>) -> bool {
    planes.into_iter().any(DepthPlaneState::shadow_dirty)
}

/// Whether `key` is inside the planes of a texture of `mips` mips and
/// `slices` slices, read without their lock: every plane of the texture has
/// that extent ([`DepthPlaneState::with_extent`] of the same counts). A
/// plane whose counts do not fit `u16` has an empty extent, which is always
/// [`DepthPlaneState::shadow_dirty`], so its texture flag is never clear.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn texture_covers(mips: u32, slices: u32, key: &DepthSubresource) -> bool {
    u32::from(key.level) < mips && u32::from(key.slice) < slices
}

/// `VICTORY_METAL_DEPTH_DIR_FLAGS` (W12-34, default off): directional dirty
/// tracking for the plan by planes. A plane counts its subresources inside
/// the extent that are not fresh on the native side alone, so it knows when
/// no shadow request of it needs a copy ([`DepthPlaneState::shadow_dirty`]);
/// a texture keeps that as a flag beside `depth_dirty`
/// ([`any_shadow_dirty`]). Most planes are dirty only because subresources
/// no shader reads stay fresh on the native side (the default), so every
/// shadow read of their texture was looked up under its lock.
/// - `Off` (unset, `0`, `off`, anything else): no counts, no flag; the plan
///   as before;
/// - `On` (`1`, `on`, `true`): the plan by planes passes a shadow run of a
///   texture whose shadow flag is clear and whose keys are all inside its
///   extent without the lock, and under the lock looks up a key only where
///   a plane is dirty toward the requested side ([`DepthPlaneState::looks`]).
///   Same copies, in the same order;
/// - `Compare`: the counts and flag are kept, the plan runs in full, and a
///   run or key the directional plan would have passed that plans a copy
///   counts as `dir_mismatch` (must be 0).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DirFlags {
    Off,
    On,
    Compare,
}

impl DirFlags {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("compare") => Self::Compare,
            _ => Self::Off,
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Compare => "compare",
        }
    }
}

#[cfg(windows)]
pub(crate) fn dir_flags() -> DirFlags {
    static MODE: std::sync::OnceLock<DirFlags> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = DirFlags::parse(std::env::var("VICTORY_METAL_DEPTH_DIR_FLAGS").ok().as_deref());
        if mode != DirFlags::Off {
            tracing::info!(mode = mode.name(), "Metal depth: directional dirty tracking (VICTORY_METAL_DEPTH_DIR_FLAGS)");
        }
        mode
    })
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(crate) fn dir_flags() -> DirFlags {
    DirFlags::Off
}

/// Whether planes keep the count behind [`DepthPlaneState::shadow_dirty`]:
/// the directional flags are kept (tests: always).
#[inline]
fn dir_counted() -> bool {
    cfg!(test) || dir_flags() != DirFlags::Off
}

/// `VICTORY_METAL_DEPTH_NATIVE_FLAG`: a texture keeps a second flag beside
/// `depth_dirty`, set while some plane may need a copy to the native side
/// ([`any_native_dirty`]). Most depth textures are dirty only because their
/// subresources are fresh on the native side alone (the default), which a
/// native read never copies; yet every native read of them was looked up
/// under the texture's lock (heavy frames: ~19.6k lookups, 30 copies).
/// - `Off` (`0`, `off`, `false`): no second flag; the plan as before;
/// - `On` (the default since the Wave 8 Series S ABBA
///   `wave8-1b-ss-clean-pack-abba`: unset, `1`, `on`, `true` or anything
///   else): the plan by planes passes a native run of a
///   texture whose native flag is clear without its lock, and the sparse
///   native candidates take only textures in both indexes. Same copies,
///   in the same order;
/// - `Compare`: the flag is kept and the plan runs in full; a run the flag
///   would have skipped that plans a copy counts as a mismatch, and so does
///   a sparse sync whose narrowed native candidates (as `On` takes them)
///   plan other copies than the full ones, which encode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NativeFlag {
    Off,
    On,
    Compare,
}

impl NativeFlag {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false") => Self::Off,
            Some("compare") => Self::Compare,
            _ => Self::On,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Compare => "compare",
        }
    }
}

#[cfg(windows)]
pub(crate) fn native_flag() -> NativeFlag {
    static MODE: std::sync::OnceLock<NativeFlag> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = NativeFlag::parse(std::env::var("VICTORY_METAL_DEPTH_NATIVE_FLAG").ok().as_deref());
        if mode != NativeFlag::Off {
            tracing::info!(mode = mode.name(), "Metal depth: native-side texture flag (VICTORY_METAL_DEPTH_NATIVE_FLAG)");
        }
        mode
    })
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(crate) fn native_flag() -> NativeFlag {
    NativeFlag::Off
}

/// Whether planes keep the counts behind [`DepthPlaneState::native_dirty`]:
/// the native flag is kept, or the directional flags are, whose plan reads
/// it under the lock ([`DepthPlaneState::looks`]); tests: always. Off, a
/// freshness write does no extra work.
#[inline]
fn native_counted() -> bool {
    cfg!(test) || native_flag() != NativeFlag::Off || dir_flags() != DirFlags::Off
}

/// The handles of `a` that are in `b`, both sorted, into `out` (sorted).
pub(super) fn intersect_sorted(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let mut b = b.iter().peekable();
    for &handle in a {
        while b.next_if(|&&other| other < handle).is_some() {}
        if b.peek() == Some(&&handle) {
            out.push(handle);
        }
    }
}

/// The index of textures whose native flag is set
/// (`VICTORY_METAL_DEPTH_NATIVE_FLAG` beside `VICTORY_METAL_DEPTH_SPARSE`),
/// kept like [`dirty_textures`].
pub(crate) mod native_textures {
    use super::DirtyTextures;
    use std::sync::Mutex;

    static INDEX: Mutex<DirtyTextures> = Mutex::new(DirtyTextures { counts: std::collections::BTreeMap::new() });

    /// Whether the flag is kept: the lever is on or compares.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn flag_kept() -> bool {
        super::native_flag() != super::NativeFlag::Off
    }

    /// Whether the index is kept as well: the flag and the dirty index are.
    #[cfg(windows)]
    pub(crate) fn tracking() -> bool {
        flag_kept() && super::dirty_textures::tracking()
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn track(flag: &std::sync::atomic::AtomicBool, handle: u64, dirty: bool) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).track(flag, handle, dirty);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn note(handle: u64, was: bool, now: bool) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).note(handle, was, now);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn snapshot(out: &mut Vec<u64>) {
        out.clear();
        out.extend(INDEX.lock().unwrap_or_else(|e| e.into_inner()).handles());
    }
}

/// Per-frame counters of `VICTORY_METAL_DEPTH_NATIVE_FLAG`, printed as the
/// `MetalDepthNativeFlag` line.
pub(crate) mod native_flag_counts {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum Count {
        /// Native runs the flag passed (`On`) or would have (`Compare`), and
        /// their subresources.
        SkippedRuns,
        SkippedSubresources,
        /// Dirty textures the sparse native walk left out (`On`) or would have
        /// (`Compare`): native flag clear.
        NarrowedTextures,
        /// `Compare` (must be 0): runs the flag called clean that planned a
        /// copy, and sparse syncs whose narrowed candidates planned other
        /// copies than the full ones ([`compare_narrowed`]).
        Mismatch,
    }

    pub(crate) const COUNTS: [Count; 4] = [Count::SkippedRuns, Count::SkippedSubresources, Count::NarrowedTextures, Count::Mismatch];

    impl Count {
        pub(crate) fn key(self) -> &'static str {
            match self {
                Self::SkippedRuns => "native_skipped_runs",
                Self::SkippedSubresources => "native_skipped_subresources",
                Self::NarrowedTextures => "native_narrowed_textures",
                Self::Mismatch => "native_mismatch",
            }
        }
    }

    static TOTALS: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];

    pub(crate) fn add(count: Count, n: u64) {
        if n != 0 {
            TOTALS[count as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// `Compare`: the copies planned over the narrowed native candidates
    /// against the reference plan over all of them, which encodes. Any
    /// difference (a copy missing, extra, or out of order) counts one
    /// mismatch and is logged. Whether both are the same.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn compare_narrowed<A, B>(narrowed: &[A], reference: &[B], same: impl Fn(&A, &B) -> bool) -> bool {
        let first = narrowed.iter().zip(reference).position(|(a, b)| !same(a, b));
        if first.is_none() && narrowed.len() == reference.len() {
            return true;
        }
        add(Count::Mismatch, 1);
        tracing::warn!(
            narrowed = narrowed.len(), reference = reference.len(), ?first,
            "Metal depth native flag: the narrowed candidates plan other copies (VICTORY_METAL_DEPTH_NATIVE_FLAG=compare); the full plan encodes"
        );
        false
    }

    #[cfg(test)]
    pub(crate) fn get(count: Count) -> u64 {
        TOTALS[count as usize].load(Ordering::Relaxed)
    }

    /// Tests that read the shared counters hold it.
    #[cfg(test)]
    pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The `MetalDepthNativeFlag` line of a frame, resetting the counters.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn take_line(frame: u64, mode: &str) -> String {
        use std::fmt::Write;
        let mut out = format!("MetalDepthNativeFlag frame={frame} mode={mode}");
        for count in COUNTS {
            let _ = write!(out, " {}={}", count.key(), TOTALS[count as usize].swap(0, Ordering::Relaxed));
        }
        out
    }
}

/// `VICTORY_METAL_DEPTH_CENSUS=N`: one command in `N` has its depth access
/// checked against the planes' state (census for skipping clean commands);
/// unset or `0`: off.
#[cfg(windows)]
pub(crate) fn census_rate() -> u64 {
    static RATE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| std::env::var("VICTORY_METAL_DEPTH_CENSUS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Per-frame counters of the depth copy planning and the census, printed as
/// the `MetalDepthPlan` line.
pub(crate) mod plan_counts {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum Count {
        /// Synchronizations planned.
        Syncs,
        /// Of them, answered by the clean-request shortcut (`Off` side).
        SyncsCleanShortcut,
        /// Requested subresources (what `Off` looks up one by one).
        Requested,
        /// Texture runs `On` looked at, and of them those passed over clean.
        Runs,
        RunsClean,
        /// Subresources `On` looked up (in runs with a dirty plane).
        Checked,
        /// Copies planned (by the plan that encodes).
        Copies,
        /// `compare`: plans compared, and those that differed.
        Compared,
        Mismatch,
        /// Pass sets at each synchronization: native reads, shadow reads,
        /// shadow writes, resolved writes (sum, passes, max, over 256).
        Passes,
        Native,
        Shadow,
        Writes,
        ResolvedWrites,
        NativeMax,
        ShadowMax,
        WritesMax,
        ShadowOver256,
        WritesOver256,
        /// Census (1 in `VICTORY_METAL_DEPTH_CENSUS` commands): sampled,
        /// with no depth write, with no write and every plane it touches
        /// clean, with no write and every subresource it touches clean;
        /// subresources the sampled commands touch.
        CensusCommands,
        CensusNoWrite,
        CensusNoWriteCleanPlanes,
        CensusNoWriteCleanSubresources,
        CensusSubresources,
        /// `VICTORY_METAL_DEPTH_FORCE_EXITS`: exits forced at presents.
        ForcedExits,
        /// Step 1b: texture runs passed over by the flag without the lock;
        /// `compare`: runs the flag called clean that the lock found work
        /// in (must be 0).
        FlagSkipped,
        FlagMismatch,
        /// Step 2b: barrier decisions compared; the new way asking for a
        /// barrier the set did not (extra) or missing one it did (missing),
        /// both must be 0; bulk merges of read runs.
        OrderCompared,
        OrderExtra,
        OrderMissing,
        OrderMerges,
        /// `VICTORY_METAL_DEPTH_DIR_FLAGS`: shadow runs passed over by the
        /// texture's shadow flag without the lock; subresources passed over
        /// in all (those runs' and those a plane clean toward the requested
        /// side passed under the lock); `compare`: runs or subresources it
        /// would have passed that planned a copy (must be 0).
        DirRunsSkipped,
        DirKeysSkipped,
        DirMismatch,
    }

    pub(crate) const COUNTS: [Count; 34] = [
        Count::Syncs, Count::SyncsCleanShortcut, Count::Requested, Count::Runs, Count::RunsClean, Count::Checked,
        Count::Copies, Count::Compared, Count::Mismatch, Count::Passes, Count::Native, Count::Shadow, Count::Writes,
        Count::ResolvedWrites, Count::NativeMax, Count::ShadowMax, Count::WritesMax, Count::ShadowOver256,
        Count::WritesOver256, Count::CensusCommands, Count::CensusNoWrite, Count::CensusNoWriteCleanPlanes,
        Count::CensusNoWriteCleanSubresources, Count::CensusSubresources, Count::ForcedExits,
        Count::FlagSkipped, Count::FlagMismatch, Count::OrderCompared, Count::OrderExtra, Count::OrderMissing,
        Count::OrderMerges, Count::DirRunsSkipped, Count::DirKeysSkipped, Count::DirMismatch,
    ];

    impl Count {
        pub(crate) fn key(self) -> &'static str {
            match self {
                Self::Syncs => "syncs",
                Self::SyncsCleanShortcut => "syncs_clean_shortcut",
                Self::Requested => "requested",
                Self::Runs => "runs",
                Self::RunsClean => "runs_clean",
                Self::Checked => "checked",
                Self::Copies => "copies",
                Self::Compared => "compared",
                Self::Mismatch => "mismatch",
                Self::Passes => "passes",
                Self::Native => "pass_native",
                Self::Shadow => "pass_shadow",
                Self::Writes => "pass_writes",
                Self::ResolvedWrites => "pass_resolved_writes",
                Self::NativeMax => "pass_native_max",
                Self::ShadowMax => "pass_shadow_max",
                Self::WritesMax => "pass_writes_max",
                Self::ShadowOver256 => "pass_shadow_over256",
                Self::WritesOver256 => "pass_writes_over256",
                Self::CensusCommands => "census_commands",
                Self::CensusNoWrite => "census_no_write",
                Self::CensusNoWriteCleanPlanes => "census_no_write_clean_planes",
                Self::CensusNoWriteCleanSubresources => "census_no_write_clean_subresources",
                Self::CensusSubresources => "census_subresources",
                Self::ForcedExits => "forced_exits",
                Self::FlagSkipped => "flag_skipped",
                Self::FlagMismatch => "flag_mismatch",
                Self::OrderCompared => "order_compared",
                Self::OrderExtra => "order_extra",
                Self::OrderMissing => "order_missing",
                Self::OrderMerges => "order_merges",
                Self::DirRunsSkipped => "dir_runs_skipped",
                Self::DirKeysSkipped => "dir_keys_skipped",
                Self::DirMismatch => "dir_mismatch",
            }
        }

        fn max(self) -> bool {
            matches!(self, Self::NativeMax | Self::ShadowMax | Self::WritesMax)
        }
    }

    static TOTALS: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];
    /// Mismatches over the whole run (never reset).
    static MISMATCH_RUN: AtomicU64 = AtomicU64::new(0);

    fn slot(count: Count) -> &'static AtomicU64 {
        &TOTALS[count as usize]
    }

    pub(crate) fn add(count: Count, n: u64) {
        if count.max() {
            slot(count).fetch_max(n, Ordering::Relaxed);
        } else {
            slot(count).fetch_add(n, Ordering::Relaxed);
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    static FIRST_FLAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    static FIRST_ORDER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

    /// Counts a step-1b mismatch; `true` for the first of the run.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn flag_mismatch() -> bool {
        add(Count::FlagMismatch, 1);
        FIRST_FLAG.swap(false, Ordering::Relaxed)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    static FIRST_DIR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

    /// Counts a `VICTORY_METAL_DEPTH_DIR_FLAGS=compare` mismatch; `true` for
    /// the first of the run.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn dir_mismatch() -> bool {
        add(Count::DirMismatch, 1);
        FIRST_DIR.swap(false, Ordering::Relaxed)
    }

    /// Counts a step-2b decision that differs (`extra`: the new way asked
    /// for a barrier the set did not); `true` for the first of the run.
    pub(crate) fn order_mismatch(extra: bool) -> bool {
        add(if extra { Count::OrderExtra } else { Count::OrderMissing }, 1);
        FIRST_ORDER.swap(false, Ordering::Relaxed)
    }

    /// Counts a mismatch; `true` for the first of the run.
    pub(crate) fn mismatch() -> bool {
        add(Count::Mismatch, 1);
        MISMATCH_RUN.fetch_add(1, Ordering::Relaxed) == 0
    }

    /// The sizes of one pass's sets at its synchronization.
    pub(crate) fn pass(native: usize, shadow: usize, writes: usize, resolved: usize) {
        add(Count::Passes, 1);
        for (sum, max, n) in [(Count::Native, Count::NativeMax, native), (Count::Shadow, Count::ShadowMax, shadow), (Count::Writes, Count::WritesMax, writes)] {
            add(sum, n as u64);
            add(max, n as u64);
        }
        add(Count::ResolvedWrites, resolved as u64);
        add(Count::ShadowOver256, u64::from(shadow > 256));
        add(Count::WritesOver256, u64::from(writes > 256));
    }

    /// The `MetalDepthPlan` line of a frame, resetting the counters.
    pub(crate) fn take_line(frame: u64, mode: &str) -> String {
        use std::fmt::Write;
        let mut out = format!("MetalDepthPlan frame={frame} mode={mode}");
        for count in COUNTS {
            let _ = write!(out, " {}={}", count.key(), slot(count).swap(0, Ordering::Relaxed));
        }
        let _ = write!(out, " mismatch_run={}", MISMATCH_RUN.load(Ordering::Relaxed));
        out
    }
}

/// A legacy transition `before` → `after` of a depth texture may end a UAV
/// write interval. A transition out of COMMON counts too: it
/// costs only a possible copy, and a console title may write a UAV in it.
pub(crate) fn legacy_uav_exit(before: u32, after: u32) -> bool {
    const UNORDERED_ACCESS: u32 = 0x8;
    after & UNORDERED_ACCESS == 0 && (before & UNORDERED_ACCESS != 0 || (before == 0 && after != 0))
}

/// The title's transitions of depth textures out of UNORDERED_ACCESS, in
/// encoding order. A shader can write a texture through a UAV only between
/// a transition into that state and the next one out of it, and D3D12
/// needs the second before any non-UAV access.
#[derive(Default)]
pub(super) struct DepthExits {
    now: u64,
    last: std::collections::HashMap<usize, u64>,
}

impl DepthExits {
    /// The position of an access encoded now.
    pub(super) fn now(&self) -> u64 {
        self.now
    }

    /// The position of `resource`'s latest exit.
    pub(super) fn last(&self, resource: usize) -> Option<u64> {
        self.last.get(&resource).copied()
    }

    pub(super) fn exit(&mut self, resource: usize) {
        self.now += 1;
        self.last.insert(resource, self.now);
        // A deferred write of `resource` can need a copy now.
        depth_state_changed();
    }
}

/// What a shadow write through an unresolved descriptor slot did to one
/// subresource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FallbackMark {
    /// The shadow became the fresh side.
    Marked,
    /// The subresource stays in sync until its texture's next exit.
    Deferred,
    /// The shadow already was the fresh side, or a write already waits.
    Unchanged,
}

/// The freshness of one depth plane's subresources. Every change of either
/// map goes through [`Self::set`] or [`Self::mark_fallback`], which also keep
/// `clean`: the plane's summary for `VICTORY_METAL_DEPTH_DIRTY_PLAN`.
#[derive(Default)]
pub(super) struct DepthPlaneState {
    freshness: BTreeMap<(u16, u16), DepthFreshness>,
    /// Subresources whose shadow writes since their last copy or known
    /// write all came through unresolved slots: `None` once one made the
    /// shadow fresh, else the position ([`DepthExits::now`]) of the first,
    /// which waits in sync.
    fallback: BTreeMap<(u16, u16), Option<u64>>,
    /// The plane's mips and slices; `(0, 0)` when unknown (the plane then
    /// always counts as dirty).
    extent: (u16, u16),
    /// Subresources inside `extent` that are [`Self::clean_at`].
    clean: u32,
    /// Keys anywhere (inside `extent` or not) fresh on the shadow side only.
    shadow_fresh: u32,
    /// `fallback` entries holding a position: writes waiting for an exit.
    waiting: u32,
    /// `freshness` entries inside `extent` (fresh on the shadow side, alone
    /// or in sync): the rest of the extent is fresh on the native side only
    /// ([`Self::shadow_dirty`]). Kept only while [`dir_counted`].
    kept: u32,
}

impl Drop for DepthPlaneState {
    fn drop(&mut self) {
        depth_state_changed();
    }
}

impl DepthPlaneState {
    /// A plane of `levels` mips and `slices` slices, every subresource
    /// fresh on the native side only.
    pub(super) fn with_extent(levels: u16, slices: u16) -> Self {
        Self { freshness: BTreeMap::new(), fallback: BTreeMap::new(), extent: (levels, slices), clean: 0, shadow_fresh: 0, waiting: 0, kept: 0 }
    }

    /// Some subresource, inside the extent or not, may need a copy to the
    /// native side: one is fresh on the shadow side only, or a write waits
    /// for an exit ([`Self::deferred_due`] turns due without a change of the
    /// plane). `false` means no request to the native side of any key needs
    /// a copy, whatever the exits (`VICTORY_METAL_DEPTH_NATIVE_FLAG`).
    /// Kept only while the flag is ([`native_counted`]); meaningless otherwise.
    pub(super) fn native_dirty(&self) -> bool {
        self.shadow_fresh != 0 || self.waiting != 0
    }

    /// Some subresource inside the extent may need a copy to the shadow side:
    /// one is fresh on the native side only (the default of a key never
    /// written), or the extent is unknown or empty. `false` means no shadow
    /// request of a key inside the extent needs a copy ([`Self::needs_copy`]
    /// toward the shadow side reads freshness alone). Keys outside the extent
    /// are not covered. Kept only while [`dir_counted`]; meaningless otherwise.
    pub(super) fn shadow_dirty(&self) -> bool {
        let total = u32::from(self.extent.0) * u32::from(self.extent.1);
        total == 0 || self.kept < total
    }

    /// Whether the plan by planes looks up a request of `(level, slice)`
    /// toward `to`. `directional` off (`VICTORY_METAL_DEPTH_DIR_FLAGS` off):
    /// a key on a dirty plane or outside its extent, as before. On: only
    /// where the plane is dirty toward `to` as well, so a key it passes over
    /// needs no copy, whatever the exit:
    /// - native: [`Self::native_dirty`] covers every key, inside the extent
    ///   or not;
    /// - shadow: [`Self::shadow_dirty`] covers the extent, and a key outside
    ///   it is still looked up.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn looks(&self, level: u16, slice: u16, to: DepthFreshness, directional: bool) -> bool {
        let looks = self.dirty() || !self.covers(level, slice);
        if !directional {
            return looks;
        }
        match to {
            DepthFreshness::Native => looks && self.native_dirty(),
            DepthFreshness::Shadow => self.shadow_dirty() || !self.covers(level, slice),
            DepthFreshness::Both => looks,
        }
    }

    fn fallback_insert(&mut self, key: (u16, u16), value: Option<u64>) {
        let old = self.fallback.insert(key, value);
        if native_counted() {
            self.waiting = self.waiting + u32::from(value.is_some()) - u32::from(matches!(old, Some(Some(_))));
        }
    }

    fn fallback_remove(&mut self, key: (u16, u16)) {
        let old = self.fallback.remove(&key);
        if matches!(old, Some(Some(_))) && native_counted() {
            self.waiting -= 1;
        }
    }

    fn freshness(&self, key: (u16, u16)) -> DepthFreshness {
        self.freshness.get(&key).copied().unwrap_or_default()
    }

    /// In sync on both sides with no write waiting for an exit: no request
    /// in either direction needs a copy of it ([`Self::needs_copy`]).
    fn clean_at(&self, key: (u16, u16)) -> bool {
        self.freshness(key) == DepthFreshness::Both && !self.fallback.contains_key(&key)
    }

    /// Inside the plane's mips and slices, where [`Self::dirty`] speaks for it.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn covers(&self, level: u16, slice: u16) -> bool {
        level < self.extent.0 && slice < self.extent.1
    }

    /// Public form of [`Self::clean_at`].
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn is_clean(&self, level: u16, slice: u16) -> bool {
        self.clean_at((level, slice))
    }

    /// Some subresource may need a copy. `false` means every subresource of
    /// the plane is [`Self::clean_at`], so a request of any of them in any
    /// direction needs none.
    pub(super) fn dirty(&self) -> bool {
        let (levels, slices) = self.extent;
        levels == 0 || self.clean < u32::from(levels) * u32::from(slices)
    }

    /// Keeps `clean` after a change of `key` that found it `was` clean.
    fn track(&mut self, key: (u16, u16), was: bool) {
        if key.0 >= self.extent.0 || key.1 >= self.extent.1 {
            return;
        }
        match (was, self.clean_at(key)) {
            (false, true) => self.clean += 1,
            (true, false) => self.clean -= 1,
            _ => {}
        }
    }

    /// An in-sync subresource with a waiting write whose texture has left
    /// UNORDERED_ACCESS since (`exit`, its latest exit).
    fn deferred_due(&self, key: (u16, u16), exit: Option<u64>) -> bool {
        self.freshness(key) == DepthFreshness::Both
            && matches!((self.fallback.get(&key), exit), (Some(Some(at)), Some(exit)) if exit > *at)
    }

    pub(super) fn needs_copy(&self, level: u16, slice: u16, to: DepthFreshness, exit: Option<u64>) -> bool {
        let key = (level, slice);
        self.freshness(key).needs_copy(to) || (to == DepthFreshness::Native && self.deferred_due(key, exit))
    }

    /// The shadow side is (or may be) fresh only through writes of
    /// unresolved slots.
    pub(super) fn fallback_only(&self, level: u16, slice: u16) -> bool {
        self.fallback.contains_key(&(level, slice))
    }

    /// A copy, a native write, or a shadow write through a resolved slot.
    pub(super) fn set(&mut self, level: u16, slice: u16, freshness: DepthFreshness) {
        let was = self.clean_at((level, slice));
        self.fallback_remove((level, slice));
        self.set_freshness((level, slice), freshness);
        self.track((level, slice), was);
    }

    fn set_freshness(&mut self, key: (u16, u16), freshness: DepthFreshness) {
        let old = if freshness == DepthFreshness::Native {
            self.freshness.remove(&key)
        } else {
            self.freshness.insert(key, freshness)
        };
        if native_counted() {
            let shadow = |f: Option<DepthFreshness>| u32::from(f == Some(DepthFreshness::Shadow));
            self.shadow_fresh = self.shadow_fresh + shadow(Some(freshness)) - shadow(old);
        }
        if dir_counted() && key.0 < self.extent.0 && key.1 < self.extent.1 {
            // `Native` removes the entry; anything else keeps one.
            self.kept = self.kept + u32::from(freshness != DepthFreshness::Native) - u32::from(old.is_some());
        }
        // A removed entry reads as `Native`, the default.
        let changed = old.unwrap_or_default() != freshness;
        if changed {
            depth_state_changed();
        }
    }

    /// A shader at position `now` may have written this subresource through
    /// a slot the CPU could not resolve. With `exact`, an in-sync subresource
    /// stays in sync: the write is real only if the texture is in
    /// UNORDERED_ACCESS, and then a native access needs an exit first, after
    /// which [`Self::needs_copy`] asks for the copy. A write waiting from
    /// before an exit is due and makes the shadow fresh now.
    pub(super) fn mark_fallback(&mut self, level: u16, slice: u16, exact: bool, exit: Option<u64>, now: u64) -> FallbackMark {
        let was = self.clean_at((level, slice));
        let mark = self.mark_fallback_untracked(level, slice, exact, exit, now);
        self.track((level, slice), was);
        mark
    }

    fn mark_fallback_untracked(&mut self, level: u16, slice: u16, exact: bool, exit: Option<u64>, now: u64) -> FallbackMark {
        let key = (level, slice);
        match self.freshness(key) {
            DepthFreshness::Shadow => FallbackMark::Unchanged,
            DepthFreshness::Both if exact && !self.deferred_due(key, exit) => {
                if self.fallback.contains_key(&key) {
                    return FallbackMark::Unchanged;
                }
                self.fallback_insert(key, Some(now));
                FallbackMark::Deferred
            }
            // A stale shadow written in part cannot wait.
            DepthFreshness::Both | DepthFreshness::Native => {
                self.set_freshness(key, DepthFreshness::Shadow);
                self.fallback_insert(key, None);
                FallbackMark::Marked
            }
        }
    }
}

/// One requested subresource of a depth synchronization: its key, its
/// texture's address and the side it must be fresh on.
pub(super) type DepthRequest = (DepthSubresource, usize, DepthFreshness);

/// The last depth synchronization request that needed no copy. Unless a
/// depth state changed since, the same request needs none again, and the
/// per-subresource lookups (each locks its texture's planes) are skipped.
#[derive(Default)]
pub(super) struct CleanDepthRequest {
    generation: u64,
    requested: Vec<DepthRequest>,
    valid: bool,
}

impl CleanDepthRequest {
    pub(super) fn holds(&self, generation: u64, requested: impl IntoIterator<Item = DepthRequest>) -> bool {
        self.valid && self.generation == generation && requested.into_iter().eq(self.requested.iter().copied())
    }

    /// `generation` was read before the request was found clean.
    pub(super) fn remember(&mut self, generation: u64, requested: impl IntoIterator<Item = DepthRequest>) {
        self.requested.clear();
        self.requested.extend(requested);
        self.generation = generation;
        self.valid = true;
    }

    pub(super) fn forget(&mut self) {
        self.valid = false;
    }
}

/// Bindless shadow accesses are invisible to Metal's resource hazard tracker.
/// Records the shadow reads and writes since the last barrier: a later read
/// of something written, or a write of something read or written, needs one.
///
/// Keeps each pass's reads as a sorted run and merges the runs in bulk every
/// [`ORDER_RUNS`]. In compare mode, a key-by-key set decides and counts each
/// decision the runs would change. Writes stay a set in both modes.
pub(super) struct ShadowOrdering {
    lever: Lever,
    reads: BTreeSet<DepthSubresource>,
    writes: BTreeSet<DepthSubresource>,
    /// Sorted, deduplicated reads of earlier merges.
    merged: Vec<DepthSubresource>,
    /// Sorted reads of each pass since the last merge.
    runs: Vec<Vec<DepthSubresource>>,
    spare: Vec<Vec<DepthSubresource>>,
    /// `VICTORY_METAL_DEPTH_SPARSE`: shadow reads of read parts kept by
    /// reference since the last barrier, each part once.
    parts: Vec<ShadowPart>,
    /// `VICTORY_METAL_DEPTH_SPARSE=compare`: an ordering fed the sparse
    /// passes beside this one, ordered at the same barriers.
    twin: Option<Box<ShadowOrdering>>,
}

/// Read runs kept before they are merged in bulk.
const ORDER_RUNS: usize = 8;

/// Read parts kept by reference before they are expanded into a run.
const ORDER_PARTS: usize = 16;

impl Default for ShadowOrdering {
    fn default() -> Self {
        #[cfg(windows)]
        let lever = shadow_order();
        #[cfg(not(windows))]
        let lever = Lever::parse(None);
        let mut ordering = Self::with_lever(lever);
        #[cfg(windows)]
        if depth_sparse_env() == DepthSparse::Compare {
            ordering.twin = Some(Box::new(Self::with_lever(Lever::On)));
        }
        ordering
    }
}

impl ShadowOrdering {
    pub(super) fn with_lever(lever: Lever) -> Self {
        Self {
            lever, reads: BTreeSet::new(), writes: BTreeSet::new(), merged: Vec::new(), runs: Vec::new(), spare: Vec::new(),
            parts: Vec::new(), twin: None,
        }
    }

    /// Whether the reads since the last barrier include parts kept by
    /// reference: [`Self::needs_barrier_sparse`] must decide.
    pub(super) fn has_parts(&self) -> bool {
        !self.parts.is_empty()
    }

    /// [`Self::needs_barrier`] (the runs' way) with the current pass's
    /// shadow reads also in `parts`, and the earlier reads also in
    /// [`Self::parts`].
    pub(super) fn needs_barrier_sparse<'a, T: Copy>(
        &self,
        reads: impl IntoIterator<Item = &'a DepthSubresource> + Clone,
        writes: impl IntoIterator<Item = &'a DepthSubresource> + Clone,
        parts: &[ReadPart<T>],
    ) -> bool {
        let probes = std::cell::Cell::new(0u64);
        let read_now = |key: &DepthSubresource| {
            probes.set(probes.get() + parts.len() as u64);
            parts.iter().any(|part| part.reads_shadow(key))
        };
        let read_before = |key: &DepthSubresource| {
            probes.set(probes.get() + self.parts.len() as u64);
            self.read_by_runs(key) || self.parts.iter().any(|part| part.reads(key))
        };
        let barrier = (!self.writes.is_empty()
            && (reads.clone().into_iter().any(|key| self.writes.contains(key)) || self.writes.iter().any(read_now)))
            || writes.clone().into_iter().any(|key| self.writes.contains(key) || read_before(key));
        sparse_counts::add(sparse_counts::Count::PartProbes, probes.get());
        barrier
    }

    /// [`Self::accessed`] with more shadow reads in `parts`.
    pub(super) fn accessed_sparse<'a, T: Copy>(
        &mut self,
        reads: impl IntoIterator<Item = &'a DepthSubresource> + Clone,
        writes: impl IntoIterator<Item = &'a DepthSubresource>,
        parts: &[ReadPart<T>],
    ) {
        self.accessed(reads, writes);
        for part in parts {
            let part = part.shadow_part();
            if !part.is_empty() && !self.parts.iter().any(|kept| kept.same(&part)) {
                self.parts.push(part);
            }
        }
        if self.parts.len() > ORDER_PARTS {
            // Too many to search one by one: their reads become one run.
            let mut run = self.spare.pop().unwrap_or_default();
            for part in self.parts.drain(..) {
                run.extend(part.keys());
            }
            run.sort_unstable();
            run.dedup();
            self.runs.push(run);
            self.merge_runs_if_due();
        }
    }

    /// The `compare` twin: fed the sparse passes, ordered at this one's barriers.
    pub(super) fn twin(&mut self) -> Option<&mut ShadowOrdering> {
        self.twin.as_deref_mut()
    }

    fn read_by_runs(&self, key: &DepthSubresource) -> bool {
        self.merged.binary_search(key).is_ok() || self.runs.iter().any(|run| run.binary_search(key).is_ok())
    }

    pub(super) fn needs_barrier<'a>(
        &self,
        reads: impl IntoIterator<Item = &'a DepthSubresource> + Clone,
        writes: impl IntoIterator<Item = &'a DepthSubresource> + Clone,
    ) -> bool {
        let by_set = || {
            reads.clone().into_iter().any(|key| self.writes.contains(key))
                || writes.clone().into_iter().any(|key| self.reads.contains(key) || self.writes.contains(key))
        };
        let by_runs = || {
            (!self.writes.is_empty() && reads.clone().into_iter().any(|key| self.writes.contains(key)))
                || writes.clone().into_iter().any(|key| self.writes.contains(key) || self.read_by_runs(key))
        };
        match self.lever {
            Lever::On => by_runs(),
            Lever::Compare => {
                let (set, runs) = (by_set(), by_runs());
                plan_counts::add(plan_counts::Count::OrderCompared, 1);
                if set != runs && plan_counts::order_mismatch(runs) {
                    #[cfg(windows)]
                    tracing::warn!(by_set = set, by_runs = runs, "Metal depth shadow ordering differs (VICTORY_METAL_DEPTH_SHADOW_ORDER=compare); the set decides");
                }
                set
            }
        }
    }

    pub(super) fn accessed<'a>(
        &mut self,
        reads: impl IntoIterator<Item = &'a DepthSubresource> + Clone,
        writes: impl IntoIterator<Item = &'a DepthSubresource>,
    ) {
        self.writes.extend(writes.into_iter().copied());
        if self.lever != Lever::On {
            self.reads.extend(reads.clone().into_iter().copied());
        }
        let mut run = self.spare.pop().unwrap_or_default();
        run.extend(reads.into_iter().copied());
        if run.is_empty() {
            self.spare.push(run);
            return;
        }
        if !run.is_sorted() {
            run.sort_unstable();
        }
        run.dedup();
        self.runs.push(run);
        self.merge_runs_if_due();
    }

    fn merge_runs_if_due(&mut self) {
        if self.runs.len() >= ORDER_RUNS {
            // The runs and the merged reads are each sorted: a stable sort of
            // their concatenation is a merge of runs.
            for mut run in self.runs.drain(..) {
                self.merged.append(&mut run);
                self.spare.push(run);
            }
            self.merged.sort();
            self.merged.dedup();
            plan_counts::add(plan_counts::Count::OrderMerges, 1);
        }
    }

    pub(super) fn ordered(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.merged.clear();
        for mut run in self.runs.drain(..) {
            run.clear();
            self.spare.push(run);
        }
        self.parts.clear();
        if let Some(twin) = self.twin.as_deref_mut() {
            twin.ordered();
        }
    }
}

/// `VICTORY_METAL_DEPTH_SPARSE`: how a pass keeps the reads of whole-heap
/// parts (a dynamic index names every depth view of its heap: hundreds of
/// subresources a pass, ~138k a mid frame).
/// - `0` or anything else: `Off`, every part's subresources go into the
///   pass maps at its settle, as before Stage 1;
/// - unset, `1` or `on`: `On` (the default), a part naming at least [`SPARSE_MIN_PART`]
///   subresources is kept by reference ([`ReadPart`]). Its readers ask it:
///   the copy plan takes only the subresources of textures with a dirty
///   plane ([`dirty_textures`]), the shadow ordering searches it, the
///   independent title encoder takes its textures. The pass decisions read
///   only the writes and are the same;
/// - `compare`: `Off` decides and encodes; a sparse batch beside each pass
///   is fed the same accesses, and its copy plan, decisions, shadow barriers
///   and title textures are compared (`MetalDepthSparse` line).
///
/// The sparse path needs the default copy plan, texture flag, shadow order,
/// lean merge and join (else `Off`): its copy plan is the plan by planes
/// over the textures the flag calls dirty.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DepthSparse {
    Off,
    On,
    Compare,
}

impl DepthSparse {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("1" | "on") => Self::On,
            Some("compare") => Self::Compare,
            _ => Self::Off,
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Compare => "compare",
        }
    }
}

/// A part with at least this many subresources is kept by reference.
pub(super) const SPARSE_MIN_PART: usize = 64;

#[cfg(windows)]
pub(crate) fn depth_sparse_env() -> DepthSparse {
    static MODE: std::sync::OnceLock<DepthSparse> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = DepthSparse::parse(std::env::var("VICTORY_METAL_DEPTH_SPARSE").ok().as_deref());
        if mode != DepthSparse::Off {
            tracing::info!(mode = mode.name(), "Metal depth: whole-heap read parts kept by reference (VICTORY_METAL_DEPTH_SPARSE)");
        }
        mode
    })
}

/// The mode of the next pass: the side's value under `VICTORY_AB` (read by
/// every new batch; a pass keeps the form it was built in, and every reader
/// takes either form), else the variable's; `Off` unless the paths it
/// relies on are the defaults ([`DepthSparse`]).
#[cfg(windows)]
pub(crate) fn depth_sparse() -> DepthSparse {
    let mode = match crate::ab::value(crate::ab::Lever::DepthSparse) {
        Some(value) => DepthSparse::parse(Some(value)),
        None => depth_sparse_env(),
    };
    if mode == DepthSparse::Off {
        return mode;
    }
    use super::metal_depth_access::{CheapJoin, LeanMerge, cheap_join, lean_merge};
    let defaults = dirty_plan() == DirtyPlan::On && texture_flag() == Lever::On && shadow_order() == Lever::On
        && lean_merge() != LeanMerge::Compare && cheap_join() != CheapJoin::Shadow;
    if !defaults {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!("VICTORY_METAL_DEPTH_SPARSE needs the default depth plan, texture flag, shadow order, lean merge and join: off");
        }
        return DepthSparse::Off;
    }
    mode
}

#[cfg(not(windows))]
pub(crate) fn depth_sparse() -> DepthSparse {
    DepthSparse::Off
}

/// The textures whose `depth_dirty` flag is set: the only ones a copy plan
/// by planes looks into, so a sparse plan takes a part's subresources of
/// these textures only. Kept (under each texture's planes lock, at every
/// store of the flag) while `VICTORY_METAL_DEPTH_SPARSE` is set or switched
/// by `VICTORY_AB`; untouched otherwise.
#[derive(Default)]
pub(crate) struct DirtyTextures {
    /// Metal texture handle -> textures with that handle and the flag set.
    counts: BTreeMap<u64, u32>,
}

impl DirtyTextures {
    /// Stores `dirty` into `flag` (the flag of a texture with `handle`) and
    /// keeps the index.
    pub(crate) fn track(&mut self, flag: &std::sync::atomic::AtomicBool, handle: u64, dirty: bool) {
        let was = flag.swap(dirty, Ordering::Release);
        self.note(handle, was, dirty);
    }

    /// A texture with `handle` whose flag went from `was` to `now`.
    pub(crate) fn note(&mut self, handle: u64, was: bool, now: bool) {
        match (was, now) {
            (false, true) => *self.counts.entry(handle).or_default() += 1,
            (true, false) => {
                if let Some(count) = self.counts.get_mut(&handle) {
                    *count -= 1;
                    if *count == 0 {
                        self.counts.remove(&handle);
                    }
                }
            }
            _ => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, handle: u64) -> bool {
        self.counts.contains_key(&handle)
    }

    /// The handles, sorted.
    pub(crate) fn handles(&self) -> impl Iterator<Item = u64> + '_ {
        self.counts.keys().copied()
    }
}

pub(crate) mod dirty_textures {
    use super::DirtyTextures;
    use std::sync::Mutex;

    static INDEX: Mutex<DirtyTextures> = Mutex::new(DirtyTextures { counts: std::collections::BTreeMap::new() });

    /// Whether the index is kept: `VICTORY_METAL_DEPTH_SPARSE` set to `1` or
    /// `compare`, or switched by `VICTORY_AB` (both sides keep it).
    #[cfg(windows)]
    pub(crate) fn tracking() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            super::depth_sparse_env() != super::DepthSparse::Off
                || crate::ab::switches(crate::ab::Lever::DepthSparse)
        })
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn track(flag: &std::sync::atomic::AtomicBool, handle: u64, dirty: bool) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).track(flag, handle, dirty);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn note(handle: u64, was: bool, now: bool) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).note(handle, was, now);
    }

    /// The handles now, sorted, into `out`.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn snapshot(out: &mut Vec<u64>) {
        out.clear();
        out.extend(INDEX.lock().unwrap_or_else(|e| e.into_inner()).handles());
    }
}

/// Counters of `VICTORY_METAL_DEPTH_SPARSE`, printed as the
/// `MetalDepthSparse` line (not the `MetalDepthPlan` line, whose fields the
/// analysis reads by position).
pub(crate) mod sparse_counts {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum Count {
        /// Read parts kept by reference.
        Parts,
        /// Part membership searches (plan, ordering, reads).
        PartProbes,
        /// Dirty texture x part walks of the sparse copy plans, and the
        /// subresources they took.
        DirtyWalk,
        DirtyTaken,
        /// `compare`: copy plans compared and those that differed (keys,
        /// sides, textures, order).
        PlanCompared,
        PlanMismatch,
        /// `compare`: pass decisions compared (joins, native read lookups,
        /// shadow read presence) and those that differed.
        ConflictCompared,
        ConflictMismatch,
        /// `compare`: shadow barrier decisions compared; the sparse way
        /// asking for one the expanded did not (extra, safe) or missing one
        /// it did (missing, must be 0).
        OrderCompared,
        OrderExtra,
        OrderMissing,
        /// `compare`: title encoder texture lists compared and those whose
        /// sets differed.
        TexturesCompared,
        TexturesMismatch,
    }

    pub(crate) const COUNTS: [Count; 13] = [
        Count::Parts, Count::PartProbes, Count::DirtyWalk, Count::DirtyTaken, Count::PlanCompared, Count::PlanMismatch,
        Count::ConflictCompared, Count::ConflictMismatch, Count::OrderCompared, Count::OrderExtra, Count::OrderMissing,
        Count::TexturesCompared, Count::TexturesMismatch,
    ];

    impl Count {
        pub(crate) fn key(self) -> &'static str {
            match self {
                Self::Parts => "sparse_parts",
                Self::PartProbes => "sparse_part_probes",
                Self::DirtyWalk => "sparse_dirty_walk",
                Self::DirtyTaken => "sparse_dirty_taken",
                Self::PlanCompared => "sparse_plan_compared",
                Self::PlanMismatch => "sparse_plan_mismatch",
                Self::ConflictCompared => "sparse_conflict_compared",
                Self::ConflictMismatch => "sparse_conflict_mismatch",
                Self::OrderCompared => "sparse_order_compared",
                Self::OrderExtra => "sparse_order_extra",
                Self::OrderMissing => "sparse_order_missing",
                Self::TexturesCompared => "sparse_textures_compared",
                Self::TexturesMismatch => "sparse_textures_mismatch",
            }
        }

        fn mismatch(self) -> bool {
            matches!(self, Self::PlanMismatch | Self::ConflictMismatch | Self::OrderMissing | Self::TexturesMismatch)
        }
    }

    static TOTALS: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];
    static WARNED: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn add(count: Count, n: u64) {
        if n != 0 {
            TOTALS[count as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Counts one comparison and, if `same` is false, a mismatch (the first
    /// eight of the run are logged).
    pub(crate) fn compared(compared: Count, mismatch: Count, same: bool, what: &str) {
        add(compared, 1);
        if !same {
            debug_assert!(mismatch.mismatch());
            add(mismatch, 1);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(what, "Metal depth: the sparse pass differs from the expanded one (VICTORY_METAL_DEPTH_SPARSE=compare); the expanded decides");
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn total(count: Count) -> u64 {
        TOTALS[count as usize].load(Ordering::Relaxed)
    }

    /// The `MetalDepthSparse` line of a frame, resetting the counters.
    /// `sparse_mismatch` sums the four mismatch counters.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn take_line(frame: u64, mode: &str) -> String {
        use std::fmt::Write;
        let mut out = format!("MetalDepthSparse frame={frame} mode={mode}");
        let mut mismatch = 0;
        for count in COUNTS {
            let n = TOTALS[count as usize].swap(0, Ordering::Relaxed);
            if count.mismatch() {
                mismatch += n;
            }
            let _ = write!(out, " {}={n}", count.key());
        }
        let _ = write!(out, " sparse_mismatch={mismatch}");
        out
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DepthCopyPhase {
    Download,
    Convert,
    Upload,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DepthCopyKind {
    Raw,
    PackedBuffer,
    PackedToNative,
    PackedToShadow,
}

impl DepthCopyKind {
    pub(super) fn download(self) -> bool {
        self != Self::PackedToNative
    }

    pub(super) fn upload(self) -> bool {
        self != Self::PackedToShadow
    }

    pub(super) fn convert(self) -> bool {
        self != Self::Raw
    }

    pub(super) fn shadow_buffer(self) -> bool {
        self == Self::PackedBuffer
    }

    pub(super) fn direct_shadow(self) -> bool {
        matches!(self, Self::PackedToNative | Self::PackedToShadow)
    }

    pub(super) fn includes(self, phase: DepthCopyPhase) -> bool {
        match phase {
            DepthCopyPhase::Download => self.download(),
            DepthCopyPhase::Convert => self.convert(),
            DepthCopyPhase::Upload => self.upload(),
        }
    }
}

pub(super) struct DepthCopyLayout {
    /// The scratch round this copy runs in; each round reuses the scratch
    /// from offset 0.
    pub(super) round: usize,
    pub(super) native_offset: u64,
    pub(super) shadow_offset: u64,
    pub(super) native_row: u32,
    pub(super) shadow_row: u32,
}

/// The most scratch one depth synchronization keeps: a batch needing more
/// runs in rounds (download, convert, upload) that each reuse it. A single
/// copy larger than this still runs, alone in its round.
pub(super) const DEPTH_SCRATCH_CAP: u64 = 64 << 20;

#[derive(Clone, Copy, Default)]
struct DepthRound {
    bytes: u64,
    download: bool,
    convert: bool,
    upload: bool,
}

pub(super) struct DepthScratch {
    cap: u64,
    rounds: Vec<DepthRound>,
}

impl Default for DepthScratch {
    fn default() -> Self {
        Self::with_cap(DEPTH_SCRATCH_CAP)
    }
}

impl DepthScratch {
    fn with_cap(cap: u64) -> Self {
        Self { cap, rounds: Vec::new() }
    }

    pub(super) fn reserve(
        &mut self,
        width: u32,
        height: u32,
        pixel_bytes: u32,
        kind: DepthCopyKind,
    ) -> DepthCopyLayout {
        let native_row = (width * pixel_bytes).next_multiple_of(256);
        let native_bytes = u64::from(native_row) * u64::from(height);
        let shadow_row = (width * 2).next_multiple_of(256);
        let shadow_bytes = if kind.shadow_buffer() { u64::from(shadow_row) * u64::from(height) } else { 0 };
        let need = native_bytes + shadow_bytes;
        if self.rounds.last().is_none_or(|r| r.bytes != 0 && r.bytes + need > self.cap) {
            self.rounds.push(DepthRound::default());
        }
        let round = self.rounds.len() - 1;
        let current = &mut self.rounds[round];
        current.download |= kind.download();
        current.convert |= kind.convert();
        current.upload |= kind.upload();
        let native_offset = current.bytes;
        current.bytes += native_bytes;
        let (shadow_offset, shadow_row) = if kind.shadow_buffer() {
            let shadow_offset = current.bytes;
            current.bytes += shadow_bytes;
            (shadow_offset, shadow_row)
        } else {
            (native_offset, native_row)
        };
        DepthCopyLayout {
            round,
            native_offset,
            shadow_offset,
            native_row,
            shadow_row,
        }
    }

    /// The scratch the largest round needs.
    pub(super) fn bytes(&self) -> u64 {
        self.rounds.iter().map(|r| r.bytes).max().unwrap_or(0)
    }

    pub(super) fn rounds(&self) -> usize {
        self.rounds.len()
    }

    pub(super) fn phases(&self, round: usize) -> &'static [DepthCopyPhase] {
        use DepthCopyPhase::*;
        match self.rounds.get(round).map(|r| (r.download, r.convert, r.upload)) {
            Some((true, false, true)) => &[Download, Upload],
            Some((true, true, true)) => &[Download, Convert, Upload],
            Some((false, true, true)) => &[Convert, Upload],
            Some((true, true, false)) => &[Download, Convert],
            _ => &[],
        }
    }

    /// The encoders all rounds record ([`round_encoders`], `fused` as there).
    pub(super) fn encoders(&self, fused: bool) -> usize {
        (0..self.rounds()).map(|round| round_encoders(self.phases(round), fused).len()).sum()
    }
}

/// One encoder of a scratch round ([`round_encoders`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DepthCopyEncoder {
    /// A blit encoder: the round's downloads (`download`), then its uploads
    /// (`upload`).
    Blit { download: bool, upload: bool },
    /// The compute encoder of the round's conversions.
    Convert,
}

/// The encoders of a round of `phases` ([`DepthScratch::phases`]): one per
/// phase, or with `fused` (`VICTORY_METAL_DEPTH_SYNC_OPT=1`) a round of raw
/// copies only (`[Download, Upload]`) in one blit encoder: its downloads,
/// then its uploads. The same commands in the same order as the two
/// encoders; each upload reads the scratch range its own download wrote, a
/// hazard Metal orders inside the encoder (the scratch is a tracked private
/// buffer, and blit commands run in order, as `CopyCast::ViaBuffer` takes).
/// A round with conversions keeps its encoders: the compute pass sits
/// between its downloads and uploads.
pub(super) fn round_encoders(phases: &[DepthCopyPhase], fused: bool) -> &'static [DepthCopyEncoder] {
    use DepthCopyEncoder::{Blit, Convert};
    use DepthCopyPhase::{Download, Upload};
    const D: DepthCopyEncoder = Blit { download: true, upload: false };
    const U: DepthCopyEncoder = Blit { download: false, upload: true };
    const DU: DepthCopyEncoder = Blit { download: true, upload: true };
    match phases {
        [Download, Upload] if fused => &[DU],
        [Download, Upload] => &[D, U],
        [Download, DepthCopyPhase::Convert, Upload] => &[D, Convert, U],
        [DepthCopyPhase::Convert, Upload] => &[Convert, U],
        [Download, DepthCopyPhase::Convert] => &[D, Convert],
        _ => &[],
    }
}

/// The commands of one blit encoder over a round's `copies` (each of
/// `kind`), in encoding order: (copy index, phase). Every included download
/// first, in copy order, then every included upload, in copy order. Reads
/// the copies in place: no allocation per encoder.
pub(super) fn blit_commands<T>(
    copies: &[T],
    kind: fn(&T) -> DepthCopyKind,
    download: bool,
    upload: bool,
) -> impl Iterator<Item = (usize, DepthCopyPhase)> + '_ {
    [(download, DepthCopyPhase::Download), (upload, DepthCopyPhase::Upload)]
        .into_iter()
        .filter(|&(on, _)| on)
        .flat_map(move |(_, phase)| {
            copies.iter().enumerate().filter(move |(_, copy)| kind(copy).includes(phase)).map(move |(at, _)| (at, phase))
        })
}

/// Encodes a round's `encoders` in order with `encode`, stopping at the
/// first failure: the encoders that were recorded (a prefix), and the
/// failure. Counters and the encoder total take only the recorded ones.
pub(super) fn encode_round<E>(
    encoders: &'static [DepthCopyEncoder],
    mut encode: impl FnMut(DepthCopyEncoder) -> Result<(), E>,
) -> (&'static [DepthCopyEncoder], Result<(), E>) {
    for (at, &encoder) in encoders.iter().enumerate() {
        if let Err(error) = encode(encoder) {
            return (&encoders[..at], Err(error));
        }
    }
    (encoders, Ok(()))
}

/// `VICTORY_METAL_DEPTH_SYNC_OPT` (on only with `1`; default off): a depth
/// synchronization round of raw copies records one blit encoder instead of
/// two ([`round_encoders`]). Counters print as the `MetalDepthSyncOpt` line
/// with the frame profile.
pub(crate) mod sync_opt {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// On only for exactly `1`.
    pub(crate) fn parse(value: Option<&str>) -> bool {
        value == Some("1")
    }

    /// Read once.
    pub(crate) fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse(std::env::var("VICTORY_METAL_DEPTH_SYNC_OPT").ok().as_deref());
            tracing::info!(on, "Metal depth sync rounds of raw copies share one blit encoder (VICTORY_METAL_DEPTH_SYNC_OPT)");
            on
        })
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum Count {
        /// Scratch rounds encoded.
        Rounds,
        /// Of them, raw-only rounds (`[Download, Upload]`) that could share
        /// one blit encoder, in either mode.
        RawRounds,
        /// Raw rounds encoded in one blit encoder (on only).
        Coalesced,
        /// Blit encoders depth synchronization recorded.
        Blits,
        /// Compute encoders of conversions.
        Converts,
        /// Blit encoders saved against one per phase.
        BlitsSaved,
    }

    pub(crate) const COUNTS: [Count; 6] =
        [Count::Rounds, Count::RawRounds, Count::Coalesced, Count::Blits, Count::Converts, Count::BlitsSaved];

    impl Count {
        pub(crate) fn key(self) -> &'static str {
            match self {
                Self::Rounds => "depth_sync_rounds",
                Self::RawRounds => "depth_sync_raw_rounds",
                Self::Coalesced => "depth_sync_coalesced",
                Self::Blits => "depth_sync_blits",
                Self::Converts => "depth_sync_converts",
                Self::BlitsSaved => "depth_sync_blits_saved",
            }
        }
    }

    static TOTALS: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];

    pub(crate) fn add(count: Count, n: u64) {
        if n != 0 {
            TOTALS[count as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Counts one round of `phases` whose `recorded` encoders succeeded
    /// ([`super::encode_round`]): a failed encoder and the ones after it
    /// count nowhere. Each fused blit encoder saves one.
    pub(crate) fn round(phases: &[super::DepthCopyPhase], recorded: &[super::DepthCopyEncoder]) {
        use super::{DepthCopyEncoder, DepthCopyPhase};
        let blits = recorded.iter().filter(|e| matches!(e, DepthCopyEncoder::Blit { .. })).count() as u64;
        let fused = recorded.iter().filter(|e| **e == DepthCopyEncoder::Blit { download: true, upload: true }).count() as u64;
        let raw = phases == [DepthCopyPhase::Download, DepthCopyPhase::Upload];
        add(Count::Rounds, 1);
        add(Count::RawRounds, u64::from(raw));
        add(Count::Coalesced, u64::from(raw) * fused);
        add(Count::Blits, blits);
        add(Count::Converts, recorded.len() as u64 - blits);
        add(Count::BlitsSaved, fused);
    }

    /// The `MetalDepthSyncOpt` line of a frame, resetting the counters.
    pub(crate) fn take_line(frame: u64) -> String {
        use std::fmt::Write;
        let mut out = format!("MetalDepthSyncOpt frame={frame} on={}", u8::from(enabled()));
        for count in COUNTS {
            let _ = write!(out, " {}={}", count.key(), TOTALS[count as usize].swap(0, Ordering::Relaxed));
        }
        out
    }
}

/// Metal texture view types a shader can write through an image instruction.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct DepthWriteKinds(u8);

impl DepthWriteKinds {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const D2: Self = Self(1);
    pub(crate) const D2_ARRAY: Self = Self(2);
    pub(crate) const OTHER: Self = Self(4);
    pub(crate) const ALL: Self = Self(7);

    pub(super) fn includes(self, kind: Self) -> bool {
        self.0 & kind.0 != 0
    }

    fn include(&mut self, kind: Self) {
        self.0 |= kind.0;
    }

    #[cfg(any(windows, test))]
    fn from_image_dimension(dim: u8) -> Self {
        match dim {
            1 => Self::D2,
            5 => Self::D2_ARRAY,
            _ => Self::ALL,
        }
    }
}

impl Default for DepthWriteKinds {
    fn default() -> Self { Self::ALL }
}

/// None means the possible slots could not be determined on the CPU.
#[cfg(any(windows, test))]
#[derive(Clone, Default)]
pub(crate) struct ImageBindings {
    reads: Option<Vec<(victory_shader::native::RootType, u8, u32)>>,
    pub(crate) writes: Option<Vec<(victory_shader::native::RootType, u8, u32)>>,
    write_kinds: DepthWriteKinds,
}

// Cache the native image analysis separately from DXIL. Even a DXIL hit
// otherwise repeats SSA construction, structurization and resource tracking.
// `program` is asked only on a miss, and a container whose program it cannot
// give gets no entry.
#[cfg(windows)]
pub(crate) fn cached_image_bindings<'a>(
    container: &[u8],
    program: impl FnOnce() -> Option<&'a victory_shader::NativeProgram>,
) -> ImageBindings {
    let path = super::metal::msc_cache_dir().map(|dir| {
        let key = image_bindings_key(&crate::shader_cache::untranslated_key(container));
        dir.join(format!("image-bindings-{}.bin", key.to_hex()))
    });
    load_image_bindings(path.as_deref(), || program().map(|program| image_bindings(std::slice::from_ref(program))))
}

// Raise only when the analysis result changes (record format or binding rules); other edits keep cached entries.
// The value is the BLAKE3 of this file at 54adb49f, the key used before, so existing entries still hit.
#[cfg(any(windows, test))]
const IMAGE_BINDINGS_VERSION: [u8; 32] = [
    0x66, 0x29, 0xd9, 0xb3, 0x54, 0xc9, 0xa6, 0x1b, 0xe8, 0x61, 0xbc, 0x9b, 0x67, 0x70, 0xc2, 0x92,
    0xc5, 0x91, 0x0d, 0x27, 0x45, 0xad, 0x15, 0xf8, 0x1c, 0x87, 0x72, 0x50, 0xd3, 0x3b, 0x24, 0x17,
];

#[cfg(any(windows, test))]
fn image_bindings_key(untranslated: &[u8; 32]) -> blake3::Hash {
    let mut key = blake3::Hasher::new();
    key.update(&IMAGE_BINDINGS_VERSION);
    key.update(untranslated);
    key.finalize()
}

#[cfg(test)]
#[test]
fn image_bindings_key_ignores_this_file_and_matches_cached_entries() {
    // Pinned: editing this file must not move the key; only IMAGE_BINDINGS_VERSION does.
    let untranslated: [u8; 32] = std::array::from_fn(|i| i as u8);
    assert_eq!(
        image_bindings_key(&untranslated).to_hex().as_str(),
        "c1e327c01144bbf5a84e16dc624179ea24db4d0059b337140f10c60d4d265d75",
    );
}

#[cfg(any(windows, test))]
fn load_image_bindings(path: Option<&std::path::Path>, analyze: impl FnOnce() -> Option<ImageBindings>) -> ImageBindings {
    use victory_shader::native::RootType;
    static CACHE: crate::rectangle_cache::CacheStats = crate::rectangle_cache::CacheStats::new();
    let decode = |bytes: &[u8]| {
        let (checksum, mut body) = bytes.split_first_chunk::<32>()?;
        if blake3::hash(body).as_bytes() != checksum { return None; }
        let mut list = || -> Option<Option<Vec<_>>> {
            let (len, rest) = body.split_first_chunk::<4>()?;
            body = rest;
            let len = u32::from_le_bytes(*len);
            if len == u32::MAX { return Some(None); }
            let (items, rest) = body.split_at_checked((len as usize).checked_mul(6)?)?;
            body = rest;
            items.as_chunks::<6>().0.iter().map(|&[root, slot, a, b, c, d]| {
                let root = match root { 0 => RootType::Table, 1 => RootType::ResourceHeap, _ => return None };
                Some((root, slot, u32::from_le_bytes([a, b, c, d])))
            }).collect::<Option<Vec<_>>>().map(Some)
        };
        let (reads, writes) = (list()?, list()?);
        let &[kinds] = body else { return None; };
        (kinds <= DepthWriteKinds::ALL.0).then_some(ImageBindings {
            reads,
            writes,
            write_kinds: DepthWriteKinds(kinds),
        })
    };
    let encode = |bindings: &ImageBindings| {
        let mut body = Vec::new();
        for slots in [&bindings.reads, &bindings.writes] {
            body.extend(slots.as_ref().map_or(u32::MAX, |slots| slots.len() as u32).to_le_bytes());
            for &(root, slot, offset) in slots.iter().flatten() {
                body.extend([u8::from(root == RootType::ResourceHeap), slot]);
                body.extend(offset.to_le_bytes());
            }
        }
        body.push(bindings.write_kinds.0);
        [blake3::hash(&body).as_bytes().as_slice(), &body].concat()
    };
    // (nothing analyzed: unknown slots, not kept)
    CACHE.get_or_build(path, decode, encode, || analyze().ok_or(())).unwrap_or_default()
}

#[cfg(test)]
#[test]
fn disk_hit_replays_image_bindings_without_analyzing_and_corruption_rebuilds() {
    use victory_shader::native::RootType;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("bindings");
    let reads = vec![(RootType::Table, 2, 64), (RootType::ResourceHeap, 4, 92)];
    let make = || Some(ImageBindings { reads: Some(reads.clone()), writes: None, write_kinds: DepthWriteKinds::D2 });
    load_image_bindings(Some(&file), make);
    let hit = load_image_bindings(Some(&file), || panic!("analyzed a disk hit"));
    assert_eq!(hit.reads, Some(reads.clone()));
    assert!(hit.writes.is_none());
    assert_eq!(hit.write_kinds, DepthWriteKinds::D2);
    std::fs::write(&file, [0; 45]).unwrap();
    assert_eq!(load_image_bindings(Some(&file), make).reads, Some(reads));
    // No program to analyze: unknown slots, and no entry in place of one.
    let missing = dir.path().join("missing");
    let unknown = load_image_bindings(Some(&missing), || None);
    assert!(unknown.reads.is_none() && unknown.writes.is_none());
    assert_eq!(unknown.write_kinds, DepthWriteKinds::ALL);
    assert!(!missing.exists());
}

#[cfg(any(windows, test))]
fn stores_image(name: &str) -> bool {
    name.starts_with("image_store") || name.starts_with("image_atomic")
}

#[cfg(any(windows, test))]
pub(crate) fn image_bindings(programs: &[victory_shader::NativeProgram]) -> ImageBindings {
    use victory_shader::gfx10::{Encoding, Fields, decode};
    use victory_shader::{ir, resource, structure};

    if programs.is_empty() {
        return ImageBindings::default();
    }
    let mut bindings = ImageBindings {
        reads: Some(Vec::new()),
        writes: Some(Vec::new()),
        write_kinds: DepthWriteKinds::NONE,
    };
    for program in programs {
        let code = program.patched_code();
        let Ok(decoded) = decode(&code) else {
            return ImageBindings::default();
        };
        if !decoded.iter().any(|inst| inst.encoding == Encoding::Mimg) {
            continue;
        }
        let write_sites: BTreeSet<_> = decoded
            .iter()
            .filter(|inst| inst.encoding == Encoding::Mimg && inst.name().is_none_or(stores_image))
            .map(|inst| {
                let kind = match inst.fields(program.wave64) {
                    Fields::Image { dim, .. } if inst.name().is_some() => DepthWriteKinds::from_image_dimension(dim),
                    _ => DepthWriteKinds::ALL,
                };
                bindings.write_kinds.include(kind);
                inst.offset
            })
            .collect();
        let tracked = (|| {
            let ir = ir::build(&code, program.wave64, program.vgprs).ok()?;
            let lanes = structure::structure(&ir).ok()?;
            let resources =
                resource::track(&ir, &program.layout, program.stage, Some(&lanes)).ok()?;
            Some((ir, resources))
        })();
        if let Some((ir, resources)) = tracked {
            bindings.add_tracked_images(program, &ir, &resources, write_sites);
        } else {
            bindings.reads = None;
            if !write_sites.is_empty() {
                bindings.writes = None;
            }
        }
    }
    bindings
}

#[cfg(any(windows, test))]
impl ImageBindings {
    fn add_tracked_images(
        &mut self,
        program: &victory_shader::NativeProgram,
        ir: &victory_shader::ir::Program,
        resources: &victory_shader::resource::Resources,
        mut unresolved_write_sites: BTreeSet<usize>,
    ) {
        use victory_shader::gfx10::Fields;
        use victory_shader::native::RootType;
        use victory_shader::resource::{Role, Source};

        for descriptor in resources
            .descriptors
            .iter()
            .filter(|d| d.role == Role::Resource)
        {
            let (block, inst) = descriptor.site;
            let instruction = &ir.blocks[block].insts[inst];
            if !matches!(instruction.fields, Fields::Image { .. })
                || instruction.name().starts_with("image_bvh")
            {
                continue;
            }
            let is_write = instruction.machine.name().is_none_or(stores_image);
            let leaves = descriptor.source.leaves();
            if is_write && leaves.is_empty() {
                self.writes = None;
            }
            for source in leaves {
                let binding = (|| {
                    let (Source::Loaded { load, first } | Source::Fetched { load, first }) = source
                    else {
                        return None;
                    };
                    let address = resources.scalar.iter().find(|(site, _)| site == load)?.1;
                    let root = program.layout.get(address.param)?;
                    if address.dynamic.is_some()
                        || !matches!(root.root, RootType::Table | RootType::ResourceHeap)
                    {
                        return None;
                    }
                    Some((
                        root.root,
                        root.slot,
                        address.offset.wrapping_add(u32::from(*first) * 4),
                    ))
                })();
                if let (Some(slots), Some(binding)) = (&mut self.reads, binding) {
                    slots.push(binding);
                } else {
                    self.reads = None;
                }
                if is_write {
                    if let (Some(slots), Some(binding)) = (&mut self.writes, binding) {
                        slots.push(binding);
                        // Split IR blocks can share the same machine instruction.
                        unresolved_write_sites.remove(&instruction.machine.offset);
                    } else {
                        self.writes = None;
                    }
                }
            }
        }
        if !unresolved_write_sites.is_empty() {
            self.writes = None;
        }
    }
}

/// Resolved view slots in the heap bound to the recorded command.
/// GPU-computed indices fall back to the depth views in that heap.
#[cfg(any(windows, test))]
#[derive(Clone, Default)]
pub(crate) struct DepthImageSlots {
    pub(crate) reads: Option<Vec<u32>>,
    pub(crate) writes: Option<Vec<u32>>,
    pub(crate) write_kinds: DepthWriteKinds,
}

#[cfg(any(windows, test))]
impl DepthImageSlots {
    pub(crate) fn empty() -> Self {
        Self {
            reads: Some(Vec::new()),
            writes: Some(Vec::new()),
            write_kinds: DepthWriteKinds::NONE,
        }
    }

    pub(crate) fn add(
        &mut self,
        bindings: &ImageBindings,
        base: impl Fn(victory_shader::native::RootType, u8) -> u32,
    ) {
        self.write_kinds.include(bindings.write_kinds);
        for (out, bindings) in [
            (&mut self.reads, &bindings.reads),
            (&mut self.writes, &bindings.writes),
        ] {
            if let (Some(out), Some(bindings)) = (&mut *out, bindings) {
                out.extend(
                    bindings
                        .iter()
                        .map(|&(root, slot, offset)| base(root, slot).wrapping_add(offset) / 32),
                );
                out.sort_unstable();
                out.dedup();
            } else {
                *out = None;
            }
        }
    }
}

/// `VICTORY_METAL_DEPTH_SYNC_L2`: on by default (Wave 6 runtime pack ABBA);
/// `0`, `off` or `false` turns it off ([`super::metal_switch::default_on`]).
pub(crate) fn sync_l2_switch(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// How a render pass starts one plane of its depth-stencil attachment.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct AttachmentPlane {
    /// A clear folds into the pass (`LoadActionClear`).
    pub(crate) cleared: bool,
    /// The pass loads it `DontCare`: a discard before left it undefined.
    pub(crate) undefined: bool,
}

/// Why an attachment plane needs no to-native copy before its pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AttachmentSkip {
    /// The pass drops its unused attachment (`VICTORY_METAL_OMIT_UNUSED_DS`):
    /// it neither loads, stores nor changes it.
    Omitted,
    /// The pass loads the plane `DontCare`.
    Undefined,
}

/// The planes of a pass's depth-stencil attachment that its load needs
/// fresh on the native side (the to-native request of the attachment), and
/// for each other plane that does not clear why it needs none.
///
/// Off: every plane that does not clear. `l2` (`VICTORY_METAL_DEPTH_SYNC_L2`)
/// leaves out a dropped attachment and a plane loaded `DontCare` too: the
/// pass reads neither, so its native contents do not matter to it. The
/// freshness is left as it was, so a later native consumer still copies.
/// A draw's native view of the same subresource is a read of the pass on
/// its own and keeps its copy.
pub(crate) fn attachment_native_loads(l2: bool, omitted: bool, planes: [AttachmentPlane; 2]) -> ([bool; 2], [Option<AttachmentSkip>; 2]) {
    let (mut loads, mut skips) = ([false; 2], [None; 2]);
    for (n, plane) in planes.into_iter().enumerate() {
        if plane.cleared {
            continue;
        }
        let skip = match (l2, omitted, plane.undefined) {
            (false, ..) => None,
            (true, true, _) => Some(AttachmentSkip::Omitted),
            (true, false, true) => Some(AttachmentSkip::Undefined),
            (true, false, false) => None,
        };
        loads[n] = skip.is_none();
        skips[n] = skip;
    }
    (loads, skips)
}

/// Totals of per-pass [`attachment_native_loads`] skip requests whose plane was
/// stale at encode time (`VICTORY_METAL_DEPTH_SYNC_L2`), printed as `[vm-depth-l2]`.
/// These count per-pass skipped requests (which may defer a copy to a later loading
/// pass); net frame bytes eliminated are measured via ABBA `depth_to_native_blit_bytes`.
pub(crate) mod sync_l2_counts {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::AttachmentSkip;

    static OMITTED: AtomicU64 = AtomicU64::new(0);
    static UNDEFINED: AtomicU64 = AtomicU64::new(0);
    static SKIPPED_REQ_BYTES: AtomicU64 = AtomicU64::new(0);

    /// One skipped pass-level native-sync request whose copy would have moved `bytes`
    /// (matching `DepthCopy::plane_bytes`); `0`: fresh, or a draw's native read keeps
    /// its copy. Returns the skipped requests counted so far.
    pub(crate) fn note(skip: AttachmentSkip, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        SKIPPED_REQ_BYTES.fetch_add(bytes, Ordering::Relaxed);
        let counter = match skip {
            AttachmentSkip::Omitted => &OMITTED,
            AttachmentSkip::Undefined => &UNDEFINED,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        OMITTED.load(Ordering::Relaxed) + UNDEFINED.load(Ordering::Relaxed)
    }

    pub(crate) fn line() -> String {
        format_line(OMITTED.load(Ordering::Relaxed), UNDEFINED.load(Ordering::Relaxed), SKIPPED_REQ_BYTES.load(Ordering::Relaxed))
    }

    pub(super) fn format_line(omitted: u64, undefined: u64, bytes: u64) -> String {
        format!(
            "[vm-depth-l2] depth_sync_skipped_req_l5={omitted} depth_sync_skipped_req_dontcare={undefined} depth_sync_skipped_req_mb={:.1}",
            bytes as f64 / f64::from(1u32 << 20)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_sync_opt_on_only_for_one() {
        assert!(sync_opt::parse(Some("1")));
        for off in [None, Some("0"), Some(""), Some("true"), Some(" 1"), Some("2")] {
            assert!(!sync_opt::parse(off), "{off:?}");
        }
    }

    /// Every phase list a round can have ([`DepthScratch::phases`]).
    fn round_phase_lists() -> [&'static [DepthCopyPhase]; 5] {
        use DepthCopyPhase::*;
        [&[Download, Upload], &[Download, Convert, Upload], &[Convert, Upload], &[Download, Convert], &[]]
    }

    /// The commands a round's encoders issue, in order, by encoder.
    fn round_stream(kinds: &[DepthCopyKind], encoders: &[DepthCopyEncoder]) -> Vec<Vec<(usize, DepthCopyPhase)>> {
        encoders.iter().map(|encoder| match *encoder {
            DepthCopyEncoder::Blit { download, upload } => blit_commands(kinds, |kind| *kind, download, upload).collect(),
            DepthCopyEncoder::Convert => kinds.iter().enumerate()
                .filter(|(_, k)| k.convert()).map(|(at, _)| (at, DepthCopyPhase::Convert)).collect(),
        }).collect()
    }

    #[test]
    fn depth_sync_round_encoders_off_are_one_per_phase() {
        for phases in round_phase_lists() {
            let encoders = round_encoders(phases, false);
            assert_eq!(encoders.len(), phases.len(), "{phases:?}");
            for (encoder, phase) in encoders.iter().zip(phases) {
                let expected = match phase {
                    DepthCopyPhase::Download => DepthCopyEncoder::Blit { download: true, upload: false },
                    DepthCopyPhase::Convert => DepthCopyEncoder::Convert,
                    DepthCopyPhase::Upload => DepthCopyEncoder::Blit { download: false, upload: true },
                };
                assert_eq!(*encoder, expected, "{phases:?}");
            }
        }
    }

    #[test]
    fn depth_sync_opt_fuses_only_raw_rounds() {
        use DepthCopyPhase::*;
        for phases in round_phase_lists() {
            let fused = round_encoders(phases, true);
            if phases == [Download, Upload] {
                assert_eq!(fused, [DepthCopyEncoder::Blit { download: true, upload: true }]);
            } else {
                // A compute pass between downloads and uploads keeps its blits apart.
                assert_eq!(fused, round_encoders(phases, false), "{phases:?}");
            }
        }
    }

    /// Bit-exact: the fused encoder issues exactly the commands of the two
    /// encoders it replaces, in the same order, for every round the
    /// scratch plan makes; every upload follows its own download and reads
    /// the scratch range that download alone wrote.
    #[test]
    fn depth_sync_opt_fused_stream_matches_split_stream() {
        let sizes = [(1920u32, 1080u32, 4u32), (960, 540, 4), (1920, 1080, 1), (480, 270, 4), (1, 1, 4), (4097, 3, 1)];
        // Caps from one round per copy up to all copies in one round.
        for cap in [1u64, 2 << 20, 9 << 20, DEPTH_SCRATCH_CAP] {
            let mut scratch = DepthScratch::with_cap(cap);
            let layouts: Vec<_> = sizes.iter().map(|&(w, h, bpp)| scratch.reserve(w, h, bpp, DepthCopyKind::Raw)).collect();
            for round in 0..scratch.rounds() {
                let phases = scratch.phases(round);
                assert_eq!(phases, [DepthCopyPhase::Download, DepthCopyPhase::Upload]);
                let members: Vec<usize> = (0..sizes.len()).filter(|&i| layouts[i].round == round).collect();
                let kinds = vec![DepthCopyKind::Raw; members.len()];
                let split = round_stream(&kinds, round_encoders(phases, false));
                let fused = round_stream(&kinds, round_encoders(phases, true));
                assert_eq!(split.len(), 2);
                assert_eq!(fused.len(), 1);
                assert_eq!(fused[0], split.concat(), "cap {cap} round {round}");
                // Every member downloads once, then uploads once, after all downloads.
                let stream = &fused[0];
                assert_eq!(stream.len(), 2 * members.len());
                for (at, &(copy, phase)) in stream.iter().enumerate() {
                    let expected = if at < members.len() { DepthCopyPhase::Download } else { DepthCopyPhase::Upload };
                    assert_eq!((copy, phase), (at % members.len(), expected));
                }
                // Scratch ranges of a round's copies never overlap.
                let ranges: Vec<_> = members.iter().map(|&i| {
                    let (w, h, bpp) = sizes[i];
                    let row = (w * bpp).next_multiple_of(256);
                    assert_eq!(layouts[i].native_row, row);
                    // Raw copies upload from the range they download into.
                    assert_eq!((layouts[i].shadow_offset, layouts[i].shadow_row), (layouts[i].native_offset, row));
                    layouts[i].native_offset..layouts[i].native_offset + u64::from(row) * u64::from(h)
                }).collect();
                for (a, ra) in ranges.iter().enumerate() {
                    for rb in &ranges[a + 1..] {
                        assert!(ra.end <= rb.start || rb.end <= ra.start, "{ra:?} {rb:?}");
                    }
                }
            }
        }
    }

    /// Rounds with conversions keep their encoders and their streams.
    #[test]
    fn depth_sync_opt_keeps_conversion_rounds() {
        use DepthCopyKind::*;
        let kinds = [Raw, PackedBuffer, PackedToNative, PackedToShadow, Raw];
        let mut scratch = DepthScratch::default();
        for kind in kinds {
            scratch.reserve(64, 64, 4, kind);
        }
        let phases = scratch.phases(0);
        assert_eq!(phases, [DepthCopyPhase::Download, DepthCopyPhase::Convert, DepthCopyPhase::Upload]);
        assert_eq!(round_stream(&kinds, round_encoders(phases, true)), round_stream(&kinds, round_encoders(phases, false)));
        let stream = round_stream(&kinds, round_encoders(phases, true));
        // Downloads skip PackedToNative, uploads skip PackedToShadow, as before.
        assert_eq!(stream[0], [(0, DepthCopyPhase::Download), (1, DepthCopyPhase::Download), (3, DepthCopyPhase::Download), (4, DepthCopyPhase::Download)]);
        assert_eq!(stream[2], [(0, DepthCopyPhase::Upload), (1, DepthCopyPhase::Upload), (2, DepthCopyPhase::Upload), (4, DepthCopyPhase::Upload)]);
    }

    #[test]
    fn depth_sync_opt_counts_saved_blits() {
        use DepthCopyPhase::*;
        let _ = sync_opt::take_line(0);
        let raw: &[DepthCopyPhase] = &[Download, Upload];
        let convert: &[DepthCopyPhase] = &[Download, Convert, Upload];
        sync_opt::round(raw, round_encoders(raw, true));
        sync_opt::round(raw, round_encoders(raw, false));
        sync_opt::round(convert, round_encoders(convert, true));
        let line = sync_opt::take_line(7);
        assert!(line.starts_with("MetalDepthSyncOpt frame=7 on="), "{line}");
        assert!(line.ends_with(" depth_sync_rounds=3 depth_sync_raw_rounds=2 depth_sync_coalesced=1 \
            depth_sync_blits=5 depth_sync_converts=1 depth_sync_blits_saved=1"), "{line}");
        assert!(sync_opt::take_line(8).ends_with("depth_sync_blits_saved=0"));

        // Partial failure (one test: the counters are global): only the
        // encoders recorded before the failure count.
        let fail_at = |n: usize| {
            let mut seen = 0;
            move |_: DepthCopyEncoder| if seen == n { Err(()) } else { seen += 1; Ok(()) }
        };
        // The fused encoder fails: nothing recorded, nothing saved.
        let (recorded, result) = encode_round(round_encoders(raw, true), fail_at(0));
        assert_eq!((recorded, result), (&[][..], Err(())));
        sync_opt::round(raw, recorded);
        // The split upload fails: one download blit recorded.
        let (recorded, result) = encode_round(round_encoders(raw, false), fail_at(1));
        assert_eq!((recorded, result), (&[DepthCopyEncoder::Blit { download: true, upload: false }][..], Err(())));
        sync_opt::round(raw, recorded);
        // A conversion round fails at its upload: download + convert recorded.
        let (recorded, result) = encode_round(round_encoders(convert, true), fail_at(2));
        assert_eq!(recorded.len(), 2);
        assert!(result.is_err());
        sync_opt::round(convert, recorded);
        let line = sync_opt::take_line(9);
        assert!(line.ends_with(" depth_sync_rounds=3 depth_sync_raw_rounds=2 depth_sync_coalesced=0 \
            depth_sync_blits=2 depth_sync_converts=1 depth_sync_blits_saved=0"), "{line}");
    }

    #[test]
    fn depth_sync_encode_round_records_all_or_a_prefix() {
        for phases in round_phase_lists() {
            for fused in [false, true] {
                let encoders = round_encoders(phases, fused);
                let mut order = Vec::new();
                let (recorded, result) = encode_round(encoders, |e| { order.push(e); Ok::<(), ()>(()) });
                assert_eq!((recorded, result, order.as_slice()), (encoders, Ok(()), encoders));
                for fail in 0..encoders.len() {
                    let mut tried = 0;
                    let (recorded, result) = encode_round(encoders, |_| {
                        tried += 1;
                        if tried > fail { Err(fail) } else { Ok(()) }
                    });
                    assert_eq!((recorded, result), (&encoders[..fail], Err(fail)), "{phases:?} {fused}");
                    // Encoding stops at the failure.
                    assert_eq!(tried, fail + 1);
                }
            }
        }
    }

    /// The encoder total of a synchronization (overrun check and trace)
    /// is what the rounds record: fused raw rounds count one encoder each.
    #[test]
    fn depth_sync_encoder_total_counts_fused_rounds() {
        use super::super::metal_submit_plan::depth_sync_overruns;
        // Two raw rounds.
        let mut raw = DepthScratch::with_cap(1 << 20);
        raw.reserve(512, 512, 4, DepthCopyKind::Raw);
        raw.reserve(512, 512, 4, DepthCopyKind::Raw);
        assert_eq!(raw.rounds(), 2);
        assert_eq!((raw.encoders(false), raw.encoders(true)), (4, 2));
        assert!(depth_sync_overruns(raw.encoders(false)));
        assert!(!depth_sync_overruns(raw.encoders(true)), "2 fused encoders do not overrun");
        // A conversion round keeps its three; a raw round next to it fuses.
        let mut mixed = DepthScratch::with_cap(1 << 20);
        mixed.reserve(256, 256, 4, DepthCopyKind::Raw);
        mixed.reserve(1024, 1024, 4, DepthCopyKind::PackedBuffer);
        assert_eq!(mixed.rounds(), 2);
        assert_eq!((mixed.encoders(false), mixed.encoders(true)), (5, 4));
        // The total equals the sum of what every round records.
        for scratch in [&raw, &mixed] {
            for fused in [false, true] {
                let recorded: usize = (0..scratch.rounds())
                    .map(|round| encode_round(round_encoders(scratch.phases(round), fused), |_| Ok::<(), ()>(())).0.len())
                    .sum();
                assert_eq!(recorded, scratch.encoders(fused));
            }
        }
    }

    #[test]
    fn depth_sparse_defaults_on() {
        assert_eq!(DepthSparse::parse(None), DepthSparse::On);
        assert_eq!(DepthSparse::parse(Some(" ON ")), DepthSparse::On);
        assert_eq!(DepthSparse::parse(Some("compare")), DepthSparse::Compare);
        for off in ["0", "", "off"] {
            assert_eq!(DepthSparse::parse(Some(off)), DepthSparse::Off, "{off:?}");
        }
    }

    #[test]
    fn depth_levers_default_on_and_allow_compare() {
        assert_eq!(Lever::parse(None), Lever::On);
        assert_eq!(Lever::parse(Some("1")), Lever::On);
        assert_eq!(Lever::parse(Some("on")), Lever::On);
        assert_eq!(Lever::parse(Some("0")), Lever::On);
        assert_eq!(Lever::parse(Some("off")), Lever::On);
        assert_eq!(Lever::parse(Some("compare")), Lever::Compare);
    }

    fn xorshift(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }

    /// Step 1b: a texture whose flag ([`any_dirty`] over its planes) is clear
    /// has no subresource that needs a copy in either direction, through
    /// plane creation, every kind of write, unresolved writes and exits.
    #[test]
    fn a_texture_flagged_clean_needs_no_copy() {
        let (levels, slices) = (3u16, 2u16);
        let mut planes: [Option<DepthPlaneState>; 2] = [None, None];
        let mut exits = DepthExits::default();
        let mut next = xorshift(0x2545_f491_4f6c_dd1d);
        let flag = |planes: &[Option<DepthPlaneState>; 2]| any_dirty(planes.iter().flatten());
        assert!(!flag(&planes), "no plane: nothing to copy");
        let mut clean_seen = 0;
        for step in 0..20_000 {
            let r = next();
            let plane = (r & 1) as usize;
            let level = ((r >> 1) % u64::from(levels)) as u16;
            let slice = ((r >> 8) % u64::from(slices)) as u16;
            match (r >> 16) % 24 {
                0 => {
                    if planes[plane].is_none() {
                        planes[plane] = Some(DepthPlaneState::with_extent(levels, slices));
                        assert!(flag(&planes), "step {step}: a new plane is dirty");
                    }
                }
                1 => planes[plane].as_mut().map_or((), |p| p.set(level, slice, DepthFreshness::Native)),
                2 => planes[plane].as_mut().map_or((), |p| p.set(level, slice, DepthFreshness::Shadow)),
                3..=20 => planes[plane].as_mut().map_or((), |p| p.set(level, slice, DepthFreshness::Both)),
                21 | 22 => {
                    if let Some(p) = planes[plane].as_mut() {
                        p.mark_fallback(level, slice, (r >> 24) & 1 == 0, exits.last(7), exits.now());
                    }
                }
                _ => exits.exit(7),
            }
            if !flag(&planes) {
                clean_seen += 1;
                for p in planes.iter().flatten() {
                    for l in 0..levels {
                        for sl in 0..slices {
                            for to in [DepthFreshness::Native, DepthFreshness::Shadow] {
                                assert!(!p.needs_copy(l, sl, to, exits.last(7)), "step {step}: flagged clean, needs a copy");
                            }
                        }
                    }
                }
            }
        }
        assert!(clean_seen > 100, "the walk reached clean textures ({clean_seen})");
    }

    /// Step 2b: the bulk-merged read runs give every barrier decision the set
    /// gives, through merges and barriers.
    #[test]
    fn shadow_order_by_runs_decides_like_the_set() {
        let key = |r: u64| DepthSubresource { texture: r % 5, level: ((r >> 4) % 3) as u16, slice: ((r >> 8) % 2) as u16, plane: ((r >> 12) & 1) as usize };
        let mut set = ShadowOrdering::with_lever(Lever::Compare);
        let mut runs = ShadowOrdering::with_lever(Lever::parse(None));
        let mut next = xorshift(0x9e37_79b9_7f4a_7c15);
        let (mut barriers, mut merges) = (0, 0);
        for step in 0..20_000 {
            let r = next();
            let reads: BTreeSet<_> = (0..(r % 40)).map(|i| key(next().wrapping_add(i))).collect();
            let writes: BTreeSet<_> = (0..u64::from((r >> 8) % 6 == 0)).map(|i| key(next().wrapping_add(i))).collect();
            let a = set.needs_barrier(reads.iter(), writes.iter());
            let b = runs.needs_barrier(reads.iter(), writes.iter());
            assert_eq!(a, b, "step {step}");
            if a {
                barriers += 1;
                set.ordered();
                runs.ordered();
            }
            set.accessed(reads.iter(), writes.iter());
            runs.accessed(reads.iter(), writes.iter());
            merges += usize::from(runs.runs.is_empty() && !runs.merged.is_empty());
        }
        assert!(barriers > 100 && merges > 100, "barriers {barriers}, merges {merges}");
    }

    #[test]
    fn plan_counts_are_listed_in_declaration_order() {
        for (index, count) in plan_counts::COUNTS.into_iter().enumerate() {
            assert_eq!(count as usize, index, "{count:?}");
        }
        plan_counts::pass(3, 300, 2, 1);
        assert!(plan_counts::mismatch());
        assert!(!plan_counts::mismatch());
        let line = plan_counts::take_line(9, "compare");
        assert!(line.starts_with("MetalDepthPlan frame=9 mode=compare syncs=0"), "{line}");
        assert!(line.contains(" pass_shadow=300 ") && line.contains(" pass_shadow_over256=1 ") && line.contains(" mismatch=2 "), "{line}");
        assert!(line.ends_with(" mismatch_run=2"), "{line}");
    }

    #[test]
    fn dirty_plan_is_on_unless_turned_off() {
        assert_eq!(DirtyPlan::parse(None), DirtyPlan::On);
        assert_eq!(DirtyPlan::parse(Some("0")), DirtyPlan::Off);
        assert_eq!(DirtyPlan::parse(Some("")), DirtyPlan::Off);
        assert_eq!(DirtyPlan::parse(Some("1")), DirtyPlan::On);
        assert_eq!(DirtyPlan::parse(Some(" ON")), DirtyPlan::On);
        assert_eq!(DirtyPlan::parse(Some("compare")), DirtyPlan::Compare);
    }

    /// The clean count, against a full scan after every change any caller
    /// can make: native, shadow and both-sides writes, writes through
    /// unresolved slots (exact or not, before and after exits), on keys
    /// inside and outside the plane.
    #[test]
    fn a_plane_is_clean_exactly_when_every_subresource_is() {
        let (levels, slices) = (3u16, 2u16);
        let mut state = DepthPlaneState::with_extent(levels, slices);
        let mut exits = DepthExits::default();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let scan = |state: &DepthPlaneState| {
            (0..levels).all(|level| (0..slices).all(|slice| state.clean_at((level, slice))))
        };
        assert!(state.dirty(), "a new plane is fresh on the native side only");
        for step in 0..20_000 {
            let r = next();
            let level = (r % 4) as u16; // 3 is outside the plane
            let slice = ((r >> 8) % 3) as u16; // 2 is outside the plane
            match (r >> 16) % 6 {
                0 => state.set(level, slice, DepthFreshness::Native),
                1 => state.set(level, slice, DepthFreshness::Shadow),
                2 | 3 => state.set(level, slice, DepthFreshness::Both),
                4 => {
                    state.mark_fallback(level, slice, (r >> 24) & 1 == 0, exits.last(7), exits.now());
                }
                _ => exits.exit(7),
            }
            let clean = (0..levels).flat_map(|l| (0..slices).map(move |s| (l, s))).filter(|&k| state.clean_at(k)).count();
            assert_eq!(state.clean as usize, clean, "step {step}");
            assert_eq!(state.dirty(), !scan(&state), "step {step}");
            for l in 0..levels {
                for s in 0..slices {
                    if !state.dirty() {
                        for to in [DepthFreshness::Native, DepthFreshness::Shadow] {
                            assert!(!state.needs_copy(l, s, to, exits.last(7)), "step {step}: a clean plane needs no copy");
                        }
                    }
                }
            }
        }
        assert!(DepthPlaneState::default().dirty(), "an unknown extent is always dirty");
    }

    #[test]
    fn native_flag_is_on_unless_turned_off() {
        for off in ["0", " 0 ", "off", "OFF", "false"] {
            assert_eq!(NativeFlag::parse(Some(off)), NativeFlag::Off, "{off:?}");
        }
        for on in [None, Some(""), Some("1"), Some(" ON "), Some("true"), Some("2")] {
            assert_eq!(NativeFlag::parse(on), NativeFlag::On, "{on:?}");
        }
        assert_eq!(NativeFlag::parse(Some("Compare")), NativeFlag::Compare);
        assert_eq!([NativeFlag::Off, NativeFlag::On, NativeFlag::Compare].map(NativeFlag::name), ["off", "on", "compare"]);
    }

    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG`: the shadow-fresh and waiting counts
    /// against a full scan after every change any caller can make, on keys
    /// inside and outside the plane; and a plane whose native flag is clear
    /// has no key, anywhere, that a native request copies, whatever the exit.
    #[test]
    fn a_native_clean_plane_needs_no_copy_to_the_native_side() {
        let (levels, slices) = (3u16, 2u16);
        let mut state = DepthPlaneState::with_extent(levels, slices);
        let mut exits = DepthExits::default();
        let mut next = xorshift(0x51ad_0e5e_ed00_0001);
        assert!(!state.native_dirty(), "a new plane is fresh on the native side");
        let (mut native_clean, mut native_dirty, mut native_copies) = (0, 0, 0);
        for step in 0..40_000 {
            let r = next();
            let level = (r % 4) as u16; // 3 is outside the plane
            let slice = ((r >> 8) % 3) as u16; // 2 is outside the plane
            // Mostly copies into sync, so the walk reaches native-clean planes
            // (~8k of 40k steps) as often as waiting writes and shadow-fresh keys.
            match (r >> 16) % 24 {
                0 => state.set(level, slice, DepthFreshness::Native),
                1 => state.set(level, slice, DepthFreshness::Shadow),
                2 | 3 => {
                    state.mark_fallback(level, slice, (r >> 24) & 1 == 0, exits.last(7), exits.now());
                }
                4 => exits.exit(7),
                _ => state.set(level, slice, DepthFreshness::Both),
            }
            let shadow_fresh = state.freshness.values().filter(|&&f| f == DepthFreshness::Shadow).count();
            let waiting = state.fallback.values().filter(|at| at.is_some()).count();
            assert_eq!((state.shadow_fresh as usize, state.waiting as usize), (shadow_fresh, waiting), "step {step}");
            assert_eq!(state.native_dirty(), shadow_fresh + waiting != 0, "step {step}");
            let any_copy = (0..4).any(|l| (0..3).any(|s| {
                [None, Some(0), exits.last(7), Some(exits.now() + 1), Some(u64::MAX)]
                    .into_iter().any(|exit| state.needs_copy(l, s, DepthFreshness::Native, exit))
            }));
            if state.native_dirty() {
                native_dirty += 1;
                native_copies += usize::from(any_copy);
            } else {
                native_clean += 1;
                assert!(!any_copy, "step {step}: native flag clear, a native request needs a copy");
                // The plane flag is a superset: a native-clean plane may still be dirty.
            }
            assert_eq!(any_native_dirty([&state]), state.native_dirty());
        }
        assert!(native_clean > 100 && native_dirty > 100 && native_copies > 100,
            "clean {native_clean}, dirty {native_dirty}, with a copy {native_copies}");
    }

    #[test]
    fn dir_flags_are_off_unless_turned_on() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2")] {
            assert_eq!(DirFlags::parse(off), DirFlags::Off, "{off:?}");
        }
        for on in ["1", " ON ", "on", "true"] {
            assert_eq!(DirFlags::parse(Some(on)), DirFlags::On, "{on:?}");
        }
        assert_eq!(DirFlags::parse(Some("Compare")), DirFlags::Compare);
        assert_eq!([DirFlags::Off, DirFlags::On, DirFlags::Compare].map(DirFlags::name), ["off", "on", "compare"]);
    }

    /// `VICTORY_METAL_DEPTH_DIR_FLAGS`: the kept count against a full scan
    /// after every change any caller can make, on keys inside and outside the
    /// plane; a plane clean toward the shadow side has no key inside its
    /// extent that a shadow request copies; and `looks` off is the old test.
    #[test]
    fn a_shadow_clean_plane_needs_no_copy_to_the_shadow_side() {
        let (levels, slices) = (3u16, 2u16);
        let mut state = DepthPlaneState::with_extent(levels, slices);
        let mut exits = DepthExits::default();
        let mut next = xorshift(0x5ad0_77ee_d1f1_a9c3);
        assert!(state.shadow_dirty(), "a new plane is fresh on the native side only");
        let (mut clean, mut dirty) = (0, 0);
        for step in 0..40_000 {
            let r = next();
            let level = (r % 4) as u16; // 3 is outside the plane
            let slice = ((r >> 8) % 3) as u16; // 2 is outside the plane
            match (r >> 16) % 24 {
                0 => state.set(level, slice, DepthFreshness::Native),
                1..=3 => state.set(level, slice, DepthFreshness::Shadow),
                4 | 5 => {
                    state.mark_fallback(level, slice, (r >> 24) & 1 == 0, exits.last(7), exits.now());
                }
                6 => exits.exit(7),
                _ => state.set(level, slice, DepthFreshness::Both),
            }
            let kept = state.freshness.keys().filter(|&&(l, s)| l < levels && s < slices).count();
            assert_eq!(state.kept as usize, kept, "step {step}");
            let native_only = (0..levels).any(|l| (0..slices).any(|s| state.freshness((l, s)) == DepthFreshness::Native));
            assert_eq!(state.shadow_dirty(), native_only, "step {step}");
            assert_eq!(any_shadow_dirty([&state]), state.shadow_dirty());
            if state.shadow_dirty() {
                dirty += 1;
            } else {
                clean += 1;
                for l in 0..levels {
                    for s in 0..slices {
                        assert!(!state.needs_copy(l, s, DepthFreshness::Shadow, exits.last(7)), "step {step}: shadow-clean plane needs a copy");
                    }
                }
            }
            for l in 0..4 {
                for s in 0..3 {
                    for to in [DepthFreshness::Native, DepthFreshness::Shadow] {
                        assert_eq!(state.looks(l, s, to, false), state.dirty() || !state.covers(l, s), "step {step}: off is the old test");
                    }
                }
            }
        }
        assert!(clean > 100 && dirty > 100, "clean {clean}, dirty {dirty}");
        assert!(DepthPlaneState::default().shadow_dirty(), "an unknown extent is always dirty toward the shadow side");
        assert!(DepthPlaneState::with_extent(3, 0).shadow_dirty(), "an empty extent is always dirty toward the shadow side");
    }

    /// `VICTORY_METAL_DEPTH_DIR_FLAGS`: the plan by planes with directional
    /// flags (`on`) and without (`off`) plans exactly the copies of the full
    /// lookup, in the same order, for request runs of both sides, through
    /// plane creation, native/shadow/both writes, unresolved writes (exact
    /// or not), exits, partial mips and slices, keys outside the extent and
    /// texture eviction/re-creation. The model keeps the texture flag as
    /// `MetalTexture::note_depth_planes` does and decides runs as
    /// `DepthUavSync::plan_copies` does.
    #[test]
    fn directional_plan_matches_the_full_plan() {
        struct Texture {
            planes: [Option<DepthPlaneState>; 2],
            mips: u32,
            slices: u32,
            /// `depth_shadow_dirty`.
            shadow_flag: bool,
        }
        impl Texture {
            fn new(mips: u32, slices: u32) -> Self {
                Self { planes: [None, None], mips, slices, shadow_flag: false }
            }
            fn note(&mut self) {
                self.shadow_flag = any_shadow_dirty(self.planes.iter().flatten());
            }
        }
        type Key = (usize, DepthSubresource, DepthFreshness);
        fn plan(textures: &[Texture], runs: &[Vec<DepthSubresource>], to: DepthFreshness, exits: &DepthExits, mode: Option<bool>, skipped: &mut (u64, u64)) -> Vec<Key> {
            let mut out = Vec::new();
            for (index, run) in runs.iter().enumerate() {
                let texture = &textures[index];
                let exit = exits.last(index);
                let Some(directional) = mode else {
                    // The full lookup: every key of a plane.
                    for key in run {
                        if let Some(plane) = &texture.planes[key.plane]
                            && plane.needs_copy(key.level, key.slice, to, exit)
                        {
                            out.push((index, *key, to));
                        }
                    }
                    continue;
                };
                if directional && to == DepthFreshness::Shadow && !texture.shadow_flag
                    && run.iter().all(|key| texture_covers(texture.mips, texture.slices, key))
                {
                    skipped.0 += 1;
                    continue;
                }
                for key in run {
                    if let Some(plane) = &texture.planes[key.plane] {
                        if plane.looks(key.level, key.slice, to, directional) {
                            if plane.needs_copy(key.level, key.slice, to, exit) {
                                out.push((index, *key, to));
                            }
                        } else if directional && plane.looks(key.level, key.slice, to, false) {
                            skipped.1 += 1;
                        }
                    }
                }
            }
            out
        }
        // Mixed shapes: single, mipped, arrays, mipped arrays.
        let shapes = [(1u32, 1u32), (4, 1), (1, 6), (3, 2)];
        let mut textures: Vec<Texture> = shapes.iter().map(|&(m, s)| Texture::new(m, s)).collect();
        let mut exits = DepthExits::default();
        let mut next = xorshift(0xd1f1_a95e_0c0f_fee1);
        let (mut skipped, mut copies, mut shadow_clean_runs) = ((0u64, 0u64), 0usize, 0usize);
        for step in 0..30_000 {
            let r = next();
            let index = (r % textures.len() as u64) as usize;
            let texture = &mut textures[index];
            let plane = ((r >> 3) & 1) as usize;
            // One past the extent now and then: outside the plane.
            let level = ((r >> 4) % u64::from(texture.mips + 1)) as u16;
            let slice = ((r >> 10) % u64::from(texture.slices + 1)) as u16;
            match (r >> 16) % 32 {
                0 | 1 => {
                    if texture.planes[plane].is_none() {
                        texture.planes[plane] = Some(DepthPlaneState::with_extent(
                            u16::try_from(texture.mips).unwrap_or(0),
                            u16::try_from(texture.slices).unwrap_or(0),
                        ));
                        // A new plane is dirty toward the shadow side.
                        texture.shadow_flag = true;
                        assert!(any_shadow_dirty(texture.planes.iter().flatten()), "step {step}");
                    }
                }
                2 => {
                    // Evicted and made again: no planes, flags clear.
                    let (m, s) = (texture.mips, texture.slices);
                    *texture = Texture::new(m, s);
                }
                3..=5 => {
                    if let Some(p) = texture.planes[plane].as_mut() {
                        p.set(level, slice, DepthFreshness::Native);
                        texture.note();
                    }
                }
                6..=8 => {
                    if let Some(p) = texture.planes[plane].as_mut() {
                        p.set(level, slice, DepthFreshness::Shadow);
                        texture.note();
                    }
                }
                9 | 10 => {
                    if let Some(p) = texture.planes[plane].as_mut() {
                        p.mark_fallback(level, slice, (r >> 24) & 1 == 0, exits.last(index), exits.now());
                        texture.note();
                    }
                }
                11 => exits.exit(index),
                _ => {
                    // Copies into sync, by whole planes now and then, so
                    // planes reach every mix of clean and partial.
                    if let Some(p) = texture.planes[plane].as_mut() {
                        if (r >> 28).is_multiple_of(4) {
                            for l in 0..texture.mips as u16 {
                                for s in 0..texture.slices as u16 {
                                    p.set(l, s, DepthFreshness::Both);
                                }
                            }
                        } else {
                            p.set(level, slice, DepthFreshness::Both);
                        }
                        texture.note();
                    }
                }
            }
            // The flag the texture keeps is the planes' state.
            for texture in &textures {
                let planes_dirty = any_shadow_dirty(texture.planes.iter().flatten());
                assert_eq!(texture.shadow_flag, planes_dirty, "step {step}");
            }
            // A request: per texture a sorted run of random keys (some outside).
            let mut runs: Vec<Vec<DepthSubresource>> = Vec::new();
            for (index, texture) in textures.iter().enumerate() {
                let n = next() % 6;
                let keys: BTreeSet<DepthSubresource> = (0..n).map(|_| {
                    let k = next();
                    let outside = k.is_multiple_of(16);
                    DepthSubresource {
                        texture: index as u64,
                        level: (k >> 4) as u16 % texture.mips as u16 + if outside { texture.mips as u16 } else { 0 },
                        slice: (k >> 12) as u16 % texture.slices as u16,
                        plane: ((k >> 20) & 1) as usize,
                    }
                }).collect();
                runs.push(keys.into_iter().collect());
            }
            for to in [DepthFreshness::Native, DepthFreshness::Shadow] {
                let full = plan(&textures, &runs, to, &exits, None, &mut (0, 0));
                let off = plan(&textures, &runs, to, &exits, Some(false), &mut (0, 0));
                let on = plan(&textures, &runs, to, &exits, Some(true), &mut skipped);
                assert_eq!(off, full, "step {step}: plan by planes, flags off, to {to:?}");
                assert_eq!(on, full, "step {step}: plan by planes, flags on, to {to:?}");
                copies += full.len();
                if to == DepthFreshness::Shadow {
                    shadow_clean_runs += textures.iter().filter(|t| !t.shadow_flag && t.planes.iter().any(Option::is_some)).count();
                }
            }
        }
        assert!(copies > 1000, "copies {copies}");
        assert!(skipped.0 > 1000 && skipped.1 > 1000, "runs skipped {}, keys skipped {}", skipped.0, skipped.1);
        assert!(shadow_clean_runs > 1000, "shadow-clean textures with planes {shadow_clean_runs}");
    }

    #[test]
    fn intersect_sorted_keeps_the_common_handles_in_order() {
        let mut out = vec![99];
        intersect_sorted(&[], &[1, 2], &mut out);
        assert!(out.is_empty());
        intersect_sorted(&[1, 3, 5, 7, 9], &[0, 3, 4, 5, 9, 10], &mut out);
        assert_eq!(out, [3, 5, 9]);
        let mut next = xorshift(0x1234_5678_9abc_def1);
        for _ in 0..2000 {
            let set = |next: &mut dyn FnMut() -> u64| -> Vec<u64> {
                let n = next() % 20;
                (0..n).map(|_| next() % 32).collect::<BTreeSet<_>>().into_iter().collect()
            };
            let (a, b) = (set(&mut next), set(&mut next));
            intersect_sorted(&a, &b, &mut out);
            let want: Vec<u64> = a.iter().copied().filter(|h| b.contains(h)).collect();
            assert_eq!(out, want, "{a:?} {b:?}");
        }
    }

    #[test]
    fn native_flag_counts_line_lists_every_count_and_resets() {
        let _guard = native_flag_counts::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = native_flag_counts::take_line(0, "on");
        for (index, count) in native_flag_counts::COUNTS.into_iter().enumerate() {
            assert_eq!(count as usize, index, "{count:?}");
        }
        native_flag_counts::add(native_flag_counts::Count::SkippedRuns, 3);
        native_flag_counts::add(native_flag_counts::Count::SkippedSubresources, 40);
        let line = native_flag_counts::take_line(5, "on");
        assert!(line.starts_with("MetalDepthNativeFlag frame=5 mode=on native_skipped_runs="), "{line}");
        assert!(line.ends_with(" native_mismatch=0"), "{line}");
        let again = native_flag_counts::take_line(6, "on");
        assert_eq!(again, "MetalDepthNativeFlag frame=6 mode=on native_skipped_runs=0 native_skipped_subresources=0 native_narrowed_textures=0 native_mismatch=0");
    }

    #[test]
    fn native_depth_writes_invalidate_only_the_written_subresource() {
        let mut state = DepthPlaneState::default();
        for (level, slice) in [(0, 0), (1, 0), (0, 1)] {
            assert!(state.needs_copy(level, slice, DepthFreshness::Shadow, None));
            state.set(level, slice, DepthFreshness::Both);
        }
        state.set(0, 1, DepthFreshness::Native);
        assert!(!state.needs_copy(0, 0, DepthFreshness::Shadow, None));
        assert!(!state.needs_copy(1, 0, DepthFreshness::Shadow, None));
        assert!(state.needs_copy(0, 1, DepthFreshness::Shadow, None));
        state.set(0, 1, DepthFreshness::Both);
        assert!(!state.needs_copy(0, 1, DepthFreshness::Shadow, None));
    }

    /// One subresource of resource 7 through a run of accesses: `F` a
    /// shadow write through an unresolved slot, `W` one through a resolved
    /// slot, `X` the title's exit from UNORDERED_ACCESS, `R` a native read.
    /// Returns the native reads that copied the shadow first.
    fn fallback_run(exact: bool, run: &str) -> Vec<usize> {
        use DepthFreshness::*;
        let mut state = DepthPlaneState::default();
        state.set(0, 0, Both);
        let mut exits = DepthExits::default();
        let mut copied = Vec::new();
        for (at, access) in run.chars().enumerate() {
            match access {
                'F' => { state.mark_fallback(0, 0, exact, exits.last(7), exits.now()); }
                'W' => state.set(0, 0, Shadow),
                'X' => exits.exit(7),
                'R' => if state.needs_copy(0, 0, Native, exits.last(7)) {
                    state.set(0, 0, Both);
                    copied.push(at);
                },
                _ => unreachable!(),
            }
        }
        copied
    }

    #[test]
    fn unresolved_writes_without_an_exit_copy_only_by_default() {
        // A heap-wide writer between native readers of a texture it never
        // had in UNORDERED_ACCESS: each read copied before, none now.
        assert_eq!(fallback_run(false, "FRFRFR"), [1, 3, 5]);
        assert!(fallback_run(true, "FRFRFR").is_empty());
    }

    #[test]
    fn an_exit_after_an_unresolved_write_copies_at_the_next_native_read() {
        assert_eq!(fallback_run(true, "FFXRR"), [3]);
        assert_eq!(fallback_run(false, "FFXRR"), [3]);
        // An exit before the write ends an earlier interval.
        assert!(fallback_run(true, "XFR").is_empty());
    }

    #[test]
    fn a_write_waiting_past_an_exit_survives_a_later_unresolved_write() {
        // The first write was real (its texture left UNORDERED_ACCESS after
        // it); the second, after the exit, cannot hide it.
        assert_eq!(fallback_run(true, "FXFR"), [3]);
        assert_eq!(fallback_run(true, "FXFXR"), [4]);
    }

    #[test]
    fn resolved_writes_copy_without_an_exit_in_both_modes() {
        for exact in [false, true] {
            assert_eq!(fallback_run(exact, "WR"), [1]);
            assert_eq!(fallback_run(exact, "FWR"), [2]);
            assert_eq!(fallback_run(exact, "WFR"), [2]);
        }
    }

    #[test]
    fn an_unresolved_write_of_a_stale_shadow_makes_it_fresh_at_once() {
        use DepthFreshness::*;
        let mut state = DepthPlaneState::default();
        let exits = DepthExits::default();
        assert_eq!(state.mark_fallback(0, 0, true, None, exits.now()), FallbackMark::Marked);
        assert!(state.needs_copy(0, 0, Native, None));
        assert!(state.fallback_only(0, 0));
        assert_eq!(state.mark_fallback(0, 0, true, None, exits.now()), FallbackMark::Unchanged);
        state.set(0, 0, Both);
        assert!(!state.fallback_only(0, 0));
        assert_eq!(state.mark_fallback(0, 0, true, None, exits.now()), FallbackMark::Deferred);
        assert_eq!(state.mark_fallback(0, 0, true, None, exits.now()), FallbackMark::Unchanged);
        assert_eq!(state.mark_fallback(1, 0, false, None, exits.now()), FallbackMark::Marked);
    }

    #[test]
    fn legacy_exits_leave_unordered_access_or_with_exact_tracking_common() {
        const UAV: u32 = 0x8;
        const SRV: u32 = 0x40 | 0x80;
        const DEPTH_READ: u32 = 0x20;
        assert!(legacy_uav_exit(UAV, SRV));
        assert!(legacy_uav_exit(UAV | 0x100, DEPTH_READ));
        assert!(!legacy_uav_exit(SRV, UAV));
        assert!(!legacy_uav_exit(UAV, UAV | SRV));
        assert!(!legacy_uav_exit(SRV, DEPTH_READ));
        assert!(!legacy_uav_exit(0, UAV));
        assert!(legacy_uav_exit(0, SRV));
    }

    #[test]
    fn exits_of_one_resource_leave_another_waiting() {
        use DepthFreshness::*;
        let mut state = DepthPlaneState::default();
        state.set(0, 0, Both);
        let mut exits = DepthExits::default();
        state.mark_fallback(0, 0, true, exits.last(7), exits.now());
        exits.exit(8);
        assert!(!state.needs_copy(0, 0, Native, exits.last(7)));
        let before = depth_state_generation();
        exits.exit(7);
        assert!(depth_state_generation() > before, "an exit can make a clean request dirty");
        assert!(state.needs_copy(0, 0, Native, exits.last(7)));
        assert!(!state.needs_copy(0, 0, Shadow, exits.last(7)));
    }

    #[test]
    fn depth_state_changes_advance_the_generation() {
        let mut state = DepthPlaneState::default();
        for (level, freshness) in [(0, DepthFreshness::Shadow), (0, DepthFreshness::Both), (0, DepthFreshness::Native), (1, DepthFreshness::Both)] {
            let before = depth_state_generation();
            state.set(level, 0, freshness);
            assert!(depth_state_generation() > before);
        }
        let before = depth_state_generation();
        drop(state);
        assert!(depth_state_generation() > before);
    }

    #[test]
    fn a_clean_request_holds_only_for_the_same_request_and_generation() {
        let key = |slice| DepthSubresource { texture: 4, level: 0, slice, plane: 0 };
        let request = [(key(0), 0x40, DepthFreshness::Native), (key(1), 0x40, DepthFreshness::Shadow)];
        let mut clean = CleanDepthRequest::default();
        assert!(!clean.holds(7, request));
        assert!(!clean.holds(0, []));
        clean.remember(7, request);
        assert!(clean.holds(7, request));
        assert!(!clean.holds(8, request), "a depth state changed");
        assert!(!clean.holds(7, request[..1].iter().copied()), "fewer subresources");
        assert!(!clean.holds(7, request.iter().copied().chain([(key(2), 0x40, DepthFreshness::Native)])));
        assert!(!clean.holds(7, [request[0], (key(1), 0x40, DepthFreshness::Native)]), "another side");
        assert!(!clean.holds(7, [request[0], (key(1), 0x80, DepthFreshness::Shadow)]), "another texture");
        clean.forget();
        assert!(!clean.holds(7, request));
    }

    #[test]
    fn shadow_depth_reaches_its_native_receiver_once() {
        let mut state = DepthPlaneState::default();
        state.set(0, 1, DepthFreshness::Shadow);
        let mut copies = 0;
        for pass in 0..8_184 {
            let slice = u16::from(pass >= 8_000);
            if state.needs_copy(0, slice, DepthFreshness::Native, None) {
                state.set(0, slice, DepthFreshness::Both);
                copies += 1;
            }
        }
        assert_eq!(copies, 1);
        assert!(state.needs_copy(0, 0, DepthFreshness::Shadow, None));
        assert!(!state.needs_copy(0, 1, DepthFreshness::Shadow, None));
    }

    #[test]
    fn only_a_native_read_of_a_written_shadow_ends_the_pass() {
        let depth = DepthSubresource {
            texture: 3,
            level: 0,
            slice: 1,
            plane: 0,
        };
        let unrelated = DepthSubresource { slice: 2, ..depth };
        let mut pass = DepthPass::default();
        pass.writes.insert(depth, ());
        for _ in 0..8_184 {
            let mut next = DepthPass::default();
            next.native.insert(unrelated, ());
            next.shadow.insert(depth, ());
            assert!(pass.try_extend(next));
        }
        let mut consumer = DepthPass::default();
        consumer.native.insert(depth, ());
        assert!(!pass.try_extend(consumer));
        assert_eq!(pass.native.keys().copied().collect::<Vec<_>>(), [unrelated]);
    }

    #[test]
    fn shadow_hazards_order_only_overlapping_accesses() {
        let first = DepthSubresource {
            texture: 1,
            level: 0,
            slice: 2,
            plane: 0,
        };
        let other_plane = DepthSubresource { plane: 1, ..first };
        let mut ordering = ShadowOrdering::default();
        ordering.accessed([&first], []);
        assert!(!ordering.needs_barrier([&first], []));
        assert!(!ordering.needs_barrier([], [&other_plane]));
        assert!(ordering.needs_barrier([], [&first]));
        ordering.ordered();
        ordering.accessed([], [&first]);
        assert!(ordering.needs_barrier([&first], []));
        assert!(ordering.needs_barrier([], [&first]));
        ordering.ordered();
        assert!(!ordering.needs_barrier([&first], []));
    }

    #[test]
    fn raw_depth_batch_uses_disjoint_scratch_ranges_in_two_blit_encoders() {
        let mut scratch = DepthScratch::default();
        assert_eq!(scratch.phases(0), []);
        assert_eq!(scratch.encoders(false), 0);
        let first = scratch.reserve(65, 3, 4, DepthCopyKind::Raw);
        let second = scratch.reserve(17, 2, 4, DepthCopyKind::Raw);
        assert_eq!((first.native_offset, first.shadow_offset), (0, 0));
        assert_eq!(first.native_row, 512);
        assert_eq!((second.native_offset, second.shadow_offset), (1536, 1536));
        assert_eq!(second.native_row, 256);
        assert_eq!(scratch.bytes(), 2048);
        assert_eq!(
            scratch.phases(0),
            [DepthCopyPhase::Download, DepthCopyPhase::Upload]
        );
        assert_eq!((scratch.rounds(), scratch.encoders(false)), (1, 2));
    }

    #[test]
    fn packed_depth_batch_keeps_all_copies_disjoint_in_three_encoders() {
        let mut scratch = DepthScratch::default();
        let raw = scratch.reserve(512, 512, 4, DepthCopyKind::Raw);
        let mut end = raw.native_offset + u64::from(raw.native_row) * 512;
        for _ in 0..8_184 {
            let copy = scratch.reserve(257, 3, 4, DepthCopyKind::PackedBuffer);
            assert_eq!(copy.native_row, 1280);
            assert_eq!(copy.shadow_row, 768);
            assert_eq!(copy.native_offset, end);
            assert_eq!(copy.shadow_offset, end + 3840);
            end = copy.shadow_offset + 2304;
        }
        let raw = scratch.reserve(64, 1, 4, DepthCopyKind::Raw);
        assert_eq!((raw.native_offset, raw.shadow_offset), (end, end));
        assert_eq!(scratch.bytes(), end + 256);
        assert_eq!(
            scratch.phases(0),
            [
                DepthCopyPhase::Download,
                DepthCopyPhase::Convert,
                DepthCopyPhase::Upload
            ]
        );
        assert_eq!((scratch.rounds(), scratch.encoders(false)), (1, 3));
    }

    /// Every round's copies, as `[start, end)` scratch ranges.
    fn ranges(copy: &DepthCopyLayout, height: u32) -> Vec<(u64, u64)> {
        let native = (copy.native_offset, copy.native_offset + u64::from(copy.native_row) * u64::from(height));
        if copy.shadow_offset == copy.native_offset {
            vec![native]
        } else {
            let shadow = (copy.shadow_offset, copy.shadow_offset + u64::from(copy.shadow_row) * u64::from(height));
            vec![native, shadow]
        }
    }

    fn assert_rounds_disjoint(scratch: &DepthScratch, copies: &[(DepthCopyLayout, u32)]) {
        let mut rounds = vec![Vec::new(); scratch.rounds()];
        for (copy, height) in copies {
            rounds[copy.round].extend(ranges(copy, *height));
        }
        for (round, mut ranges) in rounds.into_iter().enumerate() {
            assert!(!ranges.is_empty(), "round {round} has no copy");
            ranges.sort_unstable();
            assert_eq!(ranges[0].0, 0, "round {round} reuses the scratch from its start");
            for pair in ranges.windows(2) {
                assert!(pair[0].1 <= pair[1].0, "round {round} overlaps: {pair:?}");
            }
            assert!(ranges.last().unwrap().1 <= scratch.bytes());
        }
    }

    #[test]
    fn a_large_depth_batch_runs_in_rounds_within_the_scratch_cap() {
        let mut scratch = DepthScratch::default();
        let mut copies = Vec::new();
        // 8,184 packed 1024x1024 subresources: 6 MiB each, 48 GiB in one buffer.
        for _ in 0..8_184 {
            copies.push((scratch.reserve(1024, 1024, 4, DepthCopyKind::PackedBuffer), 1024));
        }
        assert!(scratch.bytes() <= DEPTH_SCRATCH_CAP, "{}", scratch.bytes());
        assert_eq!(scratch.bytes(), 60 << 20);
        assert_eq!(scratch.rounds(), 8_184usize.div_ceil(10));
        assert!(copies.windows(2).all(|w| w[0].0.round <= w[1].0.round));
        assert_rounds_disjoint(&scratch, &copies);
        for round in 0..scratch.rounds() {
            assert_eq!(scratch.phases(round).len(), 3);
        }
        assert_eq!(scratch.encoders(false), 3 * scratch.rounds());

        // Raw copies only need two encoders a round.
        let mut raw = DepthScratch::default();
        let copies: Vec<_> = (0..8_184).map(|_| (raw.reserve(2048, 2048, 4, DepthCopyKind::Raw), 2048)).collect();
        assert_eq!((raw.bytes(), raw.rounds()), (64 << 20, 2_046));
        assert_rounds_disjoint(&raw, &copies);
        assert_eq!(raw.phases(7), [DepthCopyPhase::Download, DepthCopyPhase::Upload]);
    }

    #[test]
    fn an_oversized_copy_runs_alone_and_rounds_track_their_own_conversions() {
        let mut scratch = DepthScratch::with_cap(1 << 20);
        let small = scratch.reserve(256, 256, 4, DepthCopyKind::Raw); // 256 KiB
        let huge = scratch.reserve(1024, 1024, 4, DepthCopyKind::PackedBuffer); // 6 MiB > cap
        let after = scratch.reserve(256, 256, 4, DepthCopyKind::Raw);
        let copies = [(small, 256), (huge, 1024), (after, 256)];
        assert_eq!(copies.each_ref().map(|(c, _)| c.round), [0, 1, 2]);
        assert_eq!(scratch.bytes(), 6 << 20, "only the one oversized copy exceeds the cap");
        assert_rounds_disjoint(&scratch, &copies);
        assert_eq!(scratch.phases(0).len(), 2);
        assert_eq!(scratch.phases(1).len(), 3);
        assert_eq!(scratch.phases(2).len(), 2);
        assert_eq!(scratch.phases(3), []);
        assert_eq!(scratch.encoders(false), 7);
    }

    #[test]
    fn direct_depth16_rounds_only_encode_the_native_blit() {
        for (kind, phases) in [
            (DepthCopyKind::PackedToNative, [DepthCopyPhase::Convert, DepthCopyPhase::Upload]),
            (DepthCopyKind::PackedToShadow, [DepthCopyPhase::Download, DepthCopyPhase::Convert]),
        ] {
            let mut scratch = DepthScratch::default();
            let layout = scratch.reserve(1706, 960, 4, kind);
            assert_eq!(scratch.bytes(), u64::from(layout.native_row) * 960);
            assert_eq!(scratch.phases(0), phases);
            assert_eq!(scratch.encoders(false), 2);
            assert!(kind.direct_shadow());
        }
    }

    #[test]
    fn depth_transfer_plan_preserves_mixed_planes_and_stale_aliases() {
        use DepthCopyKind::*;
        use DepthCopyPhase::*;
        use DepthFreshness::*;

        // Values are the raw uint bits of each plane, including the 16-bit UAV.
        let key = |texture, level, slice, plane| DepthSubresource { texture, level, slice, plane };
        let packed_return = key(1, 0, 0, 0);
        let packed_clear = key(2, 0, 0, 0);
        let stencil = key(1, 0, 0, 1);
        let mip = key(3, 1, 0, 0);
        let slice = key(3, 0, 1, 0);
        let fresh = key(4, 0, 0, 0);
        let fallback = key(5, 0, 0, 0);
        let raw_depth = key(6, 0, 0, 0);

        let mut state: BTreeMap<_, DepthPlaneState> = BTreeMap::new();
        for (k, side) in [(packed_return, Shadow), (stencil, Shadow), (mip, Shadow), (fresh, Both), (fallback, Shadow)] {
            state.entry((k.texture, k.plane)).or_default().set(k.level, k.slice, side);
        }
        // A native clear invalidates an earlier shadow value for this texture.
        let clear_state = state.entry((packed_clear.texture, packed_clear.plane)).or_default();
        clear_state.set(0, 0, Shadow);
        clear_state.set(0, 0, Native);

        let float = |v: f32| v.to_bits();
        let unpack = |v: u32| float(v as f32 / 65535.0);
        let pack = |v: u32| (f32::from_bits(v).clamp(0.0, 1.0) * 65535.0).round_ties_even() as u32;
        // Two guest aliases resolve to the same native depth subresource.
        let requested = [
            (packed_return, (Native, PackedToNative, 4, float(0.0), 32768)),
            (packed_return, (Native, PackedToNative, 4, float(0.0), 32768)),
            (packed_clear, (Shadow, PackedToShadow, 4, float(1.0), 0)),
            (stencil, (Native, Raw, 1, 0, 0xa5)),
            (mip, (Native, PackedToNative, 4, float(0.0), 0x1234)),
            (slice, (Shadow, PackedToShadow, 4, unpack(0xbeef), 0)),
            (fresh, (Native, Raw, 4, float(0.5), float(0.5))),
            (fallback, (Native, PackedBuffer, 4, float(0.0), 0x5678)),
            (raw_depth, (Shadow, Raw, 2, 0xfedc, 0)),
        ].into_iter().collect::<BTreeMap<_, _>>();

        let mut scratch = DepthScratch::default();
        let mut copies = Vec::new();
        for (&key, &(to, kind, bpp, native, shadow)) in &requested {
            let plane = state.entry((key.texture, key.plane)).or_default();
            if plane.needs_copy(key.level, key.slice, to, None) {
                let layout = scratch.reserve(1, 1, bpp, kind);
                copies.push((key, to, kind, layout, native, shadow));
            }
        }
        assert_eq!(copies.len(), 7);
        assert_eq!(scratch.phases(0), [Download, Convert, Upload]);
        let mut buffer = BTreeMap::new();
        let mut results = BTreeMap::new();
        let mut blits = 0;
        for &phase in scratch.phases(0) {
            for (key, to, kind, layout, native, shadow) in &mut copies {
                if !kind.includes(phase) {
                    continue;
                }
                let to_native = *to == Native;
                match phase {
                    Download => {
                        let (offset, value) = if to_native { (layout.shadow_offset, *shadow) } else { (layout.native_offset, *native) };
                        buffer.insert(offset, value);
                        blits += 1;
                    }
                    Convert => {
                        if to_native {
                            let value = if kind.direct_shadow() { *shadow } else { buffer[&layout.shadow_offset] };
                            buffer.insert(layout.native_offset, unpack(value));
                        } else {
                            let value = pack(buffer[&layout.native_offset]);
                            if kind.direct_shadow() {
                                *shadow = value;
                            } else {
                                buffer.insert(layout.shadow_offset, value);
                            }
                        }
                    }
                    Upload => {
                        if to_native {
                            *native = buffer[&layout.native_offset];
                        } else {
                            *shadow = buffer[&layout.shadow_offset];
                        }
                        blits += 1;
                    }
                }
                results.insert(*key, (*native, *shadow));
            }
        }
        assert_eq!(blits, 10); // four packed shadow blits removed from fourteen
        assert_eq!(results[&packed_return], (unpack(32768), 32768));
        assert_eq!(results[&packed_clear], (float(1.0), 65535));
        assert_eq!(results[&stencil], (0xa5, 0xa5));
        assert_eq!(results[&mip], (unpack(0x1234), 0x1234));
        assert_eq!(results[&slice], (unpack(0xbeef), 0xbeef));
        assert_eq!(results[&fallback], (unpack(0x5678), 0x5678));
        assert_eq!(results[&raw_depth], (0xfedc, 0xfedc));
        assert!(!results.contains_key(&fresh));

        for (key, _, _, _, _, _) in copies {
            let plane = state.get_mut(&(key.texture, key.plane)).unwrap();
            plane.set(key.level, key.slice, Both);
            assert!(!plane.needs_copy(key.level, key.slice, Native, None));
            assert!(!plane.needs_copy(key.level, key.slice, Shadow, None));
        }

        // Every packed UAV bit pattern survives a normalized native round trip.
        for bits in 0..=65535 {
            assert_eq!(pack(unpack(bits)), bits);
        }
    }

    fn image_program(words: &[u32]) -> victory_shader::NativeProgram {
        use victory_shader::native::{HwStage, RootParam, RootType, StageIo};
        victory_shader::NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 256,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 9,
                slot: 2,
            }],
            used: Vec::new(),
            io: StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        }
    }

    #[test]
    fn shader_image_slots_distinguish_reads_and_writes() {
        let shader = image_program(&[
            0xBE82_0309, // s_mov_b32 s2, s9 (table base)
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0401,
            0xFA00_0020, // s_load_dwordx8 s[16:23], s[2:3], 32
            0xF000_1700,
            0x0004_0D06, // image_load
            0xF40C_0401,
            0xFA00_0040, // s_load_dwordx8 s[16:23], s[2:3], 64
            0xF020_1700,
            0x0004_0D06, // image_store
            0xBF81_0000, // s_endpgm
        ]);
        let mut slots = DepthImageSlots::empty();
        slots.add(&image_bindings(&[shader]), |root, slot| {
            assert_eq!(root, victory_shader::native::RootType::Table);
            assert_eq!(slot, 2);
            10 * 32
        });
        assert_eq!(slots.reads, Some(vec![11, 12]));
        assert_eq!(slots.writes, Some(vec![12]));
    }

    #[test]
    fn missing_atomic_site_falls_back_even_with_duplicate_tracked_stores() {
        use victory_shader::{ir, resource, structure};

        let shader = image_program(&[
            0xBE82_0309, // s_mov_b32 s2, s9 (table base)
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0401,
            0xFA00_0020, // s_load_dwordx8 s[16:23], s[2:3], 32
            0xF020_1700,
            0x0004_0D06, // image_store at byte offset 16
            0xF044_1700,
            0x0004_0D06, // image_atomic_add at byte offset 24
            0xBF81_0000, // s_endpgm
        ]);
        let ir = ir::build(&shader.code, shader.wave64, shader.vgprs).unwrap();
        let lanes = structure::structure(&ir).unwrap();
        let mut resources = resource::track(&ir, &shader.layout, shader.stage, Some(&lanes)).unwrap();
        let mut slots = DepthImageSlots::empty();
        slots.add(&image_bindings(std::slice::from_ref(&shader)), |_, _| 0);
        assert_eq!(slots.writes, Some(vec![1]));

        resources.descriptors.retain(|d| {
            let (block, inst) = d.site;
            ir.blocks[block].insts[inst].machine.offset == 16
        });
        resources.descriptors.push(resources.descriptors[0].clone());
        let mut bindings = ImageBindings {
            reads: Some(Vec::new()),
            writes: Some(Vec::new()),
            write_kinds: DepthWriteKinds::D2,
        };
        bindings.add_tracked_images(&shader, &ir, &resources, [16, 24].into());
        slots.add(&bindings, |_, _| 0);
        assert_eq!(slots.reads, Some(vec![1]));
        assert_eq!(slots.writes, None);
    }

    #[test]
    fn gpu_computed_reads_fall_back_without_marking_depth_uavs_written() {
        let shader = image_program(&[
            0xBE82_0309, // s_mov_b32 s2, s9 (table base)
            0xBE83_0380, // s_mov_b32 s3, 0
            0x7E08_0504, // v_readfirstlane_b32 s4, v4
            0xF40C_0401,
            0x0800_0000, // s_load_dwordx8 s[16:23], s[2:3], s4
            0xF000_1700,
            0x0004_0D06, // image_load
            0xBF81_0000, // s_endpgm
        ]);
        let mut slots = DepthImageSlots::empty();
        slots.add(&image_bindings(&[shader]), |_, _| 0);
        assert_eq!(slots.reads, None);
        assert_eq!(slots.writes, Some(vec![]));
    }

    #[test]
    fn gpu_computed_writes_keep_the_image_dimension_across_shader_stages() {
        let writer = |dimension: u32| image_program(&[
            0xBE82_0309, // s_mov_b32 s2, s9 (table base)
            0xBE83_0380, // s_mov_b32 s3, 0
            0x7E08_0504, // v_readfirstlane_b32 s4, v4
            0xF40C_0401,
            0x0800_0000, // s_load_dwordx8 s[16:23], s[2:3], s4
            0xF020_1700 | (dimension << 3),
            0x0004_0D06, // image_store
            0xBF81_0000, // s_endpgm
        ]);
        let mut slots = DepthImageSlots::empty();
        slots.add(&image_bindings(&[writer(1)]), |_, _| 0);
        assert_eq!(slots.writes, None);
        assert_eq!(slots.write_kinds, DepthWriteKinds::D2);
        slots.add(&image_bindings(&[writer(5)]), |_, _| 0);
        assert!(slots.write_kinds.includes(DepthWriteKinds::D2));
        assert!(slots.write_kinds.includes(DepthWriteKinds::D2_ARRAY));
        assert!(!slots.write_kinds.includes(DepthWriteKinds::OTHER));
        slots.add(&ImageBindings::default(), |_, _| 0);
        assert_eq!(slots.write_kinds, DepthWriteKinds::ALL);
    }

    #[test]
    fn depth_sync_l2_is_on_unless_turned_off() {
        for on in [None, Some("1"), Some(" 1 "), Some("")] {
            assert!(sync_l2_switch(on), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "false"] {
            assert!(!sync_l2_switch(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn an_attachment_plane_asks_native_only_when_its_pass_loads_it() {
        use AttachmentSkip::{Omitted, Undefined};
        let load = AttachmentPlane::default();
        let clear = AttachmentPlane { cleared: true, undefined: false };
        let dont_care = AttachmentPlane { cleared: false, undefined: true };
        // A clear never asks, a clear over a discard neither, with the switch on or off.
        for l2 in [false, true] {
            assert_eq!(attachment_native_loads(l2, false, [clear, clear]), ([false; 2], [None; 2]));
            let cleared_discard = AttachmentPlane { cleared: true, undefined: true };
            assert_eq!(attachment_native_loads(l2, false, [cleared_discard, load]).0, [false, true]);
        }
        // Off: every plane that does not clear asks, dropped or undefined.
        assert_eq!(attachment_native_loads(false, false, [load, load]), ([true; 2], [None; 2]));
        assert_eq!(attachment_native_loads(false, true, [load, load]), ([true; 2], [None; 2]));
        assert_eq!(attachment_native_loads(false, false, [dont_care, dont_care]), ([true; 2], [None; 2]));
        // On: a loaded plane still asks.
        assert_eq!(attachment_native_loads(true, false, [load, load]), ([true; 2], [None; 2]));
        // A dropped attachment asks for neither plane.
        assert_eq!(attachment_native_loads(true, true, [load, load]), ([false; 2], [Some(Omitted); 2]));
        // Depth and stencil apart: an undefined depth plane leaves the loaded stencil asking.
        assert_eq!(attachment_native_loads(true, false, [dont_care, load]), ([false, true], [Some(Undefined), None]));
        assert_eq!(attachment_native_loads(true, false, [load, dont_care]), ([true, false], [None, Some(Undefined)]));
        assert_eq!(attachment_native_loads(true, false, [clear, dont_care]), ([false, false], [None, Some(Undefined)]));
    }

    #[test]
    fn depth_l2_counts_only_skips_that_saved_a_copy() {
        assert_eq!(sync_l2_counts::note(AttachmentSkip::Omitted, 0), 0);
        assert_eq!(
            sync_l2_counts::format_line(3, 1, (3 << 20) | (1 << 19)),
            "[vm-depth-l2] depth_sync_skipped_req_l5=3 depth_sync_skipped_req_dontcare=1 depth_sync_skipped_req_mb=3.5"
        );
        // Other tests may count too: only growth is certain.
        let before = sync_l2_counts::line();
        assert!(sync_l2_counts::note(AttachmentSkip::Undefined, 1 << 20) >= 1);
        assert_ne!(sync_l2_counts::line(), before);
    }

    /// A content model of one depth texture (2 mips x 2 slices x depth and
    /// stencil) under random title streams: shadow (UAV) writes and reads,
    /// discards, and render passes that clear, load or `DontCare`-load each
    /// plane, write it or not, sample it through a native view, or drop the
    /// attachment (L5). Copies follow [`DepthPlaneState::needs_copy`] of
    /// what the pass asks: [`attachment_native_loads`] and its native views.
    /// With `VICTORY_METAL_DEPTH_SYNC_L2` on or off, every real read sees
    /// the value the title last wrote (or anything after a discard), and on
    /// never copies more than off.
    #[test]
    fn depth_sync_l2_never_reads_stale_depth_or_stencil() {
        use DepthFreshness::{Both, Native, Shadow};

        #[derive(Clone, Copy, Default)]
        struct Content {
            native: u32,
            shadow: u32,
            /// What the title last wrote; `None` after a discard.
            truth: Option<u32>,
        }

        struct Model {
            planes: [DepthPlaneState; 2],
            content: BTreeMap<(usize, u16, u16), Content>,
            next: u32,
            copies: u64,
        }

        impl Model {
            fn new() -> Self {
                let mut content = BTreeMap::new();
                for plane in 0..2 {
                    for level in 0..2 {
                        for slice in 0..2 {
                            content.insert((plane, level, slice), Content { truth: Some(0), ..Content::default() });
                        }
                    }
                }
                Self { planes: [DepthPlaneState::with_extent(2, 2), DepthPlaneState::with_extent(2, 2)], content, next: 0, copies: 0 }
            }

            fn value(&mut self) -> u32 {
                self.next += 1;
                self.next
            }

            /// A synchronization asking `to` for one subresource.
            fn sync(&mut self, at: (usize, u16, u16), to: DepthFreshness) {
                let (plane, level, slice) = at;
                if self.planes[plane].needs_copy(level, slice, to, None) {
                    let c = self.content.get_mut(&at).unwrap();
                    if to == Native { c.native = c.shadow } else { c.shadow = c.native }
                    self.planes[plane].set(level, slice, Both);
                    self.copies += 1;
                }
            }

            fn check(&self, at: (usize, u16, u16), seen: u32, what: &str, step: usize) {
                let truth = self.content[&at].truth;
                assert!(truth.is_none_or(|truth| truth == seen), "step {step}: {what} of {at:?} saw {seen}, title wrote {truth:?}");
            }
        }

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rand = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        for stream in 0..400 {
            let ops: Vec<[u64; 8]> = (0..60).map(|_| std::array::from_fn(|_| rand(1 << 16))).collect();
            let mut copies = [0; 2];
            for (l2, total) in [false, true].into_iter().zip(&mut copies) {
                let mut m = Model::new();
                for (step, op) in ops.iter().enumerate() {
                    let (level, slice) = ((op[1] % 2) as u16, (op[2] % 2) as u16);
                    let plane = (op[3] % 2) as usize;
                    let at = (plane, level, slice);
                    match op[0] % 5 {
                        // A compute shader writes the subresource through its shadow.
                        0 => {
                            m.sync(at, Shadow);
                            let v = m.value();
                            let c = m.content.get_mut(&at).unwrap();
                            c.shadow = v;
                            c.truth = Some(v);
                            m.planes[plane].set(level, slice, Shadow);
                        }
                        // A compute shader reads it through its shadow.
                        1 => {
                            m.sync(at, Shadow);
                            m.check(at, m.content[&at].shadow, "shadow read", step);
                        }
                        // A discard leaves it undefined.
                        2 => m.content.get_mut(&at).unwrap().truth = None,
                        // A render pass binding the subresource.
                        _ => {
                            let bit = |n: u32| (op[4] >> n) & 1 == 1;
                            // L5 drops only an attachment no draw or clear touches.
                            let omitted = bit(0) && bit(1);
                            let planes: [AttachmentPlane; 2] = std::array::from_fn(|p| AttachmentPlane {
                                cleared: !omitted && (op[5] >> p) & 3 == 0,
                                // The tile plan loads DontCare only after a discard.
                                undefined: m.content[&(p, level, slice)].truth.is_none(),
                            });
                            let writes: [bool; 2] = std::array::from_fn(|p| !omitted && (op[6] >> p) & 1 == 1);
                            let views: [bool; 2] = std::array::from_fn(|p| (op[7] >> p) & 3 == 0);
                            let (loads, skips) = attachment_native_loads(l2, omitted, planes);
                            for (p, ((&load, skip), &view)) in loads.iter().zip(skips).zip(&views).enumerate() {
                                assert!(!load || skip.is_none());
                                if load || view {
                                    m.sync((p, level, slice), Native);
                                }
                            }
                            for (p, (plane, &view)) in planes.iter().zip(&views).enumerate() {
                                let at = (p, level, slice);
                                if !omitted && !plane.cleared && !plane.undefined {
                                    m.check(at, m.content[&at].native, "attachment load", step);
                                }
                                if view {
                                    m.check(at, m.content[&at].native, "native view read", step);
                                }
                            }
                            for (p, (plane, &write)) in planes.iter().zip(&writes).enumerate() {
                                let at = (p, level, slice);
                                if omitted {
                                    continue;
                                }
                                if plane.cleared || write {
                                    let v = m.value();
                                    let c = m.content.get_mut(&at).unwrap();
                                    c.native = v;
                                    c.truth = Some(v);
                                    m.planes[p].set(level, slice, Native);
                                } else if plane.undefined {
                                    // DontCare load, then a store of whatever the tiles held.
                                    let v = m.value();
                                    m.content.get_mut(&at).unwrap().native = v;
                                }
                            }
                        }
                    }
                }
                // Everything the title wrote is still readable on both sides.
                for at in m.content.keys().copied().collect::<Vec<_>>() {
                    m.sync(at, Native);
                    m.check(at, m.content[&at].native, "final native read", usize::MAX);
                    m.sync(at, Shadow);
                    m.check(at, m.content[&at].shadow, "final shadow read", usize::MAX);
                }
                *total = m.copies;
            }
            assert!(copies[1] <= copies[0], "stream {stream}: on copied {} > off {}", copies[1], copies[0]);
        }
    }

    /// The transitions one at a time: a dropped attachment over a stale
    /// native leaves the copy to the next pass that loads, a native write
    /// (clear) makes the shadow stale, and other mips, slices and the
    /// stencil plane keep their own state.
    #[test]
    fn a_skipped_attachment_copy_waits_for_the_next_loading_pass() {
        use DepthFreshness::{Both, Native, Shadow};
        let mut depth = DepthPlaneState::with_extent(2, 2);
        let stencil = DepthPlaneState::with_extent(2, 2);
        let load = AttachmentPlane::default();
        // A compute pass writes mip 0 slice 0 through its shadow.
        depth.set(0, 0, Shadow);
        // An L5 pass on it asks for nothing: the native stays stale.
        let (loads, skips) = attachment_native_loads(true, true, [load, load]);
        assert_eq!((loads, skips), ([false; 2], [Some(AttachmentSkip::Omitted); 2]));
        assert!(depth.needs_copy(0, 0, Native, None));
        // The next pass that loads the plane copies it.
        let (loads, _) = attachment_native_loads(true, false, [load, load]);
        assert!(loads[0] && depth.needs_copy(0, 0, Native, None));
        depth.set(0, 0, Both);
        assert!(!depth.needs_copy(0, 0, Native, None) && !depth.needs_copy(0, 0, Shadow, None));
        // A clear writes the native side; a shadow reader copies.
        depth.set(0, 0, Native);
        assert!(depth.needs_copy(0, 0, Shadow, None) && !depth.needs_copy(0, 0, Native, None));
        // Other mips and slices, and the stencil plane, are untouched by all of it.
        for (level, slice) in [(1, 0), (0, 1), (1, 1)] {
            assert!(!depth.needs_copy(level, slice, Native, None), "({level}, {slice})");
        }
        assert!(!stencil.needs_copy(0, 0, Native, None));
        // A partial write of mip 1 slice 1 is stale only there.
        depth.set(1, 1, Shadow);
        assert!(depth.needs_copy(1, 1, Native, None));
        assert!(!depth.needs_copy(1, 0, Native, None));
    }
}
