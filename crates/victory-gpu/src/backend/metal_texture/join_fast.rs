//! `VICTORY_METAL_JOIN_RESOLVE_FAST` (W12-142, default off): the depth join
//! of a command that repeats the previous one skips the hashing.
//!
//! Every draw and dispatch of an encoder joins its depth access into the
//! pass (`join_draw_depth`, `join_compute_depth`): one SipHash lookup of the
//! heap's views, two word-hash lookups of the submission's part ids, and in
//! the batch one lookup of the merged read part and one insert of the write
//! part. Consecutive commands of a pass almost always name the same heap and
//! the same depth slots (most name none), so the same parts:
//!
//! - [`ResolveMemo`]: the last few resolutions by their raw inputs (the view
//!   snapshot, heap handle, read and write slots by content, write kinds,
//!   write scope by address). A submission's part ids are a function of
//!   those inputs ([`DepthResolver::resolve_scoped_via`] keys its maps by
//!   them and never forgets an id), so an equal key has the same id.
//! - [`LastJoin`]: a batch's last join, kept while it left the writes as
//!   they were. Joining the same parts again with the writes unchanged finds
//!   the read part merged and disjoint from the writes and the write part
//!   seen: `extend_lean` changes nothing and joins. The repeat counts the
//!   same counters and returns `true` without the lookups. A settle or a
//!   replaced pass forgets it.
//!
//! `shadow`: the reference decides; every hit is checked against it (the
//! same id; a repeat that joins, leaves the batch as it was, write targets
//! included, and counts what [`DepthBatch::count_repeat`] counts).
//! `mismatch` on the `MetalJoinFast` line must stay 0.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::{DepthAccess, DepthAccessId, DepthBatch, JOIN_COUNTS, JoinCount, LeanMerge, MERGE_COUNTS, MERGED_WINDOW, MergeCount, MergeTarget, join_count, merge_count};
use super::super::metal_depth_sync::{DepthSubresource, DepthWriteKinds};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum JoinFast {
    Off,
    On,
    Shadow,
}

pub(crate) fn parse(value: Option<&str>) -> JoinFast {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on") => JoinFast::On,
        Some("shadow") => JoinFast::Shadow,
        _ => JoinFast::Off,
    }
}

pub(crate) fn mode() -> JoinFast {
    static MODE: OnceLock<JoinFast> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_JOIN_RESOLVE_FAST").ok().as_deref());
        if mode != JoinFast::Off {
            tracing::info!(?mode, "Metal: repeated depth joins skip the lookups (VICTORY_METAL_JOIN_RESOLVE_FAST)");
        }
        mode
    })
}

#[derive(Clone, Copy)]
pub(crate) enum Count {
    Resolves,
    ResolveHits,
    Extends,
    ExtendHits,
    Compared,
    Mismatch,
}

const COUNTS: [(Count, &str); 6] = [
    (Count::Resolves, "resolves"),
    (Count::ResolveHits, "resolve_hits"),
    (Count::Extends, "extends"),
    (Count::ExtendHits, "extend_hits"),
    (Count::Compared, "compared"),
    (Count::Mismatch, "mismatch"),
];

static TOTALS: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];

/// `shadow` always counts (its gate is `mismatch`); `on` under the frame
/// profile only.
fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match mode() {
        JoinFast::Off => false,
        JoinFast::On => super::frame_profile_on(),
        JoinFast::Shadow => true,
    })
}

pub(crate) fn count(count: Count, n: u64) {
    #[cfg(test)]
    THREAD_TOTALS.with(|totals| totals[count as usize].set(totals[count as usize].get() + n));
    if counting() {
        TOTALS[count as usize].fetch_add(n, Ordering::Relaxed);
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: this thread's counts, counted in every mode.
    static THREAD_TOTALS: [std::cell::Cell<u64>; COUNTS.len()] = const { [const { std::cell::Cell::new(0) }; COUNTS.len()] };
}

#[cfg(test)]
fn thread_count(count: Count) -> u64 {
    THREAD_TOTALS.with(|totals| totals[count as usize].get())
}

/// Counts a shadow comparison; `false` (and a WARN, the first few) when the
/// fast side differs from the reference.
pub(crate) fn compared(same: bool, what: &'static str) -> bool {
    count(Count::Compared, 1);
    if !same {
        count(Count::Mismatch, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(what, "Metal: a fast depth join differs from the reference (VICTORY_METAL_JOIN_RESOLVE_FAST=shadow)");
        }
    }
    same
}

/// A merge or join counter call: what `shadow` compares a repeat's counts by.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Counted {
    Merge(MergeCount, u64),
    Join(JoinCount, u64),
}

impl Counted {
    fn apply(self) {
        match self {
            Self::Merge(count, n) => merge_count(count, n),
            Self::Join(count, n) => join_count(count, n),
        }
    }
}

/// How many [`taped`] captures run, on any thread. Outside one a counter
/// call pays one relaxed load and no thread-local access.
static TAPING_ACTIVE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TAPE: RefCell<Option<Vec<Counted>>> = const { RefCell::new(None) };
}

/// Returns `true` when any [`taped`] capture is active on any thread.
#[inline]
pub(super) fn is_taping() -> bool {
    TAPING_ACTIVE.load(Ordering::Relaxed) != 0
}

/// Records a counter call while this thread runs [`taped`], whether or not
/// the counters count.
pub(super) fn tape(counted: Counted) {
    if TAPING_ACTIVE.load(Ordering::Relaxed) == 0 {
        return;
    }
    TAPE.with_borrow_mut(|tape| {
        if let Some(tape) = tape {
            tape.push(counted);
        }
    });
}

/// A [`taped`] capture: dropping it, by return or by unwind, puts back the
/// outer tape and ends the capture.
struct Capture {
    outer: Option<Vec<Counted>>,
}

impl Capture {
    fn start() -> Self {
        TAPING_ACTIVE.fetch_add(1, Ordering::Relaxed);
        Self { outer: TAPE.with_borrow_mut(|tape| tape.replace(Vec::new())) }
    }

    /// This capture's calls; the drop puts the outer tape back.
    fn finish(self) -> Vec<Counted> {
        TAPE.with_borrow_mut(Option::take).unwrap_or_default()
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let outer = self.outer.take();
        TAPE.with_borrow_mut(|tape| *tape = outer);
        TAPING_ACTIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Runs `f` and returns the counter calls it made on this thread. A tape
/// inside another keeps its calls from the outer one.
fn taped<R>(f: impl FnOnce() -> R) -> (R, Vec<Counted>) {
    let capture = Capture::start();
    let out = f();
    (out, capture.finish())
}

/// What `calls` add to each counter.
fn deltas(calls: &[Counted]) -> ([u64; MERGE_COUNTS.len()], [u64; JOIN_COUNTS.len()]) {
    let (mut merge, mut join) = ([0; MERGE_COUNTS.len()], [0; JOIN_COUNTS.len()]);
    for &counted in calls {
        match counted {
            Counted::Merge(count, n) => merge[count as usize] += n,
            Counted::Join(count, n) => join[count as usize] += n,
        }
    }
    (merge, join)
}

/// One `MetalJoinFast` line per present while the counters count.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn line(frame: u64) -> Option<String> {
    use std::fmt::Write;
    if !counting() {
        return None;
    }
    let mode = match mode() {
        JoinFast::Off => return None,
        JoinFast::On => "on",
        JoinFast::Shadow => "shadow",
    };
    let mut out = format!("MetalJoinFast frame={frame} mode={mode}");
    for (count, key) in COUNTS {
        let _ = write!(out, " {key}={}", TOTALS[count as usize].swap(0, Ordering::Relaxed));
    }
    Some(out)
}

/// What a resolution reads: `map` (the submission's view snapshot, by
/// address), the heap in it, the slots by content, the scope by address.
pub(crate) struct ResolveKey<'k, 'a, M, S> {
    pub(crate) map: &'a M,
    pub(crate) heap: Option<u64>,
    pub(crate) reads: Option<&'k [u32]>,
    pub(crate) writes: Option<&'k [u32]>,
    pub(crate) kinds: DepthWriteKinds,
    pub(crate) scope: Option<&'k S>,
}

impl<M, S> Clone for ResolveKey<'_, '_, M, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M, S> Copy for ResolveKey<'_, '_, M, S> {}

impl<M, S> ResolveKey<'_, '_, M, S> {
    fn same(&self, other: &Self) -> bool {
        std::ptr::eq(self.map, other.map)
            && self.heap == other.heap
            && self.kinds == other.kinds
            && self.scope.map(std::ptr::from_ref) == other.scope.map(std::ptr::from_ref)
            && same_slots(self.reads, other.reads)
            && same_slots(self.writes, other.writes)
    }
}

/// Slot lists by content (a command's own list, so the address rarely
/// matches; the content is what the part ids are keyed by).
fn same_slots(a: Option<&[u32]>, b: Option<&[u32]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => std::ptr::eq(a, b) || a == b,
        _ => false,
    }
}

const WAYS: usize = 4;

/// The last [`WAYS`] resolutions of a submission, by their raw inputs.
pub(crate) struct ResolveMemo<'k, 'a, M, S> {
    entries: [Option<(ResolveKey<'k, 'a, M, S>, DepthAccessId)>; WAYS],
    next: usize,
}

impl<M, S> Default for ResolveMemo<'_, '_, M, S> {
    fn default() -> Self {
        Self { entries: [const { None }; WAYS], next: 0 }
    }
}

impl<'k, 'a, M, S> ResolveMemo<'k, 'a, M, S> {
    pub(crate) fn get(&self, key: &ResolveKey<'k, 'a, M, S>) -> Option<DepthAccessId> {
        self.entries.iter().flatten().find(|(kept, _)| kept.same(key)).map(|&(_, id)| id)
    }

    pub(crate) fn put(&mut self, key: ResolveKey<'k, 'a, M, S>, id: DepthAccessId) {
        self.entries[self.next] = Some((key, id));
        self.next = (self.next + 1) % WAYS;
    }

    /// The memo's id for `key`, else `resolve`'s (kept). `shadow`: the
    /// reference resolves every time and decides; a hit is compared.
    pub(crate) fn resolve(&mut self, key: ResolveKey<'k, 'a, M, S>, mode: JoinFast, resolve: impl FnOnce() -> DepthAccessId) -> DepthAccessId {
        count(Count::Resolves, 1);
        if let Some(id) = self.get(&key) {
            count(Count::ResolveHits, 1);
            if mode != JoinFast::Shadow {
                return id;
            }
            let reference = resolve();
            compared(reference == id, "resolve");
            return reference;
        }
        let id = resolve();
        self.put(key, id);
        id
    }
}

/// A batch's last join: its parts, where its read part is in `reads`, and
/// the size of the writes it left (unchanged by it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LastJoin {
    reads: usize,
    writes: usize,
    attachment: Option<super::AttachedDepth>,
    at: usize,
    writes_len: usize,
}

/// What a join may change of a batch: a repeat must leave all of it. The
/// writes by content (a same-length write map can still differ); the
/// pending reads and read parts only grow, so their lengths say it.
#[derive(PartialEq, Eq, Debug)]
struct Shape {
    writes: Vec<(DepthSubresource, usize)>,
    resolved_writes: Vec<DepthSubresource>,
    reads: usize,
    pending: (usize, usize),
    runs: (usize, usize),
    read_parts: usize,
    disjoint_at: Option<Option<usize>>,
}

impl<T: MergeTarget> DepthBatch<T> {
    /// [`Self::try_extend`]; with `mode` on, a repeat of the last join
    /// ([`LastJoin`]) joins without the lookups.
    pub(crate) fn try_extend_fast(&mut self, next: DepthAccess<'_, T>, mode: JoinFast) -> bool {
        // Twins and the compared reference see every access: no shortcut.
        let plain = matches!(self.mode, LeanMerge::On | LeanMerge::Cheap)
            && self.twin.is_none() && self.sparse_twin.is_none() && self.reference.is_none();
        if mode == JoinFast::Off || !plain {
            self.last_join = None;
            return self.try_extend(next);
        }
        count(Count::Extends, 1);
        if mode == JoinFast::On && self.fast_path && next.extra_native.is_none() {
            if next.id == super::DepthAccessId::EMPTY && !self.reads.is_empty() {
                self.local_counts.empty_fast += 1;
                return true;
            }
            let mru_key = (next.id, next.attachment, self.pass.writes.len());
            if self.mru == Some(mru_key) || self.mru_prev == Some(mru_key) {
                self.local_counts.mru_hits += 1;
                return true;
            }
        }
        if let Some(last) = self.repeat_of(&next) {
            count(Count::ExtendHits, 1);
            if mode == JoinFast::Shadow {
                return self.shadow_repeat(next, last, Self::extend_lean);
            }
            self.repeat_counts(last.at, Counted::apply);
            return true;
        }
        let writes_before = self.pass.writes.len();
        let at = self.extend_lean_at(next);
        self.last_join = at.filter(|_| next.extra_native.is_none() && self.pass.writes.len() == writes_before).map(|at| LastJoin {
            reads: next.id.reads,
            writes: next.id.writes,
            attachment: next.attachment,
            at,
            writes_len: writes_before,
        });
        at.is_some()
    }

    /// The last join, if `next` repeats it and the batch's writes are as it
    /// left them (its read part still disjoint from them).
    fn repeat_of(&self, next: &DepthAccess<'_, T>) -> Option<LastJoin> {
        let last = self.last_join?;
        let repeat = next.extra_native.is_none()
            && last.reads == next.id.reads
            && last.writes == next.id.writes
            && last.attachment == next.attachment
            && self.pass.writes.len() == last.writes_len
            && self.reads.get(last.at).is_some_and(|merged| {
                merged.id == last.reads && merged.attachment == last.attachment && merged.disjoint_at == Some(last.writes_len)
            });
        repeat.then_some(last)
    }

    /// `shadow`: `extend` (the reference, [`Self::extend_lean`]) decides
    /// the repeat; it must join, leave the batch as it was and count what
    /// the fast path counts. A mismatch forgets the last join.
    fn shadow_repeat(&mut self, next: DepthAccess<'_, T>, last: LastJoin, extend: impl FnOnce(&mut Self, DepthAccess<'_, T>) -> bool) -> bool {
        self.flush_local_counts();
        let before = self.shape(last.at);
        let mut fast = Vec::new();
        self.repeat_counts(last.at, |counted| fast.push(counted));
        let (joined, reference) = taped(|| {
            let joined = extend(self, next);
            self.flush_local_counts();
            joined
        });
        let same = joined && self.shape(last.at) == before && deltas(&reference) == deltas(&fast);
        if !compared(same, "repeat") {
            self.last_join = None;
        }
        joined
    }

    /// The counters `extend_lean` counts for a repeat: a call, a read part
    /// and a write part merged again, nothing appended.
    fn repeat_counts(&self, at: usize, mut counted: impl FnMut(Counted)) {
        let cheap = self.mode == LeanMerge::Cheap;
        if cheap && !self.quiet {
            counted(Counted::Join(JoinCount::Calls, 1));
        }
        if self.quiet || (cheap && !self.counts_merge) {
            return;
        }
        counted(Counted::Merge(MergeCount::Calls, 1));
        counted(Counted::Merge(MergeCount::ReadsAgain, 1));
        if at + MERGED_WINDOW < self.reads.len() {
            counted(Counted::Merge(MergeCount::ReadsBeyondWindow, 1));
        }
        counted(Counted::Merge(MergeCount::WritesAgain, 1));
        counted(Counted::Merge(MergeCount::Appended, 0));
    }

    fn shape(&self, at: usize) -> Shape {
        Shape {
            writes: self.pass.writes.iter().map(|(&key, &target)| (key, target.id())).collect(),
            resolved_writes: self.pass.resolved_writes.iter().copied().collect(),
            reads: self.reads.len(),
            pending: (self.pending_native.len(), self.pending_shadow.len()),
            runs: (self.native_runs, self.shadow_runs),
            read_parts: self.read_parts.len(),
            disjoint_at: self.reads.get(at).map(|merged| merged.disjoint_at),
        }
    }

    #[cfg(test)]
    pub(crate) fn last_join(&self) -> Option<LastJoin> {
        self.last_join
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use super::super::{AttachedDepth, Build, DepthHeapView, DepthResolver, DepthTargetsOf, PassVec};
    use super::super::super::metal_depth_sync::DepthSubresource;
    use super::*;

    /// A depth view naming `slices` slices of `texture`'s `plane`.
    struct View {
        texture: u64,
        shadow: bool,
        plane: usize,
        slices: u16,
    }

    impl<'a> DepthHeapView<'a> for View {
        type Target = u64;

        fn shadow(&self) -> bool {
            self.shadow
        }

        fn write_kind(&self) -> DepthWriteKinds {
            if self.slices == 1 { DepthWriteKinds::D2 } else { DepthWriteKinds::D2_ARRAY }
        }

        fn add_targets(&'a self, targets: &mut DepthTargetsOf<u64>) {
            for slice in 0..self.slices {
                targets.insert(DepthSubresource { texture: self.texture, level: 0, slice, plane: self.plane }, self.texture);
            }
        }
    }

    type Heap = BTreeMap<u32, View>;
    type Heaps = HashMap<u64, Heap>;

    struct Command {
        heap: Option<u64>,
        reads: Option<Vec<u32>>,
        writes: Option<Vec<u32>>,
        kinds: DepthWriteKinds,
        attachment: Option<AttachedDepth>,
        extra: Option<DepthTargetsOf<u64>>,
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Two heaps of `views` views over `textures` textures; even textures
    /// are read natively, odd ones through shadows.
    fn heaps(views: u32, textures: u64) -> Heaps {
        (1..=2u64)
            .map(|handle| {
                let heap = (0..views)
                    .map(|slot| {
                        let texture = 0x100 + u64::from(slot) % textures;
                        (slot, View { texture, shadow: texture % 2 == 1, plane: (slot as usize / 7) % 2, slices: 1 + (slot % 3) as u16 })
                    })
                    .collect();
                (handle, heap)
            })
            .collect()
    }

    /// Commands as a frame has them: runs of repeats (most name no depth
    /// slot), mixed with whole-heap reads, slot reads, shadow writes,
    /// attachments, ambient reads and heapless commands.
    fn commands(rng: &mut Rng, n: usize, views: u32) -> Vec<Command> {
        let mut out: Vec<Command> = Vec::with_capacity(n);
        while out.len() < n {
            let slots = |rng: &mut Rng| -> Vec<u32> {
                let n = rng.below(3);
                (0..n).map(|_| rng.below(u64::from(views)) as u32).collect()
            };
            let heap = match rng.below(10) {
                0 => None,
                1 => Some(2),
                2 => Some(9), // not in the snapshot
                _ => Some(1),
            };
            let reads = match rng.below(6) {
                0 => None,
                1 | 2 => Some(slots(rng)),
                _ => Some(Vec::new()),
            };
            let writes = match rng.below(8) {
                0 => None,
                1 => Some(slots(rng)),
                _ => Some(Vec::new()),
            };
            let kinds = [DepthWriteKinds::NONE, DepthWriteKinds::D2, DepthWriteKinds::ALL][rng.below(3) as usize];
            let attached = rng.below(3) == 0;
            let (texture, slice) = (0x100 + rng.below(4), rng.below(2) as u16);
            let attachment = attached.then_some(AttachedDepth { texture, level: 0, slice });
            let ambient = rng.below(12) == 0;
            let texture = 0x100 + rng.below(6);
            let extra = ambient.then(|| [(DepthSubresource { texture, level: 0, slice: 0, plane: 0 }, texture)].into_iter().collect());
            let short = rng.below(4) == 0;
            let repeat = 1 + rng.below(if short { 2 } else { 40 }) as usize;
            // Some runs switch the attachment between commands of equal parts.
            let flicker = rng.below(5) == 0;
            for _ in 0..repeat.min(n - out.len()) {
                let attachment = if flicker && rng.below(2) == 0 { Some(AttachedDepth { texture: 0x101, level: 0, slice: 0 }) } else { attachment };
                // A command's own lists: equal content, other addresses.
                out.push(Command {
                    heap,
                    reads: reads.clone(),
                    writes: writes.clone(),
                    kinds,
                    attachment,
                    extra: extra.clone(),
                });
            }
        }
        out
    }

    type Snapshot = [Vec<(DepthSubresource, u64)>; 4];

    fn resolve<'c>(resolver: &mut DepthResolver<'c, u64>, heaps: &'c Heaps, cmd: &'c Command) -> DepthAccessId {
        let heap = cmd.heap.and_then(|handle| heaps.get_key_value(&handle)).map(|(&h, views)| (h, views));
        resolver.resolve_scoped_via(heap, cmd.reads.as_deref(), cmd.writes.as_deref(), cmd.kinds, None::<&()>, |_, _| true, &mut Build)
    }

    fn key<'c>(heaps: &'c Heaps, cmd: &'c Command) -> ResolveKey<'c, 'c, Heaps, ()> {
        ResolveKey { map: heaps, heap: cmd.heap, reads: cmd.reads.as_deref(), writes: cmd.writes.as_deref(), kinds: cmd.kinds, scope: None }
    }

    fn snapshot(batch: &mut DepthBatch<u64>) -> Snapshot {
        let pass = batch.settled();
        let resolved = pass.resolved_writes.iter().map(|&key| (key, 0)).collect();
        let [native, shadow] = [&pass.native, &pass.shadow].map(|map| map.iter().map(|(&k, &v)| (k, v)).collect());
        let writes = pass.writes.iter().map(|(&k, &v)| (k, v)).collect();
        [native, shadow, writes, resolved]
    }

    /// Splits `commands` into passes as the encoders do (a refused join ends
    /// the pass; the refused command opens the next) and returns, per pass,
    /// the commands it took and its settled maps, and every command's ids.
    fn passes<'c>(heaps: &'c Heaps, commands: &'c [Command], merge: LeanMerge, vec: PassVec, mode: JoinFast) -> (Vec<(usize, Snapshot)>, Vec<DepthAccessId>) {
        let mut resolver = DepthResolver::with_fast_ids(merge == LeanMerge::Cheap);
        let mut memo: ResolveMemo<'c, 'c, Heaps, ()> = ResolveMemo::default();
        let mut ids = Vec::new();
        for cmd in commands {
            let id = if mode == JoinFast::Off {
                resolve(&mut resolver, heaps, cmd)
            } else {
                memo.resolve(key(heaps, cmd), mode, || resolve(&mut resolver, heaps, cmd))
            };
            ids.push(id);
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < commands.len() {
            let mut batch = DepthBatch::with_modes(merge, vec);
            let access = |n: usize| resolver.access(ids[n], commands[n].attachment, commands[n].extra.as_ref());
            assert!(batch.try_extend_fast(access(i), mode), "an empty batch takes any access");
            let start = i;
            i += 1;
            while i < commands.len() && batch.try_extend_fast(access(i), mode) {
                i += 1;
            }
            out.push((i - start, snapshot(&mut batch)));
            assert_eq!(batch.last_join(), None, "a settle forgets the last join");
        }
        (out, ids)
    }

    /// Tests that capture ([`taped`]) run one at a time: one checks that no
    /// capture runs.
    fn capturing() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
        SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn off_unless_asked() {
        assert_eq!(parse(None), JoinFast::Off);
        assert_eq!(parse(Some("0")), JoinFast::Off);
        assert_eq!(parse(Some("x")), JoinFast::Off);
        assert_eq!(parse(Some("1")), JoinFast::On);
        assert_eq!(parse(Some(" On ")), JoinFast::On);
        assert_eq!(parse(Some("shadow")), JoinFast::Shadow);
    }

    /// The same passes, maps and part ids as the reference for every merge
    /// the fast join applies to, over random frames with repeats.
    #[test]
    fn same_passes_as_reference() {
        let _serial = capturing();
        let heaps = heaps(24, 6);
        for seed in 1..=60u64 {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
            let commands = commands(&mut rng, 400, 24);
            for (merge, vec) in [(LeanMerge::Cheap, PassVec::On), (LeanMerge::Cheap, PassVec::Off), (LeanMerge::On, PassVec::On), (LeanMerge::On, PassVec::Off)] {
                let (reference, ids) = passes(&heaps, &commands, merge, vec, JoinFast::Off);
                for mode in [JoinFast::On, JoinFast::Shadow] {
                    let (fast, fast_ids) = passes(&heaps, &commands, merge, vec, mode);
                    assert!(ids == fast_ids, "seed {seed} {merge:?} {mode:?}: part ids");
                    assert_eq!(reference.len(), fast.len(), "seed {seed} {merge:?} {mode:?}: pass count");
                    for (n, (a, b)) in reference.iter().zip(&fast).enumerate() {
                        assert!(a == b, "seed {seed} {merge:?} {mode:?}: pass {n} differs");
                    }
                }
            }
        }
    }

    fn sub(texture: u64) -> DepthSubresource {
        DepthSubresource { texture, level: 0, slice: 0, plane: 0 }
    }

    /// A repeat is taken only while the writes are as the last join left
    /// them: a command that natively reads what an earlier repeat writes
    /// through a shadow must still be refused, and a join that adds writes
    /// is not kept.
    #[test]
    fn repeat_needs_unchanged_writes() {
        let _serial = capturing();
        // Slot 0: a native read of 0x100; slot 1: a shadow view of 0x100.
        let heap: Heap = [
            (0, View { texture: 0x100, shadow: false, plane: 0, slices: 1 }),
            (1, View { texture: 0x100, shadow: true, plane: 0, slices: 1 }),
        ].into_iter().collect();
        let heaps: Heaps = [(1, heap)].into_iter().collect();
        let views = heaps.get_key_value(&1).map(|(&h, v)| (h, v));
        let (none, one, zero): (&[u32], &[u32], &[u32]) = (&[], &[1], &[0]);
        let mut resolver = DepthResolver::with_fast_ids(true);
        let quiet = resolver.resolve_scoped_via(views, Some(none), Some(none), DepthWriteKinds::NONE, None::<&()>, |_, _| true, &mut Build);
        let writer = resolver.resolve_scoped_via(views, Some(none), Some(one), DepthWriteKinds::ALL, None::<&()>, |_, _| true, &mut Build);
        let reader = resolver.resolve_scoped_via(views, Some(zero), Some(none), DepthWriteKinds::NONE, None::<&()>, |_, _| true, &mut Build);
        let access = |id| resolver.access(id, None, None);
        for mode in [JoinFast::On, JoinFast::Shadow] {
            let mut batch = DepthBatch::with_modes(LeanMerge::Cheap, PassVec::On);
            assert!(batch.try_extend_fast(access(quiet), mode));
            assert!(batch.last_join().is_some());
            assert!(batch.try_extend_fast(access(quiet), mode));
            // The writer grows the writes: not kept, its repeat checked in full.
            assert!(batch.try_extend_fast(access(writer), mode));
            assert_eq!(batch.last_join(), None);
            assert!(batch.try_extend_fast(access(writer), mode));
            assert!(batch.last_join().is_some(), "a repeat that adds nothing is kept");
            assert!(!batch.try_extend_fast(access(reader), mode), "a native read of a shadow write ends the pass");
            assert_eq!(batch.writes().keys().copied().collect::<Vec<_>>(), vec![sub(0x100)]);
            // An attachment covering the write is another access.
            let attached = resolver.access(writer, Some(AttachedDepth { texture: 0x100, level: 0, slice: 0 }), None);
            assert!(batch.try_extend_fast(attached, mode));
            batch.settled();
            assert_eq!(batch.last_join(), None);

            // The same parts under another attachment are another access: an
            // attachment covering the shadow write keeps it out of the writes,
            // the same command without it writes.
            let covering = Some(AttachedDepth { texture: 0x100, level: 0, slice: 0 });
            let mut batch = DepthBatch::with_modes(LeanMerge::Cheap, PassVec::On);
            assert!(batch.try_extend_fast(resolver.access(writer, covering, None), mode));
            assert!(batch.writes().is_empty() && batch.last_join().is_some());
            assert!(batch.try_extend_fast(resolver.access(writer, None, None), mode));
            assert_eq!(batch.writes().len(), 1, "the unattached write is the batch's");
            assert!(!batch.try_extend_fast(access(reader), mode));
        }
    }

    /// `shadow` compares a repeat by what it counts and by the write
    /// targets themselves: a reference that counts other counters, or that
    /// swaps a write's target without changing the number of writes, is a
    /// mismatch (and forgets the last join); a faithful one is not.
    #[test]
    fn shadow_repeat_mismatches() {
        let _serial = capturing();
        let heap: Heap = [(1, View { texture: 0x100, shadow: true, plane: 0, slices: 1 })].into_iter().collect();
        let heaps: Heaps = [(1, heap)].into_iter().collect();
        let views = heaps.get_key_value(&1).map(|(&h, v)| (h, v));
        let (none, one): (&[u32], &[u32]) = (&[], &[1]);
        let mut resolver = DepthResolver::with_fast_ids(true);
        let writer = resolver.resolve_scoped_via(views, Some(none), Some(one), DepthWriteKinds::ALL, None::<&()>, |_, _| true, &mut Build);
        let access = || resolver.access(writer, None, None);
        for merge in [LeanMerge::Cheap, LeanMerge::On] {
            // A batch whose last join is a repeatable writer.
            let primed = || {
                let mut batch = DepthBatch::with_modes(merge, PassVec::On);
                assert!(batch.try_extend_fast(access(), JoinFast::Shadow));
                assert!(batch.try_extend_fast(access(), JoinFast::Shadow));
                let last = batch.last_join().expect("a repeat that adds nothing is kept");
                (batch, last)
            };
            let mismatches = || (thread_count(Count::Compared), thread_count(Count::Mismatch));

            let (mut batch, _) = primed();
            let (compared, mismatch) = mismatches();
            assert!(batch.try_extend_fast(access(), JoinFast::Shadow));
            assert_eq!(mismatches(), (compared + 1, mismatch), "{merge:?}: a faithful repeat");
            assert!(batch.last_join().is_some());

            // The reference counts one counter more than the fast path.
            let (mut batch, last) = primed();
            let (compared, mismatch) = mismatches();
            let joined = batch.shadow_repeat(access(), last, |batch, next| {
                let joined = batch.extend_lean(next);
                merge_count(MergeCount::WritesNew, 1);
                joined
            });
            assert!(joined);
            assert_eq!(mismatches(), (compared + 1, mismatch + 1), "{merge:?}: a counter delta differs");
            assert_eq!(batch.last_join(), None);

            // The reference counts one counter fewer (a join call dropped).
            let (mut batch, last) = primed();
            let mismatch = thread_count(Count::Mismatch);
            batch.shadow_repeat(access(), last, |batch, next| {
                let calls = taped(|| batch.extend_lean(next));
                calls.1.into_iter().skip(1).for_each(Counted::apply);
                calls.0
            });
            assert_eq!(thread_count(Count::Mismatch), mismatch + 1, "{merge:?}: a missing count");

            // The reference swaps a write's target: same number of writes.
            let (mut batch, last) = primed();
            let mismatch = thread_count(Count::Mismatch);
            let len = batch.pass.writes.len();
            batch.shadow_repeat(access(), last, |batch, next| {
                let joined = batch.extend_lean(next);
                for target in batch.pass.writes.values_mut() {
                    *target += 1;
                }
                joined
            });
            assert_eq!(batch.pass.writes.len(), len);
            assert_eq!(thread_count(Count::Mismatch), mismatch + 1, "{merge:?}: a same-length write-target change");
            assert_eq!(batch.last_join(), None);

            // The reference replaces a write's key: same number of writes.
            let (mut batch, last) = primed();
            let mismatch = thread_count(Count::Mismatch);
            batch.shadow_repeat(access(), last, |batch, next| {
                let joined = batch.extend_lean(next);
                let (&key, &target) = batch.pass.writes.iter().next().expect("the writer writes");
                batch.pass.writes.remove(&key);
                batch.pass.writes.insert(DepthSubresource { slice: key.slice + 1, ..key }, target);
                joined
            });
            assert_eq!(batch.pass.writes.len(), len);
            assert_eq!(thread_count(Count::Mismatch), mismatch + 1, "{merge:?}: a same-length write-key change");

            // The reference replaces a resolved write: same number of them.
            let (mut batch, last) = primed();
            let mismatch = thread_count(Count::Mismatch);
            let resolved = batch.pass.resolved_writes.len();
            assert!(resolved > 0, "the writer resolves its writes");
            batch.shadow_repeat(access(), last, |batch, next| {
                let joined = batch.extend_lean(next);
                let key = batch.pass.resolved_writes.pop_first().expect("the writer resolves its writes");
                batch.pass.resolved_writes.insert(DepthSubresource { slice: key.slice + 1, ..key });
                joined
            });
            assert_eq!(batch.pass.resolved_writes.len(), resolved);
            assert_eq!(thread_count(Count::Mismatch), mismatch + 1, "{merge:?}: a same-length resolved-write change");
            assert_eq!(batch.last_join(), None);
        }

        // A panic inside a capture puts the outer tape back and ends the
        // capture; the outer one keeps recording.
        let (unwound, outer) = taped(|| {
            merge_count(MergeCount::Calls, 1);
            let unwound = std::panic::catch_unwind(|| {
                taped(|| {
                    merge_count(MergeCount::Appended, 1);
                    panic!("inside a capture");
                })
            });
            assert_eq!(TAPING_ACTIVE.load(Ordering::Relaxed), 1, "the inner capture ended");
            merge_count(MergeCount::WritesNew, 1);
            unwound.is_err()
        });
        assert!(unwound);
        assert_eq!(outer, [Counted::Merge(MergeCount::Calls, 1), Counted::Merge(MergeCount::WritesNew, 1)]);
        let unwound = std::panic::catch_unwind(|| taped(|| panic!("outermost capture")));
        assert!(unwound.is_err());
        assert_eq!(TAPING_ACTIVE.load(Ordering::Relaxed), 0, "no capture runs");
        assert!(TAPE.with_borrow(Option::is_none), "no tape is left on the thread");
    }

    #[test]
    fn memo_keys() {
        let (map, other) = (heaps(8, 4), heaps(8, 4));
        let (a, b): (Vec<u32>, Vec<u32>) = (vec![1, 2], vec![1, 2]);
        let c = vec![1, 3];
        let scope = ((), ());
        let key = |map, heap, reads: Option<&'static [u32]>, scope: Option<&'static ()>| ResolveKey { map, heap, reads, writes: None, kinds: DepthWriteKinds::ALL, scope };
        let leak = |v: &Vec<u32>| -> &'static [u32] { Box::leak(v.clone().into_boxed_slice()) };
        let (a, b, c) = (leak(&a), leak(&b), leak(&c));
        let s0: &'static () = Box::leak(Box::new(scope.0));
        let s1: &'static () = Box::leak(Box::new(scope.1));
        let id = DepthAccessId { reads: 3, writes: 4 };
        let mut memo: ResolveMemo<'_, '_, Heaps, ()> = ResolveMemo::default();
        memo.put(key(&map, Some(1), Some(a), None), id);
        assert_eq!(memo.get(&key(&map, Some(1), Some(b), None)), Some(id), "equal slots at another address");
        assert_eq!(memo.get(&key(&map, Some(1), Some(c), None)), None, "other slots");
        assert_eq!(memo.get(&key(&map, Some(1), None, None)), None, "every view is not these slots");
        assert_eq!(memo.get(&key(&map, Some(2), Some(a), None)), None, "other heap");
        assert_eq!(memo.get(&key(&other, Some(1), Some(a), None)), None, "another snapshot");
        assert_eq!(memo.get(&key(&map, Some(1), Some(a), Some(s0))), None, "a scope");
        memo.put(key(&map, Some(1), Some(a), Some(s0)), id);
        let shared = std::ptr::eq(s0, s1);
        assert_eq!(memo.get(&key(&map, Some(1), Some(a), Some(s1))).is_some(), shared, "scopes by address");
        // Ways: the oldest goes first.
        for n in 0..WAYS as u32 {
            memo.put(key(&map, Some(100 + u64::from(n)), None, None), id);
        }
        assert_eq!(memo.get(&key(&map, Some(1), Some(a), None)), None);
        assert_eq!(memo.get(&key(&map, Some(100), None, None)), Some(id));
    }

    /// `cargo test -p victory-gpu --release -- --ignored join_fast_bench --nocapture`:
    /// 6,100 joins per frame (a Series S 3D frame), reference against fast.
    #[test]
    #[ignore]
    fn join_fast_bench() {
        // The real snapshot map is keyed by heap handle with SipHash.
        let heaps: &Heaps = &heaps(96, 12);
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let commands: &[Command] = &commands(&mut rng, 6100, 96);
        let frames = 200;
        let run = |mode: JoinFast| {
            let start = std::time::Instant::now();
            let mut joins = 0usize;
            let mut passes = 0usize;
            for _ in 0..frames {
                let mut resolver = DepthResolver::with_fast_ids(true);
                let mut memo = ResolveMemo::default();
                let mut i = 0;
                while i < commands.len() {
                    let mut batch = DepthBatch::with_modes(LeanMerge::Cheap, PassVec::On);
                    let start = i;
                    loop {
                        let Some(cmd) = commands.get(i) else { break };
                        let id = if mode == JoinFast::Off {
                            resolve(&mut resolver, heaps, cmd)
                        } else {
                            memo.resolve(key(heaps, cmd), mode, || resolve(&mut resolver, heaps, cmd))
                        };
                        let access = resolver.access(id, cmd.attachment, cmd.extra.as_ref());
                        // The census input the reference computes for every join.
                        if mode == JoinFast::Off {
                            std::hint::black_box(access.has_shadow_writes());
                        }
                        joins += 1;
                        if !batch.try_extend_fast(access, mode) && i > start {
                            break;
                        }
                        i += 1;
                    }
                    batch.settled();
                    passes += 1;
                }
            }
            let ns = start.elapsed().as_nanos() as f64;
            (ns / joins as f64, ns / frames as f64 / 1e6, passes / frames)
        };
        for round in 0..3 {
            let off = run(JoinFast::Off);
            let on = run(JoinFast::On);
            println!(
                "join_fast_bench round={round} joins/frame=6100 passes/frame={} off={:.1}ns/join ({:.3}ms/frame) on={:.1}ns/join ({:.3}ms/frame) cut={:.0}%",
                off.2, off.0, off.1, on.0, on.1, (1.0 - on.0 / off.0) * 100.0
            );
            assert_eq!(off.2, on.2, "same passes");
        }
    }

    #[test]
    fn try_extend_fast_counts_empty_fast_and_mru_hits_with_plan_pso_depth_fast() {
        let heap: Heap = [
            (0, View { texture: 0x100, shadow: false, plane: 0, slices: 1 }),
            (1, View { texture: 0x100, shadow: true, plane: 0, slices: 1 }),
            (2, View { texture: 0x200, shadow: false, plane: 0, slices: 1 }),
        ]
        .into_iter()
        .collect();
        let heaps: Heaps = [(1, heap)].into_iter().collect();
        let views = heaps.get_key_value(&1).map(|(&h, v)| (h, v));
        let (none, read_a, read_b, write_a): (&[u32], &[u32], &[u32], &[u32]) =
            (&[], &[0], &[2], &[1]);

        let mut resolver = DepthResolver::with_fast_ids(true);
        let empty = resolver.resolve_scoped_via_opt(
            views, Some(none), Some(none), DepthWriteKinds::NONE, None::<&()>, |_, _| true, &mut Build, true,
        );
        let reader_a = resolver.resolve_scoped_via_opt(
            views, Some(read_a), Some(none), DepthWriteKinds::NONE, None::<&()>, |_, _| true, &mut Build, true,
        );
        let reader_b = resolver.resolve_scoped_via_opt(
            views, Some(read_b), Some(none), DepthWriteKinds::NONE, None::<&()>, |_, _| true, &mut Build, true,
        );
        let writer_a = resolver.resolve_scoped_via_opt(
            views, Some(none), Some(write_a), DepthWriteKinds::ALL, None::<&()>, |_, _| true, &mut Build, true,
        );

        let before = super::super::super::metal_plan_pso_depth_fast::snapshot();
        let mut batch = DepthBatch::with_modes(LeanMerge::Cheap, PassVec::On).with_fast_path(true);

        // First join primes `reads` and `mru`.
        assert!(batch.try_extend_fast(resolver.access(reader_a, None, None), JoinFast::On));
        // Empty access after a non-empty batch hits `empty_fast`.
        assert!(batch.try_extend_fast(resolver.access(empty, None, None), JoinFast::On));
        assert!(batch.try_extend_fast(resolver.access(empty, None, None), JoinFast::On));
        // Consecutive repeat hits `mru`.
        assert!(batch.try_extend_fast(resolver.access(reader_a, None, None), JoinFast::On));
        // Alternating A -> B -> A -> B hits 2-entry `mru_prev`.
        assert!(batch.try_extend_fast(resolver.access(reader_b, None, None), JoinFast::On));
        assert!(batch.try_extend_fast(resolver.access(reader_a, None, None), JoinFast::On));
        assert!(batch.try_extend_fast(resolver.access(reader_b, None, None), JoinFast::On));

        // Shadow write grows `writes`: must invalidate MRU so native reader_a is refused!
        assert!(batch.try_extend_fast(resolver.access(writer_a, None, None), JoinFast::On));
        assert!(
            !batch.try_extend_fast(resolver.access(reader_a, None, None), JoinFast::On),
            "native read of shadow-written subresource must still be refused after writes grow"
        );

        batch.flush_local_counts();
        let after = super::super::super::metal_plan_pso_depth_fast::snapshot();
        assert!(
            after.depth_empty_fast >= before.depth_empty_fast + 2,
            "expected at least 2 depth_empty_fast hits in try_extend_fast (before={}, after={})",
            before.depth_empty_fast, after.depth_empty_fast
        );
        assert!(
            after.depth_mru_hits >= before.depth_mru_hits + 3,
            "expected at least 3 depth_mru_hits in try_extend_fast (before={}, after={})",
            before.depth_mru_hits, after.depth_mru_hits
        );
    }
}
