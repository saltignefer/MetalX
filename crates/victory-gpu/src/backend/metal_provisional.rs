use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, LockResult, Mutex, MutexGuard, OnceLock, PoisonError};

/// `VICTORY_METAL_PROVISIONAL_GEN_SKIP=1` (off by default): at a
/// `heap_epoch` move, a provisional slot whose texture has not changed since
/// its last full check ([`unchanged_since`]) is kept without queuing its
/// upload or taking its content lock (`TextureUploads::provisional_unchanged`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn gen_skip() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_PROVISIONAL_GEN_SKIP").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("Metal: provisional slots of unchanged textures kept without a content check (VICTORY_METAL_PROVISIONAL_GEN_SKIP=1)");
        }
        on
    })
}

/// `VICTORY_METAL_PROVISIONAL_INDEX=1` (off by default): a provisional slot
/// kept by its full check, whose texture [`unchanged_since`] its observation
/// right after, is parked under that texture ([`ProvisionalSlots::park`])
/// instead of being checked again at every `heap_epoch` move. Any change of
/// what [`unchanged_since`] reads ([`TextureWake::changed`]), or the
/// texture's drop, puts its parked slots back ([`ProvisionalSlots::wake`]).
/// Counts content changes ([`ChangeCounted`]) as
/// `VICTORY_METAL_PROVISIONAL_GEN_SKIP=1` does.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn provisional_index() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_PROVISIONAL_INDEX").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("Metal: provisional slots of unchanged textures parked until their texture changes (VICTORY_METAL_PROVISIONAL_INDEX=1)");
            super::metal_lever_telemetry::activate(super::metal_lever_telemetry::Lever::ProvisionalIndex);
        }
        on
    })
}

/// Whether textures are watched for [`TextureWake`]: with
/// [`provisional_index`], or `VICTORY_METAL_EVICTED_FAST` `1` or `shadow`
/// (`metal_evicted_fast`), which parks (or would park) slots on a hole too.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn watch_textures() -> bool {
    provisional_index() || super::metal_evicted_fast::mode() != super::metal_evicted_fast::Mode::Off
}

/// Textures woken since a boundary last took them ([`Self::take`]), one
/// per backend: each id at most once per arming ([`TextureWake::arm`]).
#[derive(Default)]
pub(crate) struct WakeQueue(Mutex<Vec<u64>>);

impl WakeQueue {
    fn push(&self, texture: u64) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push(texture);
    }

    /// Clears `armed` and queues `texture` as one step for [`Self::take`]:
    /// both under the queue's lock, so a take never runs between them. A
    /// second writer that reads `armed` cleared (and skips the queue) cannot
    /// have a boundary after it drain the queue before the first writer's
    /// push: that take waits for the lock the first writer holds.
    fn push_disarmed(&self, armed: &AtomicBool, texture: u64) {
        let mut queue = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if armed.swap(false, Ordering::SeqCst) {
            queue.push(texture);
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn take(&self) -> Vec<u64> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// Never reused, unlike an address: a slot parked under a texture that was
/// dropped is never taken for a new texture made at the same address.
static NEXT_TEXTURE: AtomicU64 = AtomicU64::new(1);

/// A texture's wake for [`provisional_index`]: its id, and whether a slot
/// parked under it waits for its next change. Shared by every field
/// [`unchanged_since`] reads ([`ChangeCounted::watched`], [`WatchedBool`],
/// [`WatchedU32`]); dropped with the texture, which wakes it a last time.
///
/// Arming and changing pair as Dekker's: [`Self::arm`] stores `armed` then
/// fences, before the parking check reads the facts; [`Self::changed`]
/// fences after the change is stored, then reads `armed`. So either the
/// check reads the change (and does not park), or the change reads `armed`
/// set (and queues the texture). A content writer ([`ChangeCounted::lock_mut`])
/// counts as changed once announced in `writers`, which the check refuses,
/// and wakes before it asks for the lock: no boundary after it holds the
/// lock can miss it.
pub(crate) struct TextureWake {
    id: u64,
    armed: AtomicBool,
    /// `None` while the index is off: nothing armed nor queued.
    queue: Option<Arc<WakeQueue>>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl TextureWake {
    pub(crate) fn new(queue: &Arc<WakeQueue>) -> Arc<Self> {
        Self::with_queue(watch_textures().then(|| Arc::clone(queue)))
    }

    #[cfg(test)]
    pub(crate) fn new_watching(queue: &Arc<WakeQueue>) -> Arc<Self> {
        Self::with_queue(Some(Arc::clone(queue)))
    }

    fn with_queue(queue: Option<Arc<WakeQueue>>) -> Arc<Self> {
        Arc::new(Self { id: NEXT_TEXTURE.fetch_add(1, Ordering::Relaxed), armed: AtomicBool::new(false), queue })
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    fn watching(&self) -> bool {
        self.queue.is_some()
    }

    /// Before the check that parks a slot reads the facts: a change stored
    /// after that read queues the texture. False while the index is off.
    pub(crate) fn arm(&self) -> bool {
        if !self.watching() { return false; }
        self.armed.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        true
    }

    /// After a change of what [`unchanged_since`] reads has been stored.
    /// `armed` is cleared only under the queue's lock, together with the
    /// push ([`WakeQueue::push_disarmed`]): a writer that reads it cleared
    /// here returns at once, yet no take after that read can miss the id.
    pub(crate) fn changed(&self) {
        let Some(queue) = &self.queue else { return };
        fence(Ordering::SeqCst);
        if !self.armed.load(Ordering::SeqCst) { return; }
        queue.push_disarmed(&self.armed, self.id);
    }
}

/// `VICTORY_METAL_PROVISIONAL_INDEX`: the texture to park a kept slot
/// under, when `unchanged` (the lock-free [`unchanged_since`] check of its
/// last observation) passes after `wake` was armed; `None` (checked at every
/// move) while the index is off or the texture is not quiet: dirty (a title
/// write), levels waiting for memory to be committed (`mip_hole`), evicted, kept on a
/// remap, asked for finer levels, fully uploaded, or a content writer active.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn park_if_unchanged(wake: &TextureWake, unchanged: impl FnOnce() -> bool) -> Option<u64> {
    park_or_refusal(wake, || (!unchanged()).then_some(Refusal::Changed)).ok()
}

/// [`park_if_unchanged`] with why not: `refused` is the check, `None` when
/// the slot may park. The index off refuses as [`Refusal::Unobserved`].
pub(crate) fn park_or_refusal(wake: &TextureWake, refused: impl FnOnce() -> Option<Refusal>) -> Result<u64, Refusal> {
    if !wake.arm() { return Err(Refusal::Unobserved); }
    refused().map_or(Ok(wake.id()), Err)
}

impl Drop for TextureWake {
    /// The texture is gone: its parked slots are made again.
    fn drop(&mut self) {
        if let Some(queue) = &self.queue && *self.armed.get_mut() {
            queue.push(self.id);
        }
    }
}

/// The finest level a staging left unreadable (memory not committed yet,
/// or its mapping busy), [`NO_HOLE`] when none: a first fill does that
/// without setting `dirty`, so its provisional slots are never parked
/// (`VICTORY_METAL_PROVISIONAL_INDEX`) while it holds a level.
///
/// A hole only ever moves finer ([`WatchedU32::fetch_min`]); it is cleared
/// only by a compare-exchange from the very level a staging found covered
/// ([`note_staged_levels`]). So it is never transiently clear while a finer
/// hole is published: a reader sees that hole or a finer one.
///
/// A blit-made replacement texture is born holed at the finest level the
/// blit copied ([`Self::open_at`], before it is installed), with its
/// `requested_mip` there too: nothing but its own staging of those levels
/// clears that hole, and a finer request stages the finer levels first.
pub(crate) struct MipHole {
    level: WatchedU32,
}

pub(crate) const NO_HOLE: u32 = u32::MAX;

#[cfg_attr(not(windows), allow(dead_code))]
impl MipHole {
    pub(crate) fn new(wake: &Arc<TextureWake>) -> Self {
        Self { level: WatchedU32::new(NO_HOLE, wake) }
    }

    pub(crate) fn holed(&self) -> bool {
        self.level.load(Ordering::Acquire) != NO_HOLE
    }

    /// Records a hole at `level` (kept when a finer one is there already).
    pub(crate) fn open_at(&self, level: u32) {
        self.level.fetch_min(level, Ordering::AcqRel);
    }
}

/// What a staging of levels `staged..` found: some unreadable records a
/// hole at `staged`, or at `requested_mip` when a request lowered it since
/// (so no coarser staging can clear it). All readable clears the hole only
/// when `staged` covers both it and the finest level asked for
/// (`requested_mip`, no finer than `alloc_first_mip`): an older, coarser
/// staging (the refresh worker's, which read `requested_mip` before a
/// foreground request lowered it) never clears the hole the finer request
/// left. The clear is a compare-exchange from the hole it judged: a finer
/// hole recorded meanwhile fails it, and the hole is never cleared even
/// for a moment.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_staged_levels(mip_hole: &MipHole, requested_mip: &WatchedU32, alloc_first_mip: u32, staged: u32, all_readable: bool) {
    let hole = &mip_hole.level;
    if !all_readable {
        hole.fetch_min(staged.min(requested_mip.load(Ordering::Acquire)), Ordering::AcqRel);
        return;
    }
    let mut cur = hole.load(Ordering::Acquire);
    while cur != NO_HOLE
        && staged <= cur.max(alloc_first_mip)
        && staged <= requested_mip.load(Ordering::Acquire).max(alloc_first_mip)
    {
        match hole.compare_exchange(cur, NO_HOLE, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(now) => cur = now,
        }
    }
}

/// Whether `TextureUploads::add` stages a texture asked for levels
/// `first_mip..` (`prior` its `requested_mip` before this request lowered
/// it): a regrow copy to restore, finer levels than ever asked for, or,
/// unless already staged in this batch, a title write (`dirty`), a sampled
/// refresh not yet checked this frame, or a hole its last staging left
/// (`holed`: levels unreadable, or a replacement's copied levels) that no staging
/// of this batch has looked at again. A hole left while the mapping was
/// busy, on a texture nobody refreshes, is cleared by the next full check
/// of a slot on it ([`note_staged_levels`]) once its levels read whole,
/// and stays while they do not: never parked unreadable, never left
/// unparked for good.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn add_stages(regrow: bool, first_mip: u32, prior: u32, dirty: bool, already_checked: bool, staged: bool, holed: bool) -> bool {
    regrow || first_mip < prior || (!staged && (dirty || !already_checked || holed))
}

/// An `AtomicBool` that [`unchanged_since`] reads: a store that changes it
/// wakes its texture. While the index is off, exactly the plain atomic.
pub(crate) struct WatchedBool {
    value: AtomicBool,
    wake: Arc<TextureWake>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl WatchedBool {
    pub(crate) fn new(value: bool, wake: &Arc<TextureWake>) -> Self {
        Self { value: AtomicBool::new(value), wake: Arc::clone(wake) }
    }

    pub(crate) fn load(&self, order: Ordering) -> bool {
        self.value.load(order)
    }

    pub(crate) fn store(&self, value: bool, order: Ordering) {
        if !self.wake.watching() {
            self.value.store(value, order);
        } else if self.value.swap(value, order) != value {
            self.wake.changed();
        }
    }

    pub(crate) fn swap(&self, value: bool, order: Ordering) -> bool {
        let prior = self.value.swap(value, order);
        if prior != value { self.wake.changed(); }
        prior
    }
}

/// An `AtomicU32` that [`unchanged_since`] reads (`requested_mip`), as
/// [`WatchedBool`].
pub(crate) struct WatchedU32 {
    value: AtomicU32,
    wake: Arc<TextureWake>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl WatchedU32 {
    pub(crate) fn new(value: u32, wake: &Arc<TextureWake>) -> Self {
        Self { value: AtomicU32::new(value), wake: Arc::clone(wake) }
    }

    pub(crate) fn load(&self, order: Ordering) -> u32 {
        self.value.load(order)
    }

    pub(crate) fn store(&self, value: u32, order: Ordering) {
        if !self.wake.watching() {
            self.value.store(value, order);
        } else if self.value.swap(value, order) != value {
            self.wake.changed();
        }
    }

    pub(crate) fn fetch_min(&self, value: u32, order: Ordering) -> u32 {
        let prior = self.value.fetch_min(value, order);
        if value < prior { self.wake.changed(); }
        prior
    }

    pub(crate) fn compare_exchange(&self, current: u32, new: u32, success: Ordering, failure: Ordering) -> Result<u32, u32> {
        let result = self.value.compare_exchange(current, new, success, failure);
        if result.is_ok() && current != new { self.wake.changed(); }
        result
    }
}

/// A mutex whose mutable critical sections are counted seqlock style, for
/// a reader that checks without the lock ([`Self::quiet_read`]): a writer's
/// guard ([`Self::lock_mut`]) makes the count odd as soon as it holds the
/// lock, before it changes anything (the value or a flag beside it), and
/// dropping that guard makes it even again while the lock is still held.
/// So an even count equal to one read earlier means no writer finished
/// since, and none holds the lock to write now. A [`Self::lock`] guard that
/// only reads leaves it alone; one that writes turns it odd at its first
/// `DerefMut`.
///
/// A [`Self::lock_mut`] writer also announces itself in `writers` before it
/// asks for the lock, and withdraws only after its guard made the count even
/// again and released the lock. [`Self::quiet_read`] refuses while any
/// writer is announced, so a writer that waits for the lock, or holds it and
/// has not yet made the count odd, is never passed over: the full check
/// would wait for that writer and see its change. Overlapping writers keep
/// `writers` non-zero until the last one is done.
///
/// Counting is fixed at construction: off (no atomic touched by any guard)
/// unless [`gen_skip`] is on, the only reader.
pub(crate) struct ChangeCounted<T> {
    value: Mutex<T>,
    changes: AtomicU64,
    /// [`Self::lock_mut`] writers announced and not yet done.
    writers: AtomicU32,
    counting: bool,
    /// Woken at every change counted ([`provisional_index`]).
    wake: Option<Arc<TextureWake>>,
}

impl<T> ChangeCounted<T> {
    /// Counting also while [`provisional_index`] watches `wake`, which
    /// every change counted wakes.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn watched(value: T, wake: &Arc<TextureWake>) -> Self {
        Self { wake: Some(Arc::clone(wake)), ..Self::with_counting(value, gen_skip() || wake.watching()) }
    }

    fn with_counting(value: T, counting: bool) -> Self {
        Self { value: Mutex::new(value), changes: AtomicU64::new(0), writers: AtomicU32::new(0), counting, wake: None }
    }

    fn woken(&self) {
        if let Some(wake) = &self.wake { wake.changed(); }
    }

    /// For a reader, or a writer that may change nothing: the count turns
    /// odd only at the guard's first `DerefMut`.
    pub(crate) fn lock(&self) -> LockResult<ChangeGuard<'_, T>> {
        self.guarded(false)
    }

    /// For a writer: announced in `writers` and its texture woken before it
    /// asks for the lock, and the count odd from the moment the lock is held, so a
    /// [`Self::quiet_read`] cannot pass while it waits for the lock nor
    /// between the lock and the first change (a flag stored, or the value
    /// taken mutably); even again when the guard drops, changed or not.
    pub(crate) fn lock_mut(&self) -> LockResult<ChangeGuard<'_, T>> {
        self.guarded(true)
    }

    fn guarded(&self, writer: bool) -> LockResult<ChangeGuard<'_, T>> {
        let changes = self.counting.then_some(&self.changes);
        // Announced before asking for the lock; withdrawn by the guard's
        // drop, also on a poisoned lock or when unwinding.
        let intent = if writer { self.announce_writer() } else { WriterIntent(None) };
        // A writer wakes its texture before it asks for the lock, so a
        // boundary that takes the woken textures at any point after the
        // writer holds the lock (or waits for it) finds this one there and
        // sends its parked slots to the full check, which waits for the
        // writer and sees its change. Woken again at `begin_change` when a
        // parking check armed it meanwhile (it refused: `writers` is set).
        if writer { self.woken(); }
        let (guard, poisoned) = match self.value.lock() {
            Ok(guard) => (guard, false),
            Err(poisoned) => (poisoned.into_inner(), true),
        };
        let mut guard = ChangeGuard { guard, changes, wake: self.wake.as_deref(), changed: false, _intent: intent };
        if writer { guard.begin_change(); }
        if poisoned { Err(PoisonError::new(guard)) } else { Ok(guard) }
    }

    /// A writer announced in `writers` until the returned token drops.
    /// Nothing touched while counting is off.
    fn announce_writer(&self) -> WriterIntent<'_> {
        if !self.counting { return WriterIntent(None); }
        // SeqCst against the reader's SeqCst loads of `writers`: a reader
        // whose second load comes first in that order finished before this
        // writer asked for the lock; one whose load comes after sees it.
        self.writers.fetch_add(1, Ordering::SeqCst);
        WriterIntent(Some(&self.writers))
    }

    /// Exclusive: no reader can be mid-read, so the count stays even.
    pub(crate) fn get_mut(&mut self) -> LockResult<&mut T> {
        if self.counting {
            *self.changes.get_mut() += 2;
            self.woken();
        }
        self.value.get_mut()
    }

    /// The count now, or `None` while counting is off. Odd while a writer
    /// holds the value mutably.
    pub(crate) fn changes(&self) -> Option<u64> {
        self.counting.then(|| self.changes.load(Ordering::Acquire))
    }

    /// Runs `read` (lock-free loads of state the writers set under the
    /// lock) between two loads of the count. `Some((count, read))` only when
    /// no [`Self::lock_mut`] writer was announced at either end, and the
    /// count was even at the first load and unchanged at the second: no
    /// writer held the value mutably at any point of `read`, and none waited
    /// for or held the lock at its end, so what it read is what a reader
    /// taking the lock then would see. `None` while counting is off.
    pub(crate) fn quiet_read<R>(&self, read: impl FnOnce(u64) -> R) -> Option<(u64, R)> {
        if !self.counting || self.writers.load(Ordering::SeqCst) != 0 { return None; }
        let first = self.changes.load(Ordering::Acquire);
        if first & 1 != 0 { return None; }
        let read = read(first);
        // Orders `read`'s loads before the loads below: a load that saw a
        // writer's store sees that writer's odd bump here.
        fence(Ordering::Acquire);
        // A writer announced now is refused. One that withdrew since (its
        // decrement read here) made the count even again before it, and that
        // release sequence makes its bump visible to the load of the count.
        if self.writers.load(Ordering::SeqCst) != 0 { return None; }
        (self.changes.load(Ordering::Relaxed) == first).then_some((first, read))
    }

    /// Counts a change of state kept beside the value (outside its lock),
    /// by two to keep the parity a held guard set.
    pub(crate) fn note_change(&self) {
        if self.counting {
            self.changes.fetch_add(2, Ordering::AcqRel);
            self.woken();
        }
    }
}

/// Fields drop in order after [`ChangeGuard`]'s own drop made the count
/// even: the lock is released, then the writer withdrawn.
pub(crate) struct ChangeGuard<'a, T> {
    guard: MutexGuard<'a, T>,
    /// `None` while counting is off.
    changes: Option<&'a AtomicU64>,
    wake: Option<&'a TextureWake>,
    changed: bool,
    _intent: WriterIntent<'a>,
}

/// A [`ChangeCounted::lock_mut`] writer announced in `writers`; `None` for
/// a [`ChangeCounted::lock`] guard or while counting is off.
struct WriterIntent<'a>(Option<&'a AtomicU32>);

impl Drop for WriterIntent<'_> {
    /// Release: a reader whose load of `writers` reads this decrement sees
    /// the count the guard made even before it.
    fn drop(&mut self) {
        if let Some(writers) = self.0 { writers.fetch_sub(1, Ordering::Release); }
    }
}

impl<T> Deref for ChangeGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> ChangeGuard<'_, T> {
    /// Odd before the first change: the release fence keeps the writes
    /// after it from being seen before the bump. Once per guard.
    fn begin_change(&mut self) {
        if let Some(changes) = self.changes && !self.changed {
            self.changed = true;
            changes.fetch_add(1, Ordering::Relaxed);
            fence(Ordering::Release);
            if let Some(wake) = self.wake { wake.changed(); }
        }
    }
}

impl<T> DerefMut for ChangeGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.begin_change();
        &mut self.guard
    }
}

impl<T> Drop for ChangeGuard<'_, T> {
    /// Even again while the lock is still held (`guard` drops after this),
    /// also when unwinding: a reader that sees the new count and then locks
    /// sees the change.
    fn drop(&mut self) {
        if self.changed && let Some(changes) = self.changes {
            changes.fetch_add(1, Ordering::Release);
        }
    }
}

/// No full check of the token has passed yet.
pub(crate) const UNOBSERVED: u64 = u64::MAX;

/// What [`unchanged_since`] reads of a provisional slot's texture, each
/// without a lock.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TextureFacts {
    /// Its content's count, read by [`ChangeCounted::quiet_read`] (validity,
    /// published levels, a restored regrow copy; odd while a writer holds it).
    pub(crate) changes: u64,
    pub(crate) evicted: bool,
    pub(crate) dirty: bool,
    pub(crate) remap_kept: bool,
    pub(crate) fully_uploaded: bool,
    /// Levels its last staging asked for were left unreadable (memory not
    /// committed yet, or its mapping busy), with `dirty` possibly clear.
    pub(crate) mip_hole: bool,
    pub(crate) requested_mip: u32,
    pub(crate) alloc_first_mip: u32,
}

/// The observation a full check leaves on its token: `before`, the content
/// count read before it queued the upload and read the levels, when it kept
/// the slot with `fully_uploaded` clear and no writer held the content at
/// that read (even); none otherwise (a slot made again gets a new token
/// anyway, and counting off leaves `before` `None`).
pub(crate) fn observed_after_check(before: Option<u64>, unchanged: bool, fully_uploaded: bool) -> u64 {
    match before {
        Some(before) if unchanged && !fully_uploaded && before & 1 == 0 => before,
        _ => UNOBSERVED,
    }
}

/// Whether a full check of a token observed at `observed`, for a view whose
/// finest level is `first_level`, would keep the slot now and queue nothing.
///
/// The full check (`provisional_unchanged`) keeps the slot when the
/// texture's validity generation and filled levels match the token, and
/// first queues its upload (`TextureUploads::add`). That queuing is a no-op
/// exactly when the texture is neither evicted, dirty (a title write, a
/// remap, a commit of its memory seen at staging, a failed upload), left
/// with a hole at its last staging (levels unreadable, `dirty` clear on a
/// first fill), kept on a remap, nor asked for a finer level than
/// `first_level`, and has no regrow copy (restoring one counts as a
/// change). The levels it reads are the content's, or all of them while
/// `fully_uploaded`. So with the content count where the last passing check
/// read it, and none of those flags set now, the full check would read the
/// same content, pass again and queue nothing. Any of those events seen
/// before this call sends the slot to the full check on this very pass; so
/// does a writer holding the content right now (odd count), as the full
/// check would wait for it and see its change.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn unchanged_since(observed: u64, first_level: u32, facts: TextureFacts) -> bool {
    refusal(observed, first_level, facts).is_none()
}

/// Why a provisional slot was not parked ([`provisional_index`]): the
/// first fact, in [`refusal`]'s order, that sends it to the full check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No token for the slot.
    NoToken,
    /// No full check left an observation (see [`observed_after_check`]).
    Unobserved,
    /// The texture was dropped.
    Gone,
    /// A content writer was announced or mid-change ([`ChangeCounted::quiet_read`]).
    Busy,
    /// The content count moved since the observation.
    Changed,
    Evicted,
    Dirty,
    RemapKept,
    FullyUploaded,
    /// Levels its last staging asked for were left unreadable ([`MipHole`]).
    MipHole,
    /// The view's finest level is not allocated.
    Trimmed,
    /// A finer level than the view's is asked for.
    FinerRequested,
}

/// [`unchanged_since`], with the first fact that fails it.
pub(crate) fn refusal(observed: u64, first_level: u32, facts: TextureFacts) -> Option<Refusal> {
    if observed == UNOBSERVED { return Some(Refusal::Unobserved); }
    if facts.changes & 1 != 0 || facts.changes != observed { return Some(Refusal::Changed); }
    if facts.evicted { return Some(Refusal::Evicted); }
    if facts.dirty { return Some(Refusal::Dirty); }
    if facts.remap_kept { return Some(Refusal::RemapKept); }
    if facts.fully_uploaded { return Some(Refusal::FullyUploaded); }
    if facts.mip_hole { return Some(Refusal::MipHole); }
    if first_level < facts.alloc_first_mip { return Some(Refusal::Trimmed); }
    if facts.requested_mip > first_level { return Some(Refusal::FinerRequested); }
    None
}

/// `VICTORY_METAL_EVICTED_FAST`: whether the hole (`facts.mip_hole`) is
/// the one fact [`refusal`] fails on: with it cleared, every fact passes.
pub(crate) fn only_the_hole(observed: u64, first_level: u32, facts: TextureFacts) -> bool {
    facts.mip_hole && refusal(observed, first_level, TextureFacts { mip_hole: false, ..facts }).is_none()
}

/// `VICTORY_METAL_EVICTED_FAST=2`: whether the hole (`facts.mip_hole`),
/// possibly masked by `facts.dirty`, is the only reason [`refusal`] fails.
/// The caller must still verify that no readable mip needs upload before
/// parking on the hole.
pub(crate) fn only_the_hole_or_dirty(observed: u64, first_level: u32, facts: TextureFacts) -> bool {
    facts.mip_hole
        && refusal(observed, first_level, TextureFacts { mip_hole: false, dirty: false, ..facts }).is_none()
}

/// Counts a parking decision for the switch's INFO line
/// (`metal_lever_telemetry`) and gives the texture to park under.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_park(parked: Result<u64, Refusal>) -> Option<u64> {
    use super::metal_lever_telemetry::{Count, add};
    let count = match parked {
        Ok(_) => Count::ProvParked,
        Err(Refusal::NoToken) => Count::ProvRefusedNoToken,
        Err(Refusal::Unobserved) => Count::ProvRefusedUnobserved,
        Err(Refusal::Gone) => Count::ProvRefusedGone,
        Err(Refusal::Busy) => Count::ProvRefusedBusy,
        Err(Refusal::Changed) => Count::ProvRefusedChanged,
        Err(Refusal::Evicted) => Count::ProvRefusedEvicted,
        Err(Refusal::Dirty) => Count::ProvRefusedDirty,
        Err(Refusal::RemapKept) => Count::ProvRefusedRemapKept,
        Err(Refusal::FullyUploaded) => Count::ProvRefusedFullyUploaded,
        Err(Refusal::MipHole) => Count::ProvRefusedMipHole,
        Err(Refusal::Trimmed) => Count::ProvRefusedTrimmed,
        Err(Refusal::FinerRequested) => Count::ProvRefusedFinerRequested,
    };
    add(count, 1);
    parked.ok()
}

/// Moves `heap_epoch` when shared null textures were published
/// (`published`, the count `metal_texture::NULLS_PUBLISHED` reads now)
/// since `seen`: a slot bound `=off` while its null was wanted is visited
/// by [`ProvisionalSlots::take_stale`] only on an epoch move, and nothing
/// else need move it. Returns whether it moved.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_nulls_published(seen: &AtomicU64, published: u64, heap_epoch: &AtomicU64) -> bool {
    if seen.swap(published, Ordering::AcqRel) == published { return false; }
    heap_epoch.fetch_add(1, Ordering::Release);
    true
}

/// Slots whose texture entry shows fewer levels than its view names
/// (`metal_texture::TextureUploads::take_provisional`). Bindless
/// reads take the entry straight from the heap, with no stamp to check, so
/// a submission boundary makes them again once `heap_epoch` has moved past
/// the epoch they were encoded at (finer levels published, a GPU write).
///
/// With [`provisional_index`], a slot its full check kept on a texture
/// unchanged since ([`Self::park`]) waits in `parked` instead, still
/// provisional to every reader ([`Self::contains`], [`Self::get`]), until
/// its texture changes or drops ([`Self::wake`]) or the slot is written
/// ([`Self::update`], [`Self::clear`]). Empty while the index is off.
///
/// `VICTORY_METAL_EVICTED_FAST=1` (`metal_evicted_fast`) also parks a slot
/// whose texture only waits for title memory to be mapped, under that
/// texture and a [`HoleKey`] ([`Self::park_hole`]); besides the texture's
/// wake, a move of the key's mapping epoch or of the reservation tables
/// puts it back ([`Self::wake_holes`]). With `shadow` nothing more is
/// parked: the slots `1` would park are noted ([`Self::shadow_park`]) and
/// woken alike, and each full check of one still noted is compared
/// ([`Self::shadow_take`]).
#[derive(Default)]
pub(crate) struct ProvisionalSlots {
    slots: BTreeMap<u32, [u32; 2]>,
    /// The oldest epoch read before encoding any of `slots`.
    epoch: u64,
    parked: crate::fx::Map<u32, Parked>,
    /// `parked`'s slots by texture ([`TextureWake::id`]).
    by_texture: crate::fx::Map<u64, Vec<u32>>,
    /// Of `parked`, those parked on a hole, with its key.
    holes: crate::fx::Map<u32, HoleKey>,
    /// `VICTORY_METAL_EVICTED_FAST=shadow`: what `1` would have parked
    /// beyond `parked`, all of them still in `slots`.
    shadow: ShadowParking,
}

use super::metal_evicted_fast::HoleKey;

/// `VICTORY_METAL_EVICTED_FAST=shadow`: slots kept in `slots` that `1`
/// would have parked, by slot (texture, hole key) and by texture.
#[derive(Default)]
struct ShadowParking {
    slots: crate::fx::Map<u32, (u64, Option<HoleKey>)>,
    by_texture: crate::fx::Map<u64, Vec<u32>>,
}

impl ShadowParking {
    fn insert(&mut self, slot: u32, texture: u64, hole: Option<HoleKey>) {
        self.remove(slot);
        self.slots.insert(slot, (texture, hole));
        self.by_texture.entry(texture).or_default().push(slot);
    }

    fn remove(&mut self, slot: u32) -> bool {
        if self.slots.is_empty() { return false; }
        let Some((texture, _)) = self.slots.remove(&slot) else { return false };
        if let Some(slots) = self.by_texture.get_mut(&texture) {
            if let Some(at) = slots.iter().position(|&s| s == slot) { slots.swap_remove(at); }
            if slots.is_empty() { self.by_texture.remove(&texture); }
        }
        true
    }

    fn wake(&mut self, textures: &[u64]) {
        if self.slots.is_empty() { return; }
        for texture in textures {
            for slot in self.by_texture.remove(texture).unwrap_or_default() { self.slots.remove(&slot); }
        }
    }

    fn wake_holes(&mut self, holds: &impl Fn(&HoleKey) -> bool) -> usize {
        let gone: Vec<u32> = self.slots.iter()
            .filter(|(_, (_, hole))| hole.as_ref().is_some_and(|key| !holds(key)))
            .map(|(&slot, _)| slot).collect();
        for &slot in &gone { self.remove(slot); }
        gone.len()
    }

    fn has_holes(&self) -> bool {
        self.slots.values().any(|(_, hole)| hole.is_some())
    }
}

/// A slot kept at `epoch` on the texture `texture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Parked {
    key: [u32; 2],
    texture: u64,
    epoch: u64,
}

impl ProvisionalSlots {
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty() && self.parked.is_empty()
    }

    /// `provisional`: the slot's record and the epoch read before its entry
    /// was encoded, or `None` when the slot now holds anything else.
    pub(crate) fn update(&mut self, slot: u32, provisional: Option<([u32; 2], u64)>) {
        if !self.parked.is_empty() { self.unpark(slot); }
        self.shadow.remove(slot);
        match provisional {
            Some((key, epoch)) => {
                self.epoch = if self.slots.is_empty() { epoch } else { self.epoch.min(epoch) };
                self.slots.insert(slot, key);
            }
            None if !self.slots.is_empty() => { self.slots.remove(&slot); }
            None => {}
        }
    }

    /// Clears `slot` if present, returning whether it was previously tracked.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn clear(&mut self, slot: u32) -> bool {
        let parked = !self.parked.is_empty() && self.unpark(slot).is_some();
        let active = !self.slots.is_empty() && self.slots.remove(&slot).is_some();
        self.shadow.remove(slot);
        parked || active
    }

    pub(crate) fn contains(&self, slot: u32) -> bool {
        (!self.slots.is_empty() && self.slots.contains_key(&slot))
            || (!self.parked.is_empty() && self.parked.contains_key(&slot))
    }

    pub(crate) fn get(&self, slot: u32) -> Option<[u32; 2]> {
        if !self.slots.is_empty() && let Some(&key) = self.slots.get(&slot) { return Some(key); }
        if self.parked.is_empty() { return None; }
        self.parked.get(&slot).map(|parked| parked.key)
    }

    /// The slots to make again at `epoch`, taken out: those still
    /// provisional are recorded again by encoding them, or parked. Parked
    /// slots are not visited.
    pub(crate) fn take_stale(&mut self, epoch: u64) -> Option<BTreeMap<u32, [u32; 2]>> {
        if self.slots.is_empty() || self.epoch == epoch { return None; }
        self.epoch = epoch;
        Some(std::mem::take(&mut self.slots))
    }

    /// Keeps `slot` (just taken by [`Self::take_stale`] and kept by its full
    /// check at `epoch`) out of every move until `texture` wakes. The
    /// caller armed the texture's wake before it found it unchanged.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn park(&mut self, slot: u32, key: [u32; 2], texture: u64, epoch: u64) {
        if !self.slots.is_empty() { self.slots.remove(&slot); }
        if !self.parked.is_empty() { self.unpark(slot); }
        self.shadow.remove(slot);
        self.parked.insert(slot, Parked { key, texture, epoch });
        self.by_texture.entry(texture).or_default().push(slot);
    }

    /// [`Self::park`] for a slot kept on a hole (`VICTORY_METAL_EVICTED_FAST=1`):
    /// also put back by [`Self::wake_holes`] once `hole` no longer holds.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn park_hole(&mut self, slot: u32, key: [u32; 2], texture: u64, epoch: u64, hole: HoleKey) {
        self.park(slot, key, texture, epoch);
        self.holes.insert(slot, hole);
    }

    /// Whether any slot is parked, or noted by the shadow, on a hole: with
    /// none, [`Self::wake_holes`] has nothing to look at.
    pub(crate) fn has_holes(&self) -> bool {
        !self.holes.is_empty() || self.shadow.has_holes()
    }

    /// Puts back every slot parked on a hole whose key `holds` no longer
    /// (its range's mapping epoch or the tables moved), due as
    /// [`Self::wake`] puts them; drops the shadow's alike. Returns how many
    /// parked slots came back, and how many of the shadow's were dropped.
    pub(crate) fn wake_holes(&mut self, holds: impl Fn(&HoleKey) -> bool) -> (usize, usize) {
        let shadow = self.shadow.wake_holes(&holds);
        if self.holes.is_empty() { return (0, shadow); }
        let gone: Vec<u32> = self.holes.iter().filter(|(_, key)| !holds(key)).map(|(&slot, _)| slot).collect();
        for &slot in &gone {
            let Some(parked) = self.unpark(slot) else { continue };
            self.epoch = if self.slots.is_empty() { parked.epoch } else { self.epoch.min(parked.epoch) };
            self.slots.insert(slot, parked.key);
        }
        (gone.len(), shadow)
    }

    /// `VICTORY_METAL_EVICTED_FAST=shadow`: `slot`, just kept in `slots`
    /// by its full check ([`Self::update`]), would have been parked under
    /// `texture` (and `hole`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn shadow_park(&mut self, slot: u32, texture: u64, hole: Option<HoleKey>) {
        if self.slots.contains_key(&slot) { self.shadow.insert(slot, texture, hole); }
    }

    /// `VICTORY_METAL_EVICTED_FAST=shadow`: whether `slot` (just taken by
    /// [`Self::take_stale`]) is one `1` would have left parked, not woken
    /// since: its full check now must keep it. Taken out either way.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn shadow_take(&mut self, slot: u32) -> bool {
        self.shadow.remove(slot)
    }

    /// Puts the parked slots of `textures` back, due at the next move past
    /// the epoch each was kept at (at the next boundary when the epoch has
    /// moved since). Returns how many came back.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn wake(&mut self, textures: &[u64]) -> usize {
        self.shadow.wake(textures);
        if self.parked.is_empty() { return 0; }
        let mut woken = 0;
        for texture in textures {
            let Some(slots) = self.by_texture.remove(texture) else { continue };
            for slot in slots {
                let Some(parked) = self.parked.remove(&slot) else { continue };
                self.holes.remove(&slot);
                self.epoch = if self.slots.is_empty() { parked.epoch } else { self.epoch.min(parked.epoch) };
                self.slots.insert(slot, parked.key);
                woken += 1;
            }
        }
        woken
    }

    fn unpark(&mut self, slot: u32) -> Option<Parked> {
        let parked = self.parked.remove(&slot)?;
        if !self.holes.is_empty() { self.holes.remove(&slot); }
        if let Some(slots) = self.by_texture.get_mut(&parked.texture) {
            if let Some(at) = slots.iter().position(|&s| s == slot) { slots.swap_remove(at); }
            if slots.is_empty() { self.by_texture.remove(&parked.texture); }
        }
        Some(parked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Astra Max: a slot bound `=off` while its null was wanted is encoded
    /// at the current epoch, and a published null mutates no heap. The
    /// boundary's `note_nulls_published` moves the epoch, so `take_stale`
    /// visits the slot; with no new null it moves nothing.
    #[test]
    fn a_published_null_moves_the_epoch_so_take_stale_visits_the_slot() {
        let heap_epoch = AtomicU64::new(7);
        let seen = AtomicU64::new(0);
        let mut slots = ProvisionalSlots::default();
        // Nothing published since the last boundary: no move.
        assert!(!note_nulls_published(&seen, 0, &heap_epoch));
        slots.update(3, Some(([1, 2], heap_epoch.load(Ordering::Acquire))));
        assert!(slots.take_stale(heap_epoch.load(Ordering::Acquire)).is_none(), "kept until something moves");
        // `make_wanted_nulls` published one null; no other heap mutation.
        assert!(note_nulls_published(&seen, 1, &heap_epoch));
        let stale = slots.take_stale(heap_epoch.load(Ordering::Acquire)).expect("visited after the null");
        assert_eq!(stale.into_iter().collect::<Vec<_>>(), [(3, [1, 2])]);
        // Made again with the null; the next boundary publishes none.
        slots.update(3, Some(([1, 2], heap_epoch.load(Ordering::Acquire))));
        assert!(!note_nulls_published(&seen, 1, &heap_epoch));
        assert!(slots.take_stale(heap_epoch.load(Ordering::Acquire)).is_none(), "no churn without a new null");
    }

    #[test]
    fn provisional_slots_are_made_again_only_once_the_heap_epoch_moves() {
        let mut slots = ProvisionalSlots::default();
        slots.update(3, Some(([1, 2], 7)));
        slots.update(9, Some(([4, 5], 7)));
        // Unchanged epoch: nothing to encode, every submission.
        assert!(slots.take_stale(7).is_none());
        assert!(slots.take_stale(7).is_none());
        // Finer levels published or a GPU write: all of them, at once.
        let stale = slots.take_stale(8).expect("refresh once the epoch moves");
        assert_eq!(stale.into_iter().collect::<Vec<_>>(), [(3, [1, 2]), (9, [4, 5])]);
        // Encoding again records only those still provisional.
        slots.update(9, Some(([4, 5], 8)));
        assert!(slots.take_stale(8).is_none());
        assert_eq!(slots.take_stale(9).expect("still provisional").into_keys().collect::<Vec<_>>(), [9]);
    }

    #[test]
    fn resolved_provisional_slots_are_dropped() {
        let mut slots = ProvisionalSlots::default();
        slots.update(3, Some(([1, 2], 7)));
        slots.update(9, Some(([4, 5], 7)));
        slots.update(3, None);
        assert_eq!(slots.take_stale(8).expect("slot 9").into_keys().collect::<Vec<_>>(), [9]);
        // Made again with all of its levels shown (or nulled): resolved.
        slots.update(9, Some(([4, 5], 8)));
        slots.update(9, None);
        assert!(slots.slots.is_empty());
        assert!(slots.take_stale(9).is_none());
    }

    #[test]
    fn an_epoch_bump_during_encoding_makes_the_slot_again() {
        let mut slots = ProvisionalSlots::default();
        slots.update(1, Some(([1, 1], 10)));
        assert!(slots.take_stale(10).is_none());
        // Taken at 11; slot 1 is encoded again having read 11, but slot 2 was
        // encoded having read 10 while 11 was published: the older epoch holds.
        let _ = slots.take_stale(11).expect("epoch moved");
        slots.update(1, Some(([1, 1], 11)));
        slots.update(2, Some(([2, 2], 10)));
        assert_eq!(slots.take_stale(11).expect("bump raced the encode").into_keys().collect::<Vec<_>>(), [1, 2]);
        // Encoded having read 11, then 12 published: made again.
        slots.update(5, Some(([5, 5], 11)));
        assert!(slots.take_stale(12).is_some());
    }

    fn quiet(changes: u64) -> TextureFacts {
        TextureFacts { changes, requested_mip: 2, alloc_first_mip: 0, ..Default::default() }
    }

    /// Counting as with VICTORY_METAL_PROVISIONAL_GEN_SKIP=1.
    fn counted(value: u32) -> ChangeCounted<u32> {
        ChangeCounted::with_counting(value, true)
    }

    fn count(content: &ChangeCounted<u32>) -> u64 {
        content.changes().expect("counting")
    }

    /// The lock-free recheck as `ProvisionalToken::unchanged_since_observed`
    /// runs it, with the texture's flags quiet.
    fn recheck(content: &ChangeCounted<u32>, observed: u64) -> bool {
        content.quiet_read(quiet).is_some_and(|(_, facts)| unchanged_since(observed, 2, facts))
    }

    /// A full check that kept the slot, with the counter read before it.
    fn observe(content: &ChangeCounted<u32>) -> u64 {
        let before = content.changes();
        let _read = *content.lock().unwrap();
        observed_after_check(before, true, false)
    }

    #[test]
    fn an_unchanged_null_token_is_kept_without_a_full_check() {
        let content = counted(0);
        let observed = observe(&content);
        assert_ne!(observed, UNOBSERVED);
        // Read-only locks (other views, the upload batch) change nothing.
        for _ in 0..10 {
            assert_eq!(*content.lock().unwrap(), 0);
            assert!(recheck(&content, observed));
        }
        // A coarser view of the same texture asks for nothing finer.
        assert!(unchanged_since(observed, 3, quiet(count(&content))));
    }

    #[test]
    fn a_token_never_fully_checked_or_failing_its_check_takes_the_full_check() {
        assert!(!unchanged_since(UNOBSERVED, 2, quiet(UNOBSERVED)));
        assert_eq!(observed_after_check(Some(4), false, false), UNOBSERVED);
        // Levels read as all filled while fully uploaded: no content to vouch for.
        assert_eq!(observed_after_check(Some(4), true, true), UNOBSERVED);
        assert_eq!(observed_after_check(Some(4), true, false), 4);
        // Read while a writer held the content: its change is not vouched for.
        assert_eq!(observed_after_check(Some(5), true, false), UNOBSERVED);
        // Counting off: nothing observed, never skipped.
        assert_eq!(observed_after_check(None, true, false), UNOBSERVED);
    }

    #[test]
    fn an_active_writer_holding_the_content_is_never_skipped() {
        // (a) DirectStorage's `streamed_bytes_written` holds the content
        // mutably (validity written) and has not yet set `dirty` nor dropped
        // the guard: the count is odd, so the recheck refuses and the full
        // check waits for the lock and sees the write.
        let content = counted(0);
        let observed = observe(&content);
        let mut writer = content.lock().unwrap();
        // A guard that only reads leaves the count even.
        assert_eq!(*writer, 0);
        assert_eq!(count(&content), observed);
        *writer = 1;
        let mid_write = count(&content);
        assert_eq!(mid_write & 1, 1, "odd while the writer holds it");
        assert!(content.quiet_read(quiet).is_none());
        assert!(!unchanged_since(observed, 2, quiet(mid_write)));
        // Its flags not set yet (`dirty` still clear): the parity alone refuses.
        assert!(!recheck(&content, observed));
        // Several mutable derefs of one guard count once.
        *writer = 2;
        assert_eq!(count(&content), mid_write);
        // Restoring a regrow copy meanwhile keeps the parity.
        content.note_change();
        assert_eq!(count(&content) & 1, 1);
        // A full check that read the count now leaves nothing observed.
        assert_eq!(observed_after_check(content.changes(), true, false), UNOBSERVED);
        drop(writer);
        assert_eq!(count(&content) & 1, 0);
    }

    #[test]
    fn a_writer_holding_the_lock_before_its_first_change_is_never_skipped() {
        // `streamed_bytes_written` and every other writer take `lock_mut`:
        // between acquiring the lock and the first `DerefMut` (or a flag
        // stored beside the value) the count is already odd, so the
        // lock-free recheck cannot pass in that window.
        let content = counted(0);
        let observed = observe(&content);
        let writer = content.lock_mut().unwrap();
        // Not yet changed through the guard: only read so far.
        assert_eq!(*writer, 0);
        assert_eq!(count(&content), observed + 1, "odd from the lock on");
        assert!(content.quiet_read(quiet).is_none());
        assert!(!recheck(&content, observed));
        assert_eq!(observed_after_check(content.changes(), true, false), UNOBSERVED);
        // A reader on another thread meanwhile refuses too.
        std::thread::scope(|scope| {
            assert!(!scope.spawn(|| recheck(&content, observed)).join().unwrap());
        });
        drop(writer);
        // Even again and past the observation, whether or not it changed.
        assert_eq!(count(&content), observed + 2);
        assert!(!recheck(&content, observed));
        // A plain `lock` that only reads still leaves the count alone.
        let observed = observe(&content);
        assert_eq!(*content.lock().unwrap(), 0);
        assert!(recheck(&content, observed));
        // `lock_mut` then `DerefMut` counts the section once.
        *content.lock_mut().unwrap() = 1;
        assert_eq!(count(&content), observed + 2);
    }

    #[test]
    fn a_writer_waiting_for_the_lock_is_never_skipped() {
        // DirectStorage's writer announced itself and waits for (or just won)
        // the lock, before it made the count odd: the count alone still reads
        // even and unchanged, the announcement refuses.
        let content = counted(0);
        let observed = observe(&content);
        let held = content.value.lock().unwrap();
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| { *content.lock_mut().unwrap() = 1; });
            while content.writers.load(Ordering::SeqCst) == 0 { std::thread::yield_now(); }
            assert_eq!(count(&content), observed, "not odd yet: still waiting for the lock");
            assert!(content.quiet_read(quiet).is_none());
            assert!(!recheck(&content, observed));
            drop(held);
            writer.join().unwrap();
        });
        assert_eq!(content.writers.load(Ordering::SeqCst), 0);
        assert_eq!(count(&content), observed + 2);
        assert!(!recheck(&content, observed));
    }

    #[test]
    fn overlapping_writers_stay_announced_until_the_last_is_done() {
        let content = counted(0);
        let observed = observe(&content);
        let first = content.announce_writer();
        let second = content.announce_writer();
        assert_eq!(count(&content), observed);
        assert!(!recheck(&content, observed));
        // The first one done: the second still waits for the lock.
        drop(first);
        assert!(!recheck(&content, observed));
        drop(second);
        assert!(recheck(&content, observed));
        // Announced between the two loads of the count: refused at the end.
        let read = content.quiet_read(|changes| {
            std::mem::forget(content.announce_writer());
            quiet(changes)
        });
        assert!(read.is_none());
        content.writers.fetch_sub(1, Ordering::SeqCst);
        // A writer done: withdrawn after the count moved on.
        let mut writer = content.lock_mut().unwrap();
        assert_eq!(content.writers.load(Ordering::SeqCst), 1);
        *writer = 1;
        drop(writer);
        assert_eq!(content.writers.load(Ordering::SeqCst), 0);
        assert!(!recheck(&content, observed));
        // A reading guard announces nothing.
        let observed = observe(&content);
        let reader = content.lock().unwrap();
        assert_eq!(content.writers.load(Ordering::SeqCst), 0);
        assert!(recheck(&content, observed));
        drop(reader);
    }

    #[test]
    fn a_writer_that_finished_is_never_skipped() {
        // (b) The guard dropped (count even again) before or after `dirty`
        // was set: the count moved past the observation either way.
        let content = counted(0);
        let observed = observe(&content);
        *content.lock().unwrap() = 1;
        let after = count(&content);
        assert_eq!(after & 1, 0);
        assert_eq!(after, observed + 2);
        assert!(!recheck(&content, observed));
        assert!(!unchanged_since(observed, 2, quiet(after)));
    }

    #[test]
    fn a_writer_starting_during_the_quiet_read_is_seen() {
        let content = counted(0);
        let observed = observe(&content);
        // The first load saw an even count; a writer took the content
        // before the second one: refused.
        let read = content.quiet_read(|changes| {
            content.changes.fetch_add(1, Ordering::Relaxed);
            quiet(changes)
        });
        assert!(read.is_none());
        content.changes.fetch_add(1, Ordering::Relaxed);
        assert!(!recheck(&content, observed));
    }

    #[test]
    fn counting_off_touches_no_counter() {
        // (c) VICTORY_METAL_PROVISIONAL_GEN_SKIP off: no guard, `get_mut`
        // or `note_change` updates the counter, and nothing is read from it.
        let mut content = ChangeCounted::with_counting(0u32, false);
        *content.lock().unwrap() = 1;
        assert_eq!(*content.lock().unwrap(), 1);
        drop(content.lock_mut().unwrap());
        content.note_change();
        *content.get_mut().unwrap() = 2;
        drop(content.announce_writer());
        let writer = content.lock_mut().unwrap();
        assert_eq!(content.writers.load(Ordering::Relaxed), 0);
        drop(writer);
        assert_eq!(content.changes.load(Ordering::Relaxed), 0);
        assert!(content.changes().is_none());
        assert!(content.quiet_read(quiet).is_none());
        assert_eq!(observe(&content), UNOBSERVED);
        assert!(!recheck(&content, 0));
    }

    #[test]
    fn a_content_change_or_upload_wakes_the_token_at_once() {
        let content = counted(0);
        let observed = observe(&content);
        // An upload published (or any validity write) under the lock.
        *content.lock().unwrap() += 1;
        assert!(!recheck(&content, observed));
        // Re-observed by the full check, kept again until the next change.
        let observed = observe(&content);
        assert!(recheck(&content, observed));
        // Restoring a regrow copy (state beside the value) counts too.
        content.note_change();
        assert!(!recheck(&content, observed));
        // A full upload queued without a content change yet.
        let observed = observe(&content);
        assert!(!unchanged_since(observed, 2, TextureFacts { fully_uploaded: true, ..quiet(count(&content)) }));
    }

    #[test]
    fn a_change_made_while_the_full_check_waits_for_the_lock_is_not_lost() {
        let content = counted(0);
        let before = content.changes();
        // A writer changes the value after the counter was read and before
        // the check reads it: the check sees the new value, yet the count it
        // keeps is the old one, so the next pass checks in full once more.
        *content.lock().unwrap() = 7;
        let observed = observed_after_check(before, true, false);
        assert!(!recheck(&content, observed));
    }

    #[test]
    fn a_poisoned_content_lock_still_counts_changes() {
        let content = std::sync::Arc::new(counted(0));
        let observed = observe(&content);
        let writer = std::sync::Arc::clone(&content);
        let poison = true;
        let _ = std::thread::spawn(move || {
            let mut guard = writer.lock().unwrap();
            *guard = 1;
            if poison { panic!("poison the lock mid-change"); }
        }).join();
        // Unwinding dropped the guard: even again, past the observation.
        assert_eq!(count(&content) & 1, 0);
        // A writer on the poisoned lock (and one unwinding) withdraws too.
        let writer = std::sync::Arc::clone(&content);
        let _ = std::thread::spawn(move || {
            let _guard = writer.lock_mut().unwrap_or_else(|e| e.into_inner());
            if poison { panic!("unwind a writer"); }
        }).join();
        assert_eq!(content.writers.load(Ordering::SeqCst), 0);
        drop(content.lock_mut().unwrap_or_else(|e| e.into_inner()));
        assert_eq!(content.writers.load(Ordering::SeqCst), 0);
        assert_eq!(count(&content) & 1, 0);
        let guard = content.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(*guard, 1);
        drop(guard);
        assert!(!recheck(&content, observed));
        let mut owned = std::sync::Arc::try_unwrap(content).ok().expect("sole owner");
        let before = count(&owned);
        *owned.get_mut().unwrap_or_else(|e| e.into_inner()) = 2;
        assert_ne!(count(&owned), before);
        assert_eq!(count(&owned) & 1, 0);
    }

    #[test]
    fn a_refused_park_names_the_first_fact_that_failed() {
        let now = quiet(4);
        assert_eq!(refusal(4, 2, now), None);
        assert_eq!(refusal(UNOBSERVED, 2, now), Some(Refusal::Unobserved));
        assert_eq!(refusal(4, 2, quiet(6)), Some(Refusal::Changed));
        assert_eq!(refusal(5, 2, quiet(5)), Some(Refusal::Changed), "odd: a writer holds it");
        assert_eq!(refusal(4, 2, TextureFacts { evicted: true, dirty: true, ..now }), Some(Refusal::Evicted));
        assert_eq!(refusal(4, 2, TextureFacts { dirty: true, mip_hole: true, ..now }), Some(Refusal::Dirty));
        assert_eq!(refusal(4, 2, TextureFacts { remap_kept: true, ..now }), Some(Refusal::RemapKept));
        assert_eq!(refusal(4, 2, TextureFacts { fully_uploaded: true, ..now }), Some(Refusal::FullyUploaded));
        assert_eq!(refusal(4, 2, TextureFacts { mip_hole: true, ..now }), Some(Refusal::MipHole));
        assert_eq!(refusal(4, 2, TextureFacts { alloc_first_mip: 3, requested_mip: 3, ..now }), Some(Refusal::Trimmed));
        assert_eq!(refusal(4, 1, now), Some(Refusal::FinerRequested));
        // `unchanged_since` is exactly no refusal.
        for facts in [now, quiet(6), TextureFacts { mip_hole: true, ..now }] {
            assert_eq!(unchanged_since(4, 2, facts), refusal(4, 2, facts).is_none());
        }
    }

    #[test]
    fn a_park_refused_by_its_check_keeps_the_reason_and_counts_it() {
        let wake = TextureWake::with_queue(Some(Arc::default()));
        assert_eq!(park_or_refusal(&wake, || None), Ok(wake.id()));
        assert_eq!(park_or_refusal(&wake, || Some(Refusal::MipHole)), Err(Refusal::MipHole));
        let off = TextureWake::with_queue(None);
        assert_eq!(park_or_refusal(&off, || None), Err(Refusal::Unobserved), "index off: never parked");
        assert_eq!(note_park(Ok(7)), Some(7));
        assert_eq!(note_park(Err(Refusal::MipHole)), None);
    }

    #[test]
    fn commit_remap_and_eviction_wake_the_token_at_once() {
        let content = counted(0);
        let observed = observe(&content);
        let now = quiet(count(&content));
        // A title write or a commit of its memory found at staging: dirty.
        assert!(!unchanged_since(observed, 2, TextureFacts { dirty: true, ..now }));
        // A remap that kept it in the cache.
        assert!(!unchanged_since(observed, 2, TextureFacts { remap_kept: true, ..now }));
        // A remap or replacement that took it out.
        assert!(!unchanged_since(observed, 2, TextureFacts { evicted: true, ..now }));
        // Another view asked for finer levels than were queued.
        assert!(!unchanged_since(observed, 2, TextureFacts { requested_mip: 3, ..now }));
        assert!(!unchanged_since(observed, 1, now));
        // A level the trimmed texture does not hold.
        assert!(!unchanged_since(observed, 2, TextureFacts { alloc_first_mip: 3, requested_mip: 3, ..now }));
        // Flags cleared again with no content change: kept.
        assert!(unchanged_since(observed, 2, now));
    }

    // VICTORY_METAL_PROVISIONAL_INDEX.

    /// A texture's watched state as `MetalTexture` holds it, on its own
    /// queue (the index on), or with none (the index off).
    struct Watched {
        wake: Arc<TextureWake>,
        queue: Option<Arc<WakeQueue>>,
        content: ChangeCounted<u32>,
        dirty: WatchedBool,
        evicted: WatchedBool,
        remap_kept: WatchedBool,
        fully_uploaded: WatchedBool,
        mip_hole: MipHole,
        requested_mip: WatchedU32,
        alloc_first_mip: u32,
    }

    impl Watched {
        fn new(index: bool) -> Self {
            let queue = index.then(|| Arc::new(WakeQueue::default()));
            let wake = TextureWake::with_queue(queue.clone());
            Self {
                content: ChangeCounted { wake: Some(Arc::clone(&wake)), ..counted(0) },
                dirty: WatchedBool::new(false, &wake),
                evicted: WatchedBool::new(false, &wake),
                remap_kept: WatchedBool::new(false, &wake),
                fully_uploaded: WatchedBool::new(false, &wake),
                mip_hole: MipHole::new(&wake),
                requested_mip: WatchedU32::new(2, &wake),
                alloc_first_mip: 0,
                wake,
                queue,
            }
        }

        /// What `upgrade_texture_format_views` makes on the blit path
        /// before installing it: `requested_mip` and a hole at the finest
        /// level the blit copied (`copied`, past `mips` 3 when none).
        fn replacement(copied: u32) -> Self {
            let w = Self::new(true);
            let w = Self { requested_mip: WatchedU32::new(3, &w.wake), ..w };
            w.requested_mip.fetch_min(copied, Ordering::AcqRel);
            if copied < 3 { w.mip_hole.open_at(copied); }
            w
        }

        /// `TextureUploads::add` in a batch of its own.
        fn add(&self, first_mip: u32, mapping_free: bool, committed: bool) -> bool {
            Batch::default().add(self, first_mip, mapping_free, committed)
        }

        fn id(&self) -> u64 {
            self.wake.id()
        }

        /// A staging of levels `staged..` that found some unreadable.
        fn hole_at(&self, staged: u32) {
            note_staged_levels(&self.mip_hole, &self.requested_mip, self.alloc_first_mip, staged, false);
        }

        /// A staging of levels `staged..` that read them all.
        fn read_all(&self, staged: u32) {
            note_staged_levels(&self.mip_hole, &self.requested_mip, self.alloc_first_mip, staged, true);
        }

        /// `ProvisionalToken::texture_unchanged`.
        fn unchanged(&self, observed: u64) -> bool {
            self.content.quiet_read(|changes| TextureFacts {
                changes,
                evicted: self.evicted.load(Ordering::Acquire),
                dirty: self.dirty.load(Ordering::Acquire),
                remap_kept: self.remap_kept.load(Ordering::Acquire),
                fully_uploaded: self.fully_uploaded.load(Ordering::Acquire),
                mip_hole: self.mip_hole.holed(),
                requested_mip: self.requested_mip.load(Ordering::Relaxed),
                alloc_first_mip: self.alloc_first_mip,
            }).is_some_and(|(_, facts)| unchanged_since(observed, 2, facts))
        }

        /// `ProvisionalToken::park_key` after a full check that kept it.
        fn park_key(&self) -> Option<u64> {
            let observed = observe(&self.content);
            park_if_unchanged(&self.wake, || self.unchanged(observed))
        }

        fn woken(&self) -> Vec<u64> {
            self.queue.as_ref().expect("index on").take()
        }
    }

    /// One `TextureUploads` batch: `add_impl` looks at a holed texture once
    /// (`hole_checked`) until `flush` ends the batch, also one that queued
    /// no upload.
    #[derive(Default)]
    struct Batch {
        hole_checked: bool,
    }

    impl Batch {
        /// `add_impl` for levels `first_mip..`, its staging finding the
        /// mapping free or busy and the memory committed or not. Returns
        /// whether it staged.
        fn add(&mut self, t: &Watched, first_mip: u32, mapping_free: bool, committed: bool) -> bool {
            let prior = t.requested_mip.fetch_min(first_mip, Ordering::Relaxed);
            let dirty = t.dirty.load(Ordering::Acquire);
            let holed = t.mip_hole.holed() && !self.hole_checked;
            if !add_stages(false, first_mip, prior, dirty, true, false, holed) { return false; }
            if holed { self.hole_checked = true; }
            let staged = prior.min(first_mip).max(t.alloc_first_mip);
            note_staged_levels(&t.mip_hole, &t.requested_mip, t.alloc_first_mip, staged, mapping_free && committed);
            true
        }

        fn flush(&mut self) {
            self.hole_checked = false;
        }
    }

    /// The boundary as `refresh_evicted_slots_locked` runs it with the
    /// index: woken textures first, then the stale slots, each kept and
    /// parked when `park` names its texture. Returns the slots visited.
    fn boundary(slots: &mut ProvisionalSlots, woken: &[u64], epoch: u64, park: impl Fn(u32) -> Option<u64>) -> Vec<u32> {
        slots.wake(woken);
        let mut visited = Vec::new();
        for (slot, key) in slots.take_stale(epoch).into_iter().flatten() {
            visited.push(slot);
            match park(slot) {
                Some(texture) => slots.park(slot, key, texture, epoch),
                None => slots.update(slot, Some((key, epoch))),
            }
        }
        visited
    }

    #[test]
    fn an_untouched_null_texture_is_parked_kept_and_never_visited() {
        let t = Watched::new(true);
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        // The first move takes it in full and parks it.
        assert_eq!(boundary(&mut slots, &[], 2, |_| t.park_key()), [4]);
        assert_eq!(slots.parked.len(), 1);
        // Unrelated moves: not visited, never lost, still provisional.
        for epoch in 3..200 {
            assert!(boundary(&mut slots, &t.woken(), epoch, |_| unreachable!("parked")).is_empty());
            assert!(slots.contains(4));
            assert_eq!(slots.get(4), Some([7, 1]));
            assert!(!slots.is_empty());
        }
        // Other textures' writes do not wake it.
        let other = Watched::new(true);
        assert!(other.park_key().is_some());
        other.dirty.store(true, Ordering::Release);
        assert_eq!(boundary(&mut slots, &other.woken(), 200, |_| unreachable!("parked")), [0u32; 0]);
        assert!(slots.contains(4));
    }

    /// Every write of what `unchanged_since` reads, each a change.
    fn every_change() -> [(&'static str, fn(&Watched)); 11] {
        [
            ("content write", |t: &Watched| *t.content.lock().unwrap() = 9),
            ("content lock_mut", |t: &Watched| drop(t.content.lock_mut().unwrap())),
            ("regrow copy restored", |t: &Watched| t.content.note_change()),
            ("evicted", |t: &Watched| t.evicted.store(true, Ordering::Release)),
            ("dirty", |t: &Watched| t.dirty.store(true, Ordering::Release)),
            ("remap_kept", |t: &Watched| t.remap_kept.store(true, Ordering::Release)),
            ("remap_kept cleared", |t: &Watched| { t.remap_kept.store(true, Ordering::Release); t.remap_kept.swap(false, Ordering::AcqRel); }),
            ("fully_uploaded", |t: &Watched| t.fully_uploaded.store(true, Ordering::Release)),
            ("mip hole", |t: &Watched| t.hole_at(2)),
            ("requested_mip finer", |t: &Watched| { t.requested_mip.fetch_min(1, Ordering::Relaxed); }),
            ("requested_mip stored", |t: &Watched| t.requested_mip.store(5, Ordering::Relaxed)),
        ]
    }

    #[test]
    fn any_change_of_the_texture_wakes_its_parked_slots_at_once() {
        for (what, change) in every_change() {
            let t = Watched::new(true);
            let mut slots = ProvisionalSlots::default();
            slots.update(4, Some(([7, 1], 1)));
            slots.update(6, Some(([8, 1], 1)));
            assert_eq!(boundary(&mut slots, &[], 2, |_| t.park_key()), [4, 6], "{what}");
            change(&t);
            let woken = t.woken();
            assert_eq!(woken, [t.id()], "{what}: queued once");
            // Both of its slots come back and are checked in full.
            assert_eq!(boundary(&mut slots, &woken, 3, |_| None), [4, 6], "{what}");
            assert!(slots.parked.is_empty(), "{what}");
            // Not quiet any more: a full check does not park it again,
            // except for the changes that leave it quiet (a content write).
            assert_eq!(boundary(&mut slots, &[], 4, |_| t.park_key()), [4, 6], "{what}");
        }
    }

    #[test]
    fn a_woken_slot_is_due_at_once_when_the_epoch_moved_since_it_was_kept() {
        let t = Watched::new(true);
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        boundary(&mut slots, &[], 2, |_| t.park_key());
        // Epoch moves while parked, then a change: due at the next boundary
        // even without another move.
        assert!(boundary(&mut slots, &[], 5, |_| unreachable!()).is_empty());
        t.dirty.store(true, Ordering::Release);
        assert_eq!(boundary(&mut slots, &t.woken(), 5, |_| None), [4]);
        // Woken within its own epoch: at the next move, as without the index.
        let t = Watched::new(true);
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        boundary(&mut slots, &[], 2, |_| t.park_key());
        t.dirty.store(true, Ordering::Release);
        assert!(boundary(&mut slots, &t.woken(), 2, |_| None).is_empty());
        assert!(slots.contains(4));
        assert_eq!(boundary(&mut slots, &[], 3, |_| None), [4]);
    }

    #[test]
    fn a_dropped_texture_wakes_its_parked_slots() {
        let t = Watched::new(true);
        let queue = t.queue.clone().expect("index on");
        let id = t.id();
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        boundary(&mut slots, &[], 2, |_| t.park_key());
        drop(t);
        let woken = queue.take();
        assert_eq!(woken, [id]);
        assert_eq!(boundary(&mut slots, &woken, 3, |_| None), [4]);
        // A texture dropped while not armed queues nothing.
        let t = Watched::new(true);
        let queue = t.queue.clone().expect("index on");
        drop(t);
        assert!(queue.take().is_empty());
    }

    #[test]
    fn writes_that_change_nothing_do_not_wake() {
        let t = Watched::new(true);
        assert!(t.park_key().is_some());
        // Stores of the value it holds, a coarser request, a reading guard:
        // the full check of another slot of the texture does these.
        t.dirty.store(false, Ordering::Release);
        t.remap_kept.swap(false, Ordering::AcqRel);
        t.requested_mip.fetch_min(3, Ordering::Relaxed);
        t.requested_mip.store(2, Ordering::Relaxed);
        assert_eq!(*t.content.lock().unwrap(), 0);
        assert!(t.woken().is_empty());
        assert!(t.unchanged(count(&t.content)));
    }

    #[test]
    fn a_texture_that_is_not_quiet_is_never_parked() {
        // Waiting for memory to be committed (a hole left by its staging), a
        // title write, a remap, a finer request, a full upload, or a content
        // writer active: checked in full at every move, never dropped.
        let not_quiet: [(&str, fn(&Watched)); 7] = [
            ("dirty", |t: &Watched| t.dirty.store(true, Ordering::Release)),
            ("evicted", |t: &Watched| t.evicted.store(true, Ordering::Release)),
            ("remap_kept", |t: &Watched| t.remap_kept.store(true, Ordering::Release)),
            ("finer level to queue", |t: &Watched| t.requested_mip.store(3, Ordering::Relaxed)),
            ("fully uploaded", |t: &Watched| t.fully_uploaded.store(true, Ordering::Release)),
            ("trimmed", |_: &Watched| {}),
            // A first fill: `add` lowered `requested_mip` to the view's
            // level, the staging found that level's memory not committed
            // and returned early: `dirty` stays clear, only the hole is set.
            ("first-fill hole (clean)", |t: &Watched| t.hole_at(2)),
        ];
        for (what, set) in not_quiet {
            let mut t = Watched::new(true);
            if what == "trimmed" { t.alloc_first_mip = 3; }
            set(&t);
            let mut slots = ProvisionalSlots::default();
            slots.update(4, Some(([7, 1], 1)));
            for epoch in 2..6 {
                assert_eq!(boundary(&mut slots, &t.woken(), epoch, |_| t.park_key()), [4], "{what}");
                assert!(slots.parked.is_empty(), "{what}");
            }
            // Once the memory is in and a staging reads every level: parked.
            if what == "first-fill hole (clean)" {
                assert!(!t.dirty.load(Ordering::Acquire), "never cheats through dirty");
                assert!(!t.unchanged(count(&t.content)));
                t.read_all(2);
                assert_eq!(boundary(&mut slots, &t.woken(), 6, |_| t.park_key()), [4]);
                assert_eq!(slots.parked.len(), 1);
                // A hole found again (a remap took the memory) wakes it.
                t.hole_at(2);
                assert_eq!(boundary(&mut slots, &t.woken(), 7, |_| t.park_key()), [4]);
                assert!(slots.parked.is_empty());
            }
        }
        // A writer holding the content while the slot is kept.
        let t = Watched::new(true);
        let writer = t.content.lock_mut().unwrap();
        assert!(park_if_unchanged(&t.wake, || t.unchanged(count(&t.content) - 1)).is_none());
        drop(writer);
    }

    #[test]
    fn a_change_racing_the_parking_check_is_never_lost() {
        // Stored after the full check read the count, before the wake was
        // armed: the check after arming sees it, so the slot is not parked.
        let t = Watched::new(true);
        let observed = observe(&t.content);
        *t.content.lock().unwrap() = 1;
        assert!(t.woken().is_empty(), "not armed yet");
        assert!(park_if_unchanged(&t.wake, || t.unchanged(observed)).is_none());
        // Stored after arming: queued, whatever the check read.
        let t = Watched::new(true);
        let observed = observe(&t.content);
        let parked = park_if_unchanged(&t.wake, || {
            let unchanged = t.unchanged(observed);
            t.dirty.store(true, Ordering::Release);
            unchanged
        });
        assert_eq!(parked, Some(t.id()));
        assert_eq!(t.woken(), [t.id()]);
        // Another thread's writes after parking: each arming queues once.
        let t = Watched::new(true);
        assert!(t.park_key().is_some());
        std::thread::scope(|scope| {
            for _ in 0..4 { scope.spawn(|| t.evicted.store(true, Ordering::Release)); }
        });
        assert_eq!(t.woken(), [t.id()]);
    }

    #[test]
    fn a_new_texture_never_takes_a_dropped_ones_parked_slots() {
        let first = Watched::new(true);
        let queue = first.queue.clone().expect("index on");
        let first_id = first.id();
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        boundary(&mut slots, &[], 2, |_| first.park_key());
        drop(first);
        // A texture made next, wherever it lands, has an id of its own.
        let second = Watched::new(true);
        assert_ne!(second.id(), first_id);
        assert!(second.id() > first_id);
        slots.update(9, Some(([3, 1], 2)));
        boundary(&mut slots, &[], 3, |_| second.park_key());
        // Its wake brings back only its own slot ...
        second.dirty.store(true, Ordering::Release);
        assert_eq!(boundary(&mut slots, &second.woken(), 4, |_| None), [9]);
        // ... and the dropped one's queued wake only the dropped one's.
        assert_eq!(boundary(&mut slots, &queue.take(), 5, |_| None), [4, 9]);
        assert!(slots.parked.is_empty() && slots.by_texture.is_empty());
    }

    #[test]
    fn writing_or_clearing_a_parked_slot_takes_it_out_of_the_index() {
        let t = Watched::new(true);
        let mut slots = ProvisionalSlots::default();
        for slot in [1, 2, 3] { slots.update(slot, Some(([slot, 1], 1))); }
        boundary(&mut slots, &[], 2, |_| t.park_key());
        assert_eq!(slots.parked.len(), 3);
        // Written again as provisional on another record: active, due at the next move.
        slots.update(1, Some(([5, 5], 2)));
        assert_eq!(slots.get(1), Some([5, 5]));
        // Written with all levels shown (or anything else).
        slots.update(2, None);
        assert!(!slots.contains(2));
        // The pure pass clears it.
        assert!(slots.clear(3));
        assert!(!slots.clear(3));
        assert!(slots.parked.is_empty() && slots.by_texture.is_empty());
        // The texture's wake finds nothing parked; slot 1 still due.
        t.dirty.store(true, Ordering::Release);
        assert_eq!(boundary(&mut slots, &t.woken(), 3, |_| None), [1]);
    }

    #[test]
    fn one_texture_parked_in_several_heaps_wakes_in_all() {
        let t = Watched::new(true);
        let mut a = ProvisionalSlots::default();
        let mut b = ProvisionalSlots::default();
        a.update(1, Some(([1, 1], 1)));
        b.update(7, Some(([7, 1], 1)));
        boundary(&mut a, &[], 2, |_| t.park_key());
        boundary(&mut b, &[], 2, |_| t.park_key());
        t.fully_uploaded.store(true, Ordering::Release);
        let woken = t.woken();
        assert_eq!(woken, [t.id()]);
        assert_eq!(a.wake(&woken), 1);
        assert_eq!(b.wake(&woken), 1);
        assert_eq!(a.take_stale(3).expect("woken").into_keys().collect::<Vec<_>>(), [1]);
        assert_eq!(b.take_stale(3).expect("woken").into_keys().collect::<Vec<_>>(), [7]);
    }

    #[test]
    fn index_off_is_the_plain_atomics_and_parks_nothing() {
        let t = Watched::new(false);
        // Counting follows VICTORY_METAL_PROVISIONAL_GEN_SKIP alone.
        let content = ChangeCounted::watched(0u32, &t.wake);
        assert_eq!(content.changes().is_some(), gen_skip());
        assert!(!t.wake.arm());
        assert!(t.park_key().is_none());
        assert!(park_if_unchanged(&t.wake, || true).is_none());
        t.dirty.store(true, Ordering::Release);
        assert!(t.dirty.load(Ordering::Acquire));
        assert!(!t.remap_kept.swap(false, Ordering::AcqRel));
        assert_eq!(t.requested_mip.fetch_min(1, Ordering::Relaxed), 2);
        t.requested_mip.store(4, Ordering::Relaxed);
        assert_eq!(t.requested_mip.load(Ordering::Relaxed), 4);
        assert!(!t.wake.armed.load(Ordering::Relaxed));
        // Slots behave as without the index: every move visits them all.
        let mut slots = ProvisionalSlots::default();
        slots.update(3, Some(([1, 2], 7)));
        slots.update(9, Some(([4, 5], 7)));
        assert_eq!(slots.wake(&[t.id()]), 0);
        for epoch in 8..12 {
            assert_eq!(boundary(&mut slots, &[], epoch, |_| t.park_key()), [3, 9]);
        }
        assert!(slots.parked.is_empty());
    }

    #[test]
    fn a_streaming_writer_holding_the_content_before_its_change_is_never_passed_over() {
        // DirectStorage's `streamed_bytes_written` takes the content lock and
        // is preempted before it changes anything. A boundary after an
        // unrelated epoch move must still send the parked slot to the full
        // check, which waits for the writer and sees its change, as it does
        // without the index.
        let t = Watched::new(true);
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        assert_eq!(boundary(&mut slots, &[], 2, |_| t.park_key()), [4]);
        assert_eq!(slots.parked.len(), 1);
        // Hold the raw lock so the writer stops between its wake and its lock.
        let held = t.content.value.lock().unwrap();
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let content = &t.content;
            let writer = scope.spawn(move || {
                let mut guard = content.lock_mut().unwrap();
                // Holds the content, nothing changed yet: paused here.
                locked_tx.send(()).unwrap();
                resume_rx.recv().unwrap();
                *guard = 1;
            });
            // Woken while it still waits for the lock: so at any point after
            // it holds the lock, a boundary finds it among the woken.
            let woken = loop {
                let woken = t.woken();
                if !woken.is_empty() { break woken; }
                std::thread::yield_now();
            };
            assert_eq!(woken, [t.id()]);
            assert!(locked_rx.try_recv().is_err(), "woken before the writer holds the lock");
            // Now the writer holds the lock, paused before any change.
            drop(held);
            locked_rx.recv().unwrap();
            // The boundary after an unrelated move takes the slot back ...
            assert_eq!(slots.wake(&woken), 1);
            let mut full_checks = Vec::new();
            let taken = slots.take_stale(3).expect("woken slot due at the move");
            for (slot, key) in taken {
                // ... and its full check waits for the writer, then sees its
                // change: the writer is resumed while this check waits.
                resume_tx.send(()).unwrap();
                let seen = *t.content.lock().unwrap();
                full_checks.push((slot, seen));
                // Parked again only once the writer withdrew; either way
                // never lost.
                match t.park_key() {
                    Some(texture) => slots.park(slot, key, texture, 3),
                    None => slots.update(slot, Some((key, 3))),
                }
            }
            writer.join().unwrap();
            assert_eq!(full_checks, [(4, 1)], "the full check observed the writer's change");
        });
        assert!(slots.contains(4));
        // A full check that wins the lock before a woken writer gets it
        // reads the old value but cannot park: the writer is announced.
        let t = Watched::new(true);
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([7, 1], 1)));
        boundary(&mut slots, &[], 2, |_| t.park_key());
        let intent = t.content.announce_writer();
        t.content.woken();
        let woken = t.woken();
        assert_eq!(boundary(&mut slots, &woken, 3, |_| t.park_key()), [4]);
        assert!(slots.parked.is_empty(), "never parked while a writer is announced");
        drop(intent);
    }

    #[test]
    fn a_second_writer_never_lets_a_take_drain_the_queue_before_the_first_push() {
        // Writer A clears `armed` and is preempted before its push; writer B
        // reads `armed` cleared, skips the queue, and holds the content; the
        // boundary's take must still find the texture. Held queue lock =
        // writer A paused anywhere between its armed check and its push.
        let t = Watched::new(true);
        let queue = t.queue.clone().expect("index on");
        assert!(t.park_key().is_some());
        let held = queue.0.lock().unwrap();
        let (b_done_tx, b_done_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let a = scope.spawn(|| t.dirty.store(true, Ordering::Release));
            // Writer A waits for the queue lock with `armed` still set: it
            // cannot clear it apart from its push.
            while !t.dirty.load(Ordering::Acquire) { std::thread::yield_now(); }
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(t.wake.armed.load(Ordering::SeqCst), "armed cleared only together with the push");
            // Writer B reads `armed` set, so it too waits for the queue
            // before it goes on to the content lock.
            let content = &t.content;
            let b = scope.spawn(move || {
                let mut guard = content.lock_mut().unwrap();
                *guard = 1;
                b_done_tx.send(()).unwrap();
            });
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(b_done_rx.try_recv().is_err(), "writer B passes only after the id is queued");
            drop(held);
            a.join().unwrap();
            b.join().unwrap();
        });
        b_done_rx.recv().unwrap();
        assert!(!t.wake.armed.load(Ordering::SeqCst));
        assert_eq!(t.woken(), [t.id()], "queued once, by whichever writer cleared `armed`");

        // Unpaused: whenever a writer has returned from its wake, a take
        // after it finds the texture (both writers race every round).
        for _ in 0..2_000 {
            let t = Watched::new(true);
            assert!(t.park_key().is_some());
            let barrier = std::sync::Barrier::new(2);
            let taken = std::thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    t.dirty.store(true, Ordering::Release);
                });
                barrier.wait();
                t.evicted.store(true, Ordering::Release);
                t.woken()
            });
            assert_eq!(taken, [t.id()], "take after writer B's wake drained the queue early");
            assert!(t.woken().is_empty(), "queued once per arming");
        }
    }

    #[test]
    fn an_older_coarser_staging_never_clears_a_finer_requests_hole() {
        // The refresh worker read `requested_mip` 2 and paused; a foreground
        // request lowered it to 0 and its staging found mip 0 unreadable.
        let t = Watched::new(true);
        let background = t.requested_mip.load(Ordering::Relaxed).max(t.alloc_first_mip);
        assert_eq!(background, 2);
        t.requested_mip.fetch_min(0, Ordering::Relaxed);
        t.hole_at(0);
        assert!(t.mip_hole.holed());
        // The worker resumes and reads mips 2.. whole: the hole stays.
        t.read_all(background);
        assert!(t.mip_hole.holed(), "mip 2 completion cleared the mip 0 hole");
        assert!(t.park_key().is_none());
        // A staging of mip 0 that reads it all clears it.
        t.read_all(0);
        assert!(!t.mip_hole.holed());
        // The worker's own hole at 2, then the request lowered to 0 before
        // its next staging: that staging of 2 no longer covers the request.
        let t = Watched::new(true);
        t.hole_at(2);
        t.requested_mip.fetch_min(0, Ordering::Relaxed);
        t.read_all(2);
        assert!(t.mip_hole.holed(), "mip 2 completion cleared a hole under a finer request");
        // A coarser staging that finds a hole while a finer level is asked
        // for records it at the finer level: only a staging of that clears it.
        t.hole_at(2);
        assert_eq!(t.mip_hole.level.load(Ordering::Acquire), 0);
        // Below `alloc_first_mip`, its staging covers the finest level.
        let t = Watched { alloc_first_mip: 1, ..Watched::new(true) };
        t.requested_mip.fetch_min(0, Ordering::Relaxed);
        t.hole_at(1);
        t.read_all(1);
        assert!(!t.mip_hole.holed());
    }

    /// Astra's interleaving: the worker's mip 2 staging (its own hole at 2,
    /// `requested_mip` 2 when it checks) races a foreground request that
    /// lowers `requested_mip` to 0 and records the mip 0 hole. Once that
    /// hole is published, no reader of `mip_hole` (a boundary's parking
    /// check) ever sees it clear, and it ends at exactly mip 0.
    #[test]
    fn a_published_finer_hole_is_never_seen_clear() {
        use std::sync::atomic::AtomicBool;
        for _ in 0..2_000 {
            let t = Watched::new(true);
            t.hole_at(2);
            let published = AtomicBool::new(false);
            let done = AtomicBool::new(false);
            let barrier = std::sync::Barrier::new(3);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    t.requested_mip.fetch_min(0, Ordering::AcqRel);
                    t.hole_at(0);
                    published.store(true, Ordering::Release);
                });
                // A reader: after the finer hole is published, never clear.
                scope.spawn(|| {
                    barrier.wait();
                    while !done.load(Ordering::Acquire) {
                        let after = published.load(Ordering::Acquire);
                        let holed = t.mip_hole.holed();
                        assert!(!after || holed, "a reader saw the mip 0 hole clear");
                    }
                    assert!(t.mip_hole.holed());
                });
                barrier.wait();
                t.read_all(2);
                while !published.load(Ordering::Acquire) { std::hint::spin_loop(); }
                done.store(true, Ordering::Release);
            });
            assert_eq!(t.mip_hole.level.load(Ordering::Acquire), 0, "the mip 0 hole was wiped by the mip 2 staging");
            assert!(t.park_key().is_none());
        }
    }

    /// Astra Max P2 #1: the blit copied mip 2 of a texture asked for mip 2;
    /// a foreground request that found the old texture lowers its
    /// `requested_mip` to 0 (and finds mip 0 unreadable) after the copy. The
    /// replacement keeps `requested_mip` 2 and its hole at 2, so it parks
    /// nothing before a staging of its own, and the next request for mip 0
    /// reaches it as finer than asked for: it stages mip 0, and only once
    /// mip 0 reads whole does a slot park.
    #[test]
    fn a_replacement_stages_levels_finer_than_its_blit_copied() {
        let old = Watched::new(true);
        let new = Watched::replacement(2);
        assert_eq!(new.requested_mip.load(Ordering::Acquire), 2);
        assert_eq!(new.mip_hole.level.load(Ordering::Acquire), 2);
        assert!(new.park_key().is_none(), "parked before its own staging");
        old.requested_mip.fetch_min(0, Ordering::AcqRel);
        old.hole_at(0);
        assert_eq!(new.requested_mip.load(Ordering::Acquire), 2, "took a request for levels the blit did not copy");
        assert!(new.park_key().is_none());
        // The next request for mip 0 is finer than asked for: staged.
        let mut batch = Batch::default();
        assert!(batch.add(&new, 0, true, false), "skipped staging mip 0");
        assert_eq!(new.mip_hole.level.load(Ordering::Acquire), 0);
        assert!(new.park_key().is_none(), "parked while mip 0 is unreadable");
        // The slot's own full check (`add` at mip 2) stages from the finest
        // level asked for: mip 0 still unreadable keeps the hole, then read
        // whole clears it.
        batch.flush();
        assert!(batch.add(&new, 2, true, false));
        assert_eq!(new.mip_hole.level.load(Ordering::Acquire), 0);
        assert!(new.park_key().is_none(), "parked while mip 0 is unreadable");
        batch.flush();
        assert!(batch.add(&new, 2, true, true));
        assert!(!new.mip_hole.holed());
        assert_eq!(new.park_key(), Some(new.id()));
        // Its own staging of the copied levels alone, when nothing finer
        // was asked for, clears the hole.
        let new = Watched::replacement(2);
        assert!(new.add(2, true, true));
        assert_eq!(new.park_key(), Some(new.id()));
        // Nothing copied (none published): no hole, nothing asked for, and
        // the first request stages its levels.
        let new = Watched::replacement(3);
        assert!(!new.mip_hole.holed());
        assert!(new.park_key().is_none(), "parked levels never asked for");
        assert!(new.add(2, true, true));
        assert_eq!(new.park_key(), Some(new.id()));
    }

    /// Astra Max P2 #2 and the empty flush: on a texture nobody refreshes
    /// the staging of the replacement's copied mip 2 finds the mapping busy,
    /// so it queues no upload and the hole stays. Its batch looks at the
    /// hole once, then ends with a flush of nothing, which still ends the
    /// look; the next batch's full check (`add` at the same level, no finer
    /// request) stages again, reads mip 2 whole, and the slot parks.
    #[test]
    fn a_hole_left_by_a_busy_mapping_clears_at_the_next_batch() {
        let new = Watched::replacement(2);
        // Without the hole, `add` at a level already asked for stages nothing.
        assert!(!add_stages(false, 2, 2, false, true, false, false));
        assert!(add_stages(false, 2, 2, false, true, false, true));
        let mut batch = Batch::default();
        assert!(batch.add(&new, 2, false, true), "mapping busy: still staged once");
        assert_eq!(new.mip_hole.level.load(Ordering::Acquire), 2);
        assert!(new.park_key().is_none(), "parked while mip 2 was unread");
        // Once per batch.
        assert!(!batch.add(&new, 2, true, true));
        assert!(new.mip_hole.holed());
        // No upload queued: the flush of nothing still ends the batch.
        batch.flush();
        assert!(batch.add(&new, 2, true, true), "the hole was never looked at again");
        assert!(!new.mip_hole.holed(), "the hole outlived the busy mapping");
        assert_eq!(new.park_key(), Some(new.id()));
        // Quiet again: nothing staged.
        batch.flush();
        assert!(!batch.add(&new, 2, true, true));
    }

    fn hole(epoch: u64) -> HoleKey {
        HoleKey { memory: 0x10_000, len: 0x4000, epoch, tables: 1 }
    }

    /// `VICTORY_METAL_EVICTED_FAST=1`: a slot parked on its hole is never
    /// visited while its key holds, whatever moves the heap epoch, and comes
    /// back due once its range's mapping epoch or the tables move.
    #[test]
    fn a_slot_parked_on_a_hole_stays_until_its_mapping_moves() {
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([1, 2], 7)));
        let _ = slots.take_stale(8).expect("epoch moved");
        slots.park_hole(4, [1, 2], 77, 8, hole(5));
        assert!(slots.has_holes() && slots.contains(4) && slots.get(4) == Some([1, 2]));
        for epoch in 9..20 {
            assert_eq!(slots.wake_holes(|key| key.holds(1, |_, _| 5)), (0, 0));
            assert!(slots.take_stale(epoch).is_none(), "parked: not visited at {epoch}");
        }
        // Its range was mapped: back, due at the next move past the epoch it was kept at.
        assert_eq!(slots.wake_holes(|key| key.holds(1, |_, _| 6)), (1, 0));
        assert!(!slots.has_holes());
        assert_eq!(slots.take_stale(20).expect("due").into_iter().collect::<Vec<_>>(), [(4, [1, 2])]);
        // A table released: back too.
        slots.park_hole(4, [1, 2], 77, 20, hole(6));
        assert_eq!(slots.wake_holes(|key| key.holds(2, |_, _| 6)), (1, 0));
    }

    #[test]
    fn a_hole_parked_slot_wakes_with_its_texture_and_leaves_on_a_write() {
        let mut slots = ProvisionalSlots::default();
        slots.park_hole(4, [1, 2], 77, 8, hole(5));
        slots.park_hole(5, [3, 4], 78, 8, hole(5));
        assert_eq!(slots.wake(&[77]), 1, "the texture changed (keep_refreshing, a write, ...)");
        assert_eq!(slots.holes.len(), 1, "its hole key left with it");
        slots.update(5, None);
        assert!(!slots.has_holes() && slots.parked.is_empty() && slots.by_texture.is_empty());
        slots.park_hole(6, [5, 6], 79, 8, hole(5));
        assert!(slots.clear(6));
        assert!(!slots.has_holes());
    }

    /// `shadow`: the slot stays due in `slots`, visited at every move; while
    /// noted and not woken its check is compared, and a write, its texture's
    /// wake or its key moving drops the note.
    #[test]
    fn the_shadow_notes_without_parking_and_drops_the_note_on_every_wake() {
        let mut slots = ProvisionalSlots::default();
        slots.update(4, Some(([1, 2], 7)));
        slots.shadow_park(4, 77, Some(hole(5)));
        slots.shadow_park(9, 77, None);
        assert!(!slots.shadow.slots.contains_key(&9), "only a slot kept due is noted");
        assert!(slots.has_holes());
        assert!(slots.take_stale(8).is_some(), "still visited");
        assert!(slots.shadow_take(4), "noted: its check is compared");
        assert!(!slots.shadow_take(4), "taken once");
        for (wake, what) in [(0, "texture"), (1, "key"), (2, "write")] {
            slots.update(4, Some(([1, 2], 9)));
            slots.shadow_park(4, 77, Some(hole(5)));
            match wake {
                0 => { slots.wake(&[77]); }
                1 => assert_eq!(slots.wake_holes(|key| key.holds(1, |_, _| 6)), (0, 1)),
                _ => slots.update(4, Some(([1, 2], 9))),
            }
            assert!(!slots.shadow_take(4), "{what}");
            assert!(slots.shadow.by_texture.is_empty(), "{what}");
        }
        // Really parked: the shadow forgets it.
        slots.update(4, Some(([1, 2], 9)));
        slots.shadow_park(4, 77, None);
        slots.park(4, [1, 2], 77, 9);
        assert!(!slots.shadow_take(4));
    }

    #[test]
    fn only_a_hole_alone_is_parked_on() {
        let facts = TextureFacts { mip_hole: true, ..quiet(4) };
        assert!(only_the_hole(4, 2, facts));
        assert_eq!(refusal(4, 2, facts), Some(Refusal::MipHole));
        assert!(!only_the_hole(4, 2, quiet(4)), "no hole: the index parks it");
        assert!(!only_the_hole(UNOBSERVED, 2, facts));
        assert!(!only_the_hole(4, 2, TextureFacts { changes: 6, ..facts }));
        assert!(!only_the_hole(4, 2, TextureFacts { dirty: true, ..facts }));
        assert!(!only_the_hole(4, 2, TextureFacts { evicted: true, ..facts }));
        assert!(!only_the_hole(4, 2, TextureFacts { remap_kept: true, ..facts }));
        assert!(!only_the_hole(4, 2, TextureFacts { fully_uploaded: true, ..facts }));
        assert!(!only_the_hole(4, 2, TextureFacts { requested_mip: 3, ..facts }), "FinerRequested");
        assert!(!only_the_hole(4, 2, TextureFacts { alloc_first_mip: 3, ..facts }), "trimmed");

        // E5-b: `only_the_hole_or_dirty` admits `dirty` alongside `mip_hole`,
        // but still rejects every other refusal fact or missing `mip_hole`.
        let dirty_hole = TextureFacts { dirty: true, ..facts };
        assert!(only_the_hole_or_dirty(4, 2, facts));
        assert!(only_the_hole_or_dirty(4, 2, dirty_hole));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { dirty: true, ..quiet(4) }), "dirty without hole");
        assert!(!only_the_hole_or_dirty(UNOBSERVED, 2, dirty_hole));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { changes: 6, ..dirty_hole }));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { evicted: true, ..dirty_hole }));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { remap_kept: true, ..dirty_hole }));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { fully_uploaded: true, ..dirty_hole }));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { requested_mip: 3, ..dirty_hole }));
        assert!(!only_the_hole_or_dirty(4, 2, TextureFacts { alloc_first_mip: 3, ..dirty_hole }));
    }
}
