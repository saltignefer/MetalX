//! Uncommitted mip tail trimming: allocate
//! title-filled 2D mip-tail textures starting at `alloc_first_mip = k`
//! (`metal_w = max(1, w >> k)`, `metal_h = max(1, h >> k)`, `metal_mips = mips - k`)
//! instead of allocating empty finer levels above the finest encoded SRV's `MostDetailedMip`.
//!
//! Guest mip coordinates remain the single coordinate space everywhere inside
//! `MetalTexture`, `Validity`, staging, and descriptor planning. Translation
//! `metal_mip = guest_mip - alloc_first_mip` happens strictly at the Metal API
//! boundary. Any later SRV with `MostDetailedMip < alloc_first_mip` or any
//! non-SRV use (`texture_for_reason`, UAV, copy, resolve, RTV/DSV, clear)
//! triggers a regrow, copies initialized tail subresources on the GPU, and
//! rebinds live heap slots. Non-view users grow to mip 0 and pin the resource.
//! A view regrow publishes its replacement (cache entry, rebound slots) only
//! once the copy has completed on the GPU (`metal_texture::PendingRegrow`).

#![cfg(any(windows, test))]
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const TEXTURE_2D: u32 = 3;

/// Number of non-view regrows for the same `(format, width, height, mips, flags)`
/// shape before that shape is permanently pinned against trimming.
pub(crate) const SHAPE_PIN_THRESHOLD: u32 = 8;

/// Cap on remembered pinned guest memory addresses.
const MAX_PINNED_ADDRESSES: usize = 65_536;

pub(crate) fn regrow_step() -> u32 {
    static STEP: OnceLock<u32> = OnceLock::new();
    *STEP.get_or_init(|| {
        std::env::var("VICTORY_METAL_TRIM_REGROW_STEP").ok()
            .and_then(|value| value.parse::<u32>().ok()).filter(|&n| n <= 2).unwrap_or(0)
    })
}

pub(crate) fn regrow_first_mip(reason: RegrowReason, needed: u32, step: u32) -> u32 {
    if reason.is_non_view() { 0 } else { needed.saturating_sub(step) }
}

/// Why a trimmed texture (`alloc_first_mip > 0`) was regrown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum RegrowReason {
    /// Later SRV with `MostDetailedMip < alloc_first_mip`.
    View = 0,
    /// `CopyTextureRegion` / `CopyResource`.
    Copy = 1,
    /// `ResolveSubresource`.
    Resolve = 2,
    /// RTV/DSV `TargetView`, UAV (`unordered`), or placed target alias.
    RtvDsvUav = 3,
    /// `ClearRenderTargetView` / `ClearDepthStencilView` / `ClearRects` / `DiscardResource`.
    Clear = 4,
    /// Any other `texture_for` caller (`MetalAmbient`, `MetalFX`, `Present`, probes).
    Other = 5,
}

impl RegrowReason {
    pub(crate) const COUNT: usize = 6;
    pub(crate) const NAMES: [&'static str; Self::COUNT] = [
        "view",
        "copy",
        "resolve",
        "rtv_dsv_uav",
        "clear",
        "other",
    ];

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    pub(crate) const fn is_non_view(self) -> bool {
        !matches!(self, Self::View)
    }
}

/// Shape key for pinning repeated non-view regrows against steady-state thrashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TrimShape {
    pub(crate) format: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) mips: u16,
    pub(crate) flags: u32,
}

/// Anti-thrash pin table: guest memory addresses that regrew and non-view
/// shapes that regrew repeatedly (`>= SHAPE_PIN_THRESHOLD`).
#[derive(Default)]
pub(crate) struct TrimPins {
    pinned_addresses: HashSet<u64>,
    shape_regrows: HashMap<TrimShape, u32>,
    pinned_shapes: HashSet<TrimShape>,
}

impl TrimPins {
    pub(crate) fn is_pinned(&self, address: u64, shape: TrimShape) -> bool {
        (address != 0 && self.pinned_addresses.contains(&address))
            || self.pinned_shapes.contains(&shape)
    }

    /// Record a regrow and return `(newly_pinned_count, shape_newly_pinned)`.
    pub(crate) fn note_regrow(
        &mut self,
        newly_pinned_resource: bool,
        address: u64,
        shape: TrimShape,
        reason: RegrowReason,
    ) -> (u64, bool) {
        if !reason.is_non_view() {
            return (0, false);
        }
        let addr_new = address != 0
            && self.pinned_addresses.len() < MAX_PINNED_ADDRESSES
            && self.pinned_addresses.insert(address);
        let mut pinned_delta = u64::from(newly_pinned_resource || addr_new);
        let mut shape_newly_pinned = false;
        if !self.pinned_shapes.contains(&shape) {
            let count = self.shape_regrows.entry(shape).or_insert(0);
            *count = count.saturating_add(1);
            if *count >= SHAPE_PIN_THRESHOLD {
                self.pinned_shapes.insert(shape);
                shape_newly_pinned = true;
                pinned_delta += 1;
            }
        }
        (pinned_delta, shape_newly_pinned)
    }
}

/// The actual SRV history and the first successful trim of a resource lifetime.
pub(crate) struct TrimResource {
    encoded_first: AtomicU32,
    shadow_first: AtomicU32,
    identity: AtomicU64,
}

impl Default for TrimResource {
    fn default() -> Self {
        Self {
            encoded_first: AtomicU32::new(u32::MAX),
            shadow_first: AtomicU32::new(u32::MAX),
            identity: AtomicU64::new(0),
        }
    }
}

impl TrimResource {
    pub(crate) fn encoded_first(&self) -> u32 {
        self.encoded_first.load(Ordering::Relaxed)
    }

    pub(crate) fn note_view(&self, first: u32) {
        self.encoded_first.fetch_min(first, Ordering::Relaxed);
        let k = self.shadow_first.load(Ordering::Relaxed);
        if k != u32::MAX && first < k
            && self.shadow_first.compare_exchange(k, 0, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            STATS.shadow_finer.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn note_trim(&self, first: u32, legacy_zero: bool) {
        if first > 0 && self.shadow_first.compare_exchange(u32::MAX, first, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            STATS.shadow_trimmed.fetch_add(1, Ordering::Relaxed);
            if legacy_zero {
                STATS.shadow_newly_eligible.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn identity(&self) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = self.identity.load(Ordering::Relaxed);
        if id != 0 { return id; }
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        match self.identity.compare_exchange(0, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => next,
            Err(id) => id,
        }
    }

    pub(crate) fn note_address(&self, address: u64, trimmed: bool) {
        static ADDRESSES: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
        if address == 0 { return; }
        let mut guard = ADDRESSES.lock().unwrap_or_else(|e| e.into_inner());
        let addresses = guard.get_or_insert_with(HashMap::new);
        if note_address(addresses, address, self.identity(), trimmed) {
            STATS.address_reuse.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn note_address(addresses: &mut HashMap<u64, u64>, address: u64, id: u64, trimmed: bool) -> bool {
    let reused = addresses.get(&address).is_some_and(|&old| old != id);
    if reused { addresses.remove(&address); }
    if trimmed && addresses.len() < MAX_PINNED_ADDRESSES {
        addresses.insert(address, id);
    }
    reused
}

static PINS: Mutex<Option<TrimPins>> = Mutex::new(None);

pub(crate) fn is_pinned(address: u64, shape: TrimShape) -> bool {
    PINS.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|pins| pins.is_pinned(address, shape))
}

/// Pin the regrown resource's address (and shape on repeated non-view regrows)
/// and update `trim_pinned`. Returns `true` if `shape` was newly pinned.
pub(crate) fn pin_on_regrow(
    newly_pinned_resource: bool,
    address: u64,
    shape: TrimShape,
    reason: RegrowReason,
) -> bool {
    let (pinned_delta, shape_newly_pinned) = {
        let mut guard = PINS.lock().unwrap_or_else(|e| e.into_inner());
        let pins = guard.get_or_insert_with(TrimPins::default);
        pins.note_regrow(newly_pinned_resource, address, shape, reason)
    };
    if pinned_delta != 0 {
        STATS.pinned.fetch_add(pinned_delta, Ordering::Relaxed);
    }
    shape_newly_pinned
}

/// Snapshot of process-wide trim regrow/pin/missing-level counters for the census line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TrimSnapshot {
    pub(crate) regrow_count: u64,
    pub(crate) regrow_bytes: u64,
    pub(crate) regrow_us: u64,
    pub(crate) copy_bytes: u64,
    pub(crate) shadow_trimmed: u64,
    pub(crate) shadow_newly_eligible: u64,
    pub(crate) shadow_finer: u64,
    pub(crate) address_reuse: u64,
    pub(crate) by_count: [u64; RegrowReason::COUNT],
    pub(crate) by_bytes: [u64; RegrowReason::COUNT],
    pub(crate) pinned: u64,
    pub(crate) missing_hit: u64,
    pub(crate) publish: PublishSnapshot,
}

/// How view regrows were published ([`Promotion`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PublishSnapshot {
    /// Replacements made for a finer view and held back until their copy completed.
    pub(crate) deferred: u64,
    /// Regrows put in the cache at once (non-view, or a view that could not
    /// be deferred) whose old slots are held until a submit boundary: view, non-view.
    pub(crate) held_view: u64,
    pub(crate) held_nonview: u64,
    /// Held old slots queued for encoding again ([`note_rebind`]).
    pub(crate) released: u64,
    /// Boundaries that waited for the submissions committed before a held
    /// regrow's copy, the microseconds they waited, and the longest wait
    /// before the descriptor heaps lock.
    pub(crate) held_waits: u64,
    pub(crate) held_wait_us: u64,
    pub(crate) held_wait_max_unlocked: u64,
    /// Of those, the waits under the heaps lock (a non-view regrow the
    /// boundary's own slot writes made), their microseconds, the longest.
    pub(crate) held_waits_locked: u64,
    pub(crate) held_wait_locked_us: u64,
    pub(crate) held_wait_max_locked: u64,
    /// Held regrows a boundary left held for a later one ([`note_held_kept`]).
    pub(crate) held_kept: u64,
    /// Slots made, other than by the lookup that made the regrow
    /// ([`foreign_held_cell`]), naming a held replacement while a
    /// submission committed before its copy was in flight
    /// ([`note_held_unfilled_cell`]). An upper bound: a slot the title
    /// writes in place is read only by later submissions.
    pub(crate) held_unfilled_cells: u64,
    /// Slots of views finer than the cached texture a held regrow
    /// replaced, made of the pending view replacement it discarded instead
    /// of the unfilled replacement ([`note_held_pending_cell`]).
    pub(crate) held_pending_cells: u64,
    /// Old slots queued for encoding again while a submission committed
    /// before their replacement's copy was in flight: view, non-view. Only a
    /// shutdown or a lost device cuts the wait short, so 0 proves nothing.
    pub(crate) early_view: u64,
    pub(crate) early_nonview: u64,
    pub(crate) promoted: u64,
    pub(crate) discarded: u64,
    /// Heap cells that still named a regrown texture and were encoded again.
    pub(crate) cells: u64,
    /// Views handed out of a replacement whose copy had not completed yet,
    /// and the frames with any.
    pub(crate) pending_views: u64,
    pub(crate) pending_frames: u64,
    /// Frames from the regrow to the publication, summed and largest.
    pub(crate) wait_frames: u64,
    pub(crate) wait_frames_max: u64,
}

/// A regrow's replacement whose regrow copy is still to complete.
pub(crate) const REGROW_UNFILLED: u8 = 1;
/// A regrow's replacement whose regrow copy completed (or failed and was accounted).
pub(crate) const REGROW_FILLED: u8 = 2;

/// What to do with a texture's pending finer replacement at a boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Promotion {
    /// The copy is still on its way; slots keep naming the cached texture.
    Wait,
    /// The copy completed on the GPU: the replacement goes in the cache and
    /// the slots naming the old texture are encoded again.
    Publish,
    /// The cached texture left the cache (remap, eviction): the replacement goes too.
    Discard,
}

pub(crate) fn promotion(base_current: bool, state: u8) -> Promotion {
    match (base_current, state) {
        (false, _) => Promotion::Discard,
        (true, REGROW_FILLED) => Promotion::Publish,
        (true, _) => Promotion::Wait,
    }
}

/// Regrow activity of one recording frame, logged once the next frame shows
/// activity (`Metal mip tail trim: regrow frame`), to join a video frame to it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameTally {
    pub(crate) frame: u64,
    pub(crate) regrows: u64,
    pub(crate) by_reason: [u64; RegrowReason::COUNT],
    pub(crate) deferred: u64,
    pub(crate) held: u64,
    pub(crate) released: u64,
    pub(crate) waits: u64,
    pub(crate) locked_waits: u64,
    pub(crate) kept: u64,
    pub(crate) unfilled_cells: u64,
    pub(crate) pending_cells: u64,
    pub(crate) early_view: u64,
    pub(crate) early_nonview: u64,
    pub(crate) promoted: u64,
    pub(crate) discarded: u64,
    pub(crate) cells: u64,
    pub(crate) pending_views: u64,
}

impl FrameTally {
    fn active(&self) -> bool {
        *self != Self { frame: self.frame, ..Self::default() }
    }

    /// Moves to `frame`, returning the previous frame's tally if it had activity.
    fn advance(&mut self, frame: u64) -> Option<Self> {
        if frame == self.frame {
            return None;
        }
        let done = std::mem::replace(self, Self { frame, ..Self::default() });
        done.active().then_some(done)
    }
}

/// Lines of `Metal mip tail trim: regrow frame` per run.
const FRAME_LINES: u64 = 4096;

static FRAME: Mutex<FrameTally> = Mutex::new(FrameTally {
    frame: 0, regrows: 0, by_reason: [0; RegrowReason::COUNT], deferred: 0, held: 0, released: 0,
    waits: 0, locked_waits: 0, kept: 0, unfilled_cells: 0, pending_cells: 0, early_view: 0, early_nonview: 0, promoted: 0, discarded: 0, cells: 0, pending_views: 0,
});

/// `view:1,copy:2`: the reasons of a frame's regrows, those with any.
struct Reasons([u64; RegrowReason::COUNT]);

impl std::fmt::Display for Reasons {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut sep = "";
        for (name, &n) in RegrowReason::NAMES.iter().zip(&self.0).filter(|(_, n)| **n != 0) {
            write!(f, "{sep}{name}:{n}")?;
            sep = ",";
        }
        Ok(())
    }
}

fn note_frame(frame: u64, apply: impl FnOnce(&mut FrameTally)) {
    let done = {
        let mut tally = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        let done = tally.advance(frame);
        apply(&mut tally);
        done
    };
    if let Some(t) = done {
        static LINES: AtomicU64 = AtomicU64::new(0);
        if LINES.fetch_add(1, Ordering::Relaxed) < FRAME_LINES {
            tracing::info!(
                frame = t.frame, regrows = t.regrows, reasons = %Reasons(t.by_reason), deferred = t.deferred,
                held = t.held, released = t.released, held_waits = t.waits,
                held_waits_locked = t.locked_waits, held_kept = t.kept,
                held_unfilled_cells = t.unfilled_cells, held_pending_cells = t.pending_cells, before_filled_view = t.early_view,
                before_filled_nonview = t.early_nonview, promoted = t.promoted, discarded = t.discarded,
                rebound_cells = t.cells, pending_views = t.pending_views,
                "Metal mip tail trim: regrow frame"
            );
        }
    }
}

/// How a regrow at a frame publishes its replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Publish {
    /// A view regrow: the replacement waits outside the cache ([`Promotion`]).
    Deferred,
    /// In the cache at once; its old slots are held until a submit
    /// boundary where no submission committed before its regrow copy can
    /// still read them.
    Held,
    /// In the cache at once with nothing to copy: its old slots go at once.
    Now,
}

/// A regrow at `frame` for `reason`.
pub(crate) fn note_regrow_frame(frame: u64, reason: RegrowReason, publish: Publish) {
    let held = publish == Publish::Held;
    if publish == Publish::Deferred { STATS.deferred.fetch_add(1, Ordering::Relaxed); }
    if held {
        let counter = if reason.is_non_view() { &STATS.held_nonview } else { &STATS.held_view };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    note_frame(frame, |t| {
        t.regrows += 1;
        t.by_reason[reason.index()] += 1;
        t.deferred += u64::from(publish == Publish::Deferred);
        t.held += u64::from(held);
    });
}

/// The old slots of a held regrow (`view`: made for a view) queued for
/// encoding again; `early` while its replacement still waited for its copy.
pub(crate) fn note_rebind(frame: u64, view: bool, early: bool) {
    STATS.released.fetch_add(1, Ordering::Relaxed);
    if early {
        let counter = if view { &STATS.early_view } else { &STATS.early_nonview };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    note_frame(frame, |t| {
        t.released += 1;
        if early {
            if view { t.early_view += 1 } else { t.early_nonview += 1 }
        }
    });
}

/// A boundary waited `us` for the submissions committed before a held
/// regrow's copy; `locked`: under the descriptor heaps lock.
pub(crate) fn note_held_wait(frame: u64, us: u64, locked: bool) {
    STATS.held_waits.fetch_add(1, Ordering::Relaxed);
    STATS.held_wait_us.fetch_add(us, Ordering::Relaxed);
    if locked {
        STATS.held_waits_locked.fetch_add(1, Ordering::Relaxed);
        STATS.held_wait_locked_us.fetch_add(us, Ordering::Relaxed);
        STATS.held_wait_max_locked.fetch_max(us, Ordering::Relaxed);
    } else {
        STATS.held_wait_max_unlocked.fetch_max(us, Ordering::Relaxed);
    }
    note_frame(frame, |t| {
        t.waits += 1;
        t.locked_waits += u64::from(locked);
    });
}

/// Whether a boundary releasing held regrows waits for one under the
/// descriptor heaps lock: after its slot writes (`after_slot_writes`), a
/// non-view regrow those writes made (`boundary`), whose op its submission
/// runs. A record thread's regrow waits for a later boundary instead.
pub(crate) const fn release_waits(after_slot_writes: bool, view: bool, boundary: bool) -> bool {
    after_slot_writes && !view && boundary
}

thread_local! {
    /// The held replacement this thread's view lookup made ([`begin_view_lookup`]).
    static MADE_HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A view lookup starts on this thread: it has made no held regrow yet.
pub(crate) fn begin_view_lookup() {
    MADE_HELD.set(0);
}

/// A held regrow made the replacement at `texture` (its address) on this thread.
pub(crate) fn note_made_held(texture: usize) {
    MADE_HELD.set(texture);
}

/// Whether a slot naming the held replacement at `texture` is another's
/// than the regrow's own: this thread's current lookup did not make it.
pub(crate) fn foreign_held_cell(texture: usize) -> bool {
    MADE_HELD.get() != texture
}

/// A boundary left `n` held regrows held: a submission committed before
/// their copy was still in flight, and nothing it ran needed them.
pub(crate) fn note_held_kept(frame: u64, n: u64) {
    STATS.held_kept.fetch_add(n, Ordering::Relaxed);
    note_frame(frame, |t| t.kept += n);
}

/// A slot was made naming a held replacement while a submission committed
/// before its copy was in flight, for a view the old texture could not show.
pub(crate) fn note_held_unfilled_cell(frame: u64) {
    STATS.held_unfilled_cells.fetch_add(1, Ordering::Relaxed);
    note_frame(frame, |t| t.unfilled_cells += 1);
}

/// A slot of a view finer than the cached texture a held regrow replaced
/// was made of the pending view replacement that regrow discarded.
pub(crate) fn note_held_pending_cell(frame: u64) {
    STATS.held_pending_cells.fetch_add(1, Ordering::Relaxed);
    note_frame(frame, |t| t.pending_cells += 1);
}

/// Which of the textures a held regrow replaced (their first allocated
/// mips, coarsest first) a view from guest mip `first` is made of: the
/// coarsest that holds its levels, so a slot made again names what
/// submissions committed before the regrow copy read through it. `None`:
/// none holds them, the view is made of the replacement.
pub(crate) fn held_view_source(first: u32, allocated: impl IntoIterator<Item = u32>) -> Option<usize> {
    allocated.into_iter().position(|alloc_first_mip| alloc_first_mip <= first)
}

/// A pending replacement published or discarded, `waited` frames after its regrow.
pub(crate) fn note_publication(frame: u64, published: bool, waited: u64) {
    if published {
        STATS.promoted.fetch_add(1, Ordering::Relaxed);
        STATS.wait_frames.fetch_add(waited, Ordering::Relaxed);
        STATS.wait_frames_max.fetch_max(waited, Ordering::Relaxed);
    } else {
        STATS.discarded.fetch_add(1, Ordering::Relaxed);
    }
    note_frame(frame, |t| if published { t.promoted += 1 } else { t.discarded += 1 });
}

/// Heap cells that still named a regrown texture and were encoded again:
/// cells a submission in flight could have read the replacement through.
pub(crate) fn note_rebound_cells(frame: u64, cells: u64) {
    if cells == 0 {
        return;
    }
    STATS.cells.fetch_add(cells, Ordering::Relaxed);
    note_frame(frame, |t| t.cells += cells);
}

/// A view of a replacement whose regrow copy had not completed was handed out.
pub(crate) fn note_pending_view(frame: u64) {
    STATS.pending_views.fetch_add(1, Ordering::Relaxed);
    note_frame(frame, |t| {
        if t.pending_views == 0 {
            STATS.pending_frames.fetch_add(1, Ordering::Relaxed);
        }
        t.pending_views += 1;
    });
}

/// The first regrows, one line each, then every power of two.
/// `mips`: first allocated mip before and after.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_regrow(frame: u64, resource: usize, format: u32, size: (u64, u32), mips: (u32, u32), copies: usize, reason: RegrowReason, publish: Publish) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 256 || n.is_power_of_two() {
        tracing::info!(
            frame, resource = format_args!("{resource:#x}"), format, width = size.0, height = size.1,
            from_mip = mips.0, to_mip = mips.1, copies, reason = RegrowReason::NAMES[reason.index()], ?publish, total = n,
            "Metal mip tail trim: regrow"
        );
    }
}

struct TrimStats {
    regrow_count: AtomicU64,
    regrow_bytes: AtomicU64,
    regrow_us: AtomicU64,
    copy_bytes: AtomicU64,
    shadow_trimmed: AtomicU64,
    shadow_newly_eligible: AtomicU64,
    shadow_finer: AtomicU64,
    address_reuse: AtomicU64,
    by_count: [AtomicU64; RegrowReason::COUNT],
    by_bytes: [AtomicU64; RegrowReason::COUNT],
    pinned: AtomicU64,
    missing_hit: AtomicU64,
    deferred: AtomicU64,
    held_view: AtomicU64,
    held_nonview: AtomicU64,
    released: AtomicU64,
    held_waits: AtomicU64,
    held_wait_us: AtomicU64,
    held_wait_max_unlocked: AtomicU64,
    held_waits_locked: AtomicU64,
    held_wait_locked_us: AtomicU64,
    held_wait_max_locked: AtomicU64,
    held_kept: AtomicU64,
    held_unfilled_cells: AtomicU64,
    held_pending_cells: AtomicU64,
    early_view: AtomicU64,
    early_nonview: AtomicU64,
    promoted: AtomicU64,
    discarded: AtomicU64,
    cells: AtomicU64,
    pending_views: AtomicU64,
    pending_frames: AtomicU64,
    wait_frames: AtomicU64,
    wait_frames_max: AtomicU64,
}

impl TrimStats {
    const fn new() -> Self {
        Self {
            regrow_count: AtomicU64::new(0),
            regrow_bytes: AtomicU64::new(0),
            regrow_us: AtomicU64::new(0),
            copy_bytes: AtomicU64::new(0),
            shadow_trimmed: AtomicU64::new(0),
            shadow_newly_eligible: AtomicU64::new(0),
            shadow_finer: AtomicU64::new(0),
            address_reuse: AtomicU64::new(0),
            by_count: [const { AtomicU64::new(0) }; RegrowReason::COUNT],
            by_bytes: [const { AtomicU64::new(0) }; RegrowReason::COUNT],
            pinned: AtomicU64::new(0),
            missing_hit: AtomicU64::new(0),
            deferred: AtomicU64::new(0),
            held_view: AtomicU64::new(0),
            held_nonview: AtomicU64::new(0),
            released: AtomicU64::new(0),
            held_waits: AtomicU64::new(0),
            held_wait_us: AtomicU64::new(0),
            held_wait_max_unlocked: AtomicU64::new(0),
            held_waits_locked: AtomicU64::new(0),
            held_wait_locked_us: AtomicU64::new(0),
            held_wait_max_locked: AtomicU64::new(0),
            held_kept: AtomicU64::new(0),
            held_unfilled_cells: AtomicU64::new(0),
            held_pending_cells: AtomicU64::new(0),
            early_view: AtomicU64::new(0),
            early_nonview: AtomicU64::new(0),
            promoted: AtomicU64::new(0),
            discarded: AtomicU64::new(0),
            cells: AtomicU64::new(0),
            pending_views: AtomicU64::new(0),
            pending_frames: AtomicU64::new(0),
            wait_frames: AtomicU64::new(0),
            wait_frames_max: AtomicU64::new(0),
        }
    }

    fn note_regrow(&self, reason: RegrowReason, bytes: u64, us: u64) {
        let i = reason.index();
        self.regrow_count.fetch_add(1, Ordering::Relaxed);
        self.regrow_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.regrow_us.fetch_add(us, Ordering::Relaxed);
        self.by_count[i].fetch_add(1, Ordering::Relaxed);
        self.by_bytes[i].fetch_add(bytes, Ordering::Relaxed);
    }

    fn snapshot(&self) -> TrimSnapshot {
        TrimSnapshot {
            regrow_count: self.regrow_count.load(Ordering::Relaxed),
            regrow_bytes: self.regrow_bytes.load(Ordering::Relaxed),
            regrow_us: self.regrow_us.load(Ordering::Relaxed),
            copy_bytes: self.copy_bytes.load(Ordering::Relaxed),
            shadow_trimmed: self.shadow_trimmed.load(Ordering::Relaxed),
            shadow_newly_eligible: self.shadow_newly_eligible.load(Ordering::Relaxed),
            shadow_finer: self.shadow_finer.load(Ordering::Relaxed),
            address_reuse: self.address_reuse.load(Ordering::Relaxed),
            by_count: self.by_count.each_ref().map(|c| c.load(Ordering::Relaxed)),
            by_bytes: self.by_bytes.each_ref().map(|b| b.load(Ordering::Relaxed)),
            pinned: self.pinned.load(Ordering::Relaxed),
            missing_hit: self.missing_hit.load(Ordering::Relaxed),
            publish: PublishSnapshot {
                deferred: self.deferred.load(Ordering::Relaxed),
                held_view: self.held_view.load(Ordering::Relaxed),
                held_nonview: self.held_nonview.load(Ordering::Relaxed),
                released: self.released.load(Ordering::Relaxed),
                held_waits: self.held_waits.load(Ordering::Relaxed),
                held_wait_us: self.held_wait_us.load(Ordering::Relaxed),
                held_wait_max_unlocked: self.held_wait_max_unlocked.load(Ordering::Relaxed),
                held_waits_locked: self.held_waits_locked.load(Ordering::Relaxed),
                held_wait_locked_us: self.held_wait_locked_us.load(Ordering::Relaxed),
                held_wait_max_locked: self.held_wait_max_locked.load(Ordering::Relaxed),
                held_kept: self.held_kept.load(Ordering::Relaxed),
                held_unfilled_cells: self.held_unfilled_cells.load(Ordering::Relaxed),
                held_pending_cells: self.held_pending_cells.load(Ordering::Relaxed),
                early_view: self.early_view.load(Ordering::Relaxed),
                early_nonview: self.early_nonview.load(Ordering::Relaxed),
                promoted: self.promoted.load(Ordering::Relaxed),
                discarded: self.discarded.load(Ordering::Relaxed),
                cells: self.cells.load(Ordering::Relaxed),
                pending_views: self.pending_views.load(Ordering::Relaxed),
                pending_frames: self.pending_frames.load(Ordering::Relaxed),
                wait_frames: self.wait_frames.load(Ordering::Relaxed),
                wait_frames_max: self.wait_frames_max.load(Ordering::Relaxed),
            },
        }
    }
}

static STATS: TrimStats = TrimStats::new();

pub(crate) fn note_regrow(reason: RegrowReason, bytes: u64, us: u64) {
    STATS.note_regrow(reason, bytes, us);
}

pub(crate) fn note_copy_bytes(bytes: u64) {
    STATS.copy_bytes.fetch_add(bytes, Ordering::Relaxed);
}

/// Defense-in-depth counter when a guest mip `< alloc_first_mip` reaches a Metal
/// boundary without prior regrow. Expected to remain strictly 0.
pub(crate) fn note_missing_hit(site: &'static str, alloc_first_mip: u32, guest_mip: u32) {
    let n = STATS.missing_hit.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            site,
            alloc_first_mip,
            guest_mip,
            total = n,
            "Metal mip tail trim: guest mip finer than alloc_first_mip reached Metal boundary"
        );
    }
}

pub(crate) fn snapshot() -> TrimSnapshot {
    STATS.snapshot()
}

/// Inputs to the mip-tail trim eligibility gate.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrimCandidate {
    pub(crate) pinned: bool,
    pub(crate) is_title_filled: bool,
    pub(crate) has_memory: bool,
    pub(crate) packed_stand_in: bool,
    pub(crate) dimension: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) sample_count: u32,
    pub(crate) guest_mips: u32,
    pub(crate) compressed: bool,
    pub(crate) initial_srv_mip: u32,
    pub(crate) encoded_min_srv_mip: u32,
}

/// Clamp `k` down for block-compressed formats until `(width >> k)` and
/// `(height >> k)` are both `>= 4` and multiples of 4.
pub(crate) fn bc_clamp_first_mip(width: u64, height: u32, mut k: u32) -> u32 {
    let h = u64::from(height.max(1));
    while k > 0 {
        let mw = width.checked_shr(k).unwrap_or(0);
        let mh = h.checked_shr(k).unwrap_or(0);
        if mw >= 4 && mh >= 4 && mw.is_multiple_of(4) && mh.is_multiple_of(4) {
            break;
        }
        k -= 1;
    }
    k
}

/// Compute `alloc_first_mip = k` for a texture being created.
/// Returns `0` for pinned or ineligible textures.
pub(crate) fn alloc_first_mip(c: TrimCandidate) -> u32 {
    if c.pinned
        || !c.is_title_filled
        || !c.has_memory
        || c.packed_stand_in
        || c.dimension != TEXTURE_2D
        || c.sample_count > 1
        || c.guest_mips < 2
    {
        return 0;
    }
    let min_srv = c.initial_srv_mip.min(c.encoded_min_srv_mip);
    if min_srv == 0 {
        return 0;
    }
    let k = min_srv.min(c.guest_mips - 1);
    if c.compressed {
        bc_clamp_first_mip(c.width, c.height, k)
    } else {
        k
    }
}

/// Allocated Metal `(width, height, mip_levels)` for a guest texture trimmed at
/// `alloc_first_mip`. When `alloc_first_mip == 0`, dimensions are preserved verbatim.
pub(crate) fn allocated_extent(
    width: u64,
    height: u64,
    guest_mips: u32,
    alloc_first_mip: u32,
) -> (u64, u64, u32) {
    let guest_mips = guest_mips.max(1);
    let k = alloc_first_mip.min(guest_mips - 1);
    if k == 0 {
        (width, height, guest_mips)
    } else {
        (
            width.checked_shr(k).unwrap_or(0).max(1),
            height.checked_shr(k).unwrap_or(0).max(1),
            guest_mips - k,
        )
    }
}

/// Translate a guest mip index to the Metal mip index (`guest_mip - alloc_first_mip`).
pub(crate) fn guest_to_metal_mip(
    guest_mip: u32,
    alloc_first_mip: u32,
    guest_mips: u32,
) -> Option<u32> {
    let metal_mips = guest_mips.checked_sub(alloc_first_mip)?;
    guest_mip.checked_sub(alloc_first_mip).filter(|&m| m < metal_mips)
}

/// Translate clamped guest view `(first, count)` into Metal view `(metal_first, count)`
/// and report whether it matches the texture's full allocated mip chain (identity fast path).
pub(crate) fn metal_view_levels(
    guest_levels: (u32, u32),
    alloc_first_mip: u32,
    guest_mips: u32,
) -> Option<((u32, u32), bool)> {
    let metal_mips = guest_mips.checked_sub(alloc_first_mip)?;
    let metal_first = guest_levels.0.checked_sub(alloc_first_mip)?;
    if metal_first >= metal_mips {
        return None;
    }
    let count = guest_levels.1.min(metal_mips - metal_first).max(1);
    let levels = (metal_first, count);
    Some((levels, levels == (0, metal_mips)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::metal_texture_content::Validity;
    use crate::backend::metal_texture_view::{
        DEFAULT_COMPONENT_MAPPING, Shown, coarser_slice, srv_most_detailed_mip, srv_view,
        uploaded_levels, view_mips,
    };
    use crate::object::{S_OK, This, slot};
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    fn bc7_candidate(width: u64, height: u32, guest_mips: u32, initial_srv_mip: u32) -> TrimCandidate {
        TrimCandidate {
            pinned: false,
            is_title_filled: true,
            has_memory: true,
            packed_stand_in: false,
            dimension: TEXTURE_2D,
            width,
            height,
            sample_count: 1,
            guest_mips,
            compressed: true,
            initial_srv_mip,
            encoded_min_srv_mip: u32::MAX,
        }
    }

    fn make_committed_2d_resource(width: u64, height: u32, mips: u16) -> This {
        #[repr(C)]
        struct HeapProps {
            kind: u32,
            cpu_pages: u32,
            pool: u32,
            creation_nodes: u32,
            visible_nodes: u32,
        }
        let heap = HeapProps {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let mut desc_words = [0u32; 14];
        desc_words[0] = TEXTURE_2D;
        desc_words[4] = width as u32;
        desc_words[5] = (width >> 32) as u32;
        desc_words[6] = height;
        desc_words[7] = (u32::from(mips) << 16) | 1;
        desc_words[8] = 98; // BC7_UNORM
        desc_words[9] = 1; // sample_count
        desc_words[11] = 0x100 | Swizzle::SW_4KB_S.0;
        // SAFETY: ResourceDesc is repr(C) and matches the 14-word D3D12_RESOURCE_DESC ABI.
        let desc: crate::resource::ResourceDesc =
            unsafe { desc_words.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let mut out: This = std::ptr::null();
        let hr = crate::resource::create_committed(
            std::ptr::null(),
            (&raw const heap).cast(),
            0,
            &desc,
            0,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    }

    fn release_resource(r: This) {
        slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
    }

    #[test]
    fn boundary_mip_translation_identity_fast_path_and_min_lod_not_double_subtracted() {
        // 1024x1024, 11 guest mips, trimmed at k = 2 -> metal_mips = 9 (256x256 base).
        let (k, guest_mips) = (2, 11);
        assert_eq!(allocated_extent(1024, 1024, guest_mips, k), (256, 256, 9));
        assert_eq!(allocated_extent(0, 0, 1, 0), (0, 0, 1));

        // Upload translation: metal_mip = sub.mip - k.
        assert_eq!(guest_to_metal_mip(0, k, guest_mips), None);
        assert_eq!(guest_to_metal_mip(1, k, guest_mips), None);
        assert_eq!(guest_to_metal_mip(2, k, guest_mips), Some(0));
        assert_eq!(guest_to_metal_mip(5, k, guest_mips), Some(3));
        assert_eq!(guest_to_metal_mip(10, k, guest_mips), Some(8));
        assert_eq!(guest_to_metal_mip(11, k, guest_mips), None);

        // Descriptor: MostDetailedMip = 2, MipLevels = MAX, ResourceMinLODClamp = 3.5
        // view_mips gives guest levels (2, 9) and view-relative min_lod = 3.5 - 2.0 = 1.5.
        let srv_eq_k = [
            98,
            4, // Texture2D
            DEFAULT_COMPONENT_MAPPING,
            0,
            2,        // MostDetailedMip
            u32::MAX, // MipLevels
            0,        // PlaneSlice
            3.5f32.to_bits(),
            0,
            0,
        ];
        assert_eq!(srv_most_detailed_mip(&srv_eq_k), Some(2));
        let shape = srv_view(&srv_eq_k, guest_mips).unwrap();
        let (guest_levels, min_lod) = view_mips(shape.levels, guest_mips, shape.min_lod);
        assert_eq!(guest_levels, (2, 9));
        assert_eq!(min_lod, 1.5, "view-relative min_lod must NOT subtract k a second time");
        let (metal_levels, identity) = metal_view_levels(guest_levels, k, guest_mips).unwrap();
        assert_eq!(metal_levels, (0, 9));
        assert!(identity, "first == k with full tail hits identity fast path");
        // uploaded_levels stays view-relative: filled=4 -> Coarser(4 - 2 = 2.0).
        assert_eq!(uploaded_levels(guest_levels, min_lod, 4), Shown::Coarser(2.0));
        assert_eq!(uploaded_levels(guest_levels, min_lod, 3), Shown::All);

        // Descriptor with first = 4 > k = 2, MipLevels = 5, ResourceMinLODClamp = 5.25.
        let srv_gt_k = [
            98,
            4,
            DEFAULT_COMPONENT_MAPPING,
            0,
            4,
            5,
            0,
            5.25f32.to_bits(),
            0,
            0,
        ];
        let shape = srv_view(&srv_gt_k, guest_mips).unwrap();
        let (guest_levels, min_lod) = view_mips(shape.levels, guest_mips, shape.min_lod);
        assert_eq!(guest_levels, (4, 5));
        assert_eq!(min_lod, 1.25);
        let (metal_levels, identity) = metal_view_levels(guest_levels, k, guest_mips).unwrap();
        assert_eq!(metal_levels, (2, 5));
        assert!(!identity);
        assert_eq!(uploaded_levels(guest_levels, min_lod, 6), Shown::Coarser(2.0));

        // ResourceMinLODClamp alone (MostDetailedMip = 0, clamp = 3.0) must NEVER trim.
        let srv_clamp_only = [
            98,
            4,
            DEFAULT_COMPONENT_MAPPING,
            0,
            0, // MostDetailedMip = 0
            u32::MAX,
            0,
            3.0f32.to_bits(),
            0,
            0,
        ];
        assert_eq!(srv_most_detailed_mip(&srv_clamp_only), Some(0));
        assert_eq!(alloc_first_mip(bc7_candidate(1024, 1024, 11, 0)), 0);
        // Buffer SRV returns None; MSAA returns Some(0).
        assert_eq!(srv_most_detailed_mip(&[0, 1, 0, 0, 3, 1, 0, 0, 0, 0]), None);
        assert_eq!(srv_most_detailed_mip(&[28, 6, 0, 0, 3, 1, 0, 0, 0, 0]), Some(0));
    }

    #[test]
    fn bc_4x4_clamp_handles_pot_tails_and_npot_dimensions() {
        // POT 1024x1024 (11 mips: 1024 down to 1).
        // k=8 -> 4x4 (ok); k=9 -> 2x2 (<4, clamps to 8); k=10 -> 1x1 (<4, clamps to 8).
        assert_eq!(bc_clamp_first_mip(1024, 1024, 2), 2);
        assert_eq!(bc_clamp_first_mip(1024, 1024, 8), 8);
        assert_eq!(bc_clamp_first_mip(1024, 1024, 9), 8);
        assert_eq!(bc_clamp_first_mip(1024, 1024, 10), 8);
        assert_eq!(alloc_first_mip(bc7_candidate(1024, 1024, 11, 9)), 8);
        assert_eq!(alloc_first_mip(bc7_candidate(1024, 1024, 11, 10)), 8);

        // Rectangular POT 512x256 (10 mips): k=6 -> 8x4 (ok), k=7 -> 4x2 (clamps to 6).
        assert_eq!(alloc_first_mip(bc7_candidate(512, 256, 10, 6)), 6);
        assert_eq!(alloc_first_mip(bc7_candidate(512, 256, 10, 7)), 6);

        // NPOT 24x24 (5 mips: 24, 12, 6, 3, 1): k=2 -> 6x6 (6 % 4 != 0) clamps to k=1 (12x12).
        assert_eq!(bc_clamp_first_mip(24, 24, 2), 1);
        assert_eq!(bc_clamp_first_mip(24, 24, 3), 1);
        assert_eq!(alloc_first_mip(bc7_candidate(24, 24, 5, 2)), 1);
        assert_eq!(alloc_first_mip(bc7_candidate(24, 24, 5, 3)), 1);

        // NPOT 20x20 (5 mips: 20, 10, 5, 2, 1): k=1 -> 10x10 (10 % 4 != 0) clamps to 0.
        assert_eq!(alloc_first_mip(bc7_candidate(20, 20, 5, 1)), 0);

        // Uncompressed formats do not apply BC 4x4 clamp.
        let mut plain = bc7_candidate(1024, 1024, 11, 9);
        plain.compressed = false;
        assert_eq!(alloc_first_mip(plain), 9);

        // Ineligible kinds always return 0.
        assert_eq!(alloc_first_mip(TrimCandidate { pinned: true, ..bc7_candidate(1024, 1024, 11, 2) }), 0);
        assert_eq!(alloc_first_mip(TrimCandidate { is_title_filled: false, ..bc7_candidate(1024, 1024, 11, 2) }), 0);
        assert_eq!(alloc_first_mip(TrimCandidate { has_memory: false, ..bc7_candidate(1024, 1024, 11, 2) }), 0);
        assert_eq!(alloc_first_mip(TrimCandidate { packed_stand_in: true, ..bc7_candidate(1024, 1024, 11, 2) }), 0);
        assert_eq!(alloc_first_mip(TrimCandidate { dimension: 4, ..bc7_candidate(1024, 1024, 11, 2) }), 0);
        assert_eq!(alloc_first_mip(TrimCandidate { sample_count: 4, ..bc7_candidate(1024, 1024, 11, 2) }), 0);
        assert_eq!(alloc_first_mip(bc7_candidate(1024, 1024, 1, 2)), 0);
    }

    #[test]
    fn only_encoded_srvs_choose_minimum_most_detailed_mip() {
        let slots = [0u64; 3 * 4];
        let h0 = slots.as_ptr() as u64;
        let h1 = h0 + 32;
        let h2 = h0 + 64;

        // Committed resource with two SRVs created up front (mip 3, then mip 1).
        let r1 = make_committed_2d_resource(512, 512, 10);
        assert_eq!(crate::resource::min_srv_first_mip(r1), u32::MAX);
        let srv_mip = |m: u32| [98, 4, DEFAULT_COMPONENT_MAPPING, 0, m, u32::MAX, 0, 0, 0, 0];
        let d3 = srv_mip(3);
        let d1 = srv_mip(1);
        crate::descriptor::create_srv(std::ptr::null(), r1, &d3, h0);
        assert_eq!(crate::resource::min_srv_first_mip(r1), 3);
        crate::descriptor::create_srv(std::ptr::null(), r1, &d1, h1);
        assert_eq!(crate::resource::min_srv_first_mip(r1), 1);
        let state = crate::resource::trim_state(r1);
        // The spare mip-1 SRV has not been encoded.
        let mut c = bc7_candidate(512, 512, 10, 3);
        c.encoded_min_srv_mip = state.encoded_first();
        assert_eq!(alloc_first_mip(c), 3);

        // Creating a mip-0 SRV still leaves the allocation based on mip 3.
        crate::descriptor::create_srv(std::ptr::null(), r1, std::ptr::null(), h2);
        assert_eq!(crate::resource::min_srv_first_mip(r1), 0);
        assert_eq!(alloc_first_mip(c), 3);
        state.note_trim(3, true);
        state.note_view(3);
        assert_eq!(state.shadow_first.load(Ordering::Relaxed), 3);
        state.note_view(1);
        assert_eq!(state.shadow_first.load(Ordering::Relaxed), 0);
        c.encoded_min_srv_mip = state.encoded_first();
        assert_eq!(alloc_first_mip(c), 1);
        state.note_view(0);
        c.encoded_min_srv_mip = state.encoded_first();
        assert_eq!(alloc_first_mip(c), 0);
        release_resource(r1);

        // Placed SRVs (`create_placed_srv`) track minimum MostDetailedMip before `texture_at`.
        let mut placed_res = [0u32; 14];
        placed_res[0] = TEXTURE_2D;
        placed_res[1] = 0xdead_beef; // filler word ignored
        placed_res[4] = 512;
        placed_res[6] = 512;
        placed_res[7] = (10 << 16) | 1;
        placed_res[8] = 98;
        placed_res[9] = 1;
        placed_res[13] = 0xcafe_babe; // filler word ignored
        let addr = 0x0000_2000_4000u64;
        let placed_desc = |m: u32| {
            let mut d = [0u32; 16];
            d[..6].copy_from_slice(&[98, 4, DEFAULT_COMPONENT_MAPPING, 0, m, u32::MAX]);
            d[10] = addr as u32;
            d[11] = (addr >> 32) as u32;
            d
        };
        let p3 = placed_desc(3);
        let p0 = placed_desc(0);
        crate::descriptor::create_placed_srv(std::ptr::null(), &placed_res, &p3, h0);
        let mut placed_res_other_filler = placed_res;
        placed_res_other_filler[1] = 0;
        placed_res_other_filler[13] = 0;
        crate::descriptor::create_placed_srv(std::ptr::null(), &placed_res_other_filler, &p0, h1);
        assert_eq!(
            crate::resource::take_placed_srv_first_mip(addr, &placed_res_other_filler),
            Some(0)
        );
    }

    #[test]
    fn regrow_from_later_finer_srv_preserves_tail_validity_without_pinning() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 2,
            mips: 5,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        let mut old_validity = Validity::new(&layout, 2);
        // Old trimmed texture allocated at k = 2 with tail [2..5) uploaded.
        let old_k = 2u32;
        for slice in 0..2 {
            for mip in old_k..5 {
                old_validity.uploaded(mip, slice, 1);
            }
        }
        assert_eq!(old_validity.filled_from((2, 3), (0, 2)), 2);

        // A later SRV arrives with MostDetailedMip = 1 < old_k -> RegrowReason::View.
        let new_k = regrow_first_mip(RegrowReason::View, 1, 0);
        let copies = old_validity.regrow_copies(old_k, 2);
        assert_eq!(copies, [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]);
        // Every copied tail mip translates cleanly on both allocations.
        for &(_, guest_mip) in &copies {
            assert_eq!(guest_to_metal_mip(guest_mip, old_k, 5), Some(guest_mip - old_k));
            assert_eq!(guest_to_metal_mip(guest_mip, new_k, 5), Some(guest_mip - new_k));
        }
        // Cloned validity on the regrown texture preserves initialized tail [2..5) while [0..2) remain pending.
        let new_validity = old_validity.clone();
        assert_eq!(new_validity.filled_from((2, 3), (0, 2)), 2);
        assert_eq!(new_validity.filled_from((0, 5), (0, 2)), 2);
        assert!(new_validity.any_upload(0, 5, 2, false));
        assert!(!new_validity.any_upload(2, 5, 2, false));

        // Telemetry + anti-thrash pin on real Resource & address.
        let r = make_committed_2d_resource(256, 256, 5);
        let addr = 0x5000_0000u64;
        let shape = TrimShape { format: 98, width: 256, height: 256, mips: 5, flags: 0 };
        let stats = TrimStats::new();
        let mut pins = TrimPins::default();
        assert!(!crate::resource::no_trim(r));
        assert!(!pins.is_pinned(addr, shape));

        let (pin_delta, shape_pinned) = pins.note_regrow(false, addr, shape, RegrowReason::View);
        assert_eq!(pin_delta, 0);
        assert!(!shape_pinned);
        stats.pinned.fetch_add(pin_delta, Ordering::Relaxed);
        stats.note_regrow(RegrowReason::View, 2 << 20, 150);

        let snap = stats.snapshot();
        assert_eq!(snap.regrow_count, 1);
        assert_eq!(snap.regrow_bytes, 2 << 20);
        assert_eq!(snap.regrow_us, 150);
        assert_eq!(snap.by_count[RegrowReason::View.index()], 1);
        assert_eq!(snap.by_bytes[RegrowReason::View.index()], 2 << 20);
        assert_eq!(snap.pinned, 0);
        assert_eq!(snap.missing_hit, 0);
        // Recreating the same resource or at the same guest address can still trim.
        assert!(!crate::resource::no_trim(r));
        assert!(!pins.is_pinned(addr, shape));
        assert_eq!(
            alloc_first_mip(TrimCandidate {
                pinned: crate::resource::no_trim(r) || pins.is_pinned(addr, shape),
                ..bc7_candidate(256, 256, 5, 2)
            }),
            2
        );
        assert!(crate::resource::set_no_trim(r));
        assert!(!crate::resource::set_no_trim(r));
        release_resource(r);
    }

    #[test]
    fn copy_and_rtv_dsv_uav_regrows_pin_repeated_shapes_while_view_does_not() {
        let shape = TrimShape { format: 98, width: 512, height: 512, mips: 10, flags: 0 };
        let stats = TrimStats::new();
        let mut pins = TrimPins::default();

        // View regrows across >= SHAPE_PIN_THRESHOLD distinct addresses never pin the shape itself.
        for i in 0..(SHAPE_PIN_THRESHOLD + 2) {
            let addr = 0x1000_0000 + u64::from(i) * 0x10000;
            let (delta, shape_pinned) = pins.note_regrow(false, addr, shape, RegrowReason::View);
            assert_eq!(delta, 0);
            assert!(!shape_pinned);
            assert!(!pins.is_pinned(addr, shape));
        }
        assert!(!pins.is_pinned(0x9000_0000, shape), "fresh address still trimmable after view regrows");

        // Non-view regrows (Copy + RtvDsvUav) pin the shape once they reach SHAPE_PIN_THRESHOLD.
        let non_view_shape = TrimShape { format: 28, width: 128, height: 128, mips: 8, flags: 0 };
        for i in 0..SHAPE_PIN_THRESHOLD {
            let addr = 0x2000_0000 + u64::from(i) * 0x10000;
            let reason = if i % 2 == 0 { RegrowReason::Copy } else { RegrowReason::RtvDsvUav };
            let (delta, shape_pinned) = pins.note_regrow(true, addr, non_view_shape, reason);
            stats.pinned.fetch_add(delta, Ordering::Relaxed);
            stats.note_regrow(reason, 1 << 20, 40);
            if i + 1 < SHAPE_PIN_THRESHOLD {
                assert!(!shape_pinned);
                assert_eq!(delta, 1);
                assert!(!pins.is_pinned(0x8000_0000, non_view_shape));
            } else {
                assert!(shape_pinned);
                assert_eq!(delta, 2, "resource pin + shape pin");
                assert!(pins.is_pinned(0x8000_0000, non_view_shape), "fresh address of pinned shape is never trimmed");
            }
        }
        let snap = stats.snapshot();
        assert_eq!(snap.regrow_count, u64::from(SHAPE_PIN_THRESHOLD));
        assert_eq!(snap.by_count[RegrowReason::Copy.index()], 4);
        assert_eq!(snap.by_count[RegrowReason::RtvDsvUav.index()], 4);
        assert_eq!(snap.by_bytes[RegrowReason::Copy.index()], 4 << 20);
        assert_eq!(snap.by_bytes[RegrowReason::RtvDsvUav.index()], 4 << 20);
        assert_eq!(snap.pinned, u64::from(SHAPE_PIN_THRESHOLD) + 1);
        assert_eq!(snap.missing_hit, 0);
        assert_eq!(
            alloc_first_mip(TrimCandidate {
                pinned: pins.is_pinned(0x8000_0000, non_view_shape),
                ..bc7_candidate(128, 128, 8, 2)
            }),
            0
        );
    }

    #[test]
    fn regrow_step_and_address_reuse() {
        assert_eq!(regrow_first_mip(RegrowReason::View, 4, 0), 4);
        assert_eq!(regrow_first_mip(RegrowReason::View, 4, 1), 3);
        assert_eq!(regrow_first_mip(RegrowReason::View, 4, 2), 2);
        assert_eq!(regrow_first_mip(RegrowReason::View, 1, 2), 0);
        assert_eq!(regrow_first_mip(RegrowReason::Copy, 4, 0), 0);

        let mut addresses = HashMap::new();
        assert!(!note_address(&mut addresses, 100, 1, true));
        assert!(!note_address(&mut addresses, 100, 1, false));
        assert!(note_address(&mut addresses, 100, 2, true));
        assert!(!note_address(&mut addresses, 100, 2, true));
        assert!(note_address(&mut addresses, 100, 3, false));
        assert!(!note_address(&mut addresses, 100, 3, true));
    }

    #[test]
    fn regrow_copies_skip_dirty_subresources_and_regrow_failed_marks_stale_tail_dirty() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 2,
            mips: 5,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        let mut old_validity = Validity::new(&layout, 2);
        let old_k = 2u32;
        for slice in 0..2 {
            for mip in old_k..5 {
                old_validity.uploaded(mip, slice, 1);
            }
        }
        // Mark (slice=0, mip=2) dirty via a guest CPU write into mip 2.
        let mip2_off = layout.offset(2, 0, 0, 0).unwrap();
        assert!(old_validity.written_from(mip2_off..mip2_off + 16, old_k));

        let (mut new_validity, copies) = old_validity.clone_for_regrow(old_k, 2);
        // Dirty (0, 2) must be excluded from GPU regrow_copies so stage_texture
        // does not collide with copy_from_texture_to_texture in the same blit encoder.
        assert_eq!(copies, [(0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]);
        assert!(new_validity.needs_upload(2, 0, false));
        assert!(!new_validity.needs_upload(3, 0, false));
        assert_eq!(new_validity.filled_from((2, 3), (0, 1)), 3);

        // Simulate a newer upload on (1, 4) before a regrow-only upload fails at version 1.
        new_validity.uploaded(4, 1, 2);
        for &(slice, mip) in &copies {
            new_validity.regrow_failed(mip, slice, 1);
        }
        // Copied subresources at version <= 1 become uninitialized + dirty again;
        // (1, 4) uploaded at version 2 is preserved.
        assert!(new_validity.needs_upload(3, 0, false));
        assert!(new_validity.needs_upload(4, 0, false));
        assert!(new_validity.needs_upload(2, 1, false));
        assert!(new_validity.needs_upload(3, 1, false));
        assert!(!new_validity.needs_upload(4, 1, false));
    }

    #[test]
    fn a_pending_regrow_is_published_only_after_its_copy_settled() {
        // The cached texture stays bound while the copy is on its way.
        assert_eq!(promotion(true, REGROW_UNFILLED), Promotion::Wait);
        assert_eq!(promotion(true, REGROW_FILLED), Promotion::Publish);
        // Its cached texture left the cache: the replacement goes as well,
        // filled or not, so nothing publishes content read before a remap.
        assert_eq!(promotion(false, REGROW_UNFILLED), Promotion::Discard);
        assert_eq!(promotion(false, REGROW_FILLED), Promotion::Discard);
        // A replacement that was never deferred (state 0) never publishes.
        assert_eq!(promotion(true, 0), Promotion::Wait);
    }

    #[test]
    fn held_unfilled_cells_skip_only_the_lookups_own_regrow() {
        // Each lookup that names an unfilled held replacement adds a cell
        // unless it made that replacement itself.
        let cells = |named: usize| u64::from(foreign_held_cell(named));
        // Own cell: the lookup regrew the texture it names (in
        // `texture_for_unfilled` or after the view's levels were known).
        begin_view_lookup();
        note_made_held(0x1000);
        assert_eq!(cells(0x1000), 0);
        // Foreign cell: a later lookup names the same replacement.
        begin_view_lookup();
        assert_eq!(cells(0x1000), 1);
        // Or one that made another regrow first.
        note_made_held(0x2000);
        assert_eq!(cells(0x1000), 1);
        assert_eq!(cells(0x2000), 0);
    }

    #[test]
    fn a_view_of_a_held_regrow_is_made_of_the_coarsest_texture_it_replaced_that_holds_it() {
        // A copy regrow replaced the cached texture (from mip 3) and
        // discarded its pending view replacement (from mip 1).
        let replaced = [3, 1];
        // Views the cached texture holds keep naming it.
        assert_eq!(held_view_source(3, replaced), Some(0));
        assert_eq!(held_view_source(5, replaced), Some(0));
        // Finer views had the pending replacement: they keep naming it, not
        // the unfilled replacement submissions in flight would read.
        assert_eq!(held_view_source(2, replaced), Some(1));
        assert_eq!(held_view_source(1, replaced), Some(1));
        // Finer still: nothing named it before, the replacement serves it.
        assert_eq!(held_view_source(0, replaced), None);
        // Without a pending replacement only the cached texture serves.
        assert_eq!(held_view_source(2, [3]), None);
        // A replacement of a replacement holds every level.
        assert_eq!(held_view_source(0, [0]), Some(0));
        assert_eq!(held_view_source(0, []), None);
    }

    #[test]
    fn only_the_boundarys_own_non_view_regrows_wait_under_the_heaps_lock() {
        // After the boundary's slot writes: its own non-view regrow waits.
        assert!(release_waits(true, false, true));
        // A record thread's (copy, clear, target) stays held instead.
        assert!(!release_waits(true, false, false));
        // A view regrow never waits under the lock.
        assert!(!release_waits(true, true, true));
        // Before the slot writes nothing waits under the lock.
        assert!(!release_waits(false, false, true));
        assert!(!release_waits(false, false, false));
    }

    #[test]
    fn the_frame_tally_hands_back_only_frames_with_activity() {
        let mut tally = FrameTally::default();
        assert_eq!(tally.advance(5), None);
        tally.regrows += 2;
        tally.by_reason[RegrowReason::Copy.index()] += 2;
        tally.early_nonview += 1;
        // Same frame: keeps counting.
        assert_eq!(tally.advance(5), None);
        tally.pending_views += 3;
        let done = tally.advance(6).expect("frame 5 had regrows");
        assert_eq!((done.frame, done.regrows, done.early_nonview, done.pending_views), (5, 2, 1, 3));
        assert_eq!(Reasons(done.by_reason).to_string(), "copy:2");
        assert_eq!(tally, FrameTally { frame: 6, ..FrameTally::default() });
        // A quiet frame is not handed back.
        assert_eq!(tally.advance(9), None);
        assert_eq!(tally.frame, 9);
    }

    /// A sliced view of a trimmed texture (levels `alloc_first_mip..`) maps
    /// onto Metal levels inside the backing texture, never at its identity
    /// fast path, and its cache key differs from the whole view's that the
    /// full upload serves again (`Shown::All`).
    #[test]
    fn a_coarser_slice_maps_inside_the_backing_texture_and_keys_apart() {
        for mips in 1..=14u32 {
            for k in 0..mips {
                for first in k..mips {
                    for count in 1..=mips - first {
                        let (levels, min_lod) = view_mips((first, count), mips, first as f32);
                        let (whole, _) = metal_view_levels(levels, k, mips).unwrap();
                        for filled in 0..=mips {
                            let Some((sliced, _)) = coarser_slice(levels, min_lod, filled) else {
                                continue;
                            };
                            let (metal, identity) = metal_view_levels(sliced, k, mips)
                                .expect("a sliced view stays inside the backing texture");
                            let at = (mips, k, first, count, filled);
                            assert!(!identity, "{at:?}");
                            assert_eq!(metal, (filled - k, first + count - filled), "{at:?}");
                            assert!(metal.0 + metal.1 <= mips - k, "{at:?}");
                            assert_ne!(metal, whole, "{at:?}");
                            // Every level in: the whole view again.
                            assert_eq!(uploaded_levels(levels, min_lod, first), Shown::All);
                        }
                    }
                }
            }
        }
    }
}
