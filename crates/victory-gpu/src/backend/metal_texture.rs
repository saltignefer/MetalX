//! Title textures on Metal (TEXTURES.md "The Metal path", first version):
//!
//! - made lazily, the first time a view of them is bound;
//! - title-filled textures (no render target / depth / unordered flag)
//!   upload readable mip levels, then refresh CPU-owned regions on completed guest writes;
//! - GPU-written textures live in Metal, with F44 readback for selected UAVs;
//! - views are Metal texture views (format, mip range, slices, swizzle from
//!   the D3D12 description words) whose `gpuResourceID` goes in the entry.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use victory_metal::{Buffer, CommandBuffer, Compute};
use victory_metal::events::SharedEvent;
use victory_metal::ir::DescriptorEntry;
use victory_metal::sys::{self, WMTPixelFormat, WMTTextureSwizzle, WMTTextureSwizzleChannels, WMTTextureType, WMTTextureUsage};
use victory_metal::texture::{Texture, TextureDescriptor};

use super::metal::MetalBackend;
use super::metal_texture_content::{TexelBox, UnreadyCopies, Validity};
use super::metal_provisional::{ChangeCounted, MipHole, TextureFacts, TextureWake, UNOBSERVED, WatchedBool, WatchedU32, add_stages, note_staged_levels, observed_after_check, only_the_hole, only_the_hole_or_dirty, park_or_refusal, refusal, Refusal};
use super::metal_depth_access::{PassView, sparse_candidates};
use super::metal_depth_sync::{
    CleanDepthRequest, DepthCopyEncoder, DepthCopyKind, DepthCopyPhase, DepthExits, DepthFreshness, DepthMap, DepthPlaneState, DepthScratch, DepthSubresource,
    FallbackMark, ShadowOrdering, blit_commands, depth_state_generation, encode_round, round_encoders, sync_opt,
};
use super::metal_map::{dxgi_format as dx, format_props, map_pixel_format};
use super::metal_texture_upload_budget::{CAPACITY, SLAB_COUNT, SlabPool, SlabSlice, snapshot_hash};
use super::metal_texture_format_view as format_view;
use super::metal_texture_heap::{HeapRef, MakeFailure};
use super::metal_texture_trim::{self as trim, RegrowReason, TrimCandidate, TrimShape};
use super::metal_retire::TextureReuseKey;
use super::metal_texture_view::{
    CoarserView, DEFAULT_COMPONENT_MAPPING, IDENTITY_SWIZZLE, Shown, coarser_slice, coarser_view_for, TEXTURE_3D, is_depth_pixel, is_depth_texture,
    null_view_shape, null_view_shape_of_type, shown_levels,
    srv_most_detailed_mip, srv_oob_meta_hi, srv_view, texture_height, texture_shape, uav_view,
    depth_view_pixel, view_mips, view_plane, view_swizzle,
};
use crate::object::This;
use crate::resource::{ResourceDesc, texture_layout, texture_memory};

pub(crate) mod view_cache_v2;

thread_local! {
    static TRANSIENT_DENIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a texture looked up on this thread since the last call was
/// refused transiently (to be made later, `TextureFailures`); clears it.
pub(super) fn take_transient_denial() -> bool {
    TRANSIENT_DENIAL.replace(false)
}

thread_local! {
    static SHOWN_NOTHING: std::cell::Cell<Option<super::metal_picture::Count>> = const { std::cell::Cell::new(None) };
}

/// The kind of the view this thread last encoded as null because none of
/// its levels is filled (`Shown::Nothing`), since the last call; clears it.
/// Counted by the slot writer, which knows what the slot held.
pub(super) fn take_shown_nothing() -> Option<super::metal_picture::Count> {
    SHOWN_NOTHING.replace(None)
}

/// `VICTORY_METAL_COARSER_SLICE_VIEW` ([`CoarserView`]), read once.
fn coarser_view() -> CoarserView {
    static MODE: std::sync::OnceLock<CoarserView> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = CoarserView::parse(std::env::var("VICTORY_METAL_COARSER_SLICE_VIEW").ok().as_deref());
        if mode != CoarserView::Off {
            tracing::info!(mode = mode.name(), "Metal partly filled views (VICTORY_METAL_COARSER_SLICE_VIEW)");
        }
        mode
    })
}

/// Sampled view lookups that `VICTORY_METAL_COARSER_SLICE_VIEW` bound as a
/// view of the filled levels only (`=1`) or as a null texture (`=null`).
static COARSER_SLICED_VIEWS: AtomicU64 = AtomicU64::new(0);
static COARSER_NULL_VIEWS: AtomicU64 = AtomicU64::new(0);

/// The shape of a shared null texture: (Metal type, slices to zero, pixel
/// format, unordered). The cache key is all but the slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NullShape {
    type_: WMTTextureType,
    slices: u32,
    format: WMTPixelFormat,
    unordered: bool,
}

impl NullShape {
    fn key(self) -> (u32, u32, bool) {
        (self.type_.0, self.format.0, self.unordered)
    }
}

/// Null textures a `=null` lookup wanted but found not made yet: making one
/// waits for the GPU, which a lookup under the descriptor heaps lock must
/// not. They are made before the next boundary takes the lock
/// ([`MetalBackend::make_wanted_nulls`]); the lookup meanwhile binds the
/// view as `=off` would.
#[derive(Default)]
struct WantedNulls(Vec<NullShape>);

impl WantedNulls {
    fn want(&mut self, shape: NullShape) -> bool {
        let new = !self.0.contains(&shape);
        if new {
            self.0.push(shape);
        }
        new
    }
}

static WANTED_NULLS: Mutex<WantedNulls> = Mutex::new(WantedNulls(Vec::new()));

/// Counts the shared null textures published ([`MetalBackend::make_null`]):
/// a slot bound as `=off` while its null was wanted is made again once it
/// moves ([`ProvisionalToken::null_published`]).
static NULLS_PUBLISHED: AtomicU64 = AtomicU64::new(0);

/// Counts one such lookup; logs at every power of two of the count.
fn note_coarser_view(mode: CoarserView, levels: (u32, u32), sliced: (u32, u32)) {
    let counter = if mode == CoarserView::Null { &COARSER_NULL_VIEWS } else { &COARSER_SLICED_VIEWS };
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(
            mode = mode.name(),
            coarser_sliced_views = COARSER_SLICED_VIEWS.load(Ordering::Relaxed),
            coarser_null_views = COARSER_NULL_VIEWS.load(Ordering::Relaxed),
            frame = super::metal_render::recording_frame(),
            levels = ?levels,
            sliced = ?sliced,
            "Metal: partly filled view sliced to its filled levels"
        );
    }
}

const RENDER_TARGET: u32 = 1;
const DEPTH: u32 = 2;
const UNORDERED: u32 = 4;
const TEXTURE_2D: u32 = 3;
const REFRESH_BYTES: u64 = 8 << 20;
const REFRESH_CHECKS: usize = 16;
const REFRESH_TIME: Duration = Duration::from_micros(500);
const IDLE_AFTER: u32 = 60;

/// What a provisional slot's texture entry was made from
/// (`VICTORY_METAL_PROVISIONAL_LEVELS`, `metal::provisional_levels`): the
/// texture, the view's levels and slices, how far they were filled, and
/// the texture's validity generation.
#[derive(Clone)]
pub(crate) struct ProvisionalToken {
    texture: std::sync::Weak<MetalTexture>,
    levels: (u32, u32),
    slices: (u32, u32),
    filled: u32,
    generation: u64,
    /// The texture's content count read before the last full check that
    /// kept the slot ([`observed_after_check`]).
    observed: u64,
    /// [`NULLS_PUBLISHED`] read before a `=null` lookup found its null not
    /// made yet and bound the view as `=off`. Such a slot is never observed,
    /// so it neither skips nor parks: every refresh checks it in full.
    null_pending: Option<u64>,
}

impl ProvisionalToken {
    /// Whether its entry is a null texture: no level of the view filled.
    pub(crate) fn shows_nothing(&self) -> bool {
        self.filled.saturating_sub(self.levels.0) >= self.levels.1
    }

    /// Whether a null was published since its `=null` lookup missed: the
    /// `=off` entry is stale and the slot is made again, now with the null.
    fn null_published(&self) -> bool {
        self.null_pending.is_some_and(|seen| NULLS_PUBLISHED.load(Ordering::Acquire) != seen)
    }

    /// Whether [`TextureUploads::provisional_unchanged`] would keep the slot
    /// now and queue nothing, read without the content lock
    /// ([`unchanged_since`]). False sends it to that check. The caller holds
    /// the upload batch guard, so no other batch is staging (clearing
    /// `dirty`, lowering `requested_mip`, checking a remap) meanwhile; the
    /// flags are read inside [`ChangeCounted::quiet_read`], so no content
    /// writer (DirectStorage included, which takes no batch guard) was
    /// mid-change, and every flag a writer clears it clears inside the
    /// content's critical section.
    pub(crate) fn unchanged_since_observed(&self, _batch: &TextureUploads<'_>) -> bool {
        if self.observed == UNOBSERVED { return false; }
        let Some(t) = self.texture.upgrade() else { return false };
        self.texture_unchanged(&t)
    }

    /// `VICTORY_METAL_PROVISIONAL_INDEX`: the texture's id
    /// ([`TextureWake::id`], never reused) when the slot can be parked under
    /// it until it changes: its wake armed first, then the same lock-free
    /// check as [`Self::unchanged_since_observed`] passed, so a change
    /// stored after that check wakes it. `None` sends the slot to the full
    /// check at every move, as without the index. Called right after a full
    /// check kept the slot, holding the same batch guard.
    /// `Err`: why not ([`Refusal`], counted by the caller).
    pub(crate) fn park_key(&self, _batch: &TextureUploads<'_>) -> Result<u64, Refusal> {
        if self.observed == UNOBSERVED { return Err(Refusal::Unobserved); }
        let t = self.texture.upgrade().ok_or(Refusal::Gone)?;
        let mut seen = None;
        let parked = park_or_refusal(&t.provisional_wake, || {
            seen = texture_facts(&t);
            seen.map_or(Some(Refusal::Busy), |facts| refusal(self.observed, self.levels.0, facts))
        });
        if parked == Err(Refusal::Dirty) {
            note_dirty_refusal(&t, seen);
        }
        parked
    }

    /// `VICTORY_METAL_EVICTED_FAST`: [`Self::park_key`], and with `holes`
    /// a slot it refuses for its hole alone ([`only_the_hole`]) is parked on
    /// that hole when [`hole_park_key`] keys it (`Some`). With `allow_dirty`
    /// (`VICTORY_METAL_EVICTED_FAST=2`), `Refusal::Dirty` with a hole
    /// ([`only_the_hole_or_dirty`]) is also parked on the hole when no
    /// readable mip needs upload. The wake is armed before any fact is read,
    /// as there, so a change of any after it (`keep_refreshing` included)
    /// wakes the slot.
    pub(crate) fn park_key_or_hole(&self, _batch: &TextureUploads<'_>, holes: bool, allow_dirty: bool)
        -> Result<(u64, Option<super::metal_evicted_fast::HoleKey>), Refusal> {
        if self.observed == UNOBSERVED { return Err(Refusal::Unobserved); }
        let t = self.texture.upgrade().ok_or(Refusal::Gone)?;
        let mut seen = None;
        let parked = park_or_refusal(&t.provisional_wake, || {
            seen = texture_facts(&t);
            seen.map_or(Some(Refusal::Busy), |facts| refusal(self.observed, self.levels.0, facts))
        });
        match parked {
            Ok(texture) => Ok((texture, None)),
            Err(Refusal::MipHole) if holes && seen.is_some_and(|facts| only_the_hole(self.observed, self.levels.0, facts)) => {
                match hole_park_key(&t, allow_dirty) {
                    Ok(key) => Ok((t.provisional_wake.id(), Some(key))),
                    Err(why) => {
                        super::metal_evicted_fast::note_refusal(why);
                        Err(Refusal::MipHole)
                    }
                }
            }
            Err(Refusal::Dirty) => {
                if holes && allow_dirty && seen.is_some_and(|facts| only_the_hole_or_dirty(self.observed, self.levels.0, facts)) {
                    match hole_park_key(&t, true) {
                        Ok(key) => return Ok((t.provisional_wake.id(), Some(key))),
                        Err(why) => super::metal_evicted_fast::note_refusal(why),
                    }
                }
                note_dirty_refusal(&t, seen);
                Err(Refusal::Dirty)
            }
            Err(why) => Err(why),
        }
    }

    fn texture_unchanged(&self, t: &MetalTexture) -> bool {
        self.texture_refusal(t).is_none()
    }

    /// Why [`unchanged_since`] fails now, `None` when it passes.
    fn texture_refusal(&self, t: &MetalTexture) -> Option<Refusal> {
        let Some(facts) = texture_facts(t) else { return Some(Refusal::Busy) };
        refusal(self.observed, self.levels.0, facts)
    }
}

/// What [`unchanged_since`] reads of `t`, read inside
/// [`ChangeCounted::quiet_read`]; `None` while a content writer is about.
fn texture_facts(t: &MetalTexture) -> Option<TextureFacts> {
    t.content.quiet_read(|changes| TextureFacts {
        changes,
        evicted: t.evicted.load(Ordering::Acquire),
        dirty: t.dirty.load(Ordering::Acquire),
        remap_kept: t.remap_kept.load(Ordering::Acquire),
        fully_uploaded: t.fully_uploaded.load(Ordering::Acquire),
        mip_hole: t.mip_hole.holed(),
        requested_mip: t.requested_mip.load(Ordering::Relaxed),
        alloc_first_mip: t.alloc_first_mip,
    }).map(|(_, facts)| facts)
}

/// `VICTORY_METAL_EVICTED_FAST`: the hole key of `t` (wake armed, every
/// fact but its hole quiet), staged as the full check stages it: from its
/// finest requested level, as far as its title memory reads
/// ([`super::metal_evicted_fast::hole_key`]).
fn hole_park_key(t: &MetalTexture, allow_dirty: bool) -> Result<super::metal_evicted_fast::HoleKey, super::metal_evicted_fast::Refusal> {
    use super::metal_evicted_fast::{Refusal, hole_key};
    let requested = t.requested_mip.load(Ordering::Acquire).max(t.alloc_first_mip);
    if t.memory == 0 || requested >= t.mips { return Err(Refusal::Untracked); }
    let layout = texture_layout(&t.desc).ok_or(Refusal::Untracked)?;
    let layout = &layout.planes.first().ok_or(Refusal::Untracked)?.layout;
    let needed = usize::try_from(layout.bytes_from(requested)).map_err(|_| Refusal::Untracked)?;
    if needed == 0 { return Err(Refusal::Readable); }
    hole_key(t.memory, needed, victory_core::host_pages::generation, crate::watch::overlap_epoch,
        |at, len| usize::try_from(victory_metal::chunks::committed_extent(at as u64, len as u64)).unwrap_or(usize::MAX),
        |at| victory_core::host_pages::find(at).is_some(),
        |readable| if allow_dirty {
            hole_stages_nothing_dirty(t, layout, requested, readable as u64)
        } else {
            hole_stages_nothing(t, layout, requested, readable as u64)
        })
}

/// Whether `stage_texture` of `t` from level `requested`, finding
/// `readable` bytes readable, queues nothing: no level readable, or none
/// finer than the published one, with neither a title write nor the
/// refresh keeping it.
fn hole_stages_nothing(t: &MetalTexture, layout: &victory_formats::texture::Layout, requested: u32, readable: u64) -> bool {
    if t.keep_refreshing.load(Ordering::Acquire) { return false; }
    let Some(first) = super::metal_detile::readable_mip(layout, requested, readable) else { return true };
    let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
    first >= content.published.first_mip && !content.validity.dirty_from(t.alloc_first_mip)
}

/// Whether `stage_texture` of `t` from `requested`, finding `readable` bytes
/// readable, would build an empty upload plan: no level readable, or none
/// finer than the published one and no subresource at `mip >= first` needing
/// upload (`needs_upload(mip, slice, false)`).
fn hole_stages_nothing_dirty(
    t: &MetalTexture,
    layout: &victory_formats::texture::Layout,
    requested: u32,
    readable: u64,
) -> bool {
    if t.keep_refreshing.load(Ordering::Acquire) { return false; }
    let Some(first) = super::metal_detile::readable_mip(layout, requested, readable) else { return true };
    let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
    super::metal_evicted_fast::dirty_hole_stages_nothing(
        &content.validity,
        first,
        content.published.first_mip,
        t.mips,
        t.slices,
    )
}

fn dirty_hole_would_stage_nothing(t: &MetalTexture) -> bool {
    let requested = t.requested_mip.load(Ordering::Acquire).max(t.alloc_first_mip);
    if t.memory == 0 || requested >= t.mips { return false; }
    let Some(layout) = texture_layout(&t.desc) else { return false };
    let Some(plane) = layout.planes.first() else { return false };
    let layout = &plane.layout;
    let Ok(needed) = usize::try_from(layout.bytes_from(requested)) else { return false };
    if needed == 0 { return false; }
    let readable = victory_metal::chunks::committed_extent(t.memory as u64, needed as u64);
    hole_stages_nothing_dirty(t, layout, requested, readable)
}

fn note_dirty_refusal(t: &MetalTexture, seen: Option<TextureFacts>) {
    if !seen.is_some_and(|facts| facts.mip_hole) {
        return;
    }
    use super::metal_lever_telemetry::{Count, add};
    add(Count::ProvRefusedDirtyHoled, 1);
    // The layout, `committed_extent` (VirtualQuery) and content lock below run for every
    // holed `Dirty` refusal (~2.8k/frame on Series S under the base's EVICTED_FAST=1 +
    // PROVISIONAL_INDEX=1): only the measuring arm pays for them.
    if super::metal_evicted_fast::mode() == super::metal_evicted_fast::Mode::Shadow
        && dirty_hole_would_stage_nothing(t)
    {
        add(Count::ProvRefusedDirtyWouldStageNothing, 1);
    }
}

fn monitor_cpu_texture(eligible: bool, placed: bool, cpu_access: bool, linear: bool, movie_plane: bool, small_atlas: bool) -> bool {
    // Placed views include thousands of small, linear streamed textures. A
    // write enrolls those through track_cpu_texture. Keep polling ordinary
    // linear resources, large movie planes, and ordinary glyph atlases.
    eligible && (cpu_access || (linear && (!placed || movie_plane)) || (!placed && small_atlas))
}

/// Logs why a texture or view could not be made (first 96 times).
fn fail(why: &'static str, d: Option<&ResourceDesc>, words: Option<&[u32]>) {
    // once per (reason, format, dimension, flags, view format, view dimension)
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(&'static str, [u32; 5])>>> = std::sync::Mutex::new(None);
    let key = (
        why,
        [
            d.map_or(0, |d| d.format),
            d.map_or(0, |d| d.dimension),
            d.map_or(0, |d| d.flags),
            words.and_then(|w| w.first().copied()).unwrap_or(0),
            words.and_then(|w| w.get(1).copied()).unwrap_or(0),
        ],
    );
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        if seen.len() >= 256 || !seen.insert(key) {
            return;
        }
    }
    match d {
        Some(d) => tracing::warn!(
            why,
            format = d.format,
            dimension = d.dimension,
            flags = d.flags,
            width = d.width,
            height = d.height,
            depth_or_array = d.depth_or_array_size,
            mips = d.mip_levels,
            samples = d.sample_count,
            words = ?words.map(|w| &w[..w.len().min(10)]),
            "Metal texture: left empty"
        ),
        None => tracing::warn!(why, words = ?words.map(|w| &w[..w.len().min(10)]), "Metal texture: left empty"),
    }
}

/// Texture allocations admission refused after the shutdown request
/// (`metal_shutdown::requested`): nothing is drawn after it, so they are
/// counted, not reported as `left empty`.
static REFUSED_AFTER_SHUTDOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A texture allocation admission refused: `left empty`, or after the
/// shutdown request only counted (`refused_after_shutdown`, logged at
/// powers of two).
fn refused_admission(d: &ResourceDesc) {
    if super::metal_shutdown::requested() {
        let n = REFUSED_AFTER_SHUTDOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(refused_after_shutdown = n, width = d.width, height = d.height, format = d.format,
                "Metal texture: allocation refused after the shutdown request (not drawn)");
        }
    } else {
        fail("newTexture failed", Some(d), None);
    }
}

/// What decides whether a texture of `d` stored as `pixel` gets
/// `PixelFormatView` (`metal_texture_format_view`).
fn made_as(d: &ResourceDesc, pixel: WMTPixelFormat) -> format_view::Made {
    format_view::Made { dxgi: crate::resource::pc_format(d.format), flags: d.flags, pixel: pixel.0 }
}

fn checked_texture_descriptor(
    d: &ResourceDesc,
    pixel: WMTPixelFormat,
    format_views: bool,
    alloc_first_mip: u32,
) -> Option<TextureDescriptor> {
    let guest_mips = u32::from(d.mip_levels.max(1));
    let (type_, depth, slices) = texture_shape(d.dimension, d.depth_or_array_size, d.sample_count);
    let type_ = WMTTextureType(type_ as u32);
    let usage = format_view::texture_usage(d.flags, pixel.0, format_views);
    let Ok(width) = u32::try_from(d.width) else {
        fail("width", Some(d), None);
        return None;
    };
    let (width, height, mips) = trim::allocated_extent(
        u64::from(width),
        u64::from(texture_height(d.dimension, d.height)),
        guest_mips,
        alloc_first_mip,
    );
    let desc = TextureDescriptor {
        pixel_format: pixel,
        width: width as u32,
        height: height as u32,
        depth,
        array_length: slices,
        type_,
        mipmap_level_count: mips,
        sample_count: d.sample_count.max(1),
        usage: WMTTextureUsage(usage as _),
        options: sys::WMTResourceOptions(0x20), // storage mode private
    };
    if let Err(error) = desc.check_limits() {
        tracing::debug!(%error, "newTexture");
        fail("newTexture failed", Some(d), None);
        return None;
    }
    Some(desc)
}

fn log_atomic_candidate_uav(d: &ResourceDesc, pixel: WMTPixelFormat, usage: u32) {
    let pc_format = crate::resource::pc_format(d.format);
    if d.flags & UNORDERED == 0
        || d.flags & DEPTH != 0
        || !matches!(pc_format, 15 | 17 | 39 | 42 | 43)
    {
        return;
    }
    static SEEN: Mutex<Option<HashSet<(u32, u32, u64, u32)>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = seen.get_or_insert_with(HashSet::new);
    if set.len() >= 32 || !set.insert((d.format, pixel.0, d.width, d.height)) {
        return;
    }
    tracing::info!(
        dxgi = d.format,
        pc_format,
        pixel = pixel.0,
        usage = format_args!("{usage:#x}"),
        width = d.width,
        height = d.height,
        "Metal UAV atomic-candidate texture"
    );
}

pub(super) struct ChangedTextureAddresses {
    addresses: Mutex<HashSet<u64>>,
    pending: AtomicBool,
    /// Only address sets (`changed_color_targets`) track per-texture
    /// generations; Metal GPU ID sets (`pending_regrow_rebind`) do not.
    track_tex_gen: bool,
}

impl Default for ChangedTextureAddresses {
    fn default() -> Self {
        Self {
            addresses: Mutex::new(HashSet::new()),
            pending: AtomicBool::new(false),
            track_tex_gen: true,
        }
    }
}

impl ChangedTextureAddresses {
    pub fn without_tex_gen() -> Self {
        Self {
            addresses: Mutex::new(HashSet::new()),
            pending: AtomicBool::new(false),
            track_tex_gen: false,
        }
    }

    pub fn insert(&self, at: u64) {
        if self.track_tex_gen && super::metal_pending_offlock_v2::is_enabled_or_shadow() {
            super::metal_pending_offlock_v2::bump_texture_gen(at as usize);
        }
        let mut addresses = self.addresses.lock().unwrap_or_else(|e| e.into_inner());
        addresses.insert(at);
        self.pending.store(true, Ordering::Release);
    }

    pub fn extend(&self, items: impl IntoIterator<Item = u64>) {
        let mut iter = items.into_iter().peekable();
        if iter.peek().is_none() {
            return;
        }
        let bump = self.track_tex_gen && super::metal_pending_offlock_v2::is_enabled_or_shadow();
        let mut addresses = self.addresses.lock().unwrap_or_else(|e| e.into_inner());
        for at in iter {
            if bump {
                super::metal_pending_offlock_v2::bump_texture_gen(at as usize);
            }
            addresses.insert(at);
        }
        self.pending.store(true, Ordering::Release);
    }

    pub fn pending(&self) -> bool { self.pending.load(Ordering::Acquire) }

    pub fn take(&self) -> HashSet<u64> {
        if !self.pending() { return HashSet::new(); }
        let mut addresses = self.addresses.lock().unwrap_or_else(|e| e.into_inner());
        self.pending.store(false, Ordering::Release);
        std::mem::take(&mut *addresses)
    }
}

/// Old texture view IDs and alias addresses left behind by late cross-format
/// `PixelFormatView` upgrades (`VICTORY_METAL_LOSSLESS_TEX=2`), drained before
/// submission encoders so `HeapViews.texture_cells` / `encoded` rewrite every
/// live heap descriptor slot pointing to the replaced texture.
struct PendingUpgradeEvictions {
    pending: AtomicBool,
    eviction: Mutex<Option<RemapEviction>>,
}

impl PendingUpgradeEvictions {
    const fn new() -> Self {
        Self { pending: AtomicBool::new(false), eviction: Mutex::new(None) }
    }

    fn push(&self, ids: HashSet<u64>, alias: Option<usize>) {
        if ids.is_empty() && alias.is_none() {
            return;
        }
        let mut guard = self.eviction.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_or_insert_with(RemapEviction::default);
        entry.ids.extend(ids);
        entry.ids.remove(&0);
        if let Some(addr) = alias {
            entry.addresses.insert(addr as u64);
        }
        self.pending.store(true, Ordering::Release);
    }

    fn take(&self) -> RemapEviction {
        if !self.pending.load(Ordering::Acquire) {
            return RemapEviction::default();
        }
        let mut guard = self.eviction.lock().unwrap_or_else(|e| e.into_inner());
        self.pending.store(false, Ordering::Release);
        guard.take().unwrap_or_default()
    }
}

static PENDING_UPGRADE_EVICTIONS: PendingUpgradeEvictions = PendingUpgradeEvictions::new();

#[derive(Default)]
pub(super) struct TextureWrites {
    ranges: super::metal_retire::IntervalIndex,
    textures: HashMap<u64, std::sync::Weak<MetalTexture>>,
}

impl TextureWrites {
    fn register(&mut self, t: &Arc<MetalTexture>) {
        let id = Arc::as_ptr(t) as u64;
        self.ranges.insert(t.memory as u64, t.memory as u64 + t.watched_size, id);
        self.textures.insert(id, Arc::downgrade(t));
    }

    fn overlapping(&self, at: u64, end: u64) -> Vec<Arc<MetalTexture>> {
        let mut ids = HashSet::new();
        self.ranges.overlapping(at, end, &mut ids);
        ids.into_iter().filter_map(|id| self.textures.get(&id)?.upgrade()).collect()
    }
}

enum TextureStorage {
    Standalone(Texture),
    Heap { texture: Texture, heap_ref: HeapRef },
}

impl TextureStorage {
    fn residency_allocation(&self) -> Option<victory_metal::ResidencyAllocation> {
        match self {
            Self::Standalone(texture) => texture.residency_allocation(),
            Self::Heap { .. } => None,
        }
    }

    fn into_parts(self) -> (Texture, Option<HeapRef>) {
        match self {
            Self::Standalone(texture) => (texture, None),
            Self::Heap { texture, heap_ref } => (texture, Some(heap_ref)),
        }
    }
}

/// Initialized tail subresources to copy from an old trimmed texture into its
/// replacement on the GPU during the next upload batch.
pub(super) struct RegrowCopy {
    pub(super) old: Arc<MetalTexture>,
    pub(super) copies: Vec<(u32, u32)>,
}

/// A view regrow's replacement, not yet in the cache.
///
/// Descriptor heap cells are written in place, and the GPU reads them when
/// it runs a command buffer, not when it was committed. The regrow copy
/// travels in an upload command buffer committed after the submissions
/// already in flight; had the slots naming the old texture been encoded
/// again at once, those submissions would sample the replacement before the
/// copy filled it. So the old texture stays cached and bound, and only the
/// view that needs the finer levels gets the replacement (its submission is
/// committed after the copy). Once the copy has completed, the replacement
/// goes in the cache at a boundary and the old slots are encoded again
/// (`MetalBackend::promote_filled_regrows`).
pub(super) struct PendingRegrow {
    next: Arc<MetalTexture>,
    /// Earlier replacements this one superseded before they went in the
    /// cache: the slots naming them move to the cache's texture too.
    superseded: Vec<Arc<MetalTexture>>,
    /// Recording frame of the first regrow this one superseded, or its own.
    frame: u64,
    /// Remap sequence the cached texture was indexed with.
    seq: u64,
}

/// A regrow whose replacement went in the cache at once (a non-view
/// regrow: copy, target, resolve, clear; or a view that could not be
/// deferred) while its regrow copy is still to complete.
///
/// The op that asked writes or reads the replacement, and later
/// submissions must sample it through the slots naming the old texture.
/// But those slots are written in place, and submissions committed before
/// the copy read them when they run: encoded again now, they would sample
/// the replacement unfilled. So they keep naming the old texture until a
/// submit boundary where none committed before the copy is still in flight
/// (`MetalBackend::wait_held_regrows`), then encoded again
/// (`MetalBackend::release_held_regrows`). Until then, slots made again
/// whose levels the old texture holds keep naming it
/// (`MetalTexture::held_source`), so neither a cleared record cache nor a
/// provisional slot shows the replacement early.
///
/// While held, those views show the old texture: streaming and CPU
/// updates go to the replacement only, so an updated texture lags by the
/// one or two boundaries it is held.
pub(super) struct HeldRegrow {
    /// The cache key: slots made again name what the cache holds now.
    key: usize,
    next: Arc<MetalTexture>,
    /// What it replaced: the old texture, and any pending view replacement
    /// of it. Alive while slots name them.
    gone: Vec<Arc<MetalTexture>>,
    /// The color target address whose sampled views are made again.
    target: Option<u64>,
    view: bool,
    /// Made by the slot writes of the submit boundary running now
    /// ([`BoundarySlotWrites`]), not by a record thread: that boundary's
    /// submission runs its op.
    boundary: bool,
}

impl HeldRegrow {
    fn new(key: usize, next: Arc<MetalTexture>, gone: Vec<Arc<MetalTexture>>, target: Option<u64>, view: bool) -> Self {
        HELD_REGROWS.fetch_add(1, Ordering::AcqRel);
        Self { key, next, gone, target, view, boundary: BOUNDARY_SLOT_WRITES.get() }
    }
}

impl Drop for HeldRegrow {
    /// Released (or dropped on an unwind): views are made of the
    /// replacement again.
    fn drop(&mut self) {
        self.next.held_from.lock().unwrap_or_else(|e| e.into_inner()).clear();
        HELD_REGROWS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Held regrows alive, wherever they are (`MetalBackend::regrow_held`, or
/// taken by a boundary that has not released or handed them back yet):
/// while any are, the record cache is not cleared (`HeapViews::insert`).
/// Its records keep naming the old textures.
pub(super) static HELD_REGROWS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static BOUNDARY_SLOT_WRITES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// On the submit thread, while a boundary holding the descriptor heaps
/// writes its slots: held regrows made meanwhile are that boundary's own
/// ([`HeldRegrow::boundary`]). Record threads never set it.
pub(super) struct BoundarySlotWrites(());

impl BoundarySlotWrites {
    pub(super) fn begin() -> Self {
        BOUNDARY_SLOT_WRITES.set(true);
        Self(())
    }
}

impl Drop for BoundarySlotWrites {
    fn drop(&mut self) {
        BOUNDARY_SLOT_WRITES.set(false);
    }
}

/// How a texture copy reaches matching Metal formats
/// ([`MetalBackend::copy_cast`], [`format_view::CopyCastPlan`]).
#[derive(Clone)]
pub(crate) enum CopyCast {
    /// The textures as they are: their formats match.
    Direct,
    /// (source, destination) format views copied in place of the textures.
    View(Box<[Option<Texture>; 2]>),
    /// Neither side takes a view: texture to `staging`, then `staging` to
    /// texture, in one blit encoder (its commands run in order). Raw bits.
    ViaBuffer { staging: Buffer, bytes_per_row: u32, bytes_per_image: u32 },
}

impl CopyCast {
    /// Encodes the copy of `size` texels from `src` to `dst` into `blit`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode<'a>(
        &'a self,
        blit: &mut victory_metal::blit::BatchBlit<'_, '_, 'a>,
        (src, src_slice, src_mip, src_origin): (&'a Texture, u32, u32, [u64; 3]),
        size: [u64; 3],
        (dst, dst_slice, dst_mip, dst_origin): (&'a Texture, u32, u32, [u64; 3]),
    ) {
        match self {
            Self::ViaBuffer { staging, bytes_per_row, bytes_per_image } => {
                blit.copy_from_texture_to_buffer(src, src_slice, src_mip, src_origin, size, staging, 0, *bytes_per_row, *bytes_per_image);
                blit.copy_from_buffer_to_texture(staging, 0, *bytes_per_row, *bytes_per_image, size, dst, dst_slice, dst_mip, dst_origin);
            }
            Self::View(views) => {
                let [sv, dv] = &**views;
                blit.copy_from_texture_to_texture(sv.as_ref().unwrap_or(src), src_slice, src_mip, src_origin, size, dv.as_ref().unwrap_or(dst), dst_slice, dst_mip, dst_origin);
            }
            Self::Direct => blit.copy_from_texture_to_texture(src, src_slice, src_mip, src_origin, size, dst, dst_slice, dst_mip, dst_origin),
        }
    }
}

/// (bytes per row, bytes per image, length) of a staging buffer holding
/// `size` texels of `texel` bytes, rows packed; `None` on overflow or an empty copy.
/// Metal requires `bytes_per_image == 0` for non-3D copies (`size[2] == 1`).
fn cast_staging_layout(size: [u64; 3], texel: u64) -> Option<(u32, u32, u64)> {
    if size.contains(&0) {
        return None;
    }
    let row = size[0].checked_mul(texel)?;
    let image = row.checked_mul(size[1])?;
    let bytes_per_image = if size[2] > 1 { u32::try_from(image).ok()? } else { 0 };
    Some((u32::try_from(row).ok()?, bytes_per_image, image.checked_mul(size[2])?))
}

pub(crate) struct MetalTexture {
    pub(super) resource_key: usize,
    pub(super) clear_fold_range: Option<(usize, usize)>,
    guest_byte_range: Option<(u64, u64)>,
    alias_address: Option<usize>,
    pub(crate) texture: Texture,
    /// Unique per wrapper, never 0: keys the resolve views kept of
    /// `texture` (`VICTORY_METAL_RESOLVE_VIEW_CACHE`), so a recycled
    /// allocation never finds a view of its previous owner.
    pub(super) resolve_generation: u64,
    heap_ref: Option<HeapRef>,
    pub(crate) pixel: WMTPixelFormat,
    /// The title's description, in the format the texture is made in
    /// (R8G8B8A8 for a B5G5R5A1 one with unordered access:
    /// [`Self::packed_stand_in`]).
    pub(crate) desc: ResourceDesc,
    /// Made R8G8B8A8_UNORM for the title's B5G5R5A1
    /// ([`super::metal_picture::packed_stand_in`]).
    pub(crate) packed_stand_in: bool,
    /// Made with `PixelFormatView`: views in other formats than `pixel`
    /// and its sRGB twin ([`Self::view_allowed`]).
    format_views: bool,
    type_: WMTTextureType,
    gpu_id: OnceLock<u64>,
    /// Guest mip levels and array slices of the texture.
    pub(crate) mips: u32,
    /// First guest mip allocated in `texture` (`0` for full chain; `> 0` when
    /// trimmed).
    pub(crate) alloc_first_mip: u32,
    pub(crate) slices: u32,
    /// Console memory address for title-filled textures (0 if GPU-written).
    pub(crate) memory: usize,
    /// Total tiled console byte size for `memory` (0 if not addressable/title-filled).
    pub(crate) tiled_size: u64,
    /// Byte span registered in `TextureWrites` and `remap_range` (`mip_bytes[k]`
    /// when trimmed, `tiled_size` otherwise).
    watched_size: u64,
    /// Guest byte lengths for each requested mip suffix.
    mip_bytes: Box<[u64]>,
    /// Pending GPU tail copy from a trimmed predecessor after regrow.
    regrow_src: Mutex<Option<RegrowCopy>>,
    /// The finer replacement a view regrow made of this cached texture,
    /// until its regrow copy has completed on the GPU ([`PendingRegrow`]).
    regrow_next: Mutex<Option<PendingRegrow>>,
    /// On such a replacement: `trim::REGROW_UNFILLED` until its regrow copy
    /// completed, `trim::REGROW_FILLED` after, 0 once published or never deferred.
    regrow_state: AtomicU8,
    /// The last native submission committed before its regrow copy, or
    /// `u64::MAX` while the copy is not committed ([`Self::fill_wait`]).
    regrow_after: AtomicU64,
    /// Made by a held regrow ([`HeldRegrow`]): it went in the cache before
    /// its regrow copy completed.
    held_regrow: bool,
    /// What a held regrow replaced, coarsest first, until its slots are
    /// released: the cached texture, then the pending view replacement it
    /// discarded, if any. Views whose levels one holds are made of the
    /// coarsest such ([`MetalTexture::held_sources`]).
    held_from: Mutex<Vec<Arc<MetalTexture>>>,
    pub(super) writeback: Option<super::metal_writeback::Target>,
    /// Counts every critical section that took it mutably (odd while one
    /// is open), for the lock-free recheck of provisional slots
    /// ([`ProvisionalToken::unchanged_since_observed`]).
    content: ChangeCounted<TextureState>,
    /// Woken by every change of what [`unchanged_since`] reads: `content`,
    /// `dirty`, `requested_mip`, `fully_uploaded`, `evicted`, `remap_kept`
    /// (`alloc_first_mip` is fixed), and by the drop
    /// (`VICTORY_METAL_PROVISIONAL_INDEX`, [`ProvisionalToken::park_key`]).
    provisional_wake: Arc<TextureWake>,
    writes: Arc<Mutex<TextureWrites>>,
    changed_addresses: Arc<ChangedTextureAddresses>,
    dirty: WatchedBool,
    /// Finest mip requested. Smaller mips are
    /// stored first in guest memory and can arrive before the full texture.
    requested_mip: WatchedU32,
    /// Set after a full-chain upload has been queued, cleared on failure.
    fully_uploaded: WatchedBool,
    /// A sampled view of it was given out showing fewer levels than it
    /// names ([`uploaded_levels`](super::metal_texture_view::uploaded_levels)); cleared by the upload of finer levels, which
    /// has the slots made again.
    provisional: AtomicBool,
    // Prior first unreadable byte; only a negative VM probe (fresh, or with
    // VICTORY_METAL_HOLE_EPOCH one at an unchanged mapping epoch) can veto an upload.
    last_mip_hole: AtomicU64,
    /// `VICTORY_METAL_HOLE_EPOCH`: the mapping epoch at which a query last
    /// confirmed the hole at `last_mip_hole` (forgotten when that moves).
    hole_epoch: super::metal_hole_epoch::HoleEpoch,
    /// The finest level a staging left unreadable ([`MipHole`]): its
    /// provisional slots are never parked (`VICTORY_METAL_PROVISIONAL_INDEX`)
    /// until a staging that covers it and the request reads them all.
    mip_hole: MipHole,
    refresh_eligible: bool,
    linear: bool,
    // The decoder can write these planes after their first upload, without changing the SRVs.
    refresh_on_sample: bool,
    sampled_refresh_frame: AtomicU64,
    /// The last staging found its bytes changed: a snapshot is hashed once,
    /// as copied (`VICTORY_METAL_TEX_STAGE_SKIP_DEAD_HASH`).
    stage_changed: AtomicBool,
    refresh_tracked: AtomicBool,
    /// Its handle in the title texture refresh queues (0: not queued), for
    /// the prune (`metal_refresh_prune::note_evicted`).
    refresh_handle: AtomicU64,
    keep_refreshing: AtomicBool,
    /// Mapping epoch of the last successful readability check.
    refresh_mapped_epoch: AtomicU64,
    /// Consecutive checks without an upload (backs off static or unmapped textures).
    pub(crate) unchanged: AtomicU32,
    /// A remap of its memory took it out of the cache: what still holds it
    /// (the refresh queues, an upload under way) lets go of it.
    pub(super) evicted: WatchedBool,
    /// A remap left it in the cache (`VICTORY_METAL_REMAP_KEEP=1`): its next
    /// staging checks its subresources first ([`MetalBackend::check_kept`]).
    remap_kept: WatchedBool,
    /// Its check left subresources to upload: the next staging fills them
    /// as a first fill does (GPU or deferred detile), not as a title write.
    remap_refill: AtomicBool,
    /// Let go of by the refresh queues' prune (`metal_refresh_prune`): the
    /// heap it empties, if it is the last to leave one, is counted there.
    pruned: AtomicBool,
    depth_uavs: Mutex<[Option<DepthUavPlane>; 2]>,
    /// Some depth plane may need a copy ([`super::metal_depth_sync::any_dirty`]),
    /// written under `depth_uavs`'s lock at every change of a plane's state
    /// (`VICTORY_METAL_DEPTH_TEXTURE_FLAG`).
    depth_dirty: AtomicBool,
    /// Some depth plane may need a copy to the native side
    /// ([`super::metal_depth_sync::any_native_dirty`]), written under
    /// `depth_uavs`'s lock at every change of a plane's state while
    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG` is kept; clear otherwise.
    depth_native_dirty: AtomicBool,
    /// Some depth plane may need a copy to the shadow side
    /// ([`super::metal_depth_sync::any_shadow_dirty`]), written under
    /// `depth_uavs`'s lock at every change of a plane's state while
    /// `VICTORY_METAL_DEPTH_DIR_FLAGS` is kept; clear otherwise.
    depth_shadow_dirty: AtomicBool,
    // Dropped after the texture and depth planes, so retirement cannot
    // reclaim a heap slot before this owner has released its references.
    retirement: Option<TextureRetirement>,
    reuse_key: Option<TextureReuseKey>,
    /// Placed in title memory (`resource::texture_cpu_access`): its heap
    /// slots are found again by address, so a remap there evicts it
    /// (`remap_range`). Not implied by `reuse_key`, which a shape-keyed
    /// committed texture has too.
    placed: bool,
    /// Last texture cache lookup, for idle eviction (`metal_tex_evict`).
    pub(super) usage: super::metal_tex_evict::Usage,
    /// Its class for the texture class census (`metal_texture_classes`).
    class_bits: u16,
    /// Uploads published ([`TextureUpload::publish`]): more than one means
    /// the title's bytes changed after the first.
    uploads: AtomicU32,
    /// The finest level with content at the last class census walk
    /// (`u32::MAX`: not walked yet), for the levels gained since.
    census_first: AtomicU32,
    pub(super) observation_id: super::metal_tex_observation::Identity,
    pub(super) observation_watch: AtomicBool,
    /// Its view in the sRGB twin of `pixel`, once a render target view
    /// named that format ([`MetalBackend::rtv_format_view`]); `None` if it
    /// could not be made. The view itself is kept in the view cache and
    /// released with the allocation.
    rtv_twin: OnceLock<Option<sys::obj_handle_t>>,
    /// Lifetime view-class bitflags recorded for sampled colour RTs
    /// (`format_view::RT_VIEW_*`).
    rt_view_flags: AtomicU8,
}

/// The shape key's Metal descriptor (`VICTORY_METAL_TEX_SHAPE_REUSE` on).
fn metal_shape(desc: &TextureDescriptor) -> super::metal_retire::MetalShape {
    super::metal_retire::MetalShape {
        pixel: desc.pixel_format.0,
        type_: desc.type_.0,
        width: desc.width,
        height: desc.height,
        depth: desc.depth,
        array_length: desc.array_length,
        mips: desc.mipmap_level_count,
        samples: desc.sample_count,
        usage: desc.usage.0,
        options: desc.options.0,
    }
}

struct TextureRetirement {
    allocations: Vec<Texture>,
    id: u64,
    bytes: u64,
    heap_ref: Option<HeapRef>,
    key: Option<TextureReuseKey>,
    pruned: bool,
}

impl Drop for TextureRetirement {
    fn drop(&mut self) {
        super::metal_retire::retire_texture(
            std::mem::take(&mut self.allocations), self.id, self.bytes, self.heap_ref.take(), self.key, self.pruned,
        );
    }
}

impl Drop for MetalTexture {
    /// The last hold went (the title released the texture, and nothing
    /// recorded or in flight holds it): its allocations are retired, and
    /// released once no submission can name them (`metal_retire`).
    fn drop(&mut self) {
        if self.memory != 0 {
            let id = self as *const Self as u64;
            let mut writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
            writes.ranges.remove(self.memory as u64, self.memory as u64 + self.watched_size, id);
            writes.textures.remove(&id);
        }
        // Before the allocation is retired: no kept resolve view holds it.
        victory_metal::clear_resolve::forget_resolve_views(self.texture.handle());
        let mut allocations = vec![self.texture.clone()];
        let planes = self.depth_uavs.get_mut().unwrap_or_else(|e| e.into_inner());
        allocations.extend(planes.iter().flatten().map(|plane| plane.texture.clone()));
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::DepthUavPlanesDropped, allocations.len() as u64 - 1);
        let bytes = self.approx_bytes();
        LIVE_TEXTURE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        if !self.format_views {
            format_view::record_dropped_eligible(bytes);
        }
        if *self.depth_dirty.get_mut() && super::metal_depth_sync::dirty_textures::tracking() {
            super::metal_depth_sync::dirty_textures::note(self.texture.handle(), true, false);
        }
        if *self.depth_native_dirty.get_mut() && super::metal_depth_sync::native_textures::tracking() {
            super::metal_depth_sync::native_textures::note(self.texture.handle(), true, false);
        }
        self.retirement = Some(TextureRetirement {
            allocations,
            id: self.gpu_id.get().copied().unwrap_or(0),
            bytes,
            heap_ref: self.heap_ref.take(),
            key: self.reuse_key,
            pruned: *self.pruned.get_mut(),
        });
    }
}

fn next_resolve_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Bytes of the textures made and not dropped yet, about
/// ([`MetalTexture::approx_bytes`]); for the allocation totals line.
static LIVE_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn live_texture_bytes() -> u64 {
    LIVE_TEXTURE_BYTES.load(Ordering::Relaxed)
}

#[derive(Clone, Copy)]
struct TextureContent {
    hash: u64,
    first_mip: u32,
    version: u64,
}

struct TextureState {
    published: TextureContent,
    validity: Validity,
    /// The hash of what each subresource holds, recorded by uploads while
    /// `VICTORY_METAL_REMAP_KEEP` is on or `shadow` (empty otherwise).
    bands: super::metal_remap_keep::Bands,
}

/// What a GPU copy of a texture holds: `before` read before the copy was
/// committed, `now` after it ran. It shows no level finer than `before`
/// did (an upload published since may run after the copy), and nothing
/// [`Validity::copied_since`] leaves dirty or uninitialized.
fn copied_content(before: (TextureContent, Validity), now: &TextureState) -> (TextureContent, Validity) {
    let (mut published, validity) = before;
    if now.published.first_mip > published.first_mip {
        // An upload `before` showed failed since.
        published.first_mip = now.published.first_mip;
        published.hash = 0;
    }
    (published, validity.copied_since(&now.validity))
}

impl MetalTexture {
    pub(crate) fn metal_mips(&self) -> u32 {
        self.mips - self.alloc_first_mip
    }

    pub(super) fn alias_address(&self) -> Option<usize> {
        self.alias_address
    }

    pub(super) fn byte_range(&self) -> Option<(u64, u64)> {
        if let Some((start, end)) = self.guest_byte_range
            && end > start
        {
            return Some((start, end));
        }
        if let Some((start, end)) = self.clear_fold_range
            && end > start
        {
            return Some((start as u64, end as u64));
        }
        if self.memory != 0 && self.tiled_size != 0 {
            let start = self.memory as u64;
            return start.checked_add(self.tiled_size).map(|end| (start, end));
        }
        None
    }

    pub(crate) fn texture_type(&self) -> WMTTextureType {
        self.type_
    }

    /// The format a colour view naming none reads this texture in: its own,
    /// but `R32Float` for R32_TYPELESS UAV storage, which is `R32Uint`
    /// ([`format_view::default_view_pixel`]).
    pub(crate) fn default_view_pixel(&self) -> WMTPixelFormat {
        WMTPixelFormat(format_view::default_view_pixel(crate::resource::pc_format(self.desc.format) as i32, self.pixel.0))
    }

    /// Whether a copy may read `(guest_mip, slice)` ([`Validity::copy_readable`]):
    /// not while it holds a kept remap's previous pixels, unchecked
    /// (`VICTORY_METAL_REMAP_KEEP`), or old pixels its check withdrew (the
    /// title mapping was unreadable) and no upload replaced. The copy is
    /// left out, as one from a level that is not allocated.
    pub(crate) fn copy_source_ready(&self, guest_mip: u32, slice: u32) -> bool {
        if self.memory == 0 {
            return true;
        }
        let content = self.content.lock().unwrap_or_else(|e| e.into_inner());
        content.validity.copy_readable(guest_mip, slice)
    }

    pub(crate) fn metal_mip(&self, guest_mip: u32) -> Option<u32> {
        trim::guest_to_metal_mip(guest_mip, self.alloc_first_mip, self.mips)
    }

    fn take_regrow_src(&self) -> Option<RegrowCopy> {
        self.regrow_src.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    fn restore_regrow_src(&self, copy: RegrowCopy) {
        let mut slot = self.regrow_src.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(copy);
            // Its next queuing copies it: the lock-free recheck must not skip that.
            self.content.note_change();
        }
    }

    fn has_regrow_src(&self) -> bool {
        self.regrow_src.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// The pending replacement of this cached texture ([`PendingRegrow`]).
    fn pending_next(&self) -> Option<Arc<MetalTexture>> {
        self.regrow_next.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| Arc::clone(&p.next))
    }

    /// A replacement not in the cache yet whose regrow copy has not completed.
    fn regrow_unfilled(&self) -> bool {
        self.regrow_state.load(Ordering::Acquire) == trim::REGROW_UNFILLED
    }

    /// The submission to wait for before slots may name this replacement
    /// while its regrow copy has not completed: the last one committed
    /// before the copy (every one in flight, if the copy is not committed
    /// yet). Those committed after the copy run after it. `None`: nothing
    /// to wait for.
    fn fill_wait(&self) -> Option<u64> {
        use super::metal_render::{completed_submission, latest_submission};
        if !self.regrow_unfilled() {
            return None;
        }
        let serial = match self.regrow_after.load(Ordering::Acquire) {
            u64::MAX => latest_submission(),
            after => after,
        };
        (completed_submission() < serial).then_some(serial)
    }

    /// The cached texture a held regrow replaced, if its slots are still held.
    fn held_source(&self) -> Option<Arc<MetalTexture>> {
        self.held_from.lock().unwrap_or_else(|e| e.into_inner()).first().cloned()
    }

    /// What a held regrow replaced, coarsest first, if its slots are still
    /// held: the cached texture, then the pending view replacement it
    /// discarded. Submissions committed before the regrow copy read those
    /// through slots made earlier: a view one of them holds is made of it.
    fn held_sources(&self) -> Vec<Arc<MetalTexture>> {
        self.held_from.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Its regrow copy committed after native submission `serial`.
    fn note_regrow_committed(&self, serial: u64) {
        self.regrow_after.store(serial, Ordering::Release);
    }

    /// Its regrow copy completed (or failed and its levels were marked so).
    fn regrow_settled(&self) {
        let _ = self.regrow_state.compare_exchange(
            trim::REGROW_UNFILLED, trim::REGROW_FILLED, Ordering::AcqRel, Ordering::Acquire,
        );
    }

    /// Lets go of a replacement that will never be published: its pending
    /// copy (which holds its source) goes, and nothing uploads to it again.
    fn abandon_regrow(&self) {
        self.regrow_state.store(0, Ordering::Release);
        self.evicted.store(true, Ordering::Release);
        self.regrow_src.lock().unwrap_or_else(|e| e.into_inner()).take();
        super::metal_refresh_prune::note_evicted(self.refresh_handle.load(Ordering::Acquire));
    }

    fn approx_bytes(&self) -> u64 {
        let d = &self.desc;
        let (width, height, mips) =
            trim::allocated_extent(d.width, u64::from(d.height), self.mips, self.alloc_first_mip);
        super::metal_retire::approx_bytes(
            width,
            height,
            u64::from(d.depth_or_array_size),
            mips,
            d.sample_count,
            crate::resource::element(d.format),
        )
    }

    pub(super) fn guest_address(&self) -> usize {
        self.alias_address.unwrap_or(0)
    }

    /// Whether a color pass that binds `handle` binds this texture: the
    /// texture itself, or its render target twin view.
    pub(super) fn is_attachment(&self, handle: sys::obj_handle_t) -> bool {
        self.texture.handle() == handle || self.rtv_twin.get().copied().flatten() == Some(handle)
    }

    pub(super) fn bound_base_id(&self) -> Option<u64> {
        self.gpu_id.get().copied().filter(|&id| id != 0)
    }

    pub(super) fn extent(&self, mip: u32) -> [u64; 3] {
        let depth = if self.desc.dimension == TEXTURE_3D { u64::from(self.desc.depth_or_array_size) } else { 1 };
        [self.desc.width, u64::from(self.desc.height), depth].map(|n| n.checked_shr(mip).unwrap_or(0).max(1))
    }

    fn invalidate_bindings(&self) {
        super::metal_retire::texture_changed(self.resource_key);
        if let Some(alias) = self.alias_address {
            super::metal_retire::texture_changed(alias);
            self.changed_addresses.insert(alias as u64);
        }
    }

    fn touch_usage(&self) {
        self.usage.touch();
        if self.observation_watch.load(Ordering::Relaxed)
            && self.observation_watch.swap(false, Ordering::AcqRel)
        {
            super::metal_tex_observation::lookup(self.observation_id, false);
        }
    }

    pub(crate) fn cached_binding(&self) -> bool {
        if self.evicted.load(Ordering::Acquire)
            || self.alloc_first_mip != 0
            || (self.memory != 0 && !self.fully_uploaded.load(Ordering::Acquire))
        {
            return false;
        }
        self.touch_usage();
        true
    }

    pub(super) fn is_sampled_color_rt(&self) -> bool {
        format_view::is_sampled_color_rt(self.desc.flags)
    }

    pub(super) fn note_rt_view(&self, view_pixel: WMTPixelFormat, swizzle: [u8; 4]) {
        if !self.is_sampled_color_rt() {
            return;
        }
        let bits = format_view::classify_rt_view(self.pixel.0, view_pixel.0, swizzle);
        if (self.rt_view_flags.load(Ordering::Relaxed) & bits) != bits {
            let added = bits & !self.rt_view_flags.fetch_or(bits, Ordering::Relaxed);
            if added != 0 {
                format_view::record_rt_view_bits(added, !self.format_views);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn has_format_views(&self) -> bool {
        self.format_views
    }

    #[cfg(test)]
    pub(super) fn rt_view_flags(&self) -> u8 {
        self.rt_view_flags.load(Ordering::Relaxed)
    }

    /// Conservative (`0`/`1`/unset) view allowance check, identical to f11749aa.
    fn view_allowed_conservative(&self, format: WMTPixelFormat, site: &'static str) -> bool {
        if format_view::view_allowed(self.format_views, self.pixel.0, format.0, IDENTITY_SWIZZLE) {
            return true;
        }
        if format_view::learn(made_as(&self.desc, self.pixel)) {
            tracing::warn!(
                site,
                format = self.desc.format,
                flags = self.desc.flags,
                pixel = self.pixel.0,
                view = format.0,
                width = self.desc.width,
                height = self.desc.height,
                "Metal texture without PixelFormatView: view keeps its own format; textures made like it get the usage from now on (VICTORY_METAL_LOSSLESS_TEX=0 sets it on all)"
            );
        }
        false
    }

    /// Whether Metal allows a view of this texture in `format`. Under
    /// `VICTORY_METAL_LOSSLESS_TEX=2`, a refused format learns the kind and
    /// immediately upgrades the cached texture with `PixelFormatView` so
    /// subsequent lookups and live heap slots use the upgraded backing.
    pub(crate) fn view_allowed(&self, format: WMTPixelFormat, site: &'static str) -> bool {
        self.note_rt_view(format, IDENTITY_SWIZZLE);
        let mode = format_view::lossless_mode();
        match format_view::view_plan(mode, self.format_views, self.pixel.0, format.0, IDENTITY_SWIZZLE) {
            format_view::ViewPlan::Direct => true,
            format_view::ViewPlan::Recreate => {
                format_view::learn(made_as(&self.desc, self.pixel));
                if let Some(backend) = super::metal::backend() {
                    backend.upgrade_texture_by_resource_key(self.resource_key, site, format);
                }
                false
            }
            format_view::ViewPlan::OwnFormat => self.view_allowed_conservative(format, site),
        }
    }

    fn content(&self) -> TextureContent {
        self.content.lock().unwrap_or_else(|e| e.into_inner()).published
    }

    /// Its mip chain against its content, for the mip tail census
    /// (`metal_texture_classes::Tail`); notes the finest level with content
    /// for the next walk.
    fn mip_chain(&self) -> super::metal_texture_classes::Chain {
        let d = &self.desc;
        let element = crate::resource::element(d.format);
        let levels = |from, to| super::metal_texture_classes::level_bytes(
            d.width, u64::from(d.height), u64::from(d.depth_or_array_size), d.sample_count, element, from, to);
        let first = self.content().first_mip.min(self.mips);
        let alloc_first = self.alloc_first_mip.min(self.mips);
        let previous = Some(self.census_first.swap(first, Ordering::Relaxed)).filter(|&p| p < self.mips);
        super::metal_texture_classes::Chain {
            mips: self.mips,
            alloc_first,
            first,
            requested: self.requested_mip.load(Ordering::Relaxed).min(self.mips),
            total: levels(alloc_first, self.mips),
            dead: if first > alloc_first { levels(alloc_first, first) } else { 0 },
            saved: if alloc_first > 0 { levels(0, alloc_first) } else { 0 },
            heap_size: self.heap_ref.as_ref().map_or(0, HeapRef::size),
            previous,
            gained: previous.filter(|&p| first < p).map_or(0, |p| levels(first, p)),
        }
    }

    /// The title memory `[lo, hi)` this texture was filled from, if a remap
    /// there makes it obsolete: title-filled placed textures, whose heap
    /// slots are found again by that address (`AliasSlots`). GPU-written
    /// textures keep their contents in Metal alone and are never evicted.
    fn remap_range(&self) -> Option<(u64, u64)> {
        super::metal_retire::remap_range_of(self.placed, self.memory as u64, self.watched_size)
    }

    #[cfg(test)]
    pub(super) fn staged_hash(&self) -> u64 {
        self.content().hash
    }

    /// What idle eviction decides from (`metal_tex_evict::eligible`);
    /// `holders` is the caller's `Arc::strong_count`.
    pub(super) fn evict_facts(&self, holders: usize) -> super::metal_tex_evict::Facts {
        let d = &self.desc;
        super::metal_tex_evict::Facts {
            flags: d.flags,
            title_filled: self.memory != 0,
            writeback: self.writeback.is_some(),
            cpu_refreshed: self.refresh_tracked.load(Ordering::Acquire) || self.keep_refreshing.load(Ordering::Acquire),
            gpu_written: self.content.lock().unwrap_or_else(|e| e.into_inner()).validity.has_gpu_writes(),
            holders,
            bytes: self.approx_bytes(),
            last_used_ms: self.usage.last_ms(),
        }
    }

    /// The texture's own `gpuResourceID`, 0 if no entry ever asked for it.
    pub(super) fn known_gpu_id(&self) -> u64 {
        self.gpu_id.get().copied().unwrap_or(0)
    }

    /// Whether a remap may leave it in the cache (`metal_remap_keep`): no
    /// regrow under way or held, no GPU-written region, no writeback, not
    /// polled by the CPU refresh. What it holds then is exactly what its
    /// uploads put there.
    fn remap_keepable(&self) -> bool {
        !self.evicted.load(Ordering::Acquire)
            && !self.held_regrow
            && self.regrow_state.load(Ordering::Acquire) == 0
            && self.writeback.is_none()
            && !self.refresh_tracked.load(Ordering::Acquire)
            && !self.keep_refreshing.load(Ordering::Acquire)
            && !self.has_regrow_src()
            && self.pending_next().is_none()
            && self.held_from.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && !self.content.lock().unwrap_or_else(|e| e.into_inner()).validity.has_gpu_writes()
    }

    /// A remap leaves it in the cache: every subresource is written, as a
    /// title write marks it, and each with a known hash waits for its check
    /// at the next staging. Until that check confirms its hash or an upload
    /// replaces it, no view shows it ([`Validity::kept_on_remap`]): it holds
    /// the previous mapping's pixels. Its slots are made again before
    /// anything recorded from now on reads it, and they stage it first.
    fn mark_kept(&self) {
        {
            let mut content = self.content.lock_mut().unwrap_or_else(|e| e.into_inner());
            let TextureState { validity, bands, .. } = &mut *content;
            validity.kept_on_remap(0..self.watched_size, self.alloc_first_mip);
            bands.hold_for_check();
        }
        self.dirty.store(true, Ordering::Release);
        self.fully_uploaded.store(false, Ordering::Release);
        self.unchanged.store(0, Ordering::Relaxed);
        self.remap_kept.store(true, Ordering::Release);
        self.invalidate_bindings();
    }

    /// Its subresources from its first allocated level (`only_dirty`: those
    /// that wait for an upload), each with the hash `known` gives its index
    /// (0: none), and the title bytes it is filled from.
    fn bands_from_first(&self, validity: &Validity, only_dirty: bool, known: impl Fn(usize) -> u64) -> Vec<KeptBand> {
        let mut bands = Vec::new();
        for slice in 0..self.slices {
            for mip in self.alloc_first_mip..self.mips {
                let index = validity.sub_index(mip, slice);
                if index >= validity.subresources() || (only_dirty && !validity.sub_dirty(mip, slice)) {
                    continue;
                }
                bands.push(KeptBand { mip, slice, sum: known(index), range: validity.sub_range(mip, slice) });
            }
        }
        bands
    }

    /// The hash of each band's title bytes now; `None` where they cannot be
    /// read now. The caller holds the title mapping for reading.
    fn hash_bands_now(&self, bands: &[KeptBand]) -> Vec<Option<u64>> {
        let readable = texture_layout(&self.desc)
            .and_then(|l| l.planes.first().map(|p| p.layout.bytes_from(self.alloc_first_mip)))
            .map_or(0, |needed| victory_metal::chunks::committed_extent(self.memory as u64, needed));
        bands.iter().map(|band| {
            let range = band.range.clone().filter(|r| r.start < r.end && r.end <= readable)?;
            // SAFETY: the range lies in committed memory of the texture, mapped for reading.
            let bytes = unsafe {
                std::slice::from_raw_parts((self.memory as *const u8).add(range.start as usize), (range.end - range.start) as usize)
            };
            Some(super::metal_remap_keep::band_hash(bytes))
        }).collect()
    }
}

/// One subresource a remap check looks at ([`MetalTexture::bands_from_first`]).
struct KeptBand {
    mip: u32,
    slice: u32,
    /// The hash of what it holds (0: unknown, never skipped).
    sum: u64,
    range: Option<std::ops::Range<u64>>,
}

impl KeptBand {
    fn bytes(&self) -> u64 {
        self.range.as_ref().map_or(0, |r| r.end - r.start)
    }
}

/// `VICTORY_METAL_REMAP_KEEP=1`: the textures a remap left in the cache
/// until their check, by resource ([`MetalBackend::check_kept`]).
static KEPT: Mutex<super::metal_remap_keep::Parked<std::sync::Weak<MetalTexture>>> =
    Mutex::new(super::metal_remap_keep::Parked::new(super::metal_remap_keep::MAX_BYTES, super::metal_remap_keep::AGE_MS));

fn kept() -> MutexGuard<'static, super::metal_remap_keep::Parked<std::sync::Weak<MetalTexture>>> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

/// `VICTORY_MEM_CENSUS`: the bytes `REMAP_KEEP` keeps waiting for their
/// check; `None` while its lock is held (never waits).
pub(super) fn census_kept_bytes() -> Option<u64> {
    super::metal_mem_census::try_with(&KEPT, |kept| kept.bytes())
}

/// At each 3D present: the bytes kept textures hold while they wait for
/// their check (`shadow`: would hold), in the frame profile.
pub(super) fn remap_keep_presented() {
    if super::metal_remap_keep::records() {
        let bytes = kept().bytes() + super::metal_remap_keep::with_shadow(|s| s.bytes());
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::RemapKeepParkedKib, bytes >> 10);
    }
}

/// `shadow`: what keeping the texture a re-made one replaces would have
/// skipped ([`MetalBackend::shadow_check`]), until the re-made one's first
/// staging is known.
pub(super) struct ShadowCheck {
    /// `(mip, slice, hash)` of each band keeping would have skipped.
    skipped: Vec<(u32, u32, u64)>,
    skipped_bytes: u64,
    bands: usize,
    total_bytes: u64,
    make_us: u64,
}

impl ShadowCheck {
    /// The re-made texture's first staging gave `staged` in `stage`:
    /// each skipped band it uploads must upload the bytes the check read.
    fn finish(self, staged: Option<&TextureUpload>, stage: Duration) {
        use super::metal_frame_profile::{Counter, count};
        let mut mismatch = 0;
        if let Some(upload) = staged {
            for (i, sub) in upload.subresources.iter().enumerate() {
                let fresh = upload.band_sums.get(i).copied().unwrap_or(0);
                let skipped = self.skipped.iter().find(|&&(mip, slice, _)| (mip, slice) == (sub.mip, sub.slice));
                if let Some(&(_, _, sum)) = skipped && fresh != 0 && fresh != sum {
                    mismatch += 1;
                }
            }
        }
        let stage_us = u64::try_from(stage.as_micros()).unwrap_or(u64::MAX);
        let share = if self.total_bytes == 0 { 0 } else {
            u64::try_from(u128::from(stage_us) * u128::from(self.skipped_bytes) / u128::from(self.total_bytes)).unwrap_or(u64::MAX)
        };
        let skipped = self.skipped.len();
        count(Counter::RemapKeepHits, u64::from(skipped != 0));
        count(Counter::RemapKeepWhole, u64::from(skipped != 0 && skipped == self.bands));
        count(Counter::RemapKeepBandsSkipped, skipped as u64);
        count(Counter::RemapKeepSkippedKib, self.skipped_bytes >> 10);
        count(Counter::RemapKeepBandsUploaded, (self.bands - skipped) as u64);
        count(Counter::RemapKeepMismatch, mismatch);
        count(Counter::RemapKeepSavedUs, self.make_us + share);
    }
}

/// The Metal pixel format of a DXGI format (with the Apple GPU's depth
/// formats: no 24-bit depth).
pub(crate) fn pixel_format(dxgi: u32) -> Option<WMTPixelFormat> {
    let p = WMTPixelFormat(map_pixel_format(crate::resource::pc_format(dxgi) as i32)? as u32);
    Some(match p {
        WMTPixelFormat::WMTPixelFormatDepth24Unorm_Stencil8 => WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8,
        WMTPixelFormat::WMTPixelFormatX24_Stencil8 => WMTPixelFormat::WMTPixelFormatX32_Stencil8,
        p => p,
    })
}

fn resource_pixel_format_from(format: u32, flags: u32) -> Option<WMTPixelFormat> {
    if flags & DEPTH != 0 {
        // Typeless depth resources are allocated using their DSV family.
        // Metal requires the underlying texture itself to be depth-renderable.
        match crate::resource::pc_format(format) as i32 {
            dx::R16_TYPELESS | dx::R16_FLOAT | dx::R16_UNORM => {
                return Some(WMTPixelFormat::WMTPixelFormatDepth16Unorm);
            }
            dx::R32_TYPELESS | dx::R32_FLOAT => return Some(WMTPixelFormat::WMTPixelFormatDepth32Float),
            _ => {}
        }
    }
    let pixel = pixel_format(format)?;
    Some(WMTPixelFormat(format_view::storage_pixel(crate::resource::pc_format(format) as i32, flags, pixel.0)))
}

fn resource_pixel_format(d: &ResourceDesc) -> Option<WMTPixelFormat> {
    resource_pixel_format_from(d.format, d.flags)
}

/// Lock-free Metal backing pixel format of a title texture from its immutable
/// DXGI format and flags (matches `make_texture_from_desc`'s `packed_stand_in`
/// + `resource_pixel_format`). Used by command-list target format caching.
pub(crate) fn pixel_format_for_resource(mut format: u32, flags: u32) -> Option<WMTPixelFormat> {
    if let Some(stand_in) = super::metal_picture::packed_stand_in(crate::resource::pc_format(format), flags) {
        format = stand_in;
    }
    resource_pixel_format_from(format, flags)
}

/// The actual Metal view. Descriptor-only metadata such as minimum LOD
/// stays in the entry and does not make a new Metal object. The owning
/// ViewCache already keys these by the actual Metal backing handle.
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct TextureViewKey {
    format: WMTPixelFormat,
    type_: WMTTextureType,
    levels: (u16, u16),
    slices: (u16, u16),
    swizzle: [WMTTextureSwizzle; 4],
}

pub(super) struct ProbeTexture {
    pub(super) backing: Arc<MetalTexture>,
    pub(super) view: Option<victory_metal::Object>,
    pub(super) format: WMTPixelFormat,
    pub(super) type_: WMTTextureType,
    pub(super) levels: (u16, u16),
    pub(super) slices: (u16, u16),
    pub(super) swizzle: [WMTTextureSwizzle; 4],
}

impl ProbeTexture {
    pub(super) fn handle(&self) -> u64 {
        self.view.as_ref().map_or_else(|| self.backing.texture.handle(), victory_metal::Object::handle)
    }

    /// CPU upload version, validity generation and first initialized mip for this view.
    pub(super) fn upload_state(&self) -> Option<(u64, u64, u32)> {
        (self.backing.memory != 0).then(|| {
            let state = self.backing.content.lock().unwrap_or_else(|e| e.into_inner());
            let first = state.validity.filled_from(
                (self.levels.0.into(), self.levels.1.into()),
                (self.slices.0.into(), self.slices.1.into()),
            );
            (state.published.version, state.validity.generation, first)
        })
    }
}

struct UploadMemory(*mut std::ffi::c_void);

// SAFETY: this owns a VirtualAlloc region and VirtualFree is thread-independent.
unsafe impl Send for UploadMemory {}

impl Drop for UploadMemory {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: the staging allocation belongs to the slab. The
        // buffer wrapping it is dropped first.
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
    }
}

struct SubresourceUpload {
    regions: Option<Vec<TexelBox>>,
    slice: u32,
    mip: u32,
    offset: u64,
    row: u64,
    image: u64,
    size: [u64; 3],
}

pub(super) struct TextureUpload {
    texture: Arc<MetalTexture>,
    hash: u64,
    first_mip: u32,
    allocation: Option<UploadAllocation>,
    regrow_copy: Option<RegrowCopy>,
    subresources: Vec<SubresourceUpload>,
    generation: u64,
    sampled_frame: Option<u64>,
    zero_baseline: bool,
    tiled_offset: Option<u64>,
    params: Vec<Option<super::metal_detile::Params>>,
    version: u64,
    /// Subresources the GPU does not detile, still to be detiled from the
    /// staged snapshot of the tiled bytes when the batch is flushed.
    cpu_detile: Option<CpuDetile>,
    /// False once the CPU detile of the batch refused it.
    detiled: bool,
    /// The hash of the title bytes each of `subresources` uploads, 0 if
    /// unknown; empty unless `VICTORY_METAL_REMAP_KEEP` records them.
    band_sums: Vec<u64>,
}

struct CpuDetile {
    layout: victory_formats::texture::Layout,
    /// Where the snapshot starts in the staging allocation (the linear rows
    /// come before it), and its length.
    snapshot: usize,
    len: usize,
}

impl TextureUpload {
    pub(super) fn has_regrow_copy(&self) -> bool {
        self.regrow_copy.is_some()
    }

    /// Its batch committed after native submission `serial` ([`MetalTexture::fill_wait`]).
    pub(super) fn note_committed_after(&self, serial: u64) {
        if self.regrow_copy.is_some() {
            self.texture.note_regrow_committed(serial);
        }
    }

    fn allocation_len(&self) -> u64 {
        self.allocation.as_ref().map_or(0, UploadAllocation::len)
    }

    /// Detiles what [`Self::cpu_detile`] holds into the staging rows; false
    /// if the layout refused a subresource.
    fn detile_on_cpu(&mut self) -> bool {
        let Some(job) = self.cpu_detile.take() else { return true };
        let Some(allocation) = self.allocation.as_mut() else { return false };
        let staging = allocation.bytes_mut();
        let (linear, snapshot) = staging.split_at_mut(job.snapshot);
        let tiled = &snapshot[..job.len];
        self.subresources.iter().enumerate()
            .filter(|(i, _)| !self.params.get(*i).is_some_and(Option::is_some))
            .all(|(_, sub)| {
                let end = (sub.offset + sub.image * sub.size[2]) as usize;
                job.layout.detile(tiled, sub.mip, sub.slice, &mut linear[sub.offset as usize..end], sub.row as usize, sub.image as usize).is_ok()
            })
    }
}

struct UploadSlab {
    buffer: Buffer,
    memory: UploadMemory,
}

// SAFETY: the backing pointer is stable and only exclusive, disjoint slice
// leases access it. The owning allocation outlives all GPU uses.
unsafe impl Sync for UploadSlab {}

pub(super) struct UploadAllocation(SlabSlice<UploadSlab>);

impl UploadAllocation {
    fn buffer(&self) -> &Buffer { &self.0.backing().buffer }
    fn offset(&self) -> u64 { self.0.offset() as u64 }
    fn len(&self) -> u64 { self.0.len() as u64 }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a slice lease cannot be cloned. The pool never overlaps
        // live leases, and the caller owns this lease exclusively.
        unsafe { std::slice::from_raw_parts_mut(
            self.0.backing().memory.0.cast::<u8>().add(self.0.offset()), self.0.len(),
        ) }
    }
}

// Reserve some slabs for the background worker, which can hold its staged
// ranges while the foreground drains its own uploads. Neither pool can pin
// every slab the other needs to make progress.
const REFRESH_SLAB_COUNT: usize = 2;
static UPLOAD_SLABS: Mutex<SlabPool<UploadSlab>> = Mutex::new(SlabPool::new(SLAB_COUNT - REFRESH_SLAB_COUNT));
static REFRESH_SLABS: Mutex<SlabPool<UploadSlab>> = Mutex::new(SlabPool::new(REFRESH_SLAB_COUNT));

/// `VICTORY_MEM_CENSUS`: the upload staging slabs both pools hold (one
/// upload larger than a slab has a buffer of its own, not counted); `None`
/// while either lock is held (never waits).
pub(super) fn census_staging_bytes() -> Option<u64> {
    use super::metal_mem_census::try_with;
    Some(try_with(&UPLOAD_SLABS, SlabPool::held_bytes)? + try_with(&REFRESH_SLABS, SlabPool::held_bytes)?)
}

#[derive(Default)]
pub(crate) struct TitleTextureRefresh {
    /// Handles into `slots`; one whose slot the prune took names nothing
    /// and is skipped at the head (`metal_refresh_prune`).
    tracked_cpu_textures: VecDeque<super::metal_refresh_prune::Handle>,
    idle_cpu_textures: VecDeque<super::metal_refresh_prune::Handle>,
    /// The queues' holds.
    slots: super::metal_refresh_prune::Slots<Arc<MetalTexture>>,
    sampled_cpu_textures: Vec<std::sync::Weak<MetalTexture>>,
    worker: Option<TextureRefreshWorker>,
    peak_us: u64,
}

impl TitleTextureRefresh {
    pub(super) fn new() -> Self {
        Self { worker: TextureRefreshWorker::start(), ..Self::default() }
    }

    fn track(&mut self, texture: &Arc<MetalTexture>) {
        if super::metal_refresh_prune::may_track(texture.evicted.load(Ordering::Acquire))
            && !texture.refresh_tracked.swap(true, Ordering::AcqRel)
        {
            let h = self.slots.insert(texture.clone());
            texture.refresh_handle.store(h, Ordering::Release);
            self.tracked_cpu_textures.push_back(h);
        }
    }

    /// The queue's hold on `t` (handle `h`) goes: it left the queue.
    fn untrack(&mut self, h: super::metal_refresh_prune::Handle, t: &MetalTexture) {
        t.refresh_handle.store(0, Ordering::Release);
        self.slots.take(h);
    }

    pub(super) fn stop(&mut self) {
        self.worker.take();
        let snap = format_view::census_snapshot();
        if snap.rt_sampled_created > 0 || snap.lossless_late_recreated > 0 {
            format_view::log_census_summary(super::metal_render::three_d_frame_count(), "shutdown");
        }
    }
}

struct TextureRefreshJob {
    frame: u64,
    textures: Vec<Arc<MetalTexture>>,
}

struct StagedTextures {
    frame: u64,
    uploads: Vec<TextureUpload>,
    elapsed_us: u64,
}

struct TextureRefreshWorker {
    jobs: Option<mpsc::SyncSender<TextureRefreshJob>>,
    completed: mpsc::Receiver<StagedTextures>,
    thread: Option<JoinHandle<()>>,
    busy: bool,
}

impl TextureRefreshWorker {
    fn start() -> Option<Self> {
        let (jobs, requests) = mpsc::sync_channel(1);
        let (finished, completed) = mpsc::channel();
        let thread = match std::thread::Builder::new().name("Metal texture staging".into()).spawn(move || {
            victory_metal::thread_qos::own_thread_start();
            let mut peak_us = 0;
            for job in requests {
                let Some(backend) = super::metal::backend() else { break };
                let staged = backend.stage_title_textures(job);
                if staged.elapsed_us > peak_us {
                    peak_us = staged.elapsed_us;
                    if crate::queue::live_stats() || cfg!(feature = "diagnostics") {
                        tracing::info!(frame = staged.frame, elapsed_us = peak_us, uploads = staged.uploads.len(),
                            "Metal: background title texture staging peak");
                    }
                }
                if finished.send(staged).is_err() {
                    break;
                }
            }
        }) {
            Ok(thread) => thread,
            Err(error) => {
                tracing::warn!(%error, "Metal: could not start the texture staging worker");
                return None;
            }
        };
        Some(Self { jobs: Some(jobs), completed, thread: Some(thread), busy: false })
    }
}

impl Drop for TextureRefreshWorker {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl TextureUpload {
    /// Whether it fills finer levels than a view of the texture given out
    /// showed ([`MetalTexture::provisional`]): the slots must be made again.
    fn publish(&mut self) -> bool {
        if self.subresources.is_empty() && self.regrow_copy.is_some() {
            // Regrow-only GPU tail copy: Validity and published content were
            // already copied from the trimmed predecessor during regrow.
            return false;
        }
        let mut content = self.texture.content.lock_mut().unwrap_or_else(|e| e.into_inner());
        let TextureState { published, validity, bands } = &mut *content;
        self.version = published.version + 1;
        published.version = self.version;
        self.texture.uploads.fetch_add(1, Ordering::Relaxed);
        let records = super::metal_remap_keep::records();
        if self.generation != validity.generation {
            // A write finished while admission waited for GPU space. This already-queued blit
            // precedes the replacement. Keep the dirty generation and the last valid view.
            // What the blit leaves is not what any hash recorded.
            if records {
                for sub in &self.subresources { bands.forget(validity.sub_index(sub.mip, sub.slice)); }
            }
            self.texture.dirty.store(true, Ordering::Release);
            self.texture.fully_uploaded.store(false, Ordering::Release);
            return true;
        }
        let mut refined = false;
        for (i, sub) in self.subresources.iter().enumerate() {
            refined |= validity.filled_from((sub.mip, 1), (sub.slice, 1)) != sub.mip;
            validity.uploaded(sub.mip, sub.slice, self.version);
            if records {
                let sum = self.band_sums.get(i).copied().filter(|_| !self.zero_baseline).filter(|&s| s != 0);
                bands.uploaded(validity.sub_index(sub.mip, sub.slice), validity.subresources(), sum);
            }
        }
        if !self.zero_baseline {
            published.hash = self.hash;
            published.first_mip = published.first_mip.min(self.first_mip);
        }
        let dirty = validity.dirty_from(self.texture.alloc_first_mip);
        self.texture.dirty.store(dirty, Ordering::Release);
        self.texture.fully_uploaded.store(
            !dirty && self.texture.alloc_first_mip == 0 && published.first_mip == 0 && validity.complete(),
            Ordering::Release,
        );
        self.texture.unchanged.store(0, Ordering::Relaxed);
        if let Some(frame) = self.sampled_frame {
            self.texture.sampled_refresh_frame.store(frame, Ordering::Relaxed);
        }
        refined && self.texture.provisional.swap(false, Ordering::AcqRel)
    }
}

/// Publishes `uploads` ([`TextureUpload::publish`]). A view shown with
/// fewer levels than it names is not kept by the descriptor caches, but its
/// slot's stamp is: when finer levels of its texture are in, `heap_epoch`
/// has every slot looked at again.
fn publish_all(uploads: &mut [TextureUpload], heap_epoch: &AtomicU64) {
    let mut refined = false;
    for upload in uploads {
        if upload.publish() {
            upload.texture.invalidate_bindings();
            refined = true;
        }
    }
    if refined {
        heap_epoch.fetch_add(1, Ordering::Release);
    }
}

pub(super) struct SubmittedTextureUploads {
    uploads: Vec<TextureUpload>,
    refresh: Arc<Mutex<TitleTextureRefresh>>,
    heap_epoch: Arc<AtomicU64>,
}

impl SubmittedTextureUploads {
    pub(super) fn new(
        mut uploads: Vec<TextureUpload>,
        refresh: Arc<Mutex<TitleTextureRefresh>>,
        _recycle: Option<mpsc::Sender<Vec<UploadAllocation>>>,
        heap_epoch: Arc<AtomicU64>,
    ) -> Self {
        publish_all(&mut uploads, &heap_epoch);
        Self { uploads, refresh, heap_epoch }
    }

    pub(super) fn retire(mut self, result: victory_metal::Result<()>) {
        // The regrow copies ran (or failed and their levels are marked so
        // below): their pending replacements may be published.
        let regrown: Vec<_> = self.uploads.iter()
            .filter(|upload| upload.regrow_copy.is_some())
            .map(|upload| Arc::clone(&upload.texture))
            .collect();
        if let Err(error) = result {
            if !super::metal_shutdown::device_lost() {
                tracing::warn!(%error, uploads = self.uploads.len(), "Metal texture upload failed");
            }
            let mut refresh = self.refresh.lock().unwrap_or_else(|e| e.into_inner());
            for mut upload in self.uploads.drain(..) {
                let texture = &upload.texture;
                let mut content = texture.content.lock_mut().unwrap_or_else(|e| e.into_inner());
                let TextureState { published, validity, bands } = &mut *content;
                let mut failed = false;
                for sub in &upload.subresources {
                    if validity.failed(sub.mip, sub.slice, upload.version) {
                        failed = true;
                        bands.forget(validity.sub_index(sub.mip, sub.slice));
                    }
                }
                if let Some(copy) = upload.regrow_copy.take() {
                    for &(slice, mip) in &copy.copies {
                        failed |= validity.regrow_failed(mip, slice, upload.version);
                    }
                }
                if failed {
                    texture.fully_uploaded.store(false, Ordering::Release);
                    texture.dirty.store(true, Ordering::Release);
                    texture.invalidate_bindings();
                    published.hash = 0;
                    published.first_mip = texture.mips;
                    refresh.track(texture);
                }
            }
            // Failed uploads must be eligible for another fill.
            self.heap_epoch.fetch_add(1, Ordering::Release);
        }
        for texture in regrown {
            texture.regrow_settled();
        }
    }
}

#[derive(Default)]
pub(crate) struct UploadTimings {
    pub(crate) total: Duration,
    /// CPU detiling of the batch's textures, and the threads it took.
    pub(crate) detile: Duration,
    pub(crate) detile_threads: usize,
    pub(crate) encode: Duration,
    pub(crate) wait: Duration,
    pub(crate) async_batches: usize,
}

struct PartialRanges {
    spans: crate::fx::Map<(usize, u64), (u64, u64)>,
    verify: bool,
    queries: u64,
    partial: u64,
    repeats: u64,
    checked: u64,
    changed: u64,
    query_time: Duration,
}

/// `VICTORY_METAL_TEX_STAGE_SKIP_DEAD_HASH=1`: stagings skip the hashes no
/// later staging can compare (`metal_texture_upload_budget::stage_hashes`).
fn skip_dead_hash() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_TEX_STAGE_SKIP_DEAD_HASH").is_some_and(|v| v == "1"))
}

/// Microseconds of a staging hash (`TexStageHashUs`), rounded to the nearest.
fn count_hash_us() -> impl Drop {
    struct Timed(Option<Instant>);
    impl Drop for Timed {
        fn drop(&mut self) {
            if let Some(start) = self.0 {
                let us = (start.elapsed().as_nanos() + 500) / 1000;
                super::metal_frame_profile::count(super::metal_frame_profile::Counter::TexStageHashUs, us as u64);
            }
        }
    }
    Timed(crate::clock_diet::start(super::metal_frame_profile::enabled()))
}

/// `confirmed_hole(at)` for the probe at `t.last_mip_hole`, answered from
/// the cache while the range's mapping epoch stays and `at` lies in an
/// xmem host-mapped reservation (`VICTORY_METAL_HOLE_EPOCH`).
fn hole_still_confirmed(t: &MetalTexture, needed: u64, at: u64) -> bool {
    use super::metal_hole_epoch as he;
    let mode = he::mode();
    let (hole, probe) = t.hole_epoch.confirmed(mode, || victory_core::host_pages::find(at as usize).map(he::Table),
        || crate::watch::range_epoch(t.memory, needed as usize), || victory_metal::chunks::confirmed_hole(at));
    if mode != he::Mode::Off { he::note(probe, at); }
    hole
}

// A shorter committed prefix can expose only a subset of these mip levels.
fn no_pending_mips(t: &MetalTexture, layout: &victory_formats::texture::Layout, first: u32, upper: u64) -> bool {
    super::metal_detile::readable_mip(layout, first, upper).is_none_or(|mip| {
        let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
        let poll = t.keep_refreshing.load(Ordering::Acquire) || mip < content.published.first_mip;
        !content.validity.any_upload(mip, t.mips, t.slices, poll)
    })
}

impl PartialRanges {
    fn query(&mut self, t: &MetalTexture, layout: &victory_formats::texture::Layout, first: u32, needed: u64) -> Option<u64> {
        let key = (t.memory, needed);
        let epoch = crate::watch::range_epoch(t.memory, needed as usize);
        let previous = self.spans.get(&key).filter(|(seen, _)| *seen == epoch).map(|(_, bytes)| *bytes);
        // A partial extent can veto an empty upload. Only a fresh VM query can authorize a read.
        if self.verify { self.queries += 1; self.repeats += u64::from(previous.is_some()); }
        let empty = previous.is_some_and(|bytes| no_pending_mips(t, layout, first, bytes));
        let veto = empty && epoch == crate::watch::range_epoch(t.memory, needed as usize);
        if veto && !self.verify { return None; }
        let start = veto.then(Instant::now);
        let readable = victory_metal::chunks::committed_extent(t.memory as u64, needed);
        let elapsed = start.map(|t| t.elapsed());
        let unchanged = epoch == crate::watch::range_epoch(t.memory, needed as usize);
        if let Some(elapsed) = elapsed && unchanged {
            self.checked += 1;
            self.changed += u64::from(Some(readable) != previous);
            self.query_time += elapsed;
        }
        if readable < needed && unchanged {
            if self.verify { self.partial += 1; }
            self.spans.insert(key, (epoch, readable));
        } else {
            self.spans.remove(&key);
        }
        Some(readable)
    }
}

impl Drop for PartialRanges {
    fn drop(&mut self) {
        if self.changed != 0 || (self.queries != 0 && super::metal_render::three_d_frame_count() != 0) {
            tracing::info!(queries = self.queries, partial = self.partial, repeats = self.repeats, checked = self.checked, changed = self.changed, query_us = self.query_time.as_micros() as u64,
                "Metal partial mip extent verification");
        }
    }
}

/// The guard keeps other binders from using a texture before its upload is queued.
pub(crate) struct TextureUploads<'a> {
    partial_ranges: Option<PartialRanges>,
    retry_provisional: bool,
    backend: &'a MetalBackend,
    _guard: MutexGuard<'a, ()>,
    pending: Vec<TextureUpload>,
    bytes: u64,
    timings: UploadTimings,
    /// Dirty textures already staged in this batch.
    staged: HashSet<usize>,
    /// Holed textures staged again in this batch ([`add_stages`]).
    hole_checked: HashSet<usize>,
    /// The last texture entry made showed fewer levels than its view names
    /// ([`Self::take_provisional`]).
    provisional: bool,
    /// What that entry was made from ([`Self::take_provisional_token`]).
    provisional_token: Option<ProvisionalToken>,
}

impl TextureUploads<'_> {
    pub(super) fn add(&mut self, t: &Arc<MetalTexture>, first_mip: u32) {
        self.add_impl(t, first_mip, None, || {});
    }

    pub(super) fn add_sampled(&mut self, t: &Arc<MetalTexture>, frame: u64, before_upload: impl FnOnce()) {
        self.add_impl(t, t.alloc_first_mip, Some(frame), before_upload);
    }

    fn add_impl(&mut self, t: &Arc<MetalTexture>, first_mip: u32, sampled_frame: Option<u64>, before_upload: impl FnOnce()) {
        if t.memory == 0 || t.evicted.load(Ordering::Acquire) { return; }
        if first_mip < t.alloc_first_mip {
            trim::note_missing_hit("add_impl", t.alloc_first_mip, first_mip);
            return;
        }
        if t.remap_kept.load(Ordering::Acquire) {
            self.backend.check_kept(t);
        }
        let mut regrow_copy = t.take_regrow_src();
        let prior = t.requested_mip.fetch_min(first_mip, Ordering::Relaxed);
        let dirty = t.dirty.load(Ordering::Acquire);
        let already_checked = sampled_frame.is_none_or(|frame| t.sampled_refresh_frame.load(Ordering::Relaxed) == frame);
        let key = Arc::as_ptr(t) as usize;
        // A hole (levels left unreadable, e.g. by a busy mapping) is looked
        // at again once per batch, also at a level already asked for: the
        // full check of a slot on it clears it as soon as they read whole.
        let holed = t.mip_hole.holed() && !self.hole_checked.contains(&key);
        if !add_stages(regrow_copy.is_some(), first_mip, prior, dirty, already_checked, self.staged.contains(&key), holed) {
            return;
        }
        if holed { self.hole_checked.insert(key); }
        let first_mip = prior.min(first_mip).max(t.alloc_first_mip);
        let mut finest = t.mips;
        let mut exhausted = false;
        // `VICTORY_METAL_REMAP_KEEP=shadow`: the first staging of a texture
        // made again after a remap is compared with what keeping it would
        // have checked.
        let shadow = (t.uploads.load(Ordering::Relaxed) == 0 && super::metal_remap_keep::shadow_pending())
            .then(|| self.backend.shadow_check(t)).flatten();
        let started = shadow.as_ref().map(|_| Instant::now());
        let mut staged = self.backend.stage_title_texture_now(t, first_mip, sampled_frame, &mut exhausted, self.partial_ranges.as_mut(), self.retry_provisional);
        if exhausted {
            // Make room by committing the staged ranges and waiting for
            // the completion worker to return them to the pool.
            self.flush();
            if super::metal_render::drain_texture_uploads() {
                staged = self.backend.stage_title_texture_now(t, first_mip, sampled_frame, &mut false, self.partial_ranges.as_mut(), self.retry_provisional);
            }
        }
        if let (Some(check), Some(started)) = (shadow, started) {
            check.finish(staged.as_ref(), started.elapsed());
        }
        if let Some(mut upload) = staged {
            before_upload();
            upload.regrow_copy = regrow_copy.take();
            finest = upload.first_mip;
            let bytes = upload.allocation_len();
            if self.bytes + bytes > CAPACITY {
                self.flush();
            }
            self.staged.insert(Arc::as_ptr(t) as usize);
            self.bytes += bytes;
            self.pending.push(upload);
            if self.bytes >= 64 << 20 {
                self.flush();
            }
        } else if let Some(copy) = regrow_copy {
            let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
            finest = content.published.first_mip;
            let upload = TextureUpload {
                texture: Arc::clone(t),
                hash: content.published.hash,
                first_mip: content.published.first_mip,
                allocation: None,
                regrow_copy: Some(copy),
                subresources: Vec::new(),
                generation: content.validity.generation,
                sampled_frame,
                zero_baseline: false,
                tiled_offset: None,
                params: Vec::new(),
                version: content.published.version,
                cpu_detile: None,
                detiled: true,
                band_sums: Vec::new(),
            };
            drop(content);
            before_upload();
            self.staged.insert(Arc::as_ptr(t) as usize);
            self.pending.push(upload);
        }
        if finest > first_mip && sampled_frame.is_none() {
            self.backend.queue_title_texture(t);
        }
    }

    #[cfg(test)]
    pub(super) fn truncate_deferred_snapshot(&mut self) {
        let upload = self.pending.first_mut().expect("staged texture");
        let layout = texture_layout(&upload.texture.desc).unwrap().planes.remove(0).layout;
        upload.params.clear();
        upload.cpu_detile = Some(CpuDetile { layout, snapshot: upload.allocation_len() as usize, len: 0 });
    }

    pub(crate) fn finish(mut self) -> UploadTimings {
        self.flush();
        self.timings
    }

    pub(super) fn retry_provisional(&mut self, on: bool) {
        self.retry_provisional = on;
    }

    /// Whether the texture entry made since the last call shows fewer
    /// levels than its view names ([`uploaded_levels`](super::metal_texture_view::uploaded_levels)): such an entry must not
    /// be cached for its record, so that the slot is made again once its
    /// levels are in.
    pub(crate) fn take_provisional(&mut self) -> bool {
        std::mem::take(&mut self.provisional)
    }

    /// What the provisional entry made since the last call was made from.
    pub(crate) fn take_provisional_token(&mut self) -> Option<ProvisionalToken> {
        self.provisional_token.take()
    }

    /// Whether a provisional slot made from `token` would be made the same
    /// now: its texture alive and not evicted, still waiting for levels as
    /// the view's encoding sees it (after queuing its upload, as making the
    /// slot again does), with the same validity generation and the same
    /// levels filled. False sends the slot to be made again. A pass leaves
    /// the token what [`ProvisionalToken::unchanged_since_observed`] needs.
    pub(crate) fn provisional_unchanged(&mut self, token: &mut ProvisionalToken) -> bool {
        token.observed = UNOBSERVED;
        let Some(t) = token.texture.upgrade() else { return false };
        if t.evicted.load(Ordering::Acquire) { return false; }
        // Read before queuing and reading the levels: a change after it
        // moves the count past it, so the next pass checks in full again.
        // `None` (no atomic read) while VICTORY_METAL_PROVISIONAL_GEN_SKIP is off.
        let before = t.content.changes();
        self.add(&t, token.levels.0);
        let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
        let fully_uploaded = t.fully_uploaded.load(Ordering::Acquire);
        let filled = if fully_uploaded { token.levels.0 } else {
            content.validity.filled_from(token.levels, token.slices)
        };
        let unchanged = content.validity.generation == token.generation && filled == token.filled
            && !token.null_published();
        if token.null_pending.is_none() {
            token.observed = observed_after_check(before, unchanged, fully_uploaded);
        }
        unchanged
    }

    fn flush(&mut self) {
        if let Some(ranges) = &mut self.partial_ranges { ranges.spans.clear(); }
        // The batch ends here even with nothing queued (a busy mapping
        // queues no upload): the next one looks at its holes again.
        self.staged.clear();
        self.hole_checked.clear();
        if self.pending.is_empty() {
            return;
        }
        let _stage = super::metal_frame_profile::nested(super::metal_frame_profile::Stage::Upload);
        let start = Instant::now();
        let mut pending = std::mem::take(&mut self.pending);
        let mut bytes = std::mem::take(&mut self.bytes);
        self.detile(&mut pending, &mut bytes);
        for upload in &mut pending {
            if !upload.texture.evicted.load(Ordering::Acquire)
                && upload.regrow_copy.is_some()
                && !upload.subresources.is_empty()
                && upload.texture.content.lock().unwrap_or_else(|e| e.into_inner()).validity.generation != upload.generation
            {
                // Preserve the GPU tail copy even if new CPU writes superseded staged subresources.
                bytes -= upload.allocation_len();
                upload.allocation = None;
                upload.subresources.clear();
                upload.tiled_offset = None;
                upload.params.clear();
                upload.cpu_detile = None;
                self.failed_before_submit(&upload.texture);
            }
        }
        for stale in pending.extract_if(.., |u| {
            u.texture.evicted.load(Ordering::Acquire)
                || (u.regrow_copy.is_none()
                    && u.texture.content.lock().unwrap_or_else(|e| e.into_inner()).validity.generation != u.generation)
        }) {
            bytes -= stale.allocation_len();
            self.failed_before_submit(&stale.texture);
        }
        if pending.is_empty() {
            self.timings.total += start.elapsed();
            return;
        }
        if !self.submit(&mut pending, bytes) && !super::metal_shutdown::requested() {
            // Keep a failed upload from blocking the rest of the batch.
            let retry_separately = pending.len() > 1;
            for upload in pending {
                let texture = Arc::clone(&upload.texture);
                let bytes = upload.allocation_len();
                let mut single = vec![upload];
                if !retry_separately || !self.submit(&mut single, bytes) {
                    if let Some(mut failed) = single.pop()
                        && let Some(copy) = failed.regrow_copy.take()
                        && !texture.evicted.load(Ordering::Acquire)
                    {
                        texture.restore_regrow_src(copy);
                    }
                    self.failed_before_submit(&texture);
                }
            }
        }
        self.timings.total += start.elapsed();
    }

    /// Detiles the batch's CPU subresources, on several threads when there
    /// is enough of it; an upload whose layout refuses is dropped and its
    /// texture queued to be filled again.
    fn detile(&mut self, pending: &mut Vec<TextureUpload>, bytes: &mut u64) {
        if pending.iter().all(|upload| upload.cpu_detile.is_none()) {
            return;
        }
        let start = Instant::now();
        let parallel_mode = super::metal_detile_parallel::mode();
        let threads = if parallel_mode.enabled() {
            let mut active_indices = Vec::new();
            let mut taken_jobs = Vec::new();
            let mut sub_lists = Vec::new();
            for (idx, upload) in pending.iter_mut().enumerate() {
                if let Some(job) = upload.cpu_detile.take() {
                    if upload.allocation.is_none() {
                        upload.detiled = false;
                        continue;
                    }
                    let subs: Vec<super::metal_detile_parallel::SubresourceDesc> = upload.subresources.iter().enumerate()
                        .filter(|(i, _)| !upload.params.get(*i).is_some_and(Option::is_some))
                        .map(|(_, sub)| super::metal_detile_parallel::SubresourceDesc {
                            mip: sub.mip,
                            slice: sub.slice,
                            offset: sub.offset as usize,
                            row_pitch: sub.row as usize,
                            image_pitch: sub.image as usize,
                            depth: sub.size[2] as u32,
                        })
                        .collect();
                    active_indices.push(idx);
                    taken_jobs.push(job);
                    sub_lists.push(subs);
                }
            }
            if !active_indices.is_empty() {
                let results = {
                    let mut batch_jobs = Vec::with_capacity(active_indices.len());
                    let mut pending_iter = pending.iter_mut().enumerate();
                    for ((&target_idx, job), subs) in active_indices.iter().zip(&taken_jobs).zip(&sub_lists) {
                        let upload = loop {
                            let (i, u) = pending_iter.next().expect("active index in pending");
                            if i == target_idx { break u; }
                        };
                        let staging = upload.allocation.as_mut().expect("checked above").bytes_mut();
                        let (linear, snapshot) = staging.split_at_mut(job.snapshot);
                        let tiled = &snapshot[..job.len];
                        batch_jobs.push(super::metal_detile_parallel::UploadJob {
                            layout: &job.layout,
                            tiled,
                            linear,
                            subresources: subs,
                        });
                    }
                    super::metal_detile_parallel::detile_batch_with_mode(parallel_mode, &mut batch_jobs)
                };
                for (idx, ok) in active_indices.into_iter().zip(results) {
                    pending[idx].detiled = ok;
                }
            }
            super::metal_detile_parallel::global_pool().threads()
        } else {
            let mut jobs: Vec<&mut TextureUpload> = pending.iter_mut()
                .filter(|upload| upload.cpu_detile.is_some())
                .collect();
            super::metal_parallel::for_each(
                &mut jobs,
                super::metal_parallel::threads(),
                super::metal_parallel::MIN_PARALLEL_WEIGHT,
                |upload| upload.cpu_detile.as_ref().map_or(0, |job| job.len as u64),
                |upload| upload.detiled = upload.detile_on_cpu(),
            )
        };
        self.timings.detile += start.elapsed();
        self.timings.detile_threads = self.timings.detile_threads.max(threads);
        if pending.iter().any(|upload| !upload.detiled) {
            for upload in pending.iter_mut() {
                if !upload.detiled && upload.regrow_copy.is_some() && !upload.texture.evicted.load(Ordering::Acquire) {
                    *bytes -= upload.allocation_len();
                    upload.allocation = None;
                    upload.subresources.clear();
                    upload.tiled_offset = None;
                    upload.params.clear();
                    upload.cpu_detile = None;
                    upload.detiled = true;
                    self.failed_before_submit(&upload.texture);
                }
            }
            // A refused upload has no content to publish.
            let refused: Vec<_> = pending.extract_if(.., |upload| !upload.detiled).collect();
            for upload in refused {
                *bytes -= upload.allocation_len();
                self.failed_before_submit(&upload.texture);
            }
        }
    }

    fn failed_before_submit(&self, texture: &Arc<MetalTexture>) {
        texture.dirty.store(true, Ordering::Release);
        texture.fully_uploaded.store(false, Ordering::Release);
        texture.invalidate_bindings();
        self.backend.heap_epoch.fetch_add(1, Ordering::Release);
        if !texture.evicted.load(Ordering::Acquire) { self.backend.queue_title_texture(texture); }
    }

    fn submit(&mut self, uploads: &mut Vec<TextureUpload>, bytes: u64) -> bool {
        // An open compute buffer lent for the boundary's slot writes commits
        // before this upload reads the compute lane's boundary.
        super::metal_render::close_lent_for_upload(self.backend);
        let order = side_buffer_order(bytes, &mut self.timings.wait);
        let start = Instant::now();
        let encoded = self.backend.encode_texture_uploads(uploads);
        self.timings.encode += start.elapsed();
        let Some(cb) = encoded else { return false };
        if bytes <= CAPACITY {
            let submitted = self.backend.commit_texture_uploads(cb, uploads, bytes, None, &mut self.timings.wait);
            self.timings.async_batches += usize::from(submitted);
            return submitted;
        }

        // An individual texture can exceed the async budget. Drain older uploads
        // and keep this upload synchronous so its staging cannot accumulate.
        let start = Instant::now();
        let submitted = self.backend.submit_oversized_texture_uploads(cb, uploads, order);
        self.timings.wait += start.elapsed();
        submitted
    }
}

/// With the async compute lanes on, a primary-queue upload buffer waits for
/// every compute buffer committed before its own commit: room for `bytes`
/// is made first, then the commit order is held from the compute boundary
/// read ([`MetalBackend::encode_texture_uploads`]) to the commit.
fn side_buffer_order(bytes: u64, wait: &mut Duration) -> super::metal_async_queue::CommitOrder {
    if !super::metal_async_queue::active() { return None; }
    let start = Instant::now();
    super::metal_render::wait_upload_space_for(bytes);
    *wait += start.elapsed();
    super::metal_async_queue::order_side_buffer()
}

impl MetalBackend {
    fn submit_oversized_texture_uploads(&self, cb: CommandBuffer, uploads: &mut [TextureUpload], order: super::metal_async_queue::CommitOrder) -> bool {
        if !super::metal_render::drain_texture_uploads() {
            return false;
        }
        self.note_commit_residency();
        // Compute-lane buffers after it wait for it like for a batched upload.
        let signal = super::metal_async_queue::signal_upload(&cb);
        let committed = super::metal_shutdown::commit(cb);
        if committed.is_some() {
            super::metal_async_queue::side_upload_committed(signal);
        }
        drop(order);
        let Some(cb) = committed else { return false };
        let result = self.wait_for_gpu(&cb, "texture upload");
        super::metal_render::side_upload_done(&self.device, signal, result.is_ok());
        match result {
            Ok(()) => {
                publish_all(uploads, &self.heap_epoch);
                for upload in uploads.iter().filter(|upload| upload.regrow_copy.is_some()) {
                    upload.texture.regrow_settled();
                }
                true
            }
            Err(error) => {
                if !super::metal_shutdown::device_lost() {
                    tracing::warn!(%error, "Metal texture upload failed");
                }
                false
            }
        }
    }

    fn encode_texture_uploads(&self, uploads: &[TextureUpload]) -> Option<CommandBuffer> {
        let _pool = victory_metal::Pool::new();
        let cb = self.queue.command_buffer().ok()?;
        // Compute-lane readers of the texture this overwrites, or writers of
        // a regrow's old texture, run first (the caller holds the commit
        // order, `side_buffer_order`).
        super::metal_render::wait_async_lane(&cb);
        let heap_upload = uploads.iter().any(|upload| {
            upload.texture.heap_ref.is_some()
                || upload.regrow_copy.as_ref().is_some_and(|copy| copy.old.heap_ref.is_some())
        });
        if heap_upload {
            self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()).upload_barrier(&cb);
        }
        let mut steps = Vec::new();
        for upload in uploads {
            if let Some(src_offset) = upload.tiled_offset
                && let Some(allocation) = &upload.allocation
                && let Some(detiler) = self.detiler()
            {
                for (sub, params) in upload.subresources.iter().zip(&upload.params) {
                    if let Some(params) = params {
                        let buffer = allocation.buffer();
                        let base = allocation.offset();
                        detiler.encode(&mut steps, buffer, base + src_offset, buffer, base + sub.offset, params);
                    }
                }
            }
        }
        if !steps.is_empty() && cb.compute(&steps).is_err() {
            return None;
        }
        let mut blit = cb.blit_encoder().ok()?;
        let mut regrow_copy_bytes = 0;
        for upload in uploads {
            if let Some(copy) = &upload.regrow_copy {
                for &(slice, guest_mip) in &copy.copies {
                    let (Some(src_mip), Some(dst_mip)) =
                        (copy.old.metal_mip(guest_mip), upload.texture.metal_mip(guest_mip))
                    else {
                        trim::note_missing_hit("encode_regrow_copy", copy.old.alloc_first_mip, guest_mip);
                        continue;
                    };
                    blit.copy_from_texture_to_texture(
                        &copy.old.texture,
                        slice,
                        src_mip,
                        [0; 3],
                        copy.old.extent(guest_mip),
                        &upload.texture.texture,
                        slice,
                        dst_mip,
                        [0; 3],
                    );
                    let d = &copy.old.desc;
                    regrow_copy_bytes += super::metal_texture_classes::level_bytes(
                        d.width, u64::from(d.height), 1, d.sample_count,
                        crate::resource::element(d.format), guest_mip, guest_mip + 1,
                    );
                }
            }
            let Some(allocation) = &upload.allocation else { continue };
            for sub in &upload.subresources {
                let Some(dst_mip) = upload.texture.metal_mip(sub.mip) else {
                    trim::note_missing_hit("encode_texture_uploads", upload.texture.alloc_first_mip, sub.mip);
                    continue;
                };
                let whole = TexelBox::new([0; 3], sub.size);
                let props = format_props(crate::resource::pc_format(upload.texture.desc.format) as i32)?;
                for rect in sub.regions.as_deref().unwrap_or(std::slice::from_ref(&whole)) {
                    let [x, y, z] = rect.origin;
                    let offset = z * sub.image + y / u64::from(props.block_height) * sub.row
                        + x / u64::from(props.block_width) * u64::from(props.block_size_bytes);
                    blit.copy_from_buffer_to_texture(
                        allocation.buffer(), allocation.offset() + sub.offset + offset, sub.row as u32, sub.image as u32,
                        rect.size(), &upload.texture.texture, sub.slice, dst_mip, rect.origin,
                    );
                }
            }
        }
        blit.try_finish().ok()?;
        if regrow_copy_bytes != 0 { trim::note_copy_bytes(regrow_copy_bytes); }
        use super::metal_frame_profile::{encoder_break, EncoderBreak, Split};
        encoder_break(EncoderBreak::Reason(Split::Upload), 1 + u64::from(!steps.is_empty()));
        if heap_upload {
            self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()).upload_barrier(&cb);
        }
        Some(cb)
    }

    pub(crate) fn texture_upload_batch(&self) -> TextureUploads<'_> {
        static HINTS: OnceLock<Option<bool>> = OnceLock::new();
        let verify = *HINTS.get_or_init(|| {
            let mode = std::env::var("VICTORY_METAL_MIP_HOLE_HINT").ok();
            if let Some(mode) = &mode {
                tracing::info!(%mode, "Metal partial mip mapping mode");
            }
            match mode.as_deref() {
                Some("1") => Some(false),
                Some("verify") => Some(true),
                _ => None,
            }
        });
        TextureUploads {
            retry_provisional: false,
            partial_ranges: verify.map(|verify| PartialRanges {
                verify, spans: Default::default(), queries: 0, partial: 0, repeats: 0, checked: 0, changed: 0, query_time: Duration::ZERO
            }),
            backend: self,
            _guard: self.texture_uploads.lock().unwrap_or_else(|e| e.into_inner()),
            pending: Vec::new(),
            bytes: 0,
            timings: UploadTimings::default(),
            staged: HashSet::new(),
            hole_checked: HashSet::new(),
            provisional: false,
            provisional_token: None,
        }
    }

    /// Cached texture for `r`, if already made and still in the cache, without
    /// creating, uploading, or regrowing it.
    pub(crate) fn cached_texture(&self, r: This) -> Option<Arc<MetalTexture>> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let made = textures.get(&(r as usize))?.as_ref()?;
        if made.evicted.load(Ordering::Acquire) || made.remap_kept.load(Ordering::Acquire) {
            return None;
        }
        made.touch_usage();
        Some(Arc::clone(made))
    }

    /// Looks up or creates `r` without ever regrowing or pinning an already
    /// trimmed texture (used by read-only diagnostic/ambient probes).
    pub(crate) fn texture_without_regrow(&self, r: This) -> Option<Arc<MetalTexture>> {
        let _stage = super::metal_frame_profile::scope(super::metal_frame_profile::Stage::TextureFor);
        if let Some(made) = self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(r as usize))
            && let Some(t) = made.as_ref().filter(|t| {
                !t.evicted.load(Ordering::Acquire)
                    && (t.memory == 0 || t.fully_uploaded.load(Ordering::Acquire))
            })
        {
            t.touch_usage();
            return made.clone();
        }
        let recording = super::metal::recording();
        let mut uploads = self.texture_upload_batch();
        let (texture, _) = self.texture_for_unfilled_inner(
            r,
            u32::MAX,
            None,
            RegrowReason::Other,
            false,
            recording,
            &mut uploads,
        )?;
        if recording {
            self.recorded_uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(Arc::as_ptr(&texture) as usize, Arc::downgrade(&texture));
            return Some(texture);
        }
        uploads.add(&texture, texture.alloc_first_mip);
        uploads.finish();
        Some(texture)
    }

    /// Peeks the live Metal texture handle for `resource_key`, if already created,
    /// without allocating, regrowing, or mutating any state.
    pub(super) fn cached_texture_handle(&self, resource_key: usize) -> u64 {
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&resource_key)
            .and_then(Option::as_ref)
            .map_or(0, |t| t.texture.handle())
    }

    /// Whether an entry for title texture `r` may make, regrow or stage it:
    /// not made yet (or refused), or title-filled with content or a regrow
    /// copy waiting (`VICTORY_METAL_HS_STAGE_UNLOCKED`).
    pub(super) fn entry_would_stage(&self, r: This) -> bool {
        match self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(r as usize)) {
            Some(Some(t)) => t.memory != 0 && (t.dirty.load(Ordering::Acquire) || t.has_regrow_src()),
            _ => true,
        }
    }

    /// W12-260 (`VICTORY_METAL_PENDING_OFFLOCK_V2`): whether title texture `r`
    /// for `view` needs off-lock creation, mip regrow, or mip staging.
    /// Skips slots requiring `ViewPlan::Recreate` so late `PixelFormatView`
    /// upgrades fall through safely to the locked `LateCopy::Defer` path.
    pub(super) fn entry_would_stage_v2(&self, r: This, view: &crate::descriptor::View) -> bool {
        let requested_first_mip = match view {
            crate::descriptor::View::Shader(_, desc) => {
                desc.as_ref().and_then(|w| srv_most_detailed_mip(&w[..])).unwrap_or(0)
            }
            crate::descriptor::View::Unordered(_, _, _) | crate::descriptor::View::Placed(_, _, _) => 0,
            _ => 0,
        };
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.get(&(r as usize)) {
            Some(Some(t)) => {
                let needs_format_recreate = Self::view_needs_format_recreate(t, view);
                super::metal_pending_offlock_v2::texture_needs_offlock_stage(
                    true,
                    t.memory != 0,
                    t.dirty.load(Ordering::Acquire),
                    t.has_regrow_src(),
                    requested_first_mip,
                    t.alloc_first_mip,
                    needs_format_recreate,
                )
            }
            _ => super::metal_pending_offlock_v2::texture_needs_offlock_stage(
                false,
                false,
                false,
                false,
                requested_first_mip,
                0,
                false,
            ),
        }
    }

    fn view_needs_format_recreate(t: &MetalTexture, view: &crate::descriptor::View) -> bool {
        let mode = format_view::lossless_mode();
        if mode != format_view::LosslessMode::SampledTargets || t.format_views {
            return false;
        }
        let (unordered, words): (bool, Option<&[u32]>) = match view {
            crate::descriptor::View::Shader(_, desc) => (false, desc.as_ref().map(|w| &w[..])),
            crate::descriptor::View::Unordered(_, _, desc) => (true, desc.as_ref().map(|w| &w[..])),
            crate::descriptor::View::Placed(unordered, _, desc) => (*unordered, Some(&desc[..10])),
            _ => return false,
        };
        if unordered && t.desc.flags & DEPTH != 0 {
            return false;
        }
        let (requested_format, mapping) = match words {
            None => (t.default_view_pixel(), DEFAULT_COMPONENT_MAPPING),
            Some(w) => {
                let Some(v) = (if unordered { uav_view(w) } else { srv_view(w, t.mips) }) else {
                    return false;
                };
                (metal_view_format(t, w[0], view_plane(w, unordered)), v.mapping)
            }
        };
        let view_wanted = if unordered { 0 } else { words.map_or(0, |w| w[0]) };
        let requested_swizzle = view_swizzle(requested_format.0, view_wanted, mapping);
        format_view::view_plan(mode, t.format_views, t.pixel.0, requested_format.0, requested_swizzle)
            == format_view::ViewPlan::Recreate
    }

    /// The Metal texture of title texture `r`, made (and for title-filled
    /// textures, filled) on first use.
    pub(crate) fn texture_for(&self, r: This) -> Option<Arc<MetalTexture>> {
        self.texture_for_reason(r, RegrowReason::Other)
    }

    /// [`Self::texture_for`] with an explicit [`RegrowReason`] for telemetry
    /// and shape pinning when a trimmed texture must regrow to full chain.
    pub(crate) fn texture_for_reason(&self, r: This, reason: RegrowReason) -> Option<Arc<MetalTexture>> {
        let _stage = super::metal_frame_profile::scope(super::metal_frame_profile::Stage::TextureFor);
        // GPU-written textures need no upload. A full-chain upload is
        // published only after it is queued, so subsequent consumers can
        // also skip the upload lock and rely on Metal queue ordering.
        if let Some(made) = self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(r as usize))
            && let Some(t) = made.as_ref().filter(|t| {
                t.alloc_first_mip == 0 && (t.memory == 0 || t.fully_uploaded.load(Ordering::Acquire))
            })
        {
            t.touch_usage();
            return made.clone();
        }
        let recording = super::metal::recording();
        let mut uploads = self.texture_upload_batch();
        let (texture, regrown_ids) =
            self.texture_for_unfilled_inner(r, 0, None, reason, true, recording, &mut uploads)?;
        if recording {
            // Creation resolves the attachment or copy's format now. Its
            // first fill shares the descriptor upload batch at execution.
            self.recorded_uploads.lock().unwrap_or_else(|e| e.into_inner())
                .insert(Arc::as_ptr(&texture) as usize, Arc::downgrade(&texture));
            return Some(texture);
        }
        uploads.add(&texture, 0);
        uploads.finish();
        if !regrown_ids.is_empty() {
            self.rebind_texture_views(RemapEviction {
                addresses: HashSet::new(),
                ids: regrown_ids,
            });
        }
        Some(texture)
    }

    // Callers hold the texture upload lock while choosing which mips to fill.
    // `heaps`: the caller holds the descriptor heaps lock (`make_texture`).
    fn texture_for_unfilled(
        &self,
        r: This,
        min_first_mip: u32,
        heaps: Option<&mut super::metal::HeapViews>,
        reason: RegrowReason,
        uploads: &mut TextureUploads<'_>,
    ) -> Option<Arc<MetalTexture>> {
        self.texture_for_unfilled_inner(r, min_first_mip, heaps, reason, true, true, uploads)
            .map(|(t, _)| t)
    }

    fn texture_for_unfilled_inner(
        &self,
        r: This,
        min_first_mip: u32,
        heaps: Option<&mut super::metal::HeapViews>,
        reason: RegrowReason,
        allow_regrow: bool,
        queue_global_rebind: bool,
        uploads: &mut TextureUploads<'_>,
    ) -> Option<(Arc<MetalTexture>, HashSet<u64>)> {
        let _stage = super::metal_frame_profile::nested(super::metal_frame_profile::Stage::TextureFor);
        let key = r as usize;
        let existing = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(t) = textures.get(&key) {
                if let Some(made) = t {
                    if !allow_regrow || made.alloc_first_mip <= min_first_mip {
                        made.touch_usage();
                        return Some((Arc::clone(made), HashSet::new()));
                    }
                    Some(Arc::clone(made))
                } else {
                    drop(textures);
                    if super::metal_tex_observation::active() {
                        super::metal_tex_observation::lookup_miss(crate::resource::texture_observation_id(r));
                    }
                    // A transient failure retries after actual reclamation or a
                    // bounded frame interval; a permanent one stays.
                    let failures = self.texture_denials.lock().unwrap_or_else(|e| e.into_inner());
                    if !failures.may_retry(key, super::metal_render::recording_frame(), self.allocation_generation.load(Ordering::Acquire)) {
                        if failures.pending(key) { TRANSIENT_DENIAL.set(true); }
                        return None;
                    }
                    None
                }
            } else {
                drop(textures);
                if super::metal_tex_observation::active() {
                    super::metal_tex_observation::lookup_miss(crate::resource::texture_observation_id(r));
                }
                None
            }
        };
        if let Some(old) = existing {
            return self.regrow_texture(r, &old, min_first_mip, heaps, reason, queue_global_rebind, uploads);
        }
        self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).forget(key);
        // Read before the memory is: a remap after this makes it obsolete.
        let seq = self.texture_remap_seq.load(Ordering::Acquire);
        let shadow_started = super::metal_remap_keep::shadow_pending().then(Instant::now);
        let made = match self.make_texture(r, min_first_mip, heaps) {
            Ok(t) => {
                if let Some(started) = shadow_started {
                    let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                    super::metal_remap_keep::with_shadow(|s| if let Some(entry) = s.get_mut(key) { entry.make_us = us; });
                }
                Some(Arc::new(t))
            }
            Err(failure) => {
                if failure == MakeFailure::Transient { TRANSIENT_DENIAL.set(true); }
                self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).record(key, failure,
                    super::metal_render::recording_frame(), self.allocation_generation.load(Ordering::Acquire));
                None
            }
        };
        let range = made.as_ref().and_then(|t| t.remap_range());
        let alias = made.as_ref().and_then(|t| t.alias_address);
        let replaced = self.textures.lock().unwrap_or_else(|e| e.into_inner()).insert_with_alias(key, made.clone(), range, seq, alias);
        if matches!(replaced, Some(Some(_))) {
            crate::up_census::add(crate::up_census::Count::DupTextureMakes, 1);
        }
        if let Some(t) = &made {
            self.register_made_texture(r, key, t, true);
        }
        made.map(|t| (t, HashSet::new()))
    }

    fn register_made_texture(&self, r: This, key: usize, t: &Arc<MetalTexture>, first_lookup: bool) {
        self.register_made_texture_held(r, key, t, first_lookup, false);
    }

    /// `held`: the views sampling its color target address are not made
    /// again yet ([`HeldRegrow`]); returns that address.
    fn register_made_texture_held(&self, r: This, key: usize, t: &Arc<MetalTexture>, first_lookup: bool, held: bool) -> Option<u64> {
        if t.memory != 0 {
            self.texture_writes.lock().unwrap_or_else(|e| e.into_inner()).register(t);
        }
        if let Some(address) = t.alias_address {
            let state = crate::resource::trim_state(r);
            state.note_trim(t.alloc_first_mip, crate::resource::min_srv_first_mip(r) == 0);
            state.note_address(address as u64, t.alloc_first_mip > 0);
        }
        if first_lookup {
            super::metal_tex_observation::lookup(t.observation_id, true);
        }
        // An evicted texture made again soon after is protected.
        super::metal_tex_evict::note_made(key);
        let target = (t.desc.flags & (RENDER_TARGET | UNORDERED) != 0 && t.desc.flags & DEPTH == 0)
            .then(|| texture_memory(r).map(|(address, _)| address as u64))
            .flatten();
        if let Some(address) = target.filter(|_| !held) {
            self.changed_color_targets.insert(address);
        }
        if t.refresh_eligible {
            if t.refresh_on_sample {
                self.title_refresh
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .sampled_cpu_textures
                    .push(Arc::downgrade(t));
            }
            let (placed, cpu_access) = crate::resource::texture_cpu_access(r);
            let small_atlas = t.tiled_size <= 1 << 20 && crate::resource::element(t.desc.format) == Some((1, 1));
            let movie_plane = t.desc.width >= 320 && t.desc.height >= 180 && t.tiled_size >= 256 << 10;
            if monitor_cpu_texture(t.refresh_eligible, placed, cpu_access, t.linear, movie_plane, small_atlas) {
                self.track_title_texture(t);
            }
        }
        target
    }

    /// Replace a trimmed texture (`old.alloc_first_mip > needed_first_mip`) with
    /// a finer texture, preserving clean initialized
    /// tail subresources via a GPU blit when `old` is still the live un-evicted
    /// cache entry, or making a new texture otherwise. A view regrow keeps the
    /// cached texture until the copy completed ([`Self::regrow_deferred`]).
    /// Lock order: caller holds `texture_uploads` (and optionally lends `heaps`);
    /// `self.textures` is never held across allocation.
    fn regrow_texture(
        &self,
        r: This,
        old: &Arc<MetalTexture>,
        needed_first_mip: u32,
        mut heaps: Option<&mut super::metal::HeapViews>,
        reason: RegrowReason,
        queue_global_rebind: bool,
        uploads: &mut TextureUploads<'_>,
    ) -> Option<(Arc<MetalTexture>, HashSet<u64>)> {
        if !reason.is_non_view()
            && let Some(deferred) = self.regrow_deferred(r, old, needed_first_mip, heaps.as_deref_mut(), uploads)
        {
            return deferred;
        }
        let started = Instant::now();
        let key = r as usize;
        // A second view can request another regrow in the same upload batch.
        // Publish the predecessor's copies before replacing and evicting it.
        if old.has_regrow_src() {
            uploads.add(old, old.requested_mip.load(Ordering::Relaxed).max(old.alloc_first_mip));
        }
        // So does a pending view replacement's: views may already name it,
        // and a staged upload of a texture evicted before the flush is dropped.
        let pending = old.pending_next();
        if uploads.staged.contains(&(Arc::as_ptr(old) as usize))
            || pending.is_some_and(|next| uploads.staged.contains(&(Arc::as_ptr(&next) as usize)))
        {
            uploads.flush();
        }
        let can_copy_old = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(Some(current)) = textures.get(&key)
                && current.alloc_first_mip <= needed_first_mip
                && !current.evicted.load(Ordering::Acquire)
            {
                current.touch_usage();
                return Some((Arc::clone(current), HashSet::new()));
            }
            matches!(textures.get(&key), Some(Some(current)) if Arc::ptr_eq(current, old))
                && !old.evicted.load(Ordering::Acquire)
                && !old.has_regrow_src()
        };
        if !can_copy_old {
            self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).forget(key);
        }
        let fresh_seq = self.texture_remap_seq.load(Ordering::Acquire);
        let first = trim::regrow_first_mip(reason, needed_first_mip, trim::regrow_step());
        let mut new_t = match self.make_texture(r, first, heaps.as_deref_mut()) {
            Ok(t) => t,
            Err(failure) => {
                if failure == MakeFailure::Transient {
                    TRANSIENT_DENIAL.set(true);
                }
                if !can_copy_old {
                    self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).record(
                        key,
                        failure,
                        super::metal_render::recording_frame(),
                        self.allocation_generation.load(Ordering::Acquire),
                    );
                }
                return None;
            }
        };
        let old_snapshot = can_copy_old.then(|| {
            let old_state = old.content.lock().unwrap_or_else(|e| e.into_inner());
            let published = old_state.published;
            let (validity, copies) = old_state.validity.clone_for_regrow(old.alloc_first_mip, old.slices);
            let old_published_first = published.first_mip.min(new_t.mips);
            drop(old_state);
            (
                published,
                validity,
                copies,
                old_published_first,
                old.keep_refreshing.load(Ordering::Acquire),
                old.provisional.load(Ordering::Acquire),
                old.uploads.load(Ordering::Relaxed),
                old.census_first.load(Ordering::Relaxed),
            )
        });
        let range = new_t.remap_range();
        let alias = new_t.alias_address;
        let (new_t, replaced, copied_from_old) = {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(Some(current)) = textures.get(&key)
                && current.alloc_first_mip <= needed_first_mip
                && !current.evicted.load(Ordering::Acquire)
            {
                current.touch_usage();
                return Some((Arc::clone(current), HashSet::new()));
            }
            let copy_old = can_copy_old
                && matches!(textures.get(&key), Some(Some(current)) if Arc::ptr_eq(current, old))
                && !old.evicted.load(Ordering::Acquire)
                && (range.is_none() || textures.remap_seq(&key).is_some());
            let seq = if copy_old {
                textures.remap_seq(&key).unwrap_or(fresh_seq)
            } else {
                fresh_seq
            };
            if let Some((
                published,
                regrown_validity,
                copies,
                old_published_first,
                keep_refreshing,
                provisional,
                uploads,
                census_first,
            )) = old_snapshot.filter(|_| copy_old)
            {
                let dirty = regrown_validity.dirty_from(new_t.alloc_first_mip);
                let new_state = new_t.content.get_mut().unwrap_or_else(|e| e.into_inner());
                new_state.published = published;
                new_state.validity = regrown_validity;
                if !copies.is_empty() {
                    *new_t.regrow_src.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(RegrowCopy {
                        old: Arc::clone(old),
                        copies,
                    });
                    new_t.regrow_state.store(trim::REGROW_UNFILLED, Ordering::Release);
                    // Held ([`HeldRegrow`]): views old can show are made of it.
                    new_t.held_regrow = true;
                    // Slots of views finer than old name its pending view
                    // replacement, which this regrow discards
                    // (`retire_replaced`): they keep naming it. One whose copy
                    // was never staged was never bound.
                    let pending = old.pending_next().filter(|p| !p.has_regrow_src());
                    *new_t.held_from.get_mut().unwrap_or_else(|e| e.into_inner()) =
                        std::iter::once(Arc::clone(old)).chain(pending).collect();
                }
                new_t.dirty.store(dirty, Ordering::Release);
                // Leave requested_mip at old's published boundary so the caller's
                // `uploads.add(&new_t, needed_first_mip)` stages `[needed..old_published)`.
                new_t.requested_mip.store(old_published_first, Ordering::Relaxed);
                new_t.keep_refreshing.store(keep_refreshing, Ordering::Release);
                new_t.provisional_wake.changed();
                new_t.provisional.store(provisional, Ordering::Release);
                new_t.uploads.store(uploads, Ordering::Relaxed);
                new_t.census_first.store(census_first, Ordering::Relaxed);
            }
            let new_t = Arc::new(new_t);
            let prev = textures.insert_with_alias(key, Some(Arc::clone(&new_t)), range, seq, alias);
            (new_t, prev.flatten(), copy_old)
        };
        if !copied_from_old {
            self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).forget(key);
        }
        // In the cache before its regrow copy has run: the slots naming its
        // predecessor are held until a boundary ([`HeldRegrow`]). Views take
        // this path only when the deferred one could not be used.
        let copies = new_t.regrow_src.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |c| c.copies.len());
        let held = new_t.held_regrow;
        let target = self.register_made_texture_held(r, key, &new_t, !copied_from_old, held);
        let frame = super::metal_render::recording_frame();
        let publish = if held { trim::Publish::Held } else { trim::Publish::Now };
        trim::note_regrow_frame(frame, reason, publish);
        trim::log_regrow(frame, key, new_t.desc.format, (new_t.desc.width, new_t.desc.height),
            (old.alloc_first_mip, new_t.alloc_first_mip), copies, reason, publish);
        let mut old_ids = HashSet::new();
        match replaced {
            Some(replaced) if held => {
                let gone = self.retire_replaced(replaced, frame);
                trim::note_made_held(Arc::as_ptr(&new_t) as usize);
                let regrow = HeldRegrow::new(key, Arc::clone(&new_t), gone, target, !reason.is_non_view());
                self.regrow_held.lock().unwrap_or_else(|e| e.into_inner()).push(regrow);
            }
            // A held regrow copied from `old`, the cached texture it
            // replaced: never here.
            None => if held {
                tracing::error!(key, "Metal mip tail trim: held regrow replaced no cached texture");
            },
            Some(replaced) => {
                let gone = self.retire_replaced(replaced, frame);
                self.collect_texture_ids(&gone, &mut old_ids);
                old_ids.remove(&0);
                if !old_ids.is_empty() {
                    if let Some(encoded) = heaps {
                        encoded.invalidate(&old_ids, &HashSet::new());
                        self.heap_epoch.fetch_add(1, Ordering::Release);
                    }
                    if queue_global_rebind {
                        self.pending_regrow_rebind.extend(old_ids.iter().copied());
                    }
                }
                let latest = super::metal_render::latest_submission();
                self.remap_retired.lock().unwrap_or_else(|e| e.into_inner()).hold(latest, gone);
            }
        }
        if reason.is_non_view() {
            let newly_pinned_res = crate::resource::set_no_trim(r);
            let shape = TrimShape {
                format: new_t.desc.format,
                width: new_t.desc.width,
                height: new_t.desc.height,
                mips: new_t.desc.mip_levels,
                flags: new_t.desc.flags,
            };
            if trim::pin_on_regrow(newly_pinned_res, new_t.memory as u64, shape, reason) {
                tracing::info!(?reason, ?shape, "Metal mip tail trim: pinned texture shape after repeated non-view regrows");
            }
        }
        let bytes = new_t.heap_ref.as_ref().map_or_else(|| new_t.approx_bytes(), HeapRef::size);
        trim::note_regrow(reason, bytes, started.elapsed().as_micros() as u64);
        Some((new_t, old_ids))
    }

    /// `replaced` left the cache: it is evicted, and a view regrow's
    /// replacement still waiting goes with it. Returns them all.
    fn retire_replaced(&self, replaced: Arc<MetalTexture>, frame: u64) -> Vec<Arc<MetalTexture>> {
        replaced.evicted.store(true, Ordering::Release);
        super::metal_refresh_prune::note_evicted(replaced.refresh_handle.load(Ordering::Acquire));
        let pending = replaced.regrow_next.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut gone = vec![replaced];
        if let Some(pending) = pending {
            gone.extend(pending.superseded);
            gone.push(pending.next);
            for t in &gone[1..] {
                t.abandon_regrow();
            }
            trim::note_publication(frame, false, frame.saturating_sub(pending.frame));
        }
        gone
    }

    /// The submission that slots made again now for cache key `key` must
    /// wait for ([`MetalTexture::fill_wait`]): they name the cache's texture,
    /// or a held texture it was regrown from ([`MetalTexture::held_source`]).
    fn held_wait(&self, key: usize) -> Option<u64> {
        let mut next = self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned().flatten();
        let mut serial = None;
        while let Some(t) = next {
            serial = serial.max(t.fill_wait());
            next = t.held_source();
        }
        serial
    }

    /// Before a submit boundary takes the descriptor heaps lock: waits until
    /// no submission committed before a held regrow's copy is in flight, so
    /// that the boundary can release the held slots without blocking under
    /// it ([`Self::release_held_regrows`]). Only the submit thread commits
    /// native submissions, so none is committed between here and the lock.
    ///
    /// A lock-free boundary calls it holding `ring` and `data_ring`
    /// (`metal_render`): the wait blocks what takes those, not lock-free
    /// recording.
    pub(super) fn wait_held_regrows(&self) {
        let keys: Vec<usize> = self.regrow_held.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|h| h.key).collect();
        let Some(serial) = keys.into_iter().filter_map(|key| self.held_wait(key)).max() else { return };
        let start = Instant::now();
        super::metal_render::wait_submission(serial);
        trim::note_held_wait(super::metal_render::recording_frame(), start.elapsed().as_micros() as u64, false);
    }

    /// At a submit boundary, with the descriptor heaps locked: the slots
    /// held for each [`HeldRegrow`] are queued for encoding again, so that
    /// this boundary's submission samples the replacement. Each regrow copy
    /// is committed before that submission: staged here if it was not, and
    /// taking the upload lock waits out a batch that staged one.
    ///
    /// A regrow whose copy a submission in flight still precedes (made
    /// after [`Self::wait_held_regrows`]) keeps its slots held and is
    /// handed back for a later boundary ([`Self::requeue_held_regrows`]):
    /// they show the old texture, as before the regrow. Except, with
    /// `wait_non_view` (after the boundary's slot writes), a non-view one
    /// those writes made ([`HeldRegrow::boundary`]): its op writes the
    /// replacement, and this submission's other slots must read what it
    /// writes. Without, the boundary's own are left for the call with it.
    /// A record thread's op is in a later submission: its regrow stays held.
    #[must_use]
    pub(super) fn release_held_regrows<'a>(
        &'a self, uploads: &mut Option<TextureUploads<'a>>, wait_non_view: bool,
    ) -> Vec<HeldRegrow> {
        let held = {
            let mut regrows = self.regrow_held.lock().unwrap_or_else(|e| e.into_inner());
            if wait_non_view {
                std::mem::take(&mut *regrows)
            } else {
                let (own, held): (Vec<_>, Vec<_>) = std::mem::take(&mut *regrows).into_iter().partition(|h| h.boundary);
                *regrows = own;
                held
            }
        };
        if held.is_empty() {
            return held;
        }
        let batch = uploads.get_or_insert_with(|| self.texture_upload_batch());
        for h in &held {
            if h.next.has_regrow_src() {
                batch.add(&h.next, h.next.requested_mip.load(Ordering::Relaxed).max(h.next.alloc_first_mip));
            }
        }
        let frame = super::metal_render::recording_frame();
        let must_release = |h: &HeldRegrow| trim::release_waits(wait_non_view, h.view, h.boundary);
        let wait = held.iter().filter(|h| must_release(h)).filter_map(|h| self.held_wait(h.key)).max();
        if let Some(serial) = wait {
            // The one wait under the heaps lock (CODING_STANDARDS, "No
            // blocking under submission locks"): a non-view regrow this
            // boundary's slot writes made, whose op this submission runs.
            // Rare: a non-view regrow pins its resource.
            let start = Instant::now();
            super::metal_render::wait_submission(serial);
            trim::note_held_wait(frame, start.elapsed().as_micros() as u64, true);
        }
        let (release, kept): (Vec<_>, Vec<_>) = held.into_iter()
            .partition(|h| must_release(h) || self.held_wait(h.key).is_none());
        let mut ids = HashSet::new();
        let mut gone = Vec::new();
        for mut h in release {
            // Only a shutdown or a lost device ends a wait early.
            trim::note_rebind(frame, h.view, self.held_wait(h.key).is_some());
            if let Some(address) = h.target {
                self.changed_color_targets.insert(address);
            }
            // A source a promote discarded between the cache insert and
            // `retire_replaced` is held but not in `gone`: its slots are
            // made again too, and it stays alive like the others.
            for s in h.next.held_sources() {
                if !h.gone.iter().any(|g| Arc::ptr_eq(g, &s)) {
                    h.gone.push(s);
                }
            }
            self.collect_texture_ids(&h.gone, &mut ids);
            gone.append(&mut h.gone);
            // Dropped: views are made of the replacement again.
        }
        ids.remove(&0);
        self.pending_regrow_rebind.extend(ids);
        if !gone.is_empty() {
            let latest = super::metal_render::latest_submission();
            self.remap_retired.lock().unwrap_or_else(|e| e.into_inner()).hold(latest, gone);
        }
        kept
    }

    /// Held regrows a boundary did not release go back for the next one,
    /// which releases them before its slot writes: none is its own.
    pub(super) fn requeue_held_regrows(&self, mut kept: Vec<HeldRegrow>) {
        if kept.is_empty() {
            return;
        }
        trim::note_held_kept(super::metal_render::recording_frame(), kept.len() as u64);
        for h in &mut kept {
            h.boundary = false;
        }
        self.regrow_held.lock().unwrap_or_else(|e| e.into_inner()).extend(kept);
    }

    /// Whether a boundary has held slots to release ([`Self::release_held_regrows`]).
    pub(super) fn has_held_regrows(&self) -> bool {
        !self.regrow_held.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// A view regrow that leaves the cached texture in the cache and bound
    /// until its replacement's regrow copy has completed ([`PendingRegrow`]).
    /// `requested`: the cached texture, or its pending replacement. Only the
    /// view that asked gets the replacement. `None`: the cached texture is
    /// not `requested`'s (gone, evicted, replaced), or a copy of it is still
    /// waiting to be submitted; the caller regrows at once.
    fn regrow_deferred(
        &self,
        r: This,
        requested: &Arc<MetalTexture>,
        needed_first_mip: u32,
        heaps: Option<&mut super::metal::HeapViews>,
        uploads: &mut TextureUploads<'_>,
    ) -> Option<Option<(Arc<MetalTexture>, HashSet<u64>)>> {
        let started = Instant::now();
        let key = r as usize;
        let base = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let Some(Some(current)) = textures.get(&key) else { return None };
            if current.evicted.load(Ordering::Acquire) { return None; }
            let next = current.pending_next();
            if !Arc::ptr_eq(current, requested) && !next.as_ref().is_some_and(|n| Arc::ptr_eq(n, requested)) {
                return None;
            }
            if current.alloc_first_mip <= needed_first_mip {
                current.touch_usage();
                return Some(Some((Arc::clone(current), HashSet::new())));
            }
            if let Some(next) = next.filter(|n| n.alloc_first_mip <= needed_first_mip) {
                next.touch_usage();
                return Some(Some((next, HashSet::new())));
            }
            Arc::clone(current)
        };
        // The copy reads the cached texture: its own uploads go first. So
        // does the copy of a replacement this one supersedes, which a view
        // may already name.
        if base.has_regrow_src() {
            uploads.add(&base, base.requested_mip.load(Ordering::Relaxed).max(base.alloc_first_mip));
        }
        let prior = base.pending_next();
        if uploads.staged.contains(&(Arc::as_ptr(&base) as usize))
            || prior.is_some_and(|prior| uploads.staged.contains(&(Arc::as_ptr(&prior) as usize)))
        {
            uploads.flush();
        }
        if base.has_regrow_src() {
            return None;
        }
        let fresh_seq = self.texture_remap_seq.load(Ordering::Acquire);
        let first = trim::regrow_first_mip(RegrowReason::View, needed_first_mip, trim::regrow_step());
        let mut next = match self.make_texture(r, first, heaps) {
            Ok(t) => t,
            Err(failure) => {
                if failure == MakeFailure::Transient {
                    TRANSIENT_DENIAL.set(true);
                }
                return Some(None);
            }
        };
        let copies = {
            let state = base.content.lock().unwrap_or_else(|e| e.into_inner());
            let (validity, copies) = state.validity.clone_for_regrow(base.alloc_first_mip, base.slices);
            let next_state = next.content.get_mut().unwrap_or_else(|e| e.into_inner());
            next_state.published = state.published;
            next.dirty.store(validity.dirty_from(next.alloc_first_mip), Ordering::Release);
            next_state.validity = validity;
            // `uploads.add(&next, needed)` stages `[needed, published)`.
            next.requested_mip.store(state.published.first_mip.min(next.mips), Ordering::Relaxed);
            copies
        };
        next.keep_refreshing.store(base.keep_refreshing.load(Ordering::Acquire), Ordering::Release);
        next.provisional_wake.changed();
        next.provisional.store(base.provisional.load(Ordering::Acquire), Ordering::Release);
        next.uploads.store(base.uploads.load(Ordering::Relaxed), Ordering::Relaxed);
        next.census_first.store(base.census_first.load(Ordering::Relaxed), Ordering::Relaxed);
        let copy_count = copies.len();
        next.regrow_state.store(
            if copies.is_empty() { trim::REGROW_FILLED } else { trim::REGROW_UNFILLED },
            Ordering::Release,
        );
        if !copies.is_empty() {
            *next.regrow_src.get_mut().unwrap_or_else(|e| e.into_inner()) =
                Some(RegrowCopy { old: Arc::clone(&base), copies });
        }
        let next = Arc::new(next);
        let frame = super::metal_render::recording_frame();
        let first_waiting = {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let still = matches!(textures.get(&key), Some(Some(current)) if Arc::ptr_eq(current, &base))
                && !base.evicted.load(Ordering::Acquire);
            if !still {
                next.abandon_regrow();
                return None;
            }
            // A remap of the finer levels takes the cached texture out, and
            // with it the replacement read from them.
            let seq = match next.remap_range() {
                Some((lo, hi)) => textures.widen(key, lo, hi, fresh_seq),
                None => textures.remap_seq(&key).unwrap_or(fresh_seq),
            };
            let mut slot = base.regrow_next.lock().unwrap_or_else(|e| e.into_inner());
            let mut superseded = Vec::new();
            // The wait is counted from the first regrow of the chain.
            let (first_waiting, since) = match slot.take() {
                Some(prior) => {
                    // Views made from it keep reading it until this one is
                    // published. A copy never staged was never bound.
                    prior.next.regrow_src.lock().unwrap_or_else(|e| e.into_inner()).take();
                    superseded = prior.superseded;
                    superseded.push(prior.next);
                    (false, prior.frame)
                }
                None => (true, frame),
            };
            *slot = Some(PendingRegrow { next: Arc::clone(&next), superseded, frame: since, seq });
            first_waiting
        };
        if first_waiting {
            self.regrow_waiting.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&base));
        }
        self.register_made_texture(r, key, &next, false);
        trim::note_regrow_frame(frame, RegrowReason::View, trim::Publish::Deferred);
        trim::log_regrow(frame, key, next.desc.format, (next.desc.width, next.desc.height),
            (base.alloc_first_mip, next.alloc_first_mip), copy_count, RegrowReason::View, trim::Publish::Deferred);
        let bytes = next.heap_ref.as_ref().map_or_else(|| next.approx_bytes(), HeapRef::size);
        trim::note_regrow(RegrowReason::View, bytes, started.elapsed().as_micros() as u64);
        Some(Some((next, HashSet::new())))
    }

    /// At a boundary: each pending view regrow whose copy has completed on
    /// the GPU goes in the cache, and the slots naming the texture it
    /// replaces are encoded again; every submission that could read those
    /// slots runs after the copy. A replacement whose cached texture left
    /// the cache goes too.
    pub(super) fn promote_filled_regrows(&self) {
        let waiting = std::mem::take(&mut *self.regrow_waiting.lock().unwrap_or_else(|e| e.into_inner()));
        if waiting.is_empty() {
            return;
        }
        let frame = super::metal_render::recording_frame();
        let mut keep = Vec::new();
        let mut gone = Vec::new();
        let mut ids = HashSet::new();
        for base in waiting {
            let key = base.resource_key;
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let current = matches!(textures.get(&key), Some(Some(t)) if Arc::ptr_eq(t, &base))
                && !base.evicted.load(Ordering::Acquire);
            let mut slot = base.regrow_next.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pending) = slot.as_ref() else { continue };
            let decision = trim::promotion(current, pending.next.regrow_state.load(Ordering::Acquire));
            if decision == trim::Promotion::Wait {
                drop(slot);
                keep.push(base);
                continue;
            }
            let pending = slot.take().expect("a pending regrow");
            drop(slot);
            let waited = frame.saturating_sub(pending.frame);
            let mut retired = pending.superseded;
            let superseded = retired.len();
            if decision == trim::Promotion::Publish {
                let next = pending.next;
                next.regrow_state.store(0, Ordering::Release);
                let prev = textures.insert_with_alias(key, Some(Arc::clone(&next)), next.remap_range(), pending.seq, next.alias_address);
                drop(textures);
                debug_assert!(prev.flatten().is_some_and(|p| Arc::ptr_eq(&p, &base)));
                base.evicted.store(true, Ordering::Release);
                super::metal_refresh_prune::note_evicted(base.refresh_handle.load(Ordering::Acquire));
                retired.push(base);
                self.collect_texture_ids(&retired, &mut ids);
                trim::note_publication(frame, true, waited);
            } else {
                drop(textures);
                pending.next.abandon_regrow();
                retired.push(pending.next);
                self.collect_texture_ids(&retired, &mut ids);
                trim::note_publication(frame, false, waited);
            }
            for t in &retired[..superseded] {
                t.abandon_regrow();
            }
            gone.extend(retired);
        }
        if !keep.is_empty() {
            self.regrow_waiting.lock().unwrap_or_else(|e| e.into_inner()).extend(keep);
        }
        ids.remove(&0);
        self.pending_regrow_rebind.extend(ids);
        if !gone.is_empty() {
            let latest = super::metal_render::latest_submission();
            self.remap_retired.lock().unwrap_or_else(|e| e.into_inner()).hold(latest, gone);
        }
    }

    fn collect_texture_ids(&self, textures: &[Arc<MetalTexture>], ids: &mut HashSet<u64>) {
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        for t in textures {
            ids.insert(t.known_gpu_id());
            ids.extend(views.values(t.texture.handle()).map(|&(_, id)| id));
        }
    }

    pub(crate) fn track_cpu_texture(&self, r: This) {
        let texture = self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(r as usize)).cloned().flatten();
        if let Some(t) = texture {
            self.track_title_texture(&t);
        }
    }

    pub(super) fn streamed_bytes_written(&self, at: u64, len: u64) {
        let end = at.saturating_add(len);
        let affected = self.texture_writes.lock().unwrap_or_else(|e| e.into_inner()).overlapping(at, end);
        if affected.is_empty() { return; }
        // DirectStorage completion can release a guest GPU wait. Never take the upload/budget
        // lock on this thread. The commit checks this generation again at publication.
        for t in affected {
            if t.evicted.load(Ordering::Acquire) { continue; }
            let base = t.memory as u64;
            let range = at.saturating_sub(base)..(end - base).min(t.watched_size);
            let mut content = t.content.lock_mut().unwrap_or_else(|e| e.into_inner());
            if !content.validity.written_from(range, t.alloc_first_mip) { continue; }
            t.dirty.store(true, Ordering::Release);
            t.fully_uploaded.store(false, Ordering::Release);
            t.unchanged.store(0, Ordering::Relaxed);
            drop(content);
            t.invalidate_bindings();
        }
    }

    /// The list may be discarded or replayed. Change ownership only for operations in this submission.
    /// Returns the texture copies the encoder leaves out of this submission.
    pub(super) fn prepare_texture_writes(&self, ops: &[&super::metal_render::MetalOp]) -> UnreadyCopies {
        use super::metal_render::MetalOp;
        let mut batch = None;
        let mut unready = UnreadyCopies::default();
        for (index, op) in ops.iter().enumerate() {
            let source = match op {
                MetalOp::CopyTexture { src, src_mip, src_slice, .. } | MetalOp::CopyTextureToBuffer { src, src_mip, src_slice, .. } =>
                    Some((src, *src_mip, Some(*src_slice))),
                MetalOp::Resolve { src, .. } => Some((src, 0, None)),
                _ => None,
            };
            // A copy's source level that is not ready (never uploaded, or
            // withdrawn) stages too: the copy reads it once it is in.
            if let Some((src, mip, slice)) = source
                && (src.dirty.load(Ordering::Acquire) || slice.is_some_and(|slice| !src.copy_source_ready(mip, slice)))
            {
                batch.get_or_insert_with(|| self.texture_upload_batch()).add(src, mip);
            }
            // Whether this copy reads its source level, decided here, when it
            // runs in submission order: a later op may make the level ready, but
            // the copy runs before it. A source staged above is flushed before
            // it is asked: its upload makes it ready.
            let source_ready = match op {
                MetalOp::CopyTexture { src, src_mip, src_slice, .. } | MetalOp::CopyTextureToBuffer { src, src_mip, src_slice, .. } => {
                    let ready = src.metal_mip(*src_mip).is_some() && {
                        if !src.copy_source_ready(*src_mip, *src_slice)
                            && let Some(batch) = batch.as_mut()
                            && batch.staged.contains(&(Arc::as_ptr(src) as usize))
                        {
                            batch.flush();
                        }
                        src.copy_source_ready(*src_mip, *src_slice)
                    };
                    unready.decide(index, ready)
                }
                _ => true,
            };
            let (t, mip, slice, origin, size) = match op {
                MetalOp::CopyTexture { dst, dst_mip, dst_slice, dst_origin, size, .. }
                | MetalOp::CopyBufferToTexture { dst, dst_mip, dst_slice, dst_origin, size, .. } =>
                    (dst, *dst_mip, *dst_slice, *dst_origin, *size),
                MetalOp::Resolve { dst, src, plan, .. } => {
                    let (mip, slice) = plan.dst_subresource();
                    let extent = dst.extent(mip.into());
                    (dst, mip.into(), slice.into(), [0; 3], [src.desc.width.min(extent[0]), u64::from(src.desc.height).min(extent[1]), 1])
                }
                _ => continue,
            };
            if t.memory == 0 { continue; }
            debug_assert_eq!(t.alloc_first_mip, 0);
            if mip < t.alloc_first_mip {
                trim::note_missing_hit("prepare_texture_writes", t.alloc_first_mip, mip);
                continue;
            }
            let batch = batch.get_or_insert_with(|| self.texture_upload_batch());
            if batch.staged.contains(&(Arc::as_ptr(t) as usize)) { batch.flush(); }
            // The encoder leaves out a copy whose source is not ready: it
            // never takes its destination from the CPU.
            let extent = t.extent(mip);
            let filled = || t.content.lock().unwrap_or_else(|e| e.into_inner()).validity.filled_from((mip, 1), (slice, 1)) == mip;
            if source_ready && !filled() {
                batch.add(t, mip);
                batch.flush();
                if !filled() && let Some(zero) = self.zero_baseline(t, mip, slice, extent, size == extent) {
                    let bytes = zero.allocation_len();
                    batch.submit(&mut vec![zero], bytes);
                }
            }
            let mut written = TexelBox::new(origin, size);
            if let Some(props) = format_props(crate::resource::pc_format(t.desc.format) as i32) {
                written = written.cover_blocks([props.block_width, props.block_height], extent);
            }
            let mut content = t.content.lock_mut().unwrap_or_else(|e| e.into_inner());
            if content.validity.copied_into(source_ready, mip, slice, extent, written) {
                let dirty = content.validity.dirty_from(t.alloc_first_mip);
                t.dirty.store(dirty, Ordering::Release);
                t.fully_uploaded.store(
                    !dirty && t.alloc_first_mip == 0 && content.published.first_mip == 0 && content.validity.complete(),
                    Ordering::Release,
                );
            }
        }
        if let Some(batch) = batch { batch.finish(); }
        self.rebind_texture_views(PENDING_UPGRADE_EVICTIONS.take());
        unready
    }

    fn zero_baseline(&self, t: &Arc<MetalTexture>, mip: u32, slice: u32, size: [u64; 3], replaces_all: bool) -> Option<TextureUpload> {
        let props = format_props(crate::resource::pc_format(t.desc.format) as i32)?;
        let row = size[0].div_ceil(u64::from(props.block_width)) * u64::from(props.block_size_bytes);
        let image = row * size[1].div_ceil(u64::from(props.block_height));
        let mut allocation = UploadAllocation(self.upload_allocation(usize::try_from(image * size[2]).ok()?, false)?);
        allocation.bytes_mut().fill(0);
        let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
        let regions = match content.validity.cpu_regions(mip, slice) {
            Some([]) if !replaces_all => return None,
            Some([]) | None => None,
            Some(regions) => Some(regions.to_vec()),
        };
        Some(TextureUpload {
            texture: t.clone(), hash: 0, first_mip: mip, allocation: Some(allocation), regrow_copy: None,
            subresources: vec![SubresourceUpload { regions, slice, mip, offset: 0, row, image, size }],
            tiled_offset: None, params: Vec::new(), version: content.published.version, generation: content.validity.generation,
            cpu_detile: None, detiled: true, zero_baseline: true, sampled_frame: None, band_sums: Vec::new(),
        })
    }

    fn track_title_texture(&self, t: &Arc<MetalTexture>) {
        if t.memory != 0 && t.refresh_eligible {
            t.keep_refreshing.store(true, Ordering::Release);
            // A slot parked on its hole (VICTORY_METAL_EVICTED_FAST) is checked again.
            t.provisional_wake.changed();
            self.queue_title_texture(t);
        }
    }

    fn queue_title_texture(&self, t: &Arc<MetalTexture>) {
        if !t.refresh_tracked.load(Ordering::Acquire) {
            let mut refresh = self.title_refresh.lock().unwrap_or_else(|e| e.into_inner());
            refresh.track(t);
        }
    }

    /// Lock order: `heaps -> texture_heaps`. With `heaps` the caller holds
    /// the descriptor heaps lock and lends their views; this never takes
    /// that lock, and takes nothing reclaim needs under `texture_heaps`.
    fn allocate_texture_storage(
        &self,
        d: &ResourceDesc,
        pixel: WMTPixelFormat,
        desc: &TextureDescriptor,
        reuse_key: Option<TextureReuseKey>,
        mut heaps: Option<&mut super::metal::HeapViews>,
    ) -> Result<(Texture, Option<HeapRef>, OnceLock<u64>), MakeFailure> {
        let (depth, slices, mips) = (desc.depth, desc.array_length, desc.mipmap_level_count);
        let reused = reuse_key.as_ref().and_then(super::metal_retire::reuse_texture);
        if let Some((texture, heap_ref, id)) = reused {
            self.heap_epoch.fetch_add(1, Ordering::Release);
            let gpu_id = if id == 0 { OnceLock::new() } else { OnceLock::from(id) };
            return Ok((texture, heap_ref, gpu_id));
        }
        // Existing heap probes manage their own autorelease pools.
        // Admission and reclaim can also make calls that need this scope.
        let legacy_pool = victory_metal::Pool::unless_native();
        let pool = std::cell::LazyCell::new(|| legacy_pool.is_none().then(victory_metal::Pool::new));
        let ensure_pool = || { std::cell::LazyCell::force(&pool); };
        let heap_texture = if is_depth_pixel(pixel.0) {
            None
        } else {
            let attempt = super::metal_retire::retry_after_pressure_relief(|| {
                let mut refused = None;
                let texture = self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner())
                    .allocate(&self.device, desc, d.flags, self.allocation_generation.load(Ordering::Acquire), self.spare_heaps.as_ref(), |capacity| {
                        ensure_pool();
                        // Under the texture heap lock: only idle staging goes.
                        self.admit_allocation(capacity, true).inspect_err(|&refusal| refused = Some(refusal)).ok()
                    }, |allocation| self.add_removable_residency(allocation));
                // Drop the texture heap lock before releasing cached heap
                // references. Retry can also use newly freed heap space.
                refused.map_or(Ok(texture), Err)
            }, || {
                ensure_pool();
                self.evict_texture_reuse();
            },
            // The texture heap lock is released: wait for the GPU and
            // release completed retired textures before the retry.
            // Neither runs on the breaker's refusal.
            || {
                ensure_pool();
                self.relieve_allocation_pressure(false, heaps.as_deref_mut());
            });
            match attempt {
                Ok(texture) => texture,
                // No standalone texture either: it would be growth too.
                Err(super::metal_retire::Refusal::Breaker) => {
                    fail("newTexture refused while the slow commit breaker is latched", Some(d), None);
                    return Err(MakeFailure::Transient);
                }
                Err(super::metal_retire::Refusal::Ceiling) => None,
            }
        };
        let storage = match heap_texture {
            Some((texture, heap_ref)) => TextureStorage::Heap { texture, heap_ref },
            None => {
                ensure_pool();
                let element = if pixel == WMTPixelFormat::WMTPixelFormatDepth32Float_Stencil8 {
                    Some((8, 1))
                } else {
                    crate::resource::element(d.format)
                };
                let bytes = super::metal_retire::approx_bytes(
                    u64::from(desc.width), u64::from(desc.height), u64::from(depth) * u64::from(slices),
                    mips, desc.sample_count, element,
                );
                let Ok(_permit) = super::metal_retire::retry_after_reuse_eviction(
                    || self.admit_allocation_with_heaps(bytes, false, heaps.as_deref_mut()),
                    || self.evict_texture_reuse(),
                ) else {
                    refused_admission(d);
                    return Err(MakeFailure::Transient);
                };
                match self.device.new_texture(desc) {
                    Ok(t) => TextureStorage::Standalone(t),
                    Err(e) => {
                        // Not cached for good: Metal can refuse an
                        // allocation that fits once others are released.
                        tracing::debug!(error = %e, "newTexture");
                        fail("newTexture failed", Some(d), None);
                        return Err(MakeFailure::Transient);
                    }
                }
            }
        };
        // Sampled heap textures share the parent's residency. Standalone
        // textures are registered individually.
        #[cfg(windows)]
        let _cause = victory_metal::add_cause(victory_metal::AddCause::Texture);
        if let Some(allocation) = storage.residency_allocation() {
            self.add_removable_residency(allocation);
        }
        let (texture, heap_ref) = storage.into_parts();
        Ok((texture, heap_ref, OnceLock::new()))
    }

    /// `VICTORY_METAL_TEX_OFFLOCK_ALLOC`, before the boundary's heaps lock
    /// (`metal_texture_offlock`): makes the read-only title texture `r` a
    /// shader view (`words`) names if the cache has no entry for it, as the
    /// boundary's `texture_entry_with_heaps` would under the lock, and
    /// publishes it only if the entry is still vacant and `r` was not
    /// released in `window`. Holds no lock while making; `textures -> forget
    /// log` to publish. An unpublished texture is dropped outside every
    /// lock, its heap reference retired like any other.
    pub(super) fn premake_offlock(&self, r: This, words: Option<&[u32]>, window: &super::metal_texture_offlock::Window) -> bool {
        use super::metal_texture_offlock::{Count, Publish, count, publish};
        let key = r as usize;
        if r.is_null() || self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&key).is_some() {
            return false;
        }
        if self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).pending(key) {
            return false;
        }
        let Some((_, d)) = texture_memory(r) else { return false };
        if !super::metal_texture_heap::eligible(d.flags) {
            return false;
        }
        // As `texture_entry_with_heaps` for a shader view.
        let initial_srv_mip = words.map_or(Some(0), srv_most_detailed_mip);
        if self.aliased_color_target(r, words).is_some() {
            return false;
        }
        count(Count::Candidates, 1);
        if let Some(first) = initial_srv_mip {
            crate::resource::trim_state(r).note_view(first);
        }
        let seq = self.texture_remap_seq.load(Ordering::Acquire);
        let started = Instant::now();
        let Ok(made) = self.make_texture(r, initial_srv_mip.unwrap_or(0), None) else {
            count(Count::Failed, 1);
            return false;
        };
        let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let made = Arc::new(made);
        let (range, alias) = (made.remap_range(), made.alias_address);
        let decided = {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let decided = publish(textures.get(&key).is_none(), window.forgotten(key));
            if decided == Publish::Insert {
                textures.insert_with_alias(key, Some(Arc::clone(&made)), range, seq, alias);
            }
            decided
        };
        match decided {
            Publish::Insert => {
                self.register_made_texture(r, key, &made, true);
                count(Count::Published, 1);
                count(Count::MadeUs, us);
                true
            }
            Publish::Dup | Publish::Forgotten => {
                count(if decided == Publish::Dup { Count::Dup } else { Count::Forgotten }, 1);
                count(Count::DiscardedUs, us);
                drop(made);
                false
            }
        }
    }

    /// Lock order: `heaps -> texture_heaps`. With `heaps` the caller holds
    /// the descriptor heaps lock and lends their views; this never takes
    /// that lock, and takes nothing reclaim needs under `texture_heaps`.
    fn make_texture(
        &self,
        r: This,
        initial_first_mip: u32,
        heaps: Option<&mut super::metal::HeapViews>,
    ) -> Result<MetalTexture, MakeFailure> {
        self.make_texture_inner(r, initial_first_mip, heaps, None)
    }

    fn make_texture_inner(
        &self,
        r: This,
        initial_first_mip: u32,
        heaps: Option<&mut super::metal::HeapViews>,
        format_views_override: Option<bool>,
    ) -> Result<MetalTexture, MakeFailure> {
        let Some((memory, mut d)) = texture_memory(r) else {
            fail("not a texture", None, None);
            return Err(MakeFailure::Permanent);
        };
        let packed_stand_in = super::metal_picture::packed_stand_in(crate::resource::pc_format(d.format), d.flags);
        let abgr4_unordered = super::metal_picture::abgr4_unordered(crate::resource::pc_format(d.format), d.flags);
        if let Some(format) = packed_stand_in {
            d.format = format;
        }
        let Some(pixel) = resource_pixel_format(&d) else {
            fail("no pixel format", Some(&d), None);
            return Err(MakeFailure::Permanent);
        };
        let is_title_filled = d.flags & (RENDER_TARGET | DEPTH | UNORDERED) == 0;
        let layout = is_title_filled.then(|| texture_layout(&d)).flatten();
        let plane = layout.as_ref().and_then(|l| l.planes.first()).filter(|p| p.layout.addressable());
        let tiled_size = plane.map_or(0, |p| p.layout.size);
        let guest_mips = u32::from(d.mip_levels.max(1));
        let alloc_first_mip = if initial_first_mip > 0 {
            let encoded_first = crate::resource::trim_state(r).encoded_first();
            let initial_first_mip = if initial_first_mip == u32::MAX && encoded_first == u32::MAX {
                0
            } else {
                initial_first_mip
            };
            let shape = TrimShape {
                format: d.format,
                width: d.width,
                height: d.height,
                mips: d.mip_levels,
                flags: d.flags,
            };
            let pinned = crate::resource::no_trim(r) || trim::is_pinned(memory as u64, shape);
            let compressed = format_props(crate::resource::pc_format(d.format) as i32)
                .is_some_and(|p| p.compressed || p.block_width > 1 || p.block_height > 1);
            trim::alloc_first_mip(TrimCandidate {
                pinned,
                is_title_filled,
                has_memory: !memory.is_null() && tiled_size > 0,
                packed_stand_in: packed_stand_in.is_some(),
                dimension: d.dimension,
                width: d.width,
                height: d.height,
                sample_count: d.sample_count,
                guest_mips,
                compressed,
                initial_srv_mip: initial_first_mip,
                encoded_min_srv_mip: encoded_first,
            })
        } else {
            0
        };
        let pfv_reason = match format_views_override {
            Some(true) => Some(format_view::PfvReason::Learned),
            Some(false) => None,
            None => format_view::made_pfv_reason(made_as(&d, pixel)),
        };
        let format_views = pfv_reason.is_some();
        let desc = checked_texture_descriptor(&d, pixel, format_views, alloc_first_mip).ok_or(MakeFailure::Permanent)?;
        log_atomic_candidate_uav(&d, pixel, desc.usage.0);
        let (type_, slices) = (desc.type_, desc.array_length);
        let placed = crate::resource::texture_cpu_access(r).0;
        let keying = super::metal_retire::reuse_keying(super::metal_retire::shape_reuse_enabled(), d.flags,
            placed, !memory.is_null(), is_title_filled && tiled_size > 0);
        let shape = keying == Some(super::metal_retire::ReuseKeying::Shape);
        let reuse_key = keying.map(|_| TextureReuseKey {
            address: if shape { 0 } else { memory as usize },
            dimension: d.dimension,
            width: d.width,
            height: d.height,
            layers: d.depth_or_array_size,
            mips: d.mip_levels,
            format: d.format,
            samples: d.sample_count,
            flags: d.flags,
            // A texture retired before its kind learned format views is not
            // handed back to one that needs them.
            format_views,
            alloc_first_mip: alloc_first_mip as u16,
            shape: shape.then(|| metal_shape(&desc)),
        });
        let (texture, heap_ref, gpu_id) = self.allocate_texture_storage(&d, pixel, &desc, reuse_key, heaps)?;
        let refresh_eligible = d.dimension == TEXTURE_2D
            && guest_mips == 1
            && slices == 1
            && tiled_size != 0
            && tiled_size <= REFRESH_BYTES
            && crate::resource::element(d.format).is_some_and(|(_, block_width)| block_width == 1);
        let linear = plane.is_some_and(|p| p.layout.desc.swizzle.0 == 0);
        let refresh_on_sample = refresh_eligible && linear && d.width >= 320 && d.height >= 180
            && tiled_size >= 256 << 10 && crate::resource::element(d.format) == Some((1, 1));
        let class_bits = {
            use super::metal_texture_classes as classes;
            let family = if d.flags & DEPTH != 0 || crate::resource::DEPTH_FORMATS.iter().any(|&(f, t)| f == d.format || t == d.format) {
                classes::DEPTH
            } else {
                match crate::resource::element(d.format) { Some((_, 4)) => classes::BLOCK, Some(_) => classes::PLAIN, None => classes::UNKNOWN }
            };
            classes::class_bits(classes::Attrs {
                family,
                layout: match plane { None => classes::NO_LAYOUT, Some(_) if linear => classes::LINEAR, Some(_) => classes::TILED },
                mips: guest_mips,
                heap: heap_ref.is_some(),
                backing: crate::resource::backing_kind(r),
                gpu_written: d.flags & (RENDER_TARGET | DEPTH | UNORDERED) != 0,
            })
        };
        let mip_bytes = plane.map_or_else(Box::default, |p| super::metal_texture_upload_budget::mip_spans(&p.layout));
        let watched_size = if alloc_first_mip > 0 {
            mip_bytes.get(alloc_first_mip as usize).copied().unwrap_or(tiled_size)
        } else {
            tiled_size
        };
        let provisional_wake = TextureWake::new(&self.provisional_woken);
        let guest_byte_range = crate::resource::resource_footprint_range(r).1;
        let made = MetalTexture {
            resource_key: r as usize,
            clear_fold_range: super::metal_clear_batch::barrier_resource_range(r as usize),
            guest_byte_range,
            alias_address: (!memory.is_null()).then_some(memory as usize),
            texture,
            resolve_generation: next_resolve_generation(),
            heap_ref,
            pixel,
            desc: d,
            packed_stand_in: packed_stand_in.is_some(),
            format_views,
            type_,
            gpu_id,
            mips: guest_mips,
            alloc_first_mip,
            slices,
            memory: if is_title_filled && tiled_size > 0 { memory as usize } else { 0 },
            tiled_size,
            watched_size,
            mip_bytes,
            regrow_src: Mutex::new(None),
            regrow_next: Mutex::new(None),
            regrow_state: AtomicU8::new(0),
            regrow_after: AtomicU64::new(u64::MAX),
            held_regrow: false,
            held_from: Mutex::new(Vec::new()),
            writeback: super::metal_writeback::Target::new(r, &d),
            content: ChangeCounted::watched(TextureState {
                published: TextureContent { hash: 0, first_mip: guest_mips, version: 0 },
                validity: plane.map_or_else(Validity::default, |p| Validity::new(&p.layout, slices)),
                bands: Default::default(),
            }, &provisional_wake),
            provisional_wake: Arc::clone(&provisional_wake),
            writes: self.texture_writes.clone(),
            changed_addresses: self.changed_color_targets.clone(),
            dirty: WatchedBool::new(false, &provisional_wake),
            requested_mip: WatchedU32::new(guest_mips, &provisional_wake),
            fully_uploaded: WatchedBool::new(false, &provisional_wake),
            provisional: AtomicBool::new(false),
            last_mip_hole: AtomicU64::new(u64::MAX),
            hole_epoch: Default::default(),
            mip_hole: MipHole::new(&provisional_wake),
            refresh_eligible,
            linear,
            refresh_on_sample,
            sampled_refresh_frame: AtomicU64::new(0),
            stage_changed: AtomicBool::new(false),
            refresh_tracked: AtomicBool::new(false),
            refresh_handle: AtomicU64::new(0),
            keep_refreshing: AtomicBool::new(false),
            refresh_mapped_epoch: AtomicU64::new(0),
            unchanged: AtomicU32::new(0),
            evicted: WatchedBool::new(false, &provisional_wake),
            remap_kept: WatchedBool::new(false, &provisional_wake),
            remap_refill: AtomicBool::new(false),
            pruned: AtomicBool::new(false),
            depth_uavs: Mutex::new([None, None]),
            depth_dirty: AtomicBool::new(false),
            depth_native_dirty: AtomicBool::new(false),
            depth_shadow_dirty: AtomicBool::new(false),
            retirement: None,
            reuse_key,
            placed,
            usage: super::metal_tex_evict::Usage::new(),
            class_bits,
            uploads: AtomicU32::new(0),
            census_first: AtomicU32::new(u32::MAX),
            observation_id: super::metal_tex_observation::Identity {
                resource: crate::resource::texture_observation_id(r),
                revision: super::metal_tex_observation::next_identity(),
            },
            observation_watch: AtomicBool::new(false),
            rtv_twin: OnceLock::new(),
            rt_view_flags: AtomicU8::new(0),
        };
        LIVE_TEXTURE_BYTES.fetch_add(made.approx_bytes(), Ordering::Relaxed);
        format_view::record_made(pfv_reason, made.approx_bytes());
        if made.is_sampled_color_rt() {
            format_view::record_rt_created(format_views);
        }
        if made.packed_stand_in {
            super::metal_picture::count(super::metal_picture::Count::PackedTextures, 1);
        }
        if abgr4_unordered {
            super::metal_picture::count(super::metal_picture::Count::Abgr4UnorderedTextures, 1);
        }
        Ok(made)
    }

    fn blit_copy_all_subresources(
        &self,
        src: &Texture,
        src_heap: bool,
        dst: &Texture,
        dst_heap: bool,
        desc: &TextureDescriptor,
    ) -> bool {
        let _pool = victory_metal::Pool::new();
        // Held from the compute boundary read to the commit (`side_buffer_order`).
        let order = super::metal_async_queue::order_side_buffer();
        let Ok(cb) = self.queue.command_buffer() else {
            tracing::warn!("Metal lossless texture upgrade: command buffer unavailable");
            return false;
        };
        super::metal_render::wait_async_lane(&cb);
        if src_heap || dst_heap {
            self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()).upload_barrier(&cb);
        }
        let Ok(mut blit) = cb.blit_encoder() else {
            tracing::warn!("Metal lossless texture upgrade: blit encoder unavailable");
            return false;
        };
        for slice in 0..desc.array_length {
            for mip in 0..desc.mipmap_level_count {
                let size = [
                    (u64::from(desc.width) >> mip).max(1),
                    (u64::from(desc.height) >> mip).max(1),
                    (u64::from(desc.depth) >> mip).max(1),
                ];
                blit.copy_from_texture_to_texture(
                    src, slice, mip, [0; 3], size,
                    dst, slice, mip, [0; 3],
                );
            }
        }
        if blit.try_finish().is_err() {
            tracing::warn!("Metal lossless texture upgrade: blit finish failed");
            return false;
        }
        if src_heap || dst_heap {
            self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()).upload_barrier(&cb);
        }
        self.note_commit_residency();
        // Compute-lane buffers after it wait for it like for an upload.
        let signal = super::metal_async_queue::signal_upload(&cb);
        let committed = super::metal_shutdown::commit(cb);
        if committed.is_some() {
            super::metal_async_queue::side_upload_committed(signal);
        }
        drop(order);
        let Some(cb) = committed else {
            return false;
        };
        let result = self.wait_for_gpu(&cb, "lossless texture upgrade");
        super::metal_render::side_upload_done(&self.device, signal, result.is_ok());
        if let Err(error) = result {
            if !super::metal_shutdown::device_lost() {
                tracing::warn!(%error, "Metal lossless texture upgrade GPU copy failed");
            }
            return false;
        }
        true
    }

    /// Late cross-format `PixelFormatView` recreation (`VICTORY_METAL_LOSSLESS_TEX=2`):
    /// learns `old`'s kind, allocates a replacement texture WITH `PixelFormatView`
    /// (with `TextureReuseKey.format_views = true`), preserves all contents via
    /// GPU blit of all mip levels & array slices (or re-stages if purely
    /// title-filled `gpu_written == false`), swaps it into `self.textures`, holds
    /// `old` behind the GPU fence in `remap_retired`, and queues `old`'s view IDs
    /// for live heap descriptor slot rebinding via `HeapViews.texture_cells` / `encoded`.
    #[allow(clippy::too_many_arguments)]
    fn upgrade_texture_format_views(
        &self,
        old: &Arc<MetalTexture>,
        site: &'static str,
        requested: WMTPixelFormat,
        heaps: Option<&mut super::metal::HeapViews>,
        uploads: Option<&mut TextureUploads<'_>>,
        min_mip: u32,
        defer_format_upgrade: bool,
    ) -> Option<Arc<MetalTexture>> {
        let started = Instant::now();
        format_view::learn(made_as(&old.desc, old.pixel));
        // Depth storage is never made again: its depth UAV planes and
        // depth-sync state belong to the old texture. Learned above, so
        // depth textures made like it from now on get PixelFormatView.
        if !format_view::late_recreate_allowed(old.desc.flags, old.pixel.0) {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    site, format = old.desc.format, flags = old.desc.flags, pixel = old.pixel.0, view = requested.0,
                    "Metal lossless texture: late recreation refused for depth storage made without PixelFormatView"
                );
            }
            return None;
        }
        // Without heaps (a call site, or the boundary's deferred ones): the
        // open native buffer's producers run before the copy. Committed
        // here, before the upgrade lock: a thread holding that lock never
        // waits for NATIVE, whose holder (the submit thread at its boundary)
        // may be waiting for the lock. Under NATIVE (the boundary) the
        // buffer is already committed.
        let heaps_absent = heaps.is_none();
        let defer_boundary = defer_format_upgrade || !heaps_absent;
        if !defer_boundary && super::metal_render::open_cb_enabled() {
            super::metal_render::commit_open_metal();
        }
        // Lock order below heaps and texture_uploads, above textures,
        // texture_heaps, views and remap_retired ([`format_view::lock_upgrades`]).
        let upgrade_guard = format_view::lock_upgrades();
        {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(Some(current)) = textures.get(&old.resource_key) {
                if current.format_views {
                    return Some(Arc::clone(current));
                }
            } else if old.evicted.load(Ordering::Acquire) {
                return None;
            }
        }
        // A trimmed texture mid-regrow has its levels split across the
        // regrow chain: the caller keeps the view in the texture's own format.
        if old.held_regrow
            || old.regrow_state.load(Ordering::Acquire) != 0
            || old.regrow_src.lock().unwrap_or_else(|e| e.into_inner()).is_some()
            || old.regrow_next.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        {
            return None;
        }
        // Same trim as `old`: the copy below covers exactly its allocated levels.
        let desc = checked_texture_descriptor(&old.desc, old.pixel, true, old.alloc_first_mip)?;
        let reuse_key = old.reuse_key.map(|k| TextureReuseKey { format_views: true, shape: k.shape.map(|_| metal_shape(&desc)), ..k });
        let (old_has_gpu_writes, old_first_mip) = {
            let content = old.content.lock().unwrap_or_else(|e| e.into_inner());
            (content.validity.has_gpu_writes(), content.published.first_mip)
        };
        let gpu_written = old.memory == 0 || old_has_gpu_writes;
        let need_blit = gpu_written || (uploads.is_none() && old_first_mip < old.mips);
        if format_view::late_copy(defer_boundary, need_blit) == format_view::LateCopy::Defer {
            // A descriptor refresh: an open native buffer may still hold this
            // texture's producers. The next boundary commits it, then copies
            // and publishes ([`Self::run_late_upgrades`]); this view keeps the
            // texture as it is until then.
            format_view::LATE_UPGRADES.push((old.resource_key, requested.0, site));
            return None;
        }
        let (new_texture, new_heap_ref, new_gpu_id) =
            self.allocate_texture_storage(&old.desc, old.pixel, &desc, reuse_key, heaps).ok()?;
        let fresh_validity = if old.memory != 0 && !need_blit {
            texture_layout(&old.desc)
                .and_then(|l| l.planes.into_iter().next())
                .filter(|p| p.layout.addressable())
                .map_or_else(Validity::default, |p| Validity::new(&p.layout, old.slices))
        } else {
            Validity::default()
        };
        let class_bits = (old.class_bits & !(1 << 6)) | (u16::from(new_heap_ref.is_some()) << 6);
        let writeback = old
            .writeback
            .as_ref()
            .and_then(|_| super::metal_writeback::Target::new(old.resource_key as This, &old.desc));
        let provisional_wake = TextureWake::new(&self.provisional_woken);
        let new_t = Arc::new(MetalTexture {
            resource_key: old.resource_key,
            clear_fold_range: old.clear_fold_range,
            guest_byte_range: old.guest_byte_range,
            alias_address: old.alias_address,
            texture: new_texture,
            resolve_generation: next_resolve_generation(),
            heap_ref: new_heap_ref,
            pixel: old.pixel,
            desc: old.desc,
            packed_stand_in: old.packed_stand_in,
            format_views: true,
            type_: desc.type_,
            gpu_id: new_gpu_id,
            mips: old.mips,
            alloc_first_mip: old.alloc_first_mip,
            slices: old.slices,
            memory: old.memory,
            tiled_size: old.tiled_size,
            watched_size: old.watched_size,
            mip_bytes: old.mip_bytes.clone(),
            regrow_src: Mutex::new(None),
            regrow_next: Mutex::new(None),
            regrow_state: AtomicU8::new(0),
            regrow_after: AtomicU64::new(u64::MAX),
            held_regrow: false,
            held_from: Mutex::new(Vec::new()),
            writeback,
            content: ChangeCounted::watched(TextureState {
                published: TextureContent { hash: 0, first_mip: old.mips, version: 0 },
                validity: fresh_validity,
                // No upload hashes: REMAP_KEEP cannot vouch for blitted bytes.
                bands: Default::default(),
            }, &provisional_wake),
            provisional_wake: Arc::clone(&provisional_wake),
            writes: self.texture_writes.clone(),
            changed_addresses: self.changed_color_targets.clone(),
            dirty: WatchedBool::new(false, &provisional_wake),
            requested_mip: WatchedU32::new(old.mips, &provisional_wake),
            fully_uploaded: WatchedBool::new(false, &provisional_wake),
            provisional: AtomicBool::new(false),
            last_mip_hole: AtomicU64::new(u64::MAX),
            hole_epoch: Default::default(),
            mip_hole: MipHole::new(&provisional_wake),
            refresh_eligible: old.refresh_eligible,
            linear: old.linear,
            refresh_on_sample: old.refresh_on_sample,
            sampled_refresh_frame: AtomicU64::new(0),
            stage_changed: AtomicBool::new(false),
            refresh_tracked: AtomicBool::new(false),
            refresh_handle: AtomicU64::new(0),
            keep_refreshing: AtomicBool::new(false),
            refresh_mapped_epoch: AtomicU64::new(0),
            unchanged: AtomicU32::new(0),
            evicted: WatchedBool::new(false, &provisional_wake),
            remap_kept: WatchedBool::new(false, &provisional_wake),
            remap_refill: AtomicBool::new(false),
            pruned: AtomicBool::new(false),
            depth_uavs: Mutex::new([None, None]),
            depth_dirty: AtomicBool::new(false),
            depth_native_dirty: AtomicBool::new(false),
            depth_shadow_dirty: AtomicBool::new(false),
            retirement: None,
            reuse_key,
            placed: old.placed,
            usage: super::metal_tex_evict::Usage::new(),
            class_bits,
            uploads: AtomicU32::new(0),
            census_first: AtomicU32::new(u32::MAX),
            observation_id: super::metal_tex_observation::Identity {
                resource: old.observation_id.resource,
                revision: super::metal_tex_observation::next_identity(),
            },
            observation_watch: AtomicBool::new(false),
            rtv_twin: OnceLock::new(),
            rt_view_flags: AtomicU8::new(old.rt_view_flags.load(Ordering::Relaxed)),
        });
        LIVE_TEXTURE_BYTES.fetch_add(new_t.approx_bytes(), Ordering::Relaxed);
        if need_blit {
            // Read before the copy is committed: an upload publishes only
            // after its buffer is committed to this queue (`FlightQueue::commit`),
            // so every upload this shows runs before the copy. One that
            // publishes later (a thread without `texture_uploads`) may run
            // after it: `copied_content` leaves its levels to be staged again.
            let before = (old.memory != 0).then(|| {
                let content = old.content.lock().unwrap_or_else(|e| e.into_inner());
                (content.published, content.validity.clone(), old.provisional.load(Ordering::Acquire))
            });
            if !self.blit_copy_all_subresources(
                &old.texture, old.heap_ref.is_some(), &new_t.texture, new_t.heap_ref.is_some(), &desc,
            ) {
                return None;
            }
            if let Some((published, validity, provisional)) = before {
                let (published, validity) =
                    copied_content((published, validity), &old.content.lock().unwrap_or_else(|e| e.into_inner()));
                let copied_first_mip = published.first_mip.max(new_t.alloc_first_mip);
                let dirty = validity.dirty_from(new_t.alloc_first_mip);
                let fully_uploaded = !dirty
                    && new_t.alloc_first_mip == 0
                    && published.first_mip == 0
                    && validity.complete();
                {
                    let mut new_content = new_t.content.lock_mut().unwrap_or_else(|e| e.into_inner());
                    new_content.published = published;
                    new_content.validity = validity;
                }
                // Not installed yet: born asked for and holed at the finest
                // level the blit copied. Only its own staging of those levels
                // clears the hole; a finer request (also one that reached
                // `old` after the copy) is finer than its `requested_mip`
                // and stages the finer levels.
                if copied_first_mip < new_t.mips {
                    new_t.requested_mip.fetch_min(copied_first_mip, Ordering::AcqRel);
                    new_t.mip_hole.open_at(copied_first_mip);
                }
                new_t.dirty.store(dirty, Ordering::Release);
                new_t.fully_uploaded.store(fully_uploaded, Ordering::Release);
                new_t.provisional.store(provisional || old.provisional.load(Ordering::Acquire), Ordering::Release);
                new_t.uploads.store(old.uploads.load(Ordering::Relaxed), Ordering::Relaxed);
            }
        }
        format_view::record_made(Some(format_view::PfvReason::Learned), new_t.approx_bytes());
        let mut old_ids = HashSet::new();
        if let Some(id) = old.gpu_id.get().copied().filter(|&id| id != 0) {
            old_ids.insert(id);
        }
        {
            let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            for &(_, id) in views.values(old.texture.handle()) {
                if id != 0 {
                    old_ids.insert(id);
                }
            }
        }
        old.evicted.store(true, Ordering::Release);
        super::metal_refresh_prune::note_evicted(old.refresh_handle.load(Ordering::Acquire));
        let seq = self.texture_remap_seq.load(Ordering::Acquire);
        let range = new_t.remap_range();
        let alias = new_t.alias_address;
        self.textures.lock().unwrap_or_else(|e| e.into_inner())
            .insert_with_alias(new_t.resource_key, Some(Arc::clone(&new_t)), range, seq, alias);
        if new_t.memory != 0 {
            self.texture_writes.lock().unwrap_or_else(|e| e.into_inner()).register(&new_t);
            if new_t.refresh_on_sample {
                self.title_refresh.lock().unwrap_or_else(|e| e.into_inner())
                    .sampled_cpu_textures.push(Arc::downgrade(&new_t));
            }
            if old.keep_refreshing.load(Ordering::Acquire) {
                self.track_title_texture(&new_t);
            }
        }
        let latest = super::metal_render::latest_submission();
        self.remap_retired.lock().unwrap_or_else(|e| e.into_inner())
            .hold(latest, std::iter::once(Arc::clone(old)));
        self.heap_epoch.fetch_add(1, Ordering::Release);
        if let Some(addr) = old.alias_address {
            self.changed_color_targets.insert(addr as u64);
        }
        PENDING_UPGRADE_EVICTIONS.push(old_ids, old.alias_address);
        drop(upgrade_guard);
        if !need_blit && new_t.memory != 0 && let Some(uploads) = uploads {
            let target_mip = min_mip.min(old_first_mip).max(new_t.alloc_first_mip);
            uploads.add(&new_t, target_mip);
            uploads.flush();
        }
        let elapsed_us = started.elapsed().as_micros() as u64;
        let bytes = new_t.approx_bytes();
        let (count, total_bytes, total_us) = format_view::record_late_recreated(bytes, elapsed_us);
        tracing::info!(
            site,
            format = new_t.desc.format,
            flags = new_t.desc.flags,
            pixel = new_t.pixel.0,
            view = requested.0,
            width = new_t.desc.width,
            height = new_t.desc.height,
            mips = new_t.mips,
            slices = new_t.slices,
            gpu_blitted = need_blit,
            bytes,
            elapsed_us,
            lossless_late_recreated = count,
            lossless_late_recreated_mib = total_bytes >> 20,
            lossless_late_recreated_us = total_us,
            "Metal lossless texture: late cross-format recreation with PixelFormatView"
        );
        Some(new_t)
    }

    /// Upgrades a cached texture by its `resource_key` from call sites that hold
    /// neither `heaps` nor `texture_uploads` (`ResolveSubresource`, `ambient`, `RTV`).
    fn upgrade_texture_by_resource_key(
        &self,
        resource_key: usize,
        site: &'static str,
        requested: WMTPixelFormat,
    ) -> Option<Arc<MetalTexture>> {
        let current = self.textures.lock().unwrap_or_else(|e| e.into_inner())
            .get(&resource_key)?.clone()?;
        if current.format_views {
            return Some(current);
        }
        let upgraded = self.upgrade_texture_format_views(&current, site, requested, None, None, 0, false)?;
        self.rebind_texture_views(PENDING_UPGRADE_EVICTIONS.take());
        Some(upgraded)
    }

    /// At a submission boundary, before its heaps lock: the late
    /// recreations descriptor refreshes deferred ([`format_view::LateCopy::Defer`]).
    /// `commit_open` commits the open native buffer first, so each copy runs
    /// after the producers it holds; each recreation then copies, waits and
    /// publishes as at a call site without heaps.
    pub(super) fn run_late_upgrades(&self, commit_open: impl FnOnce()) {
        format_view::run_late(format_view::LATE_UPGRADES.take(), commit_open, |(key, format, site)| {
            self.upgrade_texture_by_resource_key(key, site, WMTPixelFormat(format));
        });
    }

    #[cfg(test)]
    pub(super) fn make_texture_for_test_without_pfv(&self, r: This) -> Option<Arc<MetalTexture>> {
        let seq = self.texture_remap_seq.load(Ordering::Acquire);
        let made = Arc::new(self.make_texture_inner(r, 0, None, Some(false)).ok()?);
        let range = made.remap_range();
        let alias = made.alias_address;
        self.textures.lock().unwrap_or_else(|e| e.into_inner())
            .insert_with_alias(r as usize, Some(Arc::clone(&made)), range, seq, alias);
        if made.memory != 0 {
            self.texture_writes.lock().unwrap_or_else(|e| e.into_inner()).register(&made);
        }
        Some(made)
    }

    #[cfg(test)]
    pub(super) fn test_upgrade_texture_format_views(
        &self,
        old: &Arc<MetalTexture>,
        site: &'static str,
        requested: WMTPixelFormat,
    ) -> Option<Arc<MetalTexture>> {
        self.upgrade_texture_format_views(old, site, requested, None, None, 0, false)
    }

    pub(super) fn sampled_cpu_textures(&self, frame: u64) -> Vec<Arc<MetalTexture>> {
        let mut due = Vec::new();
        let mut refresh = self.title_refresh.lock().unwrap_or_else(|e| e.into_inner());
        refresh.sampled_cpu_textures.retain(|weak| {
            let Some(t) = weak.upgrade().filter(|t| !t.evicted.load(Ordering::Acquire)) else { return false; };
            if t.sampled_refresh_frame.load(Ordering::Relaxed) != frame || t.dirty.load(Ordering::Acquire) {
                due.push(t);
            }
            true
        });
        due
    }

    /// Queue ready uploads ahead of draws and hand off CPU reads and detiling. A staging job can cross a frame boundary; the GPU copy is
    /// still committed on the render thread before commands sample it.
    pub(crate) fn refresh_title_textures(&self, frame: u64) {
        if !super::metal_texture_classes::enabled() {
            let frames_3d = super::metal_render::three_d_frame_count();
            if frames_3d > 0 && frames_3d.is_multiple_of(super::metal_texture_classes::EVERY_3D) {
                static LAST_CENSUS_3D: AtomicU64 = AtomicU64::new(0);
                if LAST_CENSUS_3D.swap(frames_3d, Ordering::Relaxed) != frames_3d {
                    format_view::log_census_summary(frames_3d, "periodic");
                }
            }
        }
        let start = Instant::now();
        let Ok(_uploads) = self.texture_uploads.try_lock() else { return };
        let Ok(mut refresh) = self.title_refresh.try_lock() else { return };
        let mut uploaded = 0;
        if let Some(worker) = &mut refresh.worker
            && worker.busy
        {
            match worker.completed.try_recv() {
                Ok(staged) => {
                    worker.busy = false;
                    let count;
                    (refresh, count) = self.commit_title_texture_refresh(refresh, staged);
                    uploaded += count;
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => refresh.stop(),
            }
        }
        // The refresh prune: the textures marked evicted since
        // leave their queue slots now (at most `max`, by their handles; no
        // other entry is looked at) rather than at their turn; their holds
        // go to the drop thread after the pass.
        let mut pruned = Vec::new();
        let mut looked = 0;
        let prune_started = Instant::now();
        let prune = super::metal_refresh_prune::Settings::from_env();
        for h in super::metal_refresh_prune::take_pending(prune.max) {
            looked += 1;
            if let Some(t) = refresh.slots.take(h) {
                // As at the head of the queue: its replacement is tracked when it is made.
                t.refresh_tracked.store(false, Ordering::Release);
                t.refresh_handle.store(0, Ordering::Release);
                t.pruned.store(true, Ordering::Release);
                pruned.push(t);
            }
        }
        let mut textures = Vec::new();
        let mut bytes_left = REFRESH_BYTES;
        let count = refresh.tracked_cpu_textures.len();
        // A persistent guest pointer can start writing again at any time.
        // Give dormant candidates a rotating probe without scanning them.
        let active_checks = count.min(REFRESH_CHECKS);
        let probe_idle = frame.is_multiple_of(4) && !refresh.idle_cpu_textures.is_empty();
        for i in 0..active_checks + usize::from(probe_idle) {
            if start.elapsed() >= REFRESH_TIME {
                break;
            }
            let idle = probe_idle && i == 0;
            let queue = if idle { &mut refresh.idle_cpu_textures } else { &mut refresh.tracked_cpu_textures };
            let h = queue.pop_front().expect("bounded by the initial queue lengths");
            // A slot the prune took.
            let Some(t) = refresh.slots.get(h).cloned() else { continue };
            if t.evicted.load(Ordering::Acquire) {
                // Its replacement is tracked when it is made.
                t.refresh_tracked.store(false, Ordering::Release);
                refresh.untrack(h, &t);
                continue;
            }
            if !t.dirty.load(Ordering::Acquire) && t.requested_mip.load(Ordering::Relaxed).max(t.alloc_first_mip) >= t.content().first_mip {
                t.refresh_tracked.store(false, Ordering::Release);
                if !t.keep_refreshing.load(Ordering::Acquire) {
                    refresh.untrack(h, &t);
                    continue;
                }
                t.refresh_tracked.store(true, Ordering::Release);
            }
            let unch = t.unchanged.load(Ordering::Relaxed);
            let last_sampled = t.sampled_refresh_frame.load(Ordering::Relaxed);
            if (last_sampled == 0 || frame.saturating_sub(last_sampled) > 1)
                && (idle || unch < 12 || (frame + (t.memory >> 12) as u64).is_multiple_of(4))
            {
                let requested = t.requested_mip.load(Ordering::Relaxed).max(t.alloc_first_mip);
                let budget = t.mip_bytes.get(requested as usize).copied().unwrap_or(0).min(REFRESH_BYTES);
                if budget > bytes_left {
                    let queue = if idle { &mut refresh.idle_cpu_textures } else { &mut refresh.tracked_cpu_textures };
                    queue.push_front(h);
                    break;
                }
                bytes_left -= budget;
                textures.push(t.clone());
            }
            if unch >= IDLE_AFTER {
                refresh.idle_cpu_textures.push_back(h);
            } else {
                refresh.tracked_cpu_textures.push_back(h);
            }
        }
        let bytes = REFRESH_BYTES - bytes_left;
        if !textures.is_empty() {
            let job = TextureRefreshJob {
                frame, textures,
            };
            let fallback = if let Some(worker) = &mut refresh.worker {
                match worker.jobs.as_ref().unwrap().try_send(job) {
                    Ok(()) => {
                        worker.busy = true;
                        None
                    }
                    Err(mpsc::TrySendError::Full(unsent) | mpsc::TrySendError::Disconnected(unsent)) => Some(unsent),
                }
            } else {
                Some(job)
            };
            // If a worker couldn't start, keep updating textures in place.
            if let Some(job) = fallback {
                let staged = self.stage_title_textures(job);
                let count;
                (refresh, count) = self.commit_title_texture_refresh(refresh, staged);
                uploaded += count;
            }
        }
        let elapsed_us = start.elapsed().as_micros() as u64;
        if elapsed_us > refresh.peak_us {
            refresh.peak_us = elapsed_us;
            if crate::queue::live_stats() || cfg!(feature = "diagnostics") {
                tracing::info!(frame, elapsed_us, candidates = count, idle = refresh.idle_cpu_textures.len(),
                    bytes, uploaded, "Metal: title texture refresh peak");
            }
        }
        if looked != 0 {
            let (queued, live) = (refresh.tracked_cpu_textures.len() + refresh.idle_cpu_textures.len(), refresh.slots.live());
            drop(refresh);
            let (n, bytes, heap_bytes) = (pruned.len(), pruned.iter().map(|t| t.approx_bytes()).sum::<u64>(),
                pruned.iter().map(|t| t.heap_ref.as_ref().map_or(0, HeapRef::size)).sum::<u64>());
            // The queues' holds go on the drop thread: where it was the
            // last, the texture retires there as it would at the head of its
            // queue (`MetalTexture::drop`).
            super::metal_refresh_prune::release(pruned);
            let us = prune_started.elapsed().as_micros() as u64;
            super::metal_refresh_prune::note_pass(us, looked, n, bytes, heap_bytes, queued, live);
        }
    }

    fn stage_title_textures(&self, job: TextureRefreshJob) -> StagedTextures {
        let start = Instant::now();
        let TextureRefreshJob { frame, textures } = job;
        let mut uploads = Vec::new();
        for t in textures {
            if t.evicted.load(Ordering::Acquire) {
                continue;
            }
            let requested = t.requested_mip.load(Ordering::Relaxed).max(t.alloc_first_mip);
            let Some(&bytes) = t.mip_bytes.get(requested as usize) else { continue };
            let Some(_mapping) = crate::watch::title_memory_reading_now(t.memory, bytes as usize) else {
                // Nothing read: as a hole, never vouched for as unchanged.
                note_staged_levels(&t.mip_hole, &t.requested_mip, t.alloc_first_mip, requested, false);
                continue;
            };
            if let Some(upload) = self.stage_texture(&t, requested, true, None, &mut false, None, false) {
                uploads.push(upload);
            } else {
                let unch = t.unchanged.load(Ordering::Relaxed);
                t.unchanged.store((unch + 1).min(IDLE_AFTER), Ordering::Relaxed);
            }
        }
        StagedTextures { frame, uploads, elapsed_us: start.elapsed().as_micros() as u64 }
    }

    fn commit_title_texture_refresh<'a>(
        &'a self,
        refresh: MutexGuard<'a, TitleTextureRefresh>,
        mut staged: StagedTextures,
    ) -> (MutexGuard<'a, TitleTextureRefresh>, usize) {
        // A foreground upload can finish while the worker is staging.
        staged.uploads.retain(|upload| {
            let content = upload.texture.content.lock().unwrap_or_else(|e| e.into_inner());
            !upload.texture.evicted.load(Ordering::Acquire)
                && staged.frame > upload.texture.sampled_refresh_frame.load(Ordering::Relaxed)
                && super::metal_texture_upload_budget::refresh_is_current(
                    (upload.version, upload.generation), (content.published.version, content.validity.generation),
                    upload.first_mip, content.published.first_mip,
                    content.validity.dirty_from(upload.texture.alloc_first_mip) || upload.texture.keep_refreshing.load(Ordering::Acquire),
                )
        });
        if staged.uploads.is_empty() {
            return (refresh, 0);
        }
        let count = staged.uploads.len();
        let bytes = staged.uploads.iter().map(TextureUpload::allocation_len).sum();
        // A failed older upload takes the refresh lock when it retires. Release
        // it before waiting for staging space, while keeping texture_uploads.
        drop(refresh);
        let mut wait = Duration::ZERO;
        let order = side_buffer_order(bytes, &mut wait);
        let asynchronous = bytes <= CAPACITY;
        let committed = self.encode_texture_uploads(&staged.uploads).is_some_and(|cb| if asynchronous {
            self.commit_texture_uploads(cb, &mut staged.uploads, bytes, None, &mut wait)
        } else {
            self.submit_oversized_texture_uploads(cb, &mut staged.uploads, order)
        });
        let refresh = self.title_refresh.lock().unwrap_or_else(|e| e.into_inner());
        (refresh, if committed { count } else { 0 })
    }

    fn upload_allocation(&self, size: usize, refresh: bool) -> Option<SlabSlice<UploadSlab>> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let slabs = if refresh { &REFRESH_SLABS } else { &UPLOAD_SLABS };
        slabs.lock().unwrap_or_else(|e| e.into_inner()).reserve(size, |size| {
            let _pool = victory_metal::Pool::new();
            // SAFETY: this new page-aligned allocation stays mapped until the
            // slab and all of its slice leases have been released.
            let staging = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if staging.is_null() { return None; }
            let memory = UploadMemory(staging);
            let buffer = unsafe { self.device.wrap(staging, size as u64) }.ok()?;
            Some(UploadSlab { buffer, memory })
        })
    }

    /// Detiles the readable part of the requested mip chain. The batch
    /// owns the staging memory until its copies complete.
    /// A first fill at the submission boundary can race a title remap.
    /// Take only the texture's free mapping shards, and never retain them
    /// across staging-budget or GPU waits.
    fn stage_title_texture_now(&self, texture: &Arc<MetalTexture>, first_mip: u32, sampled_frame: Option<u64>, exhausted: &mut bool, partial: Option<&mut PartialRanges>, retry_provisional: bool) -> Option<TextureUpload> {
        use super::metal_frame_profile::{Counter, count, count_us};
        count(Counter::TexStageCalls, 1);
        let _timed = count_us(Counter::TexStageUs);
        let Some(_mapping) = crate::watch::title_memory_reading_now(texture.memory, texture.watched_size as usize) else {
            // Nothing read: as a hole, never vouched for as unchanged.
            note_staged_levels(&texture.mip_hole, &texture.requested_mip, texture.alloc_first_mip, first_mip, false);
            return None;
        };
        self.stage_texture(texture, first_mip, false, sampled_frame, exhausted, partial.filter(|_| sampled_frame.is_none()), retry_provisional)
    }

    fn stage_texture(&self, t: &Arc<MetalTexture>, requested: u32, refresh: bool, sampled_frame: Option<u64>, exhausted: &mut bool, partial: Option<&mut PartialRanges>, retry_provisional: bool) -> Option<TextureUpload> {
        if t.memory == 0 || requested >= t.mips {
            return None;
        }
        if requested < t.alloc_first_mip {
            trim::note_missing_hit("stage_texture", t.alloc_first_mip, requested);
            return None;
        }
        let layout = texture_layout(&t.desc)?;
        let layout = &layout.planes.first()?.layout;
        let needed = layout.bytes_from(requested);
        // The refresh holds a title mapping read guard. Reuse the VM check
        // for routinely polled single-mip textures until their mapping changes.
        let epoch = (refresh && t.refresh_eligible)
            .then(|| crate::watch::range_epoch(t.memory, needed as usize));
        let readable = if epoch == Some(t.refresh_mapped_epoch.load(Ordering::Relaxed)) {
            needed
        } else {
            static CHECK_HOLE: OnceLock<bool> = OnceLock::new();
            let check_hole = retry_provisional && sampled_frame.is_none() && *CHECK_HOLE
                .get_or_init(|| std::env::var_os("VICTORY_METAL_PROBE_MIP_HOLE").is_some_and(|v| v == "1"));
            if check_hole {
                let upper = t.last_mip_hole.load(Ordering::Relaxed);
                if upper < needed && (t.memory as u64).checked_add(upper).is_some_and(|at| hole_still_confirmed(t, needed, at))
                    && no_pending_mips(t, layout, requested, upper)
                {
                    note_staged_levels(&t.mip_hole, &t.requested_mip, t.alloc_first_mip, requested, false);
                    return None;
                }
            }
            let readable = match partial {
                Some(ranges) => ranges.query(t, layout, requested, needed),
                None => Some(victory_metal::chunks::committed_extent(t.memory as u64, needed)),
            };
            let Some(readable) = readable else {
                note_staged_levels(&t.mip_hole, &t.requested_mip, t.alloc_first_mip, requested, false);
                return None;
            };
            if check_hole {
                t.hole_epoch.forget();
                t.last_mip_hole.store(if readable < needed { readable } else { u64::MAX }, Ordering::Relaxed);
            }
            if readable == needed && let Some(epoch) = epoch {
                t.refresh_mapped_epoch.store(epoch, Ordering::Relaxed);
            }
            readable
        };
        // Levels left unreadable keep the slots showing fewer of them out of
        // the index even when `dirty` is clear (a first fill), until a
        // staging of the finest level asked for reads them all.
        note_staged_levels(&t.mip_hole, &t.requested_mip, t.alloc_first_mip, requested, readable >= needed);
        let first_mip = super::metal_detile::readable_mip(layout, requested, readable)?;
        let guard = t.content.lock().unwrap_or_else(|e| e.into_inner());
        let content = guard.published;
        let validity = &guard.validity;
        let generation = validity.generation;
        let dirty = validity.dirty_from(t.alloc_first_mip);
        let keep_refreshing = sampled_frame.is_some() || t.keep_refreshing.load(Ordering::Acquire);
        if first_mip >= content.first_mip && !keep_refreshing && !dirty {
            return None;
        }
        let tiled_size = layout.bytes_from(first_mip);
        // The suffix stays a raw pointer: a targeted snapshot borrows only its
        // planned bands, never a slice the title may be filling meanwhile.
        let guest = t.memory as *const u8;
        // SAFETY: the selected mip suffix lies in verified committed memory.
        let guest_suffix = || unsafe { std::slice::from_raw_parts(guest, tiled_size as usize) };
        // A completed write already identifies the affected mips. Detile only their rows,
        // without scanning or copying the entire BC chain to detect that write again.
        // What a remap check left to upload is a fill, not a write (`remap_refill`).
        let refill = t.remap_refill.load(Ordering::Acquire);
        let targeted = dirty && !keep_refreshing && first_mip >= content.first_mip && !refill;
        let props = format_props(crate::resource::pc_format(t.desc.format) as i32)?;
        let (bw, bh, bytes) = (props.block_width.max(1), props.block_height.max(1), props.block_size_bytes);
        if bytes == 0 {
            return None;
        }
        let w = u64::from(t.desc.width as u32);
        let h = u64::from(texture_height(t.desc.dimension, t.desc.height));
        let d3 = if t.desc.dimension == TEXTURE_3D { u64::from(t.desc.depth_or_array_size.max(1)) } else { 1 };
        // Rows of every subresource, one after the other, in a staging buffer.
        let mut plan = Vec::with_capacity((t.mips.saturating_sub(first_mip).saturating_mul(t.slices)) as usize);
        let mut total = 0u64;
        for slice in 0..t.slices {
            for mip in first_mip..t.mips {
                if !validity.needs_upload(mip, slice, keep_refreshing || first_mip < content.first_mip) { continue; }
                let mw = (w >> mip).max(1).div_ceil(u64::from(bw));
                let mh = (h >> mip).max(1).div_ceil(u64::from(bh));
                let md = (d3 >> mip).max(1);
                let row = mw * u64::from(bytes);
                let image = row * mh;
                plan.push(SubresourceUpload {
                    slice, mip, offset: total, row, image,
                    regions: validity.cpu_regions(mip, slice).map(<[_]>::to_vec),
                    size: [(w >> mip).max(1), (h >> mip).max(1), md],
                });
                total += (image * md).next_multiple_of(256);
            }
        }
        // Whole subresources only: one with GPU-written regions uploads part of it.
        let band_ranges: Vec<_> = if super::metal_remap_keep::records() {
            plan.iter().map(|sub| sub.regions.is_none().then(|| validity.sub_range(sub.mip, sub.slice)).flatten()).collect()
        } else {
            Vec::new()
        };
        // W12-109: a targeted upload leaves this thread only with a snapshot
        // of its planned bands alone (`metal_detile_route`).
        let bands = (targeted && !refresh && !t.refresh_on_sample && layout.desc.swizzle.0 != 0
            && super::metal_detile_route::targeted_defer())
            .then(|| validity.isolated_bands(&plan.iter().map(|sub| (sub.mip, sub.slice)).collect::<Vec<_>>()))
            .flatten();
        drop(guard);
        if plan.is_empty() { return None; }
        let banded_len = bands.as_deref().and_then(|bands| {
            super::metal_detile_route::banded_len(bands, plan.iter().map(|sub| layout.bytes_from(sub.mip)), tiled_size)
        });
        // A queued detile must read the captured guest bytes even if the title
        // reuses or unmaps those pages before Metal executes the command buffer.
        let linear_size = total.next_multiple_of(64 << 10);
        let snapshot_len = banded_len.unwrap_or(tiled_size);
        let size_with_tiled = (linear_size + snapshot_len).next_multiple_of(64 << 10);
        let mut params = Vec::new();
        let mut tiled_offset = None;
        // W12-109: which detiler (`metal_detile_route`).
        let route = super::metal_detile_route::RouteIn {
            refresh, targeted, banded: banded_len.is_some(),
            fits: size_with_tiled <= CAPACITY, snapshot_size: snapshot_len, gpu_min_bytes: super::metal_detile_route::gpu_min_bytes(),
            swizzled: layout.desc.swizzle.0 != 0, threads: super::metal_parallel::threads(),
        };
        if route.gpu() {
            // The kernel writes tight rows: only where they are the rows the blit copies.
            params = plan.iter().map(|sub| super::metal_detile::kernel_params(layout, sub.mip, sub.slice)
                .filter(|_| super::metal_detile_route::kernel_footprint_matches(layout, sub.mip, sub.row, sub.image, sub.size[2])))
                .collect();
            // The detiler compiles on first use: only for an upload it detiles.
            if params.iter().any(Option::is_some) && self.detiler().is_some() {
                tiled_offset = Some(linear_size);
            } else {
                params.clear();
            }
        }
        // Bound textures the GPU does not detile are detiled from the same
        // snapshot when the batch is flushed, several at a time.
        let mut defer = route.defer((0..plan.len()).any(|i| !params.get(i).is_some_and(Option::is_some)));
        let mut deferred = tiled_offset.is_some() || defer;
        let mut snapshot_at = (deferred || t.refresh_on_sample).then_some(linear_size);
        let size = snapshot_at.map_or(linear_size, |_| size_with_tiled) as usize;
        // Check linear planes in place so a repeated video frame needs no copy.
        // Hash their captured bytes again when an upload is needed.
        use super::metal_frame_profile::{Counter, count};
        use super::metal_texture_upload_budget::{StageHashFacts, stage_hashes, stage_unchanged};
        let comparable = keep_refreshing || t.refresh_eligible;
        let hashes = stage_hashes(skip_dead_hash(), StageHashFacts {
            snapshot: snapshot_at.is_some(), deferred, targeted, comparable,
            could_match: !dirty && first_mip == content.first_mip && content.hash != 0,
            changed_last: t.stage_changed.load(Ordering::Relaxed),
        });
        let hashed = |kib: u64| {
            count(Counter::TexStageHashedKib, kib);
            if comparable { count(Counter::TexStageHashedKibComparable, kib); }
        };
        let mut direct_hash = (!deferred).then(|| if hashes.in_place {
            hashed(tiled_size >> 10);
            let _timed = count_hash_us();
            xxhash_rust::xxh3::xxh3_64(guest_suffix()).max(1)
        } else {
            0
        });
        if direct_hash.is_some_and(|hash| stage_unchanged(dirty, first_mip, content.first_mip, content.hash, hash)) {
            count(Counter::TexStageUnchanged, 1);
            t.stage_changed.store(false, Ordering::Relaxed);
            if let Some(frame) = sampled_frame { t.sampled_refresh_frame.store(frame, Ordering::Relaxed); }
            return None;
        }
        let mut allocation = self.upload_allocation(size, refresh);
        if allocation.is_none() && targeted && deferred {
            // No room for the banded snapshot: detile inline from the guest
            // bytes into the linear rows alone, as with the lever off.
            params.clear();
            tiled_offset = None;
            (defer, deferred, snapshot_at, direct_hash) = (false, false, None, Some(0));
            allocation = self.upload_allocation(linear_size as usize, refresh);
        }
        let Some(allocation) = allocation else {
            *exhausted = true;
            return None;
        };
        let mut allocation = UploadAllocation(allocation);
        let (linear, snapshot) = allocation.bytes_mut().split_at_mut(linear_size as usize);
        let (tiled, hash) = if snapshot_at.is_some() {
            let snapshot = &mut snapshot[..snapshot_len as usize];
            if let Some(bands) = bands.as_deref().filter(|_| targeted && deferred) {
                // Only the planned bands, at their offsets: the detile reads
                // nothing else, and another mip may be filling right now.
                // The hash stays 0 (unknown), as inline.
                for band in bands {
                    let band = band.start as usize..band.end as usize;
                    // SAFETY: `banded_len` bounds every band by the committed suffix.
                    let src = unsafe { std::slice::from_raw_parts(guest.add(band.start), band.len()) };
                    snapshot[band].copy_from_slice(src);
                }
                (&*snapshot, 0)
            } else {
                let hash = if hashes.snapshot {
                    hashed(tiled_size >> 10);
                    let _timed = count_hash_us();
                    snapshot_hash(guest_suffix(), snapshot, xxhash_rust::xxh3::xxh3_64)
                } else {
                    snapshot.copy_from_slice(guest_suffix());
                    0
                };
                if stage_unchanged(dirty, first_mip, content.first_mip, content.hash, hash) {
                    count(Counter::TexStageUnchanged, 1);
                    t.stage_changed.store(false, Ordering::Relaxed);
                    if let Some(frame) = sampled_frame { t.sampled_refresh_frame.store(frame, Ordering::Relaxed); }
                    return None;
                }
                (&*snapshot, hash)
            }
        } else {
            (guest_suffix(), direct_hash.expect("an immediate upload decides its hash in place"))
        };
        t.stage_changed.store(true, Ordering::Relaxed);
        let cpu_detile = defer.then(|| CpuDetile { layout: layout.clone(), snapshot: linear_size as usize, len: tiled.len() });
        if !defer {
            let parallel_mode = super::metal_detile_parallel::mode();
            if parallel_mode.enabled() {
                let subs: Vec<super::metal_detile_parallel::SubresourceDesc> = plan.iter().enumerate()
                    .filter(|(i, _)| !params.get(*i).is_some_and(Option::is_some))
                    .map(|(_, sub)| super::metal_detile_parallel::SubresourceDesc {
                        mip: sub.mip,
                        slice: sub.slice,
                        offset: sub.offset as usize,
                        row_pitch: sub.row as usize,
                        image_pitch: sub.image as usize,
                        depth: sub.size[2] as u32,
                    })
                    .collect();
                let shadow_copy;
                let src = if snapshot_at.is_none() && parallel_mode == super::metal_detile_parallel::Mode::Shadow {
                    shadow_copy = tiled.to_vec();
                    shadow_copy.as_slice()
                } else {
                    tiled
                };
                if !super::metal_detile_parallel::detile_upload_with_mode(parallel_mode, layout, src, linear, &subs) {
                    return None;
                }
            } else {
                for (i, sub) in plan.iter().enumerate() {
                    if params.get(i).is_some_and(Option::is_some) {
                        continue;
                    }
                    let end = (sub.offset + sub.image * sub.size[2]) as usize;
                    layout.detile(tiled, sub.mip, sub.slice, &mut linear[sub.offset as usize..end], sub.row as usize, sub.image as usize).ok()?;
                }
            }
        }
        if refill {
            t.remap_refill.store(false, Ordering::Release);
        }
        let band_sums = band_ranges.into_iter().map(|range| {
            range.filter(|r| r.end <= tiled.len() as u64)
                .map_or(0, |r| super::metal_remap_keep::band_hash(&tiled[r.start as usize..r.end as usize]))
        }).collect();
        Some(TextureUpload {
            texture: t.clone(), hash, first_mip, allocation: Some(allocation), regrow_copy: None,
            subresources: plan, tiled_offset, params, version: content.version,
            cpu_detile, detiled: true, generation, zero_baseline: false, sampled_frame, band_sums,
        })
    }

    /// A placed SRV can reinterpret a GPU-written texture at the same guest
    /// address. Lighting probes store packed RGB9E5 in an R32_UINT UAV and
    /// read those same bits through an RGB9E5 SRV.
    fn aliased_color_target(
        &self,
        resource: This,
        words: Option<&[u32]>,
    ) -> Option<(Arc<MetalTexture>, WMTPixelFormat)> {
        let wanted = match words.and_then(|w| w.first().copied()).filter(|&format| format != 0) {
            Some(format) => format,
            None => texture_memory(resource)?.1.format,
        };
        let own = pixel_format(wanted)?;
        // A B5G5R5A1 view of the RGBA8 stand-in reads its storage as RGBA8.
        let packed = crate::resource::pc_format(wanted) as i32 == dx::B5G5R5A1_UNORM;
        let format_of = |target: &MetalTexture| if packed && target.packed_stand_in { target.pixel } else { own };
        let mode = format_view::lossless_mode();
        let target = crate::resource::find_alias(resource, |source| {
            let target = self.textures.lock().unwrap_or_else(|e| e.into_inner())
                .get(&(source as usize))?.clone()?;
            let resolved = if mode == format_view::LosslessMode::SampledTargets {
                metal_view_format(&target, wanted, 0)
            } else {
                view_format(&target, wanted, 0)
            };
            (resolved == format_of(&target)).then_some(target)
        })?;
        let format = format_of(&target);
        tracing::debug!(
            source = target.texture.handle(), backing = target.pixel.0, view = format.0,
            "Metal placed SRV shares its color target's storage"
        );
        Some((target, format))
    }

    /// Look up an already-published view without changing the descriptor or staging an upload.
    pub(super) fn probe_texture(&self, descriptor: crate::descriptor::View, id: u64) -> Option<ProbeTexture> {
        use crate::descriptor::View;
        let descriptor = crate::descriptor::host::placed_texture(&descriptor).unwrap_or(descriptor);
        let (res, alias) = match descriptor {
            View::Shader(r, words) if r != 0 =>
                (r as This, self.aliased_color_target(r as This, words.as_ref().map(|w| w.as_slice()))),
            View::Unordered(r, _, _) if r != 0 => (r as This, None),
            _ => return None,
        };
        let backing = alias.map(|(texture, _)| texture).or_else(|| {
            self.textures.lock().unwrap_or_else(|e| e.into_inner()).get(&(res as usize)).cloned().flatten()
        })?;
        if backing.gpu_id.get() == Some(&id) {
            let (format, type_, alloc_first, metal_mips, slices) = (
                backing.pixel,
                backing.type_,
                backing.alloc_first_mip as u16,
                backing.metal_mips() as u16,
                backing.slices,
            );
            return Some(ProbeTexture {
                backing, view: None, format, type_, levels: (alloc_first, metal_mips), slices: (0, slices as u16),
                swizzle: IDENTITY_SWIZZLE.map(WMTTextureSwizzle),
            });
        }
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        let (key, (view, _)) = views.entries(backing.texture.handle()).find(|(_, (_, found))| *found == id)?;
        let levels = (key.levels.0.saturating_add(backing.alloc_first_mip as u16), key.levels.1);
        Some(ProbeTexture {
            backing, view: Some(view.clone()), format: key.format, type_: key.type_,
            levels, slices: key.slices, swizzle: key.swizzle,
        })
    }

    /// What a render target view of `t` that names DXGI format `named`
    /// (0: none) draws through instead of `t` itself, and in which format:
    /// a view of the whole texture in its sRGB twin, when the view names
    /// that (`metal_rtv_format`). `None`: the texture, in its own format.
    pub(crate) fn rtv_format_view(&self, t: &MetalTexture, named: u32) -> Option<(sys::obj_handle_t, WMTPixelFormat)> {
        let format = WMTPixelFormat(super::metal_rtv_format::twin_format(t.pixel.0, named)?);
        t.note_rt_view(format, IDENTITY_SWIZZLE);
        let view = (*t.rtv_twin.get_or_init(|| self.whole_view(t, format, t.mips, "render target view")))?;
        Some((view, format))
    }

    /// The texture a rectangle clear of `target` draws into: its format view
    /// ([`super::metal_render::MetalTargetRef::format_view`], a whole-texture
    /// view the view cache keeps alive), else the texture itself.
    pub(crate) fn clear_attachment<'a>(target: &'a super::metal_render::MetalTargetRef) -> std::borrow::Cow<'a, Texture> {
        let t = &target.texture;
        let view = target.format_view.and_then(|(view, format)| {
            let object = victory_metal::Object::retain(view)?;
            Some(Texture::view_of(&t.texture, object, format, t.type_, (0, t.mips as u16), (0, t.slices as u16)))
        });
        view.map_or(std::borrow::Cow::Borrowed(&t.texture), std::borrow::Cow::Owned)
    }

    /// How a copy of `size` texels from `src` to `dst` reaches matching Metal
    /// formats, for R32 or RG32 storages of another format
    /// ([`format_view::copy_needs_cast`]: an R32_TYPELESS UAV is `R32Uint`, a
    /// read-only one `R32Float`; likewise RG32 with native 64-bit atomics). A format view of one side when either takes
    /// one (the view cache keeps each alive; the op holds it past a batched
    /// blit), else a private staging buffer the raw texels pass
    /// through ([`CopyCast::ViaBuffer`]). `None`: the copy is dropped, never
    /// blitted between mismatched formats (a multisampled texture, a buffer
    /// Metal refused).
    pub(crate) fn copy_cast(&self, src: &MetalTexture, dst: &MetalTexture, size: [u64; 3]) -> Option<CopyCast> {
        let plan = format_view::copy_cast_plan(src.pixel.0, dst.pixel.0, src.format_views, dst.format_views);
        if plan == format_view::CopyCastPlan::Direct {
            return Some(CopyCast::Direct);
        }
        // Only a texture made with PixelFormatView: an upgrade would view a
        // texture other than the one the copy names.
        let view = |t: &MetalTexture, format: WMTPixelFormat, site| {
            let handle = t.format_views.then(|| self.whole_view(t, format, t.metal_mips(), site)).flatten()?;
            Some(Texture::view_of(&t.texture, victory_metal::Object::retain(handle)?, format, t.type_, (0, t.metal_mips() as u16), (0, t.slices as u16)))
        };
        if plan == format_view::CopyCastPlan::View {
            if let Some(source) = view(src, dst.pixel, "copy source") {
                return Some(CopyCast::View(Box::new([Some(source), None])));
            }
            if let Some(destination) = view(dst, src.pixel, "copy destination") {
                return Some(CopyCast::View(Box::new([None, Some(destination)])));
            }
        }
        // Every R32 storage is 4 bytes a texel, every RG32 one 8.
        let texel = format_view::cast_family(src.pixel.0).unwrap_or(4);
        let refuse = |reason: &str| {
            tracing::warn!(reason, src = src.pixel.0, dst = dst.pixel.0, ?size, "Metal: R32/RG32 cast copy dropped");
            None
        };
        if src.desc.sample_count > 1 || dst.desc.sample_count > 1 {
            return refuse("multisampled");
        }
        let Some((bytes_per_row, bytes_per_image, len)) = cast_staging_layout(size, texel) else { return refuse("staging size") };
        match self.device.private_buffer(len) {
            Ok(staging) => Some(CopyCast::ViaBuffer { staging, bytes_per_row, bytes_per_image }),
            Err(error) => refuse(&error.to_string()),
        }
    }

    /// A view of all of `t` (`mips` levels, every slice, its own type) in
    /// `format`, from the view cache or made into it: one per allocation and
    /// format, shared with sampled views of the whole texture in that format.
    fn whole_view(&self, t: &MetalTexture, format: WMTPixelFormat, mips: u32, site: &'static str) -> Option<sys::obj_handle_t> {
        let twin = super::metal_rtv_format::TwinKey::whole(format.0, t.type_.0, mips, t.slices);
        let warn = |reason: &str| tracing::warn!(
            reason, site, format = t.desc.format, pixel = t.pixel.0, view = format.0,
            width = t.desc.width, height = t.desc.height,
            "Metal: no format view of the texture, used in its own format"
        );
        // Metal makes a view in the sRGB twin without PixelFormatView.
        if !t.view_allowed(format, site) {
            warn("view refused");
            return None;
        }
        let key = TextureViewKey {
            format,
            type_: WMTTextureType(twin.type_),
            levels: twin.levels,
            slices: twin.slices,
            swizzle: IDENTITY_SWIZZLE.map(WMTTextureSwizzle),
        };
        let mut texture = t.texture.handle();
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((view, _)) = views.get(texture, &key) {
            return Some(view.handle());
        }
        let _pool = victory_metal::Pool::unless_native();
        let [r, g, b, a] = key.swizzle;
        let mut id = 0;
        // SAFETY: a live texture; the view is kept in the cache.
        let mut raw = unsafe {
            sys::MTLTexture_newTextureView(
                texture, key.format, key.type_, key.levels.0, key.levels.1,
                key.slices.0, key.slices.1, WMTTextureSwizzleChannels { r, g, b, a }, &mut id,
            )
        };
        if raw == 0
            && format_view::lossless_mode() == format_view::LosslessMode::SampledTargets
            && !t.format_views
        {
            drop(views);
            if let Some(upgraded) = self.upgrade_texture_by_resource_key(t.resource_key, site, format) {
                texture = upgraded.texture.handle();
                views = self.views.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((view, _)) = views.get(texture, &key) {
                    return Some(view.handle());
                }
                id = 0;
                // SAFETY: upgraded live texture with PixelFormatView; the view is kept in the cache.
                raw = unsafe {
                    sys::MTLTexture_newTextureView(
                        texture, key.format, key.type_, key.levels.0, key.levels.1,
                        key.slices.0, key.slices.1, WMTTextureSwizzleChannels { r, g, b, a }, &mut id,
                    )
                };
            } else {
                warn("newTextureView failed");
                return None;
            }
        }
        let Some(view) = victory_metal::Object::adopt_with_gpu_resource_id(raw, id) else {
            warn("newTextureView failed");
            return None;
        };
        // Sampled views found in the cache need its ID.
        if id == 0 {
            id = view.gpu_resource_id();
        }
        if id == 0 {
            warn("no gpuResourceID");
            return None;
        }
        let handle = view.handle();
        views.insert(texture, key, (view, id));
        tracing::info!(
            format = t.desc.format, pixel = t.pixel.0, view = format.0, width = t.desc.width,
            height = t.desc.height, mips = t.mips, slices = t.slices, site,
            "Metal: whole-texture format view made"
        );
        Some(handle)
    }

    /// The entry of a texture view: `words` is the D3D12 SRV (or, with
    /// `unordered`, UAV) description, or `None` for the whole texture.
    pub(crate) fn texture_entry(
        &self,
        r: This,
        words: Option<&[u32]>,
        unordered: bool,
        uploads: &mut TextureUploads<'_>,
    ) -> Option<DescriptorEntry> {
        self.texture_entry_with_heaps(r, words, unordered, uploads, None, false)
    }

    /// [`Self::texture_entry`] for a caller holding the descriptor heaps
    /// lock (or running an off-lock boundary pre-pass with `defer_format_upgrade = true`),
    /// which lends their views to allocations made here and defers GPU-copy
    /// `PixelFormatView` upgrades into `LATE_UPGRADES`.
    pub(super) fn texture_entry_with_heaps(
        &self,
        r: This,
        words: Option<&[u32]>,
        unordered: bool,
        uploads: &mut TextureUploads<'_>,
        mut heaps: Option<&mut super::metal::HeapViews>,
        defer_format_upgrade: bool,
    ) -> Option<DescriptorEntry> {
        if r.is_null() {
            return self.null_texture(words, unordered);
        }
        let initial_srv_mip = (!unordered).then(|| words.map_or(Some(0), srv_most_detailed_mip)).flatten();
        let initial_first_mip = initial_srv_mip.unwrap_or(0);
        trim::begin_view_lookup();
        if let Some(first) = initial_srv_mip {
            crate::resource::trim_state(r).note_view(first);
        }
        let reason = if unordered { RegrowReason::RtvDsvUav } else { RegrowReason::View };
        let (mut t, alias_format) = match (!unordered).then(|| self.aliased_color_target(r, words)).flatten() {
            Some((texture, format)) => (texture, Some(format)),
            None => (self.texture_for_unfilled(r, initial_first_mip, heaps.as_deref_mut(), reason, uploads)?, None),
        };
        let (requested_format, type_, levels, slices, mapping, min_lod) = match words {
            None => (alias_format.unwrap_or_else(|| t.default_view_pixel()), t.type_, (0, if unordered { 1 } else { t.mips }), (0, t.slices), DEFAULT_COMPONENT_MAPPING, 0.0),
            Some(w) => {
                let Some(v) = (if unordered { uav_view(w) } else { srv_view(w, t.mips) }) else {
                    fail(if unordered { "UAV description" } else { "SRV description" }, Some(&t.desc), Some(w));
                    return None;
                };
                let format = alias_format.unwrap_or_else(|| metal_view_format(&t, w[0], view_plane(w, unordered)));
                (format, WMTTextureType(v.type_ as u32), v.levels, v.slices, v.mapping, v.min_lod)
            }
        };
        let (levels, mut min_lod) = view_mips(levels, t.mips, min_lod);
        if !unordered && levels.0 != initial_first_mip {
            crate::resource::trim_state(r).note_view(levels.0);
        }
        if levels.0 < t.alloc_first_mip {
            (t, _) = self.regrow_texture(r, &t, levels.0, heaps.as_deref_mut(), reason, true, uploads)?;
        }
        if t.held_regrow {
            // Its slots are held ([`HeldRegrow`]): a view a texture it
            // replaced can show is made of the coarsest such, and encoded
            // again with them. Slots are written in place, and submissions
            // committed before the copy read what they named: the cached
            // texture or, for a finer view, its pending replacement.
            if !unordered && alias_format.is_none() {
                loop {
                    let sources = t.held_sources();
                    let Some(at) = trim::held_view_source(levels.0, sources.iter().map(|s| s.alloc_first_mip)) else { break };
                    if at > 0 && t.fill_wait().is_some() {
                        trim::note_held_pending_cell(super::metal_render::recording_frame());
                    }
                    t = Arc::clone(&sources[at]);
                }
            }
            // Any other but the regrow's own view (this lookup made it, here
            // or in `texture_for_unfilled`), while a submission committed
            // before its copy runs: expected none.
            if t.held_regrow && t.fill_wait().is_some() && trim::foreign_held_cell(Arc::as_ptr(&t) as usize) {
                trim::note_held_unfilled_cell(super::metal_render::recording_frame());
            }
        } else if t.regrow_unfilled() {
            // Only views needing its finer levels get it; their submission
            // is committed after the copy (`PendingRegrow`).
            trim::note_pending_view(super::metal_render::recording_frame());
        }
        let slices = (slices.0.min(t.slices - 1), slices.1.min(t.slices - slices.0.min(t.slices - 1)).max(1));
        let type_ = view_type(&t, type_, slices.1);
        // The SRV format the title asked for picks the stencil plane's channel.
        let view_wanted = if unordered { 0 } else { words.map_or(0, |w| w[0]) };
        let requested_swizzle = view_swizzle(requested_format.0, view_wanted, mapping);
        t.note_rt_view(requested_format, requested_swizzle);
        let depth_uav = unordered && t.desc.flags & DEPTH != 0;
        let mode = format_view::lossless_mode();
        let format = if depth_uav {
            requested_format
        } else if mode == format_view::LosslessMode::SampledTargets {
            let plan = format_view::view_plan(mode, t.format_views, t.pixel.0, requested_format.0, requested_swizzle);
            if plan == format_view::ViewPlan::Recreate {
                let site = if alias_format.is_some() {
                    "placed alias texture view"
                } else if unordered {
                    "UAV texture view"
                } else {
                    "SRV texture view"
                };
                match self.upgrade_texture_format_views(&t, site, requested_format, heaps.as_deref_mut(), Some(uploads), levels.0, defer_format_upgrade) {
                    Some(upgraded) => {
                        t = upgraded;
                        requested_format
                    }
                    None => {
                        if requested_swizzle != IDENTITY_SWIZZLE
                            || requested_format.0 & WMTPixelFormat::WMTPixelFormatCustomSwizzle.0 != 0
                        {
                            fail("late PixelFormatView upgrade failed for swizzled view", Some(&t.desc), words);
                            return None;
                        }
                        // A stencil view of depth storage in its own format
                        // would read depth as stencil.
                        if !format_view::late_recreate_allowed(t.desc.flags, t.pixel.0) {
                            fail("late PixelFormatView upgrade refused for depth storage", Some(&t.desc), words);
                            return None;
                        }
                        t.pixel
                    }
                }
            } else {
                requested_format
            }
        } else if alias_format.is_some() || t.view_allowed_conservative(requested_format, "texture view") {
            requested_format
        } else {
            t.pixel
        };
        // The levels the Metal view spans: `levels`, or only the filled ones
        // of a partly filled view (`VICTORY_METAL_COARSER_SLICE_VIEW=1`).
        // The view cache key is made of these, so the sliced view and the
        // whole one, served once every level is in, are cached apart.
        let mut view_levels = levels;
        if !unordered {
            uploads.add(&t, levels.0);
            // A sampled view of a title-filled texture shows only the levels
            // whose bytes are in: the others hold what the memory held
            // (VI-BR-PORT 44ead3c). Finer levels are clamped off, and a view
            // of none of them is a null texture until they are in.
            //
            // A placed alias view (`alias_format`) is skipped: it names a
            // render target found by `aliased_color_target`, which the GPU
            // writes and the title never uploads, so it has no `filled`
            // levels to clamp to (and no `memory` of its own here).
            if t.memory != 0 && alias_format.is_none() {
                let filled = if t.fully_uploaded.load(Ordering::Acquire) { levels.0 } else {
                    t.content.lock().unwrap_or_else(|e| e.into_inner()).validity.filled_from(levels, slices)
                };
                let block_compressed =
                    format_props(crate::resource::pc_format(t.desc.format) as i32).is_some_and(|p| p.compressed);
                let coarser = coarser_view_for(coarser_view(), type_.0, block_compressed);
                match shown_levels(coarser, levels, min_lod, filled) {
                    Shown::All => {}
                    shown => {
                        t.provisional.store(true, Ordering::Release);
                        uploads.provisional = true;
                        let generation = t.content.lock().unwrap_or_else(|e| e.into_inner()).validity.generation;
                        uploads.provisional_token = Some(ProvisionalToken {
                            texture: Arc::downgrade(&t), levels, slices, filled, generation, observed: UNOBSERVED,
                            null_pending: None,
                        });
                        match (shown, coarser) {
                            (Shown::Coarser(lod), CoarserView::Off) => min_lod = lod,
                            (Shown::Coarser(_), CoarserView::Slice) => {
                                // Apple's compiler drops `min_lod` on implicit
                                // LOD samples: the view itself starts at the
                                // finest filled level instead.
                                let (sliced, lod) = coarser_slice(levels, min_lod, filled)
                                    .expect("a Coarser view of the levels it spans slices");
                                note_coarser_view(CoarserView::Slice, levels, sliced);
                                view_levels = sliced;
                                min_lod = lod;
                            }
                            (Shown::Coarser(lod), CoarserView::Null) => {
                                // A null of the view's own type: one the title
                                // described, as `Shown::Nothing`, else the
                                // resource's.
                                let shape = match words {
                                    Some(w) => null_shape(Some(w), false),
                                    None => null_shape_of_view(type_, t.desc.format),
                                };
                                // Never made here: the heaps lock may be held.
                                // Read before the miss: a null published after
                                // it moves the count past `published`.
                                let published = NULLS_PUBLISHED.load(Ordering::Acquire);
                                if let Some(entry) = self.cached_null(shape) {
                                    note_coarser_view(CoarserView::Null, levels, (0, 0));
                                    SHOWN_NOTHING.set(Some(super::metal_picture::null_view_kind(type_.0)));
                                    return Some(entry);
                                }
                                WANTED_NULLS.lock().unwrap_or_else(|e| e.into_inner()).want(shape);
                                if let Some(token) = &mut uploads.provisional_token {
                                    token.null_pending = Some(published);
                                }
                                // `=off` until it is made; the physical range
                                // may put `lod` under the view's own `min_lod`.
                                min_lod = min_lod.max(lod);
                            }
                            _ => {
                                SHOWN_NOTHING.set(Some(super::metal_picture::null_view_kind(type_.0)));
                                return self.null_texture(words, false);
                            }
                        }
                    }
                }
            }
        } else if t.has_regrow_src() {
            uploads.add(&t, 0);
        }
        let Some((metal_levels, identity_levels)) = trim::metal_view_levels(view_levels, t.alloc_first_mip, t.mips) else {
            trim::note_missing_hit("texture_entry", t.alloc_first_mip, levels.0);
            return None;
        };
        let swizzle = view_swizzle(format.0, view_wanted, mapping);
        if mode != format_view::LosslessMode::SampledTargets && swizzle != IDENTITY_SWIZZLE && !t.format_views {
            format_view::learn(made_as(&t.desc, t.pixel));
            fail("swizzled view of texture without PixelFormatView", Some(&t.desc), words);
            return None;
        }
        if !depth_uav && format == t.pixel && type_ == t.type_
            && identity_levels && slices == (0, t.slices)
            && format.0 & WMTPixelFormat::WMTPixelFormatCustomSwizzle.0 == 0
            && swizzle == IDENTITY_SWIZZLE
        {
            let id = *t.gpu_id.get_or_init(|| t.texture.gpu_resource_id());
            if id != 0 {
                self.remember_depth_view(id, &t, format, type_, None, view_levels, slices);
                self.remember_writeback_view(id, &t, unordered, levels.0, slices);
                let oob_meta = if super::metal_direct_msl::tex_read_opt_is_hw() {
                    srv_oob_meta_hi(format.0, swizzle, unordered)
                } else {
                    0
                };
                return Some(DescriptorEntry::texture(id, min_lod, oob_meta));
            }
        }
        let mut planes = depth_uav.then(|| t.depth_uavs.lock().unwrap_or_else(|e| e.into_inner()));
        let mut depth_plane = None;
        let (mut texture, format) = if let Some(planes) = &mut planes {
            let wanted = words.map_or(0, |w| w[0]);
            let Some((index, format)) = depth_uav_format(&t, wanted) else {
                fail("unsupported depth UAV format or shape", Some(&t.desc), words);
                return None;
            };
            if !super::metal::mode().renders() {
                return None;
            }
            let plane = &mut planes[index];
            if plane.is_none() {
                *plane = DepthUavPlane::new(self, &t, index, heaps.as_deref_mut());
                if plane.is_some() {
                    // A new plane is dirty (`DepthPlaneState::with_extent`).
                    if super::metal_depth_sync::dirty_textures::tracking() {
                        super::metal_depth_sync::dirty_textures::track(&t.depth_dirty, t.texture.handle(), true);
                    } else {
                        t.depth_dirty.store(true, Ordering::Release);
                    }
                    // ...and dirty toward the shadow side (`DepthPlaneState::shadow_dirty`).
                    if super::metal_depth_sync::dir_flags() != super::metal_depth_sync::DirFlags::Off {
                        t.depth_shadow_dirty.store(true, Ordering::Release);
                    }
                    // A new shadow can need a copy a clean request did not.
                    super::metal_depth_sync::depth_state_changed();
                }
            }
            let Some(plane) = plane else {
                fail("depth UAV backing allocation failed", Some(&t.desc), words);
                return None;
            };
            let handle = plane.texture.handle();
            depth_plane = Some(index);
            (handle, format)
        } else {
            (t.texture.handle(), format)
        };
        let key = TextureViewKey {
            format,
            type_,
            levels: (metal_levels.0 as u16, metal_levels.1 as u16),
            slices: (slices.0 as u16, slices.1 as u16),
            swizzle: swizzle.map(WMTTextureSwizzle),
        };
        let mut upgraded_t = None;
        let id = {
            let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            match views.get(texture, &key).map(|view| view.1) {
                Some(id) => id,
                None => {
                    let _pool = victory_metal::Pool::unless_native();
                    let [r, g, b, a] = key.swizzle;
                    let swizzle_channels = WMTTextureSwizzleChannels { r, g, b, a };
                    let mut id = 0;
                    // SAFETY: a live texture; the view is kept in the cache.
                    let mut raw = unsafe {
                        sys::MTLTexture_newTextureView(
                            texture, key.format, key.type_, key.levels.0, key.levels.1,
                            key.slices.0, key.slices.1, swizzle_channels, &mut id,
                        )
                    };
                    let mut cached_id = None;
                    if raw == 0
                        && !depth_uav
                        && mode == format_view::LosslessMode::SampledTargets
                        && !t.format_views
                    {
                        drop(views);
                        if let Some(upgraded) = self.upgrade_texture_format_views(
                            &t,
                            "texture view (newTextureView fallback)",
                            format,
                            heaps,
                            Some(uploads),
                            levels.0,
                            defer_format_upgrade,
                        ) {
                            texture = upgraded.texture.handle();
                            upgraded_t = Some(upgraded);
                            views = self.views.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(cached) = views.get(texture, &key).map(|view| view.1) {
                                cached_id = Some(cached);
                            } else {
                                id = 0;
                                // SAFETY: upgraded live texture with PixelFormatView; view is kept in the cache.
                                raw = unsafe {
                                    sys::MTLTexture_newTextureView(
                                        texture, key.format, key.type_, key.levels.0, key.levels.1,
                                        key.slices.0, key.slices.1, swizzle_channels, &mut id,
                                    )
                                };
                            }
                        } else {
                            fail("newTextureView failed", Some(&t.desc), words);
                            return None;
                        }
                    }
                    if let Some(cached) = cached_id {
                        cached
                    } else {
                        // The view keeps the ID its creating call returned (0:
                        // asked of the bridge on first use).
                        let Some(view) = victory_metal::Object::adopt_with_gpu_resource_id(raw, id) else {
                            fail("newTextureView failed", Some(&t.desc), words);
                            return None;
                        };
                        if id == 0 {
                            id = view.gpu_resource_id();
                        }
                        if id == 0 {
                            fail("no gpuResourceID", Some(&t.desc), words);
                            return None;
                        }
                        views.insert(texture, key, (view, id));
                        id
                    }
                }
            }
        };
        drop(planes);
        if let Some(upgraded) = upgraded_t {
            t = upgraded;
        }
        self.remember_depth_view(id, &t, format, type_, depth_plane, view_levels, slices);
        self.remember_writeback_view(id, &t, unordered, levels.0, slices);
        let oob_meta = if super::metal_direct_msl::tex_read_opt_is_hw() {
            srv_oob_meta_hi(format.0, swizzle, unordered)
        } else {
            0
        };
        Some(DescriptorEntry::texture(id, min_lod, oob_meta))
    }

    fn remember_writeback_view(
        &self,
        id: u64,
        texture: &Arc<MetalTexture>,
        unordered: bool,
        mip: u32,
        slices: (u32, u32),
    ) {
        if unordered && texture.writeback.is_some() {
            self.writeback_views.insert_with(id, || super::metal_writeback::View {
                texture: Arc::clone(texture), mip, slices,
            });
        }
    }

    /// The title released texture resource `resource`: its host texture
    /// goes from the cache, and the depth and writeback views that hold it
    /// go with it (each held an `Arc<MetalTexture>` until the backend ended).
    pub(crate) fn forget_texture(&self, resource: usize) {
        self.texture_denials.lock().unwrap_or_else(|e| e.into_inner()).forget(resource);
        super::metal_tex_evict::note_forgotten(resource);
        let removed = {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            // Under `textures`, so a pre-pass publish sees it (VICTORY_METAL_TEX_OFFLOCK_ALLOC).
            super::metal_texture_offlock::note_forgotten(resource);
            textures.remove(&resource)
        };
        let Some(texture) = removed.flatten() else {
            return;
        };
        texture.evicted.store(true, Ordering::Release);
        if texture.remap_kept.swap(false, Ordering::AcqRel) {
            kept().take_if(resource, |held| std::ptr::eq(held.as_ptr(), Arc::as_ptr(&texture)));
        }
        super::metal_refresh_prune::note_evicted(texture.refresh_handle.load(Ordering::Acquire));
        if let Some(address) = texture.alias_address {
            self.changed_color_targets.insert(address as u64);
        }
        let mut ids = Vec::new();
        if texture.writeback.is_some() {
            ids.extend(self.writeback_views.extract_if(|view| Arc::ptr_eq(&view.texture, &texture)));
        }
        if texture.tracks_depth_views() {
            ids.extend(self.depth_views.extract_if(|view| view.names(&texture)));
        }
        if !ids.is_empty() {
            let forgotten = ids.len() + self.forget_heap_views(&texture, &ids);
            tracing::trace!(forgotten, "Metal: released texture's views forgotten");
        }
    }

    /// At a submission boundary (the ring lock held, no submission being
    /// encoded; none of the heaps, textures or upload locks held): the
    /// title-filled placed textures made before the runtime remapped or
    /// released their memory leave the cache, and the next use of each
    /// resource makes it again from what the memory shows now. The caller
    /// re-encodes the slots that sample at the returned addresses and drops
    /// the cached entries naming the returned IDs, before anything recorded
    /// from now on reads them (`refresh_texture_aliases`).
    ///
    /// An evicted texture is not dropped here: a submission committed
    /// before this boundary may still sample it. It is held until one
    /// encoded after this boundary has been committed, then goes to texture
    /// retirement, which releases it (and its views) once the GPU has
    /// completed the newest submission committed by then.
    pub(super) fn evict_remapped_textures(&self) -> RemapEviction {
        let latest = super::metal_render::latest_submission();
        let released = self.remap_retired.lock().unwrap_or_else(|e| e.into_inner()).release(latest);
        // Their last holds go to `retire_texture` here, outside every lock.
        drop(released);
        // `VICTORY_METAL_REMAP_KEEP`: kept textures not checked in time, or
        // all of them under memory pressure, go as the remap would have taken them.
        let expired = if super::metal_remap_keep::records() { self.expire_kept() } else { Vec::new() };
        let mut eviction = PENDING_UPGRADE_EVICTIONS.take();
        // `VICTORY_METAL_DIRTY_HEAP_BOUNDARY`: no push since the last take
        // and none announced, no lock (the `verify` queue mode keeps its takes).
        // `Some(None)`: skip; `Some(Some(seq))`: take, then mark `seq` taken.
        let gate = (super::metal_boundary_dirty::enabled() && super::metal_remap_queue::mode() == super::metal_remap_queue::Mode::On)
            .then(|| self.texture_remaps_taken.take_at(&self.texture_remap_seq));
        let remaps = if gate == Some(None) {
            Vec::new()
        } else {
            let remaps = self.texture_remaps.lock().unwrap_or_else(|e| e.into_inner())
                .take(crate::free_run::xmem::Queue::Texture, super::metal_retire::coalesce_texture_remaps);
            if let Some(Some(seq)) = gate { self.texture_remaps_taken.note_taken(seq); }
            remaps
        };
        if remaps.is_empty() && expired.is_empty() {
            return eviction;
        }
        let remaps = super::metal_retire::coalesce_texture_remaps(remaps);
        let (restorable, indexed) = {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let evicted = textures.evict_remapped_restorable(&remaps);
            (evicted, textures.indexed())
        };
        let mut evicted = self.keep_remapped(restorable, &mut eviction);
        evicted.extend(expired);
        if evicted.is_empty() {
            eviction.ids.remove(&0);
            return eviction;
        }
        {
            let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            for (_, address, texture) in &evicted {
                super::metal_tex_observation::invalidate(texture.observation_id, false);
                texture.evicted.store(true, Ordering::Release);
                super::metal_refresh_prune::note_evicted(texture.refresh_handle.load(Ordering::Acquire));
                eviction.addresses.insert(*address);
                if super::metal_pending_offlock_v2::is_enabled_or_shadow() {
                    super::metal_pending_offlock_v2::bump_texture_gen(*address as usize);
                }
                eviction.ids.extend(texture.gpu_id.get().copied());
                eviction.ids.extend(views.values(texture.texture.handle()).map(|(_, id)| *id));
            }
        }
        eviction.ids.remove(&0);
        // Drop any depth_views entries referencing evicted wrappers before
        // queuing them for retirement, so remapped textures cannot be retained
        // past their retirement fence.
        for (_, _, texture) in &evicted {
            if texture.tracks_depth_views() {
                let ids = self.depth_views.extract_if(|view| view.names(texture));
                if !ids.is_empty() {
                    self.forget_heap_views(texture, &ids);
                }
            }
        }
        let count = evicted.len() as u64;
        let mut held = self.remap_retired.lock().unwrap_or_else(|e| e.into_inner());
        held.hold(latest, evicted.into_iter().map(|(_, _, texture)| texture));
        let waiting = held.len();
        drop(held);
        static EVICTED: AtomicU64 = AtomicU64::new(0);
        let before = EVICTED.fetch_add(count, Ordering::Relaxed);
        if (before + count).ilog2() > before.checked_ilog2().unwrap_or(0) || before == 0 {
            tracing::info!(
                evicted = before + count, now = count, waiting, indexed, ranges = remaps.len(),
                "Metal: title textures over remapped memory taken out of the cache, retired behind the GPU fence"
            );
        }
        eviction
    }

    /// What a remap took out (`restorable`) and `VICTORY_METAL_REMAP_KEEP`
    /// keeps goes back in the cache, as it was ([`MetalTexture::mark_kept`]).
    /// Its address and IDs join `eviction`, so its slots are made again as
    /// an evicted texture's are. Returns the rest, to evict. `shadow` keeps
    /// nothing and notes what keeping would have held for the re-make.
    fn keep_remapped(
        &self, restorable: Vec<(usize, super::metal_retire::Evicted<Arc<MetalTexture>>)>, eviction: &mut RemapEviction,
    ) -> Vec<(usize, u64, Arc<MetalTexture>)> {
        use super::metal_frame_profile::{Counter, count};
        use super::metal_remap_keep::{Mode, ShadowEntry, now_ms, with_shadow};
        let mode = super::metal_remap_keep::mode();
        if mode == Mode::Off {
            return restorable.into_iter().map(|(key, out)| (key, out.range.0, out.value)).collect();
        }
        let now = now_ms();
        let mut evicted = Vec::new();
        let mut keep = Vec::new();
        for (key, out) in restorable {
            let t = &out.value;
            if !t.remap_keepable() {
                evicted.push((key, out.range.0, out.value));
                continue;
            }
            let bytes = t.approx_bytes();
            if mode == Mode::Shadow {
                let sums = t.content.lock().unwrap_or_else(|e| e.into_inner()).bands.sums().to_vec();
                if with_shadow(|s| s.park(key, ShadowEntry { sums, make_us: 0 }, bytes, now)) {
                    count(Counter::RemapKeepKept, 1);
                }
                evicted.push((key, out.range.0, out.value));
            } else if kept().park(key, Arc::downgrade(t), bytes, now) {
                t.mark_kept();
                keep.push((key, out));
            } else {
                evicted.push((key, out.range.0, out.value));
            }
        }
        if keep.is_empty() {
            return evicted;
        }
        let mut restored = Vec::new();
        let mut refused = Vec::new();
        {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for (key, out) in keep {
                let (lo, t) = (out.range.0, Arc::clone(&out.value));
                match textures.restore(key, out) {
                    Ok(()) => restored.push((lo, t)),
                    // Made again while it was out: the new one stays.
                    Err(t) => refused.push((key, lo, t)),
                }
            }
        }
        for (key, lo, t) in refused {
            t.remap_kept.store(false, Ordering::Release);
            kept().take_if(key, |held| std::ptr::eq(held.as_ptr(), Arc::as_ptr(&t)));
            evicted.push((key, lo, t));
        }
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        for (lo, t) in &restored {
            eviction.addresses.insert(*lo);
            eviction.ids.extend(t.gpu_id.get().copied());
            eviction.ids.extend(views.values(t.texture.handle()).map(|(_, id)| *id));
        }
        count(Counter::RemapKeepKept, restored.len() as u64);
        evicted
    }

    /// Kept textures that waited past the age limit for their check (all
    /// of them under memory pressure) leave the cache, as the remap would
    /// have taken them: `(key, address, texture)`. `shadow`: those keeping
    /// would have let go of are counted.
    fn expire_kept(&self) -> Vec<(usize, u64, Arc<MetalTexture>)> {
        use super::metal_frame_profile::{Counter, count};
        let pressure = super::metal_host_relief::with_hold(super::metal_retire::reuse_pressure());
        let now = super::metal_remap_keep::now_ms();
        let shadow = super::metal_remap_keep::with_shadow(|s| s.expired(now, pressure).len());
        count(Counter::RemapKeepExpired, shadow as u64);
        let candidates: Vec<_> = kept().expired(now, pressure).into_iter()
            .filter_map(|(key, held)| held.upgrade().filter(|t| t.remap_kept.load(Ordering::Acquire)).map(|t| (key, t)))
            .collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for (key, t) in candidates {
            let cached = textures.get(&key).and_then(Option::as_ref).is_some_and(|c| Arc::ptr_eq(c, &t));
            if cached && t.remap_kept.swap(false, Ordering::AcqRel) {
                textures.remove(&key);
                let address = t.remap_range().map_or(t.memory as u64, |(lo, _)| lo);
                out.push((key, address, t));
            }
        }
        drop(textures);
        count(Counter::RemapKeepExpired, out.len() as u64);
        super::metal_host_relief::note_freed(super::metal_host_relief::Source::RemapKeep, || out.iter().map(|(_, _, t)| t.approx_bytes()).sum());
        out
    }

    /// The first staging of a texture a remap kept ([`MetalTexture::mark_kept`]):
    /// each subresource whose title bytes now hash to what it holds is
    /// clean again; one whose bytes cannot be read now is withdrawn, so its
    /// views show coarser levels until it is in, as a texture made now
    /// would. The rest upload, as after a title write.
    pub(super) fn check_kept(&self, t: &Arc<MetalTexture>) {
        use super::metal_frame_profile::{Counter, count};
        let started = Instant::now();
        let Some(_mapping) = crate::watch::title_memory_reading_now(t.memory, t.watched_size as usize) else { return };
        if !t.remap_kept.swap(false, Ordering::AcqRel) {
            return;
        }
        kept().take_if(t.resource_key, |held| std::ptr::eq(held.as_ptr(), Arc::as_ptr(t)));
        let (bands, generation) = {
            let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
            let bands = t.bands_from_first(&content.validity, true, |index| content.bands.pending_sum(index).unwrap_or(0));
            (bands, content.validity.generation)
        };
        let fresh = t.hash_bands_now(&bands);
        let (mut skipped, mut skipped_bytes, mut shown_again) = (0u64, 0u64, false);
        {
            let mut content = t.content.lock_mut().unwrap_or_else(|e| e.into_inner());
            let TextureState { published, validity, bands: sums } = &mut *content;
            // A title write since the hashes were read: what it wrote uploads.
            let unwritten = validity.generation == generation;
            for (band, fresh) in bands.iter().zip(&fresh) {
                sums.checked(validity.sub_index(band.mip, band.slice));
                match *fresh {
                    None => validity.withdrawn(band.mip, band.slice),
                    Some(now) if unwritten && super::metal_remap_keep::may_skip(band.sum, now) => {
                        shown_again |= validity.verified(band.mip, band.slice);
                        skipped += 1;
                        skipped_bytes += band.bytes();
                    }
                    Some(_) => {}
                }
            }
            let dirty = validity.dirty_from(t.alloc_first_mip);
            t.remap_refill.store(dirty, Ordering::Release);
            t.dirty.store(dirty, Ordering::Release);
            t.fully_uploaded.store(
                !dirty && t.alloc_first_mip == 0 && published.first_mip == 0 && validity.complete(),
                Ordering::Release,
            );
        }
        // Bindless slots left null while these levels were hidden are made
        // again only once the epoch moves.
        super::metal_remap_keep::after_check(&self.heap_epoch, shown_again);
        let checked = bands.len() as u64;
        count(Counter::RemapKeepChecked, 1);
        count(Counter::RemapKeepHits, u64::from(skipped != 0));
        count(Counter::RemapKeepWhole, u64::from(skipped != 0 && skipped == checked));
        count(Counter::RemapKeepBandsSkipped, skipped);
        count(Counter::RemapKeepSkippedKib, skipped_bytes >> 10);
        count(Counter::RemapKeepBandsUploaded, checked - skipped);
        count(Counter::RemapKeepCheckUs, u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX));
    }

    /// `VICTORY_METAL_REMAP_KEEP=shadow`, at the first staging of `t`: if a
    /// remap evicted the texture it replaces, what keeping that one would
    /// have skipped, checked as [`Self::check_kept`] would.
    pub(super) fn shadow_check(&self, t: &Arc<MetalTexture>) -> Option<ShadowCheck> {
        use super::metal_frame_profile::{Counter, count};
        let entry = super::metal_remap_keep::with_shadow(|s| s.take(t.resource_key))?;
        let started = Instant::now();
        let _mapping = crate::watch::title_memory_reading_now(t.memory, t.watched_size as usize)?;
        let bands = {
            let content = t.content.lock().unwrap_or_else(|e| e.into_inner());
            t.bands_from_first(&content.validity, false, |index| entry.sums.get(index).copied().unwrap_or(0))
        };
        let fresh = t.hash_bands_now(&bands);
        let mut check = ShadowCheck { skipped: Vec::new(), skipped_bytes: 0, bands: bands.len(), total_bytes: 0, make_us: entry.make_us };
        for (band, fresh) in bands.iter().zip(fresh) {
            check.total_bytes += band.bytes();
            if fresh.is_some_and(|now| super::metal_remap_keep::may_skip(band.sum, now)) {
                check.skipped.push((band.mip, band.slice, band.sum));
                check.skipped_bytes += band.bytes();
            }
        }
        count(Counter::RemapKeepChecked, 1);
        count(Counter::RemapKeepCheckUs, u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX));
        Some(check)
    }

    fn remember_depth_view(
        &self,
        id: u64,
        texture: &Arc<MetalTexture>,
        format: WMTPixelFormat,
        type_: WMTTextureType,
        shadow_plane: Option<usize>,
        levels: (u32, u32),
        slices: (u32, u32),
    ) {
        // Always track guest `DEPTH` textures; in TBDR `DepthChecked` (`=2`)
        // and `AttachmentLegal` (`=3`),
        // also track depth-format textures made without `DEPTH` (e.g. a
        // `D32_FLOAT` render target attached as DSV) while keeping Off/Strict
        // completely allocation-free for them.
        if texture.tracks_depth_views() {
            let plane = shadow_plane.unwrap_or_else(|| {
                usize::from(format == WMTPixelFormat::WMTPixelFormatX32_Stencil8)
            });
            self.depth_views.insert_if(
                id,
                || !texture.evicted.load(Ordering::Acquire),
                || DepthView {
                    texture: Arc::clone(texture),
                    shadow: shadow_plane.is_some(),
                    type_,
                    plane,
                    levels,
                    slices,
                },
            );
        }
    }
}

/// What [`MetalBackend::evict_remapped_textures`] took out: the title
/// addresses whose sampling slots are encoded again, and the `gpuResourceID`s
/// of the textures and their views, which no cached entry may keep naming.
#[derive(Default)]
pub(super) struct RemapEviction {
    pub(super) addresses: std::collections::HashSet<u64>,
    pub(super) ids: std::collections::HashSet<u64>,
}

#[derive(Clone)]
pub(crate) struct DepthView {
    texture: Arc<MetalTexture>,
    pub(crate) shadow: bool,
    type_: WMTTextureType,
    plane: usize,
    levels: (u32, u32),
    slices: (u32, u32),
}

pub(super) type DepthHeapViews = BTreeMap<u32, DepthView>;

/// [`DepthView::part_sig`]: texture object address, Metal handle, plane,
/// levels, slices.
pub(super) type DepthViewSig = (usize, u64, usize, (u32, u32), (u32, u32));

pub(crate) type DepthTargets<'a> = BTreeMap<DepthSubresource, &'a MetalTexture>;

/// The subresources a depth synchronization is asked for: a pass's native or
/// shadow reads, or a [`DepthTargets`] wrapped as `DepthMap::Tree`.
pub(crate) type DepthPassTargets<'a> = DepthMap<&'a MetalTexture>;

impl DepthView {
    pub(super) fn names(&self, texture: &Arc<MetalTexture>) -> bool {
        Arc::ptr_eq(&self.texture, texture)
    }

    pub(super) fn texture(&self) -> &Arc<MetalTexture> {
        &self.texture
    }

    /// What its depth access parts read of it besides `shadow` and the
    /// write kind (`metal_render::part_cache`): two views with the same
    /// signature name the same subresources of the same texture object.
    pub(super) fn part_sig(&self) -> DepthViewSig {
        (Arc::as_ptr(&self.texture) as usize, self.texture.texture.handle(), self.plane, self.levels, self.slices)
    }

}

impl<'a> super::metal_depth_access::DepthHeapView<'a> for DepthView {
    type Target = &'a MetalTexture;

    fn shadow(&self) -> bool {
        self.shadow
    }

    fn write_kind(&self) -> super::metal_depth_sync::DepthWriteKinds {
        use super::metal_depth_sync::DepthWriteKinds;
        match self.type_ {
            WMTTextureType::WMTTextureType2D => DepthWriteKinds::D2,
            WMTTextureType::WMTTextureType2DArray => DepthWriteKinds::D2_ARRAY,
            _ => DepthWriteKinds::OTHER,
        }
    }

    fn add_targets(&'a self, targets: &mut DepthTargets<'a>) {
        for level in self.levels.0..self.levels.0 + self.levels.1 {
            for slice in self.slices.0..self.slices.0 + self.slices.1 {
                let key = self.texture.depth_subresource(level as u16, slice as u16, self.plane);
                targets.insert(key, &self.texture);
            }
        }
    }
}

/// The backing storage format for each depth/stencil plane. The UAV is a
/// typed color view of this storage and shares its bits with other UAVs of
/// the same plane. DXGI 118 is the console's 16-bit depth + 8-bit stencil,
/// whose depth plane is stored as float32 in the Metal attachment.
fn depth_uav_format(t: &MetalTexture, wanted: u32) -> Option<(usize, WMTPixelFormat)> {
    use WMTPixelFormat as P;
    if t.desc.dimension != 3 || t.desc.sample_count > 1 {
        return None;
    }
    let wanted = crate::resource::pc_format(wanted) as i32;
    let stencil = matches!(
        wanted,
        dx::R8_UINT | dx::X24_TYPELESS_G8_UINT | dx::X32_TYPELESS_G8X24_UINT
    );
    let (index, base) = match (t.pixel, stencil, t.desc.format) {
        (P::WMTPixelFormatDepth32Float_Stencil8, true, _) => {
            return Some((1, P::WMTPixelFormatR8Uint));
        }
        (_, true, _) => return None,
        (P::WMTPixelFormatDepth16Unorm, false, _)
        | (P::WMTPixelFormatDepth32Float_Stencil8, false, 118..=120) => {
            (0, P::WMTPixelFormatR16Unorm)
        }
        (P::WMTPixelFormatDepth32Float | P::WMTPixelFormatDepth32Float_Stencil8, false, _) => {
            (0, P::WMTPixelFormatR32Float)
        }
        _ => return None,
    };
    let format = match (base, wanted) {
        (_, 0)
        | (P::WMTPixelFormatR16Unorm, dx::R16_TYPELESS)
        | (P::WMTPixelFormatR32Float, dx::R32_TYPELESS) => base,
        (
            P::WMTPixelFormatR16Unorm,
            dx::R16_FLOAT | dx::R16_UNORM | dx::R16_UINT | dx::R16_SINT | dx::R16_SNORM,
        )
        | (P::WMTPixelFormatR32Float, dx::R32_FLOAT | dx::R32_UINT | dx::R32_SINT) => {
            pixel_format(wanted as u32)?
        }
        _ => return None,
    };
    Some((index, format))
}

struct DepthUavPlane {
    texture: Texture,
    /// Unseen subresources start with the native attachment as their source.
    subresources: DepthPlaneState,
    bytes_per_pixel: u32,
    blit_option: sys::WMTBlitOption,
    convert: Option<DepthConversionPipelines>,
}

#[derive(Clone, Copy)]
enum DepthConversionPipelines {
    Buffer(&'static victory_metal::ComputePipeline),
    Texture {
        to_native: &'static victory_metal::ComputePipeline,
        to_shadow: &'static victory_metal::ComputePipeline,
    },
}

impl DepthUavPlane {
    fn new(backend: &MetalBackend, t: &MetalTexture, plane: usize, heaps: Option<&mut super::metal::HeapViews>) -> Option<Self> {
        use WMTPixelFormat as P;
        use sys::WMTBlitOption as B;
        let has_stencil = t.pixel == P::WMTPixelFormatDepth32Float_Stencil8;
        let packed = plane == 0 && has_stencil && matches!(t.desc.format, 118..=120);
        let (format, bytes_per_pixel, blit_option) = match (plane, t.pixel) {
            (1, _) => (
                P::WMTPixelFormatR8Uint,
                1,
                B::WMTBlitOptionStencilFromDepthStencil,
            ),
            (_, P::WMTPixelFormatDepth16Unorm) => {
                (P::WMTPixelFormatR16Unorm, 2, B::WMTBlitOptionNone)
            }
            (_, P::WMTPixelFormatDepth32Float_Stencil8) => (
                if packed {
                    P::WMTPixelFormatR16Unorm
                } else {
                    P::WMTPixelFormatR32Float
                },
                4,
                B::WMTBlitOptionDepthFromDepthStencil,
            ),
            _ => (P::WMTPixelFormatR32Float, 4, B::WMTBlitOptionNone),
        };
        let width = t.desc.width as u32;
        let height = t.desc.height;
        // Integer backing lets the conversion see the exact 16-bit UAV bits.
        let direct = if packed {
            static TEXTURE_CONVERT: OnceLock<Option<[victory_metal::ComputePipeline; 2]>> = OnceLock::new();
            static ARRAY_CONVERT: OnceLock<Option<[victory_metal::ComputePipeline; 2]>> = OnceLock::new();
            let (cache, names) = if t.slices > 1 {
                (&ARRAY_CONVERT, ["depth16_array_to_native", "depth16_array_to_shadow"])
            } else {
                (&TEXTURE_CONVERT, ["depth16_to_native", "depth16_to_shadow"])
            };
            cache.get_or_init(|| {
                let compile = |name| backend.device.compute_pipeline_msl(DEPTH16_DIRECT_CONVERSION, name)
                    .inspect_err(|error| tracing::warn!(%error, "Metal direct depth UAV conversion pipeline"))
                    .ok();
                Some([compile(names[0])?, compile(names[1])?])
            }).as_ref()
        } else {
            None
        };
        let convert = if let Some([to_native, to_shadow]) = direct {
            Some(DepthConversionPipelines::Texture { to_native, to_shadow })
        } else if packed {
            static CONVERT: OnceLock<Option<victory_metal::ComputePipeline>> = OnceLock::new();
            Some(DepthConversionPipelines::Buffer(CONVERT.get_or_init(|| {
                backend.device.compute_pipeline_msl(DEPTH16_CONVERSION, "convert_depth16")
                    .inspect_err(|error| tracing::warn!(%error, "Metal depth UAV conversion pipeline"))
                    .ok()
            }).as_ref()?))
        } else {
            None
        };
        let bytes = super::metal_retire::approx_bytes(
            u64::from(width), u64::from(height), u64::from(t.slices), t.mips, 1,
            Some((u64::from(bytes_per_pixel), 1)),
        );
        let Ok(permit) = backend.admit_allocation_with_heaps(bytes, false, heaps) else {
            refused_admission(&t.desc);
            return None;
        };
        // A 32-bit float plane is stored R32Uint with ShaderAtomic: its
        // R32_UINT / R32_SINT UAVs may take texture atomics, and every view of
        // it (R32Float SRVs and UAVs included) is a cast view
        // ([`depth_uav_format`]); native depth reaches it through a buffer.
        let depth_uav_pixel = if direct.is_some() {
            P::WMTPixelFormatR16Uint
        } else {
            WMTPixelFormat(format_view::depth_shadow_pixel(format.0))
        };
        let mut depth_uav_usage =
            format_view::SHADER_READ | format_view::SHADER_WRITE | format_view::PIXEL_FORMAT_VIEW;
        if format_view::supports_shader_atomic(depth_uav_pixel.0) {
            depth_uav_usage |= format_view::SHADER_ATOMIC;
        }
        let texture = backend
            .device
            .new_texture(&TextureDescriptor {
                pixel_format: depth_uav_pixel,
                width,
                height,
                array_length: t.slices,
                type_: if t.slices > 1 {
                    WMTTextureType::WMTTextureType2DArray
                } else {
                    WMTTextureType::WMTTextureType2D
                },
                mipmap_level_count: t.mips,
                // Typed UAVs of the plane cast it (R32Uint as R32Float, R16Unorm
                // as R16Float...). ShaderWrite already rules out lossless
                // compression, so the format views cost nothing here.
                usage: WMTTextureUsage(depth_uav_usage),
                options: sys::WMTResourceOptions::WMTResourceStorageModePrivate,
                ..Default::default()
            })
            .inspect_err(|error| tracing::warn!(%error, "Metal depth UAV texture"))
            .ok()?;
        drop(permit);
        backend.add_texture_residency(&texture, true);
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::DepthUavPlanesMade, 1);
        Some(Self {
            texture,
            subresources: DepthPlaneState::with_extent(
                u16::try_from(t.mips).unwrap_or(0),
                u16::try_from(t.slices).unwrap_or(0),
            ),
            bytes_per_pixel,
            blit_option,
            convert,
        })
    }

    fn copy(
        &self,
        texture: &MetalTexture,
        key: DepthSubresource,
        to: DepthFreshness,
        scratch: &mut DepthScratch,
    ) -> DepthCopy {
        let width = (texture.desc.width as u32 >> key.level).max(1);
        let height = (texture.desc.height >> key.level).max(1);
        let to_native = to == DepthFreshness::Native;
        let kind = match self.convert {
            None => DepthCopyKind::Raw,
            Some(DepthConversionPipelines::Buffer(_)) => DepthCopyKind::PackedBuffer,
            Some(DepthConversionPipelines::Texture { .. }) if to_native => DepthCopyKind::PackedToNative,
            Some(DepthConversionPipelines::Texture { .. }) => DepthCopyKind::PackedToShadow,
        };
        let layout = scratch.reserve(width, height, self.bytes_per_pixel, kind);
        let native = (texture.texture.handle(), layout.native_row, layout.native_offset, self.blit_option.0);
        let shadow = (self.texture.handle(), layout.shadow_row, layout.shadow_offset, 0);
        let (src, dst) = if to_native { (shadow, native) } else { (native, shadow) };
        DepthCopy {
            key,
            round: layout.round,
            size: sys::WMTSize { width: width.into(), height: height.into(), depth: 1 },
            src,
            dst,
            native_bpp: self.bytes_per_pixel,
            kind,
            to_native,
            conversion: self.convert.as_ref().map(|pipelines| DepthConversion {
                pipeline: match pipelines {
                    DepthConversionPipelines::Buffer(pipeline) => pipeline,
                    DepthConversionPipelines::Texture { to_native: pipeline, .. } if to_native => pipeline,
                    DepthConversionPipelines::Texture { to_shadow: pipeline, .. } => pipeline,
                },
                native_offset: layout.native_offset,
                shadow: if kind.direct_shadow() {
                    DepthConversionShadow::Texture(self.texture.clone().into_object())
                } else {
                    DepthConversionShadow::Buffer(layout.shadow_offset)
                },
                args: [layout.native_row / 4, layout.shadow_row / 2, width, height, u32::from(to_native),
                    u32::from(key.level), u32::from(key.slice)].map(u32::to_ne_bytes),
                groups: [width.div_ceil(8).into(), height.div_ceil(8).into(), 1],
            }),
        }
    }
}

enum DepthConversionShadow {
    Buffer(u64),
    Texture(victory_metal::Object),
}

struct DepthConversion {
    pipeline: &'static victory_metal::ComputePipeline,
    native_offset: u64,
    shadow: DepthConversionShadow,
    args: [[u8; 4]; 7],
    groups: [u64; 3],
}

struct DepthCopy {
    key: DepthSubresource,
    /// The scratch round ([`DepthScratch`]) whose range this copy uses.
    round: usize,
    size: sys::WMTSize,
    src: (u64, u32, u64, u16),
    dst: (u64, u32, u64, u16),
    native_bpp: u32,
    kind: DepthCopyKind,
    to_native: bool,
    conversion: Option<DepthConversion>,
}

impl DepthCopy {
    fn plane_bytes(&self) -> [u64; 2] {
        let mut bytes = super::metal_gpu_profile::depth_copy_bytes(self.size.width, self.size.height, self.native_bpp, self.kind.convert());
        if self.kind.direct_shadow() {
            bytes[1] = 0;
        }
        bytes
    }

    fn download(&self, scratch: &Buffer) -> sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption {
        let (src, row, offset, options) = self.src;
        sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToBufferWithBlitOption,
            reserved: [0; 3],
            next: NO_COMMAND,
            src,
            slice: self.key.slice.into(),
            level: self.key.level,
            options,
            origin: sys::WMTOrigin { x: 0, y: 0, z: 0 },
            size: self.size,
            dst: scratch.handle(),
            offset,
            bytes_per_row: row,
            bytes_per_image: 0,
        }
    }

    fn upload(&self, scratch: &Buffer) -> sys::wmtcmd_blit_copy_from_buffer_to_texture_withblitoption {
        let (dst, row, offset, options) = self.dst;
        sys::wmtcmd_blit_copy_from_buffer_to_texture_withblitoption {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromBufferToTextureWithBlitOption,
            reserved: [0; 3],
            next: NO_COMMAND,
            src: scratch.handle(),
            src_offset: offset,
            bytes_per_row: row,
            bytes_per_image: 0,
            size: self.size,
            dst,
            slice: self.key.slice.into(),
            level: self.key.level,
            options,
            origin: sys::WMTOrigin { x: 0, y: 0, z: 0 },
        }
    }
}

const NO_COMMAND: sys::WMTMemoryPointer = sys::WMTMemoryPointer {
    ptr: std::ptr::null_mut(),
};

/// One blit encoder of a scratch round: its downloads (`download`), then its
/// uploads (`upload`), in [`blit_commands`] order.
fn encode_depth_blits(
    cb: &CommandBuffer,
    scratch: &Buffer,
    copies: &[(DepthCopy, &MetalTexture)],
    download: bool,
    upload: bool,
) -> victory_metal::Result<()> {
    use super::metal_gpu_profile as gpu_profile;
    use victory_metal::gpu_profile::EncoderClass;
    let mark = gpu_profile::mark(cb);
    let mut blit = cb.blit_encoder()?;
    for (at, phase) in blit_commands(copies, |(copy, _)| copy.kind, download, upload) {
        let copy = &copies[at].0;
        // SAFETY: the batch owns the native and shadow textures through finish.
        unsafe {
            if phase == DepthCopyPhase::Upload { blit.upload_plane(copy.upload(scratch)); }
            else { blit.download_plane(copy.download(scratch)); }
        }
    }
    blit.try_finish().inspect(|_| {
        gpu_profile::note_copy(cb, mark, EncoderClass::DepthSync, || {
            [(download, false), (upload, true)].into_iter().filter(|&(on, _)| on).map(|(_, upload)| {
                copies.iter().map(|(copy, _)| {
                    let [native, shadow] = copy.plane_bytes();
                    // An upload writes the requested side. A download reads its peer.
                    if upload == copy.to_native { native } else { shadow }
                }).sum::<u64>()
            }).sum()
        });
        depth_encoder_count(false);
    })
}

fn profile_depth_copies(copies: &[(DepthCopy, &MetalTexture)]) {
    use super::metal_frame_profile::{self as profile, Counter};
    if !profile::enabled() {
        return;
    }
    let (mut native, mut shadow) = ((0, 0), (0, 0));
    let (mut stencil_bytes, mut nonzero_mip_bytes) = (0, 0);
    for (copy, _) in copies {
        let [native_bytes, shadow_bytes] = copy.plane_bytes();
        let bytes = native_bytes + shadow_bytes;
        let direction = if copy.to_native { &mut native } else { &mut shadow };
        direction.0 += 1;
        direction.1 += bytes;
        if copy.key.plane == 1 {
            stencil_bytes += bytes;
        }
        if copy.key.level != 0 {
            nonzero_mip_bytes += bytes;
        }
    }
    profile::count(Counter::DepthToNativeCopies, native.0);
    profile::count(Counter::DepthToShadowCopies, shadow.0);
    profile::count(Counter::DepthToNativeBlitBytes, native.1);
    profile::count(Counter::DepthToShadowBlitBytes, shadow.1);
    profile::count(Counter::DepthStencilBlitBytes, stencil_bytes);
    profile::count(Counter::DepthNonzeroMipBlitBytes, nonzero_mip_bytes);
}

pub(super) struct DepthCopyTrace<'a> {
    pub(super) frame: u64,
    pub(super) reason: &'a dyn Fn(DepthSubresource) -> &'static str,
    /// Logs each to-native copy (`VICTORY_METAL_DEPTH_TRACE`); without it
    /// the trace only feeds the `VICTORY_METAL_DEPTH_SYNC_ELIDE` census.
    pub(super) log: bool,
}

impl DepthCopyTrace<'_> {
    fn record(&self, batch: u64, copies: &[(DepthCopy, &MetalTexture)]) {
        if super::metal_depth_elide::census(super::metal_frame_profile::enabled()) {
            for (copy, _) in copies {
                super::metal_depth_elide::note_copy((self.reason)(copy.key), copy.to_native, copy.plane_bytes().into_iter().sum());
            }
        }
        if !self.log {
            return;
        }
        for (copy, texture) in copies.iter().filter(|(copy, _)| copy.to_native) {
            let key = copy.key;
            tracing::info!(
                target: "victory_gpu::metal_depth",
                frame = self.frame, batch, round = copy.round, reason = (self.reason)(key),
                resource = texture.resource_key, texture = key.texture, mip = key.level,
                slice = key.slice, plane = key.plane, pixel = texture.pixel.0,
                width = copy.size.width, height = copy.size.height, copy_kind = ?copy.kind,
                blit_bytes = copy.plane_bytes().into_iter().sum::<u64>(),
                "MetalDepthToNative"
            );
        }
    }
}

fn depth_encoder_count(convert: bool) {
    use super::metal_frame_profile::{encoder_break, EncoderBreak, Split};
    encoder_break(EncoderBreak::Reason(if convert { Split::DepthSyncConvert } else { Split::DepthSyncBlit }), 1);
}

fn encode_depth_conversions(
    cb: &CommandBuffer,
    scratch: &Buffer,
    copies: &[(DepthCopy, &MetalTexture)],
) -> victory_metal::Result<()> {
    let mut steps = Vec::new();
    for copy in copies.iter().filter_map(|(copy, _)| copy.conversion.as_ref()) {
        steps.extend([
            Compute::Pipeline { pipeline: copy.pipeline, threads_per_group: [8, 8, 1] },
            Compute::Buffer { buffer: scratch, offset: copy.native_offset, index: 0 },
            match &copy.shadow {
                DepthConversionShadow::Buffer(offset) => Compute::Buffer { buffer: scratch, offset: *offset, index: 1 },
                DepthConversionShadow::Texture(texture) => Compute::Texture { texture, index: 0 },
            },
            Compute::Bytes { bytes: copy.args.as_flattened(), index: 2 },
            Compute::Dispatch { groups: copy.groups },
        ]);
    }
    cb.compute(&steps).inspect(|_| depth_encoder_count(true))
}

const DEPTH16_CONVERSION: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct CopyArgs { uint nativePitch, packedPitch, width, height, toDepth; };
kernel void convert_depth16(device float* nativeDepth [[buffer(0)]],
                            device ushort* packedDepth [[buffer(1)]],
                            constant CopyArgs& args [[buffer(2)]],
                            uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= args.width || pixel.y >= args.height) return;
    uint nativeIndex = pixel.y * args.nativePitch + pixel.x;
    uint packedIndex = pixel.y * args.packedPitch + pixel.x;
    if (args.toDepth) {
        nativeDepth[nativeIndex] = float(packedDepth[packedIndex]) / 65535.0f;
    } else {
        packedDepth[packedIndex] = ushort(rint(saturate(nativeDepth[nativeIndex]) * 65535.0f));
    }
}
"#;

const DEPTH16_DIRECT_CONVERSION: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct CopyArgs { uint nativePitch, packedPitch, width, height, toDepth, level, slice; };
kernel void depth16_to_native(device float* nativeDepth [[buffer(0)]],
                              texture2d<uint, access::read> packedDepth [[texture(0)]],
                              constant CopyArgs& args [[buffer(2)]],
                              uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= args.width || pixel.y >= args.height) return;
    nativeDepth[pixel.y * args.nativePitch + pixel.x] = float(packedDepth.read(pixel, args.level).x) / 65535.0f;
}

kernel void depth16_to_shadow(device const float* nativeDepth [[buffer(0)]],
                              texture2d<uint, access::write> packedDepth [[texture(0)]],
                              constant CopyArgs& args [[buffer(2)]],
                              uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= args.width || pixel.y >= args.height) return;
    float value = nativeDepth[pixel.y * args.nativePitch + pixel.x];
    packedDepth.write(uint4(ushort(rint(saturate(value) * 65535.0f))), pixel, args.level);
}

kernel void depth16_array_to_native(device float* nativeDepth [[buffer(0)]],
                                    texture2d_array<uint, access::read> packedDepth [[texture(0)]],
                                    constant CopyArgs& args [[buffer(2)]],
                                    uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= args.width || pixel.y >= args.height) return;
    uint value = packedDepth.read(pixel, args.slice, args.level).x;
    nativeDepth[pixel.y * args.nativePitch + pixel.x] = float(value) / 65535.0f;
}

kernel void depth16_array_to_shadow(device const float* nativeDepth [[buffer(0)]],
                                    texture2d_array<uint, access::write> packedDepth [[texture(0)]],
                                    constant CopyArgs& args [[buffer(2)]],
                                    uint2 pixel [[thread_position_in_grid]]) {
    if (pixel.x >= args.width || pixel.y >= args.height) return;
    float value = nativeDepth[pixel.y * args.nativePitch + pixel.x];
    packedDepth.write(uint4(ushort(rint(saturate(value) * 65535.0f))), pixel, args.slice, args.level);
}
"#;

impl MetalTexture {
    /// A depth texture by guest flag or Metal pixel format ([`is_depth_texture`]).
    pub(crate) fn is_depth(&self) -> bool {
        is_depth_texture(self.desc.flags & DEPTH != 0, self.pixel.0)
    }

    /// Whether views of this texture are tracked in `depth_views` /
    /// `DepthHeapViews` and recorded by `add_native_depth`: always for guest
    /// `DEPTH` textures, and additionally for format-only depth textures when
    /// TBDR `DepthChecked` (`=2`) or `AttachmentLegal` (`=3`) is enabled (zero extra allocations in
    /// Off/Strict).
    pub(crate) fn tracks_depth_views(&self) -> bool {
        self.desc.flags & DEPTH != 0
            || (super::metal_render::tbdr_depth_checked() && self.is_depth())
    }

    pub(crate) fn depth_subresource(&self, level: u16, slice: u16, plane: usize) -> DepthSubresource {
        DepthSubresource { texture: self.texture.handle(), level, slice, plane }
    }

    /// Inserts the planes of `aspects` (`extend` of one entry is an insert).
    pub(crate) fn add_native_depth<'a>(
        &'a self,
        targets: &mut impl Extend<(DepthSubresource, &'a MetalTexture)>,
        level: u16,
        slice: u16,
        aspects: [bool; 2],
    ) {
        if self.tracks_depth_views() {
            for (plane, enabled) in aspects.into_iter().enumerate() {
                if enabled {
                    targets.extend([(self.depth_subresource(level, slice, plane), self)]);
                }
            }
        }
    }

    /// Census (`VICTORY_METAL_DEPTH_CENSUS`): whether the plane of `key` is
    /// clean as a whole, and whether `key` is. No shadow plane is clean.
    pub(crate) fn depth_clean(&self, key: DepthSubresource) -> (bool, bool) {
        let planes = self.depth_uavs.lock().unwrap_or_else(|e| e.into_inner());
        planes[key.plane].as_ref().map_or((true, true), |plane| {
            (!plane.subresources.dirty(), plane.subresources.is_clean(key.level, key.slice))
        })
    }

    /// `VICTORY_METAL_DEPTH_SYNC_L2` diagnostics: the bytes a to-native copy
    /// of `key` would move now (matching `DepthCopy::plane_bytes`); `0` when it
    /// needs none.
    pub(crate) fn depth_native_sync_bytes(&self, key: DepthSubresource, last_exit: Option<u64>) -> u64 {
        let planes = self.depth_uavs.lock().unwrap_or_else(|e| e.into_inner());
        let Some(plane) = planes[key.plane].as_ref() else { return 0 };
        if !plane.subresources.needs_copy(key.level, key.slice, DepthFreshness::Native, last_exit) {
            return 0;
        }
        let width = (self.desc.width as u32 >> key.level).max(1) as u64;
        let height = (self.desc.height >> key.level).max(1) as u64;
        let kind = match plane.convert {
            None => DepthCopyKind::Raw,
            Some(DepthConversionPipelines::Buffer(_)) => DepthCopyKind::PackedBuffer,
            Some(DepthConversionPipelines::Texture { .. }) => DepthCopyKind::PackedToNative,
        };
        let mut bytes = super::metal_gpu_profile::depth_copy_bytes(width, height, plane.bytes_per_pixel, kind.convert());
        if kind.direct_shadow() {
            bytes[1] = 0;
        }
        bytes[0] + bytes[1]
    }

    pub(crate) fn depth_written(&self, key: DepthSubresource, side: DepthFreshness) {
        let mut planes = self.depth_uavs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(plane) = &mut planes[key.plane] {
            plane.subresources.set(key.level, key.slice, side);
            self.note_depth_planes(&planes);
        }
    }

    /// A shadow write through an unresolved slot ([`DepthPlaneState::mark_fallback`]).
    fn depth_written_unresolved(&self, key: DepthSubresource, exits: &DepthExits) -> Option<FallbackMark> {
        let mut planes = self.depth_uavs.lock().unwrap_or_else(|e| e.into_inner());
        let plane = planes[key.plane].as_mut()?;
        let mark = plane.subresources.mark_fallback(key.level, key.slice, true, exits.last(self.resource_key), exits.now());
        self.note_depth_planes(&planes);
        Some(mark)
    }

    /// Keeps `depth_dirty` after a change of `planes`, under their lock.
    fn note_depth_planes(&self, planes: &[Option<DepthUavPlane>; 2]) {
        let dirty = super::metal_depth_sync::any_dirty(planes.iter().flatten().map(|plane| &plane.subresources));
        if super::metal_depth_sync::dirty_textures::tracking() {
            // VICTORY_METAL_DEPTH_SPARSE: the sparse copy plan's index of flagged textures.
            super::metal_depth_sync::dirty_textures::track(&self.depth_dirty, self.texture.handle(), dirty);
        } else {
            self.depth_dirty.store(dirty, Ordering::Release);
        }
        use super::metal_depth_sync::native_textures;
        if native_textures::flag_kept() {
            let native = super::metal_depth_sync::any_native_dirty(planes.iter().flatten().map(|plane| &plane.subresources));
            if native_textures::tracking() {
                native_textures::track(&self.depth_native_dirty, self.texture.handle(), native);
            } else {
                self.depth_native_dirty.store(native, Ordering::Release);
            }
        }
        if super::metal_depth_sync::dir_flags() != super::metal_depth_sync::DirFlags::Off {
            let shadow = super::metal_depth_sync::any_shadow_dirty(planes.iter().flatten().map(|plane| &plane.subresources));
            self.depth_shadow_dirty.store(shadow, Ordering::Release);
        }
    }
}

/// The second plan [`DepthUavSync::copy_with`] compares with the one that encodes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlanTwin {
    /// `VICTORY_METAL_DEPTH_SPARSE=compare`: the sparse request.
    Sparse,
    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG=compare`: the native candidates of
    /// textures in both indexes ([`DepthUavSync::narrow_native`]).
    NativeFlag,
}

#[derive(Default)]
pub(crate) struct DepthUavSync {
    /// One per Metal queue (`metal_async_queue::Lane`): the two queues'
    /// copies run at once and each reuses its scratch from offset 0.
    scratch: [Option<Buffer>; 2],
    /// One per Metal queue (`metal_async_queue::Lane`): a barrier's wait
    /// must not be met by the other queue's later signal.
    event: [Option<SharedEvent>; 2],
    value: u64,
    shadow_order: ShadowOrdering,
    clean: CleanDepthRequest,
    exits: DepthExits,
    /// `VICTORY_METAL_DEPTH_FORCE_EXITS`: textures with a write waiting for
    /// an exit since the last present.
    waiting_exit: std::collections::BTreeSet<usize>,
    /// `VICTORY_METAL_DEPTH_SPARSE`: the flagged textures of the last plan.
    dirty: Vec<u64>,
    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG` (`1` or `compare`): the textures with
    /// the native flag set, then those of them in `dirty` ([`Self::narrow_native`]).
    native_index: Vec<u64>,
    native_dirty: Vec<u64>,
}

impl DepthUavSync {
    pub(crate) fn barrier_count(&self) -> u64 {
        self.value
    }

    fn barrier(&mut self, device: &victory_metal::Device, cb: &CommandBuffer) -> victory_metal::Result<()> {
        let next = self.value + 1;
        cb.hazard_boundary();
        if !cb.intra_fence_barrier() {
            let event = &mut self.event[super::metal_async_queue::current().index()];
            if event.is_none() {
                *event = Some(SharedEvent::new(device)?);
            }
            let event = event.as_ref().unwrap();
            super::metal_frame_profile::note_event(cb);
            cb.encode_event_barrier(event, next);
        } else {
            cb.close_independent_fence_group();
        }
        self.value = next;
        self.shadow_order.ordered();
        Ok(())
    }

    /// A barrier before a batch's pass if its shadow accesses need one
    /// ([`ShadowOrdering::needs_barrier`]); its read parts kept by reference
    /// are searched too (`VICTORY_METAL_DEPTH_SPARSE`). `compare`: the twin
    /// ordering decides beside it from the sparse twin's pass.
    pub(super) fn order_shadow_view(
        &mut self,
        device: &victory_metal::Device,
        cb: &CommandBuffer,
        view: &PassView<'_, &MetalTexture>,
    ) -> victory_metal::Result<()> {
        use super::metal_depth_sync::sparse_counts::{self, Count};
        let (shadow, writes) = (&view.pass.shadow, &view.pass.writes);
        let barrier = if view.parts.is_empty() && !self.shadow_order.has_parts() {
            self.shadow_order.needs_barrier(shadow.keys(), writes.keys())
        } else {
            self.shadow_order.needs_barrier_sparse(shadow.keys(), writes.keys(), view.parts)
        };
        if let Some((pass, parts)) = view.twin
            && let Some(twin) = self.shadow_order.twin()
        {
            let sparse = twin.needs_barrier_sparse(pass.shadow.keys(), pass.writes.keys(), parts);
            // Extra: safe, one barrier more. Missing: a hazard.
            sparse_counts::add(Count::OrderExtra, u64::from(sparse && !barrier));
            sparse_counts::compared(Count::OrderCompared, Count::OrderMissing, sparse || !barrier, "shadow barrier");
        }
        if barrier {
            self.barrier(device, cb)?;
        }
        Ok(())
    }

    /// [`Self::shadow_accessed`] of a batch's pass ([`Self::order_shadow_view`]).
    pub(super) fn shadow_accessed_view(&mut self, view: &PassView<'_, &MetalTexture>) {
        let (shadow, writes) = (&view.pass.shadow, &view.pass.writes);
        if view.parts.is_empty() {
            self.shadow_order.accessed(shadow.keys(), writes.keys());
        } else {
            self.shadow_order.accessed_sparse(shadow.keys(), writes.keys(), view.parts);
        }
        if let Some((pass, parts)) = view.twin
            && let Some(twin) = self.shadow_order.twin()
        {
            twin.accessed_sparse(pass.shadow.keys(), pass.writes.keys(), parts);
        }
        self.mark_shadow_writes(writes, &view.pass.resolved_writes);
    }

    /// Shadow writes through a resolved slot make the shadow the fresh
    /// side; the others are [`MetalTexture::depth_written_unresolved`].
    pub(crate) fn shadow_accessed(
        &mut self,
        reads: &DepthPassTargets<'_>,
        writes: &DepthTargets<'_>,
        resolved: &std::collections::BTreeSet<DepthSubresource>,
    ) {
        self.shadow_order.accessed(reads.keys(), writes.keys());
        self.mark_shadow_writes(writes, resolved);
    }

    fn mark_shadow_writes(&mut self, writes: &DepthTargets<'_>, resolved: &std::collections::BTreeSet<DepthSubresource>) {
        use super::metal_frame_profile::{self as profile, Counter};
        let mut marks = [0; 3];
        for (&key, texture) in writes {
            if resolved.contains(&key) {
                texture.depth_written(key, DepthFreshness::Shadow);
                marks[0] += 1;
            } else {
                match texture.depth_written_unresolved(key, &self.exits) {
                    Some(FallbackMark::Marked) => marks[1] += 1,
                    Some(FallbackMark::Deferred) => {
                        marks[2] += 1;
                        if super::metal_depth_sync::force_exits() {
                            self.waiting_exit.insert(texture.resource_key);
                        }
                    }
                    Some(FallbackMark::Unchanged) | None => {}
                }
            }
        }
        profile::count(Counter::DepthMarksResolved, marks[0]);
        profile::count(Counter::DepthMarksFallback, marks[1]);
        profile::count(Counter::DepthMarksDeferred, marks[2]);
    }

    /// `VICTORY_METAL_DEPTH_FORCE_EXITS`: an exit for every texture with a
    /// write waiting since the last present ([`super::metal_depth_sync::force_exits`]).
    pub(crate) fn force_exits(&mut self) {
        for resource in std::mem::take(&mut self.waiting_exit) {
            self.exits.exit(resource);
            super::metal_depth_sync::plan_counts::add(super::metal_depth_sync::plan_counts::Count::ForcedExits, 1);
        }
    }

    /// The title moved `resource` out of UNORDERED_ACCESS (`MetalOp::DepthToNative`).
    pub(crate) fn uav_exit(&mut self, resource: usize) {
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::DepthUavExits, 1);
        self.exits.exit(resource);
    }

    pub(crate) fn last_exit(&self, resource: usize) -> Option<u64> {
        self.exits.last(resource)
    }

    /// The copies `requested` needs, in request order. `by_plane`
    /// (`VICTORY_METAL_DEPTH_DIRTY_PLAN`): each texture's run of requested
    /// subresources is looked at under one lock, and its subresources are
    /// looked up only on a dirty plane ([`DepthPlaneState::dirty`]) or
    /// outside the plane's extent; else each one is looked up under its
    /// own lock. Both give the same list. `count_native`: this plan records
    /// the native flag's per-run counts (one plan of a sync does).
    fn plan_copies<'t>(
        &self,
        requested: &[(&DepthPassTargets<'t>, DepthFreshness)],
        by_plane: bool,
        scratch_plan: &mut DepthScratch,
        unresolved: &mut (u64, u64),
        counted: bool,
        count_native: bool,
    ) -> Vec<(DepthCopy, &'t MetalTexture)> {
        use super::metal_depth_sync::plan_counts::{self, Count};
        use super::metal_depth_sync::{DirFlags, NativeFlag, native_flag_counts};
        let mut copies = Vec::new();
        // Whether it planned a copy.
        let mut plan = |plane: &DepthUavPlane, key: DepthSubresource, to: DepthFreshness, texture: &'t MetalTexture| {
            if !plane.subresources.needs_copy(key.level, key.slice, to, self.exits.last(texture.resource_key)) {
                return false;
            }
            let copy = plane.copy(texture, key, to, scratch_plan);
            if copy.to_native && plane.subresources.fallback_only(key.level, key.slice) {
                unresolved.0 += 1;
                unresolved.1 += copy.plane_bytes().into_iter().sum::<u64>();
            }
            copies.push((copy, texture));
            true
        };
        for &(targets, to) in requested {
            if !by_plane {
                for (&key, &texture) in targets {
                    let planes = texture.depth_uavs.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(plane) = &planes[key.plane] else { continue };
                    plan(plane, key, to, texture);
                }
                continue;
            }
            let (mut runs, mut clean_runs, mut checked, mut flag_skipped) = (0, 0, 0, 0);
            let flag = super::metal_depth_sync::texture_flag();
            // VICTORY_METAL_DEPTH_NATIVE_FLAG: a native request of a texture
            // whose native flag is clear needs no copy.
            let native_flag = if to == DepthFreshness::Native { super::metal_depth_sync::native_flag() } else { NativeFlag::Off };
            let (mut native_skipped, mut native_skipped_keys) = (0, 0);
            // VICTORY_METAL_DEPTH_DIR_FLAGS: a plane clean toward `to` is passed
            // over; `compare` plans in full and checks what it would pass.
            let dir = super::metal_depth_sync::dir_flags();
            let directional = dir == DirFlags::On;
            let (mut dir_runs, mut dir_keys) = (0, 0);
            let mut entries = targets.iter().peekable();
            while let Some((&first, &texture)) = entries.next() {
                let same_texture = |&(next, &next_texture): &(&DepthSubresource, &&MetalTexture)| {
                    next.texture == first.texture && std::ptr::eq(next_texture, texture)
                };
                let flagged_clean = !texture.depth_dirty.load(Ordering::Acquire);
                if flagged_clean && flag == super::metal_depth_sync::Lever::On {
                    // Every plane clean: nothing in this run needs a copy.
                    while entries.next_if(same_texture).is_some() {}
                    runs += 1;
                    clean_runs += 1;
                    flag_skipped += 1;
                    continue;
                }
                let native_clean = native_flag != NativeFlag::Off && !texture.depth_native_dirty.load(Ordering::Acquire);
                if native_clean && native_flag == NativeFlag::On {
                    let mut keys = 1;
                    while entries.next_if(same_texture).is_some() {
                        keys += 1;
                    }
                    runs += 1;
                    native_skipped += 1;
                    native_skipped_keys += keys;
                    continue;
                }
                // A shadow run of a texture clean toward the shadow side, every
                // key inside its planes' extent, needs no copy.
                let covered = |key: &DepthSubresource| super::metal_depth_sync::texture_covers(texture.mips, texture.slices, key);
                let shadow_clean = dir != DirFlags::Off
                    && to == DepthFreshness::Shadow
                    && !texture.depth_shadow_dirty.load(Ordering::Acquire)
                    && covered(&first)
                    && entries.clone().take_while(same_texture).all(|(key, _)| covered(key));
                if shadow_clean && directional {
                    let mut keys = 1;
                    while entries.next_if(same_texture).is_some() {
                        keys += 1;
                    }
                    runs += 1;
                    clean_runs += 1;
                    dir_runs += 1;
                    dir_keys += keys;
                    continue;
                }
                // `compare` only (`native_clean` is never set off).
                let (mut run_keys, mut run_copies) = (0u64, 0u64);
                let planes = texture.depth_uavs.lock().unwrap_or_else(|e| e.into_inner());
                let dirty = [0, 1].map(|plane| planes[plane].as_ref().is_some_and(|plane| plane.subresources.dirty()));
                let mut looked = 0;
                let mut entry = Some(first);
                while let Some(key) = entry {
                    if native_clean {
                        run_keys += 1;
                    }
                    if let Some(plane) = &planes[key.plane] {
                        let looks = plane.subresources.looks(key.level, key.slice, to, directional);
                        // `compare`: what `on` would look up, beside the full look.
                        let dir_looks = dir == DirFlags::Compare && plane.subresources.looks(key.level, key.slice, to, true);
                        if looks {
                            looked += 1;
                            let planned = plan(plane, key, to, texture);
                            run_copies += u64::from(planned);
                            if planned && dir == DirFlags::Compare && !dir_looks && super::metal_depth_sync::plan_counts::dir_mismatch() {
                                tracing::warn!(
                                    texture = first.texture, level = key.level, slice = key.slice, plane = key.plane, ?to,
                                    "Metal depth directional plane passed over a subresource that needs a copy (VICTORY_METAL_DEPTH_DIR_FLAGS=compare)"
                                );
                            }
                        } else if directional && plane.subresources.looks(key.level, key.slice, to, false) {
                            dir_keys += 1;
                        }
                    }
                    entry = entries.next_if(same_texture).map(|(&key, _)| key);
                }
                // `compare`: a shadow run the directional flag passes must plan no copy.
                if shadow_clean && run_copies != 0 && super::metal_depth_sync::plan_counts::dir_mismatch() {
                    tracing::warn!(
                        texture = first.texture, copies = run_copies,
                        "Metal depth shadow flag called a texture clean that needs a copy (VICTORY_METAL_DEPTH_DIR_FLAGS=compare)"
                    );
                }
                // `compare`: a run the flag calls clean must have nothing to look at.
                if flagged_clean && looked != 0 && super::metal_depth_sync::plan_counts::flag_mismatch() {
                    tracing::warn!(
                        texture = first.texture, looked, ?dirty,
                        "Metal depth texture flag called a texture clean that needs a look (VICTORY_METAL_DEPTH_TEXTURE_FLAG=compare)"
                    );
                }
                if native_clean {
                    // Compare: the run the flag would have passed.
                    native_skipped += 1;
                    native_skipped_keys += run_keys;
                    if run_copies != 0 && count_native {
                        native_flag_counts::add(native_flag_counts::Count::Mismatch, 1);
                        tracing::warn!(
                            texture = first.texture, copies = run_copies,
                            "Metal depth native flag called a texture clean that needs a copy (VICTORY_METAL_DEPTH_NATIVE_FLAG=compare)"
                        );
                    }
                }
                runs += 1;
                clean_runs += u64::from(looked == 0);
                checked += looked;
            }
            if count_native && native_skipped != 0 && super::metal_frame_profile::enabled() {
                native_flag_counts::add(native_flag_counts::Count::SkippedRuns, native_skipped);
                native_flag_counts::add(native_flag_counts::Count::SkippedSubresources, native_skipped_keys);
            }
            if counted {
                plan_counts::add(Count::Runs, runs);
                plan_counts::add(Count::RunsClean, clean_runs);
                plan_counts::add(Count::Checked, checked);
                plan_counts::add(Count::FlagSkipped, flag_skipped);
                plan_counts::add(Count::DirRunsSkipped, dir_runs);
                plan_counts::add(Count::DirKeysSkipped, dir_keys);
            }
        }
        copies
    }

    /// `VICTORY_METAL_DEPTH_DIRTY_PLAN=compare`: plans `requested` by planes
    /// beside `copies`, the full lookup's plan, which encodes. Both must name
    /// the same copies in the same order; the first difference of the run is
    /// logged.
    fn compare_plans(&self, requested: &[(&DepthPassTargets<'_>, DepthFreshness)], copies: &[(DepthCopy, &MetalTexture)], counted: bool) {
        use super::metal_depth_sync::plan_counts::{self, Count};
        let planned = self.plan_copies(requested, true, &mut DepthScratch::default(), &mut (0, 0), counted, true);
        plan_counts::add(Count::Compared, 1);
        let same = planned.len() == copies.len()
            && planned.iter().zip(copies).all(|((a, at), (b, bt))| a.key == b.key && a.to_native == b.to_native && std::ptr::eq(*at, *bt));
        if !same && plan_counts::mismatch() {
            let first = planned.iter().map(|(c, _)| (c.key, c.to_native))
                .zip(copies.iter().map(|(c, _)| (c.key, c.to_native)))
                .find(|(a, b)| a != b);
            tracing::warn!(
                by_planes = planned.len(), by_subresources = copies.len(), ?first,
                requested = requested.iter().map(|(targets, _)| targets.len()).sum::<usize>(),
                "Metal depth copy plans differ (VICTORY_METAL_DEPTH_DIRTY_PLAN=compare); the full lookup encodes"
            );
        }
    }

    /// `VICTORY_METAL_DEPTH_NATIVE_FLAG` with the default plan by planes:
    /// keeps in `native_dirty` the textures of `dirty` (just taken) whose
    /// native flag is set, and returns the mode it did so for (`Off`: not
    /// kept). The plan by planes passes the native runs of the others without
    /// a copy, so the sparse native candidates of these alone plan the same
    /// copies in the same order: `On` plans them, `Compare` plans them beside
    /// the full candidates, which encode ([`PlanTwin::NativeFlag`]).
    fn narrow_native(&mut self) -> super::metal_depth_sync::NativeFlag {
        use super::metal_depth_sync::{DirtyPlan, NativeFlag, dirty_plan, native_flag, native_flag_counts, native_textures};
        let mode = native_flag();
        if mode == NativeFlag::Off || !native_textures::tracking() || dirty_plan() != DirtyPlan::On {
            return NativeFlag::Off;
        }
        native_textures::snapshot(&mut self.native_index);
        super::metal_depth_sync::intersect_sorted(&self.dirty, &self.native_index, &mut self.native_dirty);
        if super::metal_frame_profile::enabled() {
            native_flag_counts::add(native_flag_counts::Count::NarrowedTextures, (self.dirty.len() - self.native_dirty.len()) as u64);
        }
        mode
    }

    /// [`Self::copy`] of a batch's pass: `native` (its native reads with the
    /// attachment's loads) and its shadow reads. With read parts kept by
    /// reference (`VICTORY_METAL_DEPTH_SPARSE`), the plan takes their
    /// subresources of flagged textures only ([`sparse_candidates`]): the
    /// same copies. `compare`: the sparse twin's plan is made beside the
    /// expanded one, which encodes, and compared.
    pub(super) fn copy_view(
        &mut self,
        device: &victory_metal::Device,
        cb: &CommandBuffer,
        native: &DepthPassTargets<'_>,
        view: &PassView<'_, &MetalTexture>,
        trace: Option<DepthCopyTrace<'_>>,
    ) -> victory_metal::Result<()> {
        use super::metal_depth_sync::{NativeFlag, dirty_textures};
        if !view.parts.is_empty() {
            dirty_textures::snapshot(&mut self.dirty);
            let narrowed = self.narrow_native();
            let candidates = if narrowed == NativeFlag::On { &self.native_dirty } else { &self.dirty };
            let sparse_native = sparse_candidates(native, view.parts, false, candidates);
            let sparse_shadow = sparse_candidates(&view.pass.shadow, view.parts, true, &self.dirty);
            let requested = [(&sparse_native, DepthFreshness::Native), (&sparse_shadow, DepthFreshness::Shadow)];
            if narrowed == NativeFlag::Compare {
                let narrowed_native = sparse_candidates(native, view.parts, false, &self.native_dirty);
                let twin = [(&narrowed_native, DepthFreshness::Native), (&sparse_shadow, DepthFreshness::Shadow)];
                return self.copy_with(device, cb, &requested, trace, Some((&twin[..], PlanTwin::NativeFlag)));
            }
            return self.copy_with(device, cb, &requested, trace, None);
        }
        let requested = [(native, DepthFreshness::Native), (&view.pass.shadow, DepthFreshness::Shadow)];
        let Some((pass, parts)) = view.twin else {
            return self.copy(device, cb, &requested, trace);
        };
        dirty_textures::snapshot(&mut self.dirty);
        let sparse_native = sparse_candidates(&pass.native, parts, false, &self.dirty);
        let sparse_shadow = sparse_candidates(&pass.shadow, parts, true, &self.dirty);
        let twin = [(&sparse_native, DepthFreshness::Native), (&sparse_shadow, DepthFreshness::Shadow)];
        self.copy_with(device, cb, &requested, trace, Some((&twin[..], PlanTwin::Sparse)))
    }

    pub(super) fn copy(
        &mut self,
        device: &victory_metal::Device,
        cb: &CommandBuffer,
        requested: &[(&DepthPassTargets<'_>, DepthFreshness)],
        trace: Option<DepthCopyTrace<'_>>,
    ) -> victory_metal::Result<()> {
        self.copy_with(device, cb, requested, trace, None)
    }

    /// `twin`: a second request, planned beside `requested` by planes and
    /// compared copy for copy; `requested` alone encodes ([`PlanTwin`]).
    fn copy_with(
        &mut self,
        device: &victory_metal::Device,
        cb: &CommandBuffer,
        requested: &[(&DepthPassTargets<'_>, DepthFreshness)],
        trace: Option<DepthCopyTrace<'_>>,
        twin: Option<(&[(&DepthPassTargets<'_>, DepthFreshness)], PlanTwin)>,
    ) -> victory_metal::Result<()> {
        use super::metal_depth_sync::{DirtyPlan, dirty_plan, plan_counts::{self, Count}};
        let mode = dirty_plan();
        let counted = super::metal_frame_profile::enabled();
        if counted {
            plan_counts::add(Count::Syncs, 1);
            plan_counts::add(Count::Requested, requested.iter().map(|(targets, _)| targets.len() as u64).sum());
        }
        let generation = depth_state_generation();
        let request = || {
            requested.iter().flat_map(|&(targets, to)| {
                targets.iter().map(move |(&key, &texture)| (key, std::ptr::from_ref(texture) as usize, to))
            })
        };
        if mode != DirtyPlan::On && self.clean.holds(generation, request()) {
            if counted {
                plan_counts::add(Count::SyncsCleanShortcut, 1);
            }
            if mode == DirtyPlan::Compare {
                self.compare_plans(requested, &[], counted);
            }
            return Ok(());
        }
        let mut scratch_plan = DepthScratch::default();
        // To-native copies only unresolved writes asked for: (count, bytes).
        let mut unresolved = (0, 0);
        // `VICTORY_METAL_DEPTH_NATIVE_FLAG=compare`: the narrowed twin records
        // the native flag's counts, as `on` plans only it.
        let narrowed_twin = matches!(twin, Some((_, PlanTwin::NativeFlag)));
        let copies = self.plan_copies(requested, mode == DirtyPlan::On, &mut scratch_plan, &mut unresolved, counted, !narrowed_twin);
        if mode == DirtyPlan::Compare {
            self.compare_plans(requested, &copies, counted);
        }
        if let Some((twin, kind)) = twin {
            use super::metal_depth_sync::{native_flag_counts, sparse_counts::{self, Count}};
            let planned = self.plan_copies(twin, true, &mut DepthScratch::default(), &mut (0, 0), false, narrowed_twin);
            let same_copy = |(a, at): &(DepthCopy, &MetalTexture), (b, bt): &(DepthCopy, &MetalTexture)| {
                a.key == b.key && a.to_native == b.to_native && std::ptr::eq(*at, *bt)
            };
            match kind {
                PlanTwin::Sparse => {
                    let same = planned.len() == copies.len() && planned.iter().zip(&copies).all(|(a, b)| same_copy(a, b));
                    sparse_counts::compared(Count::PlanCompared, Count::PlanMismatch, same, "copy plan");
                }
                PlanTwin::NativeFlag => {
                    native_flag_counts::compare_narrowed(&planned, &copies, same_copy);
                }
            }
        }
        if counted {
            plan_counts::add(Count::Copies, copies.len() as u64);
        }
        if copies.is_empty() {
            if mode != DirtyPlan::On {
                self.clean.remember(generation, request());
            }
            return Ok(());
        }
        self.clean.forget();

        // Capped (DEPTH_SCRATCH_CAP): a larger batch runs in rounds that
        // each reuse the scratch from offset 0.
        let bytes = scratch_plan.bytes();
        let scratch = &mut self.scratch[super::metal_async_queue::current().index()];
        if scratch.as_ref().is_none_or(|buffer| buffer.len < bytes) {
            *scratch = Some(device.private_buffer(bytes)?);
        }
        let scratch = scratch.clone().unwrap();
        // Bindless IDs do not declare the guest shader's dependencies.
        self.barrier(device, cb)?;
        // From the first plane written on: a round that fails after an
        // earlier one wrote a plane leaves that partial work in this buffer,
        // and the other queue's readers of the plane wait for it.
        super::metal_async_queue::depth_copies();
        let mut result = Ok(());
        let fused = sync_opt::enabled();
        // Encoders recorded: fused rounds count one, a failed one none.
        let mut encoders = 0;
        for (round, batch) in copies.chunk_by(|a, b| a.0.round == b.0.round).enumerate() {
            debug_assert_eq!(batch[0].0.round, round);
            // The previous round's upload reads the range this download writes.
            if round > 0 && let Err(error) = self.barrier(device, cb) {
                result = Err(error);
                break;
            }
            let phases = scratch_plan.phases(round);
            let recorded;
            (recorded, result) = encode_round(round_encoders(phases, fused), |encoder| match encoder {
                DepthCopyEncoder::Blit { download, upload } => encode_depth_blits(cb, &scratch, batch, download, upload),
                DepthCopyEncoder::Convert => encode_depth_conversions(cb, &scratch, batch),
            });
            encoders += recorded.len();
            if counted {
                sync_opt::round(phases, recorded);
            }
            if result.is_err() {
                break;
            }
        }
        self.barrier(device, cb)?;
        result?;
        profile_depth_copies(&copies);
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::DepthFallbackCopies, unresolved.0);
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::DepthFallbackBytes, unresolved.1);
        if let Some(trace) = trace {
            trace.record(self.value, &copies);
        }
        debug_assert_eq!(encoders, scratch_plan.encoders(fused));
        if super::metal_submit_plan::depth_sync_overruns(encoders) {
            // Counted by the command buffer: the next pass boundary splits it.
            tracing::debug!(
                subresources = copies.len(), rounds = scratch_plan.rounds(), encoders, bytes,
                "Metal depth UAV synchronization ran in capped scratch rounds"
            );
        }
        tracing::trace!(subresources = copies.len(), encoders, "Metal depth UAV synchronization");
        // Both planes are fresh once this buffer ran.
        for (copy, texture) in copies {
            texture.depth_written(copy.key, DepthFreshness::Both);
        }
        Ok(())
    }
}

impl MetalBackend {
    /// Whether `entry` is one of the shared null textures ([`Self::null_texture`]).
    pub(super) fn is_null_texture(&self, entry: DescriptorEntry) -> bool {
        self.null_textures.lock().unwrap_or_else(|e| e.into_inner()).values().any(|(_, e)| *e == entry)
    }

    /// Look up `(texture_type, pixel_format, slices, usage)` if `entry` is a shared null texture.
    pub(super) fn probe_null_texture(&self, entry: DescriptorEntry) -> Option<(u32, u32, u32, u32)> {
        let nulls = self.null_textures.lock().unwrap_or_else(|e| e.into_inner());
        nulls.iter().find_map(|(&(tex_type, fmt, unordered), (_, e))| {
            if *e != entry {
                return None;
            }
            let (_, slices) = null_view_shape_of_type(tex_type);
            let mut usage = format_view::SHADER_READ | format_view::SHADER_WRITE;
            if unordered && format_view::supports_shader_atomic(fmt) {
                usage |= format_view::SHADER_ATOMIC;
            }
            Some((tex_type, fmt, slices, usage))
        })
    }

    /// A null view (D3D12 reads zeros, drops writes): a zeroed 1x1 texture
    /// of the view's type and format, one per (type, format), shared.
    /// Metal has no null texture in an argument buffer that is safe to read.
    fn null_texture(&self, words: Option<&[u32]>, unordered: bool) -> Option<DescriptorEntry> {
        let shape = null_shape(words, unordered);
        self.cached_null(shape).or_else(|| self.make_null(shape, words))
    }

    /// The shared null texture of `shape` if it is made; never waits.
    fn cached_null(&self, shape: NullShape) -> Option<DescriptorEntry> {
        self.null_textures.lock().unwrap_or_else(|e| e.into_inner()).get(&shape.key()).map(|(_, e)| *e)
    }

    /// Makes the null textures `=null` lookups wanted ([`WantedNulls`]).
    /// Called before the boundary takes the descriptor heaps lock: each
    /// waits for its zero blit. Any null published since the last boundary
    /// (here or by a lookup that made its own) moves `heap_epoch`, so this
    /// boundary makes the slots bound `=off` meanwhile again.
    pub(super) fn make_wanted_nulls(&self) {
        let wanted = std::mem::take(&mut WANTED_NULLS.lock().unwrap_or_else(|e| e.into_inner()).0);
        for shape in wanted {
            if self.cached_null(shape).is_none() {
                self.make_null(shape, None);
            }
        }
        super::metal_provisional::note_nulls_published(
            &self.nulls_seen, NULLS_PUBLISHED.load(Ordering::Acquire), &self.heap_epoch);
    }

    /// Makes (and waits for the zero blit of) the null texture of `shape`;
    /// `words` only names the view in a failure.
    fn make_null(&self, shape: NullShape, words: Option<&[u32]>) -> Option<DescriptorEntry> {
        let NullShape { type_, slices, format, unordered } = shape;
        // The cache is not locked across the wait: a `=null` lookup under
        // the heaps lock reads it ([`Self::cached_null`]).
        if let Some(entry) = self.cached_null(shape) {
            return Some(entry);
        }
        let mut null_usage = format_view::SHADER_READ | format_view::SHADER_WRITE;
        if unordered && format_view::supports_shader_atomic(format.0) {
            null_usage |= format_view::SHADER_ATOMIC;
        }
        let desc = TextureDescriptor {
            pixel_format: format,
            width: 1,
            height: 1,
            depth: 1,
            array_length: 1, // one slice, or one cube (whose 6 faces are `slices`)
            type_,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: WMTTextureUsage(null_usage),
            options: sys::WMTResourceOptions(0x20),
        };
        let _pool = victory_metal::Pool::new();
        let texture = match self.device.new_texture(&desc) {
            Ok(t) => t,
            Err(_) => {
                fail("null texture", None, words);
                return None;
            }
        };
        // Publish the shared null only after the zero blit succeeds for every face.
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const SIZE: usize = 64 << 10;
        // SAFETY: this fresh zeroed allocation outlives the buffer and the GPU wait.
        let staging = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if staging.is_null() { return None; }
        let memory = UploadMemory(staging);
        let buffer = unsafe { self.device.wrap(memory.0, SIZE as u64) }.ok()?;
        let cb = self.queue.command_buffer().ok()?;
        let mut blit = cb.blit_encoder().ok()?;
        for slice in 0..slices {
            blit.copy_from_buffer_to_texture(&buffer, 0, 256, 256, [1, 1, 1], &texture, slice, 0, [0, 0, 0]);
        }
        blit.try_finish().ok()?;
        self.note_commit_residency();
        let cb = super::metal_shutdown::commit(cb)?;
        self.wait_for_gpu(&cb, "null texture upload").ok()?;
        let id = texture.gpu_resource_id();
        if id == 0 {
            fail("null texture id", None, words);
            return None;
        }
        let entry = DescriptorEntry::texture(id, 0.0, 0);
        let mut null_textures = self.null_textures.lock().unwrap_or_else(|e| e.into_inner());
        // Made twice by a race: the first one made stays resident.
        if let Some((_, e)) = null_textures.get(&shape.key()) {
            return Some(*e);
        }
        self.add_texture_residency(&texture, false);
        null_textures.insert(shape.key(), (texture, entry));
        // Under the cache lock, so a lookup that missed read the count first.
        NULLS_PUBLISHED.fetch_add(1, Ordering::AcqRel);
        Some(entry)
    }
}

/// The null texture format standing for DXGI format `dxgi`: itself when
/// Metal has it and it is neither depth nor block compressed, else RGBA8.
fn null_format(dxgi: Option<u32>) -> WMTPixelFormat {
    dxgi.filter(|&f| f != 0)
        .filter(|&f| format_props(crate::resource::pc_format(f) as i32).is_some_and(|p| !p.depth_stencil && p.block_width <= 1))
        .and_then(pixel_format)
        .unwrap_or(WMTPixelFormat::WMTPixelFormatRGBA8Unorm)
}

/// The null of a view described by `words` (its D3D12 dimension and
/// format), or of none: a 2D RGBA8 one.
fn null_shape(words: Option<&[u32]>, unordered: bool) -> NullShape {
    let dim = words.and_then(|w| w.get(1).copied()).unwrap_or(4);
    let (type_, slices) = null_view_shape(dim, unordered);
    NullShape { type_: WMTTextureType(type_ as u32), slices, format: null_format(words.and_then(|w| w.first().copied())), unordered }
}

/// The null of a sampled view of Metal type `type_` of a resource in DXGI
/// format `dxgi`, for a view the title gave no description of.
fn null_shape_of_view(type_: WMTTextureType, dxgi: u32) -> NullShape {
    let (type_, slices) = null_view_shape_of_type(type_.0);
    NullShape { type_: WMTTextureType(type_ as u32), slices, format: null_format(Some(dxgi)), unordered: false }
}

/// The pixel format of a view in DXGI format `wanted` of texture `t`, as
/// Metal allows it (a disallowed view is an assertion that kills the
/// thread, not an error):
/// - a depth texture: a stencil view for 8-bit integer / stencil formats,
///   else its own depth format (D3D12 reads depth as a colour format; a
///   depth view samples the same value in red);
/// - a colour texture: `wanted` only if its texel or block size is the
///   texture's (Metal's pixel format views), else its own format;
/// - either: its own format if the texture has no `PixelFormatView` for
///   that view ([`MetalTexture::view_allowed`]).
fn view_format(t: &MetalTexture, wanted: u32, plane: u32) -> WMTPixelFormat {
    let format = metal_view_format(t, wanted, plane);
    if t.view_allowed(format, "texture view") { format } else { t.pixel }
}

/// A colour view that names no format, or one of another storage, reads
/// the texture in [`MetalTexture::default_view_pixel`].
fn metal_view_format(t: &MetalTexture, wanted: u32, plane: u32) -> WMTPixelFormat {
    if t.is_depth() {
        return WMTPixelFormat(depth_view_pixel(t.pixel.0, wanted, plane));
    }
    if wanted == 0 {
        return t.default_view_pixel();
    }
    let own = format_props(crate::resource::pc_format(t.desc.format) as i32);
    let want = format_props(crate::resource::pc_format(wanted) as i32);
    let (Some(own), Some(want)) = (own, want) else { return t.default_view_pixel() };
    if own.depth_stencil {
        return WMTPixelFormat(depth_view_pixel(t.pixel.0, wanted, plane));
    }
    if !super::metal_texture_view::same_color_storage(own, want) {
        return t.default_view_pixel();
    }
    let target = pixel_format(wanted).unwrap_or(t.pixel);
    if (own.block_width > 1 || own.block_height > 1) && !bc_view_compatible(t.pixel, target) {
        note_bc_view_kept(t, wanted);
        return t.pixel;
    }
    target
}

/// Logs (once per texture and view format, 64 pairs at most) a view of
/// block-compressed memory in another compression, which reads the texture
/// in its own: BC7 texels of BC5 memory, say. macbox-gdk's
/// `MACBOX_METAL_BC_CASTS` makes such memory a texture of its own; this
/// says whether the title does it here.
fn note_bc_view_kept(t: &MetalTexture, wanted: u32) {
    static SEEN: Mutex<Option<HashSet<(u32, u32)>>> = Mutex::new(None);
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        if seen.len() >= 64 || !seen.insert((t.desc.format, wanted)) {
            return;
        }
    }
    tracing::warn!(
        format = t.desc.format, view = wanted, width = t.desc.width, height = t.desc.height,
        "Metal texture: block-compressed view in another compression reads the texture's own"
    );
}

/// Metal only allows block-compressed texture views within the same BC family.
fn bc_view_compatible(src: WMTPixelFormat, dst: WMTPixelFormat) -> bool {
    use WMTPixelFormat as P;
    if src == dst {
        return true;
    }
    matches!(
        (src, dst),
        (P::WMTPixelFormatBC1_RGBA, P::WMTPixelFormatBC1_RGBA_sRGB)
            | (P::WMTPixelFormatBC1_RGBA_sRGB, P::WMTPixelFormatBC1_RGBA)
            | (P::WMTPixelFormatBC2_RGBA, P::WMTPixelFormatBC2_RGBA_sRGB)
            | (P::WMTPixelFormatBC2_RGBA_sRGB, P::WMTPixelFormatBC2_RGBA)
            | (P::WMTPixelFormatBC3_RGBA, P::WMTPixelFormatBC3_RGBA_sRGB)
            | (P::WMTPixelFormatBC3_RGBA_sRGB, P::WMTPixelFormatBC3_RGBA)
            | (P::WMTPixelFormatBC4_RUnorm, P::WMTPixelFormatBC4_RSnorm)
            | (P::WMTPixelFormatBC4_RSnorm, P::WMTPixelFormatBC4_RUnorm)
            | (P::WMTPixelFormatBC5_RGUnorm, P::WMTPixelFormatBC5_RGSnorm)
            | (P::WMTPixelFormatBC5_RGSnorm, P::WMTPixelFormatBC5_RGUnorm)
            | (P::WMTPixelFormatBC6H_RGBFloat, P::WMTPixelFormatBC6H_RGBUfloat)
            | (P::WMTPixelFormatBC6H_RGBUfloat, P::WMTPixelFormatBC6H_RGBFloat)
            | (P::WMTPixelFormatBC7_RGBAUnorm, P::WMTPixelFormatBC7_RGBAUnorm_sRGB)
            | (P::WMTPixelFormatBC7_RGBAUnorm_sRGB, P::WMTPixelFormatBC7_RGBAUnorm)
    )
}

/// The view type `wanted` if Metal allows it on `t` (a disallowed view type
/// is an assertion, like a format), else the texture's own type.
fn view_type(t: &MetalTexture, wanted: WMTTextureType, slices: u32) -> WMTTextureType {
    use WMTTextureType as T;
    let base = t.type_;
    let square = u64::from(t.desc.height) == t.desc.width;
    let ok = match (base, wanted) {
        (b, w) if b == w => true,
        (T::WMTTextureType2D | T::WMTTextureType2DArray, T::WMTTextureType2D | T::WMTTextureType2DArray) => true,
        (T::WMTTextureType2DArray, T::WMTTextureTypeCube) => square && slices == 6,
        (T::WMTTextureType2DArray, T::WMTTextureTypeCubeArray) => square && slices % 6 == 0 && slices > 0,
        _ => false,
    };
    if !ok {
        return base;
    }
    // A single-slice 2D view of an array, or an array view of one slice.
    match wanted {
        T::WMTTextureType2D if slices > 1 => T::WMTTextureType2DArray,
        w => w,
    }
}

#[cfg(test)]
#[test]
fn refresh_monitors_cpu_writes_movies_and_glyph_atlases() {
    assert!(!monitor_cpu_texture(false, false, true, true, true, true));
    assert!(!monitor_cpu_texture(true, true, false, true, false, true));
    assert!(!monitor_cpu_texture(true, false, false, false, false, false));
    assert!(monitor_cpu_texture(true, true, true, false, false, false));
    assert!(monitor_cpu_texture(true, true, false, true, true, false));
    assert!(monitor_cpu_texture(true, false, false, true, false, false));
    assert!(monitor_cpu_texture(true, false, false, false, false, true));
}

#[cfg(test)]
#[test]
fn texture_descriptor_rejects_dimensions_before_allocation() {
    let mut d = ResourceDesc::from_words(&[0; 14]);
    d.dimension = TEXTURE_2D;
    d.width = 16384;
    d.height = 1;
    d.depth_or_array_size = 1;
    let pixel = WMTPixelFormat::WMTPixelFormatRGBA8Unorm;
    assert!(checked_texture_descriptor(&d, pixel, true, 0).is_some());
    d.width = 16385;
    assert!(checked_texture_descriptor(&d, pixel, true, 0).is_none());
    d.width = u64::MAX;
    assert!(checked_texture_descriptor(&d, pixel, true, 0).is_none());
}

#[cfg(test)]
#[test]
fn texture_descriptor_sets_format_views_only_for_kinds_that_need_them() {
    use WMTPixelFormat as P;
    let desc = |format: u32, flags: u32, pixel: P| {
        let mut d = ResourceDesc::from_words(&[0; 14]);
        d.dimension = TEXTURE_2D;
        d.width = 1920;
        d.height = 1080;
        d.depth_or_array_size = 1;
        d.format = format;
        d.flags = flags;
        let views = format_view::format_views(true, made_as(&d, pixel), false);
        checked_texture_descriptor(&d, pixel, views, 0).unwrap().usage.0
    };
    // A color target can be sampled through a guest swizzle.
    assert_eq!(desc(28, RENDER_TARGET, P::WMTPixelFormatRGBA8Unorm), 0x15);
    assert_eq!(desc(40, DEPTH, P::WMTPixelFormatDepth32Float), 0x5);
    // Typeless depth sampled as R32_FLOAT: still only viewed as depth.
    assert_eq!(desc(39, DEPTH, P::WMTPixelFormatDepth32Float), 0x5);
    // Console D16S8 (118) has a stencil plane read through a view.
    assert_eq!(desc(118, DEPTH, P::WMTPixelFormatDepth32Float_Stencil8), 0x15);
    // Typeless colour target, UAV (with ShaderAtomic on atomic-capable formats), title-filled typed texture.
    assert_eq!(desc(27, RENDER_TARGET, P::WMTPixelFormatRGBA8Unorm), 0x15);
    assert_eq!(desc(42, UNORDERED, P::WMTPixelFormatR32Uint), 0x33);
    assert_eq!(desc(17, RENDER_TARGET | UNORDERED, P::WMTPixelFormatRG32Uint), 0x37);
    assert_eq!(desc(41, UNORDERED, P::WMTPixelFormatR32Float), 0x13);
    assert_eq!(desc(28, 0, P::WMTPixelFormatRGBA8Unorm), 0x11);
    // R32_TYPELESS UAV storage is R32Uint with ShaderAtomic, so an R32_UINT /
    // R32_SINT UAV of it may take texture atomics; a typeless RT stays R32Float.
    let storage = |flags: u32| {
        let mut d = ResourceDesc::from_words(&[0; 14]);
        d.format = 39;
        d.flags = flags;
        resource_pixel_format(&d).unwrap()
    };
    assert_eq!(storage(UNORDERED), P::WMTPixelFormatR32Uint);
    assert_eq!(desc(39, UNORDERED, storage(UNORDERED)), 0x33);
    assert_eq!(storage(RENDER_TARGET | UNORDERED), P::WMTPixelFormatR32Uint);
    assert_eq!(desc(39, RENDER_TARGET | UNORDERED, storage(RENDER_TARGET | UNORDERED)), 0x37);
    assert_eq!(storage(RENDER_TARGET), P::WMTPixelFormatR32Float);
    assert_eq!(storage(DEPTH | UNORDERED), P::WMTPixelFormatDepth32Float);
}

#[cfg(test)]
#[test]
fn texture_descriptor_mode2_strips_format_views_from_typed_sampled_rts() {
    use WMTPixelFormat as P;
    let desc = |mode: format_view::LosslessMode, format: u32, flags: u32, pixel: P| {
        let mut d = ResourceDesc::from_words(&[0; 14]);
        d.dimension = TEXTURE_2D;
        d.width = 1920;
        d.height = 1080;
        d.depth_or_array_size = 1;
        d.format = format;
        d.flags = flags;
        let views = format_view::format_views_for_mode(mode, made_as(&d, pixel), false);
        checked_texture_descriptor(&d, pixel, views, 0).unwrap().usage.0
    };
    let mode2 = format_view::LosslessMode::SampledTargets;
    // Typed sampled colour RTs lose PixelFormatView in mode 2 (0x5 vs 0x15 in mode 1).
    assert_eq!(desc(mode2, 28, RENDER_TARGET, P::WMTPixelFormatRGBA8Unorm), 0x5);
    assert_eq!(desc(mode2, 10, RENDER_TARGET, P::WMTPixelFormatRGBA16Float), 0x5);
    assert_eq!(desc(mode2, 24, RENDER_TARGET, P::WMTPixelFormatRGB10A2Unorm), 0x5);
    assert_eq!(desc(mode2, 87, RENDER_TARGET, P::WMTPixelFormatBGRA8Unorm), 0x5);
    // Typeless multi-family RT, UAV RT, packed-float RT, Depth32S8, and title-filled texture keep PFV.
    assert_eq!(desc(mode2, 27, RENDER_TARGET, P::WMTPixelFormatRGBA8Unorm), 0x15);
    assert_eq!(desc(mode2, 28, RENDER_TARGET | UNORDERED, P::WMTPixelFormatRGBA8Unorm), 0x17);
    assert_eq!(desc(mode2, 26, RENDER_TARGET, P::WMTPixelFormatRG11B10Float), 0x15);
    assert_eq!(desc(mode2, 118, DEPTH, P::WMTPixelFormatDepth32Float_Stencil8), 0x15);
    assert_eq!(desc(mode2, 28, 0, P::WMTPixelFormatRGBA8Unorm), 0x11);
    // Depth32Float_Stencil8 no shader reads (DENY_SHADER_RESOURCE = 8) loses
    // PixelFormatView in mode 2 only; with a depth UAV it keeps it.
    const DENY_SHADER_RESOURCE: u32 = 8;
    let mode1 = format_view::LosslessMode::Conservative;
    for format in [20, 45, 118] {
        let unread = DEPTH | DENY_SHADER_RESOURCE;
        assert_eq!(desc(mode2, format, unread, P::WMTPixelFormatDepth32Float_Stencil8), 0x5, "dxgi {format}");
        assert_eq!(desc(mode1, format, unread, P::WMTPixelFormatDepth32Float_Stencil8), 0x15, "dxgi {format}");
        assert_eq!(
            desc(mode2, format, unread | UNORDERED, P::WMTPixelFormatDepth32Float_Stencil8),
            0x15,
            "dxgi {format}"
        );
    }
    // Depth-only storage was already compressible in mode 1 and stays so.
    assert_eq!(desc(mode2, 40, DEPTH, P::WMTPixelFormatDepth32Float), 0x5);
    assert_eq!(desc(mode2, 55, DEPTH, P::WMTPixelFormatDepth16Unorm), 0x5);
}

#[cfg(test)]
#[test]
fn pending_upgrade_evictions_coalesces_and_drains_cleanly() {
    let q = PendingUpgradeEvictions::new();
    let empty = q.take();
    assert!(empty.ids.is_empty() && empty.addresses.is_empty());
    q.push([0, 41, 42].into_iter().collect(), Some(0x1000));
    q.push([42, 43].into_iter().collect(), Some(0x2000));
    let drained = q.take();
    assert_eq!(drained.ids, [41, 42, 43].into_iter().collect());
    assert_eq!(drained.addresses, [0x1000, 0x2000].into_iter().collect());
    let again = q.take();
    assert!(again.ids.is_empty() && again.addresses.is_empty());
}

#[cfg(test)]
#[test]
fn successful_upload_retirement_preserves_descriptor_epoch() {
    let epoch = Arc::new(AtomicU64::new(17));
    let refresh = Arc::new(Mutex::new(TitleTextureRefresh::default()));
    let batch = SubmittedTextureUploads::new(Vec::new(), refresh.clone(), None, epoch.clone());
    batch.retire(Ok(()));
    assert_eq!(epoch.load(Ordering::Acquire), 17);

    let batch = SubmittedTextureUploads::new(Vec::new(), refresh, None, epoch.clone());
    batch.retire(Err(victory_metal::Error("test upload failure".into())));
    assert_eq!(epoch.load(Ordering::Acquire), 18);
}

impl MetalBackend {
    /// `VICTORY_METAL_TEXTURE_CLASSES=1`, on the `metal-texture-classes`
    /// thread: the cached textures by class under the texture cache's lock
    /// (reading the class, bytes, upload count and last lookup of each; no
    /// clone, so nothing it reads can be dropped here), the live textures
    /// outside the cache, then the texture heaps' fill and who holds it, and
    /// the `Metal texture classes` line with what the walk cost.
    pub(crate) fn texture_class_census(&self, frames_3d: u64) {
        use super::metal_texture_classes::{self as classes, Tally};
        let started = Instant::now();
        let now = super::metal_tex_evict::now_ms();
        let mut tally = Tally::default();
        let mut owners = classes::HeapOwners::default();
        let mut in_cache: HashSet<u64> = HashSet::with_capacity(1 << 16);
        // The keys under one hold, then the textures in chunks, each under a
        // hold of its own: the cache's lock is never held for the whole walk
        // (one walk of ~40,000 textures took 17.5 ms in run tcon, cache
        // misses on every texture).
        let (mut lock_wait_us, mut lock_hold_us, mut lock_hold_max_us) = (0u64, 0u64, 0u64);
        let mut hold = |asked: Instant, held: Instant| {
            let (wait, kept) = (held.duration_since(asked).as_micros() as u64, held.elapsed().as_micros() as u64);
            lock_wait_us += wait;
            lock_hold_us += kept;
            lock_hold_max_us = lock_hold_max_us.max(kept);
        };
        let keys: Vec<usize> = {
            let asked = Instant::now();
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let held = Instant::now();
            let keys = textures.iter().filter(|(_, t)| t.is_some()).map(|(&key, _)| key).collect();
            hold(asked, held);
            keys
        };
        for chunk in keys.chunks(classes::CHUNK) {
            let asked = Instant::now();
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let held = Instant::now();
            for t in chunk.iter().filter_map(|key| textures.get(key).and_then(Option::as_ref)) {
                let idle = now.saturating_sub(t.usage.last_ms());
                tally.add(t.class_bits, t.approx_bytes(), t.uploads.load(Ordering::Relaxed), idle);
                if t.memory != 0 {
                    tally.tail.add(t.class_bits, t.mip_chain());
                }
                owners.cache += t.heap_ref.as_ref().map_or(0, HeapRef::size);
                in_cache.insert(Arc::as_ptr(t) as u64);
            }
            drop(textures);
            hold(asked, held);
        }
        let outside_bytes = self.census_outside_cache(&in_cache, &mut owners);
        let heaps_at = Instant::now();
        let heaps = self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()).fill();
        let heaps_us = heaps_at.elapsed().as_micros() as u64;
        let (reuse_entries, reuse) = super::metal_retire::reuse_heap_bytes();
        (owners.reuse_entries, owners.reuse) = (reuse_entries as u64, reuse);
        owners.retired_pending = super::metal_retire::stats().2;
        owners.spare_ready = super::metal_spare_heaps::totals().ready_mib << 20;
        owners.unregistered = live_texture_bytes().saturating_sub(tally.all.bytes + outside_bytes);
        tally.tail.trim = trim::snapshot();
        let walk_us = started.elapsed().as_micros() as u64;
        let mut line = classes::line(frames_3d, &tally, live_texture_bytes(), walk_us, lock_wait_us, lock_hold_us, lock_hold_max_us, heaps, heaps_us,
            &owners);
        line.push_str(&classes::regrow_window_line(frames_3d, tally.tail.trim));
        tracing::info!(line = %line, "Metal texture classes (live title textures by class, VICTORY_METAL_TEXTURE_CLASSES=1)");
        tracing::info!(frames_3d, line = %classes::commit_window_line(),
            "Metal residency census (window since the last census: residency commits by op, adds by cause, texture heaps made)");
        format_view::log_census_summary(frames_3d, "texture_classes");
    }

    /// `crate::up_census`: of the textures placed in title memory, those a
    /// placed texture made later overlaps, the ones of them that still hold
    /// a Metal texture in the cache, its bytes, and those bytes not looked
    /// up for 30 s and 60 s. The cache's lock is held per chunk.
    pub(crate) fn placed_displaced_census(&self) {
        let started = Instant::now();
        let (live, displaced) = crate::resource::displaced_placed_textures();
        let now = super::metal_tex_evict::now_ms();
        let mut walk = crate::up_census::Placed { live, displaced: displaced.len() as u64, ..Default::default() };
        for chunk in displaced.chunks(super::metal_texture_classes::CHUNK) {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(r, host_bytes) in chunk {
                if host_bytes != 0 {
                    walk.displaced_host_copies += 1;
                    walk.displaced_host_bytes += host_bytes;
                }
                let Some(t) = textures.get(&r).and_then(Option::as_ref) else { continue };
                let (bytes, idle) = (t.approx_bytes(), now.saturating_sub(t.usage.last_ms()));
                walk.displaced_metal += 1;
                walk.displaced_metal_bytes += bytes;
                if idle >= 30_000 { walk.displaced_idle30_bytes += bytes; }
                if idle >= 60_000 { walk.displaced_idle60_bytes += bytes; }
            }
        }
        walk.walk_us = started.elapsed().as_micros() as u64;
        crate::up_census::set_placed(walk);
    }

    /// The live title-memory textures not in the cache (`in_cache`: theirs
    /// by `Arc` pointer), from the write registry in chunks: by kind
    /// ([`super::metal_texture_classes::OUTSIDE_KINDS`]), count,
    /// approximate bytes and heap bytes, into `owners`; their approximate
    /// bytes in all. The registry's lock is never held while one is
    /// dropped (its drop takes that lock).
    fn census_outside_cache(&self, in_cache: &HashSet<u64>, owners: &mut super::metal_texture_classes::HeapOwners) -> u64 {
        let ids: Vec<u64> = {
            let writes = self.texture_writes.lock().unwrap_or_else(|e| e.into_inner());
            writes.textures.keys().filter(|id| !in_cache.contains(id)).copied().collect()
        };
        let mut all = 0u64;
        for chunk in ids.chunks(super::metal_texture_classes::CHUNK) {
            let live: Vec<Arc<MetalTexture>> = {
                let writes = self.texture_writes.lock().unwrap_or_else(|e| e.into_inner());
                chunk.iter().filter_map(|id| writes.textures.get(id)?.upgrade()).collect()
            };
            for t in &live {
                let f = t.desc.flags;
                let kind = if f & DEPTH != 0 {
                    3
                } else if f & UNORDERED != 0 {
                    4
                } else if f & RENDER_TARGET != 0 {
                    2
                } else if t.content.lock().unwrap_or_else(|e| e.into_inner()).validity.has_gpu_writes() {
                    1
                } else {
                    0
                };
                let bytes = t.approx_bytes();
                let k = &mut owners.outside[kind];
                k[0] += 1;
                k[1] += bytes;
                k[2] += t.heap_ref.as_ref().map_or(0, HeapRef::size);
                all += bytes;
            }
            drop(live);
        }
        all
    }
}

#[cfg(test)]
#[test]
fn a_late_upload_copy_shows_only_levels_published_before_its_commit() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d, width: 256, height: 256, depth: 1, mips: 5,
        element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_4KB_S,
    }).unwrap();
    let mut old = TextureState {
        published: TextureContent { hash: 7, first_mip: 2, version: 1 },
        validity: Validity::new(&layout, 1),
        bands: Default::default(),
    };
    for mip in 2..5 { old.validity.uploaded(mip, 0, 1); }
    // `upgrade_texture_format_views` reads this before committing the copy.
    let before = (old.published, old.validity.clone());

    // Behind the copy: an upload of mips 0..3 (mip 2 refreshed) committed
    // after the copy and published to `old` (as `TextureUpload::publish`),
    // then a title write to mip 0.
    for mip in 0..3 { old.validity.uploaded(mip, 0, 2); }
    old.published = TextureContent { hash: 9, first_mip: 0, version: 2 };
    let start = old.validity.sub_range(0, 0).unwrap().start;
    assert!(old.validity.written(start..start + 16));

    let (published, validity) = copied_content(before, &old);
    assert_eq!((published.first_mip, published.hash), (2, 7), "no level the copy may have missed");
    assert_eq!(validity.filled_from((0, 5), (0, 1)), 2, "mips 0 and 1 stay holes");
    for mip in 0..3 { assert!(validity.needs_upload(mip, 0, false), "mip {mip} stages again"); }
    for mip in 3..5 { assert!(!validity.needs_upload(mip, 0, false), "mip {mip} untouched since the read: copied"); }
    assert!(validity.dirty_from(0) && !validity.complete());

    // A failure since of an upload the read showed: nothing is published.
    old.published = TextureContent { hash: 0, first_mip: 5, version: 2 };
    let (published, _) = copied_content((TextureContent { hash: 7, first_mip: 2, version: 1 }, Validity::new(&layout, 1)), &old);
    assert_eq!((published.first_mip, published.hash), (5, 0));
}

/// Astra P2 #1: a `=null` view gets a null of its own type and format, as
/// `Shown::Nothing` does: the title's description when there is one, else
/// the resource's type (never a 2D null for a 3D, cube or array view).
#[cfg(test)]
#[test]
fn a_coarser_null_has_the_views_type_and_format() {
    use WMTTextureType as T;
    let rgba8 = WMTPixelFormat::WMTPixelFormatRGBA8Unorm;
    // Undescribed views: the resource's type; BC7 (98) is not a null format.
    for (type_, slices) in [
        (T::WMTTextureType2D, 1),
        (T::WMTTextureType2DArray, 1),
        (T::WMTTextureType3D, 1),
        (T::WMTTextureTypeCube, 6),
        (T::WMTTextureTypeCubeArray, 6),
    ] {
        let shape = null_shape_of_view(type_, 98);
        assert_eq!(shape, NullShape { type_, slices, format: rgba8, unordered: false }, "{type_:?}");
    }
    assert_eq!(null_shape_of_view(T::WMTTextureType2D, 2).format, WMTPixelFormat::WMTPixelFormatRGBA32Float);
    // Described views: as `Shown::Nothing` (`null_texture(words, false)`).
    let mut cube = [0u32; 10];
    cube[0] = 28;
    cube[1] = 9;
    assert_eq!(null_shape(Some(&cube), false), NullShape { type_: T::WMTTextureTypeCube, slices: 6, format: rgba8, unordered: false });
    let mut volume = [0u32; 10];
    volume[1] = 8;
    assert_eq!(null_shape(Some(&volume), false).type_, T::WMTTextureType3D);
    // No description at all: the 2D RGBA8 one, as before.
    assert_eq!(null_shape(None, false), NullShape { type_: T::WMTTextureType2D, slices: 1, format: rgba8, unordered: false });
}

/// Astra P2 #2: a `=null` lookup under the heaps lock never makes a null
/// (that waits for the GPU); it records it once, made before the next lock.
#[cfg(test)]
#[test]
fn wanted_nulls_are_recorded_once() {
    let mut wanted = WantedNulls::default();
    let cube = null_shape_of_view(WMTTextureType::WMTTextureTypeCube, 98);
    let flat = null_shape_of_view(WMTTextureType::WMTTextureType2D, 98);
    assert!(wanted.want(cube));
    assert!(!wanted.want(cube));
    assert!(wanted.want(flat));
    assert_eq!(wanted.0, [cube, flat]);
    assert_ne!(cube.key(), flat.key());
}

/// Astra Max P2: a slot bound as `=off` because its `=null` lookup missed
/// is made again once [`MetalBackend::make_wanted_nulls`] publishes a null,
/// and is never observed meanwhile (no gen skip, no park). A slot made with
/// its null cached carries no pending count and stays kept: no churn.
#[cfg(test)]
#[test]
fn null_fallback_slot_is_remade_once_the_null_is_published() {
    let token = |null_pending| ProvisionalToken {
        texture: std::sync::Weak::new(), levels: (0, 4), slices: (0, 1), filled: 2, generation: 7,
        observed: UNOBSERVED, null_pending,
    };
    let fell_back = token(Some(NULLS_PUBLISHED.load(Ordering::Acquire)));
    let null_cached = token(None);
    assert!(!fell_back.null_published(), "kept until its null is published");
    // What `make_null` does as it publishes, under `make_wanted_nulls`.
    NULLS_PUBLISHED.fetch_add(1, Ordering::AcqRel);
    assert!(fell_back.null_published(), "made again with the null");
    assert!(!null_cached.null_published(), "a slot made with the null stays kept");
}
