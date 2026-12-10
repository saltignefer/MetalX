//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(any(windows, test))]
pub(crate) mod raw_view;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

/// Sparse groups of 64 dirty cells. Bulk copies mark each group once, and
/// repeated writes before a drain occupy the same bit.
#[cfg(any(windows, test))]
#[derive(Default)]
struct DirtyCells(std::collections::BTreeMap<u32, u64>);

#[cfg(any(windows, test))]
impl DirtyCells {
    fn mark(&mut self, slots: std::ops::Range<u32>) {
        if slots.is_empty() { return; }
        let last = slots.end - 1;
        for word in slots.start / 64..=last / 64 {
            let low = slots.start.saturating_sub(word * 64);
            let high = (last - word * 64).min(63);
            *self.0.entry(word).or_default() |= (u64::MAX << low) & (u64::MAX >> (63 - high));
        }
    }

    /// The first `limit` dirty slots, left queued.
    fn peek(&self, limit: usize) -> Vec<u32> {
        self.0.iter().flat_map(|(&word, &bits)| {
            let mut bits = bits;
            std::iter::from_fn(move || {
                if bits == 0 { return None; }
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                Some(word * 64 + bit)
            })
        }).take(limit).collect()
    }

    fn slots(self) -> impl Iterator<Item = u32> {
        self.0.into_iter().flat_map(|(word, mut bits)| std::iter::from_fn(move || {
            if bits == 0 { return None; }
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            Some(word * 64 + bit)
        }))
    }
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<DirtyCells>,
    #[cfg(windows)]
    pending_any: MetalPending,
    /// The native Metal backend reads every slot ([`Heap::queue_all_for_metal`]).
    #[cfg(windows)]
    metal_all: std::sync::atomic::AtomicBool,
    #[cfg(windows)]
    pub(crate) metal_slots: std::sync::OnceLock<std::sync::Arc<crate::backend::metal::MetalSlotCache>>,
    /// Logged as clamping computed view indices (`backend::metal_memory::note_index_clamp`).
    #[cfg(windows)]
    pub(crate) metal_clamp_logged: std::sync::atomic::AtomicBool,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    #[cfg(windows)]
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in std::mem::take(&mut *pending).slots() {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// Preserve the exact descriptor address, including an offset within the slot.
    #[cfg(windows)]
    pub(crate) fn deferred_slot(&self, index: u32, handle: u64) -> crate::backend::metal_submit_plan::DeferredSlot {
        crate::backend::metal_submit_plan::DeferredSlot { heap: std::ptr::from_ref(self) as usize, index, handle, twin: None }
    }

    #[cfg(any(windows, test))]
    pub(crate) fn count(&self) -> u32 {
        self.desc.count
    }

    /// Drains pending shader-visible descriptor writes for the native Metal backend.
    #[cfg(windows)]
    pub(crate) fn take_pending(&self) -> impl Iterator<Item = u32> + use<> {
        let dirty = if self.pending_any.take() {
            std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            DirtyCells::default()
        };
        dirty.slots()
    }

    /// Up to `limit` slots queued for [`Heap::take_pending`], left queued
    /// (`VICTORY_METAL_TEX_OFFLOCK_ALLOC`: the textures they name are made
    /// before the boundary takes them).
    #[cfg(windows)]
    pub(crate) fn peek_pending(&self, limit: usize) -> Vec<u32> {
        if self.pending_any.clean() {
            return Vec::new();
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).peek(limit)
    }

    /// Whether no write is queued for [`Heap::take_pending`] and no drain
    /// of earlier ones is still publishing: the Metal heap is current.
    #[cfg(windows)]
    pub(crate) fn metal_clean(&self) -> bool {
        self.pending_any.clean()
    }

    /// Taken before [`Heap::take_pending`] and held until the drained
    /// slots are published: the heap is not clean meanwhile.
    #[cfg(windows)]
    pub(crate) fn begin_metal_drain(&self) -> MetalDrain<'_> {
        self.pending_any.begin_drain()
    }

    /// The native Metal backend reads slots of this heap by number (view
    /// tables, `backend::metal_memory::ViewTables`): from now on writes are
    /// queued for [`Heap::take_pending`] with a host heap behind it too.
    #[cfg(windows)]
    pub(crate) fn queue_all_for_metal(&self) {
        self.metal_all.store(true, std::sync::atomic::Ordering::Release);
    }

    #[cfg(windows)]
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

/// Root parameter indices in a translated shader are bytes. Each shader
/// stage consumes its own changes (a pixel pack cannot clean a vertex pack).
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct RootMask([u64; 4]);

#[cfg(any(windows, test))]
impl RootMask {
    pub(crate) const ALL: Self = Self([u64::MAX; 4]);

    pub(crate) fn mark(&mut self, slot: u8) {
        self.0[usize::from(slot / 64)] |= 1 << (slot % 64);
    }

    pub(crate) fn contains(self, slot: u8) -> bool {
        self.0[usize::from(slot / 64)] & (1 << (slot % 64)) != 0
    }

    pub(crate) fn intersects(self, other: Self) -> bool {
        self.0.iter().zip(other.0).any(|(a, b)| a & b != 0)
    }
    /// Preserve the packed words of every clean parameter, including holes
    /// and multiple dwords belonging to the same parameter.
    pub(crate) fn patch_words(self, used: Self, words: &[victory_shader::emit::UserData],
        bytes: &mut [u8], value: impl Fn(&victory_shader::emit::UserData) -> u32)
    {
        if !self.intersects(used) { return; }
        for word in words {
            if self.contains(word.slot) {
                let at = word.index as usize * 4;
                bytes[at..at + 4].copy_from_slice(&value(word).to_le_bytes());
            }
        }
    }
}

/// Whether slots wait for the native Metal backend's drain
/// ([`Heap::take_pending`]), and how many drains are still publishing.
/// A binder that finds neither skips the drain and its locks.
#[cfg(any(windows, test))]
#[derive(Default)]
pub(crate) struct MetalPending {
    any: std::sync::atomic::AtomicBool,
    draining: std::sync::atomic::AtomicU32,
}

/// A drain in progress ([`MetalPending::begin_drain`]).
#[cfg(any(windows, test))]
pub(crate) struct MetalDrain<'a>(&'a MetalPending);

#[cfg(any(windows, test))]
impl MetalPending {
    /// A slot was queued (under the pending lock).
    fn note(&self) {
        self.any.store(true, Ordering::SeqCst);
    }

    /// Whether slots were queued since the last take; clears it.
    fn take(&self) -> bool {
        self.any.swap(false, Ordering::SeqCst)
    }

    /// Before [`Self::take`]: a binder that sees the queue empty then sees
    /// this drain until it is dropped (all four accesses are sequentially
    /// consistent, so the count rises before the flag clears).
    fn begin_drain(&self) -> MetalDrain<'_> {
        self.draining.fetch_add(1, Ordering::SeqCst);
        MetalDrain(self)
    }

    fn clean(&self) -> bool {
        !self.any.load(Ordering::SeqCst) && self.draining.load(Ordering::SeqCst) == 0
    }
}

#[cfg(any(windows, test))]
impl Drop for MetalDrain<'_> {
    fn drop(&mut self) {
        self.0.draining.fetch_sub(1, Ordering::SeqCst);
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// each heap's range, address and description, taken when it registers
/// (a registered heap's description never changes), so neither this list
/// nor its copy for [`shader_heap_unlocked`] reads another heap.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::Mutex<Vec<crate::backend::metal_cbv_wt::HeapAt>> = std::sync::Mutex::new(Vec::new());

/// W12-39 (`VICTORY_METAL_CBV_WRITE_THROUGH=1`): the first registered
/// heap `pick` takes, read from the copy kept beside [`SHADER_HEAPS`]
/// without its mutex: `Some(None)` when none is, `None` with the lever off
/// or when the copy cannot say (ask the mutex).
#[cfg(windows)]
fn shader_heap_unlocked(pick: impl Fn(u64, u64) -> bool) -> Option<Option<crate::backend::metal_cbv_wt::HeapAt>> {
    use crate::backend::metal_cbv_wt as wt;
    if !wt::enabled() {
        return None;
    }
    match wt::SHADER_HEAP_RANGES.find(pick) {
        wt::Found::Heap(at) => Some(Some(at)),
        wt::Found::None => Some(None),
        wt::Found::Unknown => None,
    }
}

/// With the lever on, [`SHADER_HEAPS`] copied for [`shader_heap_unlocked`]
/// (under its mutex, after each change and before a dropped heap is freed).
/// The entries already hold each heap's description: no heap is read, so a
/// heap another thread is dropping is never borrowed here.
#[cfg(windows)]
fn shader_heaps_changed(heaps: &[crate::backend::metal_cbv_wt::HeapAt]) {
    use crate::backend::metal_cbv_wt as wt;
    if wt::enabled() {
        wt::SHADER_HEAP_RANGES.store(heaps);
    }
}

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    if let Some(found) = shader_heap_unlocked(|start, end| (start..end).contains(&handle)) {
        // The index from the copy's description: the heap is not read here.
        let found = found?;
        let index = found.index(handle)?;
        // SAFETY: as the mutex path's: registered heaps are live (removed
        // from the copy before they are freed).
        return Some((unsafe { &*(found.heap as *const Heap) }, index));
    }
    let heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let found = heaps.iter().find(|at| (at.start..at.end).contains(&handle))?;
    let index = found.index(handle)?;
    // SAFETY: registered heaps are live (removed when dropped).
    Some((unsafe { &*(found.heap as *const Heap) }, index))
}

/// The shader-visible heap that owns a whole copied range. If a
/// registered heap overlaps just part of it, mirror each slot separately.
#[cfg(windows)]
fn shader_range(dst: u64, len: u64, kind: u32) -> Option<(&'static Heap, u32)> {
    let end = dst.checked_add(len)?;
    if let Some(found) = shader_heap_unlocked(|start, limit| start < end && dst < limit) {
        // Checked against the copy's description: the heap is not read here.
        let found = found?;
        if dst < found.start || end > found.end {
            return None;
        }
        let first = found.index(dst)?;
        if found.kind != kind || found.handle(first) != Some(dst) {
            return None;
        }
        // SAFETY: as the mutex path's: registered heaps are live (removed
        // from the copy before they are freed).
        return Some((unsafe { &*(found.heap as *const Heap) }, first));
    }
    let heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let found = *heaps.iter().find(|at| at.start < end && dst < at.end)?;
    if dst < found.start || end > found.end {
        return None;
    }
    let first = found.index(dst)?;
    if found.kind != kind || found.handle(first) != Some(dst) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped).
    Some((unsafe { &*(found.heap as *const Heap) }, first))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
#[cfg(windows)]
fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    mirror_slots(heap, index, handle, 1);
}

#[cfg(windows)]
fn mirror_slots(heap: &Heap, first: u32, handle: u64, count: u32) {
    let ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Descriptor);
    let slots = first..first + count;
    if let Some(cache) = heap.metal_slots.get() {
        let step = u64::from(increment(heap.desc.kind).expect("shader-visible heap kind"));
        for index in slots.clone() {
            cache.note_title_write(index, handle + u64::from(index - first) * step);
        }
        // W1 (`VICTORY_METAL_SLOT_WRITE_AHEAD=1`): pool alias buffer
        // slots are written now; before the slots are queued below, so
        // a drain that meets them finds their stamps.
        if crate::backend::metal_pure_slots::ahead() {
            crate::backend::metal::write_ahead(heap, first, handle, count, step);
        }
        // W12-39 (`VICTORY_METAL_CBV_WRITE_THROUGH=1`): pool constant
        // buffer views resolved now, into the slots' prepared answers;
        // before the slots are queued below, so a drain that meets them
        // finds the answers (`backend::metal_cbv_wt`).
        if crate::backend::metal_cbv_wt::enabled() {
            crate::backend::metal::cbv_write_through(heap, first, handle, count, step);
        }
    }
    let mut pending = crate::free_run::threads::pending_lock(&heap.pending, ours.on());
    match heap.host.get() {
        None => {
            pending.mark(slots);
            heap.pending_any.note();
        }
        Some(host) => {
            if heap.metal_all.load(std::sync::atomic::Ordering::Acquire) {
                pending.mark(slots.clone());
                heap.pending_any.note();
            }
            drop(pending);
            if let Some(host) = host
                && let Some(step) = increment(heap.desc.kind).map(u64::from)
            {
                for index in slots {
                    host.mirror(index, handle + u64::from(index - first) * step, false);
                }
            }
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that host heap instance (`id`) still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|at| at.heap == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(id, first, n);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|entry| entry.heap != at);
        shader_heaps_changed(&heaps);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The DXGI format the view names (0: none, the resource's own).
    #[cfg(windows)]
    pub(crate) fn format(&self) -> u32 {
        if self.described == 0 { 0 } else { self.desc[0] }
    }

    /// A depth view's `D3D12_DSV_FLAGS` (`READ_ONLY_DEPTH` 1,
    /// `READ_ONLY_STENCIL` 2); 0 without a description, which writes both.
    #[cfg(windows)]
    pub(crate) fn dsv_flags(&self) -> u32 {
        if self.described == 0 { 0 } else { self.desc[2] }
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

// Generations never move once published. Pages are allocated only as the
// table grows, and readers do not need the mutex that owns the views.
use std::sync::{OnceLock, atomic::{AtomicU32, Ordering}};
use std::sync::atomic::AtomicU64;
const GENERATION_PAGE_BITS: usize = 16;
const GENERATION_PAGE_SIZE: usize = 1 << GENERATION_PAGE_BITS;
struct Generations {
    pages: [OnceLock<Box<[AtomicU32]>>; GENERATION_PAGE_SIZE],
}

impl Generations {
    const fn new() -> Self {
        Self { pages: [const { OnceLock::new() }; GENERATION_PAGE_SIZE] }
    }

    fn set(&self, i: u32, generation: u32) {
        let i = i as usize;
        let page = self.pages[i >> GENERATION_PAGE_BITS].get_or_init(|| {
            (0..GENERATION_PAGE_SIZE).map(|_| AtomicU32::new(0)).collect()
        });
        page[i & (GENERATION_PAGE_SIZE - 1)].store(generation, Ordering::Release);
    }

    fn get(&self, i: u32) -> u32 {
        let i = i as usize;
        self.pages[i >> GENERATION_PAGE_BITS].get().map_or(0, |page| {
            page[i & (GENERATION_PAGE_SIZE - 1)].load(Ordering::Acquire)
        })
    }
}

static LIVE_GENERATIONS: Generations = Generations::new();

/// What a buffer slot's entry was resolved against: the title memory
/// registry ([`crate::backend::title_memory::title_memory_generation`]) and
/// the backend's wrappers ([`slot_memory_changed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotMemory {
    pub(crate) title: u64,
    pub(crate) wrappers: u64,
}

static SLOT_WRAPPERS: AtomicU64 = AtomicU64::new(1);
/// (Uncounted: no token reads these, wrapper changes leave pool stamps.)
static WRAPPER_GENS: crate::remap_epoch::Epochs = crate::remap_epoch::Epochs::uncounted();

#[cfg(any(windows, test))]
pub(crate) fn slot_memory_changed_range(at: u64, len: u64, source: crate::backend::metal_refresh_ahead::BumpSource) {
    WRAPPER_GENS.note_range(at as usize, len as usize);
    crate::backend::metal_refresh_ahead::note_bump(source, at, len);
    slot_memory_changed();
}


/// Remaps of title memory only (`metal::title_memory_changed`, which every
/// remap, unmap and release reaches), by range: what a pool alias slot's
/// address depends on besides the registry ([`SlotScope::Pool`]). Byte
/// copies and wrapper evictions do not move it.
static REMAP_GENS: crate::remap_epoch::Epochs = crate::remap_epoch::Epochs::new();

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn title_remapped_range(at: u64, len: u64) {
    REMAP_GENS.note_range(at as usize, len as usize);
}

/// A guest remap, wrapper eviction or title backing retirement may change
/// what a buffer slot resolves to: every buffer slot stamp goes stale.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn slot_memory_changed() {
    SLOT_WRAPPERS.fetch_add(1, Ordering::AcqRel);
}

#[cfg_attr(not(windows), allow(dead_code))]
impl SlotMemory {
    pub(crate) fn for_range(at: u64, len: u64) -> Self {
        let title = crate::backend::title_memory::provenance_epoch(at, len);
        #[cfg(windows)]
        let title = title.rotate_left(17) ^ crate::watch::overlap_epoch(at as usize, len as usize);
        Self { title, wrappers: WRAPPER_GENS.overlap_epoch(at as usize, len as usize) }
    }

    /// Pool-scope `SlotMemory` without reading `WRAPPER_GENS` (which pool
    /// stamps discard in favor of `REMAP_GENS`).
    pub(crate) fn for_pool_range_lean(at: u64, len: u64) -> Self {
        let title = crate::backend::title_memory::provenance_epoch(at, len);
        #[cfg(windows)]
        let title = title.rotate_left(17) ^ crate::watch::overlap_epoch(at as usize, len as usize);
        Self { title, wrappers: REMAP_GENS.overlap_epoch(at as usize, len as usize) }
    }

    /// What a pool alias slot over `[at, at+len)` depends on
    /// ([`SlotScope::Pool`]): the registry and mappings there, as
    /// [`Self::for_range`], and the remaps there in place of the wrappers.
    pub(crate) fn for_pool_range(at: u64, len: u64) -> Self {
        if crate::backend::metal_pure_page_cache::pure_page_cache_mode()
            == crate::backend::metal_pure_page_cache::PurePageCacheMode::On
        {
            return Self::for_pool_range_lean(at, len);
        }
        Self { wrappers: REMAP_GENS.overlap_epoch(at as usize, len as usize), ..Self::for_range(at, len) }
    }

    pub(crate) fn now() -> Self {
        Self {
            title: crate::backend::title_memory::title_memory_generation(),
            wrappers: SLOT_WRAPPERS.load(Ordering::Acquire),
        }
    }
}

/// Publication of a Metal slot. Epoch zero means it is dirty or its initial
/// texture upload has not been queued yet. The heap lock serializes writers.
/// A buffer slot also names the [`SlotMemory`] it was resolved against.
///
/// W12-243: laid out hot first (`repr(C)`, 88 bytes as before). A pool
/// stamp's held check under `VICTORY_METAL_PURE_SLOT_FAST_GEN` and the
/// boundary's `take_ahead` read only the first 49 bytes; the rustc layout
/// spread them over 82. With `VICTORY_METAL_DEFERRED_ORDINARY_V3=1` each
/// stamp also starts a 128-byte line (`metal_deferred_ordinary_v3`), so
/// such a hit reads one line.
#[derive(Default)]
#[repr(C)]
pub(crate) struct SlotStamp {
    key: AtomicU64,
    epoch: AtomicU64,
    revision: AtomicU64,
    scope: AtomicU64,
    /// `VICTORY_METAL_PURE_SLOT_FAST_GEN=1`: the [`pool_fast_token`] read
    /// before a full [`Self::holds_scoped`] check of a pool stamp passed,
    /// and the `revision` it passed at. While both still match, nothing
    /// that check reads has moved and the stamp holds without reading it
    /// again. Zero: none (no token is zero).
    fast_token: AtomicU64,
    fast_revision: AtomicU64,
    /// Published by the refresh-ahead helper and not yet seen at submission.
    ahead: std::sync::atomic::AtomicBool,
    /// Whether the slot names title memory: `title` and `wrappers` hold its [`SlotMemory`].
    buffer: std::sync::atomic::AtomicBool,
    title: AtomicU64,
    wrappers: AtomicU64,
    range_start: AtomicU64,
    range_len: AtomicU64,
}

/// W12-243: bytes from a [`SlotStamp`]'s start that a pool stamp's fast
/// held check and `take_ahead` read (key through `ahead`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const SLOT_STAMP_HOT_BYTES: usize = std::mem::offset_of!(SlotStamp, ahead) + 1;
const _: () = assert!(SLOT_STAMP_HOT_BYTES <= 64);

/// `VICTORY_METAL_PURE_SLOT_FAST_GEN`: off unless `1`, `on` or `true`.
pub(crate) fn pure_slot_fast_gen_for(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

static PURE_SLOT_FAST_GEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(SWITCH_UNREAD);

/// Whether pool stamps keep the token of their last full check
/// ([`SlotStamp::holds_scoped`]) and the pure pass leaves an unchanged
/// pool slot's stamp standing (`metal::pure_slots`). Read from the
/// environment once; then one relaxed byte load.
#[inline]
pub(crate) fn pure_slot_fast_gen() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match PURE_SLOT_FAST_GEN.load(Relaxed) {
        SWITCH_OFF => false,
        SWITCH_ON => true,
        _ => pure_slot_fast_gen_init(),
    }
}

#[cold]
#[inline(never)]
fn pure_slot_fast_gen_init() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = pure_slot_fast_gen_for(std::env::var("VICTORY_METAL_PURE_SLOT_FAST_GEN").ok().as_deref());
    let state = if on { SWITCH_ON } else { SWITCH_OFF };
    if PURE_SLOT_FAST_GEN.compare_exchange(SWITCH_UNREAD, state, Relaxed, Relaxed).is_ok() && on {
        tracing::info!("Metal: pool slot stamps hold by token while no pool memory epoch moved (VICTORY_METAL_PURE_SLOT_FAST_GEN=1)");
    }
    on
}

/// One word for everything a [`SlotScope::Pool`] stamp's full check reads
/// besides the stamp and the record: the provenance epochs, the remap
/// epochs (`REMAP_GENS`), and on Windows the mapping epochs and the
/// mapping changes ([`crate::watch::mapping_activity`]). A sum of counts
/// that only grow, so two equal reads mean none of them moved in between:
/// each count is bumped after the epochs it stands for, and a mapping
/// change counts from before its sequence goes odd. Zero (never a token)
/// while an epoch note ([`crate::remap_epoch::Epochs::changes`]) or a
/// mapping change is under way: its epochs may have moved uncounted, and
/// `mapping_snapshot` refuses then.
fn pool_fast_token() -> u64 {
    let Some(provenance) = crate::backend::title_memory::provenance_changes() else { return 0 };
    let Some(remaps) = REMAP_GENS.changes() else { return 0 };
    let events = provenance.wrapping_add(remaps);
    #[cfg(windows)]
    let events = {
        let Some(mapped) = crate::watch::mapping_activity() else { return 0 };
        let Some(epochs) = crate::watch::epoch_changes() else { return 0 };
        events.wrapping_add(epochs).wrapping_add(mapped)
    };
    events.wrapping_add(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotScope {
    Global,
    Static,
    Texture(usize, u64),
    Range(u64, u64, SlotMemory),
    /// A buffer slot answered by a pool section's heap buffer
    /// (`metal_pure_slots`): holds while its own range is neither remapped
    /// nor re-registered ([`SlotMemory::for_pool_range`]). Copies into
    /// memory and wrapper changes leave it: its address and length are the
    /// section's buffer's, which only the section's retirement ends (the
    /// slot is nulled and invalidated then, `retire_title_backing`).
    Pool(u64, u64, SlotMemory),
}

/// The stamp scope of [`SlotScope::Pool`] (Range is 1, Static `u64::MAX`,
/// a texture bucket `b + 2`).
const POOL_SCOPE: u64 = u64::MAX - 1;

#[cfg_attr(not(windows), allow(dead_code))]
impl SlotStamp {
    pub(crate) fn invalidate(&self) {
        self.epoch.store(0, Ordering::Release);
        self.revision.fetch_add(1, Ordering::Release);
    }

    /// Whether this stamp currently holds a published epoch (non-zero).
    /// When false, every concurrent [`Self::holds`] and [`Self::holds_scoped`]
    /// reader immediately rejects the stamp without reading any other fields.
    pub(crate) fn is_published(&self) -> bool {
        self.epoch.load(Ordering::Acquire) != 0
    }

    pub(crate) fn note_title_write(&self, key: Option<[u32; 2]>) {
        if key.is_none_or(|key| self.key.load(Ordering::Acquire) != Self::packed(key)) {
            self.invalidate();
        }
    }

    pub(crate) fn publish(&self, key: [u32; 2], epoch: u64, memory: Option<SlotMemory>) {
        self.ahead.store(false, Ordering::Relaxed);
        self.scope.store(0, Ordering::Relaxed);
        self.key.store(Self::packed(key), Ordering::Relaxed);
        self.buffer.store(memory.is_some(), Ordering::Relaxed);
        self.title.store(memory.map_or(0, |m| m.title), Ordering::Relaxed);
        self.wrappers.store(memory.map_or(0, |m| m.wrappers), Ordering::Relaxed);
        self.epoch.store(epoch, Ordering::Release);
        self.revision.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn publish_scoped(&self, key: [u32; 2], epoch: u64, memory: Option<SlotMemory>, scope: SlotScope) {
        self.ahead.store(false, Ordering::Relaxed);
        match scope {
            SlotScope::Global => self.publish(key, epoch, memory),
            SlotScope::Static => {
                self.scope.store(u64::MAX, Ordering::Relaxed);
                self.key.store(Self::packed(key), Ordering::Relaxed);
                self.epoch.store(1, Ordering::Release);
                self.revision.fetch_add(1, Ordering::Release);
            }
            SlotScope::Texture(bucket, generation) => {
                self.scope.store(bucket as u64 + 2, Ordering::Relaxed);
                self.title.store(generation, Ordering::Relaxed);
                self.key.store(Self::packed(key), Ordering::Relaxed);
                self.epoch.store(1, Ordering::Release);
                self.revision.fetch_add(1, Ordering::Release);
            }
            SlotScope::Range(at, len, generation) | SlotScope::Pool(at, len, generation) => {
                self.range_start.store(at, Ordering::Relaxed);
                self.range_len.store(len, Ordering::Relaxed);
                self.title.store(generation.title, Ordering::Relaxed);
                self.wrappers.store(generation.wrappers, Ordering::Relaxed);
                self.scope.store(if matches!(scope, SlotScope::Pool(..)) { POOL_SCOPE } else { 1 }, Ordering::Relaxed);
                self.key.store(Self::packed(key), Ordering::Relaxed);
                self.epoch.store(1, Ordering::Release);
                self.revision.fetch_add(1, Ordering::Release);
            }
        }
    }

    /// Why a stamp that does not hold for `key` fails, for counting: 0 not
    /// published (dirty, or a title write of another record invalidated
    /// it), 1 published for another record, 2 the same record under the
    /// global scope (heap epoch or memory moved), 3 the same record under a
    /// narrower scope (its range, pool range or texture bucket moved).
    /// The kind of scope it was published with, for counting: 0 global,
    /// 1 range, 2 pool, 3 static, 4 texture bucket.
    pub(crate) fn scope_kind(&self) -> usize {
        match self.scope.load(Ordering::Relaxed) {
            0 => 0,
            1 => 1,
            POOL_SCOPE => 2,
            u64::MAX => 3,
            _ => 4,
        }
    }

    /// #5918 (`VICTORY_METAL_STALE_SLOTS`): moves on every publication and
    /// invalidation (`revision`).
    pub(crate) fn change_rev(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Whether the last publication was of a buffer slot (reads memory).
    pub(crate) fn is_buffer_publication(&self) -> bool {
        self.buffer.load(Ordering::Relaxed)
    }

    pub(crate) fn miss_class(&self, key: [u32; 2]) -> usize {
        if self.epoch.load(Ordering::Acquire) == 0 { return 0; }
        if self.key.load(Ordering::Relaxed) != Self::packed(key) { return 1; }
        if self.scope.load(Ordering::Relaxed) == 0 { 2 } else { 3 }
    }

    pub(crate) fn holds_scoped(&self, key: [u32; 2], global_epoch: impl Fn() -> u64) -> bool {
        self.holds_scoped_with(key, global_epoch, pure_slot_fast_gen())
    }

    /// [`Self::holds_scoped`]; `fast`: `VICTORY_METAL_PURE_SLOT_FAST_GEN`.
    /// On, a pool stamp whose kept token ([`pool_fast_token`]) and
    /// revision still match skips the range and mapping reads (they would
    /// read what the full check that kept the token read); the key, the
    /// record, the epoch and the revision are checked as ever. A full
    /// check that passes keeps the token read before it.
    ///
    /// Sound with the token kept by two racing checks: each stores its
    /// revision, then its token (Release), and this reads the token, then
    /// the revision, then the counts (Acquire). A revision kept by one
    /// check paired with a token kept by another still matches only if
    /// both tokens are equal to the counts now (the counts only grow and
    /// the later check read them after the earlier one), or the revision
    /// moved since (the final revision check fails).
    pub(crate) fn holds_scoped_with(&self, key: [u32; 2], global_epoch: impl Fn() -> u64, fast: bool) -> bool {
        let revision = self.revision.load(Ordering::Acquire);
        let epoch = self.epoch.load(Ordering::Acquire);
        // Reject overwrites before looking up the old record's mapping.
        if epoch == 0 || self.key.load(Ordering::Relaxed) != Self::packed(key) { return false; }
        let scope = self.scope.load(Ordering::Relaxed);
        if scope == 0 {
            let global = global_epoch();
            return self.holds(key, global, SlotMemory::now) && global_epoch() == global
                && revision == self.revision.load(Ordering::Acquire);
        }
        // The kept token, read before the counts (see above); a token to
        // keep if the full check below passes.
        let mut kept_holds = false;
        let mut learned = 0;
        if fast && scope == POOL_SCOPE {
            let kept = self.fast_token.load(Ordering::Acquire);
            let kept_revision = self.fast_revision.load(Ordering::Acquire);
            let now = pool_fast_token();
            kept_holds = now != 0 && kept == now && kept_revision == revision;
            if !kept_holds { learned = now; }
        }
        let unchanged = if scope == u64::MAX || kept_holds {
            true
        } else if scope == 1 || scope == POOL_SCOPE {
            let read = if scope == 1 { SlotMemory::for_range } else { SlotMemory::for_pool_range };
            let at = self.range_start.load(Ordering::Relaxed);
            let len = self.range_len.load(Ordering::Relaxed);
            let title = self.title.load(Ordering::Relaxed);
            let wrappers = self.wrappers.load(Ordering::Relaxed);
            #[cfg(windows)]
            let Some(mapping) = crate::watch::mapping_snapshot(at as usize, len as usize) else { return false; };
            let memory = read(at, len);
            let same = title == memory.title && wrappers == memory.wrappers
                && read(at, len) == memory;
            #[cfg(windows)]
            let same = same && crate::watch::mapping_snapshot(at as usize, len as usize).as_ref() == Some(&mapping);
            same
        } else {
            let bucket = (scope - 2) as usize;
            self.title.load(Ordering::Relaxed) == crate::backend::metal_retire::texture_epoch(bucket)
        };
        let holds = unchanged && self.key.load(Ordering::Relaxed) == Self::packed(key) && record_is_live(key)
            && self.epoch.load(Ordering::Acquire) == epoch
            && revision == self.revision.load(Ordering::Acquire);
        if holds && learned != 0 {
            self.fast_revision.store(revision, Ordering::Release);
            self.fast_token.store(learned, Ordering::Release);
        }
        holds
    }

    /// Whether this stamp stands exactly as `publish_scoped(key, _, _,
    /// SlotScope::Pool(at, len, memory))` would leave it, but for its
    /// revision: published (epoch 1, as every pool publication), pool
    /// scoped, for `key`, over `[at, at + len)`, with `memory`. Read under
    /// the heaps lock, which every publication holds; a title write may
    /// still withdraw it after (`note_title_write`), as it may withdraw a
    /// publication just made.
    pub(crate) fn is_pool_publication(&self, key: [u32; 2], at: u64, len: u64, memory: SlotMemory) -> bool {
        self.epoch.load(Ordering::Acquire) == 1
            && self.scope.load(Ordering::Relaxed) == POOL_SCOPE
            && self.key.load(Ordering::Relaxed) == Self::packed(key)
            && self.range_start.load(Ordering::Relaxed) == at
            && self.range_len.load(Ordering::Relaxed) == len
            && self.title.load(Ordering::Relaxed) == memory.title
            && self.wrappers.load(Ordering::Relaxed) == memory.wrappers
    }

    /// Whether a slot's stamp, and its shadow stamp if that page is made,
    /// already stand as `MetalSlotCache::publish(key, 1, _,
    /// SlotScope::Pool(at, len, memory))` would leave them, revisions aside
    /// ([`Self::is_pool_publication`]; no stamp page yet: the publication
    /// would make one, so no). On true the helper's mark
    /// ([`Self::mark_ahead`]) goes from both, as the publication would
    /// clear it: what a publication changes in them, the revision aside.
    pub(crate) fn keep_pool_publications(stamp: Option<&Self>, shadow: Option<&Self>, key: [u32; 2], at: u64, len: u64,
        memory: SlotMemory) -> bool {
        let same = |stamp: &Self| stamp.is_pool_publication(key, at, len, memory);
        let Some(stamp) = stamp.filter(|stamp| same(stamp)) else { return false };
        if shadow.is_some_and(|shadow| !same(shadow)) { return false; }
        stamp.ahead.store(false, Ordering::Relaxed);
        if let Some(shadow) = shadow { shadow.ahead.store(false, Ordering::Relaxed); }
        true
    }

    fn packed([i, generation]: [u32; 2]) -> u64 {
        u64::from(i) | (u64::from(generation) << 32)
    }

    /// The refresh-ahead helper published this stamp (after `publish*`).
    pub(crate) fn mark_ahead(&self) {
        self.ahead.store(true, Ordering::Relaxed);
    }

    /// Whether the helper published this stamp and no submission saw it
    /// since; the first submission to look clears it.
    pub(crate) fn take_ahead(&self) -> bool {
        self.ahead.load(Ordering::Relaxed) && self.ahead.swap(false, Ordering::Relaxed)
    }

    /// Whether the last publication was [`SlotScope::Pool`]: the pure pass
    /// owns the slot, fresh or not, until a submit boundary resolves it
    /// otherwise (`metal_pure_slots::owner`). Read under the heaps lock,
    /// which every publication holds.
    pub(crate) fn is_pool(&self) -> bool {
        self.scope.load(Ordering::Relaxed) == POOL_SCOPE
    }

    /// Why [`Self::holds_scoped`] refused `key`, read before the slot is
    /// written again. It repeats that check's tests in order without its
    /// consistency guards: a stamp that holds now reports `Raced`. A moved
    /// slot memory generation is put down to the latest bump of its scope.
    pub(crate) fn miss_reason(&self, key: [u32; 2], global_epoch: impl Fn() -> u64) -> crate::backend::metal_refresh_ahead::StampMiss {
        use crate::backend::metal_refresh_ahead::{self as ahead, StampMiss};
        let epoch = self.epoch.load(Ordering::Acquire);
        let stored = self.key.load(Ordering::Relaxed);
        if stored != Self::packed(key) {
            return if stored == 0 { StampMiss::Unpublished } else { StampMiss::NewKey };
        }
        if epoch == 0 { return StampMiss::Withdrawn; }
        if !record_is_live(key) { return StampMiss::Dead; }
        let scope = self.scope.load(Ordering::Relaxed);
        if scope == 0 {
            if epoch != global_epoch() { return StampMiss::Epoch; }
            if !self.buffer.load(Ordering::Relaxed) { return StampMiss::Raced; }
            let now = SlotMemory::now();
            if self.title.load(Ordering::Relaxed) != now.title { return StampMiss::Title; }
            if self.wrappers.load(Ordering::Relaxed) != now.wrappers { return StampMiss::Global(ahead::last_bump()); }
            return StampMiss::Raced;
        }
        if scope == 1 {
            let at = self.range_start.load(Ordering::Relaxed);
            let len = self.range_len.load(Ordering::Relaxed);
            let now = SlotMemory::for_range(at, len);
            if self.title.load(Ordering::Relaxed) != now.title { return StampMiss::Title; }
            if self.wrappers.load(Ordering::Relaxed) != now.wrappers { return StampMiss::Range(ahead::latest_bump(at, len)); }
            return StampMiss::Raced;
        }
        if scope == POOL_SCOPE {
            // Not a texture bucket: its wrappers word holds the remap epochs.
            let at = self.range_start.load(Ordering::Relaxed);
            let len = self.range_len.load(Ordering::Relaxed);
            let now = SlotMemory::for_pool_range(at, len);
            if self.title.load(Ordering::Relaxed) != now.title { return StampMiss::Title; }
            if self.wrappers.load(Ordering::Relaxed) != now.wrappers { return StampMiss::PoolRemap; }
            return StampMiss::Raced;
        }
        if scope != u64::MAX
            && self.title.load(Ordering::Relaxed) != crate::backend::metal_retire::texture_epoch((scope - 2) as usize)
        {
            return StampMiss::Texture;
        }
        StampMiss::Raced
    }

    /// `memory` is read only for a buffer slot.
    pub(crate) fn holds(&self, key: [u32; 2], epoch: u64, memory: impl FnOnce() -> SlotMemory) -> bool {
        epoch != 0
            && self.epoch.load(Ordering::Acquire) == epoch
            && self.key.load(Ordering::Relaxed) == Self::packed(key)
            && self.memory_holds(memory)
            && record_is_live(key)
            && self.epoch.load(Ordering::Acquire) == epoch
    }

    fn memory_holds(&self, memory: impl FnOnce() -> SlotMemory) -> bool {
        if !self.buffer.load(Ordering::Relaxed) {
            return true;
        }
        let now = memory();
        self.title.load(Ordering::Relaxed) == now.title && self.wrappers.load(Ordering::Relaxed) == now.wrappers
    }
}

/// W12-276 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): saturation threshold for the
/// 64-bit `submit_rev` and `title_rev` counters. At or above this threshold,
/// `submit_rev` is left permanently odd (`u64::MAX`) and optimistic reads
/// unconditionally fall back to the locked path, eliminating wraparound/ABA.
pub(crate) const FLAT_V5_REV_SATURATED: u64 = u64::MAX - 3;

/// RAII odd/even seqlock bracket for every single-writer `FlatV5SlotStamp`
/// mutation (`publish`, `publish_scoped`, `invalidate_locked`).
///
/// Before the first payload/key/epoch store, stores an odd `submit_rev`
/// (`seq + 1`, or `u64::MAX` on saturation) followed by `fence(Release)`.
/// On drop (after the last payload/key/epoch store), executes `fence(Release)`
/// and stores the next even `submit_rev` (`seq + 2`, or leaves `u64::MAX` odd
/// on saturation). Zero `LOCK` RMWs on the submit thread.
struct SubmitRevGuard<'a> {
    rev: &'a AtomicU64,
    end_seq: Option<u64>,
}

impl<'a> SubmitRevGuard<'a> {
    #[inline]
    fn begin(rev: &'a AtomicU64) -> Self {
        let seq = rev.load(Ordering::Relaxed);
        if seq >= FLAT_V5_REV_SATURATED {
            rev.store(u64::MAX, Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Release);
            return Self { rev, end_seq: None };
        }
        debug_assert_eq!(seq & 1, 0, "FlatV5SlotStamp::submit_rev must be even before submit write");
        rev.store(seq.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        Self { rev, end_seq: Some(seq.wrapping_add(2)) }
    }
}

impl Drop for SubmitRevGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        std::sync::atomic::fence(Ordering::Release);
        match self.end_seq {
            Some(end) => self.rev.store(end, Ordering::Release),
            None => self.rev.store(u64::MAX, Ordering::Release),
        }
        crate::backend::metal_ordinary_flat_v5::count_fast(
            crate::backend::metal_ordinary_flat_v5::Count::LockRmwsSaved,
            1,
        );
    }
}

/// W12-276 (`VICTORY_METAL_ORDINARY_FLAT_V5=1`): 0-`LOCK` submit-thread slot
/// stamp using a 64-bit odd/even seqlock `submit_rev` + 64-bit `title_rev`.
/// Allocated ONLY when `VICTORY_METAL_ORDINARY_FLAT_V5=1` so the default Off
/// path uses the untouched 88-byte [`SlotStamp`] with zero extra loads/fences.
#[derive(Default)]
#[repr(C)]
pub(crate) struct FlatV5SlotStamp {
    key: AtomicU64,
    epoch: AtomicU64,
    submit_rev: AtomicU64,
    title_rev: AtomicU64,
    scope: AtomicU64,
    fast_token: AtomicU64,
    fast_submit_rev: AtomicU64,
    fast_title_rev: AtomicU64,
    ahead: std::sync::atomic::AtomicBool,
    buffer: std::sync::atomic::AtomicBool,
    title: AtomicU64,
    wrappers: AtomicU64,
    range_start: AtomicU64,
    range_len: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<FlatV5SlotStamp>() <= 128);

#[cfg_attr(not(windows), allow(dead_code))]
impl FlatV5SlotStamp {
    #[inline]
    pub(crate) fn revisions(&self) -> (u64, u64) {
        (self.submit_rev.load(Ordering::Acquire), self.title_rev.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(crate) fn set_revisions_for_test(&self, submit_rev: u64, title_rev: u64) {
        self.submit_rev.store(submit_rev, Ordering::Release);
        self.title_rev.store(title_rev, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn store_epoch_zero_for_test(&self) {
        self.epoch.store(0, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn bump_title_rev_for_test(&self) {
        let prev = self.title_rev.load(Ordering::Relaxed);
        if prev < FLAT_V5_REV_SATURATED {
            self.title_rev.fetch_add(1, Ordering::Release);
        }
    }

    /// Unlocked invalidation (safe from concurrent title threads, e.g. `note_title_write`).
    pub(crate) fn invalidate(&self) {
        self.epoch.store(0, Ordering::Release);
        let prev = self.title_rev.load(Ordering::Relaxed);
        if prev < FLAT_V5_REV_SATURATED {
            self.title_rev.fetch_add(1, Ordering::Release);
        }
    }

    /// Single-writer invalidation under `HeapsGuard` or per-slot WT exclusivity.
    #[inline]
    pub(crate) fn invalidate_locked(&self) {
        let _guard = SubmitRevGuard::begin(&self.submit_rev);
        self.epoch.store(0, Ordering::Release);
    }

    pub(crate) fn is_published(&self) -> bool {
        self.epoch.load(Ordering::Acquire) != 0
    }

    pub(crate) fn note_title_write(&self, key: Option<[u32; 2]>) {
        if key.is_none_or(|key| self.key.load(Ordering::Acquire) != SlotStamp::packed(key)) {
            self.invalidate();
        }
    }

    pub(crate) fn publish(&self, key: [u32; 2], epoch: u64, memory: Option<SlotMemory>) {
        let _guard = SubmitRevGuard::begin(&self.submit_rev);
        self.ahead.store(false, Ordering::Relaxed);
        self.scope.store(0, Ordering::Relaxed);
        self.key.store(SlotStamp::packed(key), Ordering::Relaxed);
        self.buffer.store(memory.is_some(), Ordering::Relaxed);
        self.title.store(memory.map_or(0, |m| m.title), Ordering::Relaxed);
        self.wrappers.store(memory.map_or(0, |m| m.wrappers), Ordering::Relaxed);
        self.epoch.store(epoch, Ordering::Release);
    }

    pub(crate) fn publish_scoped(&self, key: [u32; 2], epoch: u64, memory: Option<SlotMemory>, scope: SlotScope) {
        if matches!(scope, SlotScope::Global) {
            self.publish(key, epoch, memory);
            return;
        }
        let _guard = SubmitRevGuard::begin(&self.submit_rev);
        self.ahead.store(false, Ordering::Relaxed);
        match scope {
            SlotScope::Global => unreachable!(),
            SlotScope::Static => {
                self.scope.store(u64::MAX, Ordering::Relaxed);
                self.key.store(SlotStamp::packed(key), Ordering::Relaxed);
                self.epoch.store(1, Ordering::Release);
            }
            SlotScope::Texture(bucket, generation) => {
                self.scope.store(bucket as u64 + 2, Ordering::Relaxed);
                self.title.store(generation, Ordering::Relaxed);
                self.key.store(SlotStamp::packed(key), Ordering::Relaxed);
                self.epoch.store(1, Ordering::Release);
            }
            SlotScope::Range(at, len, generation) | SlotScope::Pool(at, len, generation) => {
                self.range_start.store(at, Ordering::Relaxed);
                self.range_len.store(len, Ordering::Relaxed);
                self.title.store(generation.title, Ordering::Relaxed);
                self.wrappers.store(generation.wrappers, Ordering::Relaxed);
                self.scope.store(if matches!(scope, SlotScope::Pool(..)) { POOL_SCOPE } else { 1 }, Ordering::Relaxed);
                self.key.store(SlotStamp::packed(key), Ordering::Relaxed);
                self.epoch.store(1, Ordering::Release);
            }
        }
    }

    pub(crate) fn scope_kind(&self) -> usize {
        match self.scope.load(Ordering::Relaxed) {
            0 => 0,
            1 => 1,
            POOL_SCOPE => 2,
            u64::MAX => 3,
            _ => 4,
        }
    }

    /// #5918: `submit_rev + title_rev`, which moves on every publication and
    /// invalidation (both only grow). `None` mid-write or once saturated.
    pub(crate) fn change_rev(&self) -> Option<u64> {
        let (submit, title) = self.revisions();
        (submit & 1 == 0 && submit < FLAT_V5_REV_SATURATED && title < FLAT_V5_REV_SATURATED)
            .then(|| submit.wrapping_add(title))
    }

    pub(crate) fn is_buffer_publication(&self) -> bool {
        self.buffer.load(Ordering::Relaxed)
    }

    pub(crate) fn miss_class(&self, key: [u32; 2]) -> usize {
        if self.epoch.load(Ordering::Acquire) == 0 { return 0; }
        if self.key.load(Ordering::Relaxed) != SlotStamp::packed(key) { return 1; }
        if self.scope.load(Ordering::Relaxed) == 0 { 2 } else { 3 }
    }

    pub(crate) fn holds_scoped(&self, key: [u32; 2], global_epoch: impl Fn() -> u64) -> bool {
        self.holds_scoped_with(key, global_epoch, pure_slot_fast_gen())
    }

    pub(crate) fn holds_scoped_with(&self, key: [u32; 2], global_epoch: impl Fn() -> u64, fast: bool) -> bool {
        let s1 = self.submit_rev.load(Ordering::Acquire);
        if (s1 & 1) != 0 || s1 >= FLAT_V5_REV_SATURATED {
            return false;
        }
        let t1 = self.title_rev.load(Ordering::Acquire);
        if t1 >= FLAT_V5_REV_SATURATED {
            return false;
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        if epoch == 0 || self.key.load(Ordering::Relaxed) != SlotStamp::packed(key) {
            return false;
        }
        let scope = self.scope.load(Ordering::Relaxed);
        if scope == 0 {
            let global = global_epoch();
            let ok = self.holds(key, global, SlotMemory::now) && global_epoch() == global;
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.submit_rev.load(Ordering::Relaxed);
            let t2 = self.title_rev.load(Ordering::Relaxed);
            return ok && s1 == s2 && t1 == t2 && (s2 & 1) == 0;
        }
        let mut kept_holds = false;
        let mut learned = 0;
        if fast && scope == POOL_SCOPE {
            let kept = self.fast_token.load(Ordering::Acquire);
            let kept_s = self.fast_submit_rev.load(Ordering::Acquire);
            let kept_t = self.fast_title_rev.load(Ordering::Acquire);
            let now = pool_fast_token();
            kept_holds = now != 0 && kept == now && kept_s == s1 && kept_t == t1;
            if !kept_holds { learned = now; }
        }
        let unchanged = if scope == u64::MAX || kept_holds {
            true
        } else if scope == 1 || scope == POOL_SCOPE {
            let read = if scope == 1 { SlotMemory::for_range } else { SlotMemory::for_pool_range };
            let at = self.range_start.load(Ordering::Relaxed);
            let len = self.range_len.load(Ordering::Relaxed);
            let title = self.title.load(Ordering::Relaxed);
            let wrappers = self.wrappers.load(Ordering::Relaxed);
            #[cfg(windows)]
            let Some(mapping) = crate::watch::mapping_snapshot(at as usize, len as usize) else { return false; };
            let memory = read(at, len);
            let same = title == memory.title && wrappers == memory.wrappers
                && read(at, len) == memory;
            #[cfg(windows)]
            let same = same && crate::watch::mapping_snapshot(at as usize, len as usize).as_ref() == Some(&mapping);
            same
        } else {
            let bucket = (scope - 2) as usize;
            self.title.load(Ordering::Relaxed) == crate::backend::metal_retire::texture_epoch(bucket)
        };
        let key_ok = self.key.load(Ordering::Relaxed) == SlotStamp::packed(key);
        let epoch_ok = self.epoch.load(Ordering::Acquire) == epoch;
        std::sync::atomic::fence(Ordering::Acquire);
        let s2 = self.submit_rev.load(Ordering::Relaxed);
        let t2 = self.title_rev.load(Ordering::Relaxed);
        let holds = unchanged && key_ok && record_is_live(key)
            && epoch_ok
            && s1 == s2 && t1 == t2 && (s2 & 1) == 0;
        if holds && learned != 0 {
            self.fast_submit_rev.store(s1, Ordering::Release);
            self.fast_title_rev.store(t1, Ordering::Release);
            self.fast_token.store(learned, Ordering::Release);
        }
        holds
    }

    pub(crate) fn is_pool_publication(&self, key: [u32; 2], at: u64, len: u64, memory: SlotMemory) -> bool {
        self.epoch.load(Ordering::Acquire) == 1
            && self.scope.load(Ordering::Relaxed) == POOL_SCOPE
            && self.key.load(Ordering::Relaxed) == SlotStamp::packed(key)
            && self.range_start.load(Ordering::Relaxed) == at
            && self.range_len.load(Ordering::Relaxed) == len
            && self.title.load(Ordering::Relaxed) == memory.title
            && self.wrappers.load(Ordering::Relaxed) == memory.wrappers
    }

    pub(crate) fn mark_ahead(&self) {
        self.ahead.store(true, Ordering::Relaxed);
    }

    pub(crate) fn take_ahead(&self) -> bool {
        self.ahead.load(Ordering::Relaxed) && self.ahead.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn is_pool(&self) -> bool {
        self.scope.load(Ordering::Relaxed) == POOL_SCOPE
    }

    pub(crate) fn miss_reason(&self, key: [u32; 2], global_epoch: impl Fn() -> u64) -> crate::backend::metal_refresh_ahead::StampMiss {
        use crate::backend::metal_refresh_ahead::{self as ahead, StampMiss};
        let epoch = self.epoch.load(Ordering::Acquire);
        let stored = self.key.load(Ordering::Relaxed);
        if stored != SlotStamp::packed(key) {
            return if stored == 0 { StampMiss::Unpublished } else { StampMiss::NewKey };
        }
        if epoch == 0 { return StampMiss::Withdrawn; }
        if !record_is_live(key) { return StampMiss::Dead; }
        let scope = self.scope.load(Ordering::Relaxed);
        if scope == 0 {
            if epoch != global_epoch() { return StampMiss::Epoch; }
            if !self.buffer.load(Ordering::Relaxed) { return StampMiss::Raced; }
            let now = SlotMemory::now();
            if self.title.load(Ordering::Relaxed) != now.title { return StampMiss::Title; }
            if self.wrappers.load(Ordering::Relaxed) != now.wrappers { return StampMiss::Global(ahead::last_bump()); }
            return StampMiss::Raced;
        }
        if scope == 1 {
            let at = self.range_start.load(Ordering::Relaxed);
            let len = self.range_len.load(Ordering::Relaxed);
            let now = SlotMemory::for_range(at, len);
            if self.title.load(Ordering::Relaxed) != now.title { return StampMiss::Title; }
            if self.wrappers.load(Ordering::Relaxed) != now.wrappers { return StampMiss::Range(ahead::latest_bump(at, len)); }
            return StampMiss::Raced;
        }
        if scope == POOL_SCOPE {
            let at = self.range_start.load(Ordering::Relaxed);
            let len = self.range_len.load(Ordering::Relaxed);
            let now = SlotMemory::for_pool_range(at, len);
            if self.title.load(Ordering::Relaxed) != now.title { return StampMiss::Title; }
            if self.wrappers.load(Ordering::Relaxed) != now.wrappers { return StampMiss::PoolRemap; }
            return StampMiss::Raced;
        }
        if scope != u64::MAX
            && self.title.load(Ordering::Relaxed) != crate::backend::metal_retire::texture_epoch((scope - 2) as usize)
        {
            return StampMiss::Texture;
        }
        StampMiss::Raced
    }

    pub(crate) fn holds(&self, key: [u32; 2], epoch: u64, memory: impl FnOnce() -> SlotMemory) -> bool {
        epoch != 0
            && self.epoch.load(Ordering::Acquire) == epoch
            && self.key.load(Ordering::Relaxed) == SlotStamp::packed(key)
            && self.memory_holds(memory)
            && record_is_live(key)
            && self.epoch.load(Ordering::Acquire) == epoch
    }

    fn memory_holds(&self, memory: impl FnOnce() -> SlotMemory) -> bool {
        if !self.buffer.load(Ordering::Relaxed) {
            return true;
        }
        let now = memory();
        self.title.load(Ordering::Relaxed) == now.title && self.wrappers.load(Ordering::Relaxed) == now.wrappers
    }
}

/// Construction-time dispatched reference to either the untouched legacy
/// 64-bit [`SlotStamp`] (default when `VICTORY_METAL_ORDINARY_FLAT_V5` is off)
/// or [`FlatV5SlotStamp`] (when `VICTORY_METAL_ORDINARY_FLAT_V5=1`).
#[derive(Clone, Copy)]
pub(crate) enum SlotStampRef<'a> {
    Legacy(&'a SlotStamp),
    FlatV5(&'a FlatV5SlotStamp),
}

impl<'a> From<&'a SlotStamp> for SlotStampRef<'a> {
    #[inline]
    fn from(stamp: &'a SlotStamp) -> Self {
        Self::Legacy(stamp)
    }
}

impl<'a> From<&'a FlatV5SlotStamp> for SlotStampRef<'a> {
    #[inline]
    fn from(stamp: &'a FlatV5SlotStamp) -> Self {
        Self::FlatV5(stamp)
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
impl<'a> SlotStampRef<'a> {
    #[inline]
    pub(crate) fn as_prefetch_bounds(self) -> (*const u8, usize) {
        match self {
            Self::Legacy(s) => (std::ptr::from_ref(s).cast::<u8>(), std::mem::size_of::<SlotStamp>()),
            Self::FlatV5(s) => (std::ptr::from_ref(s).cast::<u8>(), std::mem::size_of::<FlatV5SlotStamp>()),
        }
    }

    #[inline]
    pub(crate) fn invalidate_locked(self) {
        match self {
            Self::Legacy(s) => s.invalidate(),
            Self::FlatV5(s) => s.invalidate_locked(),
        }
    }

    #[inline]
    pub(crate) fn is_published(self) -> bool {
        match self {
            Self::Legacy(s) => s.is_published(),
            Self::FlatV5(s) => s.is_published(),
        }
    }

    #[inline]
    pub(crate) fn note_title_write(self, key: Option<[u32; 2]>) {
        match self {
            Self::Legacy(s) => s.note_title_write(key),
            Self::FlatV5(s) => s.note_title_write(key),
        }
    }

    #[inline]
    pub(crate) fn publish_scoped(self, key: [u32; 2], epoch: u64, memory: Option<SlotMemory>, scope: SlotScope) {
        match self {
            Self::Legacy(s) => s.publish_scoped(key, epoch, memory, scope),
            Self::FlatV5(s) => s.publish_scoped(key, epoch, memory, scope),
        }
    }

    #[inline]
    pub(crate) fn holds_scoped(self, key: [u32; 2], global_epoch: impl Fn() -> u64) -> bool {
        match self {
            Self::Legacy(s) => s.holds_scoped(key, global_epoch),
            Self::FlatV5(s) => s.holds_scoped(key, global_epoch),
        }
    }

    #[inline]
    pub(crate) fn is_pool_publication(self, key: [u32; 2], at: u64, len: u64, memory: SlotMemory) -> bool {
        match self {
            Self::Legacy(s) => s.is_pool_publication(key, at, len, memory),
            Self::FlatV5(s) => s.is_pool_publication(key, at, len, memory),
        }
    }

    #[inline]
    pub(crate) fn mark_ahead(self) {
        match self {
            Self::Legacy(s) => s.mark_ahead(),
            Self::FlatV5(s) => s.mark_ahead(),
        }
    }

    #[inline]
    pub(crate) fn take_ahead(self) -> bool {
        match self {
            Self::Legacy(s) => s.take_ahead(),
            Self::FlatV5(s) => s.take_ahead(),
        }
    }

    #[inline]
    pub(crate) fn clear_ahead(self) {
        match self {
            Self::Legacy(s) => s.ahead.store(false, Ordering::Relaxed),
            Self::FlatV5(s) => s.ahead.store(false, Ordering::Relaxed),
        }
    }

    #[inline]
    pub(crate) fn is_pool(self) -> bool {
        match self {
            Self::Legacy(s) => s.is_pool(),
            Self::FlatV5(s) => s.is_pool(),
        }
    }

    #[inline]
    pub(crate) fn scope_kind(self) -> usize {
        match self {
            Self::Legacy(s) => s.scope_kind(),
            Self::FlatV5(s) => s.scope_kind(),
        }
    }

    /// #5918: the stamp's change revision ([`SlotStamp::change_rev`]).
    #[inline]
    pub(crate) fn change_rev(self) -> Option<u64> {
        match self {
            Self::Legacy(s) => Some(s.change_rev()),
            Self::FlatV5(s) => s.change_rev(),
        }
    }

    #[inline]
    pub(crate) fn is_buffer_publication(self) -> bool {
        match self {
            Self::Legacy(s) => s.is_buffer_publication(),
            Self::FlatV5(s) => s.is_buffer_publication(),
        }
    }

    #[inline]
    pub(crate) fn miss_class(self, key: [u32; 2]) -> usize {
        match self {
            Self::Legacy(s) => s.miss_class(key),
            Self::FlatV5(s) => s.miss_class(key),
        }
    }

    #[inline]
    pub(crate) fn miss_reason(self, key: [u32; 2], global_epoch: impl Fn() -> u64) -> crate::backend::metal_refresh_ahead::StampMiss {
        match self {
            Self::Legacy(s) => s.miss_reason(key, global_epoch),
            Self::FlatV5(s) => s.miss_reason(key, global_epoch),
        }
    }

    pub(crate) fn keep_pool_publications(
        stamp: Option<Self>,
        shadow: Option<Self>,
        key: [u32; 2],
        at: u64,
        len: u64,
        memory: SlotMemory,
    ) -> bool {
        let same = |s: Self| s.is_pool_publication(key, at, len, memory);
        let Some(stamp) = stamp.filter(|&s| same(s)) else { return false };
        if shadow.is_some_and(|s| !same(s)) { return false; }
        stamp.clear_ahead();
        if let Some(shadow) = shadow { shadow.clear_ahead(); }
        true
    }
}


/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`words_for`]), and
/// the table holds views of resource objects (freed with the resource),
/// samplers, and the shapes of placed views (their descriptions without
/// the address).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    live: Option<&'static Generations>,
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is. Outside
    /// the lock: they are only ever added to, and read lock-free with
    /// `VICTORY_METAL_VIEWS_RWLOCK=1` ([`views_shared`]).
    shapes: &'static ShapeStore,
    shape_index: std::collections::BTreeMap<u64, u32>,
    shape_collisions: std::collections::BTreeMap<Shape, u32>,
    /// Entries of views that no resource releases (constant buffer views
    /// and views of placed memory that did not fit a record), oldest first,
    /// with the generation each was made at: past [`ownerless_cap`] the
    /// oldest is freed, so they cannot grow for the whole run.
    ownerless: std::collections::VecDeque<(u32, u32)>,
}

static VIEWS: ViewsLock = ViewsLock(std::sync::RwLock::new(Views {
    live: Some(&LIVE_GENERATIONS),
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: &SHAPES,
    shape_index: std::collections::BTreeMap::new(),
    shape_collisions: std::collections::BTreeMap::new(),
    ownerless: std::collections::VecDeque::new(),
}));

/// The views lock. [`lock`](Self::lock) is exclusive, as the mutex it
/// replaces was: every write takes it, and so does every read while
/// `VICTORY_METAL_VIEWS_RWLOCK` is off. With it on ([`views_shared`]),
/// reads take it shared ([`read`](Self::read)), so the submit thread and
/// the refresh-ahead helper never wait for each other, only for a title
/// thread that adds or releases a view.
///
/// Lock order is the mutex's: nothing that holds this lock takes it again,
/// and the shared mode adds no wait the exclusive one did not have (a
/// shared holder blocks only exclusive takers, and a shared taker waits
/// only behind an exclusive holder or queued taker, each of which it waited
/// for under the mutex as well).
struct ViewsLock(std::sync::RwLock<Views>);

impl ViewsLock {
    /// Exclusive: every change, and every read with the switch off.
    fn lock(&self) -> std::sync::LockResult<std::sync::RwLockWriteGuard<'_, Views>> {
        self.0.write()
    }

    /// Exclusive without waiting (the mutex's `try_lock`, which the
    /// `VICTORY_METAL_VIEW_CONST_FAST` contention counter uses).
    #[allow(dead_code)]
    fn try_lock(&self) -> std::sync::TryLockResult<std::sync::RwLockWriteGuard<'_, Views>> {
        self.0.try_write()
    }

    /// Shared: reads with `VICTORY_METAL_VIEWS_RWLOCK=1`.
    fn read(&self) -> std::sync::LockResult<std::sync::RwLockReadGuard<'_, Views>> {
        self.0.read()
    }

    /// Shared without waiting ([`try_table_view_with`]).
    #[cfg(any(windows, test))]
    fn try_read(&self) -> std::sync::TryLockResult<std::sync::RwLockReadGuard<'_, Views>> {
        self.0.try_read()
    }
}

/// `VICTORY_METAL_VIEWS_RWLOCK` (Wave 8 lever C5): on by default (Series S
/// ABBA `wave8-1b-ss-clean-pack-abba`); `0`, `off` or `false` turns it off
/// ([`crate::backend::metal_switch::default_on`]).
///
/// Every view read of a table or placed record took [`VIEWS`] exclusive:
/// the refresh-ahead helper (~126,000 a heavy frame), the submit thread
/// (~20,000) and the pure pass waited for each other as well as for the
/// title threads that add views ([`words_for`]) or release them
/// ([`forget`]). On:
/// - a placed record is read without any lock: its shape is in
///   [`SHAPES`], which is only ever added to, and a placed view names no
///   resource, so there is no release to wait for;
/// - a table record is read under the lock taken shared: [`forget`] still
///   takes it exclusive before the resource's memory goes, so the
///   resources a live view names stay alive while `read` runs;
/// - a title thread that writes a view already known (its shape, or its
///   table entry) finds it under the shared lock, and takes the lock
///   exclusive only to add one.
///
/// Constant records are left as they are (lever C4,
/// `VICTORY_METAL_VIEW_CONST_FAST`, reads them without the lock). Off,
/// every path is the exclusive one, as before.
fn views_shared_for(value: Option<&str>) -> bool {
    crate::backend::metal_switch::default_on(value)
}

/// The switch, read from the environment once; then one relaxed byte load
/// and a branch.
#[inline]
fn views_shared() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(test)]
    if let Some(on) = VIEWS_SHARED_TEST.with(std::cell::Cell::get) {
        return on;
    }
    match VIEWS_SHARED.load(Relaxed) {
        VIEWS_SHARED_OFF => false,
        VIEWS_SHARED_ON => true,
        _ => views_shared_init(),
    }
}

/// Tests: this thread's [`views_shared`], whatever the switch says, so a
/// test pins the exclusive or the shared path without racing the others
/// over the process-wide state.
#[cfg(test)]
thread_local! {
    static VIEWS_SHARED_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: pin this thread's [`views_shared`] (`None`: the switch's).
#[cfg(test)]
fn set_views_shared_on_thread(on: Option<bool>) {
    VIEWS_SHARED_TEST.with(|cell| cell.set(on));
}

/// [`views_shared`]'s state: not yet read, off, on.
static VIEWS_SHARED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(VIEWS_SHARED_UNREAD);
const VIEWS_SHARED_UNREAD: u8 = 0;
const VIEWS_SHARED_OFF: u8 = 1;
const VIEWS_SHARED_ON: u8 = 2;

#[cold]
#[inline(never)]
fn views_shared_init() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = views_shared_for(std::env::var("VICTORY_METAL_VIEWS_RWLOCK").ok().as_deref());
    let state = if on { VIEWS_SHARED_ON } else { VIEWS_SHARED_OFF };
    if VIEWS_SHARED.compare_exchange(VIEWS_SHARED_UNREAD, state, Relaxed, Relaxed).is_ok() && on {
        tracing::info!("Metal: views are read under a shared lock, placed views without one (VICTORY_METAL_VIEWS_RWLOCK=1)");
    }
    on
}

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]; port of trustno1-coder/VIctory-NVIDIA 89fd9361).
/// Once the shapes of placed views are full (the title makes far more of
/// them than it has kinds of textures: 4,194,304 after half an hour of
/// play), every placed view it writes becomes such an entry, some 15,000 a
/// second: kept for the run they took 16.7 GB after 70 minutes and the
/// frame rate fell by half. A descriptor names the view it was written with
/// for a frame or a few, so the oldest of a million are long out of use;
/// one naming a freed entry reads as stale (no view), as one naming a
/// released resource's view does ([`record_is_live`]).
/// `VICTORY_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| parse_ownerless_cap(std::env::var("VICTORY_OWNERLESS_VIEWS").ok().as_deref()))
}

/// [`ownerless_cap`] from the switch's value: 1,048,576 unless it is a
/// number.
fn parse_ownerless_cap(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(1 << 20)
}
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`] and
/// [`PLACED_WIDE`], a placed view's address and shape number.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
const PLACED_WIDE: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
/// A 16-byte aligned address uses four fewer bits.
const WIDE_ADDRESS_BITS: u32 = PLACED_ADDRESS_BITS - 4;
const PLACED_SHAPE_LIMIT: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// The shapes of placed views ([`Views::shapes`]): append-only, never
/// changed or dropped once added, so a shape is read by its number without
/// any lock ([`get`](Self::get)). Bucket `b` holds `FIRST << b` shapes
/// ([`bucket_len`](Self::bucket_len): the last one only what is left of
/// [`PLACED_SHAPE_LIMIT`]), allocated when the first of them is added:
/// nothing already added moves.
///
/// One writer at a time adds (`writer`; in practice the holder of the
/// exclusive views lock). It writes the shape into its place, then
/// publishes the new length with `Release`; a reader that loads a length
/// past `n` with `Acquire` sees shape `n` and the bucket it is in whole.
struct ShapeStore {
    buckets: [std::sync::atomic::AtomicPtr<Shape>; SHAPE_BUCKETS],
    len: std::sync::atomic::AtomicUsize,
    writer: std::sync::Mutex<()>,
}

/// Shapes in the first bucket of a [`ShapeStore`]; each next one doubles.
const SHAPE_FIRST: usize = 1024;
/// Enough buckets for [`PLACED_SHAPE_LIMIT`] shapes:
/// `SHAPE_FIRST * (2^13 - 1)` > `1 << 22`.
const SHAPE_BUCKETS: usize = 13;
const _: () = assert!(SHAPE_FIRST * ((1 << SHAPE_BUCKETS) - 1) >= PLACED_SHAPE_LIMIT);
/// The first bucket starts past [`PLACED_SHAPE_LIMIT`] (the last one holds
/// fewer than a full bucket: the store holds the limit, no more).
const _: () = assert!(SHAPE_FIRST * ((1 << (SHAPE_BUCKETS - 1)) - 1) < PLACED_SHAPE_LIMIT);

/// The shapes of placed views of [`VIEWS`].
static SHAPES: ShapeStore = ShapeStore::new();

impl ShapeStore {
    const fn new() -> Self {
        Self {
            buckets: [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPE_BUCKETS],
            len: std::sync::atomic::AtomicUsize::new(0),
            writer: std::sync::Mutex::new(()),
        }
    }

    /// A store of its own that lives as long as `VIEWS`'s (tests).
    #[cfg(test)]
    fn leaked() -> &'static Self {
        Box::leak(Box::new(Self::new()))
    }

    /// The bucket shape `n` is in, and its place there.
    fn place(n: usize) -> (usize, usize) {
        let bucket = (usize::BITS - 1 - (n / SHAPE_FIRST + 1).leading_zeros()) as usize;
        (bucket, n + SHAPE_FIRST - (SHAPE_FIRST << bucket))
    }

    /// The shapes bucket `b` holds: `FIRST << b`, but no more than the
    /// store has room for past the buckets before it. The length it is
    /// allocated with, read at and freed with.
    const fn bucket_len(b: usize) -> usize {
        let start = SHAPE_FIRST * ((1 << b) - 1);
        let full = SHAPE_FIRST << b;
        let left = PLACED_SHAPE_LIMIT - start;
        if full < left { full } else { left }
    }

    fn len(&self) -> usize {
        self.len.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Shape `n`, if it has been added; no lock taken.
    fn get(&self, n: usize) -> Option<Shape> {
        use std::sync::atomic::Ordering::Acquire;
        if n >= self.len.load(Acquire) {
            return None;
        }
        let (bucket, at) = Self::place(n);
        let base = self.buckets.get(bucket)?.load(Acquire);
        // SAFETY: `n` is below the published length, so its bucket was
        // allocated and its place written before that length was stored
        // (`Release`, read here with `Acquire`); a written place is never
        // written again, and buckets are freed only with the store.
        Some(unsafe { *base.add(at) })
    }

    /// Adds `shape` and returns its number, or `None` (nothing added) past
    /// `limit` shapes.
    fn push(&self, shape: Shape, limit: usize) -> Option<u32> {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let _writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let n = self.len.load(Relaxed);
        if n >= limit.min(PLACED_SHAPE_LIMIT) {
            return None;
        }
        let (bucket, at) = Self::place(n);
        debug_assert!(at < Self::bucket_len(bucket));
        let mut base = self.buckets[bucket].load(Relaxed);
        if base.is_null() {
            let fresh = Box::<[Shape]>::new_uninit_slice(Self::bucket_len(bucket));
            base = Box::into_raw(fresh).cast::<Shape>();
            self.buckets[bucket].store(base, Release);
        }
        // SAFETY: `at` is inside the bucket; place `n` is not published yet,
        // so no reader looks at it, and only this writer writes.
        unsafe { base.add(at).write(shape) };
        self.len.store(n + 1, Release);
        Some(n as u32)
    }

    /// Shapes the allocated buckets hold room for (for the memory line).
    #[cfg(all(windows, feature = "diagnostics"))]
    fn capacity(&self) -> usize {
        (0..SHAPE_BUCKETS)
            .filter(|&b| !self.buckets[b].load(std::sync::atomic::Ordering::Acquire).is_null())
            .map(Self::bucket_len)
            .sum()
    }

    /// The shapes added, in order.
    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = Shape> + '_ {
        (0..self.len()).filter_map(|n| self.get(n))
    }
}

impl Drop for ShapeStore {
    fn drop(&mut self) {
        for (b, bucket) in self.buckets.iter_mut().enumerate() {
            let base = *bucket.get_mut();
            if !base.is_null() {
                // SAFETY: made by `push` from a boxed slice of this length
                // (`bucket_len`); shapes are `Copy`, so nothing in it needs
                // dropping.
                drop(unsafe {
                    Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                        base.cast::<std::mem::MaybeUninit<Shape>>(),
                        Self::bucket_len(b),
                    ))
                });
            }
        }
    }
}

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
#[cfg(any(windows, test))]
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
#[cfg(any(windows, test))]
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let (mut resource, mut desc) = (*resource, *desc);
    // (Views are made without it already: kept for views made otherwise.)
    without_placed_padding(unordered, &mut resource, &mut desc);
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// Zeroes the words of a placed view the title can leave unwritten: the
/// filler of the resource description's layout (words 1 and 13), the word
/// of padding before a shader resource view's union (3), and the tail of
/// the union its dimension does not use. Two views alike but for them are
/// one view: one record, one table entry if it needs one, one host slot
/// (port of TaynanGT/Vice-Tay f07e54a and ce91490, whose run kept 131,392
/// values in word 3 and 36,413 in word 9 of a million shapes).
fn without_placed_padding(unordered: bool, resource: &mut [u32; 14], desc: &mut [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
    let union_end = if unordered {
        // The UAV union starts at word 2.
        match desc[1] {
            1 => 9, // Buffer, through Flags
            2 => 3, // Texture1D
            3 | 8 => 5, // Texture1DArray, Texture3D
            4 | 7 => 4, // Texture2D, Texture2DMSArray
            5 => 6, // Texture2DArray
            6 => 2, // Texture2DMS has no fields
            _ => 10,
        }
    } else {
        desc[3] = 0; // 8-byte alignment before the SRV union.
        match desc[1] {
            1 | 3 | 10 => 9, // Buffer, Texture1DArray, TextureCubeArray
            2 | 8 | 9 => 7, // Texture1D, Texture3D, TextureCube
            4 => 8, // Texture2D
            5 => 10, // Texture2DArray
            6 => 4, // Texture2DMS has no fields
            7 | 11 => 6, // Texture2DMSArray, RaytracingAccelerationStructure
            _ => 10,
        }
    };
    // Words 10 and on (the address and the console's own fields) stay.
    desc[union_end..10].fill(0);
}

/// The hash a shape is indexed by ([`Views::shape_index`]), so the index
/// holds no second copy of it.
fn shape_hash(shape: &Shape) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    shape.hash(&mut hasher);
    hasher.finish()
}

/// The placed view the record words of kind `kind` name, its shape read
/// from `shapes` (no lock: see [`ShapeStore`]).
#[cfg(any(windows, test))]
fn placed_in(shapes: &ShapeStore, kind: u32, i: u32, generation: u32) -> Option<View> {
    let bits = placed_address_bits(kind);
    let payload = payload(i, generation);
    let address = (payload & ((1 << bits) - 1)) << (PLACED_ADDRESS_BITS - bits);
    let (unordered, resource, rest) = shapes.get((payload >> bits) as usize)?;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    Some(View::Placed(unordered, resource, desc))
}

fn placed_address_bits(kind: u32) -> u32 {
    if kind == PLACED_WIDE {
        WIDE_ADDRESS_BITS
    } else {
        PLACED_ADDRESS_BITS
    }
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet. If the
    /// number does not fit below `limit`, the view needs a table entry.
    fn shape(&mut self, shape: Shape, limit: usize) -> Option<u32> {
        let hash = shape_hash(&shape);
        if let Some(known) = self.known_shape(&shape, hash, limit) {
            return known;
        }
        let at = self.shapes.push(shape, limit)?;
        match self.shape_index.entry(hash) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(at);
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                self.shape_collisions.insert(shape, at);
            }
        }
        Some(at)
    }

    /// What [`shape`](Self::shape) answers without adding one: `Some` of
    /// it for a shape already there (or none to add past `limit`), `None`
    /// if it would add `shape`. Reads only, so the shared lock will do.
    fn known_shape(&self, shape: &Shape, hash: u64, limit: usize) -> Option<Option<u32>> {
        if let Some(&at) = self.shape_index.get(&hash) {
            let at = if self.shapes.get(at as usize).as_ref() == Some(shape) {
                Some(at)
            } else {
                self.shape_collisions.get(shape).copied()
            };
            if let Some(at) = at {
                return Some(((at as usize) < limit).then_some(at));
            }
        }
        (self.shapes.len() >= limit).then_some(None)
    }

    #[cfg(any(windows, test))]
    fn placed_of(&self, kind: u32, i: u32, generation: u32) -> Option<View> {
        placed_in(self.shapes, kind, i, generation)
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let fresh = !self.index.contains_key(&view);
        let words = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let Some((i, generation)) = self.ownerless.pop_front() else {
                    break;
                };
                self.free_ownerless(i, generation);
            }
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since): a
    /// new generation, so the records naming the old one go stale.
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return;
        }
        self.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        if let Some(live) = self.live {
            live.set(i, 0);
        }
        self.free.push(i);
    }

    fn entry_made(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                if let Some(live) = self.live {
                    live.set(i, self.list[i as usize].1);
                }
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

#[cfg(test)]
pub(crate) fn test_constant_record(va: u64, bytes: u32) -> [u32; 2] {
    words_for(View::Constant(va, bytes))
}

/// A table record (not a constant one) naming `resource`, for tests that
/// release it ([`forget`]).
#[cfg(test)]
pub(crate) fn test_table_record(resource: usize) -> [u32; 2] {
    words_for(View::Shader(resource, None))
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    words_for_with(views_shared(), view)
}

/// [`words_for`] with [`views_shared`] given: on, a view already known (its
/// shape or its table entry) is found under the shared lock, and the lock is
/// taken exclusive only to add one. The words are the same either way.
fn words_for_with(shared: bool, view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                if let Some(words) = placed_words(shared, *unordered, resource, desc) {
                    NAMED_WHOLE[1].fetch_add(1, Relaxed);
                    return words;
                }
            }
            _ => {}
        }
    }
    if shared {
        let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
        // A known view's entry changes nothing ([`Views::entry_kept`]).
        if let Some(&i) = views.index.get(&view) {
            return [i, views.list[i as usize].1];
        }
    }
    VIEWS.lock().unwrap_or_else(|e| e.into_inner()).entry(view)
}

/// The record words that name a placed view whole; `None` if they cannot
/// (an address past 40 bits, or no room for its shape): it needs a table
/// entry. With `shared`, a known shape is found under the shared lock.
fn placed_words(shared: bool, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> Option<[u32; 2]> {
    let (shape, address) = shape_of(unordered, resource, desc);
    if address >> PLACED_ADDRESS_BITS != 0 {
        return None;
    }
    let kind = if address & 15 == 0 { PLACED_WIDE } else { PLACED };
    let bits = placed_address_bits(kind);
    let known = shared
        .then(|| {
            let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
            views.known_shape(&shape, shape_hash(&shape), PLACED_SHAPE_LIMIT)
        })
        .flatten();
    let number = match known {
        Some(found) => found?,
        None => VIEWS.lock().unwrap_or_else(|e| e.into_inner()).shape(shape, PLACED_SHAPE_LIMIT)?,
    };
    let compressed = address >> (PLACED_ADDRESS_BITS - bits);
    Some(kind_words(kind, u64::from(number) << bits | compressed))
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * 24
            + views.shape_collisions.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) -> Option<[u32; 2]> {
    if handle == 0 {
        return None;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
    Some([i, generation])
}

/// The title released `resource`: the views naming it go stale.
#[cfg(any(windows, test))]
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        LIVE_GENERATIONS.set(i, 0);
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
#[cfg(any(windows, test))]
pub(crate) fn view_at(i: u32, generation: u32) -> Option<View> {
    // A constant buffer view is its two words: no lock, either way.
    if generation >> KIND_SHIFT == CONSTANT {
        return Some(constant_of(i, generation));
    }
    if views_shared() {
        return read_view_shared(i, generation, View::clone);
    }
    match generation >> KIND_SHIFT {
        0 => {
            if !record_is_live([i, generation]) {
                return None;
            }
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        kind @ (PLACED | PLACED_WIDE) => VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .placed_of(kind, i, generation),
        _ => None,
    }
}

/// `read` of the view the record words name, run under the views lock.
/// A resource's release runs [`forget`] (which takes that lock) before its
/// memory goes, so while `read` runs, the resources a live view names are
/// alive: a thread that does not own them (the refresh-ahead helper) may
/// read them only here, never through a [`view_at`] clone.
///
/// With `VICTORY_METAL_VIEW_CONST_FAST=1` ([`view_const_fast`]) a constant
/// buffer view's record is read without that lock. A loop over many slots
/// reads the switch once and calls [`read_view_at_with`].
#[cfg(any(windows, test))]
#[inline]
pub(crate) fn read_view_at<R>(i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    read_view_at_with(view_const_fast(), i, generation, read)
}

/// [`read_view_at`] with the switch given ([`view_const_fast`], read once
/// by the caller): on, [`read_view_fast`]; off, [`read_view_locked`].
#[cfg(any(windows, test))]
#[inline]
pub(crate) fn read_view_at_with<R>(const_fast: bool, i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    if const_fast {
        read_view_fast(i, generation, read)
    } else {
        read_view_locked(i, generation, read)
    }
}

/// `VICTORY_METAL_VIEW_CONST_FAST` (Wave 8 lever C4): on by default (Series
/// S ABBA `wave8-1b-ss-clean-pack-abba`); `0`, `off` or `false` turns it off
/// ([`crate::backend::metal_switch::default_on`]).
///
/// Every slot that the boundary's pure pass, the general refresh path, the
/// refresh-ahead helper (twice per slot) and the hazard probes resolve
/// reads its view through [`read_view_at`]. Each of those reads takes
/// [`VIEWS`], the process-wide mutex that the title's threads also take
/// whenever they make a table or placed view ([`words_for`]) or release a
/// resource ([`forget`]). The ring slots that a heavy frame rewrites
/// (~15,000 pool slots, `miss_buffer`, `pre_submit_new_key`) are expected
/// to be mostly constant buffer views; `const_unlocked` on the
/// `MetalViewReads` line gives the share. A constant buffer view is named
/// whole in its record: the view is decoded from the
/// two record words ([`constant_of`]), as [`view_at`] already does without
/// the lock. Such a view names no resource ([`View::resources`] is
/// `[0, 0]`) and no table entry, so the lock guards nothing that `read`
/// could reach through it. On, constant records are read without the lock.
/// Table and placed records still take it, and `MetalViewReads` counts the
/// times it was held by another thread. Off, every read is
/// [`read_view_locked`], as before.
#[cfg(any(windows, test))]
pub(crate) fn view_const_fast_for(value: Option<&str>) -> bool {
    crate::backend::metal_switch::default_on(value)
}

/// The switch, read from the environment once. After that, one relaxed
/// byte load and a branch: no `OnceLock` state to poll on the slot paths.
#[cfg(any(windows, test))]
#[inline]
pub(crate) fn view_const_fast() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match VIEW_CONST_FAST.load(Relaxed) {
        SWITCH_OFF => false,
        SWITCH_ON => true,
        _ => view_const_fast_init(),
    }
}

/// [`view_const_fast`]'s state: not yet read, off, on.
#[cfg(any(windows, test))]
static VIEW_CONST_FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(SWITCH_UNREAD);
const SWITCH_UNREAD: u8 = 0;
const SWITCH_OFF: u8 = 1;
const SWITCH_ON: u8 = 2;

/// The first [`view_const_fast`]: reads the environment (every racing
/// first caller reads the same value) and says so once if it is on.
#[cfg(any(windows, test))]
#[cold]
#[inline(never)]
fn view_const_fast_init() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let on = view_const_fast_for(std::env::var("VICTORY_METAL_VIEW_CONST_FAST").ok().as_deref());
    let state = if on { SWITCH_ON } else { SWITCH_OFF };
    if VIEW_CONST_FAST.compare_exchange(SWITCH_UNREAD, state, Relaxed, Relaxed).is_ok() && on {
        tracing::info!("Metal: constant buffer view records are read without the views lock (VICTORY_METAL_VIEW_CONST_FAST=1)");
    }
    on
}

/// What `VICTORY_METAL_VIEW_CONST_FAST` counts per present
/// (`MetalViewReads`): view reads by record kind, and the locked ones that
/// found [`VIEWS`] held by another thread. Each thread keeps its counts and
/// adds them to the totals every [`view_reads::FLUSH_EVERY`] reads, so the
/// counter increments do not bounce one cache line between the threads,
/// and when it exits ([`Drop`] of its counts). Each line therefore reports
/// the batches published since the sample before it, not the reads of its
/// own present: a thread's unpublished reads (fewer than `FLUSH_EVERY`)
/// show up on a later line, and those flushed at exit, after the last
/// present, can be absent from every line.
#[cfg(any(windows, test))]
mod view_reads {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Read {
        /// A constant buffer view record, decoded without the lock.
        ConstUnlocked,
        /// A table record, under the lock.
        TableLocked,
        /// A placed view record, under the lock.
        PlacedLocked,
        /// Of the locked reads, those whose `try_lock` found it held.
        Contended,
    }

    pub(super) const KINDS: usize = 4;
    pub(super) const NAMES: [&str; KINDS] = ["const_unlocked", "table_locked", "placed_locked", "contended"];
    pub(super) const FLUSH_EVERY: u64 = 256;
    static TOTALS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

    /// A thread's counts not yet added to [`TOTALS`], and how many reads
    /// they hold.
    struct Local {
        counts: Cell<[u64; KINDS]>,
        n: Cell<u64>,
    }

    impl Local {
        fn flush(&self) {
            let mut counts = self.counts.get();
            for (total, count) in TOTALS.iter().zip(counts.iter_mut()) {
                if *count != 0 {
                    total.fetch_add(*count, Ordering::Relaxed);
                    *count = 0;
                }
            }
            self.counts.set(counts);
            self.n.set(0);
        }
    }

    /// A thread that exits adds what it has left.
    impl Drop for Local {
        fn drop(&mut self) {
            self.flush();
        }
    }

    thread_local! {
        static LOCAL: Local = const { Local { counts: Cell::new([0; KINDS]), n: Cell::new(0) } };
    }

    pub(super) fn note(read: Read) {
        let kept = LOCAL.try_with(|local| {
            let mut counts = local.counts.get();
            counts[read as usize] += 1;
            local.counts.set(counts);
            let n = local.n.get() + 1;
            local.n.set(n);
            if n >= FLUSH_EVERY {
                local.flush();
            }
        });
        // A read from another thread-local's destructor, after this one's.
        if kept.is_err() {
            TOTALS[read as usize].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// This thread's counts not yet added to the totals (tests).
    #[cfg(test)]
    pub(super) fn local() -> [u64; KINDS] {
        LOCAL.with(|local| local.counts.get())
    }

    /// The totals, left as they are (tests).
    #[cfg(test)]
    pub(super) fn totals() -> [u64; KINDS] {
        std::array::from_fn(|k| TOTALS[k].load(Ordering::Relaxed))
    }

    #[cfg(test)]
    thread_local! {
        static ON_WOULD_BLOCK: std::cell::RefCell<Option<std::sync::mpsc::Sender<()>>> = const { std::cell::RefCell::new(None) };
    }

    /// Tests: this thread's `try_lock` of the views lock that finds it held
    /// sends on `signal` before it waits for the lock.
    #[cfg(test)]
    pub(super) fn on_would_block(signal: Option<std::sync::mpsc::Sender<()>>) {
        ON_WOULD_BLOCK.with(|hook| *hook.borrow_mut() = signal);
    }

    /// The `WouldBlock` branch: tell the test hook, if this thread set one.
    #[cfg(test)]
    pub(super) fn would_block() {
        ON_WOULD_BLOCK.with(|hook| {
            if let Some(signal) = hook.borrow().as_ref() {
                let _ = signal.send(());
            }
        });
    }

    /// The totals added since the last call.
    #[cfg(windows)]
    pub(super) fn take() -> [u64; KINDS] {
        std::array::from_fn(|k| TOTALS[k].swap(0, Ordering::Relaxed))
    }

    pub(super) fn fields(counts: [u64; KINDS]) -> String {
        NAMES.iter().zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
    }
}

/// The present line (`MetalViewReads`), while `VICTORY_METAL_VIEW_CONST_FAST`
/// is on. Its counts are batched deltas: the per-thread batches published
/// to the totals since the preceding sample ([`view_reads`]), not the reads
/// made within this present. A thread's final partial batch (fewer than
/// 256 reads), flushed when it exits, can be absent from the last line, so
/// sums over a run's lines may fall short by that much per thread. Off,
/// one inlined byte load and a branch per present.
#[cfg(windows)]
#[inline]
pub(crate) fn log_view_reads(frame: u64) {
    if view_const_fast() {
        log_view_reads_on(frame);
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn log_view_reads_on(frame: u64) {
    let counts = view_reads::take();
    tracing::info!("MetalViewReads frame={frame} {}", view_reads::fields(counts));
}

/// [`read_view_at`] with `VICTORY_METAL_VIEW_CONST_FAST` on. A constant
/// record is decoded from its words without [`VIEWS`]: the same view
/// [`read_view_locked`] reads, and the same `read` of it. Every other
/// record is read as [`read_view_locked`] reads it, under the lock (taken
/// with a `try_lock` first, so that a contended lock is counted).
#[cfg(any(windows, test))]
fn read_view_fast<R>(i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    use view_reads::{Read, note};
    let kind = generation >> KIND_SHIFT;
    if kind == CONSTANT {
        note(Read::ConstUnlocked);
        return Some(read(&constant_of(i, generation)));
    }
    if views_shared() {
        return read_view_shared(i, generation, read);
    }
    let views = match VIEWS.try_lock() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            note(Read::Contended);
            #[cfg(test)]
            view_reads::would_block();
            VIEWS.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    match kind {
        0 => {
            note(Read::TableLocked);
            if !record_is_live([i, generation]) {
                return None;
            }
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| read(view))
        }
        PLACED | PLACED_WIDE => {
            note(Read::PlacedLocked);
            views.placed_of(kind, i, generation).map(|view| read(&view))
        }
        _ => None,
    }
}

/// [`read_view_at`] with `VICTORY_METAL_VIEW_CONST_FAST` off: every
/// record under the views lock.
#[cfg(any(windows, test))]
fn read_view_locked<R>(i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    if views_shared() {
        return read_view_shared(i, generation, read);
    }
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    match generation >> KIND_SHIFT {
        0 => {
            if !record_is_live([i, generation]) {
                return None;
            }
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| read(view))
        }
        CONSTANT => Some(read(&constant_of(i, generation))),
        kind @ (PLACED | PLACED_WIDE) => views.placed_of(kind, i, generation).map(|view| read(&view)),
        _ => None,
    }
}

/// [`read_view_at`] with `VICTORY_METAL_VIEWS_RWLOCK=1` ([`views_shared`]):
/// the same view and the same `read` of it. A placed record takes no lock:
/// its shape is in [`SHAPES`] (no release to wait for: a placed view names
/// no resource). A shape not seen there yet (a record that reached this
/// thread by a path that did not order it after the shape was added) is
/// looked up again under the shared lock, which orders it after every
/// shape added under the exclusive one. A constant record is decoded from
/// its words, no lock taken. A table record is read under the shared lock,
/// which [`forget`] waits for, as under the exclusive one.
#[cfg(any(windows, test))]
fn read_view_shared<R>(i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    match generation >> KIND_SHIFT {
        kind @ (PLACED | PLACED_WIDE) => {
            let view = placed_in(&SHAPES, kind, i, generation).or_else(|| {
                VIEWS.read().unwrap_or_else(|e| e.into_inner()).placed_of(kind, i, generation)
            })?;
            Some(read(&view))
        }
        CONSTANT => Some(read(&constant_of(i, generation))),
        0 => {
            let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
            if !record_is_live([i, generation]) {
                return None;
            }
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| read(view))
        }
        _ => None,
    }
}

/// A clone of the view the record words name, with what `facts` reads of
/// the resources it names, read under the views lock ([`read_view_at_with`];
/// `const_fast` is [`view_const_fast`], read once by the caller's loop).
/// The clone may outlive its resources: what the caller needs of them it
/// takes from the facts, never through the clone.
#[cfg(any(windows, test))]
#[inline]
pub(crate) fn view_with_at<F>(const_fast: bool, i: u32, generation: u32, facts: impl FnOnce(&View) -> F) -> Option<(View, F)> {
    read_view_at_with(const_fast, i, generation, |view| (view.clone(), facts(view)))
}

/// The view recorded at `handle`, if one is (and its resource is alive).
#[cfg(any(windows, test))]
pub(crate) fn view(handle: u64) -> Option<View> {
    let [i, generation] = record_key(handle)?;
    view_at(i, generation)
}

/// The identity copied along with a view by CopyDescriptors.
#[cfg(any(windows, test))]
pub(crate) fn record_key(handle: u64) -> Option<[u32; 2]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (tag == VIEW_TAG).then_some([i, generation])
}

/// Whether record words name a constant buffer view whole (no table
/// entry): its view is decoded from them, no lock taken.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn record_is_constant([_, generation]: [u32; 2]) -> bool {
    generation >> KIND_SHIFT == CONSTANT
}

/// Whether record words name a placed view inline (`PLACED` or `PLACED_WIDE`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn record_is_placed([_, generation]: [u32; 2]) -> bool {
    matches!(generation >> KIND_SHIFT, PLACED | PLACED_WIDE)
}

/// Pure lock-free decode of an inline view record (`CONSTANT`, `PLACED`, or
/// `PLACED_WIDE` whose shape is already published in [`SHAPES`]).
/// Never acquires `VIEWS`; returns `None` for table records or unpublished
/// placed shapes so the caller falls back to the locked path.
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn read_inline_view_lockfree<R>(i: u32, generation: u32, read: impl FnOnce(&View) -> R) -> Option<R> {
    match generation >> KIND_SHIFT {
        CONSTANT => Some(read(&constant_of(i, generation))),
        kind @ (PLACED | PLACED_WIDE) => placed_in(&SHAPES, kind, i, generation).map(|view| read(&view)),
        _ => None,
    }
}

/// Whether record words name entry `i` of the views table (kind bits 0):
/// a shader or unordered view, a sampler, or a constant buffer view that
/// did not fit its record.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn record_is_table([_, generation]: [u32; 2]) -> bool {
    generation >> KIND_SHIFT == 0
}

/// The views lock was held when [`try_table_view_with`] asked for it.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewsBusy;

/// W12-58 (`VICTORY_METAL_CBV_WRITE_THROUGH=1`, on a title thread): what
/// [`view_with_at`] answers for a live table record, read under the views
/// lock taken without waiting (shared with `VICTORY_METAL_VIEWS_RWLOCK`
/// on, else exclusive): `Err` when another thread holds it, so a title
/// thread never waits behind the submit thread or the helper. `Ok(None)`:
/// no table record, or no longer live. `facts` runs under the lock, as
/// [`read_view_at`]'s `read` does, so the resources a live view names are
/// alive while it runs ([`forget`] takes the lock exclusive).
#[cfg(any(windows, test))]
pub(crate) fn try_table_view_with<F>(i: u32, generation: u32, facts: impl FnOnce(&View) -> F)
    -> Result<Option<(View, F)>, ViewsBusy> {
    if !record_is_table([i, generation]) || !record_is_live([i, generation]) {
        return Ok(None);
    }
    let read = |views: &Views| {
        let (view, current) = views.list.get(i as usize)?;
        (*current == generation).then(|| (view.clone(), facts(view)))
    };
    if views_shared() {
        match VIEWS.try_read() {
            Ok(views) => Ok(read(&views)),
            Err(std::sync::TryLockError::Poisoned(e)) => Ok(read(&e.into_inner())),
            Err(std::sync::TryLockError::WouldBlock) => Err(ViewsBusy),
        }
    } else {
        match VIEWS.try_lock() {
            Ok(views) => Ok(read(&views)),
            Err(std::sync::TryLockError::Poisoned(e)) => Ok(read(&e.into_inner())),
            Err(std::sync::TryLockError::WouldBlock) => Err(ViewsBusy),
        }
    }
}

/// Whether a cached entry still names a live view. Inline records name
/// their view directly, so only table records can become stale.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn record_is_live([i, generation]: [u32; 2]) -> bool {
    generation >> KIND_SHIFT != 0
        || (generation != 0 && LIVE_GENERATIONS.get(i) == generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// A null description replaces the slot with a null constant buffer view.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let [lo, hi, size, _] = words(desc).unwrap_or_default();
    #[cfg(any(windows, test))]
    if size & 12 != 0 {
        crate::backend::metal_direct_msl_fast_bounds::note_ragged_cbv(size);
    }
    let address = u64::from(lo) | u64::from(hi) << 32;
    let view = View::Constant(address, size);
    #[cfg(windows)]
    if crate::backend::metal_pool_write_resolve::resolves() {
        let key = record(handle, view.clone());
        if let Some(key) = key
            && record_is_constant(key)
        {
            crate::backend::metal::pool_write_resolve(key, &view);
        }
        return;
    }
    record(handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let desc_words = words(desc);
    #[cfg(any(windows, test))]
    if !resource.is_null() {
        let first = match desc_words.as_ref() {
            None => Some(0),
            Some(w) if w[1] == 1 || w[1] == 11 => None,
            Some(w) => Some(crate::backend::metal_texture_view::srv_most_detailed_mip(w).unwrap_or(0)),
        };
        if let Some(first) = first {
            crate::resource::note_srv_first_mip(resource, first);
        }
    }
    record(handle, View::Shader(resource as usize, desc_words));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    #[cfg(windows)]
    crate::backend::metal_depth_uav_scope::note_uav_view(&view);
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Resource);
    if let Some(view) = placed_view(false, resource, desc) {
        #[cfg(any(windows, test))]
        if let View::Placed(false, ref res, ref d) = view
            && res[0] != 1
            && d[1] != 1
        {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let first = crate::backend::metal_texture_view::srv_most_detailed_mip(&d[..10]).unwrap_or(0);
            crate::resource::note_placed_srv_first_mip(address, res, first);
        }
        #[cfg(windows)]
        if crate::backend::metal_pool_write_resolve::resolves()
            && matches!(&view, View::Placed(_, _, d) if !crate::backend::metal_views::placed_texture(d))
        {
            let key = record(handle, view.clone());
            if let Some(key) = key
                && record_is_placed(key)
            {
                crate::backend::metal::pool_write_resolve(key, &view);
            }
            return;
        }
        record(handle, view);
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _ours = crate::free_run::threads::timed(crate::free_run::threads::Cat::Resource);
    if let Some(view) = placed_view(true, resource, desc) {
        #[cfg(windows)]
        crate::backend::metal_depth_uav_scope::note_uav_view(&view);
        #[cfg(windows)]
        if crate::backend::metal_pool_write_resolve::resolves()
            && matches!(&view, View::Placed(_, _, d) if !crate::backend::metal_views::placed_texture(d))
        {
            let key = record(handle, view.clone());
            if let Some(key) = key
                && record_is_placed(key)
            {
                crate::backend::metal::pool_write_resolve(key, &view);
            }
            return;
        }
        record(handle, view);
    }
}

/// The placed view the title described, without the words it can leave
/// unwritten ([`without_placed_padding`]): repeats of one view that differ
/// only there are one table entry where they need one (shapes full, an
/// address past 1 TiB, `VICTORY_VIEW_INLINE=0`) instead of one each, and
/// read back alike.
fn placed_view(unordered: bool, resource: *const [u32; 14], desc: *const [u32; 16]) -> Option<View> {
    let (mut resource, mut desc) = (words(resource)?, words(desc)?);
    without_placed_padding(unordered, &mut resource, &mut desc);
    Some(View::Placed(unordered, resource, desc))
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else { return };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        if count != 0 {
            if let Some((heap, first)) = shader_range(dst, len, kind) {
                mirror_slots(heap, first, dst, count);
            } else {
                for i in 0..u64::from(count) {
                    mirror(dst + i * step);
                }
            }
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
#[cfg(windows)]
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
#[cfg(windows)]
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

#[cfg(windows)]
fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        pending_any: MetalPending::default(),
        #[cfg(windows)]
        metal_all: std::sync::atomic::AtomicBool::new(false),
        #[cfg(windows)]
        metal_slots: std::sync::OnceLock::new(),
        #[cfg(windows)]
        metal_clamp_logged: std::sync::atomic::AtomicBool::new(false),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        heaps.push(crate::backend::metal_cbv_wt::HeapAt {
            start,
            end: start + size,
            heap: at,
            kind: desc.kind,
            count: desc.count,
            step: increment(desc.kind).unwrap_or(0),
        });
        shader_heaps_changed(&heaps);
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

/// A reference to a title descriptor heap held by work that can outlive
/// the title's own (the `metal-refresh-ahead` helper): the heap is freed
/// only once the title and every hold have released it, so a delayed reader
/// never finds it freed. Its drop may free the heap: drop it holding no lock.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct HeapHold(This);

// SAFETY: the reference count is atomic and the heap's last release may run
// on any thread (`Drop for Heap` takes its own lock).
unsafe impl Send for HeapHold {}

impl HeapHold {
    /// Holds the descriptor heap at `at`, which the caller knows is alive.
    pub(crate) fn new(at: usize) -> Self {
        let this = at as This;
        object::add_ref(this);
        Self(this)
    }
}

impl Drop for HeapHold {
    fn drop(&mut self) {
        object::release_boxed::<Heap>(self.0);
    }
}

#[cfg(test)]
pub(crate) fn test_heap(count: u32) -> This {
    let desc = HeapDesc { kind: 0, count, flags: 1, nodes: 0 };
    let mut out = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut out), object::S_OK);
    out
}

#[cfg(test)]
pub(crate) fn test_release_heap(this: This) -> u32 {
    release(this)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(all(windows, test))]
pub(crate) use tests::metal_test_sampler_heap;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// W12-243: the stamp keeps its 88 bytes, and every field a pool
    /// stamp's fast held check and `take_ahead` read lies in the first
    /// [`SLOT_STAMP_HOT_BYTES`] (49): one 64-byte line once the stamp
    /// starts one.
    #[test]
    fn slot_stamp_hot_fields_come_first() {
        use std::mem::offset_of;
        assert_eq!(size_of::<SlotStamp>(), 88);
        assert_eq!(SLOT_STAMP_HOT_BYTES, 49);
        for hot in [offset_of!(SlotStamp, key), offset_of!(SlotStamp, epoch), offset_of!(SlotStamp, revision),
            offset_of!(SlotStamp, scope), offset_of!(SlotStamp, fast_token), offset_of!(SlotStamp, fast_revision),
            offset_of!(SlotStamp, ahead)] {
            assert!(hot < SLOT_STAMP_HOT_BYTES, "{hot}");
        }
        for cold in [offset_of!(SlotStamp, title), offset_of!(SlotStamp, wrappers), offset_of!(SlotStamp, range_start),
            offset_of!(SlotStamp, range_len)] {
            assert!(cold >= SLOT_STAMP_HOT_BYTES, "{cold}");
        }
    }

    #[test]
    fn dirty_cells_replay_the_final_value_once_in_slot_order() {
        let mut dirty = DirtyCells::default();
        for range in [126..192, 1..1, 64..65, 60..68, 127..129, 60..68, u32::MAX - 1..u32::MAX] {
            dirty.mark(range);
        }
        let expected = (60..68).chain(126..192).chain([u32::MAX - 1]);
        assert!(dirty.slots().eq(expected));
    }

    #[test]
    fn dirty_cells_peek_leaves_slots_queued() {
        let mut dirty = DirtyCells::default();
        dirty.mark(60..68);
        dirty.mark(130..131);
        assert_eq!(dirty.peek(3), [60, 61, 62]);
        assert_eq!(dirty.peek(100), (60..68).chain([130]).collect::<Vec<_>>());
        assert!(dirty.slots().eq((60..68).chain([130])));
    }

    #[test]
    fn incremental_root_words_match_a_full_pack_after_partial_updates() {
        use victory_shader::{RootType, emit::UserData};
        let words = [
            UserData { index: 3, slot: 2, root: RootType::Constants, dword: 1 },
            UserData { index: 0, slot: 2, root: RootType::Constants, dword: 0 },
            UserData { index: 1, slot: 193, root: RootType::Table, dword: 0 },
        ];
        let mut used = RootMask::default();
        for word in &words { used.mark(word.slot); }
        let mut packed = [0; 16];
        for (step, slot) in [None, Some(2), Some(98), Some(193)].into_iter().enumerate() {
            let mut dirty = RootMask::ALL;
            if let Some(slot) = slot {
                dirty = RootMask::default();
                dirty.mark(slot);
            }
            let value = |u: &UserData| if u.slot == 193 {
                if step >= 3 { 128 } else { 32 }
            } else { u.dword + if step >= 1 { 50 } else { 17 } };
            let calls = std::cell::Cell::new(0);
            dirty.patch_words(used, &words, &mut packed, |u| {
                calls.set(calls.get() + 1);
                value(u)
            });
            let mut reference = [0; 16];
            RootMask::ALL.patch_words(used, &words, &mut reference, value);
            assert_eq!(packed, reference);
            assert_eq!(calls.get(), [3, 2, 0, 1][step]);
        }
        RootMask::default().patch_words(used, &words, &mut packed, |_| panic!("clean pack"));
    }

    #[test]
    fn null_cbv_overwrites_a_populated_slot() {
        let null = std::ptr::null();
        let mut slot = [0u64; 4];
        let handle = slot.as_mut_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], handle);
        assert_eq!(view(handle), Some(View::Constant(0x1_0000_1000, 256)));
        create_cbv(null, std::ptr::null(), handle);
        assert_eq!(view(handle), Some(View::Constant(0, 0)));
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[test]
    fn a_heap_hold_keeps_the_heap_past_the_titles_final_release() {
        let h = test_heap(16);
        let first = HeapHold::new(h as usize);
        let second = HeapHold::new(h as usize);
        // The title's final release leaves the holds' references.
        assert_eq!(release(h), 2);
        assert_eq!(heap(h).count(), 16, "a delayed reader still finds the heap");
        drop(first);
        assert_eq!(heap(h).count(), 16);
        assert_eq!(object::add_ref(h), 2);
        assert_eq!(release(h), 1);
        // The last hold frees it.
        drop(second);
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    #[cfg(windows)]
    #[test]
    fn overlapping_copy_queues_the_destination_range() {
        let desc = HeapDesc { kind: VIEWS_KIND, count: 4, flags: SHADER_VISIBLE, nodes: 0 };
        let mut ptr = std::ptr::null();
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut ptr), S_OK);
        let h = heap(ptr);
        for i in 0..3 {
            create_cbv(std::ptr::null(), &[0x1000 + i * 256, 0, 256, 0], h.handle(i).unwrap());
        }
        assert!(h.take_pending().eq([0, 1, 2]));
        let keys: Vec<_> = (0..3).map(|i| record_key(h.handle(i).unwrap())).collect();
        copy_simple(std::ptr::null(), 3, h.handle(1).unwrap(), h.start, VIEWS_KIND);
        assert!(h.take_pending().eq([1, 2, 3]));
        for (i, key) in (1..4).zip(keys) {
            assert_eq!(record_key(h.handle(i).unwrap()), key);
        }
        release(ptr);
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    #[test]
    fn the_view_const_fast_switch_is_on_unless_turned_off() {
        assert!(view_const_fast_for(None));
        assert!(view_const_fast_for(Some("")));
        assert!(view_const_fast_for(Some("on")));
        assert!(view_const_fast_for(Some("1")));
        assert!(view_const_fast_for(Some(" 1 ")));
        assert!(!view_const_fast_for(Some("0")));
        assert!(!view_const_fast_for(Some(" off ")));
        assert!(!view_const_fast_for(Some("false")));
    }

    #[test]
    fn the_view_reads_line_names_every_count() {
        let line = view_reads::fields([1, 2, 3, 4]);
        assert_eq!(line, "const_unlocked=1 table_locked=2 placed_locked=3 contended=4");
        assert_eq!(line.matches('=').count(), view_reads::KINDS);
    }

    /// A small deterministic generator for the randomized equivalence tests.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    /// Lever C4 (`VICTORY_METAL_VIEW_CONST_FAST`): for every kind of record
    /// (constant views named whole, constant views that need a table entry,
    /// placed views named whole and as table entries, resource views,
    /// released views, stale and never-made words), the fast read hands
    /// `read` the same view as the locked read, and `read` runs exactly when
    /// it runs locked. The refresh paths' entries and side tables are
    /// functions of what `read` returns (`SlotFacts::read`, `is_buffer_view`,
    /// the hazard facts), so they come out the same bit for bit.
    #[test]
    fn the_fast_view_read_matches_the_locked_read_for_every_record_kind() {
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
        let mut records: Vec<[u32; 2]> = Vec::new();
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x0c40_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        for n in 0..4_000u64 {
            let r = rng.next();
            let view = match r % 6 {
                // A constant buffer view named whole: any address below 47 bits,
                // sizes below 16 KiB or multiples of 256 below 4 MiB. Its words
                // are made by `constant_words` itself, not `words_for`, so the
                // records are constant ones whatever VICTORY_VIEW_INLINE says.
                0 | 1 => {
                    let address = (rng.next() & ((1 << CONSTANT_ADDRESS_BITS) - 1)) & !0xff;
                    let size = if r & 0x100 == 0 { (rng.next() % (1 << 14)) as u32 } else { ((rng.next() % (1 << 14)) as u32) << 8 };
                    records.push(constant_words(address, size).expect("a constant view that fits its record"));
                    continue;
                }
                // A constant buffer view that does not fit its record: a table entry.
                2 => View::Constant(0x7c_0000_0000_0000 | (n << 8), 256),
                // A view of placed memory: named whole below 1 TiB, else a table entry.
                3 => {
                    let mut desc: [u32; 16] = std::array::from_fn(|k| 0x0c50_0000 + k as u32);
                    (desc[1], desc[3], desc[9]) = (1, 0, 0);
                    desc[6] = (rng.next() % 8) as u32;
                    let placed = if r & 0x200 == 0 { 0x0c_0000_0000 + (rng.next() % (1 << 24)) * 8 } else { 0x200_0000_0000 + n * 16 };
                    (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
                    View::Placed(r & 0x400 != 0, resource, desc)
                }
                // A view of a title resource (released below for some).
                _ => View::Shader(0x0c60_0000 + (n as usize) * 0x40, None),
            };
            records.push(words_for(view));
        }
        // Some resources released: their records go stale.
        for n in (0..4_000u64).step_by(7) {
            forget(0x0c60_0000 + (n as usize) * 0x40);
        }
        // Words no view was made with, out of reach of the views other tests
        // make meanwhile: table entries past the table, placed shapes past
        // 2^21, and constant views at any address.
        for _ in 0..500 {
            let i = rng.next() as u32;
            let generation = rng.next() as u32;
            records.push([i | 0x8000_0000, (generation & GENERATIONS).max(1)]);
            records.push([i, CONSTANT << KIND_SHIFT | (generation & GENERATIONS)]);
            records.push([i, PLACED << KIND_SHIFT | 0x2000_0000 | (generation & GENERATIONS)]);
            records.push([i, PLACED_WIDE << KIND_SHIFT | 0x2000_0000 | (generation & GENERATIONS)]);
        }
        let mut constants = 0;
        for &[i, generation] in &records {
            let mut ran = [0u32; 2];
            let locked = read_view_at_with(false, i, generation, |view| {
                ran[0] += 1;
                (view.clone(), view.resources())
            });
            let fast = read_view_at_with(true, i, generation, |view| {
                ran[1] += 1;
                (view.clone(), view.resources())
            });
            assert_eq!(fast, locked, "record {i:#x} {generation:#x}");
            assert_eq!(ran[0], ran[1], "read runs as often: record {i:#x} {generation:#x}");
            if generation >> KIND_SHIFT == CONSTANT {
                constants += 1;
                assert_eq!(fast.as_ref().map(|(_, resources)| *resources), Some([0, 0]), "a constant view names no resource");
            }
        }
        assert!(constants > 1_000, "the test made constant records ({constants})");
    }

    /// Lever C4 with `VICTORY_METAL_VIEWS_RWLOCK` off (the exclusive path,
    /// pinned on the reader): a constant record is read while another
    /// thread holds the views lock (it is never taken); a table record read
    /// then finds the lock held, is counted as contended, and waits for it.
    /// The holder lets go only once the reader's `try_lock` has said
    /// `WouldBlock`.
    #[test]
    fn a_fast_constant_read_never_takes_the_views_lock() {
        use std::sync::mpsc;
        use std::time::Duration;
        let [ci, cg] = constant_words(0x6_2000_0100, 512).expect("fits");
        let [ti, tg] = words_for(View::Shader(0x0c70_0000, None));
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(views);
        });
        locked_rx.recv().unwrap();
        let (read_tx, read_rx) = mpsc::channel();
        let (blocked_tx, blocked_rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            set_views_shared_on_thread(Some(false));
            view_reads::on_would_block(Some(blocked_tx));
            let constant = read_view_at_with(true, ci, cg, |view| view.clone());
            let before = view_reads::local();
            read_tx.send(constant).unwrap();
            let table = read_view_at_with(true, ti, tg, |view| view.clone());
            let after = view_reads::local();
            view_reads::on_would_block(None);
            (table, before, after)
        });
        let constant = read_rx.recv_timeout(Duration::from_secs(10)).expect("a constant read waited for the views lock");
        assert_eq!(constant, Some(View::Constant(0x6_2000_0100, 512)));
        // The table read finds the lock held and waits until it is let go.
        blocked_rx.recv_timeout(Duration::from_secs(10)).expect("the table read found the views lock held");
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        let (table, before, after) = reader.join().unwrap();
        assert_eq!(table, Some(View::Shader(0x0c70_0000, None)));
        use view_reads::Read;
        assert_eq!(before[Read::ConstUnlocked as usize], 1);
        assert_eq!(after[Read::TableLocked as usize] - before[Read::TableLocked as usize], 1);
        assert_eq!(after[Read::Contended as usize] - before[Read::Contended as usize], 1);
    }

    /// Lever C5 (`VICTORY_METAL_VIEWS_RWLOCK` on, the shared path, pinned on
    /// the reader): a constant, a table and a placed record read as on the
    /// exclusive path, and only constant reads are counted, never a
    /// contended one. While another thread holds the views lock exclusive,
    /// the constant read does not wait and the table read waits until it is
    /// let go. (A shared holder is not tested: a writer queued meanwhile by
    /// a test running alongside would hold the reader up.)
    #[test]
    fn shared_view_reads_wait_only_for_an_exclusive_holder() {
        use std::sync::mpsc;
        use std::time::Duration;
        let [ci, cg] = constant_words(0x6_2300_0100, 512).expect("fits");
        let [ti, tg] = words_for(View::Shader(0x0ca0_0000, None));
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x0cb0_0000 + k as u32);
        (desc[1], desc[3], desc[9]) = (1, 0, 0);
        (desc[10], desc[11]) = (0x0e_0000_0000u64 as u32, (0x0e_0000_0000u64 >> 32) as u32);
        let [pi, pg] = words_for(View::Placed(false, [0; 14], desc));
        let (shared, exclusive, before, after) = std::thread::spawn(move || {
            let read = |const_fast: bool| [
                read_view_at_with(const_fast, ci, cg, |view| view.clone()),
                read_view_at_with(const_fast, ti, tg, |view| view.clone()),
                read_view_at_with(const_fast, pi, pg, |view| view.clone()),
            ];
            set_views_shared_on_thread(Some(false));
            let exclusive = read(false);
            set_views_shared_on_thread(Some(true));
            let before = view_reads::local();
            let shared = (read(true), read(false));
            let after = view_reads::local();
            (shared, exclusive, before, after)
        }).join().unwrap();
        assert_eq!(exclusive[0], Some(View::Constant(0x6_2300_0100, 512)));
        assert_eq!(exclusive[1], Some(View::Shader(0x0ca0_0000, None)));
        assert!(exclusive[2].is_some());
        assert_eq!(shared.0, exclusive, "fast shared reads");
        assert_eq!(shared.1, exclusive, "locked shared reads");
        use view_reads::Read;
        assert_eq!(after[Read::ConstUnlocked as usize] - before[Read::ConstUnlocked as usize], 1);
        for kind in [Read::TableLocked, Read::PlacedLocked, Read::Contended] {
            assert_eq!(after[kind as usize], before[kind as usize], "{kind:?}");
        }
        // An exclusive holder: the constant read goes through, the table
        // read waits for it.
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(views);
        });
        locked_rx.recv().unwrap();
        let (constant_tx, constant_rx) = mpsc::channel();
        let (table_tx, table_rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            set_views_shared_on_thread(Some(true));
            constant_tx.send(read_view_at_with(true, ci, cg, |view| view.clone())).unwrap();
            table_tx.send(read_view_at_with(true, ti, tg, |view| view.clone())).unwrap();
        });
        let constant = constant_rx.recv_timeout(Duration::from_secs(10)).expect("a constant read waited for the views lock");
        assert_eq!(constant, Some(View::Constant(0x6_2300_0100, 512)));
        assert!(table_rx.recv_timeout(Duration::from_millis(100)).is_err(), "a table read went past an exclusive holder");
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        assert_eq!(table_rx.recv_timeout(Duration::from_secs(10)).expect("the table read finished"), Some(View::Shader(0x0ca0_0000, None)));
        reader.join().unwrap();
    }

    /// Lever C4's counts: a thread that exits with fewer than
    /// `FLUSH_EVERY` reads counted adds them to the totals as it goes. The
    /// totals only grow here (`take` runs at presents alone), so other
    /// tests' reads meanwhile can only add to them.
    #[test]
    fn a_thread_that_exits_adds_its_last_view_reads() {
        use view_reads::Read;
        let before = view_reads::totals();
        let left = std::thread::spawn(|| {
            let [i, generation] = constant_words(0x6_2200_0000, 256).expect("fits");
            for _ in 0..5 { read_view_at_with(true, i, generation, |_| ()); }
            view_reads::local()
        }).join().unwrap();
        assert_eq!(left[Read::ConstUnlocked as usize], 5, "fewer than FLUSH_EVERY: kept on the thread");
        let after = view_reads::totals();
        assert!(after[Read::ConstUnlocked as usize] >= before[Read::ConstUnlocked as usize] + 5, "{before:?} -> {after:?}");
    }

    /// Lever C4's counts with `VICTORY_METAL_VIEWS_RWLOCK` off (the
    /// exclusive path, pinned on the reading thread; the shared path's are
    /// in [`shared_view_reads_wait_only_for_an_exclusive_holder`]): per kind,
    /// on the reading thread, until they are added to the totals.
    #[test]
    fn fast_view_reads_are_counted_by_record_kind() {
        let counts = std::thread::spawn(|| {
            set_views_shared_on_thread(Some(false));
            let constant = constant_words(0x6_2100_0000, 256).expect("fits");
            let table = words_for(View::Shader(0x0c80_0000, None));
            let mut desc: [u32; 16] = std::array::from_fn(|k| 0x0c90_0000 + k as u32);
            (desc[1], desc[3], desc[9]) = (1, 0, 0);
            (desc[10], desc[11]) = (0x0d_0000_0000u64 as u32, (0x0d_0000_0000u64 >> 32) as u32);
            let placed = words_for(View::Placed(false, [0; 14], desc));
            for _ in 0..3 { read_view_at_with(true, constant[0], constant[1], |_| ()); }
            for _ in 0..2 { read_view_at_with(true, table[0], table[1], |_| ()); }
            read_view_at_with(true, placed[0], placed[1], |_| ());
            // The locked read counts nothing.
            read_view_at_with(false, constant[0], constant[1], |_| ());
            (view_reads::local(), placed[1] >> KIND_SHIFT)
        }).join().unwrap();
        let (counts, placed_kind) = counts;
        use view_reads::Read;
        assert_eq!(counts[Read::ConstUnlocked as usize], 3);
        if placed_kind == 0 {
            // VICTORY_VIEW_INLINE=0: the placed view is a table entry.
            assert_eq!(counts[Read::TableLocked as usize], 3);
        } else {
            assert_eq!(counts[Read::TableLocked as usize], 2);
            assert_eq!(counts[Read::PlacedLocked as usize], 1);
        }
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        (desc[1], desc[3], desc[9]) = (1, 0, 0); // Buffer SRV.
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.lock().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.lock().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        // SAFETY: each handle below refers to a slot of 32 bytes.
        let words = |handle: u64| unsafe { (handle as *const [u32; 3]).read_unaligned() };
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000 + (n % 2) * 8;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            let mut raw_resource = resource;
            let mut raw_desc = desc;
            raw_resource[1] = n as u32;
            raw_resource[13] = !(n as u32);
            raw_desc[3] = n as u32 ^ 0xaaaa_aaaa;
            raw_desc[9] = n as u32 ^ 0x5555_5555;
            create_placed_srv(null, &raw_resource, &raw_desc, at);
            let kind = if n % 2 == 0 { PLACED_WIDE } else { PLACED };
            assert_eq!(words(at)[2] >> KIND_SHIFT, kind);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // Buffer element count, texture payload word 9, and the UAV union
        // fields are meaningful and must distinguish shapes.
        desc[6] += 1;
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(shapes(), 2);
        desc[1] = 5; // Texture 2D array SRV.
        for lod in [1.0f32, 2.0] {
            desc[9] = lod.to_bits();
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(shapes(), 4);
        (desc[1], desc[3], desc[9]) = (1, 42, 0);
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 5);
        // Placed memory past 1 TiB (not title memory) is a table entry,
        // made without the SRV's padding word.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        desc[3] = 0;
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A placed view that needs a table entry (its address does not fit a
    /// record) is made without the words the title leaves unwritten: its
    /// repeats with other padding name one entry and read back alike, and
    /// a word the view uses still makes another (Vice-Tay f07e54a, ce91490).
    #[test]
    fn placed_views_needing_entries_ignore_padding() {
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // SAFETY: the handle refers to a slot of 32 bytes.
        let words = |handle: u64| unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // A 2D texture, a resource description no other test uses.
        let resource: [u32; 14] = [3, 0, 0x10000, 0, 0x5eed_0400, 0, 0x400, 0x10001, 28, 1, 0, 0, 0, 0];
        for (unordered, create, live) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _), 4..8),
            (true, create_placed_uav, 2..4),
        ] {
            let mut desc = [0u32; 16];
            (desc[0], desc[1]) = (28, 4);
            desc[live.clone()].fill(1);
            // Past the 40 bits a record holds: a table entry.
            (desc[10], desc[11]) = (0x2000, 0x100);
            create(null, &resource, &desc, at);
            let first = words(at);
            assert_eq!(first[2] >> KIND_SHIFT, 0, "a table entry");
            assert_eq!(view(at), Some(View::Placed(unordered, resource, desc)));
            for n in 1..64u32 {
                let (mut noisy_resource, mut noisy) = (resource, desc);
                (noisy_resource[1], noisy_resource[13]) = (n, !n);
                noisy[live.end..10].fill(n.wrapping_mul(0x9e37_79b9));
                if !unordered {
                    noisy[3] = n;
                }
                create(null, &noisy_resource, &noisy, at);
                assert_eq!(words(at), first, "{unordered} {n}: one entry");
                assert_eq!(view(at), Some(View::Placed(unordered, resource, desc)));
            }
            let mut other = desc;
            other[live.start] += 1;
            create(null, &resource, &other, at);
            assert_ne!(words(at), first, "{unordered}: a used word counts");
        }
    }

    #[test]
    fn placed_view_shapes_ignore_only_padding_for_each_dimension() {
        // Each pair is (dimension, number of meaningful words in its union).
        let srvs = [(1, 5), (2, 3), (3, 5), (4, 4), (5, 6), (6, 0), (7, 2), (8, 3), (9, 3), (10, 5), (11, 2)];
        let uavs = [(1, 7), (2, 1), (3, 3), (4, 2), (5, 4), (6, 0), (7, 2), (8, 3)];
        let resource = [1; 14];
        for (unordered, start, variants) in [(false, 4, srvs.as_slice()), (true, 2, uavs.as_slice())] {
            for &(dimension, live_words) in variants {
                let end = start + live_words;
                let mut desc = [0; 16];
                desc[1] = dimension;
                desc[start..end].fill(1);
                let (expected, _) = shape_of(unordered, &resource, &desc);
                let mut padded = desc;
                padded[end..10].fill(u32::MAX);
                if !unordered {
                    padded[3] = u32::MAX;
                }
                assert_eq!(shape_of(unordered, &resource, &padded).0, expected, "{unordered} {dimension}");
                for word in start..end {
                    let mut changed = desc;
                    changed[word] += 1;
                    assert_ne!(shape_of(unordered, &resource, &changed).0, expected, "{unordered} {dimension} {word}");
                }
            }
        }
    }

    #[test]
    fn placed_shape_limit_reuses_known_shapes_and_refuses_new_ones() {
        assert_eq!(PLACED_SHAPE_LIMIT, 1 << 22);
        let mut views = Views {
            live: None,
            list: Default::default(),
            index: Default::default(),
            by_resource: Default::default(),
            free: Default::default(),
            shapes: ShapeStore::leaked(),
            shape_index: Default::default(),
            shape_collisions: Default::default(),
            ownerless: Default::default(),
        };
        // Exercise a full interner without allocating hundreds of MiB.
        let first = (false, [0; 14], [0; 14]);
        let second = (true, [0; 14], [0; 14]);
        assert_eq!(views.shape(first, 1), Some(0));
        assert_eq!(views.shape(second, 1), None);
        assert_eq!(views.shape(first, 1), Some(0));
    }

    /// Entries of views no resource releases stay under their cap: the
    /// oldest go stale (a new generation: the records naming them name no
    /// view, as [`record_is_live`] and [`view_at`] tell), the newest still
    /// name their views, entries are reused rather than added, and views of
    /// resources are never dropped.
    #[test]
    fn ownerless_entries_are_capped() {
        let mut views = Views {
            live: None,
            list: Default::default(),
            index: Default::default(),
            by_resource: Default::default(),
            free: Default::default(),
            shapes: ShapeStore::leaked(),
            shape_index: Default::default(),
            shape_collisions: Default::default(),
            ownerless: Default::default(),
        };
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        // What `view_at` gives for table records: the entry's view while
        // the generation is its own.
        let named = |views: &Views, words: [u32; 2]| {
            views.list.get(words[0] as usize).filter(|(_, g)| *g == words[1]).map(|(v, _)| v.clone())
        };
        let words: Vec<[u32; 2]> = (0..10).map(|n| views.entry_kept(placed(n), 4)).collect();
        assert!(words.iter().all(|w| w[1] >> KIND_SHIFT == 0), "table records");
        assert_eq!(views.index.len(), 4, "four kept");
        assert_eq!(views.ownerless.len(), 4);
        assert!(views.list.len() <= 5, "entries reused, not added: {}", views.list.len());
        for (n, &w) in words.iter().enumerate().take(6) {
            assert_ne!(named(&views, w), Some(placed(n as u32)), "entry {n} stale");
        }
        for (n, &w) in words.iter().enumerate().skip(6) {
            assert_eq!(named(&views, w), Some(placed(n as u32)), "entry {n} kept");
        }
        // A reused entry has another generation than the record of the
        // view it held before.
        let reused = words.iter().filter(|w| w[0] == words[0][0]).count();
        assert!(reused > 1, "entry {} reused", words[0][0]);
        assert_ne!(words[0], words.iter().rev().find(|w| w[0] == words[0][0]).copied().unwrap());
        // The same view written again keeps its words and its place.
        assert_eq!(views.entry_kept(placed(9), 4), words[9]);
        assert_eq!(views.ownerless.len(), 4);
        // A view of a resource is freed with the resource only.
        let shader = View::Shader(0x1234, None);
        let kept = views.entry_kept(shader.clone(), 4);
        for n in 10..40 {
            views.entry_kept(placed(n), 4);
        }
        assert_eq!(named(&views, kept), Some(shader));
        assert!(views.list.len() <= 6);
        // The generation check: an entry freed and made again for another
        // view is not freed by the old view's place in the queue.
        let old = views.entry_kept(placed(100), 4);
        views.free_ownerless(old[0], old[1]);
        assert_eq!(named(&views, old), None);
        let new = views.entry_kept(placed(101), 4);
        assert_eq!(new[0], old[0], "the freed entry is reused");
        assert_ne!(new[1], old[1], "under a new generation");
        views.free_ownerless(old[0], old[1]);
        assert_eq!(named(&views, new), Some(placed(101)), "the old generation frees nothing");
        // 0 keeps them all.
        let before = views.index.len();
        for n in 40..60 {
            views.entry_kept(placed(n), 0);
        }
        assert_eq!(views.index.len(), before + 20);
    }

    #[test]
    fn the_ownerless_cap_switch_parses_or_falls_back() {
        assert_eq!(parse_ownerless_cap(None), 1 << 20);
        assert_eq!(parse_ownerless_cap(Some(" 4096 ")), 4096);
        assert_eq!(parse_ownerless_cap(Some("0")), 0);
        assert_eq!(parse_ownerless_cap(Some("lots")), 1 << 20);
    }

    #[test]
    fn record_liveness_is_lock_free_across_forget_and_recreate() {
        let resource = 0x7799_0000;
        let view = View::Shader(resource, None);
        let old = words_for(view.clone());
        // The table mutex may already be held on another thread.
        {
            let _views = VIEWS.lock().unwrap();
            assert!(record_is_live(old));
        }
        forget(resource);
        assert!(!record_is_live(old));
        assert_eq!(view_at(old[0], old[1]), None);
        let new = words_for(view.clone());
        assert_ne!(old, new);
        assert!(record_is_live(new));
        assert!(!record_is_live(old));
        assert_eq!(view_at(new[0], new[1]), Some(view));
        forget(resource);
        assert!(!record_is_live(new));
    }

    /// A placed view as the title's writes leave it ([`placed_view`]):
    /// shape `n` at `address`.
    fn placed_test_view(unordered: bool, n: u32, address: u64) -> View {
        let mut resource = [0u32; 14];
        resource[0] = 3; // Texture2D
        resource[2] = 0x7c50_0000 | n;
        let mut desc = [0u32; 16];
        desc[0] = 28;
        desc[1] = 4; // Texture2D
        desc[4] = n;
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        without_placed_padding(unordered, &mut resource, &mut desc);
        View::Placed(unordered, resource, desc)
    }

    #[test]
    fn the_views_rwlock_switch_is_on_unless_turned_off() {
        assert!(views_shared_for(None));
        assert!(views_shared_for(Some("")));
        assert!(views_shared_for(Some("on")));
        assert!(views_shared_for(Some("1")));
        assert!(views_shared_for(Some(" 1 ")));
        assert!(!views_shared_for(Some("0")));
        assert!(!views_shared_for(Some(" off ")));
        assert!(!views_shared_for(Some("false")));
    }

    #[test]
    fn shape_store_places_every_number_once() {
        let mut next = (0, 0);
        for n in 0..PLACED_SHAPE_LIMIT {
            let place = ShapeStore::place(n);
            assert_eq!(place, next, "shape {n}");
            assert!(place.0 < SHAPE_BUCKETS && place.1 < ShapeStore::bucket_len(place.0));
            next = if place.1 + 1 == ShapeStore::bucket_len(place.0) { (place.0 + 1, 0) } else { (place.0, place.1 + 1) };
        }
        let store = ShapeStore::leaked();
        let shape = |n: u32| (n % 3 == 0, [n; 14], [!n; 14]);
        for n in 0..5000 {
            assert_eq!(store.push(shape(n), 5000), Some(n));
        }
        assert_eq!(store.push(shape(5000), 5000), None, "past the limit nothing is added");
        assert_eq!(store.len(), 5000);
        assert!((0..5000).all(|n| store.get(n as usize) == Some(shape(n))));
        assert_eq!(store.get(5000), None);
        assert_eq!(store.iter().count(), 5000);
    }

    /// The last bucket holds only what is left of the limit (1,024 shapes,
    /// not 4,194,304), and a store with it is freed with that length.
    #[test]
    fn shape_store_last_bucket_holds_only_the_rest() {
        let last = SHAPE_BUCKETS - 1;
        let start = SHAPE_FIRST * ((1 << last) - 1);
        assert_eq!(start, 4_193_280);
        assert_eq!(ShapeStore::bucket_len(last), PLACED_SHAPE_LIMIT - start);
        assert_eq!(ShapeStore::bucket_len(last), 1024);
        assert!((0..last).all(|b| ShapeStore::bucket_len(b) == SHAPE_FIRST << b));
        assert_eq!((0..SHAPE_BUCKETS).map(ShapeStore::bucket_len).sum::<usize>(), PLACED_SHAPE_LIMIT);
        assert_eq!(ShapeStore::place(PLACED_SHAPE_LIMIT - 1), (last, 1023));

        // Only the last bucket allocated: its first and its last place.
        let store = ShapeStore::new();
        let shape = |n: u32| (n % 2 == 1, [n; 14], [!n; 14]);
        store.len.store(start, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(store.push(shape(1), PLACED_SHAPE_LIMIT), Some(start as u32));
        assert_eq!(store.get(start), Some(shape(1)));
        store.len.store(PLACED_SHAPE_LIMIT - 1, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(store.push(shape(2), PLACED_SHAPE_LIMIT), Some(PLACED_SHAPE_LIMIT as u32 - 1));
        assert_eq!(store.get(PLACED_SHAPE_LIMIT - 1), Some(shape(2)));
        assert_eq!(store.push(shape(3), usize::MAX), None, "the store holds the limit, no more");
        assert_eq!(store.get(PLACED_SHAPE_LIMIT), None);
        assert!((0..last).all(|b| store.buckets[b].load(std::sync::atomic::Ordering::Relaxed).is_null()));
        drop(store);
    }

    /// Readers that read shapes while the writer adds them see each one
    /// whole once its number is published, and none before.
    #[test]
    fn shape_store_readers_see_whole_shapes_while_one_writes() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let store = ShapeStore::leaked();
        let shape = |n: u32| (n % 2 == 0, [n; 14], [n.rotate_left(16) ^ 0x5a5a_5a5a; 14]);
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|r| {
                let done = std::sync::Arc::clone(&done);
                std::thread::spawn(move || {
                    let mut seen = 0usize;
                    while !done.load(Ordering::Acquire) || seen < store.len() {
                        let len = store.len();
                        for n in (seen.saturating_sub(64) + r)..len {
                            assert_eq!(store.get(n), Some(shape(n as u32)), "shape {n}");
                        }
                        // Past every shape the writer adds: never there.
                        assert_eq!(store.get(40_000), None);
                        seen = len;
                    }
                    seen
                })
            })
            .collect();
        for n in 0..40_000 {
            store.push(shape(n), PLACED_SHAPE_LIMIT);
        }
        done.store(true, Ordering::Release);
        for reader in readers {
            assert_eq!(reader.join().unwrap(), 40_000);
        }
    }

    /// With the switch on, every kind of record gives the words and the
    /// view the exclusive path gives.
    #[test]
    fn shared_words_and_reads_match_the_exclusive_ones() {
        let resource = 0x7c51_0000;
        let mut views = vec![
            View::Shader(resource, None),
            View::Shader(resource, Some([7; 10])),
            View::Unordered(resource, resource + 0x100, Some([3; 10])),
            View::Sampler([0x7c51; 13]),
            View::ConsoleSampler([0x7c52; 27]),
            View::Constant(0x7_7c51_0000, 256),
            // A size the record cannot carry: a table entry.
            View::Constant(0x7_7c51_0000, (4 << 20) + 256),
        ];
        for n in 0..6 {
            views.push(placed_test_view(n % 2 == 1, 0x7c51_0000 + n, 0x40_0000_0000 + u64::from(n) * 0x1_0000 + 8));
            views.push(placed_test_view(false, 0x7c51_0000 + n, 0x40_0000_0000 + u64::from(n) * 0x1_0000));
        }
        // Past 40 bits: a table entry.
        views.push(placed_test_view(false, 0x7c51_0100, 1 << 41));
        for (k, view) in views.iter().enumerate() {
            let (first, second) = if k % 2 == 0 { (true, false) } else { (false, true) };
            let words = words_for_with(first, view.clone());
            assert_eq!(words_for_with(second, view.clone()), words, "{view:?}");
            assert_eq!(words_for_with(true, view.clone()), words, "{view:?}");
            let [i, generation] = words;
            let exclusive = {
                let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
                match generation >> KIND_SHIFT {
                    0 => views.list.get(i as usize).filter(|(_, g)| *g == generation).map(|(v, _)| v.clone()),
                    CONSTANT => Some(constant_of(i, generation)),
                    kind => views.placed_of(kind, i, generation),
                }
            };
            assert_eq!(exclusive.as_ref(), Some(view), "{view:?}");
            assert_eq!(read_view_shared(i, generation, View::clone), exclusive, "{view:?}");
        }
        forget(resource);
        let [i, generation] = words_for_with(true, View::Shader(resource, None));
        forget(resource);
        assert!(read_view_shared(i, generation, |_| panic!("read a released resource")).is_none());
    }

    /// A placed record is read while another thread holds the views lock
    /// exclusive: the shared path takes no lock for it.
    #[test]
    fn shared_placed_reads_take_no_lock() {
        let view = placed_test_view(false, 0x7c53_0000, 0x41_0000_0000);
        // The record itself, whatever `VICTORY_VIEW_INLINE` says.
        let View::Placed(unordered, resource, desc) = &view else { unreachable!() };
        let [i, generation] = placed_words(true, *unordered, resource, desc).expect("a placed record");
        assert_ne!(generation >> KIND_SHIFT, 0, "named whole in its record");
        let held = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let (sent, got) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || sent.send(read_view_shared(i, generation, View::clone)).unwrap());
        let read = got.recv_timeout(std::time::Duration::from_secs(20));
        drop(held);
        reader.join().unwrap();
        assert_eq!(read.expect("the placed read waited for the views lock"), Some(view));
    }

    /// A constant record is decoded from its words while another thread
    /// holds the views lock exclusive: neither path waits for a writer.
    #[test]
    fn constant_reads_take_no_lock() {
        let view = View::Constant(0x7_7c53_0000, 256);
        let [i, generation] = constant_words(0x7_7c53_0000, 256).expect("a constant record");
        assert_eq!(generation >> KIND_SHIFT, CONSTANT);
        let held = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let (sent, got) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            sent.send((view_at(i, generation), read_view_shared(i, generation, View::clone))).unwrap()
        });
        let read = got.recv_timeout(std::time::Duration::from_secs(20));
        drop(held);
        reader.join().unwrap();
        let (at, shared) = read.expect("the constant read waited for the views lock");
        assert_eq!(at.as_ref(), Some(&view));
        assert_eq!(shared, Some(view));
    }

    /// Two threads read table records at the same time: inside `read`,
    /// each sees the other inside its own. Under the exclusive lock they
    /// never could. (A title thread queued for the lock exclusive between
    /// them holds the second back; a round where that happened is retried.)
    #[test]
    fn shared_table_reads_overlap() {
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let [i, generation] = words_for_with(true, View::Sampler([0x7c54; 13]));
        assert_eq!(generation >> KIND_SHIFT, 0);
        let overlapped = (0..50).any(|_| {
            let ((to_b, from_a), (to_a, from_b)) = (channel(), channel());
            let b = std::thread::spawn(move || {
                read_view_shared(i, generation, |_| {
                    let _ = to_a.send(());
                    from_a.recv_timeout(Duration::from_millis(500)).is_ok()
                })
            });
            let a = read_view_shared(i, generation, |_| {
                let met = from_b.recv_timeout(Duration::from_millis(500)).is_ok();
                let _ = to_b.send(());
                met
            });
            let b = b.join().unwrap();
            a == Some(true) && b == Some(true)
        });
        assert!(overlapped, "shared table reads never ran at once");
    }

    /// As [`a_slot_record_reads_its_resource_only_while_the_release_waits`],
    /// through the shared path: `forget` waits for a shared reader.
    #[test]
    fn a_release_waits_for_shared_table_reads() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};
        for k in 0..200usize {
            let resource = 0x7c55_0000 + k * 0x100;
            let [i, generation] = words_for_with(true, View::Shader(resource, None));
            let freed = Arc::new(AtomicBool::new(false));
            let start = Arc::new(Barrier::new(3));
            let title = {
                let (freed, start) = (Arc::clone(&freed), Arc::clone(&start));
                std::thread::spawn(move || {
                    start.wait();
                    forget(resource);
                    freed.store(true, Ordering::Release);
                })
            };
            let other = {
                let (freed, start) = (Arc::clone(&freed), Arc::clone(&start));
                std::thread::spawn(move || {
                    start.wait();
                    read_view_shared(i, generation, |view| {
                        assert!(!freed.load(Ordering::Acquire), "read a released resource (round {k})");
                        view.resources()[0]
                    })
                })
            };
            start.wait();
            let read = read_view_shared(i, generation, |view| {
                assert!(!freed.load(Ordering::Acquire), "read a released resource (round {k})");
                view.resources()[0]
            });
            title.join().unwrap();
            for named in [read, other.join().unwrap()].into_iter().flatten() {
                assert_eq!(named, resource);
            }
            assert!(read_view_shared(i, generation, |_| panic!("read a released resource")).is_none());
        }
    }

    /// Title threads add placed shapes and table entries (shared and
    /// exclusive, the same views from several threads at once) and release
    /// resources while readers read every record made so far through the
    /// shared path: one set of words per view, placed records always read
    /// back whole, and a released resource's view never read after its
    /// release.
    #[test]
    fn shared_views_hold_under_concurrent_title_writes_and_releases() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};
        type Made = (([u32; 2], View), Option<Arc<AtomicBool>>);
        let made: Arc<Mutex<Vec<Made>>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        // Readers that have read something: `stop` waits for all four, so
        // no reader is stopped before its first pass.
        let first_pass = Arc::new(AtomicUsize::new(0));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let (made, stop, first_pass) = (Arc::clone(&made), Arc::clone(&stop), Arc::clone(&first_pass));
                std::thread::spawn(move || {
                    let mut reads = 0u64;
                    let mut counted = false;
                    loop {
                        if !counted && reads > 0 {
                            first_pass.fetch_add(1, Ordering::Release);
                            counted = true;
                        }
                        if counted && stop.load(Ordering::Acquire) {
                            break;
                        }
                        let now: Vec<Made> = made.lock().unwrap().clone();
                        for (([i, generation], view), freed) in now {
                            let read = read_view_shared(i, generation, |read| {
                                if let Some(freed) = &freed {
                                    assert!(!freed.load(Ordering::Acquire), "read a released resource");
                                }
                                read.clone()
                            });
                            match &freed {
                                None => assert_eq!(read.as_ref(), Some(&view)),
                                Some(_) => assert!(read.is_none() || read.as_ref() == Some(&view)),
                            }
                            reads += 1;
                        }
                    }
                    reads
                })
            })
            .collect();
        let titles: Vec<_> = (0..4u32)
            .map(|t| {
                let made = Arc::clone(&made);
                std::thread::spawn(move || {
                    let mut common = Vec::new();
                    for k in 0..300u32 {
                        let shared = (k + t) % 2 == 0;
                        // Shared by every title thread: the same words from each.
                        let sampler = View::Sampler([0x7c56_0000 | (k % 40); 13]);
                        let placed = placed_test_view(k % 2 == 0, 0x7c57_0000 | (k % 40), 0x42_0000_0000 + u64::from(k) * 16);
                        common.push((sampler.clone(), words_for_with(shared, sampler)));
                        common.push((placed.clone(), words_for_with(shared, placed)));
                        // This thread's own: a new shape, and a resource it releases.
                        let own = placed_test_view(false, 0x7c58_0000 | (t << 12) | k, 0x43_0000_0000);
                        let own_words = words_for_with(shared, own.clone());
                        let resource = 0x7c59_0000_0000 + ((t as usize) << 20) + (k as usize) * 0x100;
                        let shader = View::Shader(resource, None);
                        let shader_words = words_for_with(!shared, shader.clone());
                        let freed = Arc::new(AtomicBool::new(false));
                        {
                            let mut made = made.lock().unwrap();
                            made.push(((own_words, own), None));
                            made.push(((shader_words, shader), Some(Arc::clone(&freed))));
                        }
                        if k % 3 != 0 {
                            forget(resource);
                            freed.store(true, Ordering::Release);
                        }
                    }
                    common
                })
            })
            .collect();
        let mut words: std::collections::BTreeMap<View, [u32; 2]> = std::collections::BTreeMap::new();
        for title in titles {
            for (view, w) in title.join().unwrap() {
                assert_eq!(*words.entry(view.clone()).or_insert(w), w, "{view:?} got two records");
            }
        }
        // (A reader that failed has finished: its join reports it.)
        while first_pass.load(Ordering::Acquire) < 4 && !readers.iter().any(|r| r.is_finished()) {
            std::thread::yield_now();
        }
        stop.store(true, Ordering::Release);
        for reader in readers {
            assert!(reader.join().unwrap() > 0);
        }
        for (view, [i, generation]) in words {
            assert_eq!(read_view_shared(i, generation, View::clone), Some(view));
        }
    }

    #[test]
    fn scoped_stamps_ignore_unrelated_bucket_and_range_changes() {
        use crate::backend::metal_retire::{texture_bucket, texture_changed, texture_epoch};
        let resource = 0x7761_2000;
        let other = resource + 0x100;
        let bucket = texture_bucket(resource);
        assert_ne!(bucket, texture_bucket(other));
        let key = words_for(View::Shader(resource, None));
        let stamp = SlotStamp::default();
        stamp.publish_scoped(key, 1, None, SlotScope::Texture(bucket, texture_epoch(bucket)));
        texture_changed(other);
        assert!(stamp.holds_scoped(key, || 77));
        texture_changed(resource);
        assert!(!stamp.holds_scoped(key, || 77));

        let va = 0x7_5000_0000;
        let len = 64 << 10;
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let generation = SlotMemory::for_range(va, len);
        stamp.invalidate();
        stamp.publish_scoped(key, 1, None, SlotScope::Range(va, len, generation));
        WRAPPER_GENS.note_range((va + (8 << 20)) as usize, len as usize);
        assert!(stamp.holds_scoped(key, || 77));
        WRAPPER_GENS.note_range(va as usize, len as usize);
        assert!(!stamp.holds_scoped(key, || 77));
        stamp.invalidate();
        stamp.publish_scoped(key, 1, None, SlotScope::Range(va, len, SlotMemory::for_range(va, len)));
        crate::backend::title_memory::provenance_changed((va + (16 << 20)) as usize, len as usize);
        assert!(stamp.holds_scoped(key, || 77));
        crate::backend::title_memory::provenance_changed(va as usize, len as usize);
        assert!(!stamp.holds_scoped(key, || 77));
    }

    #[test]
    fn title_rewrites_preserve_a_live_matching_slot_only() {
        let resource = 0x779b_0000;
        let key = words_for(View::Shader(resource, None));
        let replaced = words_for(View::Shader(resource, Some([0; 10])));
        let stamp = SlotStamp::default();
        let bucket = crate::backend::metal_retire::texture_bucket(resource);
        let scope = || SlotScope::Texture(bucket, crate::backend::metal_retire::texture_epoch(bucket));

        stamp.publish_scoped(key, 1, None, scope());
        stamp.note_title_write(Some(key));
        assert!(stamp.holds_scoped(key, || 1));
        stamp.note_title_write(Some(replaced));
        assert!(!stamp.holds_scoped(key, || 1));
        assert!(!stamp.holds_scoped(replaced, || 1));

        stamp.publish_scoped(key, 1, None, scope());
        stamp.note_title_write(None);
        assert!(!stamp.holds_scoped(key, || 1));

        stamp.publish_scoped(key, 1, None, scope());
        crate::backend::metal_retire::texture_changed(resource);
        stamp.note_title_write(Some(key));
        assert!(!stamp.holds_scoped(key, || 1));

        stamp.publish_scoped(key, 1, None, scope());
        forget(resource);
        stamp.note_title_write(Some(key));
        assert!(!stamp.holds_scoped(key, || 1));
    }

    #[test]
    fn title_rewrite_keeps_buffer_stamp_subject_to_remap_and_eviction() {
        let va = 0x7_6000_0000;
        let len = 64 << 10;
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        let scope = || SlotScope::Range(va, len, SlotMemory::for_range(va, len));

        stamp.publish_scoped(key, 1, None, scope());
        stamp.note_title_write(Some(key));
        assert!(stamp.holds_scoped(key, || 1));
        crate::backend::title_memory::provenance_changed(va as usize, len as usize);
        stamp.note_title_write(Some(key));
        assert!(!stamp.holds_scoped(key, || 1));

        stamp.publish_scoped(key, 1, None, scope());
        WRAPPER_GENS.note_range(va as usize, len as usize);
        stamp.note_title_write(Some(key));
        assert!(!stamp.holds_scoped(key, || 1));
    }

    #[test]
    fn a_pool_stamp_follows_its_record_and_remaps_only() {
        let va = 0x7_7000_0000;
        let len = 64 << 10;
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        let scope = || SlotScope::Pool(va, len, SlotMemory::for_pool_range(va, len));

        // A byte copy into the range, a wrapper change there and every
        // global epoch leave it.
        stamp.publish_scoped(key, 1, None, scope());
        slot_memory_changed_range(va, len, crate::backend::metal_refresh_ahead::BumpSource::Copy);
        slot_memory_changed();
        assert!(stamp.holds_scoped(key, || 77));
        assert!(stamp.holds_scoped(key, || 78));
        // A remap elsewhere leaves it; one of its range does not.
        title_remapped_range(va + (16 << 20), len);
        assert!(stamp.holds_scoped(key, || 77));
        title_remapped_range(va + 4096, 1);
        assert!(!stamp.holds_scoped(key, || 77));
        // Nor does a change of the registry there.
        stamp.publish_scoped(key, 1, None, scope());
        crate::backend::title_memory::provenance_changed(va as usize, len as usize);
        assert!(!stamp.holds_scoped(key, || 77));
        // Nor a rewrite of its record, nor an invalidation (retirement).
        stamp.publish_scoped(key, 1, None, scope());
        stamp.note_title_write(Some(words_for(View::Constant(va + 256, len as u32))));
        assert!(!stamp.holds_scoped(key, || 77));
        stamp.publish_scoped(key, 1, None, scope());
        stamp.invalidate();
        assert!(!stamp.holds_scoped(key, || 77));
    }

    #[test]
    fn a_pool_slot_written_ahead_holds_at_submission_until_its_range_moves() {
        let va = 0x7_7b00_0000;
        let len = 64 << 10;
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        let scope = || SlotScope::Pool(va, len, SlotMemory::for_pool_range(va, len));
        // The helper (VICTORY_METAL_REFRESH_AHEAD=pool) publishes, then marks.
        stamp.publish_scoped(key, 1, None, scope());
        stamp.mark_ahead();
        // The boundary finds it holding whatever the heap epoch is now, once marked.
        assert!(stamp.is_pool());
        assert!(stamp.holds_scoped(key, || 91));
        assert!(stamp.take_ahead());
        assert!(!stamp.take_ahead());
        // A remap of its range after the helper wrote it: the boundary sees
        // the mark, the stamp no longer holds, and the slot is written again.
        stamp.publish_scoped(key, 1, None, scope());
        stamp.mark_ahead();
        title_remapped_range(va + 8192, 1);
        assert!(!stamp.holds_scoped(key, || 91));
        assert!(stamp.take_ahead());
        // So does a new record in the slot.
        stamp.publish_scoped(key, 1, None, scope());
        stamp.mark_ahead();
        assert!(!stamp.holds_scoped(words_for(View::Constant(va + 256, len as u32)), || 91));
    }

    #[test]
    fn a_pool_stamp_names_its_own_miss_and_keeps_its_owner_until_republished() {
        use crate::backend::metal_refresh_ahead::StampMiss;
        let va = 0x7_7e00_0000;
        let len = 64 << 10;
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        let pool = || SlotScope::Pool(va, len, SlotMemory::for_pool_range(va, len));
        let range = || SlotScope::Range(va, len, SlotMemory::for_range(va, len));
        assert!(!stamp.is_pool());

        stamp.publish_scoped(key, 1, None, pool());
        assert!(stamp.is_pool());
        // Copies and wrapper changes leave it; the miss reason of a held stamp is a race.
        slot_memory_changed_range(va, len, crate::backend::metal_refresh_ahead::BumpSource::Copy);
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::Raced);
        // A remap of its range: its own reason, not a texture bucket (whose
        // index the pool scope's word is not).
        title_remapped_range(va, 4096);
        assert!(!stamp.holds_scoped(key, || 1));
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::PoolRemap);
        stamp.publish_scoped(key, 1, None, pool());
        crate::backend::title_memory::provenance_changed(va as usize, len as usize);
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::Title);

        // Stale or invalidated, it stays the pure pass's slot ...
        stamp.invalidate();
        assert!(stamp.is_pool());
        // ... until a boundary publishes it in another scope.
        stamp.publish_scoped(key, 1, None, range());
        assert!(!stamp.is_pool());
        stamp.publish_scoped(key, 1, None, pool());
        stamp.publish(key, 1, Some(SlotMemory::now()));
        assert!(!stamp.is_pool());
    }

    /// Whether `check` comes true within 2 s, retried with short sleeps:
    /// parallel tests may move the process-wide counts or hold a mapping
    /// change (up to 100 ms, `watch` tests) in between.
    fn eventually(mut check: impl FnMut() -> bool) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            if check() {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The mapping gate a test holds over its range (Windows; nothing
    /// elsewhere). [`Gate::eventually`] lets it go between tries, so a
    /// parallel `watch` test's mapping change waiting on it is not held
    /// off for the whole retry window.
    struct Gate {
        #[cfg(windows)]
        range: (usize, usize),
        #[cfg(windows)]
        held: Option<crate::watch::Reading>,
    }

    impl Gate {
        fn over(va: usize, len: usize) -> Self {
            #[cfg(windows)]
            {
                Gate { range: (va, len), held: Some(crate::watch::title_memory_reading_range(va, len)) }
            }
            #[cfg(not(windows))]
            {
                let _ = (va, len);
                Gate {}
            }
        }

        /// [`eventually`] with the gate held for each try (and after the
        /// one that passes) and let go between them.
        fn eventually(&mut self, mut check: impl FnMut() -> bool) -> bool {
            eventually(|| {
                #[cfg(windows)]
                if self.held.is_none() {
                    self.held = Some(crate::watch::title_memory_reading_range(self.range.0, self.range.1));
                }
                let passed = check();
                #[cfg(windows)]
                if !passed {
                    self.held = None;
                }
                passed
            })
        }
    }

    /// Whether `stamp` keeps the token of now for its revision.
    fn keeps_token_now(stamp: &SlotStamp) -> bool {
        stamp.fast_revision.load(Ordering::Acquire) == stamp.revision.load(Ordering::Acquire)
            && stamp.fast_token.load(Ordering::Acquire) == pool_fast_token()
    }

    #[test]
    fn pure_slot_fast_gen_is_off_unless_asked() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2"), Some("shadow")] {
            assert!(!pure_slot_fast_gen_for(off), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "true", " True "] {
            assert!(pure_slot_fast_gen_for(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn a_kept_pool_token_answers_as_the_full_check() {
        let va = 0x7_8a00_0000;
        let len = 64 << 10;
        let mut gate = Gate::over(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        let scope = || SlotScope::Pool(va, len, SlotMemory::for_pool_range(va, len));
        // On (kept token or full check) and off (full check only) agree.
        let holds = |key| {
            let fast = stamp.holds_scoped_with(key, || 77, true);
            assert_eq!(fast, stamp.holds_scoped_with(key, || 77, false), "on and off disagree");
            fast
        };
        // A full check that passes keeps its token: the next check answers by it
        // (unless another test moved a count in between: then once more).
        stamp.publish_scoped(key, 1, None, scope());
        assert!(gate.eventually(|| holds(key) && keeps_token_now(&stamp)));
        // Copies, wrapper changes and the global epochs leave the stamp and the token.
        slot_memory_changed_range(va, len, crate::backend::metal_refresh_ahead::BumpSource::Copy);
        slot_memory_changed();
        assert!(holds(key));
        // A remap elsewhere moves the token: the full check runs, holds, keeps the new one.
        title_remapped_range(va + (64 << 20), len);
        assert!(!keeps_token_now(&stamp));
        assert!(gate.eventually(|| holds(key) && keeps_token_now(&stamp)));
        // A remap of its range does not hold.
        title_remapped_range(va + 4096, 1);
        assert!(!holds(key));
        // Nor a change of the registry there.
        stamp.publish_scoped(key, 1, None, scope());
        assert!(holds(key));
        crate::backend::title_memory::provenance_changed(va as usize, len as usize);
        assert!(!holds(key));
        // Nor (Windows) a change of the mappings there.
        #[cfg(windows)]
        {
            stamp.publish_scoped(key, 1, None, scope());
            assert!(holds(key));
            crate::watch::note_memory_changed_range(va as usize, len as usize);
            assert!(!holds(key));
        }
        // Nor a rewrite of its record, an invalidation (retirement), or another key.
        stamp.publish_scoped(key, 1, None, scope());
        assert!(holds(key));
        stamp.note_title_write(Some(words_for(View::Constant(va + 256, len as u32))));
        assert!(!holds(key));
        stamp.publish_scoped(key, 1, None, scope());
        assert!(holds(key));
        stamp.invalidate();
        assert!(!holds(key));
        stamp.publish_scoped(key, 1, None, scope());
        assert!(holds(key));
        assert!(!holds(words_for(View::Constant(va + 256, len as u32))));
        // A range stamp is not answered by token.
        stamp.publish_scoped(key, 1, None, SlotScope::Range(va, len, SlotMemory::for_range(va, len)));
        assert!(holds(key));
        assert_ne!(stamp.fast_revision.load(Ordering::Relaxed), stamp.revision.load(Ordering::Relaxed));
    }

    #[test]
    fn a_kept_pool_token_skips_the_range_only_while_no_count_moved() {
        let va = 0x7_8c00_0000;
        let len = 64 << 10;
        let far = va + (64 << 20);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        // Published with memory the range does not have: the full check refuses
        // and keeps no token.
        stamp.publish_scoped(key, 1, None, SlotScope::Pool(va, len, SlotMemory { title: 1, wrappers: 1 }));
        assert!(!stamp.holds_scoped_with(key, || 1, false));
        assert!(!stamp.holds_scoped_with(key, || 1, true));
        assert_eq!(stamp.fast_token.load(Ordering::Relaxed), 0);
        // A token kept for this revision answers without reading the range
        // (what shows the range is not read), on only.
        let keep_now = || {
            stamp.fast_revision.store(stamp.revision.load(Ordering::Acquire), Ordering::Release);
            stamp.fast_token.store(pool_fast_token(), Ordering::Release);
        };
        assert!(eventually(|| { keep_now(); stamp.holds_scoped_with(key, || 1, true) }));
        assert!(!stamp.holds_scoped_with(key, || 1, false));
        // Any count moving ends it: the full check runs again (and refuses).
        keep_now();
        title_remapped_range(far, 1);
        assert!(!stamp.holds_scoped_with(key, || 1, true));
        keep_now();
        crate::backend::title_memory::provenance_changed(far as usize, 1);
        assert!(!stamp.holds_scoped_with(key, || 1, true));
        #[cfg(windows)]
        {
            keep_now();
            crate::watch::note_memory_changed_range(far as usize, 1);
            assert!(!stamp.holds_scoped_with(key, || 1, true));
        }
        // So does a token kept at another revision, a republication, an
        // invalidation or another key.
        keep_now();
        stamp.fast_revision.fetch_sub(1, Ordering::Release);
        assert!(!stamp.holds_scoped_with(key, || 1, true));
        keep_now();
        stamp.publish_scoped(key, 1, None, SlotScope::Pool(va, len, SlotMemory { title: 1, wrappers: 1 }));
        assert!(!stamp.holds_scoped_with(key, || 1, true));
        keep_now();
        stamp.invalidate();
        assert!(!stamp.holds_scoped_with(key, || 1, true));
        stamp.publish_scoped(key, 1, None, SlotScope::Pool(va, len, SlotMemory { title: 1, wrappers: 1 }));
        keep_now();
        assert!(!stamp.holds_scoped_with(words_for(View::Constant(va + 256, len as u32)), || 1, true));
    }

    /// An epoch note paused after its buckets moved and before it is
    /// counted: the full check sees the moved bucket and refuses, so the
    /// kept token must not answer either.
    #[test]
    fn a_kept_pool_token_does_not_answer_while_an_epoch_note_is_under_way() {
        let va = 0x7_9200_0000;
        let len = 64 << 10;
        let mut gate = Gate::over(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let stamp = SlotStamp::default();
        let publish = || stamp.publish_scoped(key, 1, None, SlotScope::Pool(va, len, SlotMemory::for_pool_range(va, len)));
        let refuses = || !stamp.holds_scoped_with(key, || 77, true) && !stamp.holds_scoped_with(key, || 77, false);
        // A remap of its range, paused before its count.
        publish();
        assert!(gate.eventually(|| stamp.holds_scoped_with(key, || 77, true) && keeps_token_now(&stamp)));
        let paused = REMAP_GENS.note_range_paused(va as usize, len as usize);
        assert_eq!(pool_fast_token(), 0);
        assert!(refuses());
        drop(paused);
        assert!(refuses());
        // (Windows) a change of the mappings there, paused the same way.
        #[cfg(windows)]
        {
            publish();
            assert!(gate.eventually(|| stamp.holds_scoped_with(key, || 77, true) && keeps_token_now(&stamp)));
            let paused = crate::remap_epoch::EPOCHS.note_range_paused(va as usize, len as usize);
            assert_eq!(pool_fast_token(), 0);
            assert!(refuses());
            drop(paused);
            assert!(refuses());
        }
    }

    #[cfg(windows)]
    #[test]
    fn no_pool_token_while_a_mapping_changes() {
        let at = 0x7_8e00_0000usize;
        let remap = crate::watch::title_memory_remapping_range(at, 4096);
        assert_eq!(pool_fast_token(), 0);
        drop(remap);
    }

    #[test]
    fn a_kept_pool_publication_stands_as_a_new_one() {
        let va = 0x7_9000_0000;
        let len = 64 << 10;
        let key = words_for(View::Constant(va, len as u32));
        let other = words_for(View::Constant(va + 256, len as u32));
        let memory = SlotMemory::for_pool_range(va, len);
        let pool = || SlotScope::Pool(va, len, memory);
        let fields = |s: &SlotStamp| (
            s.key.load(Ordering::Relaxed), s.epoch.load(Ordering::Relaxed), s.buffer.load(Ordering::Relaxed),
            s.title.load(Ordering::Relaxed), s.wrappers.load(Ordering::Relaxed), s.scope.load(Ordering::Relaxed),
            s.range_start.load(Ordering::Relaxed), s.range_len.load(Ordering::Relaxed), s.ahead.load(Ordering::Relaxed),
        );
        let stamps: [SlotStamp; 4] = Default::default();
        let [base, kept, base_shadow, kept_shadow] = &stamps;
        for stamp in &stamps {
            stamp.publish_scoped(key, 1, None, pool());
            stamp.mark_ahead();
        }
        // What the fast rewrite and its publication do to both stamps ...
        for stamp in [base, base_shadow] {
            stamp.invalidate();
            stamp.publish_scoped(key, 1, None, pool());
        }
        // ... a kept publication leaves, but for the revisions.
        assert!(SlotStamp::keep_pool_publications(Some(kept), Some(kept_shadow), key, va, len, memory));
        assert_eq!(fields(base), fields(kept));
        assert_eq!(fields(base_shadow), fields(kept_shadow));
        for fast in [false, true] {
            assert_eq!(base.holds_scoped_with(key, || 1, fast), kept.holds_scoped_with(key, || 1, fast));
        }
        assert!(SlotStamp::keep_pool_publications(Some(kept), None, key, va, len, memory), "no shadow page");
        // No stamp page, another key, range or memory, a stamp withdrawn or in
        // another scope, or a shadow standing for another answer: published again.
        assert!(!SlotStamp::keep_pool_publications(None, None, key, va, len, memory));
        assert!(!SlotStamp::keep_pool_publications(Some(kept), None, other, va, len, memory));
        assert!(!SlotStamp::keep_pool_publications(Some(kept), None, key, va + 256, len, memory));
        assert!(!SlotStamp::keep_pool_publications(Some(kept), None, key, va, len + 256, memory));
        assert!(!SlotStamp::keep_pool_publications(Some(kept), None, key, va, len, SlotMemory { title: memory.title ^ 1, ..memory }));
        assert!(!SlotStamp::keep_pool_publications(Some(kept), None, key, va, len, SlotMemory { wrappers: memory.wrappers ^ 1, ..memory }));
        let range = SlotStamp::default();
        range.publish_scoped(key, 1, None, SlotScope::Range(va, len, memory));
        assert!(!SlotStamp::keep_pool_publications(Some(&range), None, key, va, len, memory));
        let global = SlotStamp::default();
        global.publish(key, 1, Some(memory));
        assert!(!SlotStamp::keep_pool_publications(Some(&global), None, key, va, len, memory));
        kept_shadow.publish_scoped(other, 1, None, pool());
        kept.mark_ahead();
        assert!(!SlotStamp::keep_pool_publications(Some(kept), Some(kept_shadow), key, va, len, memory));
        assert!(kept.ahead.load(Ordering::Relaxed), "a refused keep clears no mark");
        kept.invalidate();
        assert!(!SlotStamp::keep_pool_publications(Some(kept), None, key, va, len, memory));
    }

    #[test]
    fn miss_reasons_follow_the_stamp_checks_in_order() {
        use crate::backend::metal_refresh_ahead::StampMiss;
        let va = 0x7_7c00_0000;
        let len = 64 << 10;
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let key = words_for(View::Constant(va, len as u32));
        let other = words_for(View::Constant(va + 256, len as u32));
        let stamp = SlotStamp::default();
        let range = || SlotScope::Range(va, len, SlotMemory::for_range(va, len));
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::Unpublished);

        stamp.publish_scoped(key, 1, None, range());
        assert!(stamp.holds_scoped(key, || 1));
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::Raced);
        assert_eq!(stamp.miss_reason(other, || 1), StampMiss::NewKey);
        WRAPPER_GENS.note_range(va as usize, len as usize);
        assert!(!stamp.holds_scoped(key, || 1));
        assert!(matches!(stamp.miss_reason(key, || 1), StampMiss::Range(_)));

        stamp.publish_scoped(key, 1, None, range());
        crate::backend::title_memory::provenance_changed(va as usize, len as usize);
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::Title);

        // The title wrote another record: the old key stays, withdrawn.
        stamp.publish_scoped(key, 1, None, range());
        stamp.note_title_write(Some(other));
        assert_eq!(stamp.miss_reason(key, || 1), StampMiss::Withdrawn);
        assert_eq!(stamp.miss_reason(other, || 1), StampMiss::NewKey);

        stamp.publish(key, 5, Some(SlotMemory::now()));
        assert_eq!(stamp.miss_reason(key, || 6), StampMiss::Epoch);
        slot_memory_changed();
        assert!(matches!(stamp.miss_reason(key, || 5), StampMiss::Global(_)));

        let resource = 0x779c_0000;
        let texture = words_for(View::Shader(resource, None));
        let bucket = crate::backend::metal_retire::texture_bucket(resource);
        stamp.publish_scoped(texture, 1, None, SlotScope::Texture(bucket, crate::backend::metal_retire::texture_epoch(bucket)));
        crate::backend::metal_retire::texture_changed(resource);
        assert_eq!(stamp.miss_reason(texture, || 1), StampMiss::Texture);
        forget(resource);
        assert_eq!(stamp.miss_reason(texture, || 1), StampMiss::Dead);
    }

    #[test]
    fn a_slot_record_reads_its_resource_only_while_the_release_waits() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};
        // The pure pass's `SlotRecord` takes its view's facts (sampled alias
        // address, buffer memory, table entry) here; the title's release
        // runs `forget`, then frees the resource (`freed`). Whichever comes
        // first, the facts are never read of a freed resource, and a view
        // released first yields no facts at all.
        for k in 0..200usize {
            let resource = 0x77b2_0000 + k * 0x100;
            let [i, generation] = words_for(View::Shader(resource, None));
            let freed = Arc::new(AtomicBool::new(false));
            let start = Arc::new(Barrier::new(2));
            let title = {
                let (freed, start) = (Arc::clone(&freed), Arc::clone(&start));
                std::thread::spawn(move || {
                    start.wait();
                    forget(resource);
                    freed.store(true, Ordering::Release);
                })
            };
            start.wait();
            let read = view_with_at(view_const_fast(), i, generation, |view| {
                assert!(!freed.load(Ordering::Acquire), "read a released resource (round {k})");
                view.resources()[0]
            });
            title.join().unwrap();
            if let Some((view, named)) = read {
                assert_eq!((view, named), (View::Shader(resource, None), resource));
            }
            assert!(view_with_at(view_const_fast(), i, generation, |_| panic!("read a released resource")).is_none());
        }
    }

    #[test]
    fn a_view_read_off_the_owner_thread_never_outlives_its_resource() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;
        let resource = 0x77a1_0000;
        let [i, generation] = words_for(View::Shader(resource, None));
        // A live view: `read` runs, and the title's release waits for it.
        let released = std::sync::Arc::new(AtomicBool::new(false));
        let (started, release_started) = mpsc::channel();
        let read = read_view_at(i, generation, |view| {
            let flag = std::sync::Arc::clone(&released);
            let title = std::thread::spawn(move || {
                started.send(()).unwrap();
                forget(resource);
                flag.store(true, Ordering::Release);
            });
            release_started.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!released.load(Ordering::Acquire), "the release ran while the helper read the view");
            (view.resources()[0], title)
        });
        let (named, title) = read.expect("a live view is read");
        assert_eq!(named, resource);
        title.join().unwrap();
        assert!(released.load(Ordering::Acquire));
        // Released after the job was made: `read` never runs.
        assert!(read_view_at(i, generation, |_| panic!("read a released resource")).is_none());
        assert!(view_at(i, generation).is_none());
    }

    #[test]
    fn an_ahead_mark_lasts_until_a_submission_sees_it_or_a_new_publication() {
        let va = 0x7_7d00_0000;
        let key = words_for(View::Constant(va, 256));
        let stamp = SlotStamp::default();
        let range = || SlotScope::Range(va, 256, SlotMemory::for_range(va, 256));
        assert!(!stamp.take_ahead());
        stamp.publish_scoped(key, 1, None, range());
        stamp.mark_ahead();
        assert!(stamp.take_ahead());
        assert!(!stamp.take_ahead());
        stamp.mark_ahead();
        stamp.publish_scoped(key, 1, None, range());
        assert!(!stamp.take_ahead());
        stamp.mark_ahead();
        stamp.publish(key, 1, Some(SlotMemory::now()));
        assert!(!stamp.take_ahead());
    }

    #[test]
    fn slot_stamp_rejects_overwrite_forget_and_epoch_changes() {
        let resource = 0x779a_0000;
        let key = words_for(View::Shader(resource, None));
        let other_key = words_for(View::Shader(resource, Some([0; 10])));
        let epoch = AtomicU64::new(1);
        let stamp = SlotStamp::default();
        let current = || epoch.load(Ordering::Acquire);
        let memory = SlotMemory { title: 7, wrappers: 3 };
        let unused = || -> SlotMemory { panic!("a texture slot does not depend on title memory") };
        assert!(!stamp.holds(key, current(), unused)); // upload pending
        stamp.publish(key, current(), None);
        assert!(stamp.holds(key, current(), unused));
        assert!(!stamp.holds(other_key, current(), unused)); // raw descriptor overwrite
        stamp.invalidate(); // mirrored overwrite or live-entry write
        assert!(!stamp.holds(key, current(), unused));
        stamp.publish(key, current(), None);
        epoch.fetch_add(1, Ordering::Release); // alias refresh
        assert!(!stamp.holds(key, current(), || memory));
        stamp.publish(key, current(), None);
        epoch.fetch_add(1, Ordering::Release); // retirement
        assert!(!stamp.holds(key, current(), || memory));
        stamp.publish(key, current(), None);
        forget(resource);
        assert!(!stamp.holds(key, current(), || memory));
    }

    #[test]
    fn buffer_slot_stamp_holds_until_descriptor_remap_or_wrapper_change() {
        let key = words_for(View::Constant(0x4_0000_0000, 256));
        let other_key = words_for(View::Constant(0x4_0000_1000, 256));
        assert_ne!(key, other_key);
        let epoch = AtomicU64::new(5);
        let current = || epoch.load(Ordering::Acquire);
        let resolved = SlotMemory { title: 40, wrappers: 9 };
        let stamp = SlotStamp::default();
        stamp.publish(key, current(), Some(resolved));
        // Fresh while nothing it was resolved against changed.
        assert!(stamp.holds(key, current(), || resolved));
        assert!(stamp.holds(key, current(), || resolved));
        // The title rewrote the descriptor.
        assert!(!stamp.holds(other_key, current(), || resolved));
        // A title-memory registry change (view insert/unmap, reservation, release).
        assert!(!stamp.holds(key, current(), || SlotMemory { title: 41, ..resolved }));
        // A guest remap, wrapper eviction or title backing retirement.
        assert!(!stamp.holds(key, current(), || SlotMemory { wrappers: 10, ..resolved }));
        // Retirement or an alias refresh.
        epoch.fetch_add(1, Ordering::Release);
        assert!(!stamp.holds(key, current(), || resolved));
        stamp.publish(key, current(), Some(resolved));
        assert!(stamp.holds(key, current(), || resolved));
        stamp.invalidate();
        assert!(!stamp.holds(key, current(), || resolved));
        // Generation zero is a buffer slot's generation, not a texture slot.
        let zero = SlotMemory { title: 0, wrappers: 0 };
        stamp.publish(key, current(), Some(zero));
        assert!(stamp.holds(key, current(), || zero));
        assert!(!stamp.holds(key, current(), || SlotMemory { title: 1, wrappers: 0 }));
        // Republishing a texture entry drops the dependency.
        stamp.publish(key, current(), None);
        assert!(stamp.holds(key, current(), || SlotMemory { title: 1, wrappers: 1 }));
    }

    #[test]
    fn metal_drain_is_skipped_only_when_nothing_is_queued_or_publishing() {
        let pending = MetalPending::default();
        // Nothing written since the heap was made: binders skip the drain.
        assert!(pending.clean());
        pending.note();
        assert!(!pending.clean());
        {
            let _drain = pending.begin_drain();
            assert!(pending.take());
            // Queue taken but not yet published: still not clean.
            assert!(!pending.clean());
            // A second drain finds nothing to take.
            let _other = pending.begin_drain();
            assert!(!pending.take());
            assert!(!pending.clean());
        }
        assert!(pending.clean());
        // A write while a drain publishes keeps the heap dirty after it.
        {
            let _drain = pending.begin_drain();
            assert!(!pending.take());
            pending.note();
        }
        assert!(!pending.clean());
        assert!(pending.take());
        assert!(pending.clean());
    }

    #[test]
    fn slot_memory_moves_on_every_change() {
        let before = SlotMemory::now();
        slot_memory_changed();
        let after = SlotMemory::now();
        assert_ne!(before, after);
        assert!(after.wrappers > before.wrappers);
    }

    #[cfg(windows)]
    pub(crate) fn metal_test_sampler_heap() -> This {
        let desc = HeapDesc { kind: SAMPLERS, count: 3, flags: SHADER_VISIBLE, nodes: 0 };
        let mut ptr = std::ptr::null();
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut ptr), S_OK);
        let heap = heap(ptr);
        let mut words = [0; 13];
        words[0] = 0x15; // linear filter
        words[1..4].fill(3); // clamp
        words[6] = 8; // comparison always
        words[12] = f32::MAX.to_bits();
        create_sampler(std::ptr::null(), &words, heap.handle(0).unwrap());
        words[0] = 0; // point filter
        create_sampler(std::ptr::null(), &words, heap.handle(1).unwrap());
        ptr
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    /// W12-58: a live table record is read with its facts; a constant, a
    /// placed or a released record is no table view to read.
    #[test]
    fn a_table_view_is_tried_for_live_table_records_only() {
        for shared in [false, true] {
            set_views_shared_on_thread(Some(shared));
            let resource = if shared { 0x7d10_0000 } else { 0x7d20_0000 };
            let key @ [i, generation] = words_for(View::Shader(resource, None));
            assert!(record_is_table(key));
            assert_eq!(tried(i, generation), Some(View::Shader(resource, None)));
            let facts = loop {
                if let Ok(read) = try_table_view_with(i, generation, |view| view.resources()[0]) { break read; }
                std::thread::yield_now();
            };
            assert_eq!(facts.map(|(_, named)| named), Some(resource), "facts run on the view read");
            let [ci, cg] = constant_words(0x6_3000_0100, 256).expect("fits");
            assert!(!record_is_table([ci, cg]));
            assert_eq!(try_table_view_with(ci, cg, |_| panic!("a constant record is no table view")), Ok(None));
            assert!(!record_is_table([0x10, PLACED << KIND_SHIFT | 1]));
            assert!(!record_is_table([0x10, PLACED_WIDE << KIND_SHIFT | 1]));
            forget(resource);
            // Refused before the lock is asked for: no wait to retry.
            assert_eq!(try_table_view_with(i, generation, |_| panic!("read a released resource")), Ok(None));
            set_views_shared_on_thread(None);
        }
    }

    /// W12-58: a title thread never waits for the views lock: held
    /// exclusive by another thread, the read is refused (both paths); held
    /// shared, the shared path reads beside it.
    #[test]
    fn a_tried_table_view_never_waits_for_the_views_lock() {
        use std::sync::mpsc;
        let [i, generation] = words_for(View::Shader(0x7d30_0000, None));
        for shared in [false, true] {
            let (locked_tx, locked_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let holder = std::thread::spawn(move || {
                let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
                locked_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                drop(views);
            });
            locked_rx.recv().unwrap();
            set_views_shared_on_thread(Some(shared));
            assert_eq!(try_table_view_with(i, generation, |_| panic!("read under another's lock")), Err(ViewsBusy));
            release_tx.send(()).unwrap();
            holder.join().unwrap();
            assert_eq!(tried(i, generation), Some(View::Shader(0x7d30_0000, None)));
            set_views_shared_on_thread(None);
        }
        // Held shared by another thread: read beside it. A title write of
        // another test queued for the lock exclusive meanwhile holds new
        // shared readers back (writers first) until the holder lets go: such
        // a round is refused, never waited for, and retried.
        let beside = (0..50).find_map(|_| {
            let (locked_tx, locked_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let reader = std::thread::spawn(move || {
                let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
                locked_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                drop(views);
            });
            locked_rx.recv().unwrap();
            set_views_shared_on_thread(Some(true));
            let read = (0..1_000).find_map(|_| {
                let read = try_table_view_with(i, generation, |_| ()).ok();
                if read.is_none() { std::thread::yield_now(); }
                read
            });
            set_views_shared_on_thread(None);
            release_tx.send(()).unwrap();
            reader.join().unwrap();
            read
        });
        assert_eq!(beside.map(|read| read.map(|(view, ())| view)), Some(Some(View::Shader(0x7d30_0000, None))),
            "a shared read never ran beside a shared holder");
    }

    /// [`try_table_view_with`]'s view, asked again while another test's
    /// title write holds the views lock exclusive for a moment. Bounded by
    /// time, not by a count of yields: with every test thread busy a burst
    /// of other tests' writes outlasted 10,000 yields (W12-127 hosttest).
    fn tried(i: u32, generation: u32) -> Option<View> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if let Ok(read) = try_table_view_with(i, generation, |_| ()) {
                return read.map(|(view, ())| view);
            }
            std::thread::yield_now();
        }
        panic!("the views lock stayed held");
    }
}
