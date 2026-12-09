//! Title memory as GPU memory, without copies (DESIGN.md, "Revisions after
//! T3–T5"): a range of the title's address space is wrapped in no-copy
//! buffers, and a table gives the GPU address of every 64 KiB page of it.
//!
//! - Buffers are 2 MiB chunks where the whole chunk is mapped (T4: the
//!   cheapest size per byte), else one buffer per mapped 64 KiB page (xmem
//!   maps physical memory in 64 KiB pages, so a chunk can be partly mapped).
//! - The table has one `u64` per 64 KiB page: the GPU address of the page's
//!   first byte, 0 where nothing is wrapped. Shaders turn a title address
//!   `va` into `table[(va - base) >> 16] + (va & 0xFFFF)`.
//! - Remappable title pages with contiguous physical backing use their
//!   permanent section alias. The directory maps guest pages to those stable
//!   buffers. Fully mapped scatter ranges use guest snapshots, cached in
//!   canonical 2 MiB grid windows covering each indivisible buffer view.
//! - With the pool alias (`crate::pool`, U2), a section alias
//!   on a Metal heap is the heap's buffer, never wrapped ([`PoolAlias`]).
//! Every live buffer (and the table) is in bounded residency sets ([`Chunks::residency`]),
//! which the queues that run title work must have ([`crate::Queue::add_residency_set`]):
//! shaders reach title memory through addresses, not bindings (T4 §3.6).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, atomic::{AtomicU64, Ordering}};

use core::ffi::c_void;

use crate::retire::{Budget, Ceiling, MemoryPolicy};
use crate::hole_cache::{Hole, HoleCache};
use crate::span_ranges::{Pressure, SpanMaps, GRID, lru_eligible, reserve_span, wrap_bounds, wrapped_budget};
pub use crate::span_ranges::{EVICT_MIN_AGE, GuestWraps};
use crate::{Buffer, Device, Error, ResidencySet, Result};

pub const PAGE: u64 = 64 << 10;

/// Sole pins ([`Chunks::add_sole`]): reservation bounds and wrapper.
static SOLE: std::sync::RwLock<Vec<(u64, u64, Buffer)>> = std::sync::RwLock::new(Vec::new());
static SOLE_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub const CHUNK: u64 = GRID;

pub const TITLE_FLOOR: u64 = 1 << 32;
const ALIAS_WINDOW: u64 = 16 << 20;

/// The provenance and permitted wrapping extent of a requested guest range.
/// Alias bounds describe the permanent section view, not the guest view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleRange {
    Direct { start: u64, end: u64 },
    Alias { address: u64, start: u64, end: u64 },
    Guest { start: u64, end: u64 },
    Host,
    Remappable,
}

/// The device's total ceiling, no non-wrapped limit until
/// [`Chunks::configure_admission`].
fn default_ceiling(device: &Device) -> Ceiling {
    let total = Budget::total_limit_bytes(device.recommended_max_working_set_size());
    let wrapped = wrapped_budget(std::env::var("VICTORY_METAL_WRAPPED_BUDGET_MIB").ok().as_deref(), MemoryPolicy::current());
    Ceiling::new(total, total, wrapped)
}

fn default_range(va: u64, _len: u64) -> TitleRange {
    if va < TITLE_FLOOR {
        TitleRange::Host
    } else {
        TitleRange::Direct { start: TITLE_FLOOR, end: u64::MAX }
    }
}

/// Admission denials are valid only for the current submission and budget.
#[derive(Default)]
struct RefusedRanges {
    serial: u64,
    epoch: u64,
    ranges: HashSet<(u64, u64, u64, u64, bool)>,
}

impl RefusedRanges {
    fn contains(&mut self, serial: u64, range: (u64, u64, u64, u64, bool)) -> bool {
        if serial != self.serial {
            self.clear();
            self.serial = serial;
        }
        self.ranges.contains(&range)
    }

    fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.ranges.clear();
    }
}

pub struct Chunks {
    device: Device,
    resolve: fn(u64, u64) -> TitleRange,
    /// The first title address covered, chunk aligned, and the size.
    pub base: u64,
    pub size: u64,
    /// Buffers over ranges that cross chunk (or page buffer) boundaries,
    /// by (start, end): a view must be contiguous in GPU addresses, and
    /// neighbouring chunk buffers are not ([`Chunks::window`]).
    spans: SpanMaps<Buffer>,
    resident_spans: HashMap<u64, (u64, u64)>,
    live_span_bytes: u64,
    wrapped_snapshot: Arc<AtomicU64>,
    charged_snapshot: Arc<AtomicU64>,
    pressure_hint: Arc<AtomicU64>,
    /// Protect direct backing from release during the unlocked VM query
    /// and allocation, before it is visible in resident_spans.
    pending_wraps: HashMap<u64, (u64, u64)>,
    next_wrap: u64,
    wraps_changed: Arc<Condvar>,
    allocation_gate: Arc<Mutex<()>>,
    /// The VRAM ceiling wrappers share with every other allocation.
    ceiling: Ceiling,
    serial: fn() -> u64,
    /// LRU pressure from usage and refused admissions.
    pressure: Pressure,
    refused_ranges: RefusedRanges,
    /// Device allocation sample and the wrapped bytes charged at that sample.
    allocation_sample: (u64, u64),
    /// Ranges [`Chunks::mapped`] refused, while `hole_generation` (with the
    /// submission serial) stays; no caching without it.
    holes: HoleCache,
    hole_generation: Option<fn() -> [u64; 2]>,
    /// One u64 per page, in memory of our own that the GPU reads through
    /// `table_buffer` (no copy: written in place). Null in sparse mode.
    table: *mut u64,
    pages: usize,
    table_buffer: Option<Buffer>,
    /// Sparse mode ([`Chunks::sparse`]): page → GPU address, CPU side only.
    sparse: Option<std::collections::HashMap<u64, u64>>,
    residency: ResidencySet,
    /// Counters for stable wrappers and refused guest ranges.
    pub stats: Stats,
}

struct PendingWrap<'a> {
    chunks: &'a Mutex<Chunks>,
    id: u64,
    reserved: u64,
    wrapped: u64,
}

impl Drop for PendingWrap<'_> {
    fn drop(&mut self) {
        let mut state = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        state.stats.span_bytes_reserved -= self.reserved;
        state.wrapped_snapshot.fetch_sub(self.wrapped, Ordering::AcqRel);
        state.publish_charge();
        state.pending_wraps.remove(&self.id);
        state.wraps_changed.notify_all();
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub spans: u64,
    pub span_bytes: u64,
    pub span_bytes_reserved: u64,
    pub refused: u64,
    pub refused_host: u64,
    pub va_fallback: u64,
    /// Guest wrappers created, their bytes (to tell a long run from many)
    /// and the largest.
    pub guest: GuestWraps,
    /// Wrappers invalidated by a remap, to be rebuilt lazily if used again.
    pub guest_rewraps: u64,
    pub guest_hole_fallback: u64,
    /// Span misses refused from a known hole, without a `VirtualQuery`.
    pub hole_cache_hits: u64,
    /// Wrappers refused for lack of budget, of any provenance.
    pub refused_budget: u64,
    /// Of those, refused by the host's envelope on pinned memory or the
    /// slow commit breaker ([`crate::host::pin_budget`]).
    pub refused_pinned: u64,
    pub wrapped_evictions: u64,
    /// U2: alias ranges answered by a pool buffer, and fallbacks by reason.
    pub pool_alias: crate::pool::AliasCounts,
}

/// What an alias range is with U2 on ([`pool_alias`]).
enum PoolAlias {
    /// The section's heap buffer and the offset in it.
    Buffer(Buffer, u64),
    /// Nothing: the section is retiring.
    Refused,
    /// Not the pool's: wrapped as without the switch.
    Wrap,
}

/// Asks the pool about alias range `[address, address+len)` when U2 is on,
/// counted; [`PoolAlias::Wrap`] without asking when it is off. A pool
/// buffer needs no span, budget, residency or eviction: it is resident in
/// the pool's own set and leaves with its section ([`Chunks::evict`]).
fn pool_alias(stats: &mut Stats, address: u64, len: u64) -> PoolAlias {
    if !crate::pool::alias_active() {
        return PoolAlias::Wrap;
    }
    let answer = crate::pool::buffer_for(address, len);
    stats.pool_alias.note(&answer);
    match answer {
        Ok((buffer, offset)) => PoolAlias::Buffer(buffer, offset),
        Err(why) if why.wraps() => PoolAlias::Wrap,
        Err(_) => PoolAlias::Refused,
    }
}

/// Resolve and count refusals before any cache lookup, mapping query, or
/// residency operation. The caller only sees a wrapping address on success.
fn wrapping_range(range: TitleRange, va: u64, len: u64, stats: &mut Stats) -> Option<(u64, u64, u64, bool)> {
    match range {
        TitleRange::Direct { start, end } | TitleRange::Guest { start, end } => Some((va, start, end, false)),
        TitleRange::Alias { address, start, end } => Some((address, start, end, true)),
        TitleRange::Host => {
            stats.refused_host += 1;
            None
        }
        TitleRange::Remappable => {
            stats.va_fallback += 1;
            if stats.va_fallback.is_power_of_two() {
                tracing::warn!(va, len, count = stats.va_fallback, "Metal: non-contiguous title memory left unbound until a remap");
            }
            None
        }
    }
}

/// `VirtualQuery`, counted with its time on the calling thread
/// ([`take_thread_vm_queries`]).
///
/// # Safety
/// As `VirtualQuery`: `out` is a valid `MEMORY_BASIC_INFORMATION`.
unsafe fn virtual_query(at: u64, out: &mut windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION) -> usize {
    let start = std::time::Instant::now();
    // SAFETY: as the caller promises.
    let read = unsafe { victory_core::host_pages::virtual_query(at as *const c_void, out, size_of_val(out)) };
    let ns = start.elapsed().as_nanos() as u64;
    VM_QUERIES.with(|queries| {
        let (calls, total) = queries.get();
        queries.set((calls + 1, total + ns));
    });
    read
}

thread_local! {
    static VM_QUERIES: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// `VirtualQuery` calls made by this module on this thread, and their
/// nanoseconds, since the last take.
pub fn take_thread_vm_queries() -> (u64, u64) {
    VM_QUERIES.with(|queries| queries.replace((0, 0)))
}

/// The first region of `[at, at+len)` that is not committed memory one
/// could wrap, as `VirtualQuery` reports it; none if all of it is.
fn first_hole(at: u64, len: u64, guest: bool) -> Option<Hole> {
    let hole = query_first_hole(at, len, guest);
    if let Some(hole) = hole
        && victory_core::host_pages::overlaps(hole.start as usize, hole.end.saturating_sub(hole.start) as usize)
    {
        victory_core::host_pages::count(victory_core::host_pages::Event::WrapRefusedHole, 1);
    }
    hole
}

fn query_first_hole(at: u64, len: u64, guest: bool) -> Option<Hole> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE};
    let mut va = at;
    while va < at + len {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { virtual_query(va, &mut m) } == 0 {
            return Some(Hole { start: va, end: va + 1, guest_only: false });
        }
        let region = (m.BaseAddress as u64, (m.BaseAddress as u64).saturating_add(m.RegionSize as u64));
        if m.State != MEM_COMMIT || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || m.Protect == 0 {
            return Some(Hole { start: region.0, end: region.1, guest_only: false });
        }
        if guest && m.Protect & 0xff != PAGE_READWRITE {
            return Some(Hole { start: region.0, end: region.1, guest_only: true });
        }
        if region.1 <= va {
            return Some(Hole { start: va, end: va + 1, guest_only: false });
        }
        va = region.1;
    }
    None
}

/// How far committed memory runs on from `va` without a gap, at most `max`
/// bytes (0 if `va` itself is not committed): the extent a root view (an
/// unbounded pointer) is given.
pub fn committed_extent(va: u64, max: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS};
    let mut at = va;
    while at < va + max {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { virtual_query(at, &mut m) } == 0
            || m.State != MEM_COMMIT
            || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
            || m.Protect == 0
        {
            break;
        }
        at = m.BaseAddress as u64 + m.RegionSize as u64;
    }
    at.min(va + max).saturating_sub(va)
}

/// If this live query succeeds and finds an unreadable page, a contiguous readable
/// prefix starting before it cannot extend beyond it. A failed query proves nothing.
pub fn confirmed_hole(address: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS};
    // SAFETY: MEMORY_BASIC_INFORMATION is plain data and accepts zero initialization.
    let mut region: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    // SAFETY: the output covers the requested size; VirtualQuery only inspects the address.
    let read = unsafe { virtual_query(address, &mut region) };
    read == size_of_val(&region) && (region.State != MEM_COMMIT || region.Protect == 0
        || region.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0)
}

impl Chunks {
    /// Covers `[base, base+size)` (both rounded out to chunks). Nothing is
    /// wrapped yet: see [`Chunks::wrap`].
    pub fn new(device: &Device, base: u64, size: u64) -> Result<Self> {
        let start = base & !(CHUNK - 1);
        let end = (base + size + CHUNK - 1) & !(CHUNK - 1);
        let pages = ((end - start) / PAGE) as usize;
        // Page-aligned memory of our own (zeroed by VirtualAlloc), never
        // freed: one table per title, for the process' life.
        let bytes = (pages * 8).next_multiple_of(PAGE as usize);
        let table_mem = Self::alloc(bytes)?;
        // SAFETY: freshly committed and never released.
        let table_buffer = unsafe { device.wrap(table_mem, bytes as u64)? };
        let table = table_mem.cast::<u64>();
        let residency = ResidencySet::new(device)?;
        residency.add(&[table_buffer.residency_allocation()]);
        let table_buffer = Some(table_buffer);
        Ok(Self {
            device: device.clone(),
            resolve: default_range,
            base: start,
            size: end - start,
            spans: Default::default(),
            resident_spans: HashMap::new(),
            live_span_bytes: 0,
            wrapped_snapshot: Arc::new(AtomicU64::new(0)),
            charged_snapshot: Arc::new(AtomicU64::new(0)),
            pressure_hint: Arc::new(AtomicU64::new(0)),
            pending_wraps: HashMap::new(),
            next_wrap: 0,
            wraps_changed: Arc::new(Condvar::new()),
            allocation_gate: Arc::new(Mutex::new(())),
            ceiling: default_ceiling(device),
            serial: || 0,
            pressure: Pressure::default(),
            refused_ranges: RefusedRanges::default(),
            allocation_sample: (crate::pool::allocated_without_pool(device), 0),
            holes: HoleCache::default(),
            hole_generation: None,
            table,
            pages,
            table_buffer,
            sparse: None,
            residency,
            stats: Stats::default(),
        })
    }

    fn alloc(bytes: usize) -> Result<*mut c_void> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh allocation.
        let p = unsafe { VirtualAlloc(core::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() { Err(Error("VirtualAlloc for the chunk table".into())) } else { Ok(p) }
    }

    /// The whole title address space (47 bits) without a GPU table: the
    /// GPU gets addresses through descriptors and root parameters
    /// ([`Chunks::window`]), which is all Metal Shader Converter's shaders
    /// need; page lookups stay on the CPU.
    pub fn sparse(device: &Device) -> Result<Self> {
        let residency = ResidencySet::new(device)?;
        Ok(Self {
            device: device.clone(),
            resolve: default_range,
            base: 0,
            size: 1 << 47,
            spans: Default::default(),
            resident_spans: HashMap::new(),
            live_span_bytes: 0,
            wrapped_snapshot: Arc::new(AtomicU64::new(0)),
            charged_snapshot: Arc::new(AtomicU64::new(0)),
            pressure_hint: Arc::new(AtomicU64::new(0)),
            pending_wraps: HashMap::new(),
            next_wrap: 0,
            wraps_changed: Arc::new(Condvar::new()),
            allocation_gate: Arc::new(Mutex::new(())),
            ceiling: default_ceiling(device),
            serial: || 0,
            pressure: Pressure::default(),
            refused_ranges: RefusedRanges::default(),
            allocation_sample: (crate::pool::allocated_without_pool(device), 0),
            holes: HoleCache::default(),
            hole_generation: None,
            table: core::ptr::null_mut(),
            pages: ((1u64 << 47) / PAGE) as usize,
            table_buffer: None,
            sparse: Some(std::collections::HashMap::new()),
            residency,
            stats: Stats::default(),
        })
    }

    /// The table, for shaders (bind it, or pass its GPU address); `None` in
    /// sparse mode.
    pub fn table(&self) -> Option<&Buffer> {
        self.table_buffer.as_ref()
    }

    /// The residency shards holding every live buffer: attach them to the queues.
    pub fn residency(&self) -> &ResidencySet {
        &self.residency
    }

    /// The GPU address of title address `va`, 0 if nothing is wrapped there.
    pub fn gpu_address(&self, va: u64) -> u64 {
        if va < self.base || va >= self.base + self.size {
            return 0;
        }
        let page = self.entry((va - self.base) / PAGE);
        if page == 0 { 0 } else { page + (va % PAGE) }
    }

    /// The GPU address of `[va, va+len)` as one contiguous range: inside a
    /// single wrapped buffer it is that buffer's address; across buffers a
    /// canonical span over the mapped range is cached and kept resident
    /// until retired. 0 if the memory is not wrapped/mapped.
    pub fn window(&mut self, va: u64, len: u64) -> u64 {
        self.window_buffer(va, len).map_or(0, |(b, off)| b.gpu_address + off)
    }

    /// The buffer holding `[va, va+len)` contiguously and the range's offset
    /// in it (see [`Chunks::window`]); `None` if not wrapped/mapped.
    pub fn window_buffer(&mut self, va: u64, len: u64) -> Option<(Buffer, u64)> {
        if len == 0 || va < self.base || va.checked_add(len)? > self.base + self.size {
            return None;
        }
        self.window_buffer_resolved(va, len, (self.resolve)(va, len))
    }

    /// Use provenance obtained by the caller while holding the mapping
    /// stable. Guest ranges must remain mapped through this call.
    pub fn window_buffer_resolved(&mut self, va: u64, len: u64, range: TitleRange) -> Option<(Buffer, u64)> {
        if len == 0 || va < self.base || va.checked_add(len)? > self.base + self.size {
            return None;
        }
        if let Some(sole) = Self::sole_window(va, len, range) { return Some(sole); }
        let (address, start, end, alias) = wrapping_range(range, va, len, &mut self.stats)?;
        if alias {
            self.alias_buffer(address, len, start, end).map(|(mut buffer, offset)| {
                buffer.guest_window = Some((va, len, offset));
                (buffer, offset)
            })
        } else {
            let guest = matches!(range, TitleRange::Guest { .. });
            let wrapped = self.span_buffer(address, len, start, end, CHUNK, guest);
            if guest && wrapped.is_none() {
                self.stats.guest_hole_fallback += 1;
            }
            wrapped.map(|(mut buffer, offset)| {
                buffer.guest_window = Some((va, len, offset));
                (buffer, offset)
            })
        }
    }

    /// The guest wrapper already cached over `[va, va+len)` inside the guest
    /// window `[lo, hi)`, as [`Chunks::window_buffer_resolved`] finds it for
    /// [`TitleRange::Guest`], but never wrapping: no mapping query, budget
    /// or residency change, so it needs no mapping lock. The caller has
    /// evicted every guest wrapper a finished remap made stale.
    pub fn cached_guest_buffer(&mut self, va: u64, len: u64, lo: u64, hi: u64) -> Option<(Buffer, u64)> {
        if len == 0 || va < self.base || va.checked_add(len)? > self.base + self.size {
            return None;
        }
        let start = va & !(PAGE - 1);
        let end = va.checked_add(len)?.checked_next_multiple_of(PAGE)?;
        if start < lo || end > hi {
            return None;
        }
        let serial = (self.serial)().saturating_add(1);
        let ((s, _), buffer) = self.spans.guest.covering(start, end, lo, hi, serial)?;
        let mut buffer = buffer.clone();
        let offset = va - s;
        buffer.guest_window = Some((va, len, offset));
        Some((buffer, offset))
    }

    /// The newest submission serial that named a chunk wrapper overlapping
    /// `[at, at+len)` (0: none): recording and [`Self::touch_spans`] stamp
    /// each wrapper with the serial its submission will get.
    pub fn last_named(&self, at: u64, len: u64) -> u64 {
        self.spans.newest_use_overlapping(at, len)
    }

    /// Refresh the LRU ages of wrappers named by the submitted commands.
    pub fn touch_spans<'a>(&mut self, buffers: impl IntoIterator<Item = &'a Buffer>) {
        let serial = (self.serial)().saturating_add(1);
        for buffer in buffers {
            if !buffer.span_live() { continue; }
            let Some(start) = buffer.cpu_address else { continue; };
            let end = start.saturating_add(buffer.len);
            let spans = if buffer.guest { &mut self.spans.guest } else { &mut self.spans.stable };
            spans.covering(start, end, start, end, serial);
        }
    }

    /// Design A (victory-gpu `metal_direct_pin`, `VICTORY_METAL_DIRECT_PIN`):
    /// a no-copy wrapper of a whole committed reservation `[at, at+len)`,
    /// kept out of the span cache (never found by [`Self::window`], never
    /// evicted by LRU or by range) and out of the wrapped charge, resident
    /// until its owner retires it. Its span flag ([`Buffer::span_live`])
    /// is what [`Self::end_pinned`] clears.
    pub fn wrap_pinned(&mut self, at: u64, len: u64) -> Option<Buffer> {
        let gate = self.allocation_gate.clone();
        let _allocation = gate.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the caller found the range committed and page-aligned and
        // holds every decommit, release and protection change of it back
        // until the wrapper is retired (`metal_direct_pin`).
        let mut buffer = unsafe { self.device.wrap_title(at as *mut c_void, len) }.ok()?;
        buffer.span_live = Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
        #[cfg(windows)]
        let _cause = crate::residency::add_cause(crate::residency::AddCause::Wrapper);
        self.residency.add_removable(&[buffer.residency_allocation()]);
        Some(buffer)
    }

    /// A pinned wrapper answers no more slots ([`Buffer::span_live`]); its
    /// owner retires it behind the submissions that may still name it.
    pub fn end_pinned(buffer: &Buffer) {
        buffer.invalidate_span();
        SOLE.write().unwrap_or_else(|e| e.into_inner()).retain(|(_, _, pin)| pin.span_live());
        SOLE_ANY.store(!SOLE.read().unwrap_or_else(|e| e.into_inner()).is_empty(), Ordering::Release);
    }

    /// `VICTORY_METAL_DIRECT_PIN=sole`: the pinned wrapper of `[start,
    /// end)` is the only GPU name of those bytes. Every window asked of a
    /// Direct range inside it ([`Self::window_buffer_resolved`],
    /// [`Self::window_buffer_shared_reporting`]: root views, vertex and
    /// index buffers, indirect arguments, copies, dispatch constants, the
    /// general slot path, the catalogue, RT geometry) is answered by the pin
    /// while it is live, and no chunk wrapper is made there. It stops when
    /// the pin ends ([`Self::end_pinned`]): its span flag is cleared first,
    /// so a lookup racing the end gets a chunk window, never a dead pin.
    pub fn add_sole(start: u64, end: u64, buffer: Buffer) {
        let mut sole = SOLE.write().unwrap_or_else(|e| e.into_inner());
        sole.retain(|(_, _, pin)| pin.span_live());
        sole.push((start, end, buffer));
        SOLE_ANY.store(true, Ordering::Release);
    }

    /// The sole pin holding `[va, va+len)` of a Direct range, and the offset in it.
    fn sole_window(va: u64, len: u64, range: TitleRange) -> Option<(Buffer, u64)> {
        if !SOLE_ANY.load(Ordering::Acquire) || !matches!(range, TitleRange::Direct { .. }) { return None; }
        let end = va.checked_add(len.max(1))?;
        let sole = SOLE.read().unwrap_or_else(|e| e.into_inner());
        let (start, _, pin) = sole.iter().find(|(start, stop, pin)| *start <= va && end <= *stop && pin.span_live())?;
        let mut buffer = pin.clone();
        let offset = va - start;
        buffer.guest_window = Some((va, len, offset));
        Some((buffer, offset))
    }

    /// Whether a live sole pin holds `[va, va+len)`.
    pub fn sole_covers(va: u64, len: u64) -> bool {
        if !SOLE_ANY.load(Ordering::Acquire) { return false; }
        let Some(end) = va.checked_add(len.max(1)) else { return false };
        SOLE.read().unwrap_or_else(|e| e.into_inner()).iter().any(|(start, stop, pin)| *start <= va && end <= *stop && pin.span_live())
    }

    /// Whether `buffer` is a live sole pin ([`Self::add_sole`]).
    pub fn is_sole(buffer: &Buffer) -> bool {
        SOLE_ANY.load(Ordering::Acquire) && buffer.span_live()
            && SOLE.read().unwrap_or_else(|e| e.into_inner()).iter().any(|(_, _, pin)| pin.handle() == buffer.handle())
    }

    /// `VICTORY_METAL_DIRECT_PIN=sole`, the sole pin of `[at, at+len)` at
    /// GPU address `pin_gpu` just made: the chunk wrappers over the range
    /// leave the span maps with their span flags cleared, so no lookup
    /// finds them again and a recorded command holding one is stale,
    /// resolved again at submission to the pin. Their dense table pages
    /// name the pin at once (no hole). They stay resident and charged: the
    /// caller retires them once nothing names them.
    pub fn evict_sole(&mut self, at: u64, len: u64, pin_gpu: u64) -> Vec<Buffer> {
        let guest = self.spans.guest.take_overlapping(at, len);
        let stable = self.spans.stable.take_overlapping(at, len);
        self.stats.spans -= (guest.len() + stable.len()) as u64;
        let end = at.saturating_add(len);
        let mut out = Vec::with_capacity(guest.len() + stable.len());
        for (_, buffer) in guest {
            self.live_span_bytes -= buffer.len;
            buffer.invalidate_span();
            out.push(buffer);
        }
        for ((start, stop), buffer) in stable {
            self.live_span_bytes -= buffer.len;
            buffer.invalidate_span();
            if self.sparse.is_none() {
                // Pages of the span outside the pin (none for a wrapper of
                // the same reservation) lose their entry, as in `evict`.
                for page in start.max(self.base) / PAGE..stop.min(self.base + self.size) / PAGE {
                    let va = page * PAGE;
                    let gpu = if va >= at && va < end { pin_gpu + (va - at) } else { 0 };
                    self.set((page - self.base / PAGE) as usize, gpu);
                }
            }
            out.push(buffer);
        }
        out
    }

    /// A pinned wrapper that no submission ever named leaves residency now.
    pub fn drop_pinned(&mut self, buffer: Buffer) {
        buffer.invalidate_span();
        self.residency.remove(&[buffer.residency_allocation()]);
    }

    /// Whether a stable wrapper cached over `[va, va+len)` puts `va` at GPU
    /// address `gpu`; `None` when none covers it. Read only: no wrapping,
    /// no LRU age.
    pub fn stable_names(&self, va: u64, len: u64, gpu: u64) -> Option<bool> {
        let start = va & !(PAGE - 1);
        let end = va.checked_add(len.max(1))?.checked_next_multiple_of(PAGE)?;
        let covering = self.spans.stable.all_covering(start, end);
        if covering.is_empty() { return None; }
        Some(covering.iter().any(|&((at, _), buffer)| buffer.gpu_address.checked_add(va - at) == Some(gpu)))
    }

    /// Is a recorded guest GPU address still backed by the current mapping?
    pub fn span_current(&self, start: u64, len: u64, gpu: u64, guest: bool) -> bool {
        let spans = if guest { &self.spans.guest } else { &self.spans.stable };
        spans.get((start, start.saturating_add(len))).is_some_and(|span| span.value.gpu_address == gpu)
    }

    /// Whether `buffer` is a wrapper still in residency (cached, or retired
    /// and not yet released).
    pub fn is_resident(&self, buffer: &Buffer) -> bool {
        self.resident_spans.contains_key(&buffer.handle())
    }

    /// Serialize allocation admission and creation across wrapper and texture
    /// paths. The holder must release this guard before reclaiming memory.
    pub fn allocation_gate(&self) -> Arc<Mutex<()>> {
        self.allocation_gate.clone()
    }

    pub fn wrapped_snapshot(&self) -> Arc<AtomicU64> {
        self.wrapped_snapshot.clone()
    }

    /// A title release has already unpublished provenance. Wait for any
    /// plan that saw the old range to finish or withdraw before freeing it.
    /// No heap or directory lock may be held by this caller.
    pub fn wait_pending_wraps(chunks: &Mutex<Self>, at: u64, len: u64) {
        let state = chunks.lock().unwrap_or_else(|e| e.into_inner());
        let changed = state.wraps_changed.clone();
        let end = at.saturating_add(len);
        drop(changed.wait_while(state, |state| state.pending_wraps.values().any(|&(lo, hi)| lo < end && at < hi))
            .unwrap_or_else(|e| e.into_inner()));
    }

    /// Includes wrappers removed from the cache but still resident. Direct
    /// memory cannot be freed until all such retirement has finished.
    pub fn overlaps_resident(&self, at: u64, len: u64) -> bool {
        let end = at.saturating_add(len);
        self.resident_spans.values().any(|&(lo, hi)| lo < end && at < hi)
    }

    /// How many resident wrappers (cached, or retired and not yet released)
    /// overlap `[at, at+len)`.
    pub fn resident_overlapping(&self, at: u64, len: u64) -> usize {
        let end = at.saturating_add(len);
        self.resident_spans.values().filter(|&&(lo, hi)| lo < end && at < hi).count()
    }

    /// Share `total_limit` with the `nonwrapped_limit` the rest of the
    /// device's allocations are held to ([`Ceiling`]).
    pub fn configure_admission(&mut self, total_limit: u64, nonwrapped_limit: u64, serial: fn() -> u64) {
        self.ceiling = Ceiling::new(total_limit, nonwrapped_limit, self.ceiling.wrapped);
        self.serial = serial;
    }

    pub fn ceiling(&self) -> Ceiling {
        self.ceiling
    }

    /// Refresh at a submission boundary. The caller measures the device
    /// outside the chunks lock, with the wrapped count read before the sample.
    pub fn refresh_admission(&mut self, allocated: u64, wrapped: u64) {
        self.allocation_sample = (allocated, wrapped);
        self.clear_refused_ranges();
    }

    pub fn clear_refused_ranges(&mut self) {
        self.refused_ranges.clear();
    }

    fn allocated_for_admission((allocated, sampled_wrapped): (u64, u64), wrapped: u64) -> u64 {
        let snapshot = crate::host::snapshot().map_or(0, |(host, _)| host.gpu_allocated);
        allocated.saturating_add(wrapped.saturating_sub(sampled_wrapped)).max(snapshot)
    }

    /// An allocation was refused `excess` bytes past the total ceiling.
    pub fn request_pressure(&mut self, excess: u64) {
        self.pressure.request_total(excess);
        self.publish_pressure();
    }

    fn publish_charge(&self) {
        self.charged_snapshot.store(self.stats.span_bytes.saturating_add(self.stats.span_bytes_reserved), Ordering::Release);
    }

    pub fn pressure_hint(&self) -> Arc<AtomicU64> {
        self.pressure_hint.clone()
    }

    fn publish_pressure(&self) {
        self.pressure_hint.store(self.pressure.bytes, Ordering::Release);
    }

    pub fn pressure_pending(&self) -> bool {
        self.pressure.pending()
    }

    /// Replace a possibly stale target with what residency needs now
    /// (`allocated` against `total_limit`, spans against their budget) and
    /// the excesses refused since the last boundary, with headroom below
    /// both. Zero clears the pressure. `retired_pending` bytes, evicted and
    /// sealed but not yet behind the GPU, count as already released from
    /// both, so a lagging GPU does not evict them again at each boundary.
    pub fn retarget_pressure(&mut self, allocated: u64, total_limit: u64, retired_pending: u64) -> u64 {
        // Wrappers yield to the rest: their budget is what it leaves them.
        let wrapped_limit = self.ceiling.wrapped_limit(allocated.saturating_sub(self.stats.span_bytes));
        let target = self.pressure.retarget_released(allocated, total_limit, self.stats.span_bytes, wrapped_limit, retired_pending);
        self.publish_pressure();
        target
    }

    pub fn clear_pressure(&mut self) {
        self.pressure.clear();
        self.publish_pressure();
    }

    /// Whether any wrapper `evictable` accepts could be evicted once
    /// `completed` has finished, `min_age` submissions after its last use.
    pub fn has_evictable(&self, completed: u64, min_age: u64, floor: u64, mut evictable: impl FnMut(&Buffer) -> bool) -> bool {
        let room = self.live_span_bytes.saturating_sub(floor);
        self.sparse.is_some() && room != 0 && self.spans.any_evictable(lru_eligible(completed, min_age),
            |buffer| buffer.len <= room && !buffer.has_other_references() && evictable(buffer))
    }

    /// Whether an eviction of spans unused for `min_age` submissions once
    /// `completed` has finished has not been tried yet.
    pub fn pressure_ready(&self, completed: u64, min_age: u64) -> bool {
        self.pressure.ready(lru_eligible(completed, min_age))
    }

    /// Remove the least recently used wrappers, unused for `min_age`
    /// submissions once `completed` has finished, that nothing else holds
    /// and `evictable` accepts. The caller must clear descriptor references
    /// and retire the buffers behind the GPU before recycling bytes.
    pub fn evict_lru(&mut self, completed: u64, min_age: u64, floor: u64, mut evictable: impl FnMut(&Buffer) -> bool) -> Vec<Buffer> {
        let eligible = lru_eligible(completed, min_age);
        if self.sparse.is_none() || !self.pressure.ready(eligible) { return Vec::new(); }
        let room = self.live_span_bytes.saturating_sub(floor);
        let buffers = self.spans.take_lru(self.pressure.bytes, room, eligible,
            |buffer| buffer.len <= room && !buffer.has_other_references() && evictable(buffer));
        for buffer in &buffers { buffer.invalidate_span(); }
        let bytes: u64 = buffers.iter().map(|buffer| buffer.len).sum();
        self.pressure.evicted(eligible, bytes);
        self.publish_pressure();
        self.live_span_bytes -= bytes;
        self.stats.wrapped_evictions += buffers.len() as u64;
        self.stats.spans -= buffers.len() as u64;
        buffers
    }

    pub fn set_title_resolver(&mut self, resolve: fn(u64, u64) -> TitleRange) {
        self.resolve = resolve;
    }

    /// Remember refused ranges ([`Chunks::mapped`]) while `generation` and the
    /// submission serial stay: it must move with every change of title
    /// mappings, reservations, commits and protections.
    pub fn set_hole_generation(&mut self, generation: fn() -> [u64; 2]) {
        self.hole_generation = Some(generation);
    }

    /// Whether `[at, at+len)` is committed memory one could wrap, from a
    /// hole of this generation where one is known.
    fn mapped(&mut self, at: u64, len: u64, guest: bool) -> bool {
        let generation = self.hole_generation.map(|now| {
            let [title, vm] = now();
            [title, vm, (self.serial)()]
        });
        let end = at.saturating_add(len);
        if let Some(generation) = generation && self.holes.refuses(generation, at, end) {
            self.stats.hole_cache_hits += 1;
            return false;
        }
        let Some(hole) = first_hole(at, len, guest) else { return true };
        if let Some(generation) = generation {
            self.holes.insert(generation, hole);
        }
        false
    }

    /// Wrap a range already resolved to a permanent physical section alias
    /// (or, with U2, the section's pool buffer).
    pub fn alias_buffer(&mut self, va: u64, len: u64, start: u64, end: u64) -> Option<(Buffer, u64)> {
        match pool_alias(&mut self.stats, va, len) {
            PoolAlias::Buffer(buffer, offset) => Some((buffer, offset)),
            PoolAlias::Refused => None,
            PoolAlias::Wrap => self.span_buffer(va, len, start, end, ALIAS_WINDOW, false),
        }
    }

    /// The full mapping extent a sparse direct or guest wrapper can name.
    pub fn window_lock_range(va: u64, len: u64, range: TitleRange) -> Option<(u64, u64)> {
        let start = va & !(PAGE - 1);
        let end = va.checked_add(len)?.checked_next_multiple_of(PAGE)?;
        match range {
            TitleRange::Direct { start: lo, end: hi } => wrap_bounds(start, end, lo, hi, CHUNK, false),
            TitleRange::Guest { start: lo, end: hi } => wrap_bounds(start, end, lo, hi, CHUNK, true),
            TitleRange::Alias { .. } => Some((start, end)),
            _ => None,
        }
    }

    /// Sparse backend path. The caller stabilizes the title mapping through
    /// publication and checks its provenance after any unlocked work.
    pub fn window_buffer_shared(chunks: &Mutex<Self>, va: u64, len: u64, range: TitleRange,
        validate: impl Fn() -> bool) -> Option<(Buffer, u64)> {
        Self::window_buffer_shared_reporting(chunks, va, len, range, &mut false, validate)
    }

    /// Also report admission denials so bindless slots retry when the budget changes.
    pub fn window_buffer_shared_reporting(chunks: &Mutex<Self>, va: u64, len: u64, range: TitleRange,
        denied: &mut bool, validate: impl Fn() -> bool) -> Option<(Buffer, u64)> {
        if let Some(sole) = Self::sole_window(va, len, range) { return validate().then_some(sole); }
        let mut state = chunks.lock().unwrap_or_else(|e| e.into_inner());
        // A pin made while this thread waited for the lock: its make
        // evicted under this lock, so no chunk wrapper is made inside it.
        if let Some(sole) = Self::sole_window(va, len, range) {
            drop(state);
            return validate().then_some(sole);
        }
        if len == 0 || va < state.base || va.checked_add(len)? > state.base + state.size { return None; }
        let (address, lo, hi, alias) = wrapping_range(range, va, len, &mut state.stats)?;
        if alias {
            match pool_alias(&mut state.stats, address, len) {
                PoolAlias::Buffer(mut buffer, offset) => {
                    // As a cached wrapper is: for the provenance it was asked for.
                    if !validate() { return None; }
                    buffer.guest_window = Some((va, len, offset));
                    return Some((buffer, offset));
                }
                PoolAlias::Refused => return None,
                PoolAlias::Wrap => {}
            }
        }
        let guest = matches!(range, TitleRange::Guest { .. });
        let result = Self::span_buffer_shared(chunks, state, address, len, lo, hi, if alias { ALIAS_WINDOW } else { CHUNK }, guest, denied, validate);
        if guest && result.is_none() {
            chunks.lock().unwrap_or_else(|e| e.into_inner()).stats.guest_hole_fallback += 1;
        }
        result.map(|(mut buffer, offset)| {
            buffer.guest_window = Some((va, len, offset));
            (buffer, offset)
        })
    }

    pub fn alias_buffer_shared(chunks: &Mutex<Self>, va: u64, len: u64, lo: u64, hi: u64) -> Option<(Buffer, u64)> {
        let mut state = chunks.lock().unwrap_or_else(|e| e.into_inner());
        match pool_alias(&mut state.stats, va, len) {
            PoolAlias::Buffer(buffer, offset) => return Some((buffer, offset)),
            PoolAlias::Refused => return None,
            PoolAlias::Wrap => {}
        }
        Self::span_buffer_shared(chunks, state, va, len, lo, hi, ALIAS_WINDOW, false, &mut false, || true)
    }

    #[allow(clippy::too_many_arguments)]
    fn span_buffer_shared(chunks: &Mutex<Self>, mut state: MutexGuard<'_, Self>, va: u64, len: u64, lo: u64, hi: u64, window: u64, guest: bool,
        denied: &mut bool, validate: impl Fn() -> bool) -> Option<(Buffer, u64)> {
        let start = va & !(PAGE - 1);
        let end = va.checked_add(len)?.checked_next_multiple_of(PAGE)?;
        if len == 0 || start < lo || end > hi { return None; }
        let (wide_start, wide_end) = wrap_bounds(start, end, lo, hi, window, guest)?;
        let key = (start, end, wide_start, wide_end, guest);
        let (device, gate, wrapped, reserved, ceiling, generation, sparse, mut pending) = {
            if !validate() { return None; }
            let serial = (state.serial)().saturating_add(1);
            let spans = if guest { &mut state.spans.guest } else { &mut state.spans.stable };
            if let Some(((at, _), buffer)) = spans.covering(start, end, lo, hi, serial) {
                return Some((buffer.clone(), va - at));
            }
            if state.refused_ranges.contains(serial, key) {
                *denied = true;
                return None;
            }
            let generation = state.hole_generation.map(|now| {
                let [title, vm] = now();
                [title, vm, (state.serial)()]
            });
            let id = state.next_wrap;
            state.next_wrap += 1;
            state.pending_wraps.insert(id, (wide_start, wide_end));
            (state.device.clone(), state.allocation_gate.clone(), state.wrapped_snapshot.clone(),
                state.charged_snapshot.clone(), state.ceiling, generation, state.sparse.is_some(), PendingWrap { chunks, id, reserved: 0, wrapped: 0 })
        };
        drop(state);
        // The two potentially slow VM queries are outside chunks.
        let mapped = |at: u64, stop: u64| {
            if let Some(generation) = generation {
                let mut state = chunks.lock().unwrap_or_else(|e| e.into_inner());
                if state.holes.refuses(generation, at, stop) {
                    state.stats.hole_cache_hits += 1;
                    return false;
                }
            }
            let Some(hole) = first_hole(at, stop - at, guest) else { return true; };
            if let Some(generation) = generation {
                chunks.lock().unwrap_or_else(|e| e.into_inner()).holes.insert(generation, hole);
            }
            false
        };
        let (from, to) = if sparse && mapped(wide_start, wide_end) {
            (wide_start, wide_end)
        } else if mapped(start, end) { (start, end) } else { return None; };
        let bytes = to - from;
        let (sample, refusal_epoch) = {
            let mut state = chunks.lock().unwrap_or_else(|e| e.into_inner());
            if !validate() { return None; }
            let serial = (state.serial)().saturating_add(1);
            let spans = if guest { &mut state.spans.guest } else { &mut state.spans.stable };
            if let Some(((at, _), buffer)) = spans.covering(start, end, lo, hi, serial) {
                return Some((buffer.clone(), va - at));
            }
            if state.refused_ranges.contains(serial, key) {
                *denied = true;
                return None;
            }
            // Count in-flight wraps against the same cap as published ones.
            let resident = state.stats.span_bytes;
            if let Err(excess) = reserve_span(resident, &mut state.stats.span_bytes_reserved, bytes, ceiling.wrapped.min(ceiling.total)) {
                state.stats.refused += 1;
                state.stats.refused_budget += 1;
                state.pressure.request_wrapped(excess);
                state.publish_pressure();
                state.refused_ranges.ranges.insert(key);
                *denied = true;
                return None;
            }
            pending.reserved = bytes;
            reserved.store(state.stats.span_bytes.saturating_add(state.stats.span_bytes_reserved), Ordering::Release);
            (state.allocation_sample, state.refused_ranges.epoch)
        };
        // Serialize admission with textures, with no chunks lock. The gate
        // is released before publishing; the reservation remains charged.
        let mut wrapped_excess = 0;
        let mut total_excess = 0;
        let budget_refused;
        let mut pinned_refused = false;
        let buffer = {
            let _allocation = gate.lock().unwrap_or_else(|e| e.into_inner());
            if crate::retire::growth_blocked() {
                crate::host::note_breaker_refusal("wrapper", bytes);
                budget_refused = true;
                pinned_refused = true;
                None
            } else {
                let resident = wrapped.load(Ordering::Acquire);
                let allocated = Self::allocated_for_admission(sample, resident);
                let limit = ceiling.wrapped_limit(allocated.saturating_sub(resident));
                wrapped_excess = reserved.load(Ordering::Acquire).saturating_sub(limit);
                let pin = crate::host::pin_budget(ceiling.total);
                total_excess = allocated.saturating_add(bytes).saturating_sub(pin.bytes);
                budget_refused = wrapped_excess != 0 || total_excess != 0;
                if budget_refused {
                    pinned_refused = total_excess != 0 && pin.limit.host();
                    if pinned_refused { crate::host::note_refusal("wrapper", bytes, allocated, pin); }
                    None
                } else {
                    // SAFETY: mapping stability is held by the caller and
                    // both the extent and its pages have been verified.
                    let buffer = unsafe { device.wrap_title(from as *mut c_void, bytes) }.ok();
                    if buffer.is_some() {
                        wrapped.fetch_add(bytes, Ordering::AcqRel);
                        pending.wrapped = bytes;
                    }
                    buffer
                }
            }
        };
        let mut state = chunks.lock().unwrap_or_else(|e| e.into_inner());
        state.stats.span_bytes_reserved -= bytes;
        pending.reserved = 0;
        if budget_refused {
            *denied = true;
            state.stats.refused_budget += 1;
            state.stats.refused_pinned += u64::from(pinned_refused);
            if state.refused_ranges.epoch == refusal_epoch
                && state.refused_ranges.serial == (state.serial)().saturating_add(1)
            {
                state.refused_ranges.ranges.insert(key);
                state.pressure.request_wrapped(wrapped_excess);
                state.pressure.request_total(total_excess);
                state.publish_pressure();
            }
        }
        let Some(mut buffer) = buffer else {
            state.stats.refused += 1;
            state.publish_charge();
            return None;
        };
        if !validate() {
            state.publish_charge();
            return None;
        }
        let serial = (state.serial)().saturating_add(1);
        let spans = if guest { &mut state.spans.guest } else { &mut state.spans.stable };
        if let Some(((at, _), existing)) = spans.covering(start, end, lo, hi, serial) {
            // Another recorder won while this one wrapped. The duplicate
            // has never entered residency.
            let existing = existing.clone();
            state.publish_charge();
            return Some((existing, va - at));
        }
        buffer.guest = guest;
        buffer.span_live = Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
        #[cfg(windows)]
        let _cause = crate::residency::add_cause(crate::residency::AddCause::Wrapper);
        state.residency.add_removable(&[buffer.residency_allocation()]);
        let spans = if guest { &mut state.spans.guest } else { &mut state.spans.stable };
        spans.insert((from, to), buffer.clone(), serial);
        state.resident_spans.insert(buffer.handle(), (from, to));
        if guest {
            state.stats.guest.made(bytes, victory_core::host_pages::overlaps(from as usize, bytes as usize));
        }
        state.stats.spans += 1;
        state.stats.span_bytes += bytes;
        state.live_span_bytes += bytes;
        pending.wrapped = 0;
        state.publish_charge();
        Some((buffer, va - from))
    }

    fn span_buffer(&mut self, va: u64, len: u64, lo: u64, hi: u64, window: u64, guest: bool) -> Option<(Buffer, u64)> {
        let start = va & !(PAGE - 1);
        let end = va.checked_add(len)?.checked_next_multiple_of(PAGE)?;
        if len == 0 || start < lo || end > hi {
            return None;
        }
        let serial = (self.serial)().saturating_add(1);
        let spans = if guest { &mut self.spans.guest } else { &mut self.spans.stable };
        if let Some(((s, _), buffer)) = spans.covering(start, end, lo, hi, serial) {
            return Some((buffer.clone(), va - s));
        }
        // A guest extent is the exact window to share ([`wrap_bounds`]).
        let (chunk_start, chunk_end) = wrap_bounds(start, end, lo, hi, window, guest)?;
        let key = (start, end, chunk_start, chunk_end, guest);
        if self.refused_ranges.contains(serial, key) {
            return None;
        }
        let (start, end) = if self.sparse.is_some() && self.mapped(chunk_start, chunk_end - chunk_start, guest) {
            (chunk_start, chunk_end)
        } else if self.mapped(start, end - start, guest) {
            (start, end)
        } else {
            return None;
        };
        let bytes = end - start;
        let gate = self.allocation_gate.clone();
        let _allocation = gate.lock().unwrap_or_else(|e| e.into_inner());
        // Include wrappers awaiting retirement in the admission charge.
        if bytes > self.ceiling.wrapped || bytes > self.ceiling.total {
            self.stats.refused += 1;
            self.stats.refused_budget += 1;
            self.refused_ranges.ranges.insert(key);
            return None;
        }
        // A slow residency commit tripped the breaker: no growth until its
        // cooldown passes, and no eviction either (that is residency work
        // too). The refused range binds null and asks again later.
        if crate::retire::growth_blocked() {
            crate::host::note_breaker_refusal("wrapper", bytes);
            self.stats.refused += 1;
            self.stats.refused_budget += 1;
            self.stats.refused_pinned += 1;
            self.refused_ranges.ranges.insert(key);
            return None;
        }
        let allocated = Self::allocated_for_admission(self.allocation_sample, self.wrapped_snapshot.load(Ordering::Acquire));
        // The backend can only invalidate live heap slots and remove
        // residency at a safe submission boundary. Reject now and record
        // the excess; that boundary evicts it with headroom. Wrappers get
        // what the rest of the device leaves of the one ceiling.
        let wrapped_limit = self.ceiling.wrapped_limit(allocated.saturating_sub(self.stats.span_bytes));
        let wrapped_excess = self.stats.span_bytes.saturating_add(bytes).saturating_sub(wrapped_limit);
        if wrapped_excess != 0 {
            self.pressure.request_wrapped(wrapped_excess);
            self.publish_pressure();
            self.stats.refused += 1;
            self.stats.refused_budget += 1;
            self.refused_ranges.ranges.insert(key);
            return None;
        }
        // The total ceiling, or less where the host's envelope on pinned
        // memory (wired, free RAM, swap, other processes' GPU memory) is
        // lower: past it, the boundary lets wrappers go until it holds.
        let pin = crate::host::pin_budget(self.ceiling.total);
        let total_excess = allocated.saturating_add(bytes).saturating_sub(pin.bytes);
        if total_excess != 0 {
            if pin.limit.host() {
                self.stats.refused_pinned += 1;
                crate::host::note_refusal("wrapper", bytes, allocated, pin);
            }
            self.pressure.request_total(total_excess);
            self.publish_pressure();
            self.stats.refused += 1;
            self.stats.refused_budget += 1;
            self.refused_ranges.ranges.insert(key);
            return None;
        }
        let spans = if guest { &mut self.spans.guest } else { &mut self.spans.stable };
        // SAFETY: committed, page-aligned memory within the resolved wrapping
        // extent. Guest wrappers hold a snapshot of the underlying pages;
        // the caller orders remaps and retires them behind submissions.
        match unsafe { self.device.wrap_title(start as *mut c_void, end - start) } {
            Ok(mut b) => {
                b.guest = guest;
                b.span_live = Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
                #[cfg(windows)]
                let _cause = crate::residency::add_cause(crate::residency::AddCause::Wrapper);
                self.residency.add_removable(&[b.residency_allocation()]);
                spans.insert((start, end), b.clone(), serial);
                self.resident_spans.insert(b.handle(), (start, end));
                if guest {
                    self.stats.guest.made(bytes, victory_core::host_pages::overlaps(start as usize, bytes as usize));
                }
                self.stats.spans += 1;
                self.stats.span_bytes += bytes;
                self.live_span_bytes += bytes;
                self.wrapped_snapshot.fetch_add(bytes, Ordering::AcqRel);
                self.publish_charge();
                if self.stats.spans.is_power_of_two() {
                    tracing::debug!(va, len, start, end, spans = self.stats.spans, wrapped_mib = self.stats.span_bytes >> 20, "Metal title span wrapped");
                }
                Some((b, va - start))
            }
            Err(_) => {
                self.stats.refused += 1;
                None
            }
        }
    }

    /// Remove every overlapping backing wrapper while retaining its residency
    /// until the caller has finished all submissions that could name it.
    /// With U2, also the pool buffers of the sections wholly inside, once
    /// each: retired with their alias, so the slots naming them are cleared
    /// before the heap is released (`crate::pool::retire_within`).
    pub fn evict(&mut self, at: u64, len: u64) -> Vec<Buffer> {
        let mut guest = self.evict_guest(at, len);
        if crate::pool::alias_active() {
            guest.extend(crate::pool::retire_within(at, len));
        }
        guest.extend(self.spans.stable.take_overlapping(at, len).into_iter().map(|((start, stop), buffer)| {
            self.stats.spans -= 1;
            self.live_span_bytes -= buffer.len;
            buffer.invalidate_span();
            if self.sparse.is_none() {
                for page in start.max(self.base) / PAGE..stop.min(self.base + self.size) / PAGE {
                    self.set((page - self.base / PAGE) as usize, 0);
                }
            }
            buffer
        }));
        guest
    }

    /// Only the guest wrappers are snapshots of a changing mapping. The
    /// permanent aliases remain usable, including aliases of the same pages.
    pub fn evict_guest(&mut self, at: u64, len: u64) -> Vec<Buffer> {
        let removed = self.spans.guest.take_overlapping(at, len);
        self.stats.spans -= removed.len() as u64;
        self.stats.guest_rewraps += removed.len() as u64;
        let host = removed.iter().filter(|((start, stop), _)| {
            victory_core::host_pages::overlaps(*start as usize, stop.saturating_sub(*start) as usize)
        });
        victory_core::host_pages::count(victory_core::host_pages::Event::GuestRewrap, host.count() as u64);
        for (_, buffer) in &removed {
            self.live_span_bytes -= buffer.len;
            buffer.invalidate_span();
        }
        // Keep the bytes charged as wrapped until the retired buffers leave
        // residency, since Metal still includes them in currentAllocatedSize.
        removed.into_iter().map(|(_, buffer)| buffer).collect()
    }

    pub fn release_spans(&mut self, buffers: &[Buffer]) {
        let before = self.stats.span_bytes;
        for buffer in buffers {
            buffer.invalidate_span();
            if let Some((start, end)) = self.resident_spans.remove(&buffer.handle()) {
                self.stats.span_bytes -= end - start;
                self.wrapped_snapshot.fetch_sub(end - start, Ordering::AcqRel);
            }
        }
        self.publish_charge();
        if self.stats.span_bytes < before {
            self.refused_ranges.clear();
        }
    }

    /// Populate the dense table through the same provenance-aware path.
    pub fn wrap(&mut self, at: u64, len: u64) {
        self.remapped(at, len, 0);
    }

    /// Refresh dense table entries through the resolver. Sparse wrappers
    /// are looked up on demand and stay resident.
    pub fn remapped(&mut self, at: u64, len: u64, _fence: u64) {
        if self.sparse.is_some() {
            return;
        }
        for page in at.max(self.base) / PAGE..at.saturating_add(len).min(self.base + self.size).div_ceil(PAGE) {
            let address = page * PAGE;
            let gpu = self.window(address, PAGE);
            self.set(((address - self.base) / PAGE) as usize, gpu);
        }
    }

    /// Stable wrappers remain resident for the process lifetime.
    pub fn retire(&mut self, _completed: u64) -> usize {
        0
    }

    pub fn retired_pending(&self) -> usize {
        0
    }

    /// Wrapped bytes out of the cache and still resident: retired wrappers
    /// waiting for the GPU to finish with them ([`Chunks::release_spans`]).
    pub fn retired_span_bytes(&self) -> u64 {
        self.stats.span_bytes.saturating_sub(self.live_span_bytes)
    }

    fn entry(&self, page: u64) -> u64 {
        assert!((page as usize) < self.pages);
        if let Some(map) = &self.sparse {
            return map.get(&page).copied().unwrap_or(0);
        }
        // SAFETY: in bounds of the table's memory.
        unsafe { self.table.add(page as usize).read_volatile() }
    }

    /// Writes one table entry. The GPU reads the table while work runs:
    /// entries change only between submissions that use them (the caller
    /// orders a remap before the work that needs the new pages).
    fn set(&mut self, page: usize, value: u64) {
        assert!(page < self.pages);
        if let Some(map) = &mut self.sparse {
            if value == 0 {
                map.remove(&(page as u64));
            } else {
                map.insert(page as u64, value);
            }
            return;
        }
        // SAFETY: in bounds of the table's memory.
        unsafe { self.table.add(page).write_volatile(value) };
    }
}

// The raw table pointer is only touched through &mut self / &self.
unsafe impl Send for Chunks {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_hole_follows_live_commit_and_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };
        // A private reservation lets the test change its last page while keeping the prefix fixed.
        let page = 0x1000;
        unsafe {
            let base = VirtualAlloc(std::ptr::null_mut(), 3 * page, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base, 2 * page, MEM_COMMIT, PAGE_READWRITE), base);
            let end = base.byte_add(2 * page);
            assert!(super::confirmed_hole(end as u64));
            assert_eq!(super::committed_extent(base as u64, (3 * page) as u64), (2 * page) as u64);
            assert_eq!(VirtualAlloc(end, page, MEM_COMMIT, PAGE_READWRITE), end);
            assert!(!super::confirmed_hole(end as u64));
            let mut old = 0;
            assert_ne!(VirtualProtect(end, page, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            assert!(super::confirmed_hole(end as u64));
            assert!(super::confirmed_hole(end as u64)); // the probe did not consume the guard
            assert_ne!(VirtualProtect(end, page, PAGE_NOACCESS, &mut old), 0);
            assert!(super::confirmed_hole(end as u64));
            assert_ne!(VirtualProtect(end, page, PAGE_READWRITE, &mut old), 0);
            assert!(!super::confirmed_hole(end as u64));
            assert_ne!(VirtualFree(base, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn denied_range_skips_admission_until_boundary_or_release() {
        let mut refused = RefusedRanges::default();
        let key = (PAGE, 2 * PAGE, PAGE, 2 * PAGE, true);
        let mut attempts = 0;
        for _ in 0..94_000 {
            if !refused.contains(1, key) {
                attempts += 1;
                refused.ranges.insert(key);
            }
        }
        assert_eq!(attempts, 1);
        assert!(!refused.contains(2, key));
        refused.ranges.insert(key);
        assert!(refused.contains(2, key));
        refused.clear();
        assert!(!refused.contains(2, key));
    }

    #[test]
    fn released_direct_range_removes_every_overlapping_span() {
        let at = 0x10000;
        let mut spans = crate::span_ranges::SpanMap::default();
        for (range, value) in [
            ((at, at + PAGE), 1),
            ((at, at + 2 * PAGE), 2),
            ((at + PAGE, at + 2 * PAGE), 3),
            ((at + 2 * PAGE, at + 3 * PAGE), 4),
        ] { spans.insert(range, value, 0); }
        let removed = spans.take_overlapping(at, 2 * PAGE);
        assert_eq!(removed.into_iter().map(|(_, buffer)| buffer).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(spans.get((at + 2 * PAGE, at + 3 * PAGE)).unwrap().value, 4);
    }

    #[test]
    fn provenance_is_checked_before_wrapping() {
        let va = 0x10000;
        let mut stats = Stats::default();
        assert_eq!(wrapping_range(default_range(va, PAGE), va, PAGE, &mut stats), None);
        assert_eq!(stats.refused_host, 1);
        assert_eq!(stats.spans, 0);
        assert_eq!(stats.span_bytes, 0);
        let title = TitleRange::Direct { start: va, end: va + PAGE };
        assert_eq!(wrapping_range(title, va, PAGE, &mut stats), Some((va, va, va + PAGE, false)));
    }

    #[test]
    fn alias_ranges_ask_the_pool_only_with_its_switch_on() {
        let alias = 1 << 40;
        let mut stats = Stats::default();
        assert!(!crate::pool::alias_active());
        assert!(matches!(pool_alias(&mut stats, alias, PAGE), PoolAlias::Wrap));
        assert_eq!(stats.pool_alias, crate::pool::AliasCounts::ZERO, "off: the pool is not asked");
        crate::pool::set_alias_active(true);
        let outside = pool_alias(&mut stats, alias, PAGE);
        crate::pool::set_alias_active(false);
        assert!(matches!(outside, PoolAlias::Wrap), "no section there: wrapped as before");
        assert_eq!(stats.pool_alias.fallback_summary(), "not_in_pool=1");
    }

    #[test]
    fn contiguous_aliases_are_wrapped_and_noncontiguous_ranges_refused() {
        let va = TITLE_FLOOR;
        let alias = 1 << 40;
        let mut stats = Stats::default();
        let range = TitleRange::Alias { address: alias + PAGE, start: alias, end: alias + 4 * PAGE };
        assert_eq!(wrapping_range(range, va, 2 * PAGE, &mut stats), Some((alias + PAGE, alias, alias + 4 * PAGE, true)));
        assert_eq!(wrapping_range(TitleRange::Remappable, va, 2 * PAGE, &mut stats), None);
        assert_eq!(stats.va_fallback, 1);
        assert_eq!(stats.spans, 0);
    }
}
