//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! large pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_FREE,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use super::page_bits::PageBits;
use super::xmem_alloc_attributes::{ALIGNMENT_SHIFT, ALLOC_32BIT, pages_2m, virtual_alignment, virtual_block};
use super::xmem_alias_groups::{alias_groups, aligned};
use crate::{HleModule, hle_export};

mod page_numbers;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// Console MEM_4MB_PAGES; the host does not accept this allocation bit.
const PAGES_4M: u32 = 0x8000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// XMem flag requesting a 2 MiB-aligned reservation.
const ALIGN_2M: u64 = 0x40;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let _ours = victory_gpu::free_run::threads::timed(victory_gpu::free_run::threads::Cat::XmemOther);
    let asked = (kind, flags, protect);
    let (lowest, highest) = address_range(flags);
    if kind & PAGES_4M != 0 {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| tracing::info!("XMemVirtualAlloc: MEM_4MB_PAGES"));
    }
    let size = if base.is_null() && flags & (GRAPHICS | ADDRESS_32BIT) == GRAPHICS | ADDRESS_32BIT {
        let Some(size) = size.checked_next_multiple_of(PAGE) else { return std::ptr::null_mut() };
        size
    } else {
        size
    };
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & PAGES_4M != 0 {
            4 * MIB
        } else if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M || flags & ALIGN_2M != 0 {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
        // Decided (and logged) here, at the title's first such reservation.
        anon_pool();
        if host_remap()
            && size.is_multiple_of(PAGE)
            && size > 0
            && let Some(at) = host_reservation(base, size, requirements)
        {
            note_alias_pool(asked, at, size);
            return at;
        }
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT | PAGES_4M);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 && victory_gpu::fault_tracking() {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    if !at.is_null() {
        note_alias_pool(asked, at, size);
        if kind & MEM_RESERVE != 0 && (placeholder || flags & GRAPHICS == GRAPHICS) {
            victory_gpu::title_memory_reservation(at as usize, reservation_len(at), placeholder);
        }
        let (start, len) = super::xmem_commit_range::allocation_range(base as usize, at as usize, size, kind & MEM_COMMIT != 0);
        // Cover both the returned pages and the requested bytes.
        let from = start.min(at as usize);
        let to = (start + len).max(at as usize + size);
        victory_gpu::note_memory_changed_range(from, to - from);
        victory_loader::writelog::note(start, len, victory_loader::writelog::Source::XMemVirtualAlloc);
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    at
}

/// The title's reservation for its render graph's alias pool (render
/// targets and pass buffers placed over the same physical pages): kind
/// (`MEM_RESERVE`, 64 KiB pages), XMem flags, protection, as it asks
/// (its one call of 23 with these arguments).
const ALIAS_POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

/// Tells `VICTORY_MEM_CENSUS` where the alias pool is ([`ALIAS_POOL`]),
/// when `asked` is its reservation; at most a few dozen calls a run.
fn note_alias_pool(asked: (u32, u64, u32), at: *mut c_void, size: usize) {
    if asked == ALIAS_POOL {
        victory_gpu::mem_census_alias_pool(at as usize, size);
    }
}

/// `VICTORY_MEM_CENSUS`: bytes of the physical pages the title holds;
/// `None` while the page records are locked (never waits).
fn census_physical_bytes() -> Option<u64> {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some((physical.pages.len() * PAGE) as u64)
}

/// Whether reservations of 64 KiB pages are one committed Wine view each,
/// whose pages xmem points at physical pages from the host side. Under Wine every view
/// mapped or unmapped costs time in proportion to the views the process has
/// (some 0.5 ms a call at 75,000 views), a wineserver request, and Wine's
/// one virtual-memory lock, which every `VirtualQuery` and page fault of
/// other threads waits for; the title remaps some 360 pages a frame. With
/// the switch a page changes in one host call (`victory_gpu::host_remap`:
/// `mach_vm_remap` of the section's alias over it, no Wine view, no gap),
/// Wine keeps believing the reservation committed, and the runtime's own
/// questions about it are answered from xmem's table of what each page
/// shows (`victory_core::host_pages`), so is the title's `VirtualQuery`
/// (`kernel`). Needs Wine and a victorymetal.dll with `VM_RemapPages`;
/// checked once with a page of a section of our own before the first such
/// reservation; without either, pages are Wine views as before.
fn host_remap() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let refused = if !on_wine() {
            "needs Wine"
        } else if !victory_gpu::host_remap::available() {
            "victorymetal.dll lacks VM_RemapPages"
        } else {
            match host_remap_probe() {
                Ok(()) => {
                    tracing::info!("xmem: pages of 64 KiB reservations are mapped on the host");
                    return true;
                }
                Err(why) => why,
            }
        };
        tracing::warn!(refused, "xmem: host page mapping off; pages are Wine views");
        false
    });
    *ON
}

/// One page of a section of our own shown through a committed view of our
/// own: the bytes are the section's both ways, and a hole is made again.
fn host_remap_probe() -> Result<(), &'static str> {
    use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
    // SAFETY: a section and its view of our own, released before
    // returning; `probe_shared` reads and writes the page only while it
    // shows the section.
    unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, PAGE as u32, std::ptr::null());
        if section.is_null() {
            return Err("probe section");
        }
        let alias = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
        let result = if alias.Value.is_null() { Err("probe mapping") } else { probe_shared(alias.Value.cast(), 1, true) };
        if !alias.Value.is_null() {
            UnmapViewOfFile(alias);
        }
        CloseHandle(section);
        result
    }
}

/// `copies` committed pages of our own, each shown from the page at `src`
/// in turn: the bytes are the source's both ways and every copy's
/// (`touched`: the source was written before the first copy, so it has
/// a page already), and each is made a hole again; released before
/// returning.
///
/// # Safety
/// `src` is a committed read-write page of ours that nothing else uses.
unsafe fn probe_shared(src: *mut u64, copies: usize, touched: bool) -> Result<(), &'static str> {
    const SEEN: u64 = 0x5ec7_10a5;
    let mut at: Vec<*mut u64> = Vec::with_capacity(copies);
    // SAFETY: reservations of our own, released below; read and written
    // only while they show `src` (the caller's page).
    unsafe {
        for _ in 0..copies {
            let dst = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, std::ptr::null_mut(), 0);
            if dst.is_null() {
                break;
            }
            victory_core::host_pages::own(dst as usize, PAGE);
            at.push(dst.cast());
        }
        let result = (|| {
            if at.len() < copies {
                return Err("probe mapping");
            }
            let first = if touched { SEEN } else { 0 };
            if touched {
                src.add(9).write_volatile(SEEN);
            }
            for (i, &dst) in at.iter().enumerate() {
                let shown = victory_gpu::host_remap::remap(&[host_range(dst as usize, src as usize, PAGE)]).is_ok()
                    && dst.add(9).read_volatile() == first;
                let mark = 0xa11a5 + i as u64;
                if shown {
                    dst.add(10).write_volatile(mark);
                }
                if !shown || src.add(10).read_volatile() != mark || at[..i].iter().any(|&other| other.add(10).read_volatile() != mark) {
                    return Err("probe page not shared");
                }
            }
            for &dst in &at {
                if victory_gpu::host_remap::remap(&[host_range(dst as usize, 0, PAGE)]).is_err() {
                    return Err("probe hole");
                }
            }
            Ok(())
        })();
        for dst in at {
            victory_core::host_pages::disown(dst as usize);
            VirtualFree(dst.cast(), 0, MEM_RELEASE);
        }
        result
    }
}

/// Whether the physical page pool is anonymous memory of ours instead of a
/// section. Under Wine a
/// section is a sparse temporary file: every page the GPU side wires for a
/// no-copy buffer that is not resident is an APFS page-in, which blocks
/// behind a system `sync` of that file (the IOGPU residency-commit hang),
/// and every title write makes a dirty file page that `sync` flushes.
/// Anonymous memory (Wine's `VirtualAlloc` is an anonymous `mmap`) has no
/// file. Only [`host_remap`] can show such pages in title reservations
/// (`mach_vm_remap`, `copy = FALSE`, from the pool's one mapping, which
/// stands in for the section's alias), so the switch needs it, and is
/// refused unless a page of anonymous memory of ours is shared both ways
/// with two copies of it, touched before or not. With it a reservation of
/// A Wine placeholder that pool pages are mapped into is taken over
/// whole as a host-mapped reservation then ([`adopt_placeholder`]): no
/// section to map a Wine view of. DirectStorage writes always go through
/// the pool's mapping. Decided once, at the first reservation of 64 KiB
/// pages or allocation of physical pages, and logged.
fn anon_pool() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let refused = if !host_remap() {
            None
        } else {
            match anon_remap_probe() {
                Ok(()) => {
                    tracing::info!("xmem: physical page pool is anonymous memory, not a section");
                    return true;
                }
                Err(why) => Some(why),
            }
        };
        match refused {
            Some(refused) => tracing::warn!(refused, "xmem: anonymous physical page pool refused; the pool is sections"),
            None => tracing::info!("xmem: physical page pool is sections (anonymous needs host remap)"),
        }
        false
    });
    *ON
}

/// Whether the anonymous pool's sections are Shared Metal placement heaps
/// shown at their aliases (`victory_gpu::metal_pool`): Metal owns the memory, resident from
/// creation, and each section has one buffer over it. Needs [`anon_pool`];
/// brings the Metal device up if it is not yet. Decided once, at the first
/// allocation of physical pages, and logged when the switch is set; refused,
/// the pool is as [`anon_pool`] makes it. Implies [`anon_pool`].
fn metal_pool() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| victory_gpu::metal_pool::decide(anon_pool));
    *ON
}

/// [`probe_shared`] on anonymous memory of ours, as the pool is made: a
/// page never touched first (pool pages usually are not when first
/// shown), then a page written before it is shown twice.
fn anon_remap_probe() -> Result<(), &'static str> {
    let probe = |touched: bool, copies: usize| {
        // SAFETY: a committed page of our own, released before returning.
        unsafe {
            let src = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, std::ptr::null_mut(), 0);
            if src.is_null() {
                return Err("anonymous probe memory");
            }
            let result = probe_shared(src.cast(), copies, touched);
            VirtualFree(src, 0, MEM_RELEASE);
            result
        }
    };
    probe(false, 1).and_then(|()| probe(true, 2))
}

fn host_range(dst: usize, src: usize, len: usize) -> victory_gpu::host_remap::Range {
    victory_gpu::host_remap::Range { dst: dst as u64, src: src as u64, len: len as u64 }
}

/// A reservation of 64 KiB pages for [`host_remap`]: one committed view,
/// unreachable on the host until pages are mapped there. `None` (nothing
/// left behind) if Wine or the host refuses.
///
/// Reserved first, then answered for (all holes, a remappable title
/// reservation), and only then committed in Wine and made unreachable on
/// the host: a probe of the GPU side never meets the range committed in
/// Wine and unknown to us. Between the commit and the remap below, Wine
/// would call it committed read-write while the host shows private pages,
/// and then memory of maximum protection none; a wrapper there (a direct
/// window of a neighbouring range reaching into it) would wrap that.
fn host_reservation(base: *mut c_void, size: usize, mut requirements: MEM_ADDRESS_REQUIREMENTS) -> Option<*mut c_void> {
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    let constrained = base.is_null();
    // SAFETY: as in `XMemVirtualAlloc`; `requirements` outlives the call.
    // No write watch: placeholders are never watched either.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            MEM_RESERVE,
            PAGE_READWRITE,
            if constrained { &mut parameter } else { std::ptr::null_mut() },
            constrained.into(),
        )
    };
    if at.is_null() {
        tracing::warn!(size, error = %std::io::Error::last_os_error(), "xmem: host-mapped reservation refused; a placeholder instead");
        return None;
    }
    victory_core::host_pages::register(Arc::new(victory_core::host_pages::HostPages::new(at as usize, size)));
    victory_gpu::title_memory_reservation(at as usize, size, true);
    // SAFETY: our reservation, whole; nothing maps pages there before this
    // returns, and every question about it is answered from the table.
    let committed = !unsafe { VirtualAlloc(at, size, MEM_COMMIT, PAGE_READWRITE) }.is_null();
    // SAFETY: as above.
    let unreachable = committed && unsafe { victory_gpu::host_remap::remap(&[host_range(at as usize, 0, size)]) }.is_ok();
    if !unreachable {
        tracing::warn!(size, committed, "xmem: host-mapped reservation could not be made unreachable; a placeholder instead");
        // SAFETY: as above.
        victory_gpu::title_memory_release_with(at as usize, || unsafe { VirtualFree(at, 0, MEM_RELEASE) });
        victory_core::host_pages::unregister(at as usize);
        return None;
    }
    victory_core::host_pages::count(victory_core::host_pages::Event::Reservation, 1);
    let (start, len) = super::xmem_commit_range::allocation_range(base as usize, at as usize, size, false);
    let from = start.min(at as usize);
    let to = (start + len).max(at as usize + size);
    victory_gpu::note_memory_changed_range(from, to - from);
    victory_loader::writelog::note(start, len, victory_loader::writelog::Source::XMemVirtualAlloc);
    tracing::debug!(size, at = format_args!("{at:p}"), "XMemVirtualAlloc: host-mapped 64 KiB pages");
    Some(at)
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        // Host-mapped pages are answered from xmem's table (`host_remap`).
        let read = if victory_core::host_pages::find(address as usize).is_some() {
            victory_core::host_pages::virtual_query(address, out.cast(), size)
        } else {
            VirtualQueryEx(process, address, out.cast(), size)
        };
        if read == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            let at = alloc(size, attributes);
            victory_loader::writelog::note(at as usize, size, victory_loader::writelog::Source::XMemAlloc);
            at
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            victory_loader::writelog::note(address as usize, 1, victory_loader::writelog::Source::XMemFree);
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// Reservations made by XMemAllocDefault. Freeing uses the stored kind
/// rather than trusting the attributes supplied to XMemFreeDefault.
static VIRTUAL_BLOCKS: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Default::default);

fn virtual_blocks() -> MutexGuard<'static, HashSet<usize>> {
    VIRTUAL_BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if virtual_block(attributes) {
        let Some(alignment) = virtual_alignment(attributes) else {
            return std::ptr::null_mut();
        };
        let mut flags = GRAPHICS;
        if attributes & ALLOC_32BIT != 0 {
            flags |= ADDRESS_32BIT;
        }
        if alignment > PAGE {
            flags |= ALIGN_2M;
        }
        let mut kind = MEM_RESERVE | MEM_COMMIT;
        if pages_2m(attributes) {
            kind |= PAGES_2M;
        }
        let at = XMemVirtualAlloc(std::ptr::null_mut(), size.max(1), kind, flags, PAGE_READWRITE);
        if !at.is_null() {
            virtual_blocks().insert(at as usize);
        }
        return at;
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, _attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from XMemAllocDefault: a whole reservation,
    // or a header-prefixed block.
    unsafe {
        if virtual_blocks().remove(&(address as usize)) {
            // Only writes into the freed reservation are cancelled.
            let len = reservation_len(address);
            let freed = victory_gpu::title_memory_release_with(address as usize, || {
                let _changing = match len {
                    0 => victory_gpu::title_memory_remapping(),
                    len => victory_gpu::title_memory_remapping_within(address as usize, len),
                };
                victory_loader::writelog::note(address as usize, 1, victory_loader::writelog::Source::XMemVirtualFree);
                let result = VirtualFree(address, 0, MEM_RELEASE);
                victory_gpu::note_memory_changed_range(address as usize, len);
                result
            });
            if freed == 0 {
                virtual_blocks().insert(address as usize);
            }
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// The bytes of the reservation that starts at `base` (0 if none does).
fn reservation_len(base: *mut c_void) -> usize {
    // SAFETY: a pseudo-handle, nothing to close.
    let process = unsafe { GetCurrentProcess() };
    let mut len = 0usize;
    loop {
        // SAFETY: a plain record of integers and pointers.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let at = base.cast::<u8>().wrapping_add(len).cast::<c_void>();
        // SAFETY: the query only fills `info`.
        let filled = unsafe { VirtualQueryEx(process, at, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if filled == 0 || info.AllocationBase != base || info.State == MEM_FREE || info.RegionSize == 0 {
            return len;
        }
        len += info.RegionSize;
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder
// (or, with `host_remap`, the alias's pages shown on the host). With
// `anon_pool` an allocation is anonymous memory, shown only that way.

const PAGE: usize = 64 << 10;

struct Section {
    /// Null for an anonymous pool ([`anon_pool`]): its alias is the memory.
    handle: HANDLE,
    // Every page, guest view and streaming window holds this section by Arc.
    // The last reference transfers the alias mapping to GPU retirement.
    alias_base: usize,
    alias_len: usize,
    alias: Option<View>,
    /// The pages a view of ours (a title view, or the alias for
    /// [`section_window`]) has committed: committed through one view, a
    /// section page is for all of them.
    committed: PageBits,
    windows: Mutex<Vec<Range<usize>>>,
    window_closed: Condvar,
}

// SAFETY: the handle can be shared and windows serialize overlapping access
// through the persistent virtual address; disjoint ranges can stream in parallel.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        let alias = self.alias.take().expect("section owns its alias");
        victory_gpu::title_memory_alias_release(self.alias_base, self.alias_len, move || drop(alias));
        if !self.anonymous() {
            // SAFETY: the alias mapping independently holds the section alive.
            unsafe { CloseHandle(self.handle) };
        }
    }
}

impl Section {
    fn new(handle: HANDLE, size: usize) -> Option<Self> {
        Some(Self::with_alias(handle, View::permanent_alias(handle, size)?))
    }

    /// An anonymous pool ([`anon_pool`]) of `size` bytes, committed whole.
    fn anonymous_pool(size: usize) -> Option<Self> {
        Some(Self::with_alias(std::ptr::null_mut(), View::anon_pool_memory(size)?))
    }

    fn with_alias(handle: HANDLE, alias: View) -> Self {
        let (alias_base, size) = (alias.at.Value as usize, alias.len);
        Self {
            handle,
            alias_base,
            alias_len: size,
            alias: Some(alias),
            committed: PageBits::new(size / PAGE),
            windows: Mutex::new(Vec::new()),
            window_closed: Condvar::new(),
        }
    }

    /// Whether this is an anonymous pool, which no view but its alias shows
    /// except through [`host_remap`].
    fn anonymous(&self) -> bool {
        self.handle.is_null()
    }

    /// What the GPU side's census and guards know this pool by: its handle,
    /// or an anonymous pool's address.
    fn key(&self) -> usize {
        if self.anonymous() { self.alias_base } else { self.handle as usize }
    }

    fn open_window(&self, range: &Range<usize>) {
        let windows = self.windows.lock().unwrap_or_else(|e| e.into_inner());
        self.window_closed
            .wait_while(windows, |active| {
                active.iter().any(|r| r.start < range.end && range.start < r.end)
            })
            .unwrap_or_else(|e| e.into_inner())
            .push(range.clone());
    }

    /// Commits pages `[index, index + n)` through the alias, once, so a
    /// window there ([`section_window`]) can be written. Under Wine the
    /// section is committed whole.
    fn commit_window(&self, index: usize, n: usize) -> bool {
        if on_wine() || self.committed.all(index, n) {
            return true;
        }
        if !commit(self.alias_base + index * PAGE, n * PAGE) {
            return false;
        }
        self.committed.set(index, n);
        true
    }

    fn close_window(&self, range: &Range<usize>) {
        let mut active = self.windows.lock().unwrap_or_else(|e| e.into_inner());
        let index = active.iter().position(|r| r == range).expect("open physical window");
        active.swap_remove(index);
        drop(active);
        self.window_closed.notify_all();
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    numbers: page_numbers::PageNumbers,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each page is shown, by section and index in it.
    shown: HashMap<(usize, usize), Vec<usize>>,
    /// Host-mapped pages ([`host_remap`]) the call under way took away:
    /// made unreachable when it is done ([`settle`]), unless it mapped them
    /// again, so a page it replaces never passes through a hole.
    pending: Vec<(usize, usize)>,
}

impl Slice {
    /// The page `k` pages on, as [`Physical::shown`] names it.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.section) as usize, self.index + k)
    }

    /// Whether this page and the `n - 1` after it were committed through a
    /// view of ours.
    fn committed(&self, n: usize) -> bool {
        self.section.committed.all(self.index, n)
    }

    /// Notes this page and the `n - 1` after it committed.
    fn note_committed(&self, n: usize) {
        self.section.committed.set(self.index, n);
    }
}

/// Whether a page mapping skips the kernel calls that change nothing
/// (`VICTORY_REMAP_LEAN=1`; off by default). From
/// soldsawn/victory-nvidia-8gb 76115359. Each page the title remaps
/// (`map_alias`, some 850 a frame that streams) took up to four calls that
/// each hold the process's address space (under Wine, a wineserver request
/// each): the placeholder split around the range, the view mapped, its
/// pages committed (the view taken away first, in `unmap`). The split fails
/// every time when the placeholder is already the range (as the title's
/// one-page remaps leave it: 10,200 of 10,200 in a measurement), and
/// committing a section page a second time changes nothing. With the switch
/// the view is mapped first and the placeholder split only if that fails,
/// and pages committed once are not committed again. Measured upstream on
/// Windows (i5-12400F), 850 one-page remaps: 5.0 -> 3.0 us a remap alone,
/// 19.9 -> 9.6 us beside a thread asking the write watch of 1 GiB.
/// shortcut: a page the title itself decommits through one of its views
/// (`VirtualFree` with `MEM_DECOMMIT`, passed through to the host) would
/// still be noted committed, and a later view of it would fault on first
/// touch; no title is known to do that with physical pages. (Under Wine
/// sections are committed whole and `commit` asks nothing anyway.)
fn lean_remaps() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_REMAP_LEAN").is_some_and(|v| v == "1"));
    *ON
}

/// Since the start, with [`lean_remaps`]: placeholder splits and commits
/// skipped; logged now and then.
static LEAN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(Default::default);

fn physical() -> MutexGuard<'static, Physical> {
    let _lock = victory_gpu::free_run::xmem::phase(victory_gpu::free_run::xmem::Phase::RecordsLock);
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    let _ours = victory_gpu::free_run::threads::timed(victory_gpu::free_run::threads::Cat::XmemOther);
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0 && n <= page_numbers::MAX_PAGES) else {
        // SAFETY: count was checked above.
        unsafe { count.write(0) };
        return 0;
    };
    let pool = if metal_pool() || anon_pool() { Section::anonymous_pool(size) } else { section_pool(n, flags, size) };
    let Some(section) = pool else {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    };
    let section = Arc::new(section);
    let mut physical = physical();
    let Some(first) = physical.numbers.take(n) else {
        drop(physical);
        // SAFETY: count was checked above. Unpublished section drops outside the lock.
        unsafe { count.write(0) };
        tracing::warn!(n, "XMemAllocatePhysicalPages: out of representable page numbers");
        return 0;
    };
    if !section.anonymous() {
        victory_gpu::title_memory_section(section.handle as usize, size as u64, on_wine());
    }
    for index in 0..n {
        let slice = Slice {
            section: section.clone(),
            index,
        };
        let number = first + index * FRAMES;
        physical.pages.insert(number, slice);
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    1
}

/// [`XMemAllocatePhysicalPages`]' section of `size` bytes for `n` pages.
fn section_pool(n: usize, flags: u64, size: usize) -> Option<Section> {
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        return None;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    let Some(section) = Section::new(handle, size) else {
        // SAFETY: no guest page has been published.
        unsafe { CloseHandle(handle) };
        return None;
    };
    Some(section)
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = page_numbers::FRAMES;
const _: () = assert!(FRAMES == PAGE >> 12);

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    let _ours = victory_gpu::free_run::threads::timed(victory_gpu::free_run::threads::Cat::XmemOther);
    if pages.is_null() {
        return 0;
    }
    let mut released = Vec::new();
    {
        let mut physical = physical();
        for i in 0..n {
            // SAFETY: the title passes `n` page numbers.
            let number = unsafe { *pages.add(i) };
            if let Some(slice) = physical.pages.remove(&number) {
                physical.numbers.release(number);
                if !released.last().is_some_and(|s| Arc::ptr_eq(s, &slice.section)) {
                    released.push(slice.section);
                }
            }
        }
    }
    // A last reference retires the entire section alias.
    drop(released);
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// Anonymous memory of ours ([`View::anon_pool_memory`]), not a view.
    anonymous: bool,
    /// With [`metal_pool`]: the heap the anonymous memory shows, released
    /// after it (`victory_gpu::metal_pool::release`, from [`View`]'s drop).
    metal: Option<victory_gpu::metal_pool::PoolMemory>,
}

// SAFETY: the mapping is owned by the View and Windows allows unmapping
// it from another thread. The owner synchronizes all access before drop.
unsafe impl Send for View {}

/// The address requirements of a pool's alias: at or above 2^40, aligned.
fn alias_requirements(alignment: usize) -> MEM_ADDRESS_REQUIREMENTS {
    MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: (1usize << 40) as *mut c_void,
        Alignment: alignment,
        ..Default::default()
    }
}

impl View {
    /// Where an anonymous pool's pages come from ([`Section::anonymous_pool`]),
    /// the one place that decides it: `len` committed read-write bytes of
    /// anonymous memory (Wine's `VirtualAlloc` is an anonymous `mmap`),
    /// placed as [`View::permanent_alias`] places a section's. Released by
    /// [`View`]'s drop. Every other use of the pool reads its address
    /// (`alias_base`) only. With [`metal_pool`] the allocation shows a new
    /// Metal heap whole before any page of it is published, or stays
    /// anonymous if the heap cannot be made or shown
    /// (`victory_gpu::metal_pool::section`).
    fn anon_pool_memory(len: usize) -> Option<Self> {
        let alloc = |alignment| {
            let mut requirements = alias_requirements(alignment);
            let mut parameter = MEM_EXTENDED_PARAMETER::default();
            parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
            parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
            // SAFETY: a new allocation; the parameter points at
            // `requirements`, which outlives the call.
            unsafe { VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, &mut parameter, 1) }
        };
        let reserve = || {
            let mut at = alloc(16 * MIB);
            if at.is_null() {
                at = alloc(0);
            }
            if at.is_null() {
                tracing::warn!(len, error = %std::io::Error::last_os_error(), "xmem: anonymous page pool allocation failed");
                return None;
            }
            Some(at)
        };
        let (at, metal) = if metal_pool() {
            let release = |at| {
                // SAFETY: an allocation of ours, whole, that nothing has used.
                unsafe { VirtualFree(at, 0, MEM_RELEASE) };
            };
            victory_gpu::metal_pool::section(len, reserve, release, |&at| at as usize)?
        } else {
            (reserve()?, None)
        };
        Some(Self { at: MEMORY_MAPPED_VIEW_ADDRESS { Value: at }, len, anonymous: true, metal })
    }

    fn permanent_alias(handle: HANDLE, len: usize) -> Option<Self> {
        let map = |alignment| {
            let mut requirements = alias_requirements(alignment);
            let mut parameter = MEM_EXTENDED_PARAMETER::default();
            parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
            parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
            // SAFETY: our section and a valid address-requirements record.
            unsafe {
                MapViewOfFile3(
                    handle, GetCurrentProcess(), std::ptr::null(), 0, len, 0,
                    PAGE_READWRITE, &mut parameter, 1,
                )
            }
        };
        let mut at = map(16 * MIB);
        if at.Value.is_null() {
            // Wine implementations need not honour greater-than-page alignment.
            at = map(0);
        }
        if at.Value.is_null() {
            tracing::warn!(len, error = %std::io::Error::last_os_error(), "xmem: permanent section alias mapping failed");
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!(len, "xmem: permanent section aliases active"));
        Some(Self { at, len, anonymous: false, metal: None })
    }

    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            return None;
        }
        let view = View { at, len, anonymous: false, metal: None };
        (commit(at.Value as usize, len) && commit(slice.section.alias_base + slice.index * PAGE, len)).then_some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if self.anonymous {
            // Out of the pool's registry while the address is still ours:
            // once freed, a new section may be made there.
            if let Some(metal) = &self.metal {
                metal.unregister();
            }
            // SAFETY: our allocation, whole.
            unsafe { VirtualFree(self.at.Value, 0, MEM_RELEASE) };
            // The heap goes once nothing holds a clone of its buffer.
            if let Some(metal) = self.metal.take() {
                victory_gpu::metal_pool::release(metal);
            }
            return;
        }
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let physical = physical();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = physical.pages.get(page)?;
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether every page under `[offset, offset + len)` is known (a write that
/// fails with them known is a host failure).
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    runs(pages, offset, len).is_some()
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// Through the section's kept alias ([`section_window`]), or one temporary
/// view per run.
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    if data.is_empty() {
        return true;
    }
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in runs {
        let k = (n * PAGE - within).min(data.len() - done);
        let Some(mut window) = PageWindow::new(slice, n, within, k) else {
            return false;
        };
        window.bytes().copy_from_slice(&data[done..done + k]);
        window.completed(k);
        (within, done) = (0, done + k);
    }
    true
}

/// Project the exact written bytes onto every guest view of the physical pages.
fn written_aliases(physical: &Physical, slice: &Slice, within: usize, len: usize, ranges: &mut Vec<Range<usize>>) {
    let end = within + len;
    for page in within / PAGE..end.div_ceil(PAGE) {
        let start = within.saturating_sub(page * PAGE);
        let stop = (end - page * PAGE).min(PAGE);
        if let Some(aliases) = physical.shown.get(&slice.key(page)) {
            ranges.extend(aliases.iter().map(|&va| va + start..va + stop));
        }
    }
}

fn notify_written(mut ranges: Vec<Range<usize>>, notify: impl Fn(Range<usize>)) {
    ranges.sort_unstable_by_key(|r| r.start);
    let mut pending: Option<Range<usize>> = None;
    for range in ranges {
        if let Some(p) = &mut pending && range.start <= p.end {
            p.end = p.end.max(range.end);
        } else if let Some(p) = pending.replace(range) {
            notify(p);
        }
    }
    if let Some(p) = pending { notify(p); }
}

pub(crate) fn virtual_written(at: usize, len: usize) {
    if len == 0 { return; }
    let end = at + len;
    let mut ranges = vec![at..end];
    {
        let physical = physical();
        let first = physical.views.range(..=at).next_back().map_or(at, |(&base, _)| base);
        for (&base, (size, slice)) in physical.views.range(first..end) {
            let start = at.max(base);
            let stop = end.min(base + size);
            if start < stop {
                written_aliases(&physical, slice, start - base, stop - start, &mut ranges);
            }
        }
    }
    notify_written(ranges, |r| victory_gpu::resource::streamed_texture_bytes_written(r.start, r.len()));
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    temporary: Option<View>,
    range: Range<usize>,
    slice: Slice,
    written: Option<usize>,
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        if self.temporary.is_none() {
            self.slice.section.close_window(&self.range);
        }
        // A failed decoder may have touched its output. Preserve the buffer write-watch
        // notification then, and send Metal a generation only for a completed prefix.
        let len = self.written.unwrap_or(self.range.len());
        if len == 0 { return; }
        let mut ranges = Vec::new();
        written_aliases(&physical(), &self.slice, self.range.start % PAGE, len, &mut ranges);
        notify_written(ranges, |r| {
            victory_gpu::kernel_will_write(r.start, r.len());
            if self.written.is_some() { victory_gpu::resource::streamed_texture_bytes_written(r.start, r.len()); }
        });
    }
}

// DirectStorage writes go through each section's kept alias (a view of the
// whole section, mapped once when it is made) instead of a view mapped,
// committed and unmapped for every write, as before. From
// AnyXboxX (`xmem.rs` `Section::window`): every write mapped a view of its
// pages, committed it, faulted each of its 4 KiB pages in and unmapped it
// again (a TLB shootdown on every core), all of it under the process's one
// address-space lock, with 24 workers, the title's own mapping calls (about
// 100,000 views of one page) and our guards asking for the same lock. Under
// Wine each map and unmap is a wineserver request besides. The alias's pages
// are committed once each ([`Section::commit_window`]), so the window costs
// that once per page. Before, only Wine used the alias; on Windows the
// pages it shows were not committed unless a title view had committed them.
// shortcut: a page the title decommits through one of its views would
// still be noted committed (as with [`lean_remaps`]); no title is known to.

impl PageWindow {
    fn new(slice: Slice, pages: usize, within: usize, len: usize) -> Option<Self> {
        let (temporary, start) = if slice.section.commit_window(slice.index, pages) {
            let start = slice.index * PAGE + within;
            slice.section.open_window(&(start..start + len));
            (None, start)
        } else {
            (Some(View::map(&slice, pages)?), within)
        };
        Some(Self { temporary, range: start..start + len, slice, written: None })
    }

    pub(crate) fn completed(&mut self, bytes: usize) {
        assert!(bytes <= self.range.len());
        self.written = Some(bytes);
    }

    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        if let Some(view) = &mut self.temporary {
            return &mut view.bytes()[self.range.clone()];
        }
        // SAFETY: the permanent alias is committed and the byte range is
        // excluded from other streaming windows at this virtual address.
        unsafe {
            std::slice::from_raw_parts_mut(
                (self.slice.section.alias_base as *mut u8).add(self.range.start),
                self.range.len(),
            )
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    if len == 0 {
        return None;
    }
    let mut runs = runs(pages, offset, len)?;
    if runs.len() != 1 {
        return None;
    }
    let (slice, n) = runs.pop()?;
    PageWindow::new(slice, n, offset % PAGE, len)
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let _ours = victory_gpu::free_run::threads::timed(victory_gpu::free_run::threads::Cat::XmemMap);
    if n == 0 {
        return address;
    }
    let _call = victory_gpu::free_run::xmem::call(victory_gpu::free_run::xmem::Kind::Map);
    victory_gpu::free_run::xmem::pages(victory_gpu::free_run::xmem::Kind::Map, n);
    let base = address as usize;
    let Some(len) = n.checked_mul(PAGE).filter(|&len| base.checked_add(len).is_some()) else {
        return std::ptr::null_mut();
    };
    let mut physical = physical();
    if !pages.is_null() {
        // SAFETY: the title passes `n` page numbers.
        let mapped = unsafe { std::slice::from_raw_parts(pages, n) };
        if mapped.iter().zip((base..).step_by(PAGE)).all(|(page, at)| {
            physical
                .pages
                .get(page)
                .is_some_and(|slice| shows(&physical, at, slice))
        }) {
            return address;
        }
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`).
    let _changing = changing_views(&physical, base, len);
    let mapped = map_physical(&mut physical, base, len, n, pages);
    settle(&mut physical);
    if mapped { address } else { std::ptr::null_mut() }
}

/// [`XMemMapPhysicalPages`] with the records and the mapping gate held.
fn map_physical(physical: &mut Physical, base: usize, len: usize, n: usize, pages: *const usize) -> bool {
    if !unmap(physical, base, len) {
        return false;
    }
    if pages.is_null() {
        return true;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut i = 0;
    while i < n {
        let Some(first) = physical.pages.get(&pages[i]).cloned() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return false;
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(physical, base + i * PAGE, run * PAGE, first) {
            return false;
        }
        i += run;
    }
    true
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear). Only adjacent clears are
/// batched: later remapping one page must not unmap its neighbours.
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    let _ours = victory_gpu::free_run::threads::timed(victory_gpu::free_run::threads::Cat::XmemMap);
    if addresses.is_null() {
        return 0;
    }
    let _call = victory_gpu::free_run::xmem::call(victory_gpu::free_run::xmem::Kind::Scatter);
    victory_gpu::free_run::xmem::pages(victory_gpu::free_run::xmem::Kind::Scatter, n);
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let addresses = unsafe { std::slice::from_raw_parts(addresses, n) };
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) });
    let page_at = |i| pages.map_or(0, |p| p[i]);
    let mut physical = physical();
    let mut i = 0;
    while i < n {
        let base = addresses[i] as usize;
        let Some(mut end) = base.checked_add(PAGE).filter(|_| base != 0) else {
            return 0;
        };
        let page = page_at(i);
        let mut run = i + 1;
        while page == 0 && run < n && addresses[run] as usize == end && page_at(run) == 0 {
            let Some(next) = end.checked_add(PAGE) else { break };
            end = next;
            run += 1;
        }
        let len = end - base;
        let _changing = changing_views(&physical, base, len);
        let mapped = unmap(&mut physical, base, len)
            && (page == 0
                || match physical.pages.get(&page).cloned() {
                    Some(slice) => map(&mut physical, base, PAGE, slice),
                    None => {
                        tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                        false
                    }
                });
        settle(&mut physical);
        if !mapped {
            return 0;
        }
        i = run;
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let _call = victory_gpu::free_run::xmem::call(victory_gpu::free_run::xmem::Kind::Alias);
    victory_gpu::free_run::xmem::pages(victory_gpu::free_run::xmem::Kind::Alias, (len / PAGE as u64) as usize);
    let mut physical = physical();
    log_view_census(&physical);
    map_alias_in(&mut physical, to, from, len)
}

/// `VICTORY_VM_CENSUS=1`: every 256th page-mapping call, how many views
/// title memory holds and how many could be one view with a neighbour
/// (consecutive addresses showing consecutive pages of one section).
/// Wine's view calls cost time in proportion to the views a process has.
fn log_view_census(physical: &Physical) {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_VM_CENSUS").is_some_and(|v| v == "1"));
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !*ON || !CALLS.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        return;
    }
    let start = std::time::Instant::now();
    let (mut pages, mut single, mut mergeable, mut chains) = (0usize, 0usize, 0usize, 0usize);
    let mut sections = std::collections::HashSet::new();
    let mut previous: Option<(usize, usize, usize, usize)> = None;
    for (&at, (len, slice)) in &physical.views {
        let section = Arc::as_ptr(&slice.section) as usize;
        sections.insert(section);
        pages += len / PAGE;
        single += usize::from(*len == PAGE);
        let joins = previous.is_some_and(|(end, s, index, _)| end == at && s == section && index == slice.index);
        if joins { mergeable += 1 } else { chains += 1 }
        previous = Some((at + len, section, slice.index + len / PAGE, 0));
    }
    let shared = physical.shown.values().filter(|at| at.len() > 1).count();
    // Records of pages a host-mapped reservation shows are not Wine views.
    let host_views = physical.views.keys().filter(|&&at| victory_core::host_pages::find(at).is_some()).count();
    let [refused_hole, guest_rewraps, title_protect, title_alloc, reservations, remaps_refused] = victory_core::host_pages::events();
    let (heaps, heap_fallbacks) = victory_gpu::metal_pool::census();
    tracing::info!(
        views = physical.views.len(), wine_views = physical.views.len() - host_views, pages, single_page_views = single, mergeable_neighbours = mergeable,
        views_if_merged = chains, sections = sections.len(), pages_shown_twice = shared,
        partial_unmaps = PARTIAL[0].load(Ordering::Relaxed), outside_pages_through_gap = PARTIAL[1].load(Ordering::Relaxed),
        host_pages_mapped = HOST_STATS[0].load(Ordering::Relaxed), host_pages_unmapped = HOST_STATS[1].load(Ordering::Relaxed),
        host_calls = HOST_STATS[2].load(Ordering::Relaxed), host_reservations = reservations, host_remaps_refused = remaps_refused,
        wraps_refused_host_hole = refused_hole, guest_rewraps_host = guest_rewraps,
        title_protect_host = title_protect, title_alloc_host = title_alloc,
        pool_wine_view_adopted = POOL_WINE_VIEWS[0].load(Ordering::Relaxed), pool_wine_view_refused = POOL_WINE_VIEWS[1].load(Ordering::Relaxed),
        metal_pool_sections = heaps.live_sections, metal_pool_bytes = heaps.live_bytes, metal_pool_made = heaps.made,
        metal_pool_create_us = heaps.create_us, metal_pool_commit_us = heaps.commit_us, metal_pool_fallbacks = %heap_fallbacks,
        metal_pool_released = heaps.released, metal_pool_lingering = heaps.lingering,
        census_us = start.elapsed().as_micros() as u64,
        "xmem view census"
    );
}

/// [`map_alias`] for every mapping `body` asks for
/// (`VICTORY_REMAP_BATCH=1`, `victory_gpu`'s `copy_page_mappings`). From
/// cocainebunnylaboratories/cblvictoryvi dab3f08: the body's mappings are
/// gathered first with no lock held, planned into groups of at most
/// [`GROUP`](super::xmem_alias_groups::GROUP) pages that do not depend on each other, also without the locks
/// ([`alias_groups`]), and each group is then done with the page records and
/// title memory held still once around it: a read of title memory in place
/// waits for a group once, not page by page, and never for more than a
/// group (DirectStorage workers' looks at the page table get in between).
/// In a group, each run of consecutive destinations is unmapped once, then
/// mapped page by page. The records are taken first, as [`map_alias`] takes
/// them, so the order of the two locks stays the same everywhere. One
/// thread does it all: cblvictoryvi's side-by-side mapping threads
/// (`VICTORY_MAP_THREADS`) are not taken, since wineserver serializes
/// their calls and its own measurements found 16 of them slower.
pub fn map_aliases(body: &mut dyn FnMut(&mut dyn FnMut(u64, u64, u64) -> bool) -> bool) -> bool {
    let mut ranges = Vec::new();
    let asked = body(&mut |to, from, len| {
        ranges.push((to, from, len));
        true
    });
    asked & map_ranges(&ranges)
}

/// See [`map_aliases`]; false if a mapping failed.
fn map_ranges(ranges: &[(u64, u64, u64)]) -> bool {
    let _call = victory_gpu::free_run::xmem::call(victory_gpu::free_run::xmem::Kind::Alias);
    victory_gpu::free_run::xmem::pages(victory_gpu::free_run::xmem::Kind::Alias, ranges.iter().map(|r| (r.2 / PAGE as u64) as usize).sum());
    log_view_census(&physical());
    if !aligned(ranges, PAGE) {
        // Page by page as `map_alias` does, which fails what is unaligned.
        let mut physical = physical();
        let _held = {
            let _gate = victory_gpu::free_run::xmem::phase(victory_gpu::free_run::xmem::Phase::Gate);
            victory_gpu::title_memory_remapping_batch()
        };
        return ranges
            .iter()
            .fold(true, |ok, &(to, from, len)| map_alias_in(&mut physical, to, from, len) & ok);
    }
    let mut ok = true;
    alias_groups(ranges, PAGE, |group| {
        ok &= map_group(&mut physical(), group);
    });
    ok
}

/// One group of [`alias_groups`]: each page's address and the address whose
/// page it is to show (`None`: unmapped). What each is to show is looked up
/// before any of them changes, which the group allows; a page that shows it
/// already is left alone, and a source that shows no page unmaps its
/// destination and fails it, as in [`map_alias`].
fn map_group(physical: &mut Physical, group: &[(usize, Option<usize>)]) -> bool {
    let mut ok = true;
    let mut wanted: Vec<(usize, Option<Slice>)> = Vec::with_capacity(group.len());
    // `VICTORY_REMAP_BATCH_VERIFY=1`: what each page is to show, checked
    // once the group is mapped (under the same records lock).
    let mut expected: Vec<(usize, Option<(usize, usize)>)> = Vec::new();
    let lookups = LookupCensus::start();
    for &(to, from) in group {
        let source = from.and_then(|from| view_at(physical, from));
        if batch_verify() { expected.push((to, source.map(|(s, k)| s.key(k)))); }
        ok &= from.is_none() || source.is_some();
        let dest = view_at(physical, to);
        if source.map(|(s, k)| s.key(k)) == dest.map(|(s, k)| s.key(k)) {
            continue;
        }
        wanted.push((to, source.map(|(s, k)| Slice { section: s.section.clone(), index: s.index + k })));
    }
    lookups.done(2 * group.len());
    if wanted.is_empty() { return ok; }
    wanted.sort_unstable_by_key(|&(to, _)| to);
    // Only changed pages enter the mapping gate. A redundant batch must
    // not advance shard generations and invalidate readers' cached windows.
    let base = wanted[0].0;
    let end = wanted.last().unwrap().0 + PAGE;
    let (lo, hi) = changing_view_bounds(physical, base, end - base);
    let _held = victory_gpu::title_memory_remapping_batch_range(lo, hi - lo);
    let mut at = 0;
    while at < wanted.len() {
        let run = 1 + wanted[at + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(&(to, _), k)| to == wanted[at].0 + k * PAGE)
            .count();
        let (base, len) = (wanted[at].0, run * PAGE);
        // As in `XMemMapPhysicalPages`: no read in place meets the gap.
        let _changing = changing_views(physical, base, len);
        if unmap(physical, base, len) {
            for (to, slice) in &mut wanted[at..at + run] {
                if let Some(slice) = slice.take() {
                    ok &= map(physical, *to, PAGE, slice);
                }
            }
        } else {
            ok = false;
        }
        settle(physical);
        at += run;
    }
    verify_group(physical, &expected);
    ok
}

/// Checks pages of `VICTORY_REMAP_BATCH=1` against what the batch asked
/// (`VICTORY_REMAP_BATCH_VERIFY=1`, off by default): every page of a group
/// shows the page its source showed when the group began, or nothing for
/// an unmapped or missing source. Counts groups, pages and mismatches.
fn batch_verify() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_REMAP_BATCH_VERIFY").is_some_and(|v| v == "1");
        if on { tracing::info!("xmem: page-mapping batches are checked page by page (VICTORY_REMAP_BATCH_VERIFY=1)"); }
        on
    });
    *ON
}

fn verify_group(physical: &Physical, expected: &[(usize, Option<(usize, usize)>)]) {
    static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    if expected.is_empty() { return; }
    let mut mismatches = 0;
    for &(to, want) in expected {
        let shown = view_at(physical, to).map(|(s, k)| s.key(k));
        if shown != want {
            mismatches += 1;
            if COUNTS[2].load(Ordering::Relaxed) + mismatches <= 16 {
                tracing::warn!(to = format_args!("{to:#x}"), ?want, ?shown, "xmem batch verify: a page shows something else than its batch asked");
            }
        }
    }
    let groups = COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let pages = COUNTS[1].fetch_add(expected.len() as u64, Ordering::Relaxed) + expected.len() as u64;
    let total = COUNTS[2].fetch_add(mismatches, Ordering::Relaxed) + mismatches;
    if groups.is_power_of_two() || groups.is_multiple_of(1024) {
        tracing::info!(groups, pages, mismatches = total, "xmem batch verify (since the start)");
    }
}

fn map_alias_in(physical: &mut Physical, to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    if len == 0 {
        return true;
    }
    if to.checked_add(len).is_none() || from.checked_add(len).is_none() {
        return false;
    }
    let lookups = LookupCensus::start();
    let mut looked = 0;
    let shown = from != 0
        && if range_walk() {
            let mut dests = view_walk(physical, to, len);
            view_walk(physical, from, len).all(|source| {
                looked += 2;
                let dest = dests.next().flatten();
                source.zip(dest).is_some_and(|((s, k), (d, j))| s.key(k) == d.key(j))
            })
        } else {
            (0..len).step_by(PAGE).all(|k| {
                looked += 2;
                slice_at(physical, from + k).is_some_and(|slice| shows(physical, to + k, &slice))
            })
        };
    lookups.done(looked);
    if shown {
        return true;
    }
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let _changing = changing_views(physical, to, len);
    let mapped = alias_pages(physical, to, from, len);
    settle(physical);
    mapped
}

/// [`map_alias_in`] with the records and the mapping gate held.
fn alias_pages(physical: &mut Physical, to: usize, from: usize, len: usize) -> bool {
    if !unmap(physical, to, len) {
        return false;
    }
    if from == 0 {
        return true;
    }
    // What each page is to show, up to the first source page that shows
    // none (mapped, as before, then the call fails).
    let mut slices = Vec::with_capacity(len / PAGE);
    let lookups = LookupCensus::start();
    if range_walk() {
        for source in view_walk(physical, from, len) {
            let Some((s, k)) = source else { break };
            slices.push(Slice { section: s.section.clone(), index: s.index + k });
        }
    } else {
        for k in (0..len).step_by(PAGE) {
            match slice_at(physical, from + k) {
                Some(slice) => slices.push(slice),
                None => break,
            }
        }
    }
    lookups.done(slices.len() + usize::from(slices.len() < len / PAGE));
    let complete = slices.len() == len / PAGE;
    let mut k = 0;
    while k < slices.len() {
        let first = &slices[k];
        let run = 1 + slices[k + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(s, j)| Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + j)
            .count();
        let base = to + k * PAGE;
        if run > 1 && map_run(physical, base, run, first.clone()) {
            k += run;
            continue;
        }
        for j in 0..run {
            if !map(physical, base + j * PAGE, PAGE, slices[k + j].clone()) {
                return false;
            }
        }
        k += run;
    }
    complete
}

// Consecutive pages of one section that a page-mapping call puts at
// consecutive addresses become one view. Wine's view calls cost time in
// proportion to the views the process has, and the title's page copies would
// otherwise leave one view per 64 KiB page.

/// Maps `pages` pages of `slice` as one view at `base`, joining the
/// placeholders that the unmapped single-page views left there first.
/// False, with the range left as placeholders, if Wine or Windows refuses.
fn map_run(physical: &mut Physical, base: usize, pages: usize, slice: Slice) -> bool {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    let len = pages * PAGE;
    if host_table(base, len).is_some() {
        return map_view(physical, base, len, slice, true);
    }
    // SAFETY: joins whole placeholders lying exactly in the range; refuses
    // (changing nothing) otherwise, e.g. when it is one placeholder already.
    unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) };
    let mapped = map_view(physical, base, len, slice, false);
    static RUNS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let n = RUNS[usize::from(!mapped)].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(mapped, n, pages, "XMem page run mapped as one view");
    }
    mapped
}

/// `VICTORY_XMEM_RANGE_WALK=1` (off by default): a page-mapping call finds
/// what each page of a range shows by one walk of the views
/// ([`view_walk`]) instead of a lookup per page ([`view_at`]). From
/// Aoody743/MetalVI@6b51407 (BareMetalVI@0bc2b987, GPL-3.0), adapted to
/// this view table.
fn range_walk() -> bool {
    // `VICTORY_AB` may switch it at 3D presents.
    if let Some(value) = victory_gpu::ab::xmem_range_walk() {
        return value == "1";
    }
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_XMEM_RANGE_WALK").is_some_and(|v| v == "1");
        if on { tracing::info!("xmem: page-mapping calls walk the views of a range once (VICTORY_XMEM_RANGE_WALK=1)"); }
        on
    });
    *ON
}

/// What each page of `[at, at + len)` shows, in page order, as [`view_at`]
/// gives it page by page: one lookup, then one pass over the views the
/// range meets (views do not overlap).
fn view_walk(physical: &Physical, at: usize, len: usize) -> impl Iterator<Item = Option<(&Slice, usize)>> {
    let first = physical.views.range(..=at).next_back().map_or(at, |(&base, _)| base);
    let mut views = physical.views.range(first..at.saturating_add(len)).peekable();
    (0..len).step_by(PAGE).map(move |k| {
        let page = at + k;
        while let Some(&(&base, view)) = views.peek() {
            if base + view.0 > page { break; }
            views.next();
        }
        views.peek().copied().filter(|&(&base, _)| base <= page).map(|(&base, view)| (&view.1, (page - base) / PAGE))
    })
}

/// A loop of per-page [`view_at`] lookups, timed for
/// `victory_gpu::up_census` (`VICTORY_METAL_FRAME_PROFILE=1`; inert off).
/// With `VICTORY_METAL_CLOCK_DIET=1` the loops are counted, not timed.
struct LookupCensus(Option<Option<std::time::Instant>>);

impl LookupCensus {
    fn start() -> Self {
        Self(victory_gpu::up_census::enabled().then(|| victory_gpu::clock_diet::start(true)))
    }

    /// The loop is done after `lookups` lookups.
    fn done(self, lookups: usize) {
        use victory_gpu::up_census::{Count, add};
        let Some(started) = self.0 else { return };
        add(Count::XmemLoops, 1);
        add(Count::XmemLookups, lookups as u64);
        if let Some(started) = started { add(Count::XmemLookupNs, started.elapsed().as_nanos() as u64); }
    }
}

/// The page a title view shows at `at`, if any.
fn view_at(physical: &Physical, at: usize) -> Option<(&Slice, usize)> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| (s, (at - base) / PAGE))
}

fn slice_at(physical: &Physical, at: usize) -> Option<Slice> {
    view_at(physical, at).map(|(s, k)| Slice { section: s.section.clone(), index: s.index + k })
}

/// Whether a title view shows `slice` at `at` already. Mapping it there
/// again would change nothing, and would cost an unmap and a map, which
/// under Wine each hold the process's one virtual-memory lock across a
/// wineserver request: every page fault and protection change on other
/// threads waits for them (#50).
fn shows(physical: &Physical, at: usize, slice: &Slice) -> bool {
    view_at(physical, at).is_some_and(|(s, k)| s.key(k) == slice.key(0))
}

/// A partial unmap temporarily removes both end views in their entirety.
/// Hold their ranges as well as the requested range until they are rebuilt.
fn changing_views(physical: &Physical, base: usize, len: usize) -> victory_gpu::Remapping {
    let (lo, hi) = changing_view_bounds(physical, base, len);
    let _gate = victory_gpu::free_run::xmem::phase(victory_gpu::free_run::xmem::Phase::Gate);
    victory_gpu::title_memory_remapping_range(lo, hi - lo)
}

fn changing_view_bounds(physical: &Physical, base: usize, len: usize) -> (usize, usize) {
    let end = base + len;
    let containing = |address: usize| {
        physical.views.range(..=address).next_back().and_then(|(&at, &(bytes, _))| {
            let stop = at + bytes;
            (address < stop).then_some((at, stop))
        })
    };
    let (lo, hi) = if len == 0 {
        (base, end)
    } else {
        (
            containing(base).map_or(base, |(at, _)| at),
            containing(end - 1).map_or(end, |(_, stop)| stop),
        )
    };
    (lo, hi)
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    map_view(physical, base, len, slice, true)
}

/// [`map`]; `report` warns of a refused mapping.
fn map_view(physical: &mut Physical, base: usize, len: usize, slice: Slice, report: bool) -> bool {
    if let Some(table) = host_table(base, len) {
        return host_map(physical, &table, base, len, slice);
    }
    if slice.section.anonymous() {
        return match adopt_placeholder(base, len) {
            Some(table) => host_map(physical, &table, base, len, slice),
            None => false,
        };
    }
    let lean = lean_remaps();
    // SAFETY: maps the section in place of the placeholder that is exactly
    // the range (failing, and changing nothing, if it is not).
    let map_view = || unsafe {
        MapViewOfFile3(
            slice.section.handle,
            GetCurrentProcess(),
            base as *const c_void,
            (slice.index * PAGE) as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    // SAFETY: splits the placeholder around the range (failing harmlessly
    // when the range is the whole placeholder); acts only on placeholders.
    let split = || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        );
    };
    let view = if lean {
        // The view first: the placeholder is usually the range already.
        let view = map_view();
        if view.Value as usize == base {
            LEAN[0].fetch_add(1, Ordering::Relaxed);
            view
        } else {
            split();
            map_view()
        }
    } else {
        split();
        map_view()
    };
    if view.Value as usize != base {
        if report {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "mapping physical pages failed (not a placeholder?)"
            );
        }
        return false;
    }
    let pages = len.div_ceil(PAGE);
    if lean && slice.committed(pages) {
        let skipped = LEAN[1].fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_multiple_of(1 << 16) {
            tracing::info!(
                splits_skipped = LEAN[0].load(Ordering::Relaxed),
                commits_skipped = skipped,
                "page mappings without the kernel calls that change nothing (VICTORY_REMAP_LEAN=1), since the start"
            );
        }
    } else {
        if !commit(base, len) || !commit(slice.section.alias_base + slice.index * PAGE, len) {
            // SAFETY: the view just mapped, back to a placeholder.
            unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
            return false;
        }
        // For lean remaps and for the section window alike.
        slice.note_committed(pages);
    }
    shown_at(physical, base, len, slice);
    true
}

/// Tells the GPU side and our records that `[base, base + len)` shows
/// `slice` and the slices after it now.
fn shown_at(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.key(), (slice.index * PAGE) as u64);
    victory_gpu::title_memory_alias_view(base, len, slice.section.alias_base, slice.section.alias_len, slice.index * PAGE);
    for k in 0..len / PAGE {
        let shown = physical.shown.entry(slice.key(k)).or_default();
        shown.push(base + k * PAGE);
    }
    physical.views.insert(base, (len, slice));
}

/// The table of the host-mapped reservation ([`host_remap`]) that holds
/// `[base, base + len)`, if one does. A range that starts in one and runs
/// past it is left to Wine, which refuses it (no placeholder there).
fn host_table(base: usize, len: usize) -> Option<Arc<victory_core::host_pages::HostPages>> {
    let table = victory_core::host_pages::find(base)?;
    if base.checked_add(len).is_none_or(|end| end > table.end()) {
        tracing::warn!(address = format_args!("{base:#x}"), len, reservation = format_args!("{:#x}", table.base()),
            "xmem: a page mapping runs past its host-mapped reservation");
        return None;
    }
    Some(table)
}

/// With [`anon_pool`]: Wine placeholders taken over for pool pages, and
/// pool pages refused a mapping there (`pool_wine_view_refused`); in the
/// view census.
static POOL_WINE_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Takes the Wine placeholder holding `[base, base + len)` over whole as a
/// host-mapped reservation ([`host_reservation`]'s state: committed in
/// Wine, all holes on the host, answered for by its table), for pages of
/// an anonymous pool, which no Wine view can show. The placeholder is
/// split around nothing first: a run `map_run` joined, or a piece the
/// title split off, is taken as it is. `None`, logged and counted, if the
/// range is not in one placeholder of 64 KiB pages or Wine refuses it.
/// Under the page records and the mapping gate.
fn adopt_placeholder(base: usize, len: usize) -> Option<Arc<victory_core::host_pages::HostPages>> {
    // SAFETY: a pseudo-handle, nothing to close.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: plain data, filled by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: the query only fills `info`.
    let queried = unsafe { VirtualQueryEx(process, base as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
    let (piece, piece_len) = (info.BaseAddress as usize, info.RegionSize);
    let refuse = |why: &str| {
        let n = POOL_WINE_VIEWS[1].fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!(address = format_args!("{base:#x}"), len, why, piece = format_args!("{piece:#x}"), piece_len,
            allocation = format_args!("{:p}", info.AllocationBase), state = format_args!("{:#x}", info.State), kind = format_args!("{:#x}", info.Type),
            pool_wine_view_refused = n, "xmem: anonymous pool pages refused a Wine view");
        None
    };
    let fits = queried
        && info.State == MEM_RESERVE
        && piece.is_multiple_of(PAGE)
        && piece_len.is_multiple_of(PAGE)
        && piece <= base
        && base.checked_add(len).is_some_and(|end| end <= piece + piece_len);
    if !fits {
        return refuse("not one reserved region of 64 KiB pages");
    }
    let table = Arc::new(victory_core::host_pages::HostPages::new(piece, piece_len));
    // Answered for (all holes) before Wine commits it, as in `host_reservation`.
    victory_core::host_pages::register(table.clone());
    // SAFETY: the placeholder piece, whole; Wine refuses (changing nothing)
    // if it is not exactly a placeholder.
    let replaced = unsafe {
        VirtualAlloc2(process, piece as *const c_void, piece_len, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
    } as usize == piece;
    if !replaced {
        victory_core::host_pages::unregister(piece);
        return refuse("Wine refused to replace the placeholder");
    }
    // SAFETY: our reservation now, whole; nothing shows pages there yet.
    // Once replaced it cannot be a placeholder again: what fails below
    // leaves it to the table (holes), refused.
    let committed = !unsafe { VirtualAlloc(piece as *const c_void, piece_len, MEM_COMMIT, PAGE_READWRITE) }.is_null();
    // SAFETY: as above.
    if !committed || unsafe { victory_gpu::host_remap::remap(&[host_range(piece, 0, piece_len)]) }.is_err() {
        return refuse(if committed { "could not be made unreachable" } else { "Wine refused to commit it" });
    }
    let n = POOL_WINE_VIEWS[0].fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(address = format_args!("{base:#x}"), len, piece = format_args!("{piece:#x}"), piece_len,
        allocation = format_args!("{:p}", info.AllocationBase), adopted = n,
        "xmem: a Wine placeholder taken over for anonymous pool pages");
    Some(table)
}

/// [`map_view`] in a host-mapped reservation: the pages show `slice` and
/// the slices after it in one replacement each, whatever they showed, with
/// no gap; then as with a view.
fn host_map(physical: &mut Physical, table: &victory_core::host_pages::HostPages, base: usize, len: usize, slice: Slice) -> bool {
    let source = slice.section.alias_base + slice.index * PAGE;
    // SAFETY: a range of a reservation of ours that only xmem maps, under
    // its records and the mapping gate; the source is the section's alias,
    // mapped while the section lives (which `slice` holds).
    let remapped = {
        let _host = victory_gpu::free_run::xmem::phase(victory_gpu::free_run::xmem::Phase::Host);
        // SAFETY: see above.
        unsafe { victory_gpu::host_remap::remap(&[host_range(base, source, len)]) }
    };
    if let Err(failed) = remapped {
        tracing::warn!(address = format_args!("{base:#x}"), len, ?failed, "mapping physical pages on the host failed");
        return false;
    }
    HOST_STATS[0].fetch_add((len / PAGE) as u64, Ordering::Relaxed);
    HOST_STATS[2].fetch_add(1, Ordering::Relaxed);
    table.set_mapped(base, len, source);
    slice.note_committed(len.div_ceil(PAGE));
    shown_at(physical, base, len, slice);
    true
}

/// Since the start, with [`host_remap`]: pages mapped, pages made
/// unreachable, host calls; in the view census.
static HOST_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the start, in Wine views: views partly unmapped, and their pages
/// outside the request that passed through the gap while what stays of
/// them was mapped again; in the view census. A view of several pages
/// (`map_run`) partly unmapped takes pages the title did not name away for
/// a moment, which work in flight on the GPU may still read.
static PARTIAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Ends a call that changed host-mapped pages ([`Physical::pending`]):
/// what it took away and did not map again becomes unreachable, in one
/// host call. Called before the call lets the mapping gate go.
fn settle(physical: &mut Physical) {
    if physical.pending.is_empty() {
        return;
    }
    let pending = std::mem::take(&mut physical.pending);
    let mut ranges = Vec::new();
    let mut at = 0;
    while at < pending.len() {
        let Some(table) = victory_core::host_pages::find(pending[at].0) else {
            at += 1;
            continue;
        };
        let n = pending[at..].iter().take_while(|&&(start, _)| table.contains(start)).count();
        ranges.extend(table.holes(&pending[at..at + n]).into_iter().map(|(start, len)| host_range(start, 0, len)));
        at += n;
    }
    // SAFETY: pages of reservations of ours that show nothing in the
    // table; under the records and the mapping gate.
    let remapped = {
        let _host = victory_gpu::free_run::xmem::phase(victory_gpu::free_run::xmem::Phase::Host);
        // SAFETY: see above.
        unsafe { victory_gpu::host_remap::remap(&ranges) }
    };
    match remapped {
        Ok(()) => {
            HOST_STATS[1].fetch_add(ranges.iter().map(|r| r.len / PAGE as u64).sum(), Ordering::Relaxed);
            HOST_STATS[2].fetch_add(u64::from(!ranges.is_empty()), Ordering::Relaxed);
        }
        // The pages still show what they showed: readers skip them (the
        // table says holes); the title reads old bytes instead of faulting.
        Err(failed) => tracing::warn!(?failed, ranges = ranges.len(), "unmapping physical pages on the host failed"),
    }
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        victory_gpu::note_memory_changed_range(base, len);
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "committing physical pages failed");
    }
    false
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) -> bool {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return true;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        victory_gpu::title_memory_remapped(at, size);
        if let Some(table) = host_table(at, size) {
            forget_shown(physical, at, size, &slice);
            // Only the pages asked for change on the host, once the call is
            // done (`settle`); what stays of the view shows what it showed.
            let (lo, hi) = (at.max(base), (at + size).min(end));
            table.set_hole(lo, hi - lo);
            physical.pending.push((lo, hi - lo));
            if at < base {
                shown_at(physical, at, base - at, slice.clone());
            }
            if at + size > end {
                let index = slice.index + (end - at) / PAGE;
                shown_at(physical, end, at + size - end, Slice { index, ..slice });
            }
            continue;
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let unmapped = unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void },
                MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if unmapped == 0 {
            let offset = slice.index * PAGE;
            victory_gpu::title_memory_view(at, size, slice.section.key(), offset as u64);
            victory_gpu::title_memory_alias_view(at, size, slice.section.alias_base, slice.section.alias_len, offset);
            physical.views.insert(at, (size, slice));
            tracing::warn!(at, size, error = %std::io::Error::last_os_error(), "unmapping physical pages failed");
            return false;
        }
        forget_shown(physical, at, size, &slice);
        if at < base || at + size > end {
            PARTIAL[0].fetch_add(1, Ordering::Relaxed);
            PARTIAL[1].fetch_add(((base.saturating_sub(at) + (at + size).saturating_sub(end)) / PAGE) as u64, Ordering::Relaxed);
        }
        if at < base && !map(physical, at, base - at, slice.clone()) {
            return false;
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            if !map(physical, end, at + size - end, Slice { index, ..slice }) {
                return false;
            }
        }
    }
    true
}

/// Our records of where `slice`'s pages are shown lose `[at, at + size)`.
fn forget_shown(physical: &mut Physical, at: usize, size: usize, slice: &Slice) {
    for k in 0..size / PAGE {
        if let std::collections::hash_map::Entry::Occupied(mut o) = physical.shown.entry(slice.key(k)) {
            o.get_mut().retain(|&shown| shown != at + k * PAGE);
            if o.get().is_empty() {
                o.remove();
            }
        }
    }
}

/// The title's `VirtualFree` (`kernel`) in a host-mapped reservation
/// ([`host_remap`]), which Wine must not see: it would release or
/// decommit part of the one view, or refuse to split what it does not
/// know as a placeholder. `None` outside such reservations.
pub(crate) fn host_free(at: usize, size: usize, flags: u32) -> Option<i32> {
    use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, SetLastError};
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    let table = victory_core::host_pages::find(at)?;
    let inside = at.is_multiple_of(PAGE)
        && size.is_multiple_of(PAGE)
        && at.checked_add(size).is_some_and(|end| end <= table.end());
    let done = match flags {
        // Placeholder pieces: only what a later release of one means.
        f if f == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER && inside && size > 0 => {
            table.split(at, size);
            true
        }
        f if f == MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS && inside && size > 0 => {
            table.coalesce(at, size);
            true
        }
        MEM_RELEASE if at == table.base() && table.whole() && (size == 0 || size == table.len()) => {
            return Some(host_release(&table));
        }
        // A piece the title split off: its pages are unmapped and free.
        MEM_RELEASE if inside => {
            let end = if size == 0 { table.piece_end(at) } else { at + size };
            host_unmap(at, end - at);
            table.set_free(at, end - at);
            if table.all_free() {
                return Some(host_release(&table));
            }
            true
        }
        // shortcut: decommitting mapped physical pages unmaps them here (no
        // title is known to); Wine would put private zero pages there.
        MEM_DECOMMIT if inside && size > 0 => {
            host_unmap(at, size);
            true
        }
        _ => false,
    };
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if !done || n.is_power_of_two() {
        tracing::info!(at = format_args!("{at:#x}"), size, flags = format_args!("{flags:#x}"), done, n, "VirtualFree in a host-mapped reservation");
    }
    if !done {
        // SAFETY: plain thread state.
        unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
    }
    Some(done.into())
}

/// As `XMemMapPhysicalPages` with no pages: `[at, at + len)` shows nothing.
fn host_unmap(at: usize, len: usize) {
    let mut physical = physical();
    let _changing = changing_views(&physical, at, len);
    unmap(&mut physical, at, len);
    settle(&mut physical);
}

/// Releases a host-mapped reservation whole, through Wine: what is mapped
/// there is unmapped first, and the table answers (free) until Wine has
/// let the view go.
fn host_release(table: &victory_core::host_pages::HostPages) -> i32 {
    let (base, len) = (table.base(), table.len());
    host_unmap(base, len);
    table.set_free(base, len);
    let result = victory_gpu::title_memory_release_with(base, || {
        let _changing = victory_gpu::title_memory_remapping_within(base, len);
        victory_loader::writelog::note(base, 1, victory_loader::writelog::Source::XMemVirtualFree);
        // SAFETY: the reservation Wine made for us, nothing of ours in it.
        let result = unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        victory_gpu::note_memory_changed_range(base, len);
        result
    });
    if result != 0 {
        victory_core::host_pages::unregister(base);
    }
    result
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    // Read only by the `VICTORY_MEM_CENSUS` thread (off: never read).
    victory_gpu::mem_census_xmem_reader(census_physical_bytes);
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn graphics_and_physical_allocations_have_title_provenance() {
        for (kind, alignment, page_size) in [(1, 4, 0), (10, 19, 0), (9, 16, 2)] {
            let attributes = kind << 29 | alignment << ALIGNMENT_SHIFT | page_size << 14;
            let p = XMemAllocDefault(3000, attributes);
            assert!(!p.is_null());
            let va = p as usize;
            assert_eq!(va % (1 << alignment), 0);
            if page_size == 2 {
                assert_eq!(va % (2 * MIB), 0);
            }
            assert!((1usize << 32..1usize << 40).contains(&va));
            assert_eq!(query(p).host.AllocationBase, p);
            assert_eq!(query(p).flags, GRAPHICS);
            assert!(virtual_blocks().contains(&va));
            XMemFreeDefault(p, 0);
            assert!(!virtual_blocks().contains(&va));
            assert_eq!(query(p).host.State, MEM_FREE);
        }
        assert!(XMemAllocDefault(16, 1 << 29 | 22 << ALIGNMENT_SHIFT).is_null());
    }

    #[test]
    fn low_graphics_allocations_have_title_provenance_until_freed() {
        use victory_gpu::{TitleMemoryRange, title_memory_resolve};
        let address = XMemAllocDefault(4096, ALLOC_32BIT);
        assert!(!address.is_null());
        let va = address as u64;
        assert!(va < 1 << 32);
        assert_eq!(title_memory_resolve(va, PAGE as u64), TitleMemoryRange::Direct { start: va, end: va + PAGE as u64 });
        XMemFreeDefault(address, ALLOC_32BIT);
        assert_eq!(title_memory_resolve(va, 1), TitleMemoryRange::Host);
    }

    #[test]
    fn section_aliases_survive_guest_remapping_and_unmap_after_last_reference() {
        use victory_gpu::{TitleMemoryRange, title_memory_resolve};
        let pages = allocate(2);
        let guest = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, GRAPHICS, PAGE_READWRITE);
        assert!(!guest.is_null());
        assert_eq!(XMemMapPhysicalPages(guest, 2, pages.as_ptr()), guest);
        let va = guest as u64;
        let TitleMemoryRange::Alias { address: alias, start, end } = title_memory_resolve(va, 2 * PAGE as u64) else {
            panic!("consecutive guest pages resolve to a physical alias");
        };
        // SAFETY: both guest pages and the permanent alias are committed.
        unsafe {
            guest.cast::<u8>().write(3);
            guest.wrapping_byte_add(PAGE).cast::<u8>().write(7);
            assert_eq!((alias as *const u8).read(), 3);
        }
        assert_eq!(XMemMapPhysicalPages(guest, 1, pages[1..].as_ptr()), guest);
        assert_eq!(title_memory_resolve(va, PAGE as u64), TitleMemoryRange::Alias { address: alias + PAGE as u64, start, end });
        assert_eq!(title_memory_resolve(va, 2 * PAGE as u64), TitleMemoryRange::Remappable);
        assert_eq!(XMemMapPhysicalPages(guest, 2, std::ptr::null()), guest);
        assert_eq!(title_memory_resolve(va, PAGE as u64), TitleMemoryRange::Remappable);
        // Keep one physical page reference alive after releasing the other.
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
        unsafe {
            assert_eq!((alias as *const u8).read(), 3);
            assert_eq!(((alias + PAGE as u64) as *const u8).read(), 7);
        }
        assert_eq!(XMemFreePhysicalPages(1, pages[1..].as_ptr()), 1);
        // No Metal backend is initialized in the unit test, so its alias
        // cleanup runs immediately on the last reference.
        let mut info = MEMORY_BASIC_INFORMATION::default();
        unsafe {
            assert_ne!(VirtualQueryEx(GetCurrentProcess(), alias as *const c_void, &mut info, size_of_val(&info)), 0);
            assert_eq!(info.State, MEM_FREE);
            assert_ne!(VirtualFree(guest, 0, MEM_RELEASE), 0);
        }
        victory_gpu::title_memory_release(guest as usize);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        if victory_gpu::fault_tracking() {
            assert_eq!(watched, 0);
        }
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        victory_gpu::title_memory_release(p as usize);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        victory_gpu::title_memory_release(p as usize);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, &error, Some(&info));
        assert!(report.contains("4194304 bytes"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, &error, None);
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    #[test]
    fn recycled_numbers_do_not_redirect_an_existing_mapping() {
        let old = allocate(1);
        let new = allocate(1);
        let (a, b) = {
            let table = physical();
            (table.pages[&old[0]].clone(), table.pages[&new[0]].clone())
        };
        let mut table = Physical::default();
        let first = table.numbers.take(page_numbers::MAX_PAGES).unwrap();
        table.pages.insert(first, a.clone());
        table.views.insert(PAGE, (PAGE, a.clone()));
        table.pages.remove(&first);
        table.numbers.release(first);
        let reused = table.numbers.take(1).unwrap();
        assert_eq!(reused, first);
        table.pages.insert(reused, b.clone());
        assert!(shows(&table, PAGE, &a));
        assert!(!shows(&table, PAGE, &table.pages[&reused]));
        assert_eq!(XMemFreePhysicalPages(1, old.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, new.as_ptr()), 1);
    }

    /// One walk of the views of a range ([`view_walk`]) gives each page what
    /// a lookup of that page gives ([`view_at`]): inside a view, at its
    /// start and end, across adjacent views and through a gap.
    #[test]
    fn a_walk_of_a_range_shows_what_each_page_lookup_does() {
        let pages = allocate(1);
        let a = physical().pages[&pages[0]].clone();
        let mut table = Physical::default();
        table.views.insert(2 * PAGE, (3 * PAGE, Slice { section: a.section.clone(), index: 0 }));
        table.views.insert(5 * PAGE, (PAGE, Slice { section: a.section.clone(), index: 7 }));
        table.views.insert(8 * PAGE, (2 * PAGE, Slice { section: a.section.clone(), index: 3 }));
        let key = |v: Option<(&Slice, usize)>| v.map(|(s, k)| s.key(k));
        for (at, len) in [(0, 12 * PAGE), (3 * PAGE, 4 * PAGE), (2 * PAGE + 8, PAGE), (9 * PAGE, PAGE), (6 * PAGE, 2 * PAGE)] {
            let walked: Vec<_> = view_walk(&table, at, len).map(key).collect();
            let looked: Vec<_> = (0..len).step_by(PAGE).map(|k| key(view_at(&table, at + k))).collect();
            assert_eq!(walked, looked, "range {at:#x}+{len:#x}");
        }
        drop(table);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// A batch of page mappings (`VICTORY_REMAP_BATCH=1`) maps what the
    /// same mappings one by one would, each page asking for the remapping
    /// lock again on the thread that holds it for the batch without
    /// waiting for itself; mapping a page again over the placeholder its
    /// last view left (the one-page remaps the lean path takes,
    /// `VICTORY_REMAP_LEAN=1`) shows its bytes as before.
    #[test]
    fn a_batch_of_page_mappings_maps_as_one_by_one() {
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || {
            XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE)
        };
        let (pool, heap) = (reserve(), reserve());
        assert!(!pool.is_null() && !heap.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE) as u64;
        assert_eq!(XMemMapPhysicalPages(pool, 2, pages.as_ptr()), pool);
        // SAFETY: both pool pages are mapped read-write.
        unsafe {
            pool.cast::<u8>().write(3);
            pool.wrapping_byte_add(PAGE).cast::<u8>().write(5);
        }
        for round in 0..3 {
            // the heap's two pages swapped, then back, then swapped again
            let (first, second) = if round % 2 == 0 { (1, 0) } else { (0, 1) };
            assert!(map_aliases(&mut |map| {
                map(at(heap, 0), at(pool, first), PAGE as u64)
                    && map(at(heap, 1), at(pool, second), PAGE as u64)
                    // (a page already shown changes nothing)
                    && map(at(heap, 1), at(pool, second), PAGE as u64)
            }));
            // SAFETY: both heap pages are mapped read-write.
            let shown = unsafe { [heap.cast::<u8>().read(), heap.wrapping_byte_add(PAGE).cast::<u8>().read()] };
            assert_eq!(shown, [[3, 5][first], [3, 5][second]], "round {round}");
        }
        // Not held after the batch: one by one still works.
        assert!(map_alias(at(heap, 0), 0, 2 * PAGE as u64));
        assert_eq!(query(heap as *const c_void).host.State, MEM_RESERVE);
        assert!(!map_aliases(&mut |map| map(at(heap, 0), at(heap, 1), PAGE as u64)), "not mapped physical memory");
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading_range(first, 1);
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages know where they are shown, as views come, are cut and go.
    #[test]
    fn pages_know_where_they_are_shown() {
        let (mut count, mut pages) = (4usize, [0usize; 4]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let kind = MEM_RESERVE | PAGES_64K;
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, kind, 3, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = base as usize;
        let shown = |page: usize| {
            let physical = physical();
            let key = physical.pages[&page].key(0);
            let mut shown = physical.shown.get(&key).cloned().unwrap_or_default();
            shown.sort_unstable();
            shown
        };
        assert_eq!(XMemMapPhysicalPages(base, 4, pages.as_ptr()), base);
        assert_eq!(shown(pages[2]), [at + 2 * PAGE]);
        // Shown twice; the first view cut in two.
        let second = (at + 5 * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(second, 1, &pages[2]), second);
        assert_eq!(shown(pages[2]), [at + 2 * PAGE, at + 5 * PAGE]);
        let gone = (at + 2 * PAGE) as *mut c_void;
        XMemMapPhysicalPages(gone, 1, std::ptr::null());
        assert_eq!(shown(pages[2]), [at + 5 * PAGE]);
        assert_eq!(shown(pages[1]), [at + PAGE]);
        assert_eq!(shown(pages[3]), [at + 3 * PAGE]);
        XMemMapPhysicalPages(base, 8, std::ptr::null());
        assert!(pages.iter().all(|&p| shown(p).is_empty()));
    }

    #[test]
    fn a_completed_page_prefix_reaches_both_visible_aliases() {
        let pages = allocate(1);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let second = base.wrapping_byte_add(2 * PAGE);
        for va in [base, second] { assert_eq!(XMemMapPhysicalPages(va, 1, pages.as_ptr()), va); }
        let mut window = page_window(&pages, 7, PAGE - 7).unwrap();
        window.bytes()[..13].fill(0x37);
        window.completed(13);
        let mut aliases = Vec::new();
        written_aliases(&physical(), &window.slice, window.range.start % PAGE, window.written.unwrap(), &mut aliases);
        drop(window);
        aliases.sort_unstable_by_key(|r| r.start);
        assert_eq!(aliases, [base, second].map(|va| va as usize + 7..va as usize + 20));
        for va in [base, second] {
            // SAFETY: both guest mappings cover this completed page.
            assert_eq!(unsafe { std::slice::from_raw_parts(va.cast::<u8>().add(7), 13) }, &[0x37; 13]);
            XMemMapPhysicalPages(va, 1, std::ptr::null());
        }
        // SAFETY: the test owns this unmapped reservation.
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn scatter_clears_neighbours_without_merging_the_kept_views() {
        let pages = allocate(4);
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE,
        );
        assert!(!base.is_null());
        let addrs = std::array::from_fn::<_, 4, _>(|i| base.wrapping_byte_add(i * PAGE));
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 4, pages.as_ptr()), 1);
        {
            let physical = physical();
            for addr in addrs {
                assert_eq!(physical.views.get(&(addr as usize)).unwrap().0, PAGE);
            }
        }
        assert!(write_physical(&pages[3..], 0, &[42]));
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 3, std::ptr::null()), 1);
        for addr in &addrs[..3] {
            assert_eq!(query(*addr).host.State, MEM_RESERVE);
        }
        // SAFETY: the fourth mapping is still live and was not part of the clear.
        assert_eq!(unsafe { addrs[3].cast::<u8>().read() }, 42);
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        // SAFETY: our own reservation is empty.
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
        victory_gpu::title_memory_release(base as usize);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A write into pages no title view shows goes through the section's
    /// alias on every host, its pages committed
    /// there once, and a title view mapped later shows what it wrote.
    #[test]
    fn writes_go_through_the_section_window_on_every_host() {
        let pages = allocate(3);
        assert!(write_physical(&pages[1..], 5, &[1, 2, 3]));
        {
            let mut window = page_window(&pages[1..], 0, PAGE).unwrap();
            assert!(window.temporary.is_none(), "a view of its own for a write");
            let alias = window.slice.section.alias_base;
            assert_eq!(window.bytes().as_ptr() as usize, alias + PAGE);
            assert_eq!(window.bytes()[5..8], [1, 2, 3]);
            assert!(window.slice.section.committed.all(1, 1), "committed once, through the alias");
        }
        let at = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!at.is_null());
        assert_eq!(XMemMapPhysicalPages(at, 3, pages.as_ptr()), at);
        // SAFETY: the three pages are mapped read-write.
        assert_eq!(unsafe { at.wrapping_byte_add(PAGE + 5).cast::<[u8; 3]>().read() }, [1, 2, 3]);
        assert!(!XMemMapPhysicalPages(at, 3, std::ptr::null()).is_null());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// More pages than a group in one call, a range of them and one pool
    /// page shown at scattered addresses (the title's two kinds of
    /// `CopyPageMappingsBatchX` ranges), then all of it unmapped in one range.
    #[test]
    fn a_batch_of_many_pages_maps_in_groups() {
        let n = crate::modules::xmem_alias_groups::GROUP + 6;
        let pages = allocate(n);
        let reserve = |len| XMemVirtualAlloc(std::ptr::null_mut(), len, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (pool, heap) = (reserve(n * PAGE), reserve(2 * n * PAGE));
        assert!(!pool.is_null() && !heap.is_null());
        assert_eq!(XMemMapPhysicalPages(pool, n, pages.as_ptr()), pool);
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE) as u64;
        // SAFETY (reads and writes below): pages mapped read-write.
        let byte = |p: *mut c_void, page: usize| unsafe { p.wrapping_byte_add(page * PAGE).cast::<u8>().read() };
        for k in 0..n {
            // SAFETY: the pool's pages are mapped read-write.
            unsafe { pool.wrapping_byte_add(k * PAGE).cast::<u8>().write(k as u8 + 1) };
        }
        assert!(map_aliases(&mut |map| {
            let run = map(at(heap, 0), at(pool, 0), (n * PAGE) as u64);
            let scattered = (0..n / 2).fold(true, |ok, k| map(at(heap, n + 2 * k), at(pool, 0), PAGE as u64) & ok);
            run & scattered
        }));
        assert!((0..n).all(|k| byte(heap, k) == k as u8 + 1));
        assert!((0..n / 2).all(|k| byte(heap, n + 2 * k) == 1));
        // One physical page behind all of them.
        // SAFETY: as above.
        unsafe { pool.cast::<u8>().write(99) };
        assert_eq!(byte(heap, n + 2), 99);
        assert_eq!(byte(heap, 0), 99);
        // Again: every page shows what it is to show already.
        assert!(map_aliases(&mut |map| map(at(heap, 0), at(pool, 0), (n * PAGE) as u64)));
        assert!(map_aliases(&mut |map| map(at(heap, 0), 0, (2 * n * PAGE) as u64)));
        assert_eq!(query(heap as *const c_void).host.State, MEM_RESERVE);
        assert_eq!(query(heap.wrapping_byte_add(n * PAGE) as *const c_void).host.State, MEM_RESERVE);
        assert!(!XMemMapPhysicalPages(pool, n, std::ptr::null()).is_null());
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
    }

    /// Host page mapping under Wine (skipped otherwise): pages
    /// change in one committed view, neighbours untouched, and every
    /// question of ours is answered from the table, not from Wine.
    #[test]
    fn host_mapped_pages_change_in_place() {
        use victory_gpu::{TitleMemoryRange, title_memory_resolve};
        if !host_remap() {
            return;
        }
        let pages = allocate(3);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 6 * PAGE, MEM_RESERVE | PAGES_64K, GRAPHICS, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |k: usize| base.wrapping_byte_add(k * PAGE);
        let read = |k: usize| unsafe { at(k).cast::<u8>().read_volatile() };
        let wine = |k: usize| {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: plain data filled in by the query.
            unsafe { VirtualQueryEx(GetCurrentProcess(), at(k), &mut info, size_of_val(&info)) };
            info
        };
        // Wine sees one committed view; we see holes.
        assert_eq!(wine(0).State, MEM_COMMIT);
        assert!(victory_core::host_pages::events()[victory_core::host_pages::Event::Reservation as usize] > 0);
        assert_eq!(query(at(0)).host.State, MEM_RESERVE);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages.as_ptr()), base);
        // SAFETY: both pages show physical pages now.
        unsafe {
            at(0).cast::<u8>().write(3);
            at(1).cast::<u8>().write(7);
        }
        let TitleMemoryRange::Alias { address: alias, .. } = title_memory_resolve(base as u64, 2 * PAGE as u64) else {
            panic!("consecutive host-mapped pages resolve to the section alias");
        };
        // SAFETY: the permanent alias is mapped.
        assert_eq!(unsafe { (alias as *const u8).read() }, 3);
        let info = query(at(0)).host;
        assert_eq!((info.State, info.Protect, info.RegionSize), (MEM_COMMIT, PAGE_READWRITE, 2 * PAGE));
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        assert_eq!(victory_metal_committed(at(0), 6 * PAGE), 2 * PAGE);
        // One page of the two-page view replaced: its neighbour stays.
        let addresses = [at(1)];
        assert_eq!(XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, &pages[2]), 1);
        assert_eq!(read(0), 3);
        assert_eq!(read(1), 0);
        // A page copy (`map_alias`) shows the same physical page twice.
        assert!(map_alias(at(4) as u64, base as u64, PAGE as u64));
        // SAFETY: page 0 shows a physical page.
        unsafe { at(0).cast::<u8>().write(9) };
        assert_eq!(read(4), 9);
        assert_eq!(query(at(3)).host.State, MEM_RESERVE);
        // The title splits off and releases a piece: free, no Wine call.
        assert_eq!(super::super::kernel::VirtualFree(at(4), 2 * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 1);
        assert_eq!(super::super::kernel::VirtualFree(at(4), 0, MEM_RELEASE), 1);
        assert_eq!(query(at(4)).host.State, MEM_FREE);
        assert_eq!(query(at(3)).host.State, MEM_RESERVE);
        assert_eq!(read(0), 9);
        // Unmapped: holes again.
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(query(at(0)).host.State, MEM_RESERVE);
        assert_eq!(wine(0).State, MEM_COMMIT);
        // The whole reservation goes through Wine; the table with it.
        assert_eq!(super::super::kernel::VirtualFree(base, 0, MEM_RELEASE), 1);
        assert!(victory_core::host_pages::find(base as usize).is_none());
        assert_eq!(wine(0).State, MEM_FREE);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// Committed bytes from `at` as the GPU side's probes count them.
    fn victory_metal_committed(at: *mut c_void, max: usize) -> usize {
        let (mut p, end) = (at as usize, at as usize + max);
        while p < end {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: plain data filled in by the query.
            unsafe { victory_core::host_pages::virtual_query(p as *const c_void, &mut info, size_of_val(&info)) };
            if info.State != MEM_COMMIT {
                break;
            }
            p = info.BaseAddress as usize + info.RegionSize;
        }
        p.min(end) - at as usize
    }

    #[test]
    fn streaming_window_reuses_persistent_address() {
        let pages = allocate(2);
        let (first, persistent) = {
            let mut window = page_window(&pages, 4, PAGE).unwrap();
            let persistent = window.temporary.is_none().then_some(window.slice.section.alias_base);
            (window.bytes().as_mut_ptr() as usize, persistent)
        };
        if let Some(persistent) = persistent {
            let mut window = page_window(&pages, 8, PAGE).unwrap();
            assert_eq!(first, persistent + 4);
            assert_eq!(window.bytes().as_mut_ptr() as usize, persistent + 8);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }
    #[test]
    fn anonymous_pool_is_written_in_place_and_never_a_view() {
        let section = Arc::new(Section::anonymous_pool(2 * PAGE).expect("anonymous pool"));
        assert!(section.anonymous());
        assert_eq!(section.key(), section.alias_base);
        let slice = Slice { section: section.clone(), index: 1 };
        let mut window = PageWindow::new(slice.clone(), 1, 100, 50).expect("window");
        assert!(window.temporary.is_none(), "an anonymous pool has no section to view");
        window.bytes().fill(0x5a);
        window.completed(50);
        drop(window);
        // SAFETY: the pool's second page, committed.
        let page = unsafe { std::slice::from_raw_parts((section.alias_base + PAGE) as *const u8, PAGE) };
        assert!(page[100..150].iter().all(|&b| b == 0x5a));
        assert!(page[..100].iter().chain(&page[150..]).all(|&b| b == 0));
        assert!(View::map(&slice, 1).is_none());
        // A reservation that is no placeholder: never a Wine view, and not
        // taken over either (Wine or Windows refuses to replace it).
        // SAFETY: a reservation of our own, released below.
        let hole = unsafe { VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS, std::ptr::null_mut(), 0) };
        assert!(!hole.is_null());
        let refused = POOL_WINE_VIEWS[1].load(Ordering::Relaxed);
        let mut physical = Physical::default();
        assert!(!map_view(&mut physical, hole as usize, PAGE, slice, false));
        assert!(physical.views.is_empty() && physical.shown.is_empty());
        assert!(POOL_WINE_VIEWS[1].load(Ordering::Relaxed) > refused);
        assert!(victory_core::host_pages::find(hole as usize).is_none());
        // SAFETY: as above.
        assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
    }
}
