//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//! A block written again soon after each time it is guarded rests writable
//! for a while, reported written at every check ([`hot`]). The blocks'
//! state is kept per block with atomic bits and leases ([`blocks`]), so a
//! fault waits only for its own block, not for a check of others.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use smallvec::SmallVec;

use crate::map_shards::{SHARDS, ShardSet, mapping_shards};
use crate::remap_epoch::EPOCHS;

mod blocks;
use blocks::{Cause, Hot, Table};

/// Combined epoch covering `[start, start + len)` for VM-region cache
/// validation: any change of title memory, ranged or not, moves it.
#[inline]
pub(crate) fn range_epoch(start: usize, len: usize) -> u64 {
    EPOCHS.range_epoch(start, len)
}

/// Moves with every change of title memory mappings or protections the
/// runtime reports, ranged or not: for caches of what `VirtualQuery` said.
#[inline]
pub(crate) fn vm_generation() -> u64 {
    EPOCHS.global()
}

/// Epoch of the mappings that may overlap `[start, start + len)`, for a
/// write into title memory taken earlier: a change elsewhere does not move it.
#[inline]
pub(crate) fn overlap_epoch(start: usize, len: usize) -> u64 {
    EPOCHS.overlap_epoch(start, len)
}

/// Notes that title virtual-memory mappings covering `[at, at + len)` changed.
#[inline]
fn note_range_changed(at: usize, len: usize) {
    EPOCHS.note_range(at, len);
}

/// Notes that title virtual-memory mappings or protections may have changed
/// somewhere: every range's epochs move.
#[inline]
pub fn note_memory_changed() {
    EPOCHS.note_changed();
}

/// Notes that title virtual-memory mappings or protections changed in
/// `[at, at + len)` (an allocation, commit or free there).
#[inline]
pub fn note_memory_changed_range(at: usize, len: usize) {
    EPOCHS.note_changed_range(at, len);
}

/// Whether `ntdll.dll!wine_get_host_version` reports macOS (`Darwin`).
pub(crate) fn on_wine_darwin() -> bool {
    static DARWIN: LazyLock<bool> = LazyLock::new(probe_wine_darwin);
    *DARWIN
}

fn probe_wine_darwin() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain lookup in `ntdll.dll` (always loaded) with `wine_get_host_version`
    // signature `void wine_get_host_version(const char **sysname, const char **release)`.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        if ntdll.is_null() {
            return false;
        }
        let Some(addr) = GetProcAddress(ntdll, c"wine_get_host_version".as_ptr().cast()) else {
            return false;
        };
        let func: unsafe extern "C" fn(*mut *const c_char, *mut *const c_char) =
            std::mem::transmute(addr);
        let mut sysname: *const c_char = std::ptr::null();
        let mut release: *const c_char = std::ptr::null();
        func(&mut sysname, &mut release);
        !sysname.is_null() && CStr::from_ptr(sysname).to_bytes() == b"Darwin"
    }
}

/// Whether dirty-page tracking (`MEM_WRITE_WATCH` and `PAGE_READONLY` guards) is active.
/// Disabled by default under Wine on Darwin/Rosetta 2 where AVX masked stores across
/// protected page boundaries abort translation (`VICTORY_FAULT_TRACKING=1/0` overrides).
pub fn fault_tracking() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| {
        let enabled = match std::env::var_os("VICTORY_FAULT_TRACKING").as_deref() {
            Some(v) if v == "1" => true,
            Some(v) if v == "0" => false,
            _ => !on_wine_darwin(),
        };
        tracing::info!(fault_tracking = enabled, "host fault tracking");
        enabled
    });
    *ENABLED
}

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    if !fault_tracking() {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() || !fault_tracking() {
        return;
    }
    ask_once_end();
    ask_ahead(ranges);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) && ask_kernel(j, first, last) {
            j.ahead.push((first, last));
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.written.insert(page, now);
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let page = j.found[k] / PAGE;
        j.written.insert(page, now);
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    j.ahead
        .iter()
        .any(|&(a, b)| a <= first && last <= b)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    if !fault_tracking() {
        return None;
    }
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ));
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    let guarded = if failed {
        count = 0;
        if !guarded {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        let written = guard(first * PAGE, last * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
        written?
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    j.asked += 1;
    let now = j.asked;
    let pages = j.found[..count].iter().map(|&at| at / PAGE).chain(guarded);
    for page in pages.collect::<Vec<_>>() {
        j.written.insert(page, now);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// The guard's state of each block of view memory ([`blocks`]): per-block
/// bits and leases behind a read-write lock that only adding or forgetting
/// a chunk of blocks writes. It replaced one mutex over all of it, which
/// every write fault and every check of view memory took (some 350 faults
/// and 220 checks a frame, a check holding it while it walked and guarded
/// thousands of blocks).
///
/// Lock order, outermost first: [`MAP_SHARDS`] and the runtime's
/// [`MAPPING`] gate (held around a change of mapping, by xmem; around a read
/// in place, by readers), then [`JOURNAL`] (around every check), then the
/// block leases, waited for in ascending block order. A check takes the
/// mapping locks only by trying ([`title_memory_reading_now`], under
/// [`blocks::Memory::steady`]) and tries for its leases, so it waits for
/// none of them. Innermost, leaves: the chunk lock and the views table
/// (`crate::inplace`'s `VIEWS`). They are taken under leases (a check and
/// an opening ask the views of their blocks' pages under the blocks'
/// leases, so that a view mapped since is either seen or opens the blocks
/// after them; a check makes the chunks of other views), and their holders
/// take no other lock, wait for no lease and write no title memory. The
/// fault handler holds nothing when it is entered (no code here writes
/// title memory while it holds a lock) and waits only for leases, whose
/// holders make protection calls and wait for nothing but higher leases
/// and the leaves.
static BLOCKS: Table = Table::new();

/// When a block written soon after each time it is guarded is left open
/// for a while ([`Hot`]): after `VICTORY_GUARD_HOT` such writes in a row
/// (default 4; 0 never), each within `VICTORY_GUARD_HOT_MS` of guarding
/// (default 64), for up to `VICTORY_GUARD_HOT_REST` checks (default 32).
fn hot() -> Hot {
    static HOT: LazyLock<Hot> = LazyLock::new(|| {
        let var = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u32>().ok());
        let mut hot = Hot::DEFAULT;
        if let Some(n) = var("VICTORY_GUARD_HOT") {
            hot.threshold = n.min(u32::from(u8::MAX)) as u8;
        }
        if let Some(ms) = var("VICTORY_GUARD_HOT_MS") {
            hot.window_ms = ms;
        }
        if let Some(n) = var("VICTORY_GUARD_HOT_REST") {
            hot.max_rest = n.clamp(1, u32::from(u8::MAX)) as u8;
        }
        tracing::info!(
            threshold = hot.threshold,
            window_ms = hot.window_ms,
            max_rest = hot.max_rest,
            "hot guarded blocks rest"
        );
        hot
    });
    *HOT
}

/// The guard's system calls, for [`blocks`].
struct Os;

impl blocks::Memory for Os {
    fn protect(&self, from: usize, to: usize, read_only: bool) -> bool {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
        let mut old = 0;
        let to_be = if read_only { PAGE_READONLY } else { PAGE_READWRITE };
        // SAFETY: title view memory; only its protection changes.
        unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, to_be, &mut old) != 0 }
    }

    fn uncommitted_end(&self, block: usize) -> usize {
        uncommitted_end(block)
    }

    /// `VICTORY_VIEW_GUARD=0` leaves the other views as they are.
    fn alias_groups(&self, from: usize, to: usize) -> Vec<(usize, Vec<usize>)> {
        if !view_guard() {
            return Vec::new();
        }
        let mut groups = Vec::new();
        for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
            let first = (base / BLOCK).max(from);
            let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
            for block in first..last {
                let shown = crate::inplace::pages_of(block * BLOCK);
                // One view (nothing else to guard), or the page the title shows
                // wherever it has nothing (thousands of views): each view of
                // that one is guarded by itself.
                if shown.len() < 2 || shown.len() > MANY_VIEWS {
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                groups.push((block, shown.into_iter().map(|at| at / BLOCK).collect()));
            }
        }
        groups
    }

    fn aliases_of(&self, block: usize) -> Vec<usize> {
        crate::inplace::pages_of(block * BLOCK).into_iter().map(|at| at / BLOCK).collect()
    }

    fn now_ms(&self) -> u32 {
        static START: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);
        (START.elapsed().as_millis() as u32).max(1)
    }

    fn steady(&self, from: usize, to: usize) -> Option<impl Sized> {
        title_memory_reading_now(from.saturating_mul(BLOCK), to.saturating_sub(from).saturating_mul(BLOCK))
    }
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
/// Called with [`JOURNAL`] held, which numbers what it finds.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, noted absent, or resting) is a view: no question to Windows.
    // The question walks the page tables to the end of the pages that share
    // the first one's state, and a guarded view is one long run of
    // read-only pages: 0.6 ms for the title's 174 MB heap, 16 times a frame,
    // and most of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known =
        !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1")) && BLOCKS.known(first);
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // A frame asks about some 10 GB of view memory, 150,000 blocks, nearly
    // all clean: the check reads their clean bits a chunk of 64 at a time.
    let written = BLOCKS.check(&Os, hot(), first, last);
    Some(written.into_iter().flat_map(|block| block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE).collect())
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { victory_core::host_pages::virtual_query(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`; off by default when page-fault tracking is disabled).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_VIEW_GUARD").as_deref() {
        Some(v) if v == "1" => true,
        Some(v) if v == "0" => false,
        _ => fault_tracking(),
    })
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { victory_core::host_pages::virtual_query((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; `any` if one was guarded. The same physical pages at
/// every other view of them are opened too (with `start < end`): the write
/// that faulted (or is ours, `crate::host::copy_mapped`) goes through one
/// view, and every guard over the pages must copy them again. The blocks'
/// leases are held until what it returns is dropped.
fn open(start: usize, end: usize, cause: Cause) -> blocks::Opened {
    let opened = BLOCKS.open(&Os, hot(), start / BLOCK, end.div_ceil(BLOCK), start < end, cause);
    #[cfg(feature = "diagnostics")]
    ALIASES[1].fetch_add(opened.aliases as u64, std::sync::atomic::Ordering::Relaxed);
    opened
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    drop(open(at, at.saturating_add(len), Cause::Write));
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view. Each range is opened with the views of its pages
/// guarded together with it, at once: a check between the ranges must not
/// find one of them clean while another is writable.
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    for &(at, n) in &ranges {
        let opened = BLOCKS.open(&Os, hot(), at / BLOCK, at.saturating_add(n).div_ceil(BLOCK), n > 0, Cause::Mapped);
        #[cfg(feature = "diagnostics")]
        if opened.any {
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        drop(opened);
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: RwLock<()> = RwLock::new(());
static MAP_SHARDS: [RwLock<()>; SHARDS] = [const { RwLock::new(()) }; SHARDS];
// A range batch can take MAPPING exclusively without letting a global
// writer slip in while the batch still holds its original shards.
static BATCH_GATE: Mutex<()> = Mutex::new(());
static GLOBAL_MAP_SEQ: AtomicU64 = AtomicU64::new(0);
static SHARD_SEQ: [AtomicU64; SHARDS] = [const { AtomicU64::new(0) }; SHARDS];

/// Every [`Remapping`] that owns a change (all but `Nested`), in one word:
/// the changes begun above [`MAP_BEGUN_SHIFT`], the ones under way below
/// it. Each one's begin is counted before its sequence goes odd, its end
/// after the sequence is even again, so no [`mapping_snapshot`] answers
/// `None` while the word reads zero changes under way.
static MAP_ACTIVITY: AtomicU64 = AtomicU64::new(0);
const MAP_BEGUN_SHIFT: u32 = 20;

fn map_change_begins() {
    // (SeqCst, as the sequence bump after it)
    MAP_ACTIVITY.fetch_add((1 << MAP_BEGUN_SHIFT) + 1, Ordering::SeqCst);
}

fn map_change_ends() {
    MAP_ACTIVITY.fetch_sub(1, Ordering::Release);
}

/// The mapping changes begun so far, if none is under way: equal answers
/// at two reads mean no mapping changed in between and none was changing
/// at the first (the pool stamp fast path, `descriptor::pool_fast_token`).
pub(crate) fn mapping_activity() -> Option<u64> {
    let word = MAP_ACTIVITY.load(Ordering::Acquire);
    (word & ((1 << MAP_BEGUN_SHIFT) - 1) == 0).then_some(word >> MAP_BEGUN_SHIFT)
}

/// Every change of [`EPOCHS`] so far, if none is under way
/// ([`crate::remap_epoch::Epochs::changes`]).
pub(crate) fn epoch_changes() -> Option<u64> {
    EPOCHS.changes()
}

/// Versions for an unlocked VirtualQuery scan. An odd version means a
/// writer is in the middle of a change to that range.
pub(crate) fn mapping_snapshot(at: usize, len: usize) -> Option<SmallVec<[u64; 8]>> {
    let global = GLOBAL_MAP_SEQ.load(Ordering::Acquire);
    if global & 1 != 0 {
        return None;
    }
    let mut version = SmallVec::new();
    version.push(global);
    for i in mapping_shards(at, len) {
        let seq = SHARD_SEQ[i].load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        version.push(seq);
    }
    Some(version)
}

/// Allocation-free monotonic version sum across `GLOBAL_MAP_SEQ` and every
/// shard touched by `[at, at + len)`. Returns `None` while any covered writer
/// holds an odd sequence number.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn mapping_version_sum(at: usize, len: usize) -> Option<u64> {
    let global = GLOBAL_MAP_SEQ.load(Ordering::Acquire);
    if global & 1 != 0 {
        return None;
    }
    let mut sum = global;
    for i in mapping_shards(at, len) {
        let seq = SHARD_SEQ[i].load(Ordering::Acquire);
        if seq & 1 != 0 {
            return None;
        }
        sum = sum.wrapping_add(seq);
    }
    Some(sum)
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(RemapLock);

enum RemapLock {
    Global {
        _gate: RwLockWriteGuard<'static, ()>,
        _batch_gate: std::sync::MutexGuard<'static, ()>,
        range: Option<(usize, usize)>,
    },
    Range {
        _shards: SmallVec<[RwLockWriteGuard<'static, ()>; 4]>,
        _gate: RwLockReadGuard<'static, ()>,
        at: usize,
        len: usize,
    },
    /// The whole gate, held once around a batch of changes
    /// ([`title_memory_remapping_batch`]); each change inside notes its own
    /// range.
    Batch {
        _gate: RwLockWriteGuard<'static, ()>,
        _batch_gate: std::sync::MutexGuard<'static, ()>,
    },
    RangeBatch {
        _shards: SmallVec<[RwLockWriteGuard<'static, ()>; 4]>,
        _batch_gate: std::sync::MutexGuard<'static, ()>,
        at: usize,
        len: usize,
    },
    /// A change inside a batch this thread holds: nothing to wait for.
    Nested { range: Option<(usize, usize)> },
}

enum Batch {
    Global,
    Range { at: usize, len: usize, _gate: RwLockReadGuard<'static, ()> },
    Promoted { _gate: RwLockWriteGuard<'static, ()> },
}

thread_local! {
    /// Active batch on this thread. A range batch keeps its gate here so a
    /// nested remap can promote it while the outer guard owns its shards.
    static BATCH: std::cell::RefCell<Option<Batch>> = const { std::cell::RefCell::new(None) };
}

impl Drop for Remapping {
    fn drop(&mut self) {
        match self.0 {
            RemapLock::Global { range, .. } => {
                if let Some((at, len)) = range {
                    note_range_changed(at, len);
                } else {
                    note_memory_changed();
                }
                GLOBAL_MAP_SEQ.fetch_add(1, Ordering::Release);
                map_change_ends();
            }
            RemapLock::Range { at, len, .. } => {
                // Also invalidate VM scans if the OS call failed partway
                // through the change and never reported a finished view.
                note_range_changed(at, len);
                for i in mapping_shards(at, len) {
                    SHARD_SEQ[i].fetch_add(1, Ordering::Release);
                }
                map_change_ends();
            }
            RemapLock::Batch { .. } => {
                BATCH.set(None);
                GLOBAL_MAP_SEQ.fetch_add(1, Ordering::Release);
                map_change_ends();
            }
            RemapLock::RangeBatch { at, len, .. } => {
                let batch = BATCH.take();
                note_range_changed(at, len);
                for i in mapping_shards(at, len) {
                    SHARD_SEQ[i].fetch_add(1, Ordering::Release);
                }
                if matches!(batch, Some(Batch::Promoted { .. })) {
                    GLOBAL_MAP_SEQ.fetch_add(1, Ordering::Release);
                }
                map_change_ends();
            }
            // (the batch keeps the version odd until it ends)
            RemapLock::Nested { range: Some((at, len)) } => note_range_changed(at, len),
            RemapLock::Nested { range: None } => note_memory_changed(),
        }
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    global_remapping(None)
}

/// As [`title_memory_remapping`], for a change known to be within
/// `[at, at + len)`: only writes into title memory overlapping it are
/// cancelled ([`overlap_epoch`]).
pub fn title_memory_remapping_within(at: usize, len: usize) -> Remapping {
    global_remapping(Some((at, len)))
}

/// [`title_memory_remapping`] once around a batch of changes, each of
/// which asks for its own on this thread (and gets it without waiting):
/// readers wait for the batch once instead of for every change.
pub fn title_memory_remapping_batch() -> Remapping {
    if let Some(nested) = nested_remapping(None) {
        return nested;
    }
    let batch_gate = BATCH_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let gate = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    map_change_begins();
    // (SeqCst: an unlocked recheck of mapping_snapshot sees the change begun)
    GLOBAL_MAP_SEQ.fetch_add(1, Ordering::SeqCst);
    BATCH.set(Some(Batch::Global));
    Remapping(RemapLock::Batch { _gate: gate, _batch_gate: batch_gate })
}

/// A batch whose complete affected extent, including temporarily removed
/// views, is known before the first change.
pub fn title_memory_remapping_batch_range(at: usize, len: usize) -> Remapping {
    if let Some(nested) = nested_remapping(Some((at, len))) {
        return nested;
    }
    let batch_gate = BATCH_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let shards = mapping_shards(at, len)
        .map(|i| MAP_SHARDS[i].write().unwrap_or_else(|e| e.into_inner()))
        .collect();
    let gate = MAPPING.read().unwrap_or_else(|e| e.into_inner());
    map_change_begins();
    for i in mapping_shards(at, len) {
        SHARD_SEQ[i].fetch_add(1, Ordering::SeqCst);
    }
    BATCH.set(Some(Batch::Range { at, len, _gate: gate }));
    Remapping(RemapLock::RangeBatch { _shards: shards, _batch_gate: batch_gate, at, len })
}

fn nested_remapping(range: Option<(usize, usize)>) -> Option<Remapping> {
    BATCH.with_borrow_mut(|batch| {
        if let Batch::Range { at: lo, len: bytes, .. } = *batch.as_ref()?
            && !range.is_some_and(|(at, len)| at >= lo && at.saturating_add(len) <= lo.saturating_add(bytes))
        {
            tracing::warn!(outer = ?(lo, bytes), ?range, "nested remap outside its batch; taking the global mapping gate");
            // Keep the original shards locked. Waiters take shards before
            // MAPPING, so they cannot block this handoff while waiting on us.
            *batch = None;
            let gate = MAPPING.write().unwrap_or_else(|e| e.into_inner());
            GLOBAL_MAP_SEQ.fetch_add(1, Ordering::SeqCst);
            *batch = Some(Batch::Promoted { _gate: gate });
        }
        Some(Remapping(RemapLock::Nested { range }))
    })
}

fn global_remapping(range: Option<(usize, usize)>) -> Remapping {
    if let Some(nested) = nested_remapping(range) {
        return nested;
    }
    let batch_gate = BATCH_GATE.lock().unwrap_or_else(|e| e.into_inner());
    let gate = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    map_change_begins();
    // (SeqCst: an unlocked recheck of mapping_snapshot sees the change begun)
    GLOBAL_MAP_SEQ.fetch_add(1, Ordering::SeqCst);
    Remapping(RemapLock::Global { _gate: gate, _batch_gate: batch_gate, range })
}

/// Protects the whole affected range, including any old views that will be
/// temporarily removed to rebuild their unchanged ends.
pub fn title_memory_remapping_range(at: usize, len: usize) -> Remapping {
    if let Some(nested) = nested_remapping(Some((at, len))) {
        return nested;
    }
    let shards = mapping_shards(at, len)
        .map(|i| MAP_SHARDS[i].write().unwrap_or_else(|e| e.into_inner()))
        .collect();
    let gate = MAPPING.read().unwrap_or_else(|e| e.into_inner());
    map_change_begins();
    for i in mapping_shards(at, len) {
        SHARD_SEQ[i].fetch_add(1, Ordering::SeqCst);
    }
    Remapping(RemapLock::Range { _shards: shards, _gate: gate, at, len })
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading {
    _shards: SmallVec<[RwLockReadGuard<'static, ()>; 4]>,
    _gate: RwLockReadGuard<'static, ()>,
}

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    title_memory_reading_range(0, usize::MAX)
}

/// As [`title_memory_reading`], for just the supplied address range.
pub fn title_memory_reading_range(at: usize, len: usize) -> Reading {
    crate::held_sync::note_touch(at, len);
    let shards = mapping_shards(at, len).map(|i| MAP_SHARDS[i].read().unwrap_or_else(|e| e.into_inner())).collect();
    let gate = MAPPING.read().unwrap_or_else(|e| e.into_inner());
    Reading { _shards: shards, _gate: gate }
}

fn ready(lock: &RwLock<()>) -> Option<RwLockReadGuard<'_, ()>> {
    match lock.try_read() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// What [`title_memory_reading_ranges_now`] holds: the shards it took
/// without waiting. Only ranges it [`covers`](ShardReading::covers) stay
/// mapped while it lives.
pub(crate) struct ShardReading {
    _shards: SmallVec<[RwLockReadGuard<'static, ()>; 8]>,
    held: ShardSet,
    _gate: RwLockReadGuard<'static, ()>,
}

impl ShardReading {
    pub(crate) fn covers(&self, at: usize, len: usize) -> bool {
        self.held.covers(at, len)
    }
}

/// As [`title_memory_reading_now`] for several ranges, without failing all
/// of them for one contended shard: holds the free shards that overlap
/// `ranges`. `None` only if a change of every mapping is under way.
pub(crate) fn title_memory_reading_ranges_now(ranges: &[(usize, usize)]) -> Option<ShardReading> {
    for &(at, len) in ranges { crate::held_sync::note_touch(at, len); }
    let gate = ready(&MAPPING)?;
    let mut shards = SmallVec::new();
    let held = ShardSet::of(ranges).hold(|i| ready(&MAP_SHARDS[i]), &mut shards);
    Some(ShardReading { _shards: shards, held, _gate: gate })
}

/// [`title_memory_reading_range`] only if every lock can be taken without waiting.
pub(crate) fn title_memory_reading_now(at: usize, len: usize) -> Option<Reading> {
    crate::held_sync::note_touch(at, len);
    let gate = ready(&MAPPING)?;
    let mut shards = SmallVec::new();
    for i in mapping_shards(at, len) {
        shards.push(ready(&MAP_SHARDS[i])?);
    }
    Some(Reading { _shards: shards, _gate: gate })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    let _notify = crate::free_run::xmem::phase(crate::free_run::xmem::Phase::Notify);
    note_range_changed(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    // The Metal backend's no-copy wrappers there still show the old pages.
    #[cfg(windows)]
    crate::backend::metal::title_memory_remapped(at as u64, len as u64);
    BLOCKS.remapped(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // The block's leases are held across both checks: another thread
        // may have opened the block since this one faulted, and a copy may
        // have guarded it again since (then it is ours again, not read-only
        // for some other reason). Only the faulting block and the other
        // views of its page are waited for, not the guard as a whole.
        let opened = open(at, at + 1, Cause::Fault);
        if opened.any {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        let ours = writable(at);
        drop(opened);
        if ours {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { victory_core::host_pages::virtual_query(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        if !fault_tracking() {
            return;
        }
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        if !fault_tracking() {
            return;
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        if !fault_tracking() {
            return;
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        if !fault_tracking() {
            return;
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        if !fault_tracking() {
            return;
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The title's threads write guarded view blocks of their own while
    /// another checks them all again and again: every write faults into the
    /// handler or lands, none waits for the check as a whole, and once the
    /// writers are done one more check reports each block they wrote since
    /// the last.
    #[test]
    fn faults_on_many_threads_go_through_while_checks_guard() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        if !fault_tracking() {
            return;
        }
        const BLOCKS_PER: usize = 4;
        const THREADS: usize = 8;
        const SIZE: usize = THREADS * BLOCKS_PER * BLOCK;
        let (section, view, other) = two_views(SIZE);
        assert_eq!(writes(view, view + SIZE, true).map(|w| w.1.len()), Some(SIZE / PAGE));
        let stop = Arc::new(AtomicBool::new(false));
        let checker = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut checks = 0;
                while !stop.load(Ordering::Relaxed) {
                    assert!(writes(view, view + SIZE, true).is_some());
                    checks += 1;
                }
                checks
            })
        };
        let writers: Vec<_> = (0..THREADS)
            .map(|t| {
                std::thread::spawn(move || {
                    for n in 0..2000usize {
                        // Half through the checked view, half through the other.
                        let base = if n % 2 == 0 { view } else { other };
                        let at = base + (t * BLOCKS_PER + n % BLOCKS_PER) * BLOCK + 8 * (n % 64);
                        // SAFETY: inside our views; the handler opens guarded blocks.
                        unsafe { (at as *mut u64).write_volatile(n as u64) };
                    }
                })
            })
            .collect();
        for writer in writers {
            writer.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        assert!(checker.join().unwrap() > 0);
        let (now, written) = writes(view, view + SIZE, true).expect("view memory");
        assert!(written.iter().all(|&(_, w)| w <= now));
        // Guarded again, and nothing written since.
        let (later, again) = writes(view, view + SIZE, true).expect("view memory");
        assert!(again.iter().all(|&(_, w)| w <= now) && later > now);
        drop_views(section, &[view, other], SIZE);
    }

    /// A block written right after each check rests after a few: it stays
    /// writable (no more faults), and every check reports it written.
    #[test]
    fn a_block_written_after_every_check_rests_writable() {
        if !fault_tracking() || hot().threshold == 0 {
            return;
        }
        let (section, view, other) = two_views(BLOCK);
        let block = view / PAGE;
        let mut rested = false;
        for n in 0..4 * usize::from(hot().threshold) + 8 {
            let (now, written) = writes(view, view + BLOCK, true).expect("view memory");
            assert_eq!(written.last(), Some(&(block, now)), "reported written at check {n}");
            // Guarded, a check leaves it read-only; resting, writable.
            rested |= writable(view);
            // SAFETY: our view, opened by the handler when guarded.
            unsafe { ((view + 8) as *mut u64).write_volatile(n as u64) };
        }
        assert!(rested, "a hot block never rested");
        drop_views(section, &[view, other], BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use crate::map_shards::SHARD_BITS;
    use super::{
        SHARDS, mapping_shards, mapping_snapshot, mapping_version_sum, range_epoch,
        title_memory_reading, title_memory_reading_now, title_memory_reading_range,
        title_memory_remapping, title_memory_remapping_batch, title_memory_remapping_batch_range, title_memory_remapping_range,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn mapping_ranges_take_shards_in_order() {
        let size = 1 << SHARD_BITS;
        let shards = |at, len| mapping_shards(at, len).collect::<Vec<_>>();
        assert_eq!(shards(11 * size, 0), vec![]);
        assert_eq!(shards(11 * size - 1, 2), vec![10, 11]);
        assert_eq!(shards(SHARDS * size - 1, 2), vec![0, SHARDS - 1]);
        assert_eq!(shards(17 * size, SHARDS * size), (0..SHARDS).collect::<Vec<_>>());
    }

    #[test]
    fn direct_and_alias_windows_ignore_a_global_mapping_writer() {
        use crate::backend::metal_memory::{TitleRange, try_read_guest_window};

        let _serial = SERIAL.lock().unwrap();
        let (start, end) = (0x1000, 0x2000);
        let guest = TitleRange::Guest { start, end };
        let bounds = (start, end);
        let writer = title_memory_remapping();
        let wrap = |provenance| try_read_guest_window(provenance, bounds, None, title_memory_reading_now);
        assert!(matches!(wrap(TitleRange::Direct { start, end }), Ok(None)));
        assert!(matches!(wrap(TitleRange::Alias { address: start, start, end }), Ok(None)));
        assert!(wrap(guest).is_err());
        drop(writer);
        assert!(matches!(wrap(guest), Ok(Some(_))));
    }

    #[test]
    fn shard_reading_defers_only_ranges_on_a_remapping_shard() {
        let _serial = SERIAL.lock().unwrap();
        let local = 41 << SHARD_BITS;
        let remote = 83 << SHARD_BITS;
        let changing = title_memory_remapping_range(local, 1);
        std::thread::spawn(move || {
            let reading = super::title_memory_reading_ranges_now(&[(local, 1), (remote, 1)]).unwrap();
            assert!(!reading.covers(local, 1));
            assert!(reading.covers(remote, 1));
        })
        .join()
        .unwrap();
        drop(changing);
        let reading = super::title_memory_reading_ranges_now(&[(local, 1), (remote, 1)]).unwrap();
        assert!(reading.covers(local, 1) && reading.covers(remote, 1));
    }

    #[test]
    fn mapping_range_excludes_only_overlapping_readers_and_scans() {
        let _serial = SERIAL.lock().unwrap();
        let local = 37 << SHARD_BITS;
        let remote = 71 << SHARD_BITS;
        let (old, epoch) = (mapping_snapshot(local, 1).unwrap(), range_epoch(local, 1));
        let remote_version = mapping_snapshot(remote, 1).unwrap();
        let changing = title_memory_remapping_range(local, 1);
        std::thread::spawn(move || {
            assert!(title_memory_reading_now(local, 1).is_none());
            assert!(mapping_snapshot(local, 1).is_none());
            assert!(title_memory_reading_now(remote, 1).is_some());
            assert_eq!(mapping_snapshot(remote, 1), Some(remote_version));
        })
        .join()
        .unwrap();
        drop(changing);
        assert_ne!(mapping_snapshot(local, 1), Some(old));
        assert_ne!(range_epoch(local, 1), epoch);

        let reading = title_memory_reading_range(local, 1);
        let remote_writer = std::thread::spawn(move || drop(title_memory_remapping_range(remote, 1)));
        remote_writer.join().unwrap();
        drop(reading);
    }

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        let _serial = SERIAL.lock().unwrap();
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    #[test]
    fn range_batch_keeps_unrelated_shards_readable() {
        let _serial = SERIAL.lock().unwrap();
        let local = 55 << SHARD_BITS;
        let remote = 99 << SHARD_BITS;
        let before = mapping_snapshot(local, 1);
        let other = mapping_snapshot(remote, 1);
        let batch = title_memory_remapping_batch_range(local, 0x20_000);
        drop(title_memory_remapping_range(local, 0x10_000));
        drop(title_memory_remapping_range(local + 0x10_000, 0x10_000));
        std::thread::spawn(move || {
            assert!(mapping_snapshot(local, 1).is_none());
            assert_eq!(mapping_snapshot(remote, 1), other);
            assert!(title_memory_reading_now(remote, 1).is_some());
        }).join().unwrap();
        drop(batch);
        assert_ne!(mapping_snapshot(local, 1), before);
        assert!(title_memory_reading_now(local, 1).is_some());
    }

    #[test]
    fn out_of_bounds_nested_remap_promotes_the_rest_of_the_batch() {
        let _serial = SERIAL.lock().unwrap();
        let local = 55 << SHARD_BITS;
        let remote = 99 << SHARD_BITS;
        let other = 100 << SHARD_BITS;
        let batch = title_memory_remapping_batch_range(local, 1);
        assert!(title_memory_reading_now(other, 1).is_some());
        let before = mapping_snapshot(other, 1);
        drop(title_memory_remapping_range(remote, 1));
        assert!(title_memory_reading_now(local, 1).is_none());
        assert!(title_memory_reading_now(other, 1).is_none());
        assert!(mapping_snapshot(other, 1).is_none());
        drop(batch);
        assert!(title_memory_reading_now(local, 1).is_some());
        assert!(title_memory_reading_now(other, 1).is_some());
        assert_ne!(mapping_snapshot(other, 1), before);
    }

    /// A batch holds title memory still once: the changes inside it ask
    /// again on the same thread and go through without waiting for
    /// themselves, no read in place begins until the batch ends, scans see
    /// the batch as one change, and a change after it waits as before.
    #[test]
    fn a_batch_holds_title_memory_still_once_for_its_changes() {
        let _serial = SERIAL.lock().unwrap();
        let at = 53 << SHARD_BITS;
        let before = mapping_snapshot(at, 1);
        let batch = title_memory_remapping_batch();
        // (the runtime's map_alias, page by page: would hang if it waited)
        drop(title_memory_remapping_range(at, 1));
        drop(title_memory_remapping_range(at + 0x1_0000, 1));
        drop(title_memory_remapping());
        std::thread::spawn(move || {
            assert!(title_memory_reading_now(at, 1).is_none(), "a read began during a batch");
            assert!(mapping_snapshot(at, 1).is_none(), "a scan saw the middle of a batch");
        })
        .join()
        .unwrap();
        drop(batch);
        assert!(before.is_none() || mapping_snapshot(at, 1) != before);
        // No longer held: a change waits for a read in place again.
        let reading = title_memory_reading();
        let changed = Arc::new(AtomicBool::new(false));
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                let _changing = title_memory_remapping_range(at, 1);
                changed.store(true, Ordering::SeqCst);
            })
        };
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "a change after the batch did not wait");
        drop(reading);
        change.join().unwrap();
    }

    #[test]
    fn mapping_version_sum_handles_wide_ranges_without_allocating() {
        let _serial = SERIAL.lock().unwrap();
        let at = 12 << SHARD_BITS;
        let len = 12 << SHARD_BITS; // 192 MiB (> 8 shards)
        let before = mapping_version_sum(at, len).expect("idle mapping sum");
        assert_eq!(mapping_version_sum(at, len), Some(before));

        let mid = at + (9 << SHARD_BITS);
        let held = title_memory_remapping_range(mid, 4096);
        assert_eq!(mapping_version_sum(at, len), None, "busy shard rejects");
        drop(held);

        let after = mapping_version_sum(at, len).expect("released mapping sum");
        assert!(after > before, "monotonic sum advances across remap");
    }

    /// L4-AQ `skip_overlap` rechecks its reads against `mapping_activity`:
    /// every kind of remap guard makes it `None` while held (the change is
    /// under way, before the OS call) and moves it once dropped, nested
    /// changes inside a batch included.
    #[test]
    fn every_remap_guard_moves_mapping_activity() {
        let (at, len) = (0x7f00_0000_0000usize, 0x4000usize);
        use super::{Remapping, mapping_activity, title_memory_remapping, title_memory_remapping_batch,
            title_memory_remapping_batch_range, title_memory_remapping_range, title_memory_remapping_within};
        let guards: [(&str, fn() -> Remapping); 5] = [
            ("remapping", || title_memory_remapping()),
            ("within", || title_memory_remapping_within(0x7f00_0000_0000, 0x4000)),
            ("batch", || title_memory_remapping_batch()),
            ("batch_range", || title_memory_remapping_batch_range(0x7f00_0000_0000, 0x4000)),
            ("range", || title_memory_remapping_range(0x7f00_0000_0000, 0x4000)),
        ];
        for (name, take) in guards {
            let before = loop {
                if let Some(seen) = mapping_activity() { break seen; }
                std::thread::yield_now();
            };
            let held = take();
            assert_eq!(mapping_activity(), None, "{name}: under way");
            if name.starts_with("batch") {
                let nested = title_memory_remapping_range(at, len);
                assert_eq!(mapping_activity(), None, "{name}: nested");
                drop(nested);
            }
            drop(held);
            let after = loop {
                if let Some(seen) = mapping_activity() { break seen; }
                std::thread::yield_now();
            };
            assert!(after > before, "{name}: {before} -> {after}");
        }
    }
}
