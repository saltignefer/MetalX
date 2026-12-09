//! The title's physical page pool on Metal memory (design F1
//! unit U1). Each section of the pool xmem allocates
//! (`XMemAllocatePhysicalPages`) is a Shared placement heap and one buffer
//! over all of it ([`Device::new_pool_heap`], `VM_PoolHeapNew`). The heap's
//! pages are shown at the section's alias (xmem's anonymous allocation,
//! replaced whole by a `mach_vm_remap` of the buffer's contents), and from
//! there in title reservations by the host remap, as with the anonymous
//! pool. Metal owns the memory: anonymous and resident from creation. The
//! residency commit does not wire it (the S10 probe: `commit_wired_mib=0`).
//!
//! Here: what does not need a device (sizing, fallback reasons and their
//! counters, the order a section's memory is settled in, the registry of
//! sections by alias address), and on Windows the heap itself and the
//! registry of live sections' buffers ([`buffer_for`]).
//!
//! Unit U2 ([`alias_active`]): a title range
//! that resolves to a pool section's alias is answered with the section's
//! buffer and the offset in it, instead of a no-copy wrapper over the alias
//! (`chunks.rs`). The buffer is not a wrapper: no span, wrapped budget,
//! residency change or eviction. It leaves with its section
//! ([`retire_within`], from `Chunks::evict` at the alias's release).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// A pool page: what the title maps, and what a section's length is a multiple of.
pub const PAGE: u64 = 64 << 10;
/// The host's page (16 KiB on Apple Silicon, under Rosetta too): what
/// `mach_vm_remap` moves, so the heap's contents must start on one.
pub const HOST_PAGE: u64 = 16 << 10;

/// Why a section (or the whole pool) is not on Metal memory. Each is
/// counted ([`count_fallback`]); a section that falls back is anonymous
/// memory whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// The pool needs the anonymous pool and host remap, both granted.
    /// For the whole pool.
    NeedsAnonPool,
    /// No Metal backend (`VICTORY_METAL` off, or it could not start). For the whole pool.
    NoBackend,
    /// victorymetal.dll or its unix side lacks `VM_PoolHeapNew`. For the whole pool.
    NoBridgeCall,
    /// The pool's residency set could not be made. For the whole pool.
    NoResidencySet,
    /// The section's length is 0 or not a multiple of [`PAGE`].
    BadLength,
    /// `VM_PoolHeapNew` failed for this section (the unix call itself).
    CallFailed,
    /// Longer than the device's `maxBufferLength`.
    TooLarge,
    /// `newHeapWithDescriptor:` refused.
    HeapRefused,
    /// The heap refused the buffer over it.
    BufferRefused,
    /// The buffer has no CPU address.
    NoContents,
    /// The heap is smaller than asked, or its contents or GPU address unusable.
    BadHeap,
    /// The heap's pages could not be shown at the section's alias.
    RemapFailed,
}

impl Fallback {
    pub const ALL: [Fallback; 12] = [
        Self::NeedsAnonPool,
        Self::NoBackend,
        Self::NoBridgeCall,
        Self::NoResidencySet,
        Self::BadLength,
        Self::CallFailed,
        Self::TooLarge,
        Self::HeapRefused,
        Self::BufferRefused,
        Self::NoContents,
        Self::BadHeap,
        Self::RemapFailed,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::NeedsAnonPool => "needs_anon_pool",
            Self::NoBackend => "no_backend",
            Self::NoBridgeCall => "no_bridge_call",
            Self::NoResidencySet => "no_residency_set",
            Self::BadLength => "bad_length",
            Self::CallFailed => "call_failed",
            Self::TooLarge => "too_large",
            Self::HeapRefused => "heap_refused",
            Self::BufferRefused => "buffer_refused",
            Self::NoContents => "no_contents",
            Self::BadHeap => "bad_heap",
            Self::RemapFailed => "remap_failed",
        }
    }

    /// Whether it refuses the whole pool (decided once), not one section.
    pub fn whole_pool(self) -> bool {
        matches!(self, Self::NeedsAnonPool | Self::NoBackend | Self::NoBridgeCall | Self::NoResidencySet)
    }

    /// `VM_POOL_HEAP_*` (`winemetal_thunks.h`): `None` for `VM_POOL_HEAP_OK`.
    pub fn from_status(status: u32) -> Option<Self> {
        match status {
            0 => None,
            1 => Some(Self::TooLarge),
            2 => Some(Self::HeapRefused),
            3 => Some(Self::BufferRefused),
            4 => Some(Self::NoContents),
            _ => Some(Self::BadHeap),
        }
    }
}

static FALLBACKS: [AtomicU64; Fallback::ALL.len()] = [const { AtomicU64::new(0) }; Fallback::ALL.len()];

/// Counts a fallback; the count of its reason so far.
pub fn count_fallback(why: Fallback) -> u64 {
    let index = Fallback::ALL.iter().position(|&f| f == why).expect("every reason is in ALL");
    FALLBACKS[index].fetch_add(1, Ordering::Relaxed) + 1
}

/// Fallbacks since the start, by reason, in [`Fallback::ALL`] order.
pub fn fallbacks() -> [u64; Fallback::ALL.len()] {
    std::array::from_fn(|i| FALLBACKS[i].load(Ordering::Relaxed))
}

/// `reason=count` for each reason counted, comma-separated; `none` without any.
pub fn fallback_summary(counts: &[u64; Fallback::ALL.len()]) -> String {
    let parts: Vec<String> = Fallback::ALL
        .iter()
        .zip(counts)
        .filter(|&(_, &n)| n != 0)
        .map(|(f, n)| format!("{}={n}", f.name()))
        .collect();
    if parts.is_empty() { "none".into() } else { parts.join(",") }
}

/// Sections on heaps now and since the start, for the view census.
/// `made == live_sections + released` always; `lingering` of the live
/// ones have had their alias freed and wait for the last clone of their
/// buffer ([`Lingering`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub live_sections: u64,
    pub live_bytes: u64,
    pub made: u64,
    pub create_us: u64,
    pub commit_us: u64,
    /// Sections whose heap was released.
    pub released: u64,
    /// Sections whose alias is freed and whose heap is kept for clones of its buffer, now.
    pub lingering: u64,
    /// Sections that lingered, since the start.
    pub lingered: u64,
}

/// The counters behind [`Totals`]; one for the process ([`totals`]).
pub struct Census([AtomicU64; 8]);

impl Census {
    pub const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 8])
    }

    /// A section put on a heap of `bytes`, made and committed in the times given.
    pub fn made(&self, bytes: u64, create_us: u64, commit_us: u64) {
        self.0[0].fetch_add(1, Ordering::Relaxed);
        self.0[1].fetch_add(bytes, Ordering::Relaxed);
        self.0[2].fetch_add(1, Ordering::Relaxed);
        self.0[3].fetch_add(create_us, Ordering::Relaxed);
        self.0[4].fetch_add(commit_us, Ordering::Relaxed);
    }

    /// A section of `bytes` released with its heap.
    pub fn released(&self, bytes: u64) {
        self.0[0].fetch_sub(1, Ordering::Relaxed);
        self.0[1].fetch_sub(bytes, Ordering::Relaxed);
        self.0[5].fetch_add(1, Ordering::Relaxed);
    }

    /// `n` sections began to linger (their alias freed, their heap kept).
    pub fn lingering(&self, n: u64) {
        self.0[6].fetch_add(n, Ordering::Relaxed);
        self.0[7].fetch_add(n, Ordering::Relaxed);
    }

    /// `n` lingering sections let go: their heaps are released next.
    pub fn let_go(&self, n: u64) {
        self.0[6].fetch_sub(n, Ordering::Relaxed);
    }

    pub fn totals(&self) -> Totals {
        let [live_sections, live_bytes, made, create_us, commit_us, released, lingering, lingered] =
            std::array::from_fn(|i| self.0[i].load(Ordering::Relaxed));
        Totals { live_sections, live_bytes, made, create_us, commit_us, released, lingering, lingered }
    }
}

impl Default for Census {
    fn default() -> Self {
        Self::new()
    }
}

static CENSUS: Census = Census::new();

/// Notes a section put on a heap of `bytes`, made and committed in the times given.
pub fn note_made(bytes: u64, create_us: u64, commit_us: u64) {
    CENSUS.made(bytes, create_us, commit_us);
}

/// Notes a section of `bytes` released with its heap.
pub fn note_released(bytes: u64) {
    CENSUS.released(bytes);
}

pub fn totals() -> Totals {
    CENSUS.totals()
}

/// Sections whose alias is freed while clones of their heap buffer are
/// still held (recording caches, recorded commands): the heap stays until
/// the last clone is gone, so a binding a clone still makes reads live
/// memory and `MTLDevice.currentAllocatedSize`, `HEAP_BYTES` and the census
/// all drop at the heap's actual release. Counted in `census`.
pub struct Lingering<T> {
    kept: Vec<T>,
}

impl<T> Default for Lingering<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Lingering<T> {
    pub const fn new() -> Self {
        Self { kept: Vec::new() }
    }

    /// `memory` to release now, if `referenced` says nothing else holds its
    /// buffer; else kept here until [`Lingering::take_unreferenced`] finds it free.
    pub fn release(&mut self, memory: T, referenced: impl Fn(&T) -> bool, census: &Census) -> Option<T> {
        if !referenced(&memory) {
            return Some(memory);
        }
        self.kept.push(memory);
        census.lingering(1);
        None
    }

    /// The kept sections nothing references any more, taken out: release
    /// each once the GPU work submitted so far has completed.
    pub fn take_unreferenced(&mut self, referenced: impl Fn(&T) -> bool, census: &Census) -> Vec<T> {
        if self.kept.is_empty() {
            return Vec::new();
        }
        let (free, kept) = std::mem::take(&mut self.kept).into_iter().partition(|m| !referenced(m));
        self.kept = kept;
        let free: Vec<T> = free;
        census.let_go(free.len() as u64);
        free
    }

    pub fn len(&self) -> usize {
        self.kept.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }
}

/// [`Lingering::release`] counted in the process's census.
pub fn linger_or_release<T>(lingering: &mut Lingering<T>, memory: T, referenced: impl Fn(&T) -> bool) -> Option<T> {
    lingering.release(memory, referenced, &CENSUS)
}

/// [`Lingering::take_unreferenced`] counted in the process's census.
pub fn take_unreferenced<T>(lingering: &mut Lingering<T>, referenced: impl Fn(&T) -> bool) -> Vec<T> {
    lingering.take_unreferenced(referenced, &CENSUS)
}

/// U2 alias ranges answered from the recording thread's fast windows
/// (`metal_fast_slots`), which do not pass through `Chunks`.
static FAST_HITS: AtomicU64 = AtomicU64::new(0);

/// Counts an alias range answered by a pool buffer from a fast window.
pub fn note_fast_hit() {
    FAST_HITS.fetch_add(1, Ordering::Relaxed);
}

/// `counts` (from `Chunks::stats`) with the fast-window hits so far.
pub fn with_fast_hits(counts: AliasCounts) -> AliasCounts {
    AliasCounts { fast_hits: FAST_HITS.load(Ordering::Relaxed), ..counts }
}

/// What Metal counts allocated for the pool's live heaps (`heap.size`
/// each), from the heap's creation until its release.
static HEAP_BYTES: AtomicU64 = AtomicU64::new(0);

/// The bytes of the pool's live heaps in `MTLDevice.currentAllocatedSize`.
pub fn live_heap_bytes() -> u64 {
    HEAP_BYTES.load(Ordering::Acquire)
}

/// `allocated` (a reading of `currentAllocatedSize`, or what Metal counts
/// for the process) less `pool` bytes of pool heaps: what admission
/// compares with its limits. The pool is title memory, as the anonymous
/// pool is, and no-copy wrappers over its pages count their bytes again
/// (as wrapped), so the heaps count as neither wrapped nor non-wrapped.
/// `pool` 0 (no heap, the switch off) returns `allocated` unchanged.
pub fn subtract_pool(allocated: u64, pool: u64) -> u64 {
    allocated.saturating_sub(pool)
}

/// [`subtract_pool`] with the heaps live now.
pub fn without_pool(allocated: u64) -> u64 {
    subtract_pool(allocated, live_heap_bytes())
}

/// Whether sections go on heaps, decided once for the process at the first
/// section (or the first reservation of 64 KiB pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The switch is unset: nothing here runs, the pool is as before.
    Off,
    /// The switch is set but cannot hold for any section.
    Refused(Fallback),
    /// Every section asks for a heap.
    Metal,
}

/// The pool's [`Mode`]: `anon_pool` and `backend` are asked in that order.
/// `backend` brings the Metal device up if it
/// is not yet (the first section may come before the title's first GPU use).
pub fn decide(anon_pool: impl FnOnce() -> bool, backend: impl FnOnce() -> Result<(), Fallback>) -> Mode {
    if !anon_pool() {
        return Mode::Refused(Fallback::NeedsAnonPool);
    }
    match backend() {
        Ok(()) => Mode::Metal,
        Err(why) => Mode::Refused(why),
    }
}

/// What a section of `len` bytes asks of the bridge: the length itself,
/// checked to be whole pool pages.
pub fn plan(len: u64) -> Result<u64, Fallback> {
    if len == 0 || !len.is_multiple_of(PAGE) {
        return Err(Fallback::BadLength);
    }
    Ok(len)
}

/// Whether a heap the bridge made can hold a section of `len` bytes: at
/// least that large, its contents on a host page (for `mach_vm_remap`),
/// and a GPU address. The buffer's length is not reported: the bridge
/// makes it with `newBufferWithLength:len` and returns it only if Metal
/// made it, so it is `len` long.
pub fn check(len: u64, heap_size: u64, contents: u64, gpu_address: u64) -> Result<(), Fallback> {
    if heap_size < len || contents == 0 || !contents.is_multiple_of(HOST_PAGE) || gpu_address == 0 {
        return Err(Fallback::BadHeap);
    }
    Ok(())
}

/// Where a section's pages come from, settled before any of them is
/// published.
#[derive(Debug, PartialEq, Eq)]
pub enum Backing<H> {
    /// The alias shows the heap `H`, whole.
    Heap(H),
    /// The alias is anonymous memory, whole; why, unless [`Mode`] is not `Metal`.
    Anonymous(Option<Fallback>),
}

/// The memory of one section of `len` bytes: the alias `reserve` makes
/// (committed anonymous memory), and in [`Mode::Metal`] a heap `make`
/// makes, shown there whole by `remap`. Nothing of the section is published
/// before this returns, so its pages are all on one kind of memory:
///
/// - the alias is anonymous until `remap` replaces it whole (one
///   `mach_vm_remap` of the full length);
/// - a heap refused leaves the alias untouched: anonymous;
/// - a `remap` that fails may have replaced part of the alias, so that
///   alias is given back (`release`, before the heap it may show is
///   released) and a fresh one made: anonymous.
///
/// `None` only if `reserve` fails.
pub fn back_section<V, H>(
    mode: Mode,
    len: u64,
    mut reserve: impl FnMut() -> Option<V>,
    release: impl FnOnce(V),
    make: impl FnOnce(u64) -> Result<H, Fallback>,
    remap: impl FnOnce(&V, &H) -> bool,
) -> Option<(V, Backing<H>)> {
    let alias = reserve()?;
    if mode != Mode::Metal {
        return Some((alias, Backing::Anonymous(None)));
    }
    let heap = match plan(len).and_then(make) {
        Ok(heap) => heap,
        Err(why) => return Some((alias, Backing::Anonymous(Some(why)))),
    };
    if remap(&alias, &heap) {
        return Some((alias, Backing::Heap(heap)));
    }
    release(alias);
    drop(heap);
    Some((reserve()?, Backing::Anonymous(Some(Fallback::RemapFailed))))
}

/// Whether U2 answers alias ranges from the pool: set once, when xmem
/// decides the pool's [`Mode`] (`victory_gpu::metal_pool::decide`).
static ALIAS: AtomicBool = AtomicBool::new(false);

/// U2 is on for this run: the pool on Metal heaps. Refused, alias ranges
/// are wrapped as before.
pub fn alias_on(pool: Mode) -> bool {
    pool == Mode::Metal
}

pub fn set_alias_active(on: bool) {
    ALIAS.store(on, Ordering::Release);
}

/// Whether alias ranges ask the pool first ([`alias_on`] as decided).
pub fn alias_active() -> bool {
    ALIAS.load(Ordering::Acquire)
}

/// Why an alias range with U2 on is not answered by a pool buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AliasFallback {
    /// In no section on a heap (one the pool left anonymous): wrapped, as before.
    NotInPool,
    /// Starts in a section and runs past its end: wrapped, as before (the
    /// wrapper path refuses past the section too).
    PastSection,
    /// The section is being retired: no answer, and no wrapper over a heap
    /// about to be released.
    Retiring,
}

impl AliasFallback {
    pub const ALL: [AliasFallback; 3] = [Self::NotInPool, Self::PastSection, Self::Retiring];

    pub fn name(self) -> &'static str {
        match self {
            Self::NotInPool => "not_in_pool",
            Self::PastSection => "past_section",
            Self::Retiring => "retiring",
        }
    }

    /// Whether the range is left to the wrappers (else it has no answer).
    pub fn wraps(self) -> bool {
        self != Self::Retiring
    }
}

/// Alias ranges answered by a pool buffer, and fallbacks by reason
/// ([`AliasFallback::ALL`] order): cumulative in `Chunks::stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AliasCounts {
    /// Answered in `Chunks`.
    pub hits: u64,
    /// Answered from a fast window ([`with_fast_hits`]).
    pub fast_hits: u64,
    pub fallbacks: [u64; AliasFallback::ALL.len()],
}

impl AliasCounts {
    pub const ZERO: Self = Self { hits: 0, fast_hits: 0, fallbacks: [0; AliasFallback::ALL.len()] };

    /// Every alias range a pool buffer answered: what `buf_prov_alias`
    /// (the census of descriptor windows by provenance) compares with.
    pub fn all_hits(&self) -> u64 {
        self.hits + self.fast_hits
    }

    pub fn note<T>(&mut self, answer: &Result<T, AliasFallback>) {
        match answer {
            Ok(_) => self.hits += 1,
            Err(why) => self.fallbacks[AliasFallback::ALL.iter().position(|f| f == why).expect("every reason is in ALL")] += 1,
        }
    }

    /// What was counted since `before` (an earlier reading of the same counts).
    pub fn since(self, before: Self) -> Self {
        Self {
            hits: self.hits.saturating_sub(before.hits),
            fast_hits: self.fast_hits.saturating_sub(before.fast_hits),
            fallbacks: std::array::from_fn(|i| self.fallbacks[i].saturating_sub(before.fallbacks[i])),
        }
    }

    /// `reason=count` for each reason counted, comma-separated; `none` without any.
    pub fn fallback_summary(&self) -> String {
        let parts: Vec<String> = AliasFallback::ALL
            .iter()
            .zip(self.fallbacks)
            .filter(|&(_, n)| n != 0)
            .map(|(f, n)| format!("{}={n}", f.name()))
            .collect();
        if parts.is_empty() { "none".into() } else { parts.join(",") }
    }
}

/// U2's answer for alias addresses `[at, at + len)`: the value of the
/// section holding all of it and the offset of `at` there, unless `live`
/// says the section is retiring.
pub fn answer<T: Clone>(registry: &Registry<T>, at: u64, len: u64, live: impl FnOnce(&T) -> bool) -> Result<(T, u64), AliasFallback> {
    let Some(hit) = registry.find(at, len) else {
        return Err(if registry.find(at, 0).is_some() { AliasFallback::PastSection } else { AliasFallback::NotInPool });
    };
    if !live(&hit.value) {
        return Err(AliasFallback::Retiring);
    }
    Ok((hit.value, hit.offset))
}

/// The values of the live sections wholly inside `[at, at + len)`, each
/// ended (`end`) as it is taken: a second call takes none of them again.
pub fn retire<T: Clone>(registry: &Registry<T>, at: u64, len: u64, live: impl Fn(&T) -> bool, end: impl Fn(&T)) -> Vec<T> {
    registry.within(at, len).filter(|value| live(value)).map(|value| {
        end(value);
        value.clone()
    }).collect()
}

/// A section found by address: what it holds, where it starts and how long
/// it is, and the offset of the address asked about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit<T> {
    pub value: T,
    pub start: u64,
    pub len: u64,
    pub offset: u64,
}

/// Sections by alias address: `start -> (end, value)`.
#[derive(Debug)]
pub struct Registry<T> {
    sections: BTreeMap<u64, (u64, T)>,
}

impl<T> Default for Registry<T> {
    fn default() -> Self {
        Self { sections: BTreeMap::new() }
    }
}

impl<T: Clone> Registry<T> {
    pub const fn new() -> Self {
        Self { sections: BTreeMap::new() }
    }

    /// Adds the section `[start, start + len)`; false (nothing added) if it
    /// is empty, wraps, or overlaps one already there.
    pub fn insert(&mut self, start: u64, len: u64, value: T) -> bool {
        let Some(end) = start.checked_add(len).filter(|_| len != 0) else { return false };
        let before = self.sections.range(..end).next_back().is_some_and(|(_, &(e, _))| e > start);
        if before {
            return false;
        }
        self.sections.insert(start, (end, value));
        true
    }

    /// The section holding all of `[at, at + len)` (`len` 0 asks about `at` alone).
    pub fn find(&self, at: u64, len: u64) -> Option<Hit<T>> {
        let (&start, (end, value)) = self.sections.range(..=at).next_back()?;
        let last = at.checked_add(len.max(1))?;
        (last <= *end).then(|| Hit { value: value.clone(), start, len: end - start, offset: at - start })
    }

    /// Forgets the section starting at `start` if `ours` says it holds the
    /// caller's value: a section freed and made again at the same address
    /// in the meantime keeps its entry.
    pub fn remove_if(&mut self, start: u64, ours: impl FnOnce(&T) -> bool) -> Option<T> {
        if !ours(&self.sections.get(&start)?.1) {
            return None;
        }
        self.sections.remove(&start).map(|(_, value)| value)
    }

    /// The sections wholly inside `[at, at + len)`.
    pub fn within(&self, at: u64, len: u64) -> impl Iterator<Item = &T> {
        let end = at.saturating_add(len);
        self.sections.range(at..end).filter(move |(_, (stop, _))| *stop <= end).map(|(_, (_, value))| value)
    }

    pub fn len(&self) -> usize {
        self.sections.len()
    }

    /// Every section's value, in address order.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.sections.values().map(|(_, value)| value)
    }

    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }
}

/// Sections that began retiring (`unregister`, `retire_within`): moved
/// after their buffers' spans end. A reader that reads the count first and
/// then finds a section's span live, and later reads the count unchanged,
/// knows that section did not begin retiring in between.
static SECTION_RETIRES: AtomicU64 = AtomicU64::new(0);

/// How many pool sections began retiring so far. An answer kept across
/// threads without the section's buffer holds while this has not moved.
pub fn section_retires() -> u64 {
    SECTION_RETIRES.load(Ordering::Acquire)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn note_section_retire() {
    SECTION_RETIRES.fetch_add(1, Ordering::AcqRel);
}

#[cfg(windows)]
pub use metal::*;

#[cfg(windows)]
mod metal {
    use std::sync::RwLock;

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{AliasFallback, Fallback, HEAP_BYTES, Registry, answer, check, note_section_retire, plan, retire};
    use crate::{Buffer, Device, Object, ResidencyAllocation, sys};

    /// `struct vm_pool_heap_params` (`winemetal_thunks.h`).
    #[repr(C)]
    #[derive(Default)]
    struct Params {
        device: u64,
        length: u64,
        heap: u64,
        buffer: u64,
        contents: u64,
        gpu_address: u64,
        heap_size: u64,
        max_buffer_length: u64,
        create_ns: u64,
        backing_ns: u64,
        status: u32,
        pad: u32,
    }

    const _: () = assert!(size_of::<Params>() == 88);

    /// What `VM_PoolHeapNew` makes a section's buffer with
    /// (`MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`,
    /// `vm_unix.m`), so texture views over it ask for the same.
    pub const BUFFER_OPTIONS: sys::WMTResourceOptions = sys::WMTResourceOptions(
        sys::WMTResourceOptions::WMTResourceStorageModeShared.0 | sys::WMTResourceOptions::WMTResourceHazardTrackingModeUntracked.0,
    );

    type Call = unsafe extern "C" fn(*mut Params) -> i32;

    fn export() -> Option<Call> {
        static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let f = *F.get_or_init(|| sys::symbol(b"VM_PoolHeapNew\0") as usize);
        // SAFETY: winemetal_thunks.h's signature.
        (f != 0).then(|| unsafe { core::mem::transmute::<usize, Call>(f) })
    }

    /// Whether victorymetal.dll has `VM_PoolHeapNew`.
    pub fn available() -> bool {
        export().is_some()
    }

    /// A section's heap and the buffer over all of it; released when the
    /// last clone of each is.
    pub struct PoolHeap {
        heap: Object,
        buffer: Buffer,
        /// Where the CPU sees the heap's first byte (host memory, unknown to Wine).
        pub contents: u64,
        pub gpu_address: u64,
        pub len: u64,
        /// `heap.size`: what Metal counts allocated for it.
        pub heap_size: u64,
        pub max_buffer_length: u64,
        pub create_us: u64,
        pub backing_us: u64,
    }

    impl Drop for PoolHeap {
        /// Before the heap itself is released (fields drop after this): a
        /// reading taken in between counts the heap, as it should not yet
        /// be subtracted.
        fn drop(&mut self) {
            HEAP_BYTES.fetch_sub(self.heap_size, Ordering::AcqRel);
            crate::bridge_diet::invalidate();
        }
    }

    /// `MTLDevice.currentAllocatedSize` less the pool's live heaps
    /// ([`super::without_pool`]): every admission reading of the device's
    /// allocations. Without heaps, the reading itself.
    /// With the bridge diet a recent reading may answer
    /// ([`crate::bridge_diet::current_allocated_size`]).
    pub fn allocated_without_pool(device: &Device) -> u64 {
        super::without_pool(crate::bridge_diet::current_allocated_size(device))
    }

    /// [`allocated_without_pool`] read now, never a reused reading: the
    /// re-check after releasing memory for an allocation.
    pub fn allocated_without_pool_fresh(device: &Device) -> u64 {
        super::without_pool(crate::bridge_diet::current_allocated_size_fresh(device))
    }

    impl PoolHeap {
        /// The buffer over the whole heap: a section's `P(s)`.
        pub fn buffer(&self) -> &Buffer {
            &self.buffer
        }

        /// The heap and its buffer, for the pool's residency set.
        pub fn residency_allocations(&self) -> [ResidencyAllocation; 2] {
            [ResidencyAllocation::from_backing(&self.heap), self.buffer.residency_allocation()]
        }
    }

    impl Device {
        /// A Shared placement heap of at least `len` bytes and a buffer
        /// over all of it (`VM_PoolHeapNew`); why not, counted by the caller.
        pub fn new_pool_heap(&self, len: u64) -> Result<PoolHeap, Fallback> {
            let len = plan(len)?;
            let call = export().ok_or(Fallback::NoBridgeCall)?;
            let mut params = Params { device: self.handle(), length: len, ..Params::default() };
            // SAFETY: a writable struct of the C layout; the device is live.
            if unsafe { call(&mut params) } == 0 {
                return Err(Fallback::CallFailed);
            }
            // Owned (+1) as soon as returned, so a refusal below releases them.
            let heap = Object::adopt_allocation(params.heap, 0);
            let buffer = Object::adopt(params.buffer);
            if let Some(why) = Fallback::from_status(params.status) {
                return Err(why);
            }
            let (Some(heap), Some(object)) = (heap, buffer) else { return Err(Fallback::BadHeap) };
            check(len, params.heap_size, params.contents, params.gpu_address)?;
            let buffer = Buffer {
                object,
                gpu_address: params.gpu_address,
                len,
                cpu_address: Some(params.contents),
                guest: false,
                guest_window: None,
                span_live: None,
                options: BUFFER_OPTIONS,
                pool: true,
            };
            HEAP_BYTES.fetch_add(params.heap_size, Ordering::AcqRel);
            crate::bridge_diet::invalidate();
            Ok(PoolHeap {
                heap,
                buffer,
                contents: params.contents,
                gpu_address: params.gpu_address,
                len,
                heap_size: params.heap_size,
                max_buffer_length: params.max_buffer_length,
                create_us: params.create_ns / 1000,
                backing_us: params.backing_ns / 1000,
            })
        }
    }

    static SECTIONS: RwLock<Registry<Buffer>> = RwLock::new(Registry::new());

    /// Makes the heap's `buffer` the answer for the section whose alias is
    /// `[start, start + len)`. What is answered is a reference to the same
    /// buffer with no CPU address (the heap's contents are a host address
    /// Wine does not know) and a validity of its own that every clone
    /// shares: [`retire_within`] and [`unregister`] end it, so a clone kept
    /// past the section reads as stale (`Buffer::span_live`).
    pub fn register(start: u64, len: u64, buffer: &Buffer) -> bool {
        let answer = Buffer {
            cpu_address: None,
            guest: false,
            guest_window: None,
            span_live: Some(Arc::new(AtomicBool::new(true))),
            ..buffer.clone()
        };
        SECTIONS.write().unwrap_or_else(|e| e.into_inner()).insert(start, len, answer)
    }

    /// Forgets the section whose alias starts at `start` if it still holds
    /// `buffer`: before the alias is freed, so a section made at the same
    /// address afterwards is never answered with this one's buffer, nor
    /// loses its entry.
    pub fn unregister(start: u64, buffer: &Buffer) -> Option<Buffer> {
        let removed = SECTIONS.write().unwrap_or_else(|e| e.into_inner()).remove_if(start, |kept| kept.handle() == buffer.handle());
        removed.inspect(|buffer| {
            buffer.invalidate_span();
            note_section_retire();
        })
    }

    /// For alias addresses `[at, at + len)` inside one section on a heap:
    /// the buffer over that heap and the offset of `at` in it (`at` minus
    /// the section's alias start). Not answered outside the pool's heaps,
    /// past a section's end, or once the section is retiring. The buffer
    /// is a new reference, as long as the section (whose length it has;
    /// the heap may be larger) and resident only in the pool's residency
    /// set; untracked, like the heap.
    pub fn buffer_for(at: u64, len: u64) -> Result<(Buffer, u64), AliasFallback> {
        let sections = SECTIONS.read().unwrap_or_else(|e| e.into_inner());
        if sections.is_empty() {
            return Err(AliasFallback::NotInPool);
        }
        answer(&*sections, at, len, Buffer::span_live)
    }

    /// The section holding alias address `at`: its buffer (live or not:
    /// the caller asks [`Buffer::span_live`] when it uses it), its alias
    /// start and its length. For a caller that answers many addresses of
    /// one section ([`answer`] per address, without the lock and clone).
    pub fn section_at(at: u64) -> Option<(Buffer, u64, u64)> {
        let sections = SECTIONS.read().unwrap_or_else(|e| e.into_inner());
        sections.find(at, 0).map(|hit| (hit.value, hit.start, hit.len))
    }

    /// The GPU ranges (address, length) of the live sections' buffers.
    pub fn live_gpu_ranges() -> Vec<(u64, u64)> {
        let sections = SECTIONS.read().unwrap_or_else(|e| e.into_inner());
        sections.values().filter(|buffer| buffer.span_live()).map(|buffer| (buffer.gpu_address, buffer.len)).collect()
    }

    /// Find the live pool section buffer whose GPU address range contains
    /// `[gpu_va, gpu_va + len)`, returning `(buffer, offset)`.
    pub fn buffer_for_gpu_va(gpu_va: u64, len: u64) -> Option<(Buffer, u64)> {
        let sections = SECTIONS.read().unwrap_or_else(|e| e.into_inner());
        for buffer in sections.values() {
            if !buffer.span_live() {
                continue;
            }
            if let Some(offset) = gpu_va.checked_sub(buffer.gpu_address)
                && offset.checked_add(len).is_some_and(|end| end <= buffer.len)
            {
                return Some((buffer.clone(), offset));
            }
        }
        None
    }

    /// The buffers of the live sections wholly inside alias range
    /// `[at, at + len)`, each now retiring: returned once, for the caller
    /// to retire with the alias (descriptor slots naming them cleared),
    /// and stale wherever a clone is kept.
    pub fn retire_within(at: u64, len: u64) -> Vec<Buffer> {
        retire(&*SECTIONS.read().unwrap_or_else(|e| e.into_inner()), at, len, Buffer::span_live, |buffer| {
            buffer.invalidate_span();
            note_section_retire();
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use super::*;

    #[test]
    fn a_section_is_whole_pool_pages() {
        assert_eq!(plan(PAGE), Ok(PAGE));
        assert_eq!(plan(75_360 * PAGE), Ok(75_360 * PAGE));
        assert_eq!(plan(0), Err(Fallback::BadLength));
        assert_eq!(plan(PAGE + HOST_PAGE), Err(Fallback::BadLength));
        assert_eq!(plan(PAGE - 1), Err(Fallback::BadLength));
    }

    #[test]
    fn a_heap_holds_the_section_from_a_host_page() {
        let len = 4 * PAGE;
        // S10: contents 0x304494000 is on a 16 KiB page, not a 64 KiB one.
        assert_eq!(check(len, len, 0x3_0449_4000, 0x100_2013_0000), Ok(()));
        assert_eq!(check(len, len + PAGE, 0x3_0449_4000, 1), Ok(()));
        assert_eq!(check(len, len - PAGE, 0x3_0449_4000, 1), Err(Fallback::BadHeap));
        assert_eq!(check(len, len, 0, 1), Err(Fallback::BadHeap));
        assert_eq!(check(len, len, 0x3_0449_1000, 1), Err(Fallback::BadHeap));
        assert_eq!(check(len, len, 0x3_0449_4000, 0), Err(Fallback::BadHeap));
    }

    #[test]
    fn bridge_statuses_name_their_reasons() {
        assert_eq!(Fallback::from_status(0), None);
        assert_eq!(Fallback::from_status(1), Some(Fallback::TooLarge));
        assert_eq!(Fallback::from_status(2), Some(Fallback::HeapRefused));
        assert_eq!(Fallback::from_status(3), Some(Fallback::BufferRefused));
        assert_eq!(Fallback::from_status(4), Some(Fallback::NoContents));
        assert_eq!(Fallback::from_status(99), Some(Fallback::BadHeap));
        let names: std::collections::HashSet<_> = Fallback::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(names.len(), Fallback::ALL.len());
        let whole: Vec<_> = Fallback::ALL.iter().filter(|f| f.whole_pool()).collect();
        assert_eq!(whole, [&Fallback::NeedsAnonPool, &Fallback::NoBackend, &Fallback::NoBridgeCall, &Fallback::NoResidencySet]);
        assert!(!Fallback::CallFailed.whole_pool(), "one section's failed call leaves the next one to try");
    }

    #[test]
    fn fallback_summary_names_only_what_happened() {
        let mut counts = [0; Fallback::ALL.len()];
        assert_eq!(fallback_summary(&counts), "none");
        let at = |why| Fallback::ALL.iter().position(|&f| f == why).unwrap();
        counts[at(Fallback::HeapRefused)] = 2;
        counts[at(Fallback::RemapFailed)] = 1;
        counts[at(Fallback::CallFailed)] = 3;
        assert_eq!(fallback_summary(&counts), "call_failed=3,heap_refused=2,remap_failed=1");
    }

    #[test]
    fn the_switch_needs_the_anonymous_pool_before_the_device() {
        let device = Cell::new(false);
        let mode = decide(|| false, || { device.set(true); Ok(()) });
        assert_eq!(mode, Mode::Refused(Fallback::NeedsAnonPool));
        assert!(!device.get(), "no device is brought up for a pool that cannot use it");
        assert_eq!(decide(|| true, || Err(Fallback::NoBackend)), Mode::Refused(Fallback::NoBackend));
        assert_eq!(decide(|| true, || Err(Fallback::NoBridgeCall)), Mode::Refused(Fallback::NoBridgeCall));
        assert_eq!(decide(|| true, || Ok(())), Mode::Metal);
    }

    /// A mock of xmem's alias allocations and the bridge, recording the order of events.
    struct Host {
        next: Cell<u64>,
        fail_reserve_after: Cell<Option<usize>>,
        reserved: Cell<usize>,
        events: RefCell<Vec<String>>,
    }

    impl Host {
        fn new() -> Self {
            Self { next: Cell::new(0x100_0000_0000), fail_reserve_after: Cell::new(None), reserved: Cell::new(0), events: RefCell::default() }
        }
        fn reserve(&self) -> Option<u64> {
            if self.fail_reserve_after.get().is_some_and(|n| self.reserved.get() >= n) {
                return None;
            }
            self.reserved.set(self.reserved.get() + 1);
            let at = self.next.get();
            self.next.set(at + 0x1_0000_0000);
            self.events.borrow_mut().push(format!("reserve {at:#x}"));
            Some(at)
        }
        fn note(&self, event: String) {
            self.events.borrow_mut().push(event);
        }
    }

    struct MockHeap<'a>(&'a Host);

    impl Drop for MockHeap<'_> {
        fn drop(&mut self) {
            self.0.note("heap released".into());
        }
    }

    fn back<'a>(host: &'a Host, mode: Mode, len: u64, made: Result<(), Fallback>, remapped: bool) -> Option<(u64, Backing<MockHeap<'a>>)> {
        back_section(
            mode,
            len,
            || host.reserve(),
            |at| host.note(format!("release {at:#x}")),
            |len| {
                host.note(format!("make {len:#x}"));
                made.map(|()| MockHeap(host))
            },
            |at, _| {
                host.note(format!("remap {at:#x}"));
                remapped
            },
        )
    }

    #[test]
    fn without_metal_a_section_is_anonymous_and_no_heap_is_asked() {
        let host = Host::new();
        let (at, backing) = back(&host, Mode::Off, PAGE, Ok(()), true).unwrap();
        assert_eq!(at, 0x100_0000_0000);
        assert!(matches!(backing, Backing::Anonymous(None)));
        assert_eq!(*host.events.borrow(), ["reserve 0x10000000000"]);
        let (_, backing) = back(&host, Mode::Refused(Fallback::NoBackend), PAGE, Ok(()), true).unwrap();
        assert!(matches!(backing, Backing::Anonymous(None)));
    }

    #[test]
    fn a_heap_shown_whole_backs_the_section() {
        let host = Host::new();
        let (at, backing) = back(&host, Mode::Metal, 2 * PAGE, Ok(()), true).unwrap();
        assert!(matches!(backing, Backing::Heap(_)));
        drop(backing);
        assert_eq!(*host.events.borrow(), [
            "reserve 0x10000000000".to_string(),
            "make 0x20000".into(),
            format!("remap {at:#x}"),
            "heap released".into(),
        ]);
    }

    #[test]
    fn a_refused_heap_leaves_the_alias_anonymous_and_untouched() {
        let host = Host::new();
        let (at, backing) = back(&host, Mode::Metal, PAGE, Err(Fallback::HeapRefused), true).unwrap();
        assert_eq!(at, 0x100_0000_0000);
        assert!(matches!(backing, Backing::Anonymous(Some(Fallback::HeapRefused))));
        assert_eq!(*host.events.borrow(), ["reserve 0x10000000000", "make 0x10000"]);
    }

    #[test]
    fn a_bad_length_asks_for_no_heap() {
        let host = Host::new();
        let (_, backing) = back(&host, Mode::Metal, PAGE + 1, Ok(()), true).unwrap();
        assert!(matches!(backing, Backing::Anonymous(Some(Fallback::BadLength))));
        assert_eq!(*host.events.borrow(), ["reserve 0x10000000000"]);
    }

    #[test]
    fn a_failed_remap_gives_the_alias_back_and_takes_a_fresh_one() {
        let host = Host::new();
        let (at, backing) = back(&host, Mode::Metal, PAGE, Ok(()), false).unwrap();
        assert_eq!(at, 0x101_0000_0000, "the alias the remap may have changed in part is never published");
        assert!(matches!(backing, Backing::Anonymous(Some(Fallback::RemapFailed))));
        assert_eq!(*host.events.borrow(), [
            "reserve 0x10000000000",
            "make 0x10000",
            "remap 0x10000000000",
            "release 0x10000000000",
            "heap released",
            "reserve 0x10100000000",
        ]);
    }

    #[test]
    fn a_failed_remap_with_no_fresh_alias_fails_the_section() {
        let host = Host::new();
        host.fail_reserve_after.set(Some(1));
        assert!(back(&host, Mode::Metal, PAGE, Ok(()), false).is_none());
        assert_eq!(host.events.borrow().last().map(String::as_str), Some("heap released"));
        let host = Host::new();
        host.fail_reserve_after.set(Some(0));
        assert!(back(&host, Mode::Metal, PAGE, Ok(()), true).is_none());
        assert!(host.events.borrow().is_empty(), "no heap without an alias");
    }

    #[test]
    fn the_registry_answers_inside_a_section_only() {
        let mut r = Registry::new();
        assert!(r.is_empty());
        assert!(r.insert(0x100_0000_0000, 4 * PAGE, "a"));
        assert!(r.insert(0x100_0004_0000, PAGE, "b"), "an adjacent section");
        assert_eq!(r.len(), 2);
        let hit = r.find(0x100_0000_0000, 0).unwrap();
        assert_eq!((hit.value, hit.start, hit.len, hit.offset), ("a", 0x100_0000_0000, 4 * PAGE, 0));
        assert_eq!(r.find(0x100_0001_2345, 16).unwrap().offset, 0x1_2345);
        // Up to the last byte of the section, not past it.
        assert_eq!(r.find(0x100_0000_0000, 4 * PAGE).unwrap().offset, 0);
        assert_eq!(r.find(0x100_0003_ffff, 1).unwrap().offset, 4 * PAGE - 1);
        assert!(r.find(0x100_0003_ffff, 2).is_none(), "a range across two sections");
        assert_eq!(r.find(0x100_0004_0000, 0).unwrap().value, "b");
        assert!(r.find(0x100_0005_0000, 0).is_none());
        assert!(r.find(0xff_ffff_ffff, 0).is_none());
        assert!(r.find(u64::MAX, 1).is_none());
    }

    #[test]
    fn the_registry_refuses_overlaps_and_forgets_sections() {
        let mut r = Registry::new();
        assert!(r.insert(0x2000_0000, 4 * PAGE, 1));
        assert!(!r.insert(0x2000_0000 + 3 * PAGE, 2 * PAGE, 2));
        assert!(!r.insert(0x2000_0000 - PAGE, 2 * PAGE, 3));
        assert!(!r.insert(0x2000_0000 + PAGE, PAGE, 4));
        assert!(!r.insert(0x3000_0000, 0, 5));
        assert!(!r.insert(u64::MAX - PAGE + 1, 2 * PAGE, 6));
        assert_eq!(r.remove_if(0x2000_0000, |&v| v == 1), Some(1));
        assert_eq!(r.remove_if(0x2000_0000, |_| true), None);
        assert!(r.find(0x2000_0000, 0).is_none());
        assert!(r.insert(0x2000_0000 + 3 * PAGE, 2 * PAGE, 2));
    }

    #[test]
    fn a_dying_section_never_removes_the_next_one_at_its_address() {
        let mut r = Registry::new();
        // The old section left before its alias was freed; a new one took the address.
        assert!(r.insert(0x2000_0000, PAGE, "new"));
        assert_eq!(r.remove_if(0x2000_0000, |&v| v == "old"), None);
        assert_eq!(r.find(0x2000_0000, 0).unwrap().value, "new");
        assert_eq!(r.remove_if(0x2000_0000, |&v| v == "new"), Some("new"));
    }

    #[test]
    fn the_alias_switch_needs_the_pool_on_heaps() {
        assert!(alias_on(Mode::Metal));
        assert!(!alias_on(Mode::Off));
        assert!(!alias_on(Mode::Refused(Fallback::NeedsAnonPool)));
    }

    #[test]
    fn an_alias_range_inside_a_section_is_its_buffer_at_the_offset() {
        let mut r = Registry::new();
        let start = 0x200_0000_0000;
        let len = 64 * PAGE;
        assert!(r.insert(start, len, "P"));
        let live = |_: &&str| true;
        for (at, bytes) in [(start, 1), (start, len), (start + 0x1234, 256), (start + 63 * PAGE, PAGE), (start + len - 4, 4)] {
            assert_eq!(answer(&r, at, bytes, live), Ok(("P", at - start)), "{at:#x}+{bytes:#x}");
        }
    }

    #[test]
    fn an_alias_range_reaches_the_section_end_and_not_past_it() {
        let mut r = Registry::new();
        let start = 0x200_0000_0000;
        assert!(r.insert(start, 4 * PAGE, 1));
        assert!(r.insert(start + 4 * PAGE, PAGE, 2), "the next section, adjacent");
        let live = |_: &i32| true;
        assert_eq!(answer(&r, start + 3 * PAGE, PAGE, live), Ok((1, 3 * PAGE)));
        assert_eq!(answer(&r, start + 3 * PAGE, PAGE + 1, live), Err(AliasFallback::PastSection), "never into the neighbour");
        assert_eq!(answer(&r, start + 5 * PAGE, 1, live), Err(AliasFallback::NotInPool));
        assert_eq!(answer(&r, start - 1, 1, live), Err(AliasFallback::NotInPool));
        assert_eq!(answer(&r, u64::MAX, 1, live), Err(AliasFallback::NotInPool));
    }

    #[test]
    fn only_a_retiring_section_refuses_the_wrappers_too() {
        let mut r = Registry::new();
        assert!(r.insert(0x200_0000_0000, PAGE, ()));
        assert_eq!(answer(&r, 0x200_0000_0000, 1, |_| false), Err(AliasFallback::Retiring));
        let wraps: Vec<_> = AliasFallback::ALL.iter().filter(|f| f.wraps()).collect();
        assert_eq!(wraps, [&AliasFallback::NotInPool, &AliasFallback::PastSection]);
    }

    #[test]
    fn a_release_retires_the_sections_it_covers_only() {
        let mut r = Registry::new();
        let a = 0x200_0000_0000;
        assert!(r.insert(a, 4 * PAGE, "a"));
        assert!(r.insert(a + 4 * PAGE, 2 * PAGE, "b"));
        assert_eq!(r.within(a, 4 * PAGE).collect::<Vec<_>>(), [&"a"]);
        assert_eq!(r.within(a, 6 * PAGE).collect::<Vec<_>>(), [&"a", &"b"]);
        assert!(r.within(a + PAGE, 4 * PAGE).next().is_none(), "a range holding part of a section retires none of it");
        assert!(r.within(a - PAGE, PAGE).next().is_none());
    }

    #[test]
    fn a_section_goes_to_retirement_exactly_once() {
        let mut r = Registry::new();
        let a = 0x200_0000_0000;
        let live = |v: &Rc<Cell<bool>>| v.get();
        let end = |v: &Rc<Cell<bool>>| v.set(false);
        let (p, q) = (Rc::new(Cell::new(true)), Rc::new(Cell::new(true)));
        assert!(r.insert(a, 4 * PAGE, p.clone()));
        assert!(r.insert(a + 4 * PAGE, PAGE, q.clone()));
        let taken = retire(&r, a, 4 * PAGE, live, end);
        assert_eq!(taken.len(), 1);
        assert!(Rc::ptr_eq(&taken[0], &p));
        assert!(!p.get(), "every clone handed out reads as stale");
        assert!(q.get(), "the neighbour is untouched");
        assert!(retire(&r, a, 4 * PAGE, live, end).is_empty(), "a second release of the range retires nothing");
        assert_eq!(answer(&r, a, PAGE, |v| live(v)), Err(AliasFallback::Retiring), "nor is it answered while it waits to be unregistered");
        assert_eq!(answer(&r, a + 4 * PAGE, PAGE, |v| live(v)).map(|(_, offset)| offset), Ok(0));
    }

    #[test]
    fn alias_counts_per_frame() {
        let mut total = AliasCounts::default();
        assert_eq!(total.fallback_summary(), "none");
        total.note::<()>(&Ok(()));
        total.note::<()>(&Err(AliasFallback::NotInPool));
        let frame = total;
        total.note::<()>(&Ok(()));
        total.note::<()>(&Ok(()));
        total.note::<()>(&Err(AliasFallback::Retiring));
        let delta = total.since(frame);
        assert_eq!(delta.hits, 2);
        assert_eq!(delta.fallback_summary(), "retiring=1");
        assert_eq!(total.fallback_summary(), "not_in_pool=1,retiring=1");
    }

    #[test]
    fn fast_window_hits_count_with_the_chunks_hits() {
        let mut chunks = AliasCounts::default();
        chunks.note::<()>(&Ok(()));
        let frame = AliasCounts { fast_hits: 5, ..chunks };
        chunks.note::<()>(&Ok(()));
        let now = AliasCounts { fast_hits: 12, ..chunks };
        let delta = now.since(frame);
        assert_eq!((delta.hits, delta.fast_hits, delta.all_hits()), (1, 7, 8));
        assert_eq!(AliasCounts::ZERO.all_hits(), 0);
    }

    /// A section's memory as `metal_pool::PoolMemory` holds it: the heap's
    /// buffer, cloned into recording caches and recorded commands, and the
    /// heap's bytes, given back (as `HEAP_BYTES`) and counted released when
    /// it drops.
    struct Memory<'a> {
        buffer: Rc<()>,
        heap_bytes: &'a Cell<u64>,
        census: &'a Census,
        len: u64,
    }

    impl Drop for Memory<'_> {
        fn drop(&mut self) {
            self.heap_bytes.set(self.heap_bytes.get() - self.len);
            self.census.released(self.len);
        }
    }

    fn referenced(m: &Memory<'_>) -> bool {
        Rc::strong_count(&m.buffer) > 1
    }

    #[test]
    fn a_section_without_clones_is_released_with_its_alias() {
        let (census, heap_bytes) = (Census::new(), Cell::new(0));
        let mut lingering = Lingering::new();
        census.made(4 * PAGE, 0, 0);
        heap_bytes.set(4 * PAGE);
        let memory = Memory { buffer: Rc::new(()), heap_bytes: &heap_bytes, census: &census, len: 4 * PAGE };
        let now = lingering.release(memory, referenced, &census);
        assert!(now.is_some(), "no clone: released now, as before");
        drop(now);
        assert_eq!(heap_bytes.get(), 0);
        assert!(lingering.is_empty());
        let t = census.totals();
        assert_eq!((t.made, t.live_sections, t.live_bytes, t.released, t.lingering, t.lingered), (1, 0, 0, 1, 0, 0));
    }

    #[test]
    fn a_section_lingers_until_the_last_clone_of_its_buffer_is_gone() {
        let (census, heap_bytes) = (Census::new(), Cell::new(0));
        let mut lingering = Lingering::new();
        let make = |len| {
            census.made(len, 0, 0);
            heap_bytes.set(heap_bytes.get() + len);
            Memory { buffer: Rc::new(()), heap_bytes: &heap_bytes, census: &census, len }
        };
        let (a, b) = (make(4 * PAGE), make(2 * PAGE));
        let cached = a.buffer.clone(); // a recording cache's window
        let (recorded, recorded_too) = (b.buffer.clone(), b.buffer.clone()); // recorded commands
        assert!(lingering.release(a, referenced, &census).is_none(), "a clone lives: the heap stays");
        assert!(lingering.release(b, referenced, &census).is_none());
        let t = census.totals();
        assert_eq!((t.live_sections, t.lingering, t.lingered, t.released), (2, 2, 2, 0));
        assert_eq!(heap_bytes.get(), 6 * PAGE, "accounted until the heap is actually released");
        assert!(lingering.take_unreferenced(referenced, &census).is_empty(), "nothing let go while every clone lives");

        drop(recorded);
        assert!(lingering.take_unreferenced(referenced, &census).is_empty(), "one clone of two is not enough");
        drop(cached);
        let free = lingering.take_unreferenced(referenced, &census);
        assert_eq!(free.iter().map(|m| m.len).collect::<Vec<_>>(), [4 * PAGE]);
        assert_eq!(census.totals().lingering, 1);
        assert_eq!(heap_bytes.get(), 6 * PAGE, "let go, not yet released: that waits for the GPU");
        drop(free);
        assert_eq!(heap_bytes.get(), 2 * PAGE);

        drop(recorded_too);
        drop(lingering.take_unreferenced(referenced, &census));
        assert!(lingering.is_empty());
        assert_eq!(heap_bytes.get(), 0);
        let t = census.totals();
        assert_eq!((t.made, t.live_sections, t.live_bytes, t.released, t.lingering, t.lingered), (2, 0, 0, 2, 0, 2));
        assert_eq!(t.made, t.live_sections + t.released);
    }

    #[test]
    fn census_balances_made_against_live_and_released() {
        let census = Census::new();
        census.made(PAGE, 10, 20);
        census.made(3 * PAGE, 1, 2);
        let t = census.totals();
        assert_eq!((t.made, t.live_sections, t.live_bytes, t.create_us, t.commit_us), (2, 2, 4 * PAGE, 11, 22));
        assert_eq!(t.made, t.live_sections, "nothing released: the check a live run makes");
        census.lingering(1);
        census.let_go(1);
        census.released(PAGE);
        let t = census.totals();
        assert_eq!((t.live_sections, t.live_bytes, t.released, t.lingering, t.lingered), (1, 3 * PAGE, 1, 0, 1));
        assert_eq!(t.made, t.live_sections + t.released);
    }

    #[test]
    fn admission_without_the_pool_subtracts_only_live_heaps() {
        for allocated in [0, 1, 7 << 30, u64::MAX] {
            assert_eq!(subtract_pool(allocated, 0), allocated, "no heap: the reading itself");
        }
        let pool = 4_700 << 20;
        assert_eq!(subtract_pool(12 << 30, pool), (12 << 30) - pool);
        assert_eq!(subtract_pool(pool - 1, pool), 0, "heaps read after a reading taken before one of them was made");
    }
}
