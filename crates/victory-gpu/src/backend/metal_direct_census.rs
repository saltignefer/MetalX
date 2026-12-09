//! `VICTORY_METAL_POOL_DIRECT=count`: sizes U4, the buffer slots the pure
//! pass ([`super::metal_pure_slots`]) leaves to the general path because
//! their title range is `TitleRange::Direct`, before any of them is made
//! pool arithmetic.
//!
//! A `Direct` range is one of two kinds (`title_memory::Registry::resolve_with`):
//! - reserved: inside a registered reservation that is not remappable (a
//!   GRAPHICS `XMemVirtualAlloc` without placeholders), owned by the title
//!   until it frees it;
//! - open: an address at or past 4 GiB between registered ranges, which
//!   nothing of ours owns.
//!
//! Per present, on its own line after the guest memory line: the pass's
//! `Direct` slots of each kind and their bytes, the distinct reservations
//! and open gaps they fell in (and their spans), and the general path's
//! misses that wrote a buffer or a typed buffer entry, with their
//! inclusive time, and the pure pass's time split into resolving slots
//! and writing them (one clock read before and after each). Once per reservation or gap (a few per present), a line
//! with its bounds and what the OS says about the memory at an address a
//! slot used: allocation base, region, state, type, protection and, for a
//! reservation, how far it is committed from its start.
//!
//! For design A (a pinned wrapper per reserved range) against design B
//! (GRAPHICS reservations taking pool pages), each present also gets the
//! title's own calls inside reserved Direct ranges since the last present
//! (`VirtualFree` decommits and releases, `VirtualProtect`, `VirtualAlloc`
//! commits, through `victory-hle`'s kernel hooks: [`note_reserved_call`])
//! and the Metal headroom then: the device's allocated bytes with and
//! without the pool, the recommended working set and the hard limit.
//!
//! Unset or any other value: nothing is counted or printed.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

/// Reservations and gaps described once, at most.
const SEEN_CAP: usize = 256;
/// New ones described per present, at most (each asks the OS).
pub(crate) const DESCRIBE_PER_PRESENT: usize = 4;

pub(crate) fn setting(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "count")
}

/// Whether the census counts (read once).
pub(crate) fn on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = setting(std::env::var("VICTORY_METAL_POOL_DIRECT").ok().as_deref());
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            if on {
                tracing::info!("Metal direct census on: the pure pass's Direct slots by kind, per present (VICTORY_METAL_POOL_DIRECT=count)");
            }
            on
        }
    }
}

/// A `Direct` range's kind and bounds: the reservation, or the open gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direct {
    Reserved { start: u64, end: u64 },
    Open { start: u64, end: u64 },
}

impl Direct {
    fn bounds(self) -> (u64, u64) {
        let (Self::Reserved { start, end } | Self::Open { start, end }) = self;
        (start, end)
    }
}

/// One present's counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub reserved: u64,
    pub reserved_bytes: u64,
    pub open: u64,
    pub open_bytes: u64,
    /// Distinct ranges used: start → (end, the first slot address seen).
    pub reservations: BTreeMap<u64, (u64, u64)>,
    pub gaps: BTreeMap<u64, (u64, u64)>,
    /// General path misses that wrote a plain buffer entry, and typed buffer ones.
    pub general_buffer: u64,
    pub general_buffer_ns: u64,
    pub general_typed: u64,
    pub general_typed_ns: u64,
    /// The pure pass's time per stage (`VICTORY_METAL_PURE_SLOTS`).
    pub pure: PureTimes,
}

/// The pure pass's slots resolved (record, view, pool answer: taken or
/// fallen back) and written (entry and indexes), and their time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PureTimes {
    pub resolved: u64,
    pub resolve_ns: u64,
    pub written: u64,
    pub write_ns: u64,
}

impl PureTimes {
    pub(crate) fn resolve(&mut self, ns: u64) {
        self.resolved += 1;
        self.resolve_ns += ns;
    }

    pub(crate) fn write(&mut self, ns: u64) {
        self.written += 1;
        self.write_ns += ns;
    }

    fn add(&mut self, other: Self) {
        self.resolved += other.resolved;
        self.resolve_ns += other.resolve_ns;
        self.written += other.written;
        self.write_ns += other.write_ns;
    }
}

impl Census {
    pub(crate) fn direct(&mut self, va: u64, bytes: u64, kind: Direct) {
        let (counted, total, ranges) = match kind {
            Direct::Reserved { .. } => (&mut self.reserved, &mut self.reserved_bytes, &mut self.reservations),
            Direct::Open { .. } => (&mut self.open, &mut self.open_bytes, &mut self.gaps),
        };
        *counted += 1;
        *total += bytes;
        let (start, end) = kind.bounds();
        ranges.entry(start).or_insert((end, va));
    }

    pub(crate) fn general(&mut self, typed: bool, ns: u64) {
        let (counted, total) = if typed {
            (&mut self.general_typed, &mut self.general_typed_ns)
        } else {
            (&mut self.general_buffer, &mut self.general_buffer_ns)
        };
        *counted += 1;
        *total += ns;
    }

    fn span_mib(ranges: &BTreeMap<u64, (u64, u64)>) -> u64 {
        ranges.iter().map(|(&start, &(end, _))| end.saturating_sub(start)).sum::<u64>() >> 20
    }

    /// The per-present line's fields, in order.
    pub(crate) fn fields(&self) -> String {
        format!(
            "direct_reserved={} direct_reserved_kib={} direct_open={} direct_open_kib={} \
             reservations={} reservations_mib={} open_gaps={} open_gaps_mib={} \
             general_buffer={} general_buffer_us={} general_typed={} general_typed_us={} \
             pure_resolved={} pure_resolve_us={} pure_wrote={} pure_write_us={}",
            self.reserved, self.reserved_bytes >> 10, self.open, self.open_bytes >> 10,
            self.reservations.len(), Self::span_mib(&self.reservations), self.gaps.len(), Self::span_mib(&self.gaps),
            self.general_buffer, self.general_buffer_ns / 1000, self.general_typed, self.general_typed_ns / 1000,
            self.pure.resolved, self.pure.resolve_ns / 1000, self.pure.written, self.pure.write_ns / 1000,
        )
    }
}

/// Ranges seen so far (start → kind), and those not yet described with
/// the slot address to ask the OS about.
#[derive(Default)]
pub(crate) struct Seen {
    known: BTreeMap<u64, Direct>,
    pending: Vec<(Direct, u64)>,
}

impl Seen {
    /// Notes this present's ranges; a new one waits to be described.
    pub(crate) fn note(&mut self, census: &Census) {
        let ranges = census.reservations.iter().map(|(&start, &(end, va))| (Direct::Reserved { start, end }, va))
            .chain(census.gaps.iter().map(|(&start, &(end, va))| (Direct::Open { start, end }, va)));
        for (kind, va) in ranges {
            if self.known.len() >= SEEN_CAP { break; }
            let start = kind.bounds().0;
            if self.known.get(&start) != Some(&kind) {
                self.known.insert(start, kind);
                self.pending.push((kind, va));
            }
        }
    }

    /// At most `n` ranges to describe now.
    pub(crate) fn take(&mut self, n: usize) -> Vec<(Direct, u64)> {
        let n = n.min(self.pending.len());
        self.pending.drain(..n).collect()
    }
}

/// A title memory call inside a reserved Direct range ([`note_reserved_call`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservedCall {
    Decommit,
    Release,
    Protect,
    Commit,
}

const CALLS: usize = 4;
static CALL_COUNTS: [std::sync::atomic::AtomicU64; CALLS] = [const { std::sync::atomic::AtomicU64::new(0) }; CALLS];
static CALL_BYTES: [std::sync::atomic::AtomicU64; CALLS] = [const { std::sync::atomic::AtomicU64::new(0) }; CALLS];

/// The title called `call` over `[at, at + size)`: counted while the census
/// is on and `at` lies in a reserved Direct range (a registered reservation
/// that is not remappable). One relaxed load otherwise.
#[cfg(windows)]
pub fn note_reserved_call(call: ReservedCall, at: usize, size: usize) {
    if !on() || !super::title_memory::title_memory_reserved(at as u64) { return; }
    CALL_COUNTS[call as usize].fetch_add(1, Ordering::Relaxed);
    CALL_BYTES[call as usize].fetch_add(size as u64, Ordering::Relaxed);
}

/// The calls since the last present: counts and bytes, reset.
fn take_calls() -> [(u64, u64); CALLS] {
    std::array::from_fn(|i| (CALL_COUNTS[i].swap(0, Ordering::Relaxed), CALL_BYTES[i].swap(0, Ordering::Relaxed)))
}

/// The present line's call and headroom fields.
pub(crate) fn call_fields(calls: [(u64, u64); CALLS], headroom: Option<[u64; 4]>) -> String {
    let [decommit, release, protect, commit] = calls;
    let [total, without_pool, recommended, hard] = headroom.unwrap_or_default();
    format!(
        "reserved_decommits={} reserved_decommit_kib={} reserved_releases={} reserved_release_kib={} \
         reserved_protects={} reserved_protect_kib={} reserved_commits={} reserved_commit_kib={} \
         metal_alloc_mib={} metal_alloc_nonpool_mib={} recommended_mib={} hard_limit_mib={}",
        decommit.0, decommit.1 >> 10, release.0, release.1 >> 10, protect.0, protect.1 >> 10, commit.0, commit.1 >> 10,
        total >> 20, without_pool >> 20, recommended >> 20, hard >> 20,
    )
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn with(f: impl FnOnce(&mut Census)) {
    f(CENSUS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Census::default));
}

pub(crate) fn note_direct(va: u64, bytes: u64, kind: Direct) { with(|census| census.direct(va, bytes, kind)); }
pub(crate) fn note_general(typed: bool, ns: u64) { with(|census| census.general(typed, ns)); }
pub(crate) fn note_pure(times: PureTimes) { with(|census| census.pure.add(times)); }

/// This present's census, and the ranges to describe now.
pub(crate) fn take() -> (Census, Vec<(Direct, u64)>) {
    let census = CENSUS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Seen::default);
    seen.note(&census);
    (census, seen.take(DESCRIBE_PER_PRESENT))
}

/// Prints this present's line and describes a few new ranges
/// (`metal_pool::log_present`).
#[cfg(windows)]
pub(crate) fn log_present(frame: u64) {
    let (census, new) = take();
    let headroom = super::metal::BACKEND.get().and_then(Option::as_ref).map(super::metal::MetalBackend::residency_headroom);
    tracing::info!("MetalDirectCensus frame={frame} {} {}", census.fields(), call_fields(take_calls(), headroom));
    for (kind, va) in new {
        let ((start, end), reserved) = (kind.bounds(), matches!(kind, Direct::Reserved { .. }));
        let committed = if reserved { victory_metal::chunks::committed_extent(start, end - start) } else { 0 };
        let region = describe(va);
        tracing::info!(kind = if reserved { "reserved" } else { "open" },
            start = format_args!("{start:#x}"), end = format_args!("{end:#x}"), mib = (end - start) >> 20,
            committed_from_start_mib = committed >> 20, sample = format_args!("{va:#x}"), %region,
            "Metal direct census: a range the pure pass met first");
    }
}

/// What `VirtualQuery` says about the region at `va`.
#[cfg(windows)]
fn describe(va: u64) -> String {
    use windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION;
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { victory_core::host_pages::virtual_query(va as *const _, &mut m, size_of_val(&m)) };
    if n == 0 { return "unknown".to_owned(); }
    format!("base={:#x},alloc={:#x},size_kib={},state={:#x},type={:#x},protect={:#x}",
        m.BaseAddress as u64, m.AllocationBase as u64, m.RegionSize >> 10, m.State, m.Type, m.Protect)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_count_turns_it_on() {
        assert!(setting(Some("count")));
        assert!(setting(Some(" count ")));
        for value in [None, Some(""), Some("0"), Some("1"), Some("shadow")] {
            assert!(!setting(value), "{value:?}");
        }
    }

    #[test]
    fn counts_kinds_and_distinct_ranges() {
        let mut census = Census::default();
        let reserved = Direct::Reserved { start: 0x1_0000_0000, end: 0x1_0040_0000 };
        census.direct(0x1_0000_1000, 4096, reserved);
        census.direct(0x1_0000_9000, 256, reserved);
        census.direct(0x2_0000_0040, 1024, Direct::Open { start: 0x2_0000_0000, end: 0x2_0020_0000 });
        census.general(false, 3_000);
        census.general(true, 5_000);
        let mut pure = PureTimes::default();
        pure.resolve(1_200);
        pure.resolve(800);
        pure.write(700);
        census.pure.add(pure);
        census.pure.add(pure);
        assert_eq!((census.reserved, census.reserved_bytes, census.open, census.open_bytes), (2, 4352, 1, 1024));
        // The first slot address seen in a range is the one described.
        assert_eq!(census.reservations[&0x1_0000_0000], (0x1_0040_0000, 0x1_0000_1000));
        assert_eq!(census.fields(),
            "direct_reserved=2 direct_reserved_kib=4 direct_open=1 direct_open_kib=1 \
             reservations=1 reservations_mib=4 open_gaps=1 open_gaps_mib=2 \
             general_buffer=1 general_buffer_us=3 general_typed=1 general_typed_us=5 \
             pure_resolved=4 pure_resolve_us=4 pure_wrote=2 pure_write_us=1");
    }

    #[test]
    fn a_range_is_described_once_and_a_few_at_a_time() {
        let mut seen = Seen::default();
        let mut census = Census::default();
        for i in 0..6u64 {
            census.direct(i << 30, 1, Direct::Reserved { start: i << 30, end: (i << 30) + 4096 });
        }
        seen.note(&census);
        assert_eq!(seen.take(DESCRIBE_PER_PRESENT).len(), 4);
        seen.note(&census);
        assert_eq!(seen.take(DESCRIBE_PER_PRESENT).len(), 2);
        seen.note(&census);
        assert!(seen.take(DESCRIBE_PER_PRESENT).is_empty());
        // A reservation registered again with other bounds is new.
        let mut moved = Census::default();
        moved.direct(16, 1, Direct::Reserved { start: 0, end: 8192 });
        seen.note(&moved);
        assert_eq!(seen.take(DESCRIBE_PER_PRESENT), vec![(Direct::Reserved { start: 0, end: 8192 }, 16)]);
    }

    #[test]
    fn calls_and_headroom_print_in_kib_and_mib() {
        let line = call_fields([(1, 64 << 10), (0, 0), (3, 3 << 16), (0, 0)], Some([5 << 30, 4 << 30, 28 << 30, 26 << 30]));
        assert_eq!(line, "reserved_decommits=1 reserved_decommit_kib=64 reserved_releases=0 reserved_release_kib=0 \
             reserved_protects=3 reserved_protect_kib=192 reserved_commits=0 reserved_commit_kib=0 \
             metal_alloc_mib=5120 metal_alloc_nonpool_mib=4096 recommended_mib=28672 hard_limit_mib=26624");
        assert!(call_fields([(0, 0); CALLS], None).split(' ').all(|field| field.ends_with("=0")));
    }

    #[test]
    fn an_empty_present_prints_zeros() {
        assert!(Census::default().fields().split(' ').all(|field| field.ends_with("=0")));
    }
}
