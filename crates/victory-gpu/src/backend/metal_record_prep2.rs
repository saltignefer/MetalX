//! `VICTORY_METAL_RECORD_PREP2=0|shadow|1` (off by default): pool alias
//! buffer slots a closing command list reads are resolved on the title's
//! own thread, without the heaps lock, and the answer is handed to the
//! boundary's pure pass through a per-slot cell (`ergo-wave/d-recprep.md`).
//!
//! At `Close` the recording thread takes the list's ordinary deferred
//! slots whose stamp does not hold and resolves each as the pass would
//! (`pure_entry` over the pool, the lean way). The answer goes into the
//! slot's [`PrepCell`] in `MetalSlotCache`: atomics under a sequence
//! count, one writer at a time (a second writer skips the slot). No lock
//! the submit thread takes is taken.
//!
//! At the boundary the pass, on a stamp miss, reads the cell. The answer
//! is taken (`1`) when its record key is the slot's key now, the range's
//! `SlotMemory::for_pool_range` is the one read before it resolved (what
//! the slot's `SlotScope::Pool` stamp would hold by), and no pool section
//! began retiring since ([`victory_metal::pool::section_retires`]). The
//! slot is then written by the same `pure_write` and published with the
//! same Pool stamp; only `view_at` and the resolve are skipped. One taken
//! answer in [`VERIFY_EVERY`] is resolved again and compared
//! (`verify_mismatch`; the fresh answer is written then).
//!
//! `shadow` prepares the cells and at the boundary resolves every slot as
//! before, counting whether the cell was ready and agreed (`shadow_mismatch`
//! must be 0). One `MetalRecordPrep2` line per present.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering, fence};


use crate::descriptor::SlotMemory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// Pages of prepared answer cells a heap of `slots` memory slots keeps,
/// `page` cells each: none unless the lever can run in this process (on,
/// shadow, or switched by `VICTORY_AB`), so that off it costs nothing.
pub(crate) fn prep_pages(can_run: bool, slots: usize, page: usize) -> usize {
    if can_run { slots.div_ceil(page) } else { 0 }
}

/// Whether the lever can run in this process: on or shadow now, or
/// switched by `VICTORY_AB` (whose side may turn it on later).
pub(crate) fn can_run() -> bool {
    crate::ab::switches(crate::ab::Lever::RecordPrep2) || mode() != Mode::Off
}

/// The switch: the side's value under `VICTORY_AB` (it may change at every
/// 3D present; a ready answer is checked the same way under either side),
/// else the variable's, read once.
pub(crate) fn mode() -> Mode {
    if let Some(value) = crate::ab::value(crate::ab::Lever::RecordPrep2) {
        return parse(Some(value));
    }
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::Shadow,
        3 => Mode::On,
        _ => {
            let value = std::env::var("VICTORY_METAL_RECORD_PREP2").ok();
            let mode = parse(value.as_deref());
            MODE.store(match mode { Mode::Off => 1, Mode::Shadow => 2, Mode::On => 3 }, Ordering::Relaxed);
            if mode != Mode::Off {
                tracing::info!(?mode, "Metal: pool alias slots resolve at Close on the title's threads (VICTORY_METAL_RECORD_PREP2)");
            }
            mode
        }
    }
}

/// One taken answer in this many is resolved again and compared.
pub(crate) const VERIFY_EVERY: u64 = 64;
/// One boundary lookup in this many is timed (`lookup_ns`).
pub(crate) const LOOKUP_SAMPLE: u64 = 16;

/// A slot's answer, as the pure pass would find it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Prepared {
    pub(crate) key: [u32; 2],
    /// The heap entry's words: GPU address, texture view id, metadata.
    pub(crate) entry: [u64; 3],
    pub(crate) va: u64,
    pub(crate) bytes: u64,
    /// Read before it resolved: what its Pool stamp holds by.
    pub(crate) pool_memory: SlotMemory,
    /// [`victory_metal::pool::section_retires`] read before it resolved.
    pub(crate) retires: u64,
    /// The view table's address and stride (`table_entry`).
    pub(crate) table: (u64, u32),
    /// The alias address the view samples (`sampled_alias_address`).
    pub(crate) sampled: Option<u64>,
}

/// Why a cell gave no answer for a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// Never written, or a write in progress.
    Empty,
    /// It holds another record.
    Key,
}

/// A slot's [`Prepared`] answer under a sequence count: odd while one
/// writer writes, every field atomic.
#[derive(Default)]
pub(crate) struct PrepCell {
    seq: AtomicU64,
    key: AtomicU64,
    gpu_va: AtomicU64,
    view_id: AtomicU64,
    metadata: AtomicU64,
    va: AtomicU64,
    bytes: AtomicU64,
    title: AtomicU64,
    wrappers: AtomicU64,
    retires: AtomicU64,
    table: AtomicU64,
    /// Table stride (low 32 bits), bit 32 when `sampled` is set, and bits 33..34 for clamp flags.
    stride: AtomicU64,
    sampled: AtomicU64,
}

const SAMPLED: u64 = 1 << 32;
const CLAMPS_SHIFT: u32 = 33;
const CLAMPS_MASK: u64 = 0x3;

fn packed([i, generation]: [u32; 2]) -> u64 {
    u64::from(i) | (u64::from(generation) << 32)
}

impl PrepCell {
    /// Whether no answer has ever been written to this cell.
    pub(crate) fn is_empty(&self) -> bool {
        self.seq.load(Ordering::Relaxed) == 0
    }

    /// Best-effort check whether this cell currently stores `key` (for open-addressing probe).
    pub(crate) fn has_key(&self, key: [u32; 2]) -> bool {
        self.seq.load(Ordering::Relaxed) != 0 && self.key.load(Ordering::Relaxed) == packed(key)
    }

    /// Whether the cell already holds `key`'s answer, resolved with no
    /// section retired since `retires`: a sibling list prepared it.
    pub(crate) fn holds(&self, key: [u32; 2], retires: u64) -> bool {
        let seq = self.seq.load(Ordering::Acquire);
        if seq == 0 || seq & 1 == 1 { return false; }
        let same = self.key.load(Ordering::Relaxed) == packed(key) && self.retires.load(Ordering::Relaxed) == retires;
        fence(Ordering::Acquire);
        same && self.seq.load(Ordering::Relaxed) == seq
    }

    /// Writes `answer`; false (nothing written) while another thread writes.
    pub(crate) fn write(&self, answer: &Prepared) -> bool {
        self.write_with_clamps(answer, 0)
    }

    /// Writes `answer` with 2-bit clamp flags (`bit 0 = past`, `bit 1 = cut`);
    /// false (nothing written) while another thread writes.
    pub(crate) fn write_with_clamps(&self, answer: &Prepared, clamps: u8) -> bool {
        let seq = self.seq.load(Ordering::Relaxed);
        if seq & 1 == 1 || self.seq.compare_exchange(seq, seq + 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return false;
        }
        fence(Ordering::Release);
        self.key.store(packed(answer.key), Ordering::Relaxed);
        self.gpu_va.store(answer.entry[0], Ordering::Relaxed);
        self.view_id.store(answer.entry[1], Ordering::Relaxed);
        self.metadata.store(answer.entry[2], Ordering::Relaxed);
        self.va.store(answer.va, Ordering::Relaxed);
        self.bytes.store(answer.bytes, Ordering::Relaxed);
        self.title.store(answer.pool_memory.title, Ordering::Relaxed);
        self.wrappers.store(answer.pool_memory.wrappers, Ordering::Relaxed);
        self.retires.store(answer.retires, Ordering::Relaxed);
        self.table.store(answer.table.0, Ordering::Relaxed);
        let stride_word = u64::from(answer.table.1)
            | if answer.sampled.is_some() { SAMPLED } else { 0 }
            | ((u64::from(clamps) & CLAMPS_MASK) << CLAMPS_SHIFT);
        self.stride.store(stride_word, Ordering::Relaxed);
        self.sampled.store(answer.sampled.unwrap_or(0), Ordering::Relaxed);
        self.seq.store(seq + 2, Ordering::Release);
        true
    }

    /// The answer for `key`, read whole.
    pub(crate) fn read(&self, key: [u32; 2]) -> Result<Prepared, Miss> {
        self.read_with_clamps(key).map(|(answer, _)| answer)
    }

    /// The answer for `key` and its 2-bit clamp flags, read whole.
    pub(crate) fn read_with_clamps(&self, key: [u32; 2]) -> Result<(Prepared, u8), Miss> {
        let seq = self.seq.load(Ordering::Acquire);
        if seq == 0 || seq & 1 == 1 { return Err(Miss::Empty); }
        if self.key.load(Ordering::Relaxed) != packed(key) { return Err(Miss::Key); }
        let stride = self.stride.load(Ordering::Relaxed);
        let answer = Prepared {
            key,
            entry: [
                self.gpu_va.load(Ordering::Relaxed),
                self.view_id.load(Ordering::Relaxed),
                self.metadata.load(Ordering::Relaxed),
            ],
            va: self.va.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            pool_memory: SlotMemory { title: self.title.load(Ordering::Relaxed), wrappers: self.wrappers.load(Ordering::Relaxed) },
            retires: self.retires.load(Ordering::Relaxed),
            table: (self.table.load(Ordering::Relaxed), stride as u32),
            sampled: (stride & SAMPLED != 0).then(|| self.sampled.load(Ordering::Relaxed)),
        };
        let clamps = ((stride >> CLAMPS_SHIFT) & CLAMPS_MASK) as u8;
        fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != seq { return Err(Miss::Empty); }
        Ok((answer, clamps))
    }
}

/// What is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Closes that prepared, and their time on the title's threads (ns, whole).
    Closes,
    CloseNs,
    /// Ordinary deferred slots met at Close.
    Offered,
    /// Of those: the cell already held the key, the stamp held, resolved
    /// and written, not a pool alias slot (or no live record), cell busy.
    Same,
    Held,
    Prepared,
    NotPool,
    Busy,
    /// Boundary: pure-pass misses that read a cell, by what it gave.
    Looked,
    Ready,
    Empty,
    StaleKey,
    StaleMemory,
    StaleRetire,
    /// `1`: answers taken; of them resolved again, and differing.
    Used,
    Verified,
    VerifyMismatch,
    /// `shadow`: ready answers compared with the pass's own, and differing.
    ShadowCompared,
    ShadowMismatch,
    /// Timed lookups ([`LOOKUP_SAMPLE`]) and their ns.
    LookupSampled,
    LookupNs,
}

const COUNTS: usize = 21;
const NAMES: [&str; COUNTS] = [
    "closes", "close_us", "offered", "same", "held", "prepared", "not_pool", "busy",
    "looked", "ready", "empty", "stale_key", "stale_memory", "stale_retire",
    "used", "verified", "verify_mismatch", "shadow_compared", "shadow_mismatch", "lookup_sampled", "lookup_ns",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

fn fields(mut counts: [u64; COUNTS]) -> String {
    counts[Count::CloseNs as usize] /= 1000;
    NAMES.iter().zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}

/// Counts of one Close, added once.
#[derive(Default)]
pub(crate) struct CloseCounts {
    pub(crate) offered: u64,
    pub(crate) same: u64,
    pub(crate) held: u64,
    pub(crate) prepared: u64,
    pub(crate) not_pool: u64,
    pub(crate) busy: u64,
}

impl CloseCounts {
    pub(crate) fn add(&self, ns: u64) {
        count(Count::Closes, 1);
        count(Count::CloseNs, ns);
        count(Count::Offered, self.offered);
        count(Count::Same, self.same);
        count(Count::Held, self.held);
        count(Count::Prepared, self.prepared);
        count(Count::NotPool, self.not_pool);
        count(Count::Busy, self.busy);
    }
}

/// The present line, when anything was counted since the last one.
pub(crate) fn log_present(frame: u64) {
    let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    if counts.iter().all(|&n| n == 0) { return; }
    tracing::info!("MetalRecordPrep2 frame={frame} {}", fields(counts));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_keeps_no_prepared_pages() {
        assert_eq!(prep_pages(false, 1 << 20, 4096), 0);
        assert_eq!(prep_pages(true, 1 << 20, 4096), 256);
        assert_eq!(prep_pages(true, 4097, 4096), 2);
        assert_eq!(prep_pages(true, 0, 4096), 0);
    }

    fn answer(key: [u32; 2], sampled: Option<u64>) -> Prepared {
        Prepared {
            key,
            entry: [0x1000, 7, 0x40],
            va: 0x2000_0000,
            bytes: 0x40,
            pool_memory: SlotMemory { title: 11, wrappers: 12 },
            retires: 3,
            table: (0x2000_0000, 16),
            sampled,
        }
    }

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some(" 1")), Mode::On);
        assert_eq!(parse(Some("shadow")), Mode::Shadow);
    }

    #[test]
    fn a_cell_answers_only_its_key() {
        let cell = PrepCell::default();
        assert_eq!(cell.read([1, 2]), Err(Miss::Empty));
        assert!(!cell.holds([1, 2], 3));
        let a = answer([1, 2], Some(0));
        assert!(cell.write(&a));
        assert_eq!(cell.read([1, 2]), Ok(a));
        assert_eq!(cell.read([1, 3]), Err(Miss::Key));
        assert!(cell.holds([1, 2], 3));
        assert!(!cell.holds([1, 2], 4));
        let b = answer([1, 3], None);
        assert!(cell.write(&b));
        assert_eq!(cell.read([1, 3]), Ok(b));
        assert_eq!(cell.read([1, 2]), Err(Miss::Key));
    }

    #[test]
    fn a_cell_being_written_answers_nothing_and_refuses_a_second_writer() {
        let cell = PrepCell::default();
        assert!(cell.write(&answer([1, 2], None)));
        cell.seq.fetch_add(1, Ordering::AcqRel);
        assert_eq!(cell.read([1, 2]), Err(Miss::Empty));
        assert!(!cell.holds([1, 2], 3));
        assert!(!cell.write(&answer([1, 2], None)));
        cell.seq.fetch_add(1, Ordering::AcqRel);
        assert!(cell.read([1, 2]).is_ok());
    }

    #[test]
    fn concurrent_writers_never_tear_an_answer() {
        let cell = std::sync::Arc::new(PrepCell::default());
        let writers: Vec<_> = (0..4u32).map(|w| {
            let cell = cell.clone();
            std::thread::spawn(move || for i in 0..20_000u32 {
                let n = u64::from(w * 100_000 + i);
                let mut a = answer([1, 2], Some(n));
                a.entry[0] = n;
                a.va = n;
                a.retires = n;
                cell.write(&a);
            })
        }).collect();
        for _ in 0..200_000 {
            if let Ok(a) = cell.read([1, 2]) {
                assert_eq!(a.entry[0], a.va);
                assert_eq!(Some(a.va), a.sampled);
                assert_eq!(a.retires, a.va);
            }
        }
        for writer in writers { writer.join().unwrap(); }
    }

    #[test]
    fn the_present_line_names_every_count() {
        let mut counts = [0; COUNTS];
        counts[Count::CloseNs as usize] = 2500;
        counts[Count::LookupNs as usize] = 9;
        assert_eq!(fields(counts), "closes=0 close_us=2 offered=0 same=0 held=0 prepared=0 not_pool=0 busy=0 looked=0 ready=0 \
            empty=0 stale_key=0 stale_memory=0 stale_retire=0 used=0 verified=0 verify_mismatch=0 shadow_compared=0 \
            shadow_mismatch=0 lookup_sampled=0 lookup_ns=9");
    }
}
