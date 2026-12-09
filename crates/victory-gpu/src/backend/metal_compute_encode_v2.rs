//! W12-244 `VICTORY_METAL_COMPUTE_ENCODE_V2` (off by default; `1`,
//! `shadow`): the compute encoder planner of `metal_render`
//! (`encode_compute`) makes the same plan with fewer collects and no
//! registry locks for repeated sole-name proofs.
//!
//! Two exact changes, each scoped to one title compute encoder on the
//! submit thread ([`encoder`]):
//! - Dedup (one collect per dispatch): the encoder keeps the access-list
//!   memo of `VICTORY_METAL_FAST_COMPUTE_PLAN`'s F2
//!   (`metal_fast_plan::PtrMemo`) even with that switch off, so the forced
//!   hoist guard (`mark_interval_early`), the shadow plan and the live
//!   hazard order share one `metal_ccs_hazards::collect_planned` of each
//!   dispatch instead of collecting it once per user. F2's other parts (the
//!   indexed hoist guard, the planned write lists of
//!   `VICTORY_METAL_HOIST_WRITES_ONLY`) stay with their own switch. The
//!   memo's storage is kept across encoders, sorted by command address
//!   (no hashing), its lists recycled.
//! - [`SoleCache`]: `MetalBackend::sole_gpu_name` answers a `(gpu, title)`
//!   pair it already answered in the same encoder from a direct-mapped,
//!   generation-stamped table (no allocation, no hashing, `O(1)` reset per
//!   encoder) instead of the title-memory registry `RwLock` and the chunks
//!   `Mutex` again. A ray-resolve encoder asks the same few output buffers
//!   for every dispatch (`qualify_rt`, `compute_batch_accesses`).
//!
//! Both read each fact once where the default reads it two or more times
//! in one encoder. They give the default's answer for the reason F2 does
//! (`metal_fast_plan` module docs): the slots one submission reads do not
//! change while it is encoded, and the encoder's planning creates no
//! wrapper and registers no title memory, so a read taken once is the
//! default's reads with no writer between them, an interleaving the
//! default already admits. A title-memory change can still land inside an
//! encoder (a decommit publishes its release marker, then waits for this
//! thread): each cached answer and memoized list is stamped with the
//! [`provenance_epoch`] read before it was made and counts only while that
//! epoch is current (W12-244b Astra Max P1).
//!
//! - unset, `0`, `off`: as before; nothing below runs.
//! - `shadow`: both run beside the default, whose answers are used: each
//!   memo hit collects again and each cache hit asks the registry again,
//!   and a difference counts as a `mismatch` (WARN on the first; must stay
//!   0).
//! - `1`: the memo and the cache answer.
//!
//! `[vm-compute-encode-v2] mode=.. encoders=.. collects=.. collects_saved=..
//! sole_asks=.. sole_hits=.. mismatches=..` is logged every [`LOG_EVERY`]
//! encoders.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
        Some("shadow") => Mode::Shadow,
        Some("1" | "on" | "true") => Mode::On,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_COMPUTE_ENCODE_V2").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "[vm-compute-encode-v2] one collect per dispatch and cached sole names per compute encoder (VICTORY_METAL_COMPUTE_ENCODE_V2)");
        }
        mode
    })
}

/// Whether the switch is `1` or `shadow`.
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// Entries of [`SoleCache`]: a power of two. A ray-resolve encoder asks a
/// few dozen distinct pairs; a collision only asks the registry again.
pub(crate) const SOLE_SLOTS: usize = 256;

/// A key of [`SoleCache`]: `(gpu.start, gpu.end, title.start, title.end)`.
pub(crate) type SoleKey = [u64; 4];

#[derive(Clone, Copy, Default)]
struct SoleEntry {
    generation: u32,
    /// [`provenance_epoch`] read before the answer was asked.
    epoch: u64,
    key: SoleKey,
    answer: bool,
}

/// Every change that can move a `MetalBackend::sole_gpu_name` answer
/// either way so far: the title-memory registry's generation (bumped under
/// its write lock by every reservation, release or decommit marker, view
/// and unmap, `title_memory::publish_releasing`) plus the chunks' stable
/// wrapper spans ([`victory_metal::STABLE_SPANS_EPOCH`]). Both only grow,
/// so the sum moves on every bump. Read (`Acquire`) before an answer is
/// asked, it stamps the answer; an answer or an access list stamped with
/// another epoch than the current one is not used (W12-244b Astra Max
/// P1: a decommit publishes its release marker while this thread is
/// still encoding, and only then waits for the submit thread).
pub(crate) fn provenance_epoch() -> u64 {
    #[cfg(any(windows, test))]
    let spans = victory_metal::STABLE_SPANS_EPOCH.load(Ordering::Acquire);
    #[cfg(not(any(windows, test)))]
    let spans = 0u64;
    super::title_memory::title_memory_generation().wrapping_add(spans)
}

/// `MetalBackend::sole_gpu_name`'s answers within one encoder: a
/// direct-mapped table whose entries count only while their generation is
/// the table's and their [`provenance_epoch`] the current one. [`Self::begin`] forgets every entry by taking the next
/// generation; at the wrap every entry is cleared once, so an entry of
/// 2^32 encoders ago never reads as current.
pub(crate) struct SoleCache {
    generation: u32,
    entries: Box<[SoleEntry; SOLE_SLOTS]>,
}

impl Default for SoleCache {
    fn default() -> Self {
        Self { generation: 1, entries: Box::new([SoleEntry::default(); SOLE_SLOTS]) }
    }
}

impl SoleCache {
    /// A new encoder: no answer of an earlier one counts.
    pub(crate) fn begin(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.entries.fill(SoleEntry::default());
            self.generation = 1;
        }
    }

    /// The entry index of `key`: a multiply-xor fold of its four words.
    pub(crate) fn slot(key: &SoleKey) -> usize {
        let mut h = 0u64;
        for word in key {
            h = (h ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= h >> 29;
        }
        (h >> 32) as usize & (SOLE_SLOTS - 1)
    }

    /// `key`'s answer, if asked in this encoder at provenance `epoch`.
    pub(crate) fn get(&self, key: &SoleKey, epoch: u64) -> Option<bool> {
        let entry = &self.entries[Self::slot(key)];
        (entry.generation == self.generation && entry.epoch == epoch && entry.key == *key).then_some(entry.answer)
    }

    /// `answer`, asked after `epoch` was read.
    pub(crate) fn insert(&mut self, key: SoleKey, answer: bool, epoch: u64) {
        self.entries[Self::slot(&key)] = SoleEntry { generation: self.generation, epoch, key, answer };
    }

    #[cfg(test)]
    pub(crate) fn set_generation(&mut self, generation: u32) {
        self.generation = generation;
    }
}

thread_local! {
    /// Whether this thread is planning a title compute encoder under the switch.
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static SOLE: RefCell<SoleCache> = RefCell::new(SoleCache::default());
}

/// The scope of one title compute encoder ([`encoder`]).
pub(crate) struct EncoderScope {
    active: bool,
}

impl Drop for EncoderScope {
    fn drop(&mut self) {
        if self.active {
            ACTIVE.with(|active| active.set(false));
        }
    }
}

/// Opens the scope of a title compute encoder on this thread: with the
/// switch, [`sole_name`] answers from a fresh [`SoleCache`] until the
/// scope drops.
pub(crate) fn encoder() -> EncoderScope {
    if !enabled() {
        return EncoderScope { active: false };
    }
    SOLE.with(|cache| cache.borrow_mut().begin());
    ACTIVE.with(|active| active.set(true));
    COUNTERS.encoders.fetch_add(1, Ordering::Relaxed);
    EncoderScope { active: true }
}

/// `MetalBackend::sole_gpu_name`'s answer for `key`, `ask` asking the
/// registry: inside an [`encoder`] scope through the cache (`shadow`:
/// asked every time, a cached answer compared), else `ask()`.
pub(crate) fn sole_name(key: SoleKey, ask: impl FnOnce() -> bool) -> bool {
    if !enabled() || !ACTIVE.with(Cell::get) {
        return ask();
    }
    // The epoch is read before `ask` runs: a change during the ask moves it.
    sole_name_in(mode(), provenance_epoch(), key, ask)
}

/// [`sole_name`] under `mode` at provenance `epoch`. `shadow` keeps the
/// entry `1` would keep (the first answer of the epoch) and compares each
/// later answer with it, so every answer `1` would get wrong counts.
fn sole_name_in(mode: Mode, epoch: u64, key: SoleKey, ask: impl FnOnce() -> bool) -> bool {
    COUNTERS.sole_asks.fetch_add(1, Ordering::Relaxed);
    let cached = SOLE.with(|cache| cache.borrow().get(&key, epoch));
    match (mode, cached) {
        (Mode::On, Some(answer)) => {
            COUNTERS.sole_hits.fetch_add(1, Ordering::Relaxed);
            answer
        }
        (_, Some(old)) => {
            let answer = ask();
            COUNTERS.sole_hits.fetch_add(1, Ordering::Relaxed);
            mismatch(old == answer, "sole name");
            answer
        }
        (_, None) => {
            let answer = ask();
            SOLE.with(|cache| cache.borrow_mut().insert(key, answer, epoch));
            answer
        }
    }
}

/// `shadow`'s comparison of a memoized access list with a fresh collect:
/// their `Debug` forms (every field, in list order; nothing in a list is
/// unordered).
pub(crate) fn same_list<T: std::fmt::Debug>(memo: &T, fresh: &T) -> bool {
    format!("{memo:?}") == format!("{fresh:?}")
}

/// Counts a `shadow` comparison; `same`: no difference.
pub(crate) fn mismatch(same: bool, what: &'static str) {
    #[cfg(test)]
    if !same {
        THREAD_MISMATCHES.with(|count| count.set(count.get() + 1));
    }
    if !same && COUNTERS.mismatches.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(what, "[vm-compute-encode-v2] shadow mismatch: the cached answer differs from the default's");
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`mismatch`]es counted on this thread (exact, unlike [`COUNTERS`]).
    pub(crate) static THREAD_MISMATCHES: Cell<u64> = const { Cell::new(0) };
}

/// Tests: [`sole_name`] in an encoder under `mode`, whatever the switch says.
#[cfg(test)]
pub(crate) fn sole_name_under(mode: Mode, key: SoleKey, ask: impl FnOnce() -> bool) -> bool {
    sole_name_in(mode, provenance_epoch(), key, ask)
}

/// Tests: a new encoder on this thread ([`encoder`] without the switch).
#[cfg(test)]
pub(crate) fn begin_for_test() {
    SOLE.with(|cache| cache.borrow_mut().begin());
}

/// Lines of `[vm-compute-encode-v2]`, one per this many encoders.
pub(crate) const LOG_EVERY: u64 = 4096;

#[derive(Default)]
pub(crate) struct Counters {
    encoders: AtomicU64,
    collects: AtomicU64,
    collects_saved: AtomicU64,
    sole_asks: AtomicU64,
    sole_hits: AtomicU64,
    mismatches: AtomicU64,
    logged_at: AtomicU64,
}

pub(crate) static COUNTERS: Counters = Counters {
    encoders: AtomicU64::new(0),
    collects: AtomicU64::new(0),
    collects_saved: AtomicU64::new(0),
    sole_asks: AtomicU64::new(0),
    sole_hits: AtomicU64::new(0),
    mismatches: AtomicU64::new(0),
    logged_at: AtomicU64::new(0),
};

/// An encoder's memo is done: `computed` collects made, `reused` saved.
/// Logs the line every [`LOG_EVERY`] encoders.
pub(crate) fn note_memo(computed: u64, reused: u64) {
    COUNTERS.collects.fetch_add(computed, Ordering::Relaxed);
    COUNTERS.collects_saved.fetch_add(reused, Ordering::Relaxed);
    let encoders = COUNTERS.encoders.load(Ordering::Relaxed);
    let logged = COUNTERS.logged_at.load(Ordering::Relaxed);
    if encoders >= logged + LOG_EVERY
        && COUNTERS.logged_at.compare_exchange(logged, encoders, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        tracing::info!(
            "[vm-compute-encode-v2] mode={:?} encoders={} collects={} collects_saved={} sole_asks={} sole_hits={} mismatches={}",
            mode(),
            encoders,
            COUNTERS.collects.load(Ordering::Relaxed),
            COUNTERS.collects_saved.load(Ordering::Relaxed),
            COUNTERS.sole_asks.load(Ordering::Relaxed),
            COUNTERS.sole_hits.load(Ordering::Relaxed),
            COUNTERS.mismatches.load(Ordering::Relaxed),
        );
    }
}

#[cfg(test)]
#[path = "metal_compute_encode_v2_tests.rs"]
mod tests;
