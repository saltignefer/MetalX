//! Exact skip for unchanged pending title slots (`VICTORY_METAL_PENDING_EXACT_SKIP=1`,
//! off by default; W12-27).
//!
//! The pending loop of `boundary_slots` (`hs_pending`) already short-cuts a
//! slot whose cached view (`metal_view_same`) still holds: it classifies the
//! slot's side tables, then replaces the record key in them in place. When
//! the title slot names the very record the cache was made from (same
//! `[index, generation]` words, so the same descriptor bytes) the slot
//! cannot have a new key to replace: this path then skips the
//! classification (`apply_pending_fast_parts` checks the same predicates
//! before it touches anything) and the cache key update.
//!
//! [`check`] is the whole proof. A slot is skipped only when ALL hold:
//!
//! - the published entry is not null and equals the cached entry word for word;
//! - the slot's record key is live and equals the cached key (same descriptor words);
//! - the slot is neither provisional, evicted, nor a pool slot (pool ranges and
//!   pool marks belong to the pure pass);
//! - the cached guard holds now: the buffer's backing (`buffer_bytes`), the
//!   bound range's memory (`SlotMemory`: wrappers, provenance, remaps), the
//!   mapping version read on both sides of that, or the texture's (and its
//!   alias's) retirement epoch and clean aliases.
//!
//! Anything else returns a [`Miss`] and the slot takes the existing path.
//! This never publishes a freshness stamp and is independent of the parked
//! `VICTORY_METAL_PENDING_STAMPS`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::metal_view_same::{GuardEnv, MissReason, SlotViewEntry, ViewGuard};

/// `VICTORY_METAL_PENDING_EXACT_SKIP`: `1` or `on` turns it on; unset or anything else is off.
pub(super) fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// The switch, read from the environment once.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_PENDING_EXACT_SKIP").ok().as_deref());
        if on {
            tracing::info!("Metal: unchanged pending slots skip classification (VICTORY_METAL_PENDING_EXACT_SKIP=1)");
        }
        on
    })
}

/// Why a slot did not take the exact skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Miss {
    /// The published entry is null.
    NullEntry,
    /// No record key, or the record is no longer live.
    NoKey,
    /// No cached view for the slot.
    Uncached,
    /// The published entry differs from the cached one.
    Entry,
    /// The title slot names another record (other descriptor words).
    Key,
    /// The slot is provisional or evicted.
    SlotState,
    /// The slot is a pool range or pool-marked, or its cached guard says pool.
    Pool,
    /// The cached guard no longer holds (backing, range memory, mapping, epoch).
    Guard(MissReason),
    /// The side tables did not hold the slot in the cached shape.
    Apply,
}

const MISS_KINDS: usize = 9;

impl Miss {
    fn slot(self) -> usize {
        match self {
            Self::NullEntry => 0,
            Self::NoKey => 1,
            Self::Uncached => 2,
            Self::Entry => 3,
            Self::Key => 4,
            Self::SlotState => 5,
            Self::Pool => 6,
            Self::Guard(_) => 7,
            Self::Apply => 8,
        }
    }
}

/// What the heap's own tables say of the slot, read under the heaps lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SlotState {
    pub(super) provisional: bool,
    pub(super) evicted: bool,
    /// `pool_ranges` holds the slot or `pool_marked` contains it.
    pub(super) pool: bool,
}

/// Whether the slot whose published words are `old` and whose title record
/// key is `key` (already filtered to live records) may skip; see the module docs.
pub(super) fn check(
    old_null: bool,
    old: [u64; 3],
    key: Option<[u32; 2]>,
    cached: Option<&SlotViewEntry>,
    state: SlotState,
    env: &impl GuardEnv,
) -> Result<(), Miss> {
    if old_null {
        return Err(Miss::NullEntry);
    }
    let key = key.ok_or(Miss::NoKey)?;
    let cached = cached.ok_or(Miss::Uncached)?;
    if cached.entry != old {
        return Err(Miss::Entry);
    }
    if cached.key != key {
        return Err(Miss::Key);
    }
    if state.provisional || state.evicted {
        return Err(Miss::SlotState);
    }
    if state.pool || matches!(cached.guard, ViewGuard::Buffer { is_pool: true, .. }) {
        return Err(Miss::Pool);
    }
    cached.guard.holds_detailed(env).map_err(Miss::Guard)
}

/// Counts for one boundary, added to process totals at its end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BatchCounts {
    pub(super) hits: u64,
    pub(super) misses: [u64; MISS_KINDS],
}

impl BatchCounts {
    pub(super) fn hit(&mut self) {
        self.hits += 1;
    }

    pub(super) fn miss(&mut self, miss: Miss) {
        self.misses[miss.slot()] += 1;
    }
}

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: [AtomicU64; MISS_KINDS] = [const { AtomicU64::new(0) }; MISS_KINDS];
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);
const SUMMARY_EVERY: u64 = 600;

/// Adds a boundary's counts; every `SUMMARY_EVERY` boundaries with the switch on, logs the totals.
pub(super) fn add_counts(batch: BatchCounts) {
    if batch == BatchCounts::default() {
        return;
    }
    HITS.fetch_add(batch.hits, Ordering::Relaxed);
    for (total, n) in MISSES.iter().zip(batch.misses) {
        if n != 0 {
            total.fetch_add(n, Ordering::Relaxed);
        }
    }
    if (BOUNDARIES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(SUMMARY_EVERY) {
        let m: [u64; MISS_KINDS] = std::array::from_fn(|i| MISSES[i].load(Ordering::Relaxed));
        tracing::info!(
            hits = HITS.load(Ordering::Relaxed),
            null = m[0], no_key = m[1], uncached = m[2], entry = m[3], key = m[4],
            slot_state = m[5], pool = m[6], guard = m[7], apply = m[8],
            "pending exact skip (VICTORY_METAL_PENDING_EXACT_SKIP)"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    use super::*;
    use crate::descriptor::{SlotMemory, View};

    struct Env {
        buffers: RefCell<HashMap<usize, (usize, u64)>>,
        ranges: RefCell<HashMap<(u64, u64), SlotMemory>>,
        epochs: RefCell<HashMap<usize, u64>>,
        mapping: Cell<u64>,
        mapping_busy: Cell<bool>,
        remap_between_reads: Cell<bool>,
        aliases_clean: Cell<bool>,
    }

    impl Env {
        fn new() -> Self {
            Self {
                buffers: RefCell::default(),
                ranges: RefCell::default(),
                epochs: RefCell::default(),
                mapping: Cell::new(5),
                mapping_busy: Cell::new(false),
                remap_between_reads: Cell::new(false),
                aliases_clean: Cell::new(true),
            }
        }
    }

    impl GuardEnv for Env {
        type MappingVersion = u64;

        fn buffer_bytes(&self, resource: usize) -> Option<(usize, u64)> {
            self.buffers.borrow().get(&resource).copied()
        }

        fn mapping_version(&self, _at: u64, _len: u64) -> Option<u64> {
            if self.mapping_busy.get() {
                return None;
            }
            let version = self.mapping.get();
            if self.remap_between_reads.replace(false) {
                self.mapping.set(version + 2);
            }
            Some(version)
        }

        fn range_memory(&self, at: u64, len: u64) -> SlotMemory {
            self.ranges.borrow().get(&(at, len)).copied().unwrap_or(SlotMemory { title: 1, wrappers: 1 })
        }

        fn texture_epoch(&self, bucket: usize) -> u64 {
            self.epochs.borrow().get(&bucket).copied().unwrap_or(1)
        }

        fn aliases_clean(&self) -> bool {
            self.aliases_clean.get()
        }
    }

    const KEY: [u32; 2] = [40, 3];
    const WORDS: [u64; 3] = [0x9000_0000, 0, 256];
    const RES: usize = 0xabc0;
    const AT: u64 = 0x2_0000_0000;
    const LEN: u64 = 0x100;
    const MEMORY: SlotMemory = SlotMemory { title: 7, wrappers: 3 };

    fn buffer_slot() -> SlotViewEntry {
        SlotViewEntry {
            key: KEY,
            view: View::Constant(AT, LEN as u32),
            entry: WORDS,
            table_as: (AT, 0),
            sampled_address: None,
            guest_range: Some((AT, AT + LEN)),
            guard: ViewGuard::Buffer {
                check_at: AT,
                check_len: LEN,
                memory: MEMORY,
                resource_buf: Some((RES, 0x1000, LEN)),
                is_pool: false,
            },
        }
    }

    fn texture_slot(alias: Option<(usize, u64)>) -> SlotViewEntry {
        SlotViewEntry {
            key: KEY,
            view: View::Constant(AT, LEN as u32),
            entry: [0, 77, 0x10],
            table_as: (0, 0),
            sampled_address: alias.map(|(bucket, _)| bucket as u64),
            guest_range: None,
            guard: ViewGuard::Texture {
                resource_bucket: 9,
                resource_epoch: 1,
                alias,
                resource_key: 0x900,
                resource_gen: crate::backend::metal_pending_offlock_v2::TexGenStamp::default(),
                alias_exact: None,
            },
        }
    }

    fn buffer_env() -> Env {
        let env = Env::new();
        env.buffers.borrow_mut().insert(RES, (0x1000, LEN));
        env.ranges.borrow_mut().insert((AT, LEN), MEMORY);
        env
    }

    fn run(cached: &SlotViewEntry, env: &Env) -> Result<(), Miss> {
        check(false, cached.entry, Some(KEY), Some(cached), SlotState::default(), env)
    }

    #[test]
    fn off_unless_set_to_one() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("shadow")));
        assert!(parse(Some("1")));
        assert!(parse(Some(" on ")));
    }

    #[test]
    fn identical_words_backing_and_state_hit() {
        assert_eq!(run(&buffer_slot(), &buffer_env()), Ok(()));
        assert_eq!(run(&texture_slot(None), &Env::new()), Ok(()));
        let sampler = SlotViewEntry { guard: ViewGuard::Static, ..buffer_slot() };
        assert_eq!(run(&sampler, &Env::new()), Ok(()));
    }

    #[test]
    fn changed_descriptor_words_miss() {
        let cached = buffer_slot();
        let env = buffer_env();
        // Another record (new generation) names the slot: re-decode.
        assert_eq!(check(false, WORDS, Some([40, 4]), Some(&cached), SlotState::default(), &env), Err(Miss::Key));
        assert_eq!(check(false, WORDS, Some([41, 3]), Some(&cached), SlotState::default(), &env), Err(Miss::Key));
        // A dead record or no record at all.
        assert_eq!(check(false, WORDS, None, Some(&cached), SlotState::default(), &env), Err(Miss::NoKey));
        // The published entry was rewritten by another path.
        let other = [WORDS[0] + 0x100, WORDS[1], WORDS[2]];
        assert_eq!(check(false, other, Some(KEY), Some(&cached), SlotState::default(), &env), Err(Miss::Entry));
        assert_eq!(check(true, [0; 3], Some(KEY), Some(&cached), SlotState::default(), &env), Err(Miss::NullEntry));
        assert_eq!(check(false, WORDS, Some(KEY), None, SlotState::default(), &env), Err(Miss::Uncached));
    }

    #[test]
    fn backing_remap_or_reallocation_misses() {
        let cached = buffer_slot();
        // The buffer was re-created at another address.
        let env = buffer_env();
        env.buffers.borrow_mut().insert(RES, (0x8000, LEN));
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufMemory)));
        // Resized in place.
        let env = buffer_env();
        env.buffers.borrow_mut().insert(RES, (0x1000, LEN * 2));
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufMemory)));
        // Released.
        let env = buffer_env();
        env.buffers.borrow_mut().clear();
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufMemory)));
        // A remap in flight, or one landing between the two version reads.
        let env = buffer_env();
        env.mapping_busy.set(true);
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufSnapshot)));
        let env = buffer_env();
        env.remap_between_reads.set(true);
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufSnapshot)));
        // A texture retired and remade in its bucket, or its alias.
        let env = Env::new();
        env.epochs.borrow_mut().insert(9, 2);
        assert_eq!(run(&texture_slot(None), &env), Err(Miss::Guard(MissReason::TexEpoch)));
        let env = Env::new();
        env.epochs.borrow_mut().insert(12, 4);
        assert_eq!(run(&texture_slot(Some((12, 3))), &env), Err(Miss::Guard(MissReason::TexEpoch)));
    }

    #[test]
    fn shadow_range_changes_miss() {
        let cached = buffer_slot();
        // A wrapper over the bound range was evicted or replaced.
        let env = buffer_env();
        env.ranges.borrow_mut().insert((AT, LEN), SlotMemory { wrappers: 4, ..MEMORY });
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufMemory)));
        // The title memory's provenance (remap, decommit) changed there.
        let env = buffer_env();
        env.ranges.borrow_mut().insert((AT, LEN), SlotMemory { title: 8, ..MEMORY });
        assert_eq!(run(&cached, &env), Err(Miss::Guard(MissReason::BufMemory)));
        // Aliases still being refreshed: a sampled alias may move.
        let env = Env::new();
        env.aliases_clean.set(false);
        assert_eq!(run(&texture_slot(Some((12, 1))), &env), Err(Miss::Guard(MissReason::AliasesClean)));
    }

    #[test]
    fn provisional_evicted_and_pool_slots_miss() {
        let cached = buffer_slot();
        let env = buffer_env();
        let at = |state| check(false, WORDS, Some(KEY), Some(&cached), state, &env);
        assert_eq!(at(SlotState { provisional: true, ..SlotState::default() }), Err(Miss::SlotState));
        assert_eq!(at(SlotState { evicted: true, ..SlotState::default() }), Err(Miss::SlotState));
        assert_eq!(at(SlotState { pool: true, ..SlotState::default() }), Err(Miss::Pool));
        let pool = SlotViewEntry {
            guard: match cached.guard {
                ViewGuard::Buffer { check_at, check_len, memory, resource_buf, .. } => {
                    ViewGuard::Buffer { check_at, check_len, memory, resource_buf, is_pool: true }
                }
                guard => guard,
            },
            ..cached.clone()
        };
        assert_eq!(run(&pool, &env), Err(Miss::Pool));
    }

    #[test]
    fn counts_land_in_their_reason() {
        let mut batch = BatchCounts::default();
        batch.hit();
        batch.miss(Miss::Key);
        batch.miss(Miss::Guard(MissReason::TexEpoch));
        batch.miss(Miss::Guard(MissReason::BufMemory));
        assert_eq!(batch.hits, 1);
        assert_eq!(batch.misses[Miss::Key.slot()], 1);
        assert_eq!(batch.misses[Miss::Guard(MissReason::BufMemory).slot()], 2);
        assert_eq!(batch.misses.iter().sum::<u64>(), 3);
    }
}
