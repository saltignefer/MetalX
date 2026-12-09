//! L1c `VICTORY_METAL_ORDINARY_VIEW_SAME`: the deferred ordinary predictor's
//! decision ([`ordinary_decision`]) against its guard environment, and a
//! one-slot world in which the base (`0`), `shadow` and `1` see the same
//! events. The boundary's glue (`metal/descriptor_sync.rs`,
//! `metal/slot_fast_paths.rs`) is Windows-only; [`Backend::refresh`] repeats
//! what it does with a decision: keep the entry and move the keys, or write
//! in full and record the slot.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use proptest::prelude::*;

use super::metal_pending_offlock_v2::TexGenStamp;
use super::metal_view_same::{
    BatchCounts, DeferredSetup, GuardEnv, GuardKind, HeapViewSame, MissReason, OrdinaryCounts, OrdinaryMode, SlotState, SlotViewEntry,
    ViewGuard, logs_mismatch, ordinary_decision, shadow_agrees,
};
use crate::descriptor::{SlotMemory, View};

const BUF: usize = 0xb000;
const BUF_RANGE: (u64, u64) = (0x1000, 0x100);
const MEM: SlotMemory = SlotMemory { title: 7, wrappers: 3 };
const TEX: usize = 0x7000;
const ALIAS: u64 = 0xa000;
const BUFFER_VIEW: (View, Option<u64>) = (View::Shader(BUF, None), None);

#[derive(Default)]
struct Env {
    buffers: RefCell<HashMap<usize, (usize, u64)>>,
    ranges: RefCell<HashMap<(u64, u64), SlotMemory>>,
    epochs: RefCell<HashMap<usize, u64>>,
    mapping: Cell<u64>,
    mapping_busy: Cell<bool>,
    race_next_mapping: Cell<bool>,
    aliases_dirty: Cell<bool>,
    /// `VICTORY_METAL_PENDING_OFFLOCK_V2` on: exact texture generations.
    v2: Cell<bool>,
    tex_gens: RefCell<HashMap<usize, TexGenStamp>>,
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
        let v = self.mapping.get();
        if self.race_next_mapping.replace(false) {
            self.mapping.set(v + 1);
        }
        Some(v)
    }

    fn range_memory(&self, at: u64, len: u64) -> SlotMemory {
        self.ranges.borrow().get(&(at, len)).copied().unwrap_or(MEM)
    }

    fn texture_epoch(&self, bucket: usize) -> u64 {
        self.epochs.borrow().get(&bucket).copied().unwrap_or(1)
    }

    fn aliases_clean(&self) -> bool {
        !self.aliases_dirty.get()
    }

    fn texture_gen_holds(&self, key: usize, stamp: TexGenStamp) -> bool {
        self.tex_gens.borrow().get(&key).copied().unwrap_or_default() == stamp
    }

    fn pending_offlock_v2_on(&self) -> bool {
        self.v2.get()
    }
}

fn env() -> Env {
    let env = Env::default();
    env.buffers.borrow_mut().insert(BUF, (0x9000_0000, 0x4000));
    env
}

fn buffer_view() -> (View, Option<u64>) {
    (View::Shader(BUF, None), None)
}

fn buffer_slot(key: [u32; 2]) -> SlotViewEntry {
    SlotViewEntry {
        key,
        view: View::Shader(BUF, None),
        entry: [0x9000_0010, 0, 0x4000],
        table_as: (0, 0),
        sampled_address: None,
        guest_range: Some((BUF_RANGE.0, BUF_RANGE.0 + BUF_RANGE.1)),
        guard: ViewGuard::Buffer {
            check_at: BUF_RANGE.0,
            check_len: BUF_RANGE.1,
            memory: MEM,
            resource_buf: Some((BUF, 0x9000_0000, 0x4000)),
            is_pool: false,
        },
    }
}

fn texture_slot(key: [u32; 2], alias: bool) -> SlotViewEntry {
    SlotViewEntry {
        key,
        view: View::Shader(TEX, None),
        entry: [0, 0x70_0001, 0],
        table_as: (0, 0),
        sampled_address: alias.then_some(ALIAS),
        guest_range: None,
        guard: ViewGuard::Texture {
            resource_bucket: TEX,
            resource_epoch: 1,
            alias: alias.then_some((ALIAS as usize, 1)),
            resource_key: TEX,
            resource_gen: TexGenStamp::default(),
            alias_exact: None,
        },
    }
}

const K1: [u32; 2] = [1, 1];
const K2: [u32; 2] = [2, 1];

/// The decision for `cached` with the title naming `key` (live) whose view is `view`.
fn decide(cached: &SlotViewEntry, key: [u32; 2], view: &(View, Option<u64>), state: SlotState, env: &Env) -> Result<bool, MissReason> {
    ordinary_decision(cached.entry, Some(key), true, Some(cached), || Some(view), || state, env)
}

#[test]
fn rekey_same_view_hits() {
    let env = env();
    let cached = buffer_slot(K1);
    let resolved = Cell::new(false);
    let key_matched = ordinary_decision(cached.entry, Some(K1), true, Some(&cached), || {
        resolved.set(true);
        None
    }, SlotState::default, &env);
    assert_eq!(key_matched, Ok(true));
    assert!(!resolved.get(), "the cached key needs no view");
    assert_eq!(decide(&cached, K2, &buffer_view(), SlotState::default(), &env), Ok(false));

    // The hit moves the cached key: the next title key is compared with it.
    let mut cache = HeapViewSame::default();
    cache.set(9, cached);
    cache.update_key(9, K2);
    assert_eq!(cache.get(9).map(|c| c.key), Some(K2));
}

#[test]
fn different_view_misses_view() {
    let env = env();
    let cached = buffer_slot(K1);
    let other = (View::Shader(BUF, Some([1; 10])), None);
    assert_eq!(decide(&cached, K2, &other, SlotState::default(), &env), Err(MissReason::View));
    let moved_alias = (View::Shader(BUF, None), Some(ALIAS));
    assert_eq!(decide(&cached, K2, &moved_alias, SlotState::default(), &env), Err(MissReason::View));
    let none = ordinary_decision(cached.entry, Some(K2), true, Some(&cached), || None, SlotState::default, &env);
    assert_eq!(none, Err(MissReason::View));
}

#[test]
fn entry_changed_misses_entry() {
    let env = env();
    let cached = buffer_slot(K1);
    let other = [0x9000_0020, 0, 0x4000];
    let decision = ordinary_decision(other, Some(K1), true, Some(&cached), || Some(&BUFFER_VIEW), SlotState::default, &env);
    assert_eq!(decision, Err(MissReason::Entry));
}

#[test]
fn dead_record_misses() {
    let env = env();
    let cached = buffer_slot(K1);
    let decision = ordinary_decision(cached.entry, Some(K1), false, Some(&cached), || Some(&BUFFER_VIEW), SlotState::default, &env);
    assert_eq!(decision, Err(MissReason::Uncached));
    let decision = ordinary_decision(cached.entry, None, true, Some(&cached), || Some(&BUFFER_VIEW), SlotState::default, &env);
    assert_eq!(decision, Err(MissReason::Uncached));
}

/// pending-stamps-2: the bound range's memory is the same, the buffer's bytes moved.
#[test]
fn buffer_bytes_moved_misses_buf_memory() {
    let env = env();
    let cached = buffer_slot(K1);
    env.buffers.borrow_mut().insert(BUF, (0x9800_0000, 0x4000));
    assert_eq!(env.range_memory(BUF_RANGE.0, BUF_RANGE.1), MEM);
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufMemory));
}

#[test]
fn mapping_version_moved_misses_snapshot() {
    let env = env();
    let cached = buffer_slot(K1);
    env.race_next_mapping.set(true);
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufSnapshot));
    env.mapping_busy.set(true);
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufSnapshot));
    env.mapping_busy.set(false);
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Ok(true));
}

#[test]
fn range_memory_moved_misses() {
    let env = env();
    let cached = buffer_slot(K1);
    env.ranges.borrow_mut().insert(BUF_RANGE, SlotMemory { title: 8, ..MEM });
    assert_eq!(decide(&cached, K2, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufMemory));
}

#[test]
fn texture_epoch_moved_misses() {
    let env = env();
    let view = (View::Shader(TEX, None), Some(ALIAS));
    let cached = texture_slot(K1, true);
    assert_eq!(decide(&cached, K2, &view, SlotState::default(), &env), Ok(false));
    env.epochs.borrow_mut().insert(ALIAS as usize, 2);
    assert_eq!(decide(&cached, K2, &view, SlotState::default(), &env), Err(MissReason::TexEpoch));
    env.epochs.borrow_mut().insert(ALIAS as usize, 1);
    env.epochs.borrow_mut().insert(TEX, 2);
    assert_eq!(decide(&cached, K1, &view, SlotState::default(), &env), Err(MissReason::TexEpoch));
}

#[test]
fn alias_texture_needs_aliases_clean() {
    let env = env();
    env.aliases_dirty.set(true);
    let aliased = texture_slot(K1, true);
    let plain = texture_slot(K1, false);
    let aliased_view = (View::Shader(TEX, None), Some(ALIAS));
    assert_eq!(decide(&aliased, K1, &aliased_view, SlotState::default(), &env), Err(MissReason::AliasesClean));
    assert_eq!(decide(&plain, K2, &(View::Shader(TEX, None), None), SlotState::default(), &env), Ok(false));
    env.aliases_dirty.set(false);
    assert_eq!(decide(&aliased, K1, &aliased_view, SlotState::default(), &env), Ok(true));
}

/// Stage 1: a pool buffer is the pure pass's, whether its guard or the heap's tables say so.
#[test]
fn pool_guard_excluded() {
    let env = env();
    let mut pooled = buffer_slot(K1);
    if let ViewGuard::Buffer { is_pool, .. } = &mut pooled.guard {
        *is_pool = true;
    }
    assert_eq!(decide(&pooled, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::PoolExcluded));
    let pool = SlotState { pool: true, ..SlotState::default() };
    assert_eq!(decide(&buffer_slot(K1), K1, &buffer_view(), pool, &env), Err(MissReason::PoolExcluded));
    // As `effective_guard_kind`: the pool tables exclude buffer guards only.
    let view = (View::Shader(TEX, None), None);
    assert_eq!(decide(&texture_slot(K1, false), K1, &view, pool, &env), Ok(true));
}

#[test]
fn provisional_or_evicted_never_hits() {
    let env = env();
    let provisional = SlotState { provisional: true, ..SlotState::default() };
    let evicted = SlotState { evicted: true, ..SlotState::default() };
    let view = (View::Shader(TEX, None), None);
    let texture = texture_slot(K1, false);
    assert_eq!(decide(&texture, K1, &view, provisional, &env), Err(MissReason::Classify));
    assert_eq!(decide(&texture, K1, &view, evicted, &env), Err(MissReason::Classify));
    assert_eq!(decide(&buffer_slot(K1), K1, &buffer_view(), provisional, &env), Err(MissReason::Classify));
    // As `classify_pending_fast_parts`: eviction is a texture slot's state.
    assert_eq!(decide(&buffer_slot(K1), K1, &buffer_view(), evicted, &env), Ok(true));
}

#[test]
fn null_old_entry_uncached() {
    let env = env();
    let mut cached = buffer_slot(K1);
    cached.entry = [0; 3];
    let decision = ordinary_decision([0; 3], Some(K1), true, Some(&cached), || Some(&BUFFER_VIEW), SlotState::default, &env);
    assert_eq!(decision, Err(MissReason::Uncached));
    let decision = ordinary_decision([1, 0, 0], Some(K1), true, None, || Some(&BUFFER_VIEW), SlotState::default, &env);
    assert_eq!(decision, Err(MissReason::Uncached));
}

/// `VICTORY_METAL_PENDING_OFFLOCK_V2=1`: the exact guard keeps the buffer checks.
#[test]
fn v2_guard_checks_buffer_bytes_pool_and_texture_generations() {
    let env = env();
    env.v2.set(true);
    let cached = buffer_slot(K1);
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Ok(true));
    env.buffers.borrow_mut().insert(BUF, (0x9800_0000, 0x4000));
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufMemory));
    env.buffers.borrow_mut().insert(BUF, (0x9000_0000, 0x4000));
    env.ranges.borrow_mut().insert(BUF_RANGE, SlotMemory { wrappers: 4, ..MEM });
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufMemory));
    env.ranges.borrow_mut().remove(&BUF_RANGE);
    env.race_next_mapping.set(true);
    assert_eq!(decide(&cached, K1, &buffer_view(), SlotState::default(), &env), Err(MissReason::BufSnapshot));
    let mut pooled = buffer_slot(K1);
    if let ViewGuard::Buffer { is_pool, .. } = &mut pooled.guard {
        *is_pool = true;
    }
    assert_eq!(pooled.guard.holds_detailed(&env), Err(MissReason::PoolExcluded));
    // Texture: the exact generations; aliases_clean and the bucket epoch are not read.
    let view = (View::Shader(TEX, None), Some(ALIAS));
    let texture = texture_slot(K1, true);
    env.aliases_dirty.set(true);
    env.epochs.borrow_mut().insert(TEX, 9);
    assert_eq!(decide(&texture, K1, &view, SlotState::default(), &env), Ok(true));
    env.tex_gens.borrow_mut().insert(TEX, TexGenStamp { bulk: 0, seq: 1 });
    assert_eq!(decide(&texture, K1, &view, SlotState::default(), &env), Err(MissReason::TexEpoch));
    env.tex_gens.borrow_mut().remove(&TEX);
    let mut exact = texture_slot(K1, true);
    if let ViewGuard::Texture { alias_exact, .. } = &mut exact.guard {
        *alias_exact = Some((ALIAS as usize, TexGenStamp::default()));
    }
    env.tex_gens.borrow_mut().insert(ALIAS as usize, TexGenStamp { bulk: 1, seq: 0 });
    assert_eq!(decide(&exact, K1, &view, SlotState::default(), &env), Err(MissReason::TexEpoch));
}

#[test]
fn counts_partition_checked_hits_and_misses() {
    let mut counts = OrdinaryCounts::default();
    counts.hit(GuardKind::Texture, true);
    counts.hit(GuardKind::BufferDirect, false);
    counts.hit(GuardKind::Static, true);
    counts.hit(GuardKind::BufferPool, true);
    counts.miss(MissReason::Entry);
    counts.miss(MissReason::Entry);
    counts.miss(MissReason::BufSnapshot);
    assert_eq!((counts.checked, counts.hits, counts.hits_rekey, counts.pool_hits), (7, 4, 1, 1));
    assert_eq!((counts.hits_texture, counts.hits_buffer), (1, 1));
    let mut miss = [0; 9];
    miss[MissReason::Entry as usize] = 2;
    miss[MissReason::BufSnapshot as usize] = 1;
    assert_eq!(counts.miss, miss);
    assert_eq!((counts.mismatch, counts.after_pending), (0, 0));
}

/// The deferred refresh's setup: none with the switch off; aliases clean
/// only with no remap at the boundary and nothing queued since its alias refresh.
#[test]
fn deferred_setup_reads_aliases_clean_per_slot() {
    assert_eq!(DeferredSetup::at_boundary(OrdinaryMode::Off, true), None);
    for mode in [OrdinaryMode::Shadow, OrdinaryMode::On] {
        let setup = DeferredSetup::at_boundary(mode, true).unwrap();
        assert_eq!(setup.mode, mode);
        assert!(setup.aliases_clean(false, false));
        assert!(!setup.aliases_clean(true, false), "a color target changed since the alias refresh");
        assert!(!setup.aliases_clean(false, true), "a regrow rebind queued since the alias refresh");
        let remapped = DeferredSetup::at_boundary(mode, false).unwrap();
        assert!(!remapped.aliases_clean(false, false), "a texture remap at this boundary");
    }
}

#[test]
fn shadow_agrees_on_entry_scope_and_snapshot_only() {
    let (entry, scope, snap) = ([1, 2, 3], 7u8, 5u32);
    assert!(shadow_agrees((entry, scope, &snap), (entry, scope, &snap)));
    assert!(!shadow_agrees((entry, scope, &snap), ([1, 2, 4], scope, &snap)));
    assert!(!shadow_agrees((entry, scope, &snap), (entry, 8, &snap)));
    assert!(!shadow_agrees((entry, scope, &snap), (entry, scope, &6)));
}

/// The boundary took the slot's provisional or evicted mark for the plan's
/// write: with the switch set the slot's cached view goes, off it stays.
#[test]
fn plan_took_mark_forgets_the_slot_only_with_the_switch() {
    for (mode, kept) in [(OrdinaryMode::Off, true), (OrdinaryMode::Shadow, false), (OrdinaryMode::On, false)] {
        let mut cache = HeapViewSame::default();
        cache.set(SLOT, buffer_slot(K1));
        cache.plan_took_mark(SLOT, mode);
        assert_eq!(cache.get(SLOT).is_some(), kept, "{mode:?}");
    }
}

/// Review P1 (`tex_evict` probe): a texture the eviction policy probed
/// (stamp invalidated, slot put in `evicted_slots`, entry kept) whose slot
/// the next plan names. `refresh_evicted_slots_locked` takes the slot out
/// of `evicted_slots`, so the predictor reads `evicted == false`; only the
/// full resolve's texture lookup stamps the texture used. `1` must not hit
/// there, or the texture is evicted three seconds later while in use.
fn probed_texture_run(mode: OrdinaryMode) -> (bool, usize) {
    use super::metal_submit_plan::{RetryBudget, RetrySlots};
    use super::metal_tex_evict::{Candidate, Evictor, Settings};
    const MIB: u64 = 1 << 20;
    let s = Settings::DEFAULT;
    let budget = RetryBudget { frame: 1, released: 0, limit: 0, wrapped: 0, breaker: false };
    let texture = Candidate { key: TEX, last_used_ms: 9_000, bytes: 64 * MIB };
    let mut cache = HeapViewSame::default();
    cache.set(SLOT, texture_slot(K1, false));
    let mut evictor = Evictor::new();
    let mut evicted_slots = RetrySlots::default();
    let mut last_used_ms = texture.last_used_ms;
    // 12 s: idle for 3 s under pressure: probed.
    let plan = evictor.plan(&s, 12_000, 0, 256 * MIB, vec![texture]);
    assert_eq!(plan.probe, [texture]);
    evicted_slots.insert(SLOT, K1);
    evictor.probed(TEX, 12_000, 40);
    // 13 s: the plan names the slot; the boundary takes its mark for the plan's write.
    assert_eq!(evicted_slots.take(Some(&[SLOT].into()), budget), [(SLOT, K1)]);
    cache.plan_took_mark(SLOT, mode);
    let state = || SlotState { provisional: false, evicted: evicted_slots.contains(SLOT), pool: false };
    let view = (View::Shader(TEX, None), None);
    let entry = texture_slot(K1, false).entry;
    let decision = ordinary_decision(entry, Some(K1), true, cache.get(SLOT), || Some(&view), state, &env());
    let hit = mode.takes_hits() && decision.is_ok();
    if !hit {
        // The full resolve asks the texture cache, which stamps the texture.
        last_used_ms = 13_000;
    }
    // 15 s: the probe is 3 s old and every submission made before it completed.
    let plan = evictor.plan(&s, 15_000, 40, 256 * MIB, vec![Candidate { last_used_ms, ..texture }]);
    (hit, plan.evict.len())
}

#[test]
fn probed_texture_the_plan_names_is_resolved_and_kept() {
    for mode in [OrdinaryMode::Off, OrdinaryMode::Shadow, OrdinaryMode::On] {
        assert_eq!(probed_texture_run(mode), (false, 0), "{mode:?}: a texture used after its probe stays");
    }
}

#[test]
fn modes_parse_one_and_shadow_only() {
    assert_eq!(OrdinaryMode::parse(Some("1")), OrdinaryMode::On);
    assert_eq!(OrdinaryMode::parse(Some(" shadow ")), OrdinaryMode::Shadow);
    for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2")] {
        assert_eq!(OrdinaryMode::parse(off), OrdinaryMode::Off, "{off:?}");
    }
    assert!(OrdinaryMode::On.takes_hits());
    assert!(!OrdinaryMode::Shadow.takes_hits());
    assert!(!OrdinaryMode::Off.takes_hits());
    assert!((1..=16).all(logs_mismatch));
    assert!(!logs_mismatch(17) && logs_mismatch(32) && !logs_mismatch(33));
}

// One slot, three backends.

/// What a title record views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Buffer,
    Constant,
    Texture,
    Aliased,
    /// Another texture: a slot of the same shape as `Texture`, another entry.
    OtherTexture,
}

const SRCS: [Src; 5] = [Src::Buffer, Src::Constant, Src::Texture, Src::Aliased, Src::OtherTexture];
const TEX2: usize = 0x7800;
const CONST_RANGE: (u64, u64) = (0x2000, 0x100);

impl Src {
    fn view(self) -> (View, Option<u64>) {
        match self {
            Self::Buffer => buffer_view(),
            Self::Constant => (View::Constant(CONST_RANGE.0, CONST_RANGE.1 as u32), None),
            Self::Texture => (View::Shader(TEX, None), None),
            Self::Aliased => (View::Shader(TEX, Some([1; 10])), Some(ALIAS)),
            Self::OtherTexture => (View::Shader(TEX2, None), None),
        }
    }

    fn range(self) -> Option<(u64, u64)> {
        match self {
            Self::Buffer => Some(BUF_RANGE),
            Self::Constant => Some(CONST_RANGE),
            Self::Texture | Self::Aliased | Self::OtherTexture => None,
        }
    }
}

/// Everything outside the slot: records, memory, textures, aliases.
struct Truth {
    env: Env,
    records: HashMap<[u32; 2], Src>,
    next: u32,
    /// The title slot's record key.
    named: [u32; 2],
    /// Moves pool contents without any guard input (the pool token's job).
    pool_gen: u64,
    /// Moves alias contents without an epoch: only `aliases_clean` tells.
    alias_gen: u64,
    /// Remade textures (eviction) and full levels (provisional): new view ids.
    remade: u64,
    /// An alias change the boundary's alias refresh has handled.
    alias_refresh_due: bool,
    /// An alias change after this boundary's alias refresh (`aliases_clean` false).
    alias_late: bool,
}

impl Truth {
    fn new() -> Self {
        let mut truth = Self {
            env: env(),
            records: HashMap::new(),
            next: 1,
            named: [0, 0],
            pool_gen: 0,
            alias_gen: 0,
            remade: 0,
            alias_refresh_due: false,
            alias_late: false,
        };
        truth.named = truth.record(Src::Buffer);
        truth
    }

    fn record(&mut self, src: Src) -> [u32; 2] {
        let key = [self.next, 1];
        self.next += 1;
        self.records.insert(key, src);
        key
    }

    /// The full resolve: the entry and the guard a write records (pool: the slot's state).
    fn resolve(&self, key: [u32; 2], pool: bool) -> Option<([u64; 3], ViewGuard)> {
        let src = *self.records.get(&key)?;
        let pool_part = if pool { self.pool_gen << 24 } else { 0 };
        let tex = |alias: bool, tex: usize| {
            let epoch = self.env.texture_epoch(tex);
            let id = (tex as u64) << 16 | epoch << 8 | self.remade << 32;
            let id = if alias { id ^ (1 << 60) ^ (self.alias_gen << 44) } else { id };
            let guard = ViewGuard::Texture {
                resource_bucket: tex,
                resource_epoch: epoch,
                alias: alias.then(|| (ALIAS as usize, self.env.texture_epoch(ALIAS as usize))),
                resource_key: tex,
                resource_gen: TexGenStamp::default(),
                alias_exact: None,
            };
            ([0, id, 0], guard)
        };
        Some(match src {
            Src::Buffer | Src::Constant => {
                let (at, len) = src.range().unwrap();
                let memory = self.env.range_memory(at, len);
                let resource_buf = (src == Src::Buffer).then(|| {
                    let (data, width) = self.env.buffer_bytes(BUF).unwrap();
                    (BUF, data, width)
                });
                let base = resource_buf.map_or(0x8000_0000, |(_, data, _)| data as u64);
                let entry = [base + (memory.title << 12) + pool_part + 0x10, 0, len];
                (entry, ViewGuard::Buffer { check_at: at, check_len: len, memory, resource_buf, is_pool: pool })
            }
            Src::Texture => tex(false, TEX),
            Src::Aliased => tex(true, TEX),
            Src::OtherTexture => tex(false, TEX2),
        })
    }
}

/// One backend's slot: the heap entry, its side keys and the view-same cache.
#[derive(Default)]
struct Backend {
    entry: [u64; 3],
    /// The record key the side tables hold the slot under (`gpu_slots`, `texture_keys`).
    side_key: Option<[u32; 2]>,
    /// The guest range the slot is registered under (`guest_slots`).
    range: Option<(u64, u64)>,
    /// The sampled address the slot is registered under (`aliases`).
    alias: Option<u64>,
    state: SlotState,
    cache: HeapViewSame,
    full_writes: u64,
    hits: u64,
    rekeys: u64,
    mismatch: u64,
    stats: BatchCounts,
}

const SLOT: u32 = 3;

impl Backend {
    /// A full write of `key`: what `write_slot` leaves (`record`: and what
    /// `record_view_same_slot` keeps, as the ordinary path under the switch).
    fn write(&mut self, truth: &Truth, key: [u32; 2], record: bool) {
        self.full_writes += 1;
        let live = truth.records.get(&key).copied();
        match truth.resolve(key, self.state.pool) {
            Some((entry, guard)) => {
                let src = live.unwrap();
                self.entry = entry;
                self.side_key = Some(key);
                self.range = src.range();
                self.alias = src.view().1;
                self.state.provisional = false;
                self.state.evicted = false;
                if record {
                    let (view, sampled_address) = src.view();
                    self.cache.set(SLOT, SlotViewEntry {
                        key,
                        view,
                        entry,
                        table_as: (0, 0),
                        sampled_address,
                        guest_range: src.range().map(|(at, len)| (at, at + len)),
                        guard,
                    });
                }
            }
            None => {
                *self = Self { cache: std::mem::take(&mut self.cache), state: self.state, ..*self };
                self.entry = [0; 3];
                if record {
                    self.cache.clear(SLOT);
                }
            }
        }
    }

    /// A writer outside the refresh (alias refresh, guest remap, retry):
    /// rewrites the entry, never the view-same cache.
    fn foreign_write(&mut self, truth: &Truth, key: [u32; 2]) {
        let full_writes = self.full_writes;
        self.write(truth, key, false);
        self.full_writes = full_writes;
    }

    /// The deferred ordinary refresh of the slot under `mode`.
    fn refresh(&mut self, truth: &Truth, mode: OrdinaryMode) {
        let key = truth.named;
        if mode == OrdinaryMode::Off {
            self.write(truth, key, false);
            return;
        }
        let live = truth.records.contains_key(&key);
        let view = truth.records.get(&key).map(|src| src.view());
        let decision = ordinary_decision(self.entry, Some(key), live, self.cache.get(SLOT), || view.as_ref(), || self.state, &truth.env);
        // `classify_pending_fast_parts`: the side tables hold the slot in the cached shape.
        let decision = decision.and_then(|key_matched| {
            let cached = self.cache.get(SLOT).unwrap();
            let shaped = self.side_key.is_some()
                && self.alias == cached.sampled_address
                && self.range.map(|(at, len)| (at, at + len)) == cached.guest_range;
            if shaped { Ok(key_matched) } else { Err(MissReason::Classify) }
        });
        match decision {
            Ok(key_matched) if mode.takes_hits() => {
                self.hits += 1;
                self.rekeys += u64::from(!key_matched);
                self.side_key = Some(key);
                self.cache.take_hit(SLOT, key, GuardKind::Static, key_matched, &mut self.stats);
            }
            Ok(_) => {
                let predicted = self.entry;
                self.write(truth, key, true);
                if self.entry != predicted || self.side_key != Some(key) {
                    self.mismatch += 1;
                }
            }
            Err(_) => self.write(truth, key, true),
        }
    }

    fn observed(&self) -> ([u64; 3], Option<[u32; 2]>, Option<(u64, u64)>, Option<u64>) {
        (self.entry, self.side_key, self.range, self.alias)
    }
}

#[derive(Clone, Copy, Debug)]
enum Event {
    /// The title names a record of `src`, new or (`fresh` false) the one it names now.
    Write { src: usize, fresh: bool },
    /// `descriptor::forget` of the named record.
    Forget,
    /// A guest remap of a range; `rewrite`: the remap pass rewrote the slot.
    Remap { constant: bool, rewrite: bool },
    /// The buffer's bytes moved, its range's memory unchanged (pending-stamps-2).
    BufferBytes,
    TextureEpoch { alias: bool },
    /// A color target an alias shows changed, before (`late` false) or after the alias refresh.
    Alias { late: bool },
    PoolToggle,
    PoolContents,
    Provisional,
    Evict,
    /// Another writer put another record's view in the slot.
    Foreign { src: usize },
    Boundary,
}

fn event() -> impl Strategy<Value = Event> {
    prop_oneof![
        4 => (0..SRCS.len(), any::<bool>()).prop_map(|(src, fresh)| Event::Write { src, fresh }),
        1 => Just(Event::Forget),
        1 => (any::<bool>(), any::<bool>()).prop_map(|(constant, rewrite)| Event::Remap { constant, rewrite }),
        1 => Just(Event::BufferBytes),
        1 => any::<bool>().prop_map(|alias| Event::TextureEpoch { alias }),
        1 => any::<bool>().prop_map(|late| Event::Alias { late }),
        1 => Just(Event::PoolToggle),
        1 => Just(Event::PoolContents),
        1 => Just(Event::Provisional),
        1 => Just(Event::Evict),
        1 => (0..SRCS.len()).prop_map(|src| Event::Foreign { src }),
        5 => Just(Event::Boundary),
    ]
}

struct World {
    truth: Truth,
    /// The base, `shadow` and `1`.
    backends: [Backend; 3],
}

const MODES: [OrdinaryMode; 3] = [OrdinaryMode::Off, OrdinaryMode::Shadow, OrdinaryMode::On];

impl World {
    fn new() -> Self {
        let truth = Truth::new();
        let mut backends: [Backend; 3] = Default::default();
        for b in &mut backends {
            b.write(&truth, truth.named, true);
        }
        Self { truth, backends }
    }

    fn apply(&mut self, event: Event) {
        let truth = &mut self.truth;
        match event {
            Event::Write { src, fresh } => {
                let src = SRCS[src];
                let same = truth.records.get(&truth.named) == Some(&src);
                if fresh || !same {
                    truth.named = truth.record(src);
                }
            }
            Event::Forget => {
                truth.records.remove(&truth.named);
            }
            Event::Remap { constant, rewrite } => {
                let range = if constant { CONST_RANGE } else { BUF_RANGE };
                let memory = truth.env.range_memory(range.0, range.1);
                truth.env.ranges.borrow_mut().insert(range, SlotMemory { title: memory.title + 1, ..memory });
                for b in self.backends.iter_mut().filter(|b| rewrite && b.range == Some(range)) {
                    if let Some(key) = b.side_key {
                        b.foreign_write(truth, key);
                    }
                }
            }
            Event::BufferBytes => {
                let (data, width) = truth.env.buffer_bytes(BUF).unwrap();
                truth.env.buffers.borrow_mut().insert(BUF, (data + 0x10_0000, width));
            }
            Event::TextureEpoch { alias } => {
                let bucket = if alias { ALIAS as usize } else { TEX };
                let epoch = truth.env.texture_epoch(bucket);
                truth.env.epochs.borrow_mut().insert(bucket, epoch + 1);
            }
            Event::Alias { late } => {
                truth.alias_gen += 1;
                if late {
                    truth.alias_late = true;
                } else {
                    truth.alias_refresh_due = true;
                }
            }
            Event::PoolToggle => {
                for b in &mut self.backends {
                    b.state.pool = !b.state.pool;
                }
            }
            Event::PoolContents => truth.pool_gen += 1,
            Event::Provisional | Event::Evict => {
                truth.remade += 1;
                for b in self.backends.iter_mut().filter(|b| b.entry[0] == 0 && b.entry[1] != 0) {
                    if matches!(event, Event::Provisional) {
                        b.state.provisional = true;
                    } else {
                        b.state.evicted = true;
                    }
                }
            }
            Event::Foreign { src } => {
                let key = truth.record(SRCS[src]);
                for b in &mut self.backends {
                    b.foreign_write(truth, key);
                }
            }
            Event::Boundary => self.boundary(),
        }
    }

    /// Alias refresh, then the deferred ordinary refresh with this boundary's guard environment.
    fn boundary(&mut self) {
        let truth = &mut self.truth;
        if truth.alias_refresh_due {
            truth.alias_refresh_due = false;
            for b in self.backends.iter_mut().filter(|b| b.alias == Some(ALIAS)) {
                if let Some(key) = b.side_key {
                    b.foreign_write(truth, key);
                }
            }
        }
        truth.env.aliases_dirty.set(truth.alias_late);
        for (b, mode) in self.backends.iter_mut().zip(MODES) {
            // `refresh_evicted_slots_locked`: the plan names the slot, so its marks are taken for the plan's write.
            if b.state.provisional || b.state.evicted {
                b.state.provisional = false;
                b.state.evicted = false;
                b.cache.plan_took_mark(SLOT, mode);
            }
            b.refresh(truth, mode);
        }
        if truth.alias_late {
            truth.alias_late = false;
            truth.alias_refresh_due = true;
        }
    }

    fn check(&self) -> Result<(), TestCaseError> {
        let [base, shadow, on] = &self.backends;
        prop_assert_eq!(on.observed(), base.observed(), "1 against the base");
        prop_assert_eq!(shadow.observed(), base.observed(), "shadow against the base");
        prop_assert_eq!(shadow.full_writes, base.full_writes, "shadow writes every slot in full");
        prop_assert_eq!(shadow.mismatch, 0, "a predicted hit the full write disagrees with");
        Ok(())
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1024, ..ProptestConfig::default() })]

    /// After every event, `1` and `shadow` leave the slot as the base does.
    #[test]
    fn one_and_shadow_leave_the_slot_as_the_base(events in prop::collection::vec(event(), 1..48)) {
        let mut world = World::new();
        for event in events {
            world.apply(event);
            world.check()?;
        }
        world.boundary();
        world.check()?;
    }
}

/// The world reaches hits, rekeyed hits and every guard's miss: the property is not vacuous.
#[test]
fn the_world_reaches_hits() {
    let mut world = World::new();
    let script = [
        Event::Boundary,
        Event::Write { src: 0, fresh: true },
        Event::Boundary,
        Event::Boundary,
        Event::Write { src: 3, fresh: true },
        Event::Boundary,
        Event::Write { src: 3, fresh: true },
        Event::Boundary,
        Event::Alias { late: true },
        Event::Boundary,
        Event::Boundary,
    ];
    for event in script {
        world.apply(event);
        world.check().unwrap();
    }
    let [base, shadow, on] = &world.backends;
    assert_eq!((on.hits, on.rekeys), (5, 2), "a rekeyed hit leaves the next one key-matched");
    assert_eq!((on.stats.hits, on.stats.key_hits), (5, 3));
    assert_eq!(on.full_writes + on.hits, base.full_writes);
    assert_eq!(shadow.full_writes, base.full_writes);
}
