use std::collections::{HashMap, HashSet};

use super::*;
use crate::backend::metal_alias_slots::AliasSlots;
use crate::backend::metal_guest_fallback::GuestMiss;
use crate::backend::metal_provisional::ProvisionalSlots;
use crate::backend::metal_submit_plan::RetrySlots;
use crate::backend::metal_tex_evict::SlotKeys;
use crate::backend::metal_texture_heap::{RetryClock, TextureRetries};

const NULL: [u64; 3] = [0; 3];
const K1: [u32; 2] = [3, 1];
const K2: [u32; 2] = [3, 2];
const K3: [u32; 2] = [4, 1];
const GPU: u64 = 0x9000_0000;

/// `DescriptorEntry::buffer(gpu, bytes)` as words (sizes here stay under its mask).
fn buffer_words(gpu: u64, bytes: u64) -> [u64; 3] {
    [gpu, 0, bytes]
}

fn is_texture(entry: [u64; 3]) -> bool {
    entry[0] == 0 && entry[1] != 0
}

/// One slot write as `finish_write_record` sees it after resolution.
#[derive(Clone, Copy, Debug)]
struct Input {
    key: Option<[u32; 2]>,
    entry: [u64; 3],
    sampled_address: Option<u64>,
    guest_range: Option<(u64, u64)>,
    missing: bool,
    provisional: Option<u64>,
    token: bool,
    denied: bool,
    miss: GuestMiss,
    depth: bool,
    writeback: bool,
}

impl Input {
    fn buffer(key: [u32; 2], gpu: u64, bytes: u64, guest_range: Option<(u64, u64)>) -> Self {
        Self {
            key: Some(key),
            entry: buffer_words(gpu, bytes),
            sampled_address: None,
            guest_range,
            missing: false,
            provisional: None,
            token: false,
            denied: false,
            miss: GuestMiss::default(),
            depth: false,
            writeback: false,
        }
    }

    fn texture(key: [u32; 2], view: u64, sampled_address: Option<u64>) -> Self {
        Self { entry: [0, view, 0], sampled_address, guest_range: None, ..Self::buffer(key, 0, 0, None) }
    }

    /// What a matched description bound to `gpu` hands the full writer.
    fn of(write: &Write) -> Self {
        Self { entry: write.entry, ..Self::buffer(write.key, 0, 0, Some(write.guest_range)) }
    }
}

/// A plain buffer write of `recipe` bound at `gpu`, as the submit thread forms it.
fn write_of(key: [u32; 2], recipe: &Recipe, gpu: u64) -> Write {
    Write { key, entry: buffer_words(gpu, recipe.bytes), guest_range: recipe.guest_range(), tables: None }
}

fn recipe(va: u64, bytes: u64) -> Recipe {
    Recipe { va, bytes, table: (va, 4), cut: false, uav: false, format: None }
}

/// The side tables of one heap; view tables are checked apart ([`predict`]).
struct State {
    entries: Vec<[u64; 3]>,
    guest_slots: GuestSlots,
    gpu_slots: GuestSlots,
    pool_ranges: PoolRanges,
    provisional: ProvisionalSlots,
    provisional_tokens: HashMap<u32, u8>,
    evicted_slots: RetrySlots,
    texture_retries: TextureRetries,
    aliases: AliasSlots,
    texture_keys: SlotKeys,
    depth_views: HashSet<u32>,
    writeback_views: HashSet<u32>,
    /// `pool_marked`: set by the pure pass under `Index::Full`/`Shadow`,
    /// read or written by neither ordinary writer.
    pool_marked: HashSet<u32>,
}

/// How the pure pass leaves a pool slot's side tables, by `VICTORY_METAL_PURE_INDEX`
/// (`pure_write`): `Full` keeps only the pool range and the mark; `Off`
/// keeps guest and GPU records and no pool range; `Shadow` keeps all.
#[derive(Clone, Copy, Debug)]
enum PoolIndex {
    Full,
    Off,
    Shadow,
}

/// A slot admission ([`check`], [`check_absolute`]).
type Admit = fn(&SlotSnapshot, &Write) -> Result<Plan, Skip>;

impl State {
    fn new(count: usize, lean: bool) -> Self {
        let slots = || if lean { GuestSlots::new() } else { GuestSlots::default() };
        Self {
            entries: vec![NULL; count],
            guest_slots: slots(),
            gpu_slots: slots(),
            pool_ranges: PoolRanges::default(),
            provisional: ProvisionalSlots::default(),
            provisional_tokens: HashMap::new(),
            evicted_slots: RetrySlots::default(),
            texture_retries: TextureRetries::default(),
            aliases: AliasSlots::default(),
            texture_keys: SlotKeys::default(),
            depth_views: HashSet::new(),
            writeback_views: HashSet::new(),
            pool_marked: HashSet::new(),
        }
    }

    fn tables(&mut self) -> Tables<'_> {
        Tables { guest_slots: &mut self.guest_slots, gpu_slots: &mut self.gpu_slots, pool_ranges: &mut self.pool_ranges }
    }

    /// `finish_write_record`'s bookkeeping and entry write, line for line
    /// (min-LOD and view tables aside; depth/writeback as membership).
    fn full(&mut self, index: u32, input: &Input) {
        let key = input.key;
        self.provisional.update(index, key.zip(input.provisional));
        if input.token && key.is_some() && input.provisional.is_some() {
            self.provisional_tokens.insert(index, 1);
        } else if !self.provisional_tokens.is_empty() {
            self.provisional_tokens.remove(&index);
        }
        self.guest_slots.update(index, input.guest_range.zip(key));
        self.pool_ranges.set(index, None);
        self.gpu_slots.update(index, key.filter(|_| input.entry[0] != 0).map(|key| ((input.entry[0], input.entry[0].saturating_add(1)), key)));
        if let Some(key) = key.filter(|_| input.miss.retries_next_submission(input.missing, input.guest_range.is_some())) {
            self.evicted_slots.retry(index, key, input.miss.denied);
        } else if !self.evicted_slots.is_empty() {
            self.evicted_slots.remove(&index);
        }
        if let Some(key) = key.filter(|_| input.denied) {
            self.texture_retries.queue(index, key, RetryClock { frame: 1, generation: 1, breaker: false });
        } else {
            self.texture_retries.clear(index);
        }
        self.aliases.record(index, key, input.sampled_address);
        let old = self.entries[index as usize];
        self.texture_keys.rewrite(index, key, is_texture(old), is_texture(input.entry));
        if old == input.entry { return; }
        self.entries[index as usize] = input.entry;
        let texture = input.entry[0] == 0 && input.entry[1] != 0;
        if texture && input.depth { self.depth_views.insert(index); } else { self.depth_views.remove(&index); }
        if texture && input.writeback { self.writeback_views.insert(index); } else { self.writeback_views.remove(&index); }
    }

    /// The submit thread with `VICTORY_METAL_PREPARE_ORDINARY=1` for a
    /// matched, bound description: the specialized write for a proven
    /// changed transition, else the full writer.
    fn prepared(&mut self, index: u32, write: &Write) -> Result<Plan, Skip> {
        self.prepared_by(check, index, write)
    }

    /// [`Self::prepared`] with the admission `admit`.
    fn prepared_by(&mut self, admit: Admit, index: u32, write: &Write) -> Result<Plan, Skip> {
        let checked = admit(&self.snapshot(index), write);
        match checked {
            Ok(plan) if plan.changed => {
                apply(&mut self.tables(), index, &plan);
                self.entries[index as usize] = plan.entry;
            }
            _ => self.full(index, &Input::of(write)),
        }
        checked
    }

    /// A pure-pass pool write (`pure_write` under `Index::Full`), unmarked
    /// (the 78a1edca harness: marks are [`Self::pool_write_as`]'s).
    fn pool_write(&mut self, index: u32, key: [u32; 2], range: (u64, u64), gpu_va: u64) {
        self.guest_slots.update(index, None);
        self.gpu_slots.update(index, None);
        self.pool_ranges.set(index, Some((range, key)));
        self.pool_write_rest(index, key, range, gpu_va);
    }

    /// A pure-pass pool write under `shape`, with its mark.
    fn pool_write_as(&mut self, shape: PoolIndex, index: u32, key: [u32; 2], range: (u64, u64), gpu_va: u64) {
        let gpu = Some(((gpu_va, gpu_va.saturating_add(1)), key));
        match shape {
            PoolIndex::Full => {
                self.guest_slots.update(index, None);
                self.gpu_slots.update(index, None);
                self.pool_ranges.set(index, Some((range, key)));
                self.pool_marked.insert(index);
            }
            PoolIndex::Off => {
                self.guest_slots.update(index, Some((range, key)));
                self.pool_ranges.set(index, None);
                self.gpu_slots.update(index, gpu);
            }
            PoolIndex::Shadow => {
                self.guest_slots.update(index, Some((range, key)));
                self.pool_ranges.set(index, Some((range, key)));
                self.gpu_slots.update(index, gpu);
                self.pool_marked.insert(index);
            }
        }
        self.provisional.update(index, None);
        self.provisional_tokens.remove(&index);
        self.evicted_slots.remove(&index);
        self.texture_retries.clear(index);
        self.pool_write_rest(index, key, range, gpu_va);
        self.depth_views.remove(&index);
        self.writeback_views.remove(&index);
    }

    fn pool_write_rest(&mut self, index: u32, key: [u32; 2], range: (u64, u64), gpu_va: u64) {
        self.aliases.record(index, Some(key), None);
        let old = self.entries[index as usize];
        self.texture_keys.rewrite(index, Some(key), is_texture(old), false);
        self.entries[index as usize] = [gpu_va, 0, range.1 - range.0];
    }

    /// Retirement or pressure eviction of a wrapper: the slot is nulled
    /// through `gpu_slots` and requeued for a retry.
    fn evict(&mut self, index: u32) {
        let key = self.gpu_slots.key(index);
        self.gpu_slots.update(index, None);
        self.entries[index as usize] = NULL;
        if let Some(key) = key { self.evicted_slots.retry(index, key, false); }
    }

    fn snapshot(&self, index: u32) -> SlotSnapshot {
        SlotSnapshot {
            entry: self.entries[index as usize],
            table_address: 0,
            table_stride: 0,
            table_min_lod_word: 0,
            guest_range: self.guest_slots.bounds(index),
            guest_key: self.guest_slots.key(index),
            pool_range: self.pool_ranges.get(index),
            pool_key: self.pool_ranges.key(index),
            pool_marked: self.pool_marked.contains(&index),
            gpu_range: self.gpu_slots.bounds(index),
            gpu_key: self.gpu_slots.key(index),
            provisional: self.provisional.get(index),
            has_provisional_token: self.provisional_tokens.contains_key(&index),
            evicted: self.evicted_slots.get(index),
            texture_retry: self.texture_retries.get(index),
            alias: self.aliases.entry(index),
            texture_key: self.texture_keys.get(index),
            has_depth_view: self.depth_views.contains(&index),
            has_writeback_view: self.writeback_views.contains(&index),
        }
    }

    /// Every slot plus the reverse queries across slots: guest/GPU overlap
    /// (remap and wrapper eviction), remap `affected`, pool overlap, alias targets.
    #[allow(clippy::type_complexity)]
    fn all(&self) -> (Vec<SlotSnapshot>, Vec<Vec<u32>>, Vec<Vec<(u32, [u32; 2])>>, Vec<(u32, [u32; 2])>) {
        let slots = (0..self.entries.len() as u32).map(|i| self.snapshot(i)).collect();
        let windows = [(0, u64::MAX), (0x1000, 0x2000), (0x1080, 0x1081), (0x2000, 0x3000), (GPU, GPU + 0x10_0000)];
        let mut overlapping: Vec<Vec<u32>> = windows.iter()
            .flat_map(|&(lo, hi)| [self.guest_slots.overlapping(lo, hi), self.gpu_slots.overlapping(lo, hi)])
            .collect();
        overlapping.iter_mut().for_each(|slots| slots.sort_unstable());
        let mut affected: Vec<Vec<(u32, [u32; 2])>> = windows.iter()
            .map(|&(lo, hi)| self.guest_slots.affected(&[(lo, hi)]))
            .collect();
        affected.iter_mut().for_each(|slots| slots.sort_unstable());
        let targets: HashSet<u64> = (0..8u64).map(|n| 0xA000_0000 + n * 0x1000).collect();
        let mut aliases = self.aliases.affected(&targets);
        aliases.sort_unstable();
        (slots, overlapping, affected, aliases)
    }
}

/// `prepare` on two heaps, then `write` with `VICTORY_METAL_PREPARE_ORDINARY=1`
/// on one and the full writer on the other: both end equal, every reverse
/// query included, and an admitted slot ends as [`predict`] said.
fn both(lean: bool, prepare: impl Fn(&mut State), index: u32, write: Write) -> Result<Plan, Skip> {
    both_by(check, lean, prepare, index, write)
}

/// [`both`] with the admission `admit`.
fn both_by(admit: Admit, lean: bool, prepare: impl Fn(&mut State), index: u32, write: Write) -> Result<Plan, Skip> {
    let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
    prepare(&mut fast);
    prepare(&mut full);
    let before = fast.snapshot(index);
    let verdict = fast.prepared_by(admit, index, &write);
    full.full(index, &Input::of(&write));
    assert_eq!(fast.all(), full.all(), "{write:?} {verdict:?}");
    if let Ok(plan) = &verdict {
        assert_eq!(predict(&before, plan), full.snapshot(index), "{write:?}");
    }
    verdict
}

fn ordinary(index: u32, key: [u32; 2], va: u64, bytes: u64, gpu: u64) -> impl Fn(&mut State) {
    move |s: &mut State| s.full(index, &Input::buffer(key, gpu, bytes, Some((va, va + bytes))))
}

#[test]
fn parse_mode_handles_all_values() {
    // on by default; `0` (or `off`, or anything unknown) turns it off
    for on in [None, Some(""), Some(" ")] {
        assert_eq!(parse_mode(on), Mode::On, "{on:?}");
    }
    for off in ["0", " 0 ", "off", "2", "pool"] {
        assert_eq!(parse_mode(Some(off)), Mode::Off, "{off}");
    }
    assert_eq!(parse_mode(Some("shadow")), Mode::Shadow);
    assert_eq!(parse_mode(Some(" shadow ")), Mode::Shadow);
    assert_eq!(parse_mode(Some("1")), Mode::On);
    assert_eq!(parse_mode(Some("on")), Mode::On);
}

// --- Descriptions: the factored checked/clamped arithmetic ------------------

const DIMENSION_BUFFER: u32 = 1;
const FLAG_RAW: u32 = 1;
const R32_UINT: u32 = 42;
const R32_TYPELESS: u32 = 39;

fn srv(format: u32, first: u64, n: u32, stride: u32, flags: u32) -> [u32; 10] {
    [format, DIMENSION_BUFFER, 0x1688, 0, first as u32, (first >> 32) as u32, n, stride, flags, 0]
}

fn uav(format: u32, first: u64, n: u32, stride: u32, flags: u32) -> [u32; 10] {
    [format, DIMENSION_BUFFER, first as u32, (first >> 32) as u32, n, stride, 0, 0, flags, 0]
}

fn placed(unordered: bool, view: [u32; 10], address: u64) -> View {
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&view);
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(unordered, [0; 14], desc)
}

/// The views a slot can hold, with what `view_buffer` names for each.
fn views() -> Vec<(&'static str, View, Option<(u64, u64)>)> {
    const BASE: u64 = 0x7_0000_1000;
    vec![
        ("constant", View::Constant(BASE, 256), None),
        ("constant misaligned", View::Constant(BASE + 4, 252), None),
        ("constant empty", View::Constant(BASE, 0), None),
        ("constant wraps", View::Constant(u64::MAX - 16, 256), None),
        ("srv whole", View::Shader(1, None), Some((BASE, 4096))),
        ("srv raw", View::Shader(1, Some(srv(R32_TYPELESS, 16, 64, 0, FLAG_RAW))), Some((BASE, 4096))),
        ("srv structured odd", View::Shader(1, Some(srv(0, 3, 10, 12, 0))), Some((BASE, 4096))),
        ("srv clamped", View::Shader(1, Some(srv(R32_TYPELESS, 1000, 64, 0, FLAG_RAW))), Some((BASE, 4096))),
        ("srv past", View::Shader(1, Some(srv(R32_TYPELESS, 1024, 4, 0, FLAG_RAW))), Some((BASE, 4096))),
        ("srv typed", View::Shader(1, Some(srv(R32_UINT, 0, 64, 0, 0))), Some((BASE, 4096))),
        ("srv texture", View::Shader(1, None), None),
        ("srv unreadable", View::Shader(1, Some([0, 4, 0, 0, 0, 0, 0, 0, 0, 0])), Some((BASE, 4096))),
        ("uav raw", View::Unordered(1, 0, Some(uav(R32_TYPELESS, 8, 32, 0, FLAG_RAW))), Some((BASE, 4096))),
        ("uav counter", View::Unordered(1, 2, Some(uav(R32_TYPELESS, 8, 32, 0, FLAG_RAW))), Some((BASE, 4096))),
        ("placed srv", placed(false, srv(R32_TYPELESS, 2, 16, 0, FLAG_RAW), BASE), None),
        ("placed uav", placed(true, uav(0, 1, 16, 16, 0), BASE), None),
        ("placed texture", { let mut v = placed(false, srv(R32_TYPELESS, 0, 16, 0, FLAG_RAW), BASE);
            if let View::Placed(_, _, d) = &mut v { d[1] = 4; } v }, None),
        ("sampler", View::Sampler([0; 13]), None),
    ]
}

/// A description is the canonical request (`metal_heap::entry_named` binds
/// exactly `buffer_request`'s range): the same bytes and the same refusals,
/// with and without `VICTORY_RAW_VIEW_CLAMP`.
#[test]
fn a_description_is_the_full_writers_request() {
    use crate::backend::metal_views::{Clamp, NoRange, Request, buffer_request};
    for clamp in [false, true] {
        for (name, view, named) in views() {
            let table = (0x1234, 7);
            let described = project(&view, named, None, table, clamp);
            let (request, clamped) = buffer_request(&view, named, clamp);
            match described {
                Ok(recipe) => {
                    assert_eq!(request, Ok(Request::Range { va: recipe.va, bytes: recipe.bytes }), "{name}");
                    assert_eq!(recipe.cut, clamped == Clamp::Cut, "{name}");
                    assert_eq!(recipe.table, table);
                    assert_eq!(recipe.uav, matches!(view, View::Unordered(..) | View::Placed(true, ..)), "{name}");
                    assert!(recipe.va.checked_add(recipe.bytes).is_some(), "{name}");
                }
                Err(Refusal::Null) => assert_eq!(request, Ok(Request::Null), "{name}"),
                Err(Refusal::Typed) => assert!(matches!(request, Err(NoRange::Typed { .. })), "{name}"),
                Err(Refusal::Texture) => assert!(request == Err(NoRange::NotYet)
                    || matches!(view, View::Placed(_, _, d) if d[1] != 1), "{name}"),
                Err(Refusal::Counter) => assert!(matches!(view, View::Unordered(_, c, _) if c != 0), "{name}"),
                Err(Refusal::Unreadable) => assert!(request == Err(NoRange::Unreadable)
                    || matches!(request, Ok(Request::Range { va, bytes }) if va.checked_add(bytes).is_none()), "{name}"),
            }
        }
    }
}

#[test]
fn descriptions_refuse_what_the_specialized_path_cannot_carry() {
    let by_name: HashMap<_, _> = views().into_iter()
        .map(|(name, view, named)| (name, project(&view, named, None, (0, 0), true))).collect();
    assert_eq!(by_name["srv typed"], Err(Refusal::Typed));
    assert_eq!(by_name["srv texture"], Err(Refusal::Texture));
    assert_eq!(by_name["placed texture"], Err(Refusal::Texture));
    assert_eq!(by_name["sampler"], Err(Refusal::Texture));
    assert_eq!(by_name["uav counter"], Err(Refusal::Counter));
    assert_eq!(by_name["constant empty"], Err(Refusal::Null));
    assert_eq!(by_name["constant wraps"], Err(Refusal::Unreadable));
    assert_eq!(by_name["srv unreadable"], Err(Refusal::Unreadable));
    // A sampled alias (texture memory behind a buffer-looking view).
    assert_eq!(project(&View::Constant(0x1000, 256), None, Some(0xA000_0000), (0, 0), true), Err(Refusal::Texture));
    // Partial, misaligned, clamped.
    let misaligned = by_name["constant misaligned"].unwrap();
    assert_eq!((misaligned.va & 0xF, misaligned.bytes), (4, 252));
    let odd = by_name["srv structured odd"].unwrap();
    assert_eq!((odd.va, odd.bytes), (0x7_0000_1000 + 36, 120));
    let raw = by_name["srv raw"].unwrap();
    assert_eq!((raw.va, raw.bytes, raw.cut), (0x7_0000_1000 + 64, 256, false));
    let cut = by_name["srv clamped"].unwrap();
    assert!(cut.cut);
    assert_eq!((cut.va, cut.bytes), (0x7_0000_1000 + 4000, 96));
    assert_eq!(by_name["srv past"], Err(Refusal::Null));
    // Unclamped, the same views read past their buffer.
    let (view, named) = views().into_iter().find(|v| v.0 == "srv clamped").map(|v| (v.1, v.2)).unwrap();
    let whole = project(&view, named, None, (0, 0), false).unwrap();
    assert_eq!((whole.bytes, whole.cut), (256, false));
    let placed = by_name["placed uav"].unwrap();
    assert_eq!((placed.va, placed.bytes, placed.uav), (0x7_0000_1000 + 16, 256, true));
}

/// Fast recipes retain exactly the typed range/format that entry_named
/// hands to typed_entry, including offsets and the resource clamp.
#[test]
fn typed_recipes_match_the_canonical_request() {
    let base = 0x7_0000_1000;
    let mut cases = views();
    cases.extend([
        ("typed cut", View::Shader(1, Some(srv(R32_UINT, 1000, 64, 0, 0))), Some((base, 4096))),
        ("typed past", View::Shader(1, Some(srv(R32_UINT, 1024, 16, 0, 0))), Some((base, 4096))),
        ("typed wrap", View::Shader(1, Some(srv(R32_UINT, 0, 16, 0, 0))), Some((u64::MAX - 16, 4096))),
        ("typed uav", View::Unordered(1, 0, Some(uav(R32_UINT, 3, 16, 0, 0))), Some((base, 4096))),
        ("typed placed", placed(false, srv(R32_UINT, 3, 16, 0, 0), base), None),
    ]);
    for clamp in [false, true] {
        for (name, view, named) in &cases {
            let table = (base, 4);
            let ordinary = project(view, *named, None, table, clamp);
            let fast = project_for(view, *named, None, table, clamp, true);
            let (request, clamped) = buffer_request(view, *named, clamp);
            match request {
                Err(NoRange::Typed { va, bytes, format }) if ordinary == Err(Refusal::Typed)
                    && bytes > 0 && va.checked_add(bytes).is_some() => {
                    let typed = fast.unwrap();
                    assert_eq!((typed.va, typed.bytes, typed.format), (va, bytes, Some(format)), "{name}");
                    assert_eq!((typed.table, typed.cut), (table, clamped == Clamp::Cut), "{name}");
                }
                _ => assert_eq!(fast, ordinary, "{name}"),
            }
        }
    }
    let typed = View::Shader(1, Some(srv(R32_UINT, 0, 16, 0, 0)));
    assert_eq!(project_for(&typed, Some((base, 4096)), Some(base), (base, 4), true, true), Err(Refusal::Texture));
    let counter = View::Unordered(1, 2, Some(uav(R32_UINT, 0, 16, 0, 0)));
    assert_eq!(project_for(&counter, Some((base, 4096)), None, (base, 4), true, true), Err(Refusal::Counter));
}

#[test]
fn typed_preparation_keeps_exact_source_and_transition() {
    let source = (7, 3, 0x40);
    let view = View::Shader(1, Some(srv(R32_UINT, 3, 16, 0, 0)));
    let recipe = project_for(&view, Some((0x1000, 4096)), None, (0x1000, 4), true, true).unwrap();
    let mut builder = Builder::default();
    assert!(builder.add(source, K1, Ok(recipe)));
    let batch = builder.finish();
    assert_eq!(batch.lookup(source, K1), Found::Recipe(recipe));
    assert_eq!(batch.lookup(source, K2), Found::KeyChanged);
    assert_eq!(batch.lookup((7, 3, 0x80), K1), Found::Absent);
    assert_eq!(batch.lookup((8, 3, 0x40), K1), Found::Absent);
    // The typed map gives the canonical entry for the bound GPU offset,
    // byte count and format. Absolute apply must preserve all its words
    // and the same reverse indices across ordinary/typed/null transitions.
    let write = Write { key: K1, entry: [GPU + 12, 99, 0x0400_0040], guest_range: recipe.guest_range(), tables: None };
    for lean in [false, true] {
        both_by(check_absolute, lean, |_| {}, 3, write).expect("null to typed");
        both_by(check_absolute, lean, ordinary(3, K2, 0x2000, 256, GPU + 0x1000), 3, write).expect("plain to typed");
        both_by(check_absolute, lean, |s| s.full(3, &Input::of(&write)), 3, write).expect("same typed");
        // With legacy admission the resolved typed entry takes the full writer.
        assert_eq!(both_by(check, lean, |_| {}, 3, write), Err(Skip::NotPlain));
    }
}

/// Both writers publish the pre-bind range generation, including a typed
/// recipe. Rewrites and remaps reject either publication identically.
#[test]
fn typed_prepared_stamps_keep_the_canonical_window_generation() {
    use crate::descriptor::{SlotMemory, SlotScope, SlotStamp};
    let va = 0x7_7300_0000;
    let len = 64 << 10;
    #[cfg(windows)]
    let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
    let key = [7, 1 << 30 | 5];
    let rewritten = [8, 1 << 30 | 5];
    let scope = SlotScope::Range(va, len, SlotMemory::for_range(va, len));
    let (ordinary, prepared) = (SlotStamp::default(), SlotStamp::default());
    for stamp in [&ordinary, &prepared] {
        stamp.publish_scoped(key, 1, Some(SlotMemory::now()), scope);
        assert!(stamp.holds_scoped(key, || 1));
        assert!(!stamp.holds_scoped(rewritten, || 1));
        assert_eq!(stamp.scope_kind(), 1);
    }
    crate::backend::title_memory::provenance_changed(va as usize, len as usize);
    for stamp in [&ordinary, &prepared] {
        assert!(!stamp.holds_scoped(key, || 1));
        // A publication after the remap with the captured generation is
        // stale too. Neither path is allowed to recapture the generation.
        stamp.publish_scoped(key, 2, Some(SlotMemory::now()), scope);
        assert!(!stamp.holds_scoped(key, || 2));
    }
}

// --- Batches: exact source and key ---------------------------------------

#[test]
fn a_batch_answers_only_its_exact_source_and_key() {
    let mut builder = Builder::default();
    let a = recipe(0x1000, 256);
    let b = recipe(0x1100, 256);
    // Two handles (offsets) for one destination slot: both kept apart.
    assert!(builder.add((7, 3, 0x40), K1, Ok(a)));
    assert!(builder.add((7, 3, 0x80), K3, Ok(b)));
    assert!(builder.add((7, 4, 0x40), K1, Err(Refusal::Typed)));
    let batch = builder.finish();
    assert_eq!(batch.lookup((7, 3, 0x40), K1), Found::Recipe(a));
    assert_eq!(batch.lookup((7, 3, 0x80), K3), Found::Recipe(b));
    // The same handle now holds another record: rewritten, or freed and reused.
    assert_eq!(batch.lookup((7, 3, 0x40), K2), Found::KeyChanged);
    // Another heap, slot or handle: nothing, whatever the key.
    assert_eq!(batch.lookup((8, 3, 0x40), K1), Found::Absent);
    assert_eq!(batch.lookup((7, 5, 0x40), K1), Found::Absent);
    assert_eq!(batch.lookup((7, 3, 0xC0), K1), Found::Absent);
    assert_eq!(batch.lookup((7, 4, 0x40), K1), Found::Refused(Refusal::Typed));
    assert!(!batch.partial());
}

/// Mutant: a batch keyed by destination alone hands the later offset's
/// range to the earlier draw's handle. The exact index refuses it.
#[test]
fn destination_only_matching_is_rejected() {
    let earlier = ((7usize, 3u32, 0x40u64), K1, recipe(0x1000, 256));
    let later = ((7usize, 3u32, 0x80u64), K3, recipe(0x5000, 256));
    let mut by_destination: HashMap<(usize, u32), Recipe> = HashMap::new();
    let mut builder = Builder::default();
    for (source, key, r) in [earlier, later] {
        by_destination.insert((source.0, source.1), r);
        builder.add(source, key, Ok(r));
    }
    let batch = builder.finish();
    // The earlier segment's miss: its own handle and key.
    let wrong = by_destination[&(7, 3)];
    assert_ne!(wrong, earlier.2, "the mutant picks the other offset");
    assert_eq!(batch.lookup(earlier.0, earlier.1), Found::Recipe(earlier.2));
    // The exact index never answers a key for another handle.
    assert_eq!(batch.lookup(earlier.0, later.1), Found::KeyChanged);
}

#[test]
fn a_full_batch_is_partial_and_publishes_once() {
    let mut builder = Builder::default();
    for i in 0..MAX_ENTRIES as u32 {
        assert!(builder.add((1, i, u64::from(i)), K1, Ok(recipe(0x1000, 16))));
    }
    // A repeated source still updates; a new one is refused.
    assert!(builder.add((1, 0, 0), K2, Ok(recipe(0x2000, 16))));
    assert!(!builder.add((1, u32::MAX, 1), K1, Ok(recipe(0x1000, 16))));
    let cell: Cell = Arc::new(OnceLock::new());
    builder.publish(&cell);
    let batch = cell.get().expect("published");
    assert!(batch.partial());
    assert_eq!(batch.len(), MAX_ENTRIES);
    assert_eq!(batch.lookup((1, 0, 0), K2), Found::Recipe(recipe(0x2000, 16)));
    // A second publication into the cell is dropped.
    let mut again = Builder::default();
    again.add((1, 0, 0), K3, Ok(recipe(0x3000, 16)));
    again.publish(&cell);
    assert_eq!(cell.get().unwrap().lookup((1, 0, 0), K2), Found::Recipe(recipe(0x2000, 16)));
}

/// A job that described nothing (late, or no rest) publishes nothing: the
/// boundary counts the list late instead of looking up an empty map.
#[test]
fn an_empty_batch_is_not_published() {
    let builder = Builder::default();
    assert!(builder.is_empty());
    let cell: Cell = Arc::new(OnceLock::new());
    // The helper's gate (`refresh_ahead_pool`).
    if !builder.is_empty() { builder.publish(&cell); }
    assert!(cell.get().is_none());
    let late = total(Count::Late);
    assert!(ready(Some(&cell)).is_none());
    assert!(total(Count::Late) > late);
    let mut builder = Builder::default();
    assert!(builder.add((1, 0, 0), K1, Ok(recipe(0x1000, 16))));
    assert!(!builder.is_empty());
    if !builder.is_empty() { builder.publish(&cell); }
    assert_eq!(cell.get().expect("published").lookup((1, 0, 0), K1), Found::Recipe(recipe(0x1000, 16)));
}

/// A stalled or dropped helper leaves the cell empty: the boundary does not
/// wait and every miss takes the full writer.
#[test]
fn an_unpublished_batch_is_late_and_never_waited_for() {
    let cell: Cell = Arc::new(OnceLock::new());
    let late = total(Count::Late);
    let started = std::time::Instant::now();
    assert!(ready(Some(&cell)).is_none());
    assert!(started.elapsed() < std::time::Duration::from_millis(50));
    assert!(total(Count::Late) > late);
    assert!(ready(None).is_none(), "a synchronous submission has no batch");
}

// --- The specialized transition against the full writer -------------------

#[test]
fn a_changed_address_with_equal_size_takes_the_specialized_write() {
    for lean in [false, true] {
        let next = recipe(0x1100, 0x100);
        for gpu in [GPU + 0x2000, GPU + 0x100] {
            let plan = both(lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, write_of(K1, &next, gpu)).expect("eligible");
            assert!(plan.changed);
            assert_eq!(plan.gpu_range, (gpu, gpu + 1));
            // A new key with it.
            let plan = both(lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, write_of(K2, &next, gpu)).expect("eligible");
            assert_eq!(plan.key, K2);
        }
        // A new size at the same address changes only the metadata word.
        let resized = recipe(0x1000, 0x80);
        assert!(both(lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, write_of(K1, &resized, GPU)).expect("eligible").changed);
    }
}

#[test]
fn the_same_entry_with_a_new_key_is_left_to_the_full_writer() {
    for lean in [false, true] {
        let same = recipe(0x1000, 0x100);
        for key in [K1, K2] {
            let plan = both(lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, write_of(key, &same, GPU)).expect("admitted");
            assert!(!plan.changed, "the same-entry logic runs in the full writer");
        }
    }
}

#[test]
fn every_other_old_state_takes_the_full_writer() {
    let next = write_of(K2, &recipe(0x1100, 0x100), GPU + 0x2000);
    let first = Input::buffer(K1, GPU, 0x100, Some((0x1000, 0x1100)));
    for lean in [false, true] {
        let cases: Vec<(&str, Box<dyn Fn(&mut State)>, Skip)> = vec![
            ("null slot", Box::new(|_: &mut State| {}), Skip::NotPlain),
            ("texture", Box::new(|s: &mut State| s.full(3, &Input::texture(K1, 77, None))), Skip::NotPlain),
            ("texture with alias", Box::new(|s: &mut State| s.full(3, &Input::texture(K1, 77, Some(0xA000_1000)))), Skip::NotPlain),
            ("depth view", Box::new(|s: &mut State| s.full(3, &Input { depth: true, ..Input::texture(K1, 78, None) })), Skip::NotPlain),
            ("typed buffer", Box::new(|s: &mut State| s.full(3, &Input { entry: [GPU, 99, 256], ..first })), Skip::NotPlain),
            ("pool slot", Box::new(|s: &mut State| s.pool_write(3, K1, (0x1000, 0x1100), GPU)), Skip::OldState),
            ("guest range missing", Box::new(|s: &mut State| s.full(3, &Input { guest_range: None, ..first })), Skip::OldState),
            ("gpu index missing", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, None); }), Skip::OldState),
            ("gpu index elsewhere", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, Some(((GPU + 8, GPU + 9), K1))); }), Skip::OldState),
            ("indices disagree on key", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, Some(((GPU, GPU + 1), K3))); }), Skip::OldState),
            ("evicted retry", Box::new(move |s: &mut State| { s.full(3, &first); s.evicted_slots.retry(3, K1, false); }), Skip::OldState),
            ("texture retry", Box::new(move |s: &mut State| {
                s.full(3, &first);
                s.texture_retries.queue(3, K1, RetryClock { frame: 1, generation: 1, breaker: false });
            }), Skip::OldState),
            ("provisional", Box::new(move |s: &mut State| { s.full(3, &first); s.provisional.update(3, Some((K1, 4))); }), Skip::OldState),
            ("provisional token", Box::new(move |s: &mut State| { s.full(3, &first); s.provisional_tokens.insert(3, 1); }), Skip::OldState),
            ("sampled alias", Box::new(move |s: &mut State| { s.full(3, &first); s.aliases.record(3, Some(K1), Some(0xA000_2000)); }), Skip::OldState),
            ("texture record", Box::new(move |s: &mut State| { s.full(3, &first); s.texture_keys.rewrite(3, Some(K1), false, true); }), Skip::OldState),
            ("writeback view", Box::new(move |s: &mut State| { s.full(3, &first); s.writeback_views.insert(3); }), Skip::OldState),
            ("evicted wrapper", Box::new(move |s: &mut State| { s.full(3, &first); s.evict(3); }), Skip::NotPlain),
        ];
        for (name, prepare, skip) in cases {
            assert_eq!(both(lean, prepare, 3, next), Err(skip), "{name}");
        }
        // The new entry is not a plain buffer either.
        let null = Write { entry: NULL, ..next };
        assert_eq!(both(lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, null), Err(Skip::NotPlain));
    }
}

/// P0: every refusal is counted under its first reason, and a slot the
/// check admits has none of them.
#[test]
fn dirty_old_is_split_by_its_first_reason() {
    let next = write_of(K2, &recipe(0x1100, 0x100), GPU + 0x2000);
    let first = Input::buffer(K1, GPU, 0x100, Some((0x1000, 0x1100)));
    for lean in [false, true] {
        let cases: Vec<(&str, Box<dyn Fn(&mut State)>, Count)> = vec![
            ("null slot", Box::new(|_: &mut State| {}), Count::DirtyNullOld),
            ("texture", Box::new(|s: &mut State| s.full(3, &Input::texture(K1, 77, None))), Count::DirtyTextureOld),
            ("typed buffer", Box::new(move |s: &mut State| s.full(3, &Input { entry: [GPU, 99, 256], ..first })), Count::DirtyTypedOld),
            ("pool slot", Box::new(|s: &mut State| s.pool_write(3, K1, (0x1000, 0x1100), GPU)), Count::DirtyPoolRange),
            ("guest range missing", Box::new(move |s: &mut State| s.full(3, &Input { guest_range: None, ..first })), Count::DirtyMembership),
            ("gpu index elsewhere", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, Some(((GPU + 8, GPU + 9), K1))); }),
                Count::DirtyMembership),
            ("evicted retry", Box::new(move |s: &mut State| { s.full(3, &first); s.evicted_slots.retry(3, K1, false); }), Count::DirtyRealState),
            ("sampled alias", Box::new(move |s: &mut State| { s.full(3, &first); s.aliases.record(3, Some(K1), Some(0xA000_2000)); }),
                Count::DirtyRealState),
            ("evicted wrapper", Box::new(move |s: &mut State| { s.full(3, &first); s.evict(3); }), Count::DirtyRealState),
        ];
        for (name, prepare, reason) in cases {
            let mut s = State::new(8, lean);
            prepare(&mut s);
            let before = s.snapshot(3);
            assert!(check(&before, &next).is_err(), "{name}");
            assert_eq!(dirty_reason(&before, &next), reason, "{name}");
        }
        // A clean ordinary write whose slot the pure pass once marked.
        let mut s = State::new(8, lean);
        s.full(3, &first);
        let mut before = s.snapshot(3);
        assert!(check(&before, &next).is_ok());
        before.pool_marked = true;
        assert_eq!(check(&before, &next), Err(Skip::OldState));
        assert_eq!(dirty_reason(&before, &next), Count::DirtyMarkedOnly);
    }
}

/// Duplicate ranges across slots, twin-like neighbours and remap queries:
/// moving one slot leaves every other slot's reverse membership in place.
#[test]
fn reverse_indices_follow_the_moved_slot_only() {
    for lean in [false, true] {
        let shared = |s: &mut State| {
            for index in [1, 2, 3] {
                ordinary(index, [index, 1], 0x1000, 0x100, GPU)(s);
            }
        };
        both(lean, shared, 2, write_of([2, 2], &recipe(0x2000, 0x100), GPU + 0x1000)).expect("eligible");
        let mut fast = State::new(8, lean);
        shared(&mut fast);
        fast.prepared(2, &write_of([2, 2], &recipe(0x2000, 0x100), GPU + 0x1000)).unwrap();
        let mut moved = fast.guest_slots.overlapping(0x1000, 0x1100);
        moved.sort_unstable();
        assert_eq!(moved, [1, 3]);
        assert_eq!(fast.guest_slots.overlapping(0x2000, 0x2100), [2]);
        assert_eq!(fast.gpu_slots.overlapping(GPU, GPU + 1).len(), 2);
        assert_eq!(fast.gpu_slots.overlapping(GPU + 0x1000, GPU + 0x1001), [2]);
        assert_eq!(fast.guest_slots.affected(&[(0x2000, 0x2001)]), [(2, [2, 2])]);
    }
}

/// Mixed sequences over a few slots: ordinary writes, prepared writes,
/// pool writes, textures, evictions. The heap using the specialized write
/// and the full-writer heap stay equal after every step.
#[test]
fn random_sequences_match_the_full_writer() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for lean in [false, true] {
        let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
        let mut changed = 0;
        for step in 0..30_000 {
            let index = next(8) as u32;
            let key = [index, next(4) as u32];
            let va = 0x1000 * (1 + next(3)) + 0x40 * next(3);
            let bytes = [0x40, 0x100, 0x1000][next(3) as usize];
            let gpu = GPU + 0x1000 * next(4) + 0x40 * next(2);
            match next(12) {
                0 => {
                    fast.pool_write(index, key, (va, va + bytes), gpu);
                    full.pool_write(index, key, (va, va + bytes), gpu);
                }
                1 => {
                    let input = Input::texture(key, 77 + next(2), [None, Some(0xA000_1000)][next(2) as usize]);
                    fast.full(index, &input);
                    full.full(index, &input);
                }
                2 => {
                    fast.evict(index);
                    full.evict(index);
                }
                3 => {
                    // A missed or contended resolution: retry state.
                    let mut input = Input::buffer(key, 0, 0, Some((va, va + bytes)));
                    input.entry = NULL;
                    input.missing = true;
                    input.miss = GuestMiss { contended: next(2) == 0, denied: false, awaits_remap: next(2) == 0 };
                    fast.full(index, &input);
                    full.full(index, &input);
                }
                _ => {
                    let write = write_of(key, &recipe(va, bytes), gpu);
                    if fast.prepared(index, &write).is_ok_and(|plan| plan.changed) { changed += 1; }
                    full.full(index, &Input::of(&write));
                }
            }
            assert_eq!(fast.all(), full.all(), "lean={lean} step={step}");
        }
        assert!(changed > 1000, "lean={lean} changed={changed}");
    }
}

/// Mutants of the specialized write: a forgotten reverse-index update or
/// a dropped guard each leave state the full writer does not.
#[test]
fn mutants_of_the_specialized_write_are_caught() {
    let first = ordinary(3, K1, 0x1000, 0x100, GPU);
    let write = write_of(K2, &recipe(0x2000, 0x100), GPU + 0x1000);
    type Mutant = fn(&mut State, u32, &Plan);
    let mutants: [(&str, Mutant); 3] = [
        ("no gpu index update", |s, i, plan| {
            s.guest_slots.update(i, Some((plan.guest_range, plan.key)));
            s.entries[i as usize] = plan.entry;
        }),
        ("no guest index update", |s, i, plan| {
            s.gpu_slots.update(i, Some((plan.gpu_range, plan.key)));
            s.entries[i as usize] = plan.entry;
        }),
        ("old key kept", |s, i, plan| {
            let old = s.guest_slots.key(i).unwrap();
            s.guest_slots.update(i, Some((plan.guest_range, old)));
            s.gpu_slots.update(i, Some((plan.gpu_range, old)));
            s.entries[i as usize] = plan.entry;
        }),
    ];
    for lean in [false, true] {
        for (name, mutant) in mutants {
            let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
            first(&mut fast);
            first(&mut full);
            let plan = check(&fast.snapshot(3), &write).unwrap();
            mutant(&mut fast, 3, &plan);
            full.full(3, &Input::of(&write));
            assert_ne!(fast.all(), full.all(), "{name} must differ");
            assert_ne!(predict(&{ let mut s = State::new(8, lean); first(&mut s); s.snapshot(3) }, &plan), fast.snapshot(3), "{name}");
        }
        // A check without the retry guard: the full writer clears the
        // retry, the unguarded specialized write keeps it.
        let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
        for s in [&mut fast, &mut full] {
            first(s);
            s.evicted_slots.retry(3, K1, false);
        }
        let mut unguarded = fast.snapshot(3);
        unguarded.evicted = None;
        let plan = check(&unguarded, &write).expect("the mutant admits it");
        apply(&mut fast.tables(), 3, &plan);
        fast.entries[3] = plan.entry;
        full.full(3, &Input::of(&write));
        assert_ne!(fast.all(), full.all());
        assert_eq!(check(&full.snapshot(3), &write).map(|p| p.changed), Ok(false), "afterwards clean");
    }
}

#[test]
fn view_tables_are_predicted_with_their_words() {
    let mut s = State::new(8, true);
    ordinary(3, K1, 0x1000, 0x100, GPU)(&mut s);
    let before = s.snapshot(3);
    let write = Write { tables: Some((0x2000, 16, 0)), ..write_of(K2, &recipe(0x2000, 0x100), GPU + 0x1000) };
    let plan = check(&before, &write).unwrap();
    let expected = predict(&before, &plan);
    assert_eq!((expected.table_address, expected.table_stride, expected.table_min_lod_word), (0x2000, 16, 0));
    assert_eq!(expected.diff_fields(&before), ["entry", "table_address", "table_stride", "guest_range", "guest_key", "gpu_range", "gpu_key"]);
}

#[test]
fn shadow_classifies_window_outcomes() {
    assert_eq!(seen_miss(Seen::Fast { clean: true }), None);
    assert_eq!(seen_miss(Seen::Fast { clean: false }), Some(Count::Unstable));
    assert_eq!(seen_miss(Seen::Slow), Some(Count::Nonresident));
    assert_eq!(seen_miss(Seen::Hole), Some(Count::Nonresident));
    assert_eq!(seen_miss(Seen::None), Some(Count::Unstable));
    let mut s = State::new(8, true);
    ordinary(3, K1, 0x1000, 0x100, GPU)(&mut s);
    let before = s.snapshot(3);
    let write = write_of(K2, &recipe(0x2000, 0x100), GPU + 0x1000);
    let plan = check(&before, &write).unwrap();
    s.full(3, &Input::of(&write));
    let mismatches = total(Count::Mismatch);
    assert!(compare(7, 3, &predict(&before, &plan), &s.snapshot(3), true));
    assert!(!compare(7, 3, &predict(&before, &plan), &s.snapshot(3), false), "a scope outside the window");
    assert!(!compare(7, 3, &before, &s.snapshot(3), true));
    assert_eq!(total(Count::Mismatch) - mismatches, 2);
}

// --- Interleavings of helper, title and submit ----------------------------

/// The events between a list's queueing and its boundary, in every order:
/// the helper captures the slot's key (under the order lock, before the
/// title can run past the list), describes it off-lock and publishes; the
/// title rewrites the slot (new key), or frees and reuses its record (same
/// index, new generation); a remap moves the backing (bumps its window's
/// generation). At the boundary the submit thread reads the live key and
/// looks the miss up. Whatever the order, a used description is the one
/// for the live key (its range equals a fresh description), and a remap
/// never reaches a description (it holds no GPU address; the bind reads
/// the window at the boundary).
#[test]
fn every_interleaving_uses_only_a_description_of_the_live_record() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Event { Describe, Publish, Rewrite, Reuse, Remap }
    use Event::*;
    fn permutations(events: &[Event]) -> Vec<Vec<Event>> {
        if events.len() <= 1 { return vec![events.to_vec()]; }
        let mut out = Vec::new();
        for i in 0..events.len() {
            let mut rest = events.to_vec();
            let first = rest.remove(i);
            for mut tail in permutations(&rest) {
                tail.insert(0, first);
                out.push(tail);
            }
        }
        out
    }
    let source = (7usize, 3u32, 0x40u64);
    for title in [None, Some(Rewrite), Some(Reuse)] {
        for remap in [false, true] {
            for stalled in [false, true] {
                let mut events = vec![Describe];
                if !stalled { events.push(Publish); }
                events.extend(title);
                if remap { events.push(Remap); }
                for order in permutations(&events) {
                    // Publish only after describe.
                    let at = |event: Event| order.iter().position(|&e| e == event);
                    if let (Some(publish), Some(describe)) = (at(Publish), at(Describe)) && publish < describe { continue; }
                    let mut views: HashMap<[u32; 2], View> = HashMap::from([(K1, View::Constant(0x1000, 256))]);
                    let mut live = K1;
                    let captured = K1; // read under the order lock, before the title runs on
                    let cell: Cell = Arc::new(OnceLock::new());
                    let mut builder = Some(Builder::default());
                    for event in &order {
                        match event {
                            Describe => {
                                let described = views.get(&captured).map_or(Err(Refusal::Null), |v| project(v, None, None, (0, 0), true));
                                builder.as_mut().unwrap().add(source, captured, described);
                            }
                            Publish => builder.take().unwrap().publish(&cell),
                            Rewrite => {
                                live = K2;
                                views.insert(K2, View::Constant(0x2000, 128));
                            }
                            Reuse => {
                                views.remove(&K1);
                                live = [K1[0], K1[1] + 1];
                                views.insert(live, View::Constant(0x3000, 64));
                            }
                            // The window's generation moves; the bind reads it at the boundary.
                            Remap => {}
                        }
                    }
                    let used = match cell.get().map(|batch| batch.lookup(source, live)) {
                        Some(Found::Recipe(recipe)) => Some(recipe),
                        _ => None,
                    };
                    if let Some(recipe) = used {
                        assert_eq!(live, captured, "{order:?}");
                        assert_eq!(Ok(recipe), project(&views[&live], None, None, (0, 0), true), "{order:?}");
                    }
                    if stalled { assert!(used.is_none(), "{order:?}"); }
                    if title.is_some() { assert!(used.is_none(), "a rewritten slot is never described: {order:?}"); }
                }
            }
        }
    }
}

/// Mutant: publishing a buffer stamp with the generation read after the
/// bind certifies a binding made against the backing a remap replaced.
/// The writer keeps the generation read before resolution.
#[test]
fn publication_with_a_post_remap_generation_is_rejected() {
    use crate::descriptor::{SlotMemory, SlotStamp};
    let key = [7, 1 << 30 | 5]; // an inline record: always live
    let resolved_against = SlotMemory { title: 40, wrappers: 9 };
    let after_remap = SlotMemory { title: 40, wrappers: 10 };
    let stamp = SlotStamp::default();
    stamp.publish(key, 1, Some(resolved_against));
    assert!(!stamp.holds(key, 1, || after_remap), "the boundary resolves it again");
    let mutant = SlotStamp::default();
    mutant.publish(key, 1, Some(after_remap));
    assert!(mutant.holds(key, 1, || after_remap), "the mutant keeps a stale binding");
}

// --- B-apply: the absolute admission (VICTORY_METAL_PREPARE_ORDINARY_V2) ---

#[test]
fn v2_parses_from_the_switch() {
    let both = V2 { apply: true, thread: true };
    for value in [None, Some("1"), Some("on"), Some(" 1 ")] {
        assert_eq!(parse_v2(value), Some(both), "{value:?}");
    }
    for value in ["0", "off"] {
        assert_eq!(parse_v2(Some(value)), Some(V2 { apply: false, thread: false }), "{value:?}");
    }
    assert_eq!(parse_v2(Some("apply")), Some(V2 { apply: true, thread: false }));
    assert_eq!(parse_v2(Some("thread")), Some(V2 { apply: false, thread: true }));
    for value in ["2", "Apply", "shadow", ""] {
        assert_eq!(parse_v2(Some(value)), None, "{value:?}");
    }
}

/// Old states the guard-based check refused that the absolute write
/// covers: pool-written slots under every index, a sticky mark alone,
/// null, typed, broken memberships. The absolute specialized write leaves
/// exactly the full writer's state, every reverse query and the mark included.
#[test]
fn the_absolute_apply_admits_null_typed_pool_and_marked_old_states() {
    let next = write_of(K2, &recipe(0x1100, 0x100), GPU + 0x2000);
    let first = Input::buffer(K1, GPU, 0x100, Some((0x1000, 0x1100)));
    for lean in [false, true] {
        let cases: Vec<(&str, Box<dyn Fn(&mut State)>)> = vec![
            ("null slot", Box::new(|_: &mut State| {})),
            ("typed buffer", Box::new(move |s: &mut State| s.full(3, &Input { entry: [GPU, 99, 256], ..first }))),
            ("pool slot, full index", Box::new(|s: &mut State| s.pool_write_as(PoolIndex::Full, 3, K1, (0x1000, 0x1100), GPU))),
            ("pool slot, index off", Box::new(|s: &mut State| s.pool_write_as(PoolIndex::Off, 3, K1, (0x1000, 0x1100), GPU))),
            ("pool slot, shadow index", Box::new(|s: &mut State| s.pool_write_as(PoolIndex::Shadow, 3, K1, (0x1000, 0x1100), GPU))),
            ("marked only", Box::new(move |s: &mut State| { s.full(3, &first); s.pool_marked.insert(3); })),
            ("pool then ordinary, still marked", Box::new(move |s: &mut State| {
                s.pool_write_as(PoolIndex::Full, 3, K1, (0x1000, 0x1100), GPU);
                s.full(3, &first);
            })),
            ("guest range missing", Box::new(move |s: &mut State| s.full(3, &Input { guest_range: None, ..first }))),
            ("gpu index missing", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, None); })),
            ("gpu index elsewhere", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, Some(((GPU + 8, GPU + 9), K1))); })),
            ("indices disagree on key", Box::new(move |s: &mut State| { s.full(3, &first); s.gpu_slots.update(3, Some(((GPU, GPU + 1), K3))); })),
            ("plain, then typed", Box::new(move |s: &mut State| {
                s.full(3, &first);
                s.full(3, &Input { entry: [GPU + 0x40, 98, 0x40], ..first });
            })),
        ];
        let mut widened = 0;
        let total_cases = cases.len();
        for (name, prepare) in cases {
            let plan = both_by(check_absolute, lean, &prepare, 3, next).unwrap_or_else(|skip| panic!("{name}: {skip:?}"));
            assert!(plan.changed, "{name}");
            // What the guard-based check refused, it refused for a reason
            // the absolute write covers.
            let mut s = State::new(8, lean);
            prepare(&mut s);
            let before = s.snapshot(3);
            let reason = check(&before, &next).map(|_| ()).err().map(|_| dirty_reason(&before, &next));
            assert!(reason.is_none_or(|reason| matches!(reason, Count::DirtyMarkedOnly | Count::DirtyPoolRange
                | Count::DirtyMembership | Count::DirtyNullOld | Count::DirtyTypedOld)), "{name}: {reason:?}");
            widened += usize::from(reason.is_some());
            // The mark is left as it was.
            assert_eq!(predict(&before, &plan).pool_marked, before.pool_marked, "{name}");
        }
        // Only the pool write under index `off` (plain guest/GPU records, no mark) was admitted before.
        assert_eq!(widened, total_cases - 1);
        // A typed new entry over a plain one (a buffer-like write).
        let typed = Write { entry: [GPU + 0x3000, 97, 0x100], ..next };
        both_by(check_absolute, lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, typed).expect("typed new entry");
    }
}

#[test]
fn the_absolute_apply_still_refuses_texture_and_real_state() {
    let next = write_of(K2, &recipe(0x1100, 0x100), GPU + 0x2000);
    let first = Input::buffer(K1, GPU, 0x100, Some((0x1000, 0x1100)));
    for lean in [false, true] {
        let cases: Vec<(&str, Box<dyn Fn(&mut State)>, Skip, Count)> = vec![
            ("texture", Box::new(|s: &mut State| s.full(3, &Input::texture(K1, 77, None))), Skip::NotPlain, Count::DirtyTextureOld),
            ("texture with alias", Box::new(|s: &mut State| s.full(3, &Input::texture(K1, 77, Some(0xA000_1000)))), Skip::NotPlain,
                Count::DirtyTextureOld),
            ("depth view", Box::new(|s: &mut State| s.full(3, &Input { depth: true, ..Input::texture(K1, 78, None) })), Skip::NotPlain,
                Count::DirtyTextureOld),
            ("evicted retry", Box::new(move |s: &mut State| { s.full(3, &first); s.evicted_slots.retry(3, K1, false); }), Skip::OldState,
                Count::DirtyRealState),
            ("texture retry", Box::new(move |s: &mut State| {
                s.full(3, &first);
                s.texture_retries.queue(3, K1, RetryClock { frame: 1, generation: 1, breaker: false });
            }), Skip::OldState, Count::DirtyRealState),
            ("provisional", Box::new(move |s: &mut State| { s.full(3, &first); s.provisional.update(3, Some((K1, 4))); }), Skip::OldState,
                Count::DirtyRealState),
            ("provisional token", Box::new(move |s: &mut State| { s.full(3, &first); s.provisional_tokens.insert(3, 1); }), Skip::OldState,
                Count::DirtyRealState),
            ("sampled alias", Box::new(move |s: &mut State| { s.full(3, &first); s.aliases.record(3, Some(K1), Some(0xA000_2000)); }),
                Skip::OldState, Count::DirtyRealState),
            ("texture record", Box::new(move |s: &mut State| { s.full(3, &first); s.texture_keys.rewrite(3, Some(K1), false, true); }),
                Skip::OldState, Count::DirtyRealState),
            ("writeback view", Box::new(move |s: &mut State| { s.full(3, &first); s.writeback_views.insert(3); }), Skip::OldState,
                Count::DirtyRealState),
            ("evicted wrapper", Box::new(move |s: &mut State| { s.full(3, &first); s.evict(3); }), Skip::OldState, Count::DirtyRealState),
        ];
        for (name, prepare, skip, reason) in cases {
            assert_eq!(both_by(check_absolute, lean, &prepare, 3, next), Err(skip), "{name}");
            let mut s = State::new(8, lean);
            prepare(&mut s);
            assert_eq!(dirty_reason(&s.snapshot(3), &next), reason, "{name}");
        }
        // A null new entry is never specialized.
        let null = Write { entry: NULL, ..next };
        assert_eq!(both_by(check_absolute, lean, ordinary(3, K1, 0x1000, 0x100, GPU), 3, null), Err(Skip::NotPlain));
    }
}

/// The 78a1edca harness, generalized: mixed sequences over a few slots
/// with ordinary, typed, prepared and pool writes (every index shape,
/// with marks), marks dropped by retirement, textures, evictions and
/// retries. For both admissions the heap using the specialized write and
/// the full-writer heap stay equal after every step; an admitted changed
/// write ends as [`predict`] said; and the absolute admission takes
/// exactly the refusals whose first reason it covers.
#[test]
fn random_sequences_match_the_full_writer_under_both_admissions() {
    let admissions: [(&str, Admit, bool); 3] = [("check", check, false), ("absolute", check_absolute, false),
        ("absolute+marks", check_absolute, true)];
    for (name, admit, marks) in admissions {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for lean in [false, true] {
            let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
            let (mut changed, mut widened) = (0, 0);
            for step in 0..30_000 {
                let index = next(8) as u32;
                let key = [index, next(4) as u32];
                let va = 0x1000 * (1 + next(3)) + 0x40 * next(3);
                let bytes = [0x40, 0x100, 0x1000][next(3) as usize];
                let gpu = GPU + 0x1000 * next(4) + 0x40 * next(2);
                match next(16) {
                    0 if marks => {
                        let shape = [PoolIndex::Full, PoolIndex::Off, PoolIndex::Shadow][next(3) as usize];
                        fast.pool_write_as(shape, index, key, (va, va + bytes), gpu);
                        full.pool_write_as(shape, index, key, (va, va + bytes), gpu);
                    }
                    0 => {
                        fast.pool_write(index, key, (va, va + bytes), gpu);
                        full.pool_write(index, key, (va, va + bytes), gpu);
                    }
                    1 => {
                        let input = Input::texture(key, 77 + next(2), [None, Some(0xA000_1000)][next(2) as usize]);
                        fast.full(index, &input);
                        full.full(index, &input);
                    }
                    2 => {
                        fast.evict(index);
                        full.evict(index);
                    }
                    3 => {
                        // A missed or contended resolution: retry state.
                        let mut input = Input::buffer(key, 0, 0, Some((va, va + bytes)));
                        input.entry = NULL;
                        input.missing = true;
                        input.miss = GuestMiss { contended: next(2) == 0, denied: false, awaits_remap: next(2) == 0 };
                        fast.full(index, &input);
                        full.full(index, &input);
                    }
                    4 => {
                        // A typed buffer view of the range.
                        let input = Input { entry: [gpu, 90 + next(3), bytes], ..Input::buffer(key, gpu, bytes, Some((va, va + bytes))) };
                        fast.full(index, &input);
                        full.full(index, &input);
                    }
                    5 if marks => {
                        // A pool section's retirement drops the mark.
                        fast.pool_marked.remove(&index);
                        full.pool_marked.remove(&index);
                    }
                    _ => {
                        let write = write_of(key, &recipe(va, bytes), gpu);
                        let before = fast.snapshot(index);
                        let strict = check(&before, &write);
                        let absolute = check_absolute(&before, &write);
                        if strict.is_err() {
                            let covered = matches!(dirty_reason(&before, &write), Count::DirtyMarkedOnly | Count::DirtyPoolRange
                                | Count::DirtyMembership | Count::DirtyNullOld | Count::DirtyTypedOld);
                            assert_eq!(absolute.is_ok(), covered, "{name} lean={lean} step={step} {before:?}");
                            if covered { widened += 1; }
                        } else {
                            assert_eq!(absolute, strict, "the absolute admission keeps every clean slot");
                        }
                        let verdict = fast.prepared_by(admit, index, &write);
                        full.full(index, &Input::of(&write));
                        if let Ok(plan) = verdict && plan.changed {
                            changed += 1;
                            assert_eq!(predict(&before, &plan), full.snapshot(index), "{name} lean={lean} step={step}");
                        }
                    }
                }
                assert_eq!(fast.all(), full.all(), "{name} lean={lean} step={step}");
            }
            assert!(changed > 1000, "{name} lean={lean} changed={changed}");
            if marks { assert!(widened > 1000, "{name} lean={lean} widened={widened}"); }
        }
    }
}

/// §8.1 mutants of the absolute write: each leaves state the full writer
/// does not, so the differential catches it.
#[test]
fn mutants_of_the_absolute_write_are_caught() {
    let write = write_of(K2, &recipe(0x2000, 0x100), GPU + 0x1000);
    type Prepare = fn(&mut State);
    type Mutant = fn(&mut State, u32, &Plan);
    let pool: Prepare = |s| s.pool_write_as(PoolIndex::Full, 3, K1, (0x1000, 0x1100), GPU);
    let ordinary_k1: Prepare = |s| ordinary(3, K1, 0x1000, 0x100, GPU)(s);
    let honest = |s: &mut State, i: u32, plan: &Plan| {
        apply(&mut s.tables(), i, plan);
        s.entries[i as usize] = plan.entry;
    };
    let mutants: [(&str, Prepare, Mutant); 3] = [
        ("pool range kept", pool, |s, i, plan| {
            s.guest_slots.update(i, Some((plan.guest_range, plan.key)));
            s.gpu_slots.update(i, Some((plan.gpu_range, plan.key)));
            s.entries[i as usize] = plan.entry;
        }),
        ("old key kept in gpu_slots", ordinary_k1, |s, i, plan| {
            let old = s.gpu_slots.key(i).unwrap();
            s.guest_slots.update(i, Some((plan.guest_range, plan.key)));
            s.pool_ranges.set(i, None);
            s.gpu_slots.update(i, Some((plan.gpu_range, old)));
            s.entries[i as usize] = plan.entry;
        }),
        ("pool mark cleared", pool, |s, i, plan| {
            apply(&mut s.tables(), i, plan);
            s.pool_marked.remove(&i);
            s.entries[i as usize] = plan.entry;
        }),
    ];
    for lean in [false, true] {
        for (name, prepare, mutant) in mutants {
            let (mut fast, mut full, mut right) = (State::new(8, lean), State::new(8, lean), State::new(8, lean));
            for s in [&mut fast, &mut full, &mut right] { prepare(s); }
            let plan = check_absolute(&fast.snapshot(3), &write).expect("admitted");
            mutant(&mut fast, 3, &plan);
            honest(&mut right, 3, &plan);
            full.full(3, &Input::of(&write));
            assert_eq!(right.all(), full.all(), "{name}: the honest write matches");
            assert_ne!(fast.all(), full.all(), "{name} must differ");
        }
        // Guards dropped: a texture old entry, a sampled alias. The
        // unguarded write keeps the texture record or the alias the full
        // writer drops.
        let texture: Prepare = |s| s.full(3, &Input::texture(K1, 77, None));
        let alias: Prepare = |s| {
            ordinary(3, K1, 0x1000, 0x100, GPU)(s);
            s.aliases.record(3, Some(K1), Some(0xA000_2000));
        };
        for (name, prepare) in [("texture old admitted", texture), ("alias admitted", alias)] {
            let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
            prepare(&mut fast);
            prepare(&mut full);
            let before = fast.snapshot(3);
            assert!(check_absolute(&before, &write).is_err(), "{name}: refused");
            let plan = plan_of(&before, &write);
            honest(&mut fast, 3, &plan);
            full.full(3, &Input::of(&write));
            assert_ne!(fast.all(), full.all(), "{name} must differ");
        }
    }
}

// --- B-thread: the describe worker ------------------------------------------

type TestRest = Vec<(Source, Result<Recipe, Refusal>)>;

fn describe_test(_: u64, rest: TestRest, builder: &mut Builder) -> bool {
    rest.into_iter().all(|(source, described)| builder.add(source, K1, described))
}

fn never() -> bool { false }

/// Waits up to a second for `done`.
fn eventually(done: impl Fn() -> bool) -> bool {
    let started = std::time::Instant::now();
    while started.elapsed() < Duration::from_secs(1) {
        if done() { return true; }
        std::thread::sleep(Duration::from_millis(1));
    }
    done()
}

#[test]
fn the_worker_publishes_a_list_after_its_last_part() {
    let worker = DescribeWorker::start("test-describe", describe_test as Describe<TestRest>, never).expect("thread");
    let cell: Cell = Arc::new(OnceLock::new());
    let part = |rest: TestRest, last| Part { job: 1, rest, cell: Arc::clone(&cell), last };
    assert!(worker.offer(part(vec![((1, 0, 0), Ok(recipe(0x1000, 16)))], false)));
    assert!(worker.offer(part(vec![((1, 1, 0), Ok(recipe(0x2000, 16))), ((1, 2, 0), Err(Refusal::Typed))], false)));
    assert!(worker.offer(part(Vec::new(), true)));
    assert!(eventually(|| cell.get().is_some()));
    let batch = cell.get().unwrap();
    assert_eq!(batch.len(), 3);
    assert_eq!(batch.lookup((1, 1, 0), K1), Found::Recipe(recipe(0x2000, 16)));
    assert_eq!(batch.lookup((1, 2, 0), K1), Found::Refused(Refusal::Typed));
    drop(worker);
}

/// A last part dropped (full queue): the list is published when the next
/// list's first part comes, or at the idle tick; dropping the worker joins
/// it after it published what it had.
#[test]
fn a_list_without_its_last_part_is_published_at_the_next_list_or_idle() {
    let worker = DescribeWorker::start("test-describe", describe_test as Describe<TestRest>, never).expect("thread");
    let (first, second, third): (Cell, Cell, Cell) = Default::default();
    assert!(worker.offer(Part { job: 1, rest: vec![((1, 0, 0), Ok(recipe(0x1000, 16)))], cell: Arc::clone(&first), last: false }));
    assert!(worker.offer(Part { job: 2, rest: vec![((1, 0, 1), Ok(recipe(0x3000, 16)))], cell: Arc::clone(&second), last: false }));
    assert!(eventually(|| first.get().is_some()), "published when the next list came");
    assert!(eventually(|| second.get().is_some()), "published at the idle tick");
    assert_eq!(second.get().unwrap().lookup((1, 0, 1), K1), Found::Recipe(recipe(0x3000, 16)));
    assert!(worker.offer(Part { job: 3, rest: vec![((2, 0, 0), Ok(recipe(0x5000, 16)))], cell: Arc::clone(&third), last: false }));
    drop(worker);
    assert!(third.get().is_some(), "drop joins after publishing");
}

static GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn describe_gated(job: u64, rest: TestRest, builder: &mut Builder) -> bool {
    drop(GATE.lock().unwrap_or_else(|e| e.into_inner()));
    describe_test(job, rest, builder)
}

/// A stalled worker never blocks the helper: offers past the queue's
/// capacity return at once, dropped and counted.
#[test]
fn a_full_queue_drops_parts_without_waiting() {
    let gate = GATE.lock().unwrap();
    let worker = DescribeWorker::start("test-describe", describe_gated as Describe<TestRest>, never).expect("thread");
    let cell: Cell = Arc::new(OnceLock::new());
    let dropped = total(Count::DescribeDropped);
    let started = std::time::Instant::now();
    let mut refused = 0;
    for i in 0..(PARTS as u32 + 8) {
        let part = Part { job: 1, rest: vec![((1, i, 0), Ok(recipe(0x1000, 16)))], cell: Arc::clone(&cell), last: false };
        if !worker.offer(part) { refused += 1; }
    }
    let elapsed = started.elapsed();
    let newly_dropped = total(Count::DescribeDropped) - dropped;
    // Let the worker go before any assertion: a failing one unwinds into
    // `worker`'s drop, which joins the worker.
    drop(gate);
    assert!(elapsed < Duration::from_millis(500), "offers never wait");
    assert!(refused >= 7, "refused={refused}");
    assert!(newly_dropped >= refused);
    drop(worker);
    let batch = cell.get().expect("what was queued is published");
    assert!(batch.len() >= PARTS && batch.len() < PARTS + 8, "{}", batch.len());
}

static DESCRIBED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn describe_counted(job: u64, rest: TestRest, builder: &mut Builder) -> bool {
    DESCRIBED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    describe_test(job, rest, builder)
}

/// A list the idle tick published early: its later parts are not
/// described (the cell keeps the early batch).
#[test]
fn parts_after_an_early_publication_are_skipped() {
    use std::sync::atomic::Ordering::Relaxed;
    let worker = DescribeWorker::start("test-describe", describe_counted as Describe<TestRest>, never).expect("thread");
    let (first, second): (Cell, Cell) = Default::default();
    assert!(worker.offer(Part { job: 1, rest: vec![((1, 0, 0), Ok(recipe(0x1000, 16)))], cell: Arc::clone(&first), last: false }));
    assert!(eventually(|| first.get().is_some()), "published at the idle tick");
    assert_eq!(DESCRIBED.load(Relaxed), 1);
    assert!(worker.offer(Part { job: 1, rest: vec![((1, 1, 0), Ok(recipe(0x2000, 16)))], cell: Arc::clone(&first), last: false }));
    assert!(worker.offer(Part { job: 1, rest: vec![((1, 2, 0), Ok(recipe(0x3000, 16)))], cell: Arc::clone(&first), last: true }));
    // The worker takes parts in order: once the next list is out, the
    // first list's later parts were handled.
    assert!(worker.offer(Part { job: 2, rest: vec![((2, 0, 0), Ok(recipe(0x4000, 16)))], cell: Arc::clone(&second), last: true }));
    assert!(eventually(|| second.get().is_some()));
    drop(worker);
    assert_eq!(DESCRIBED.load(Relaxed), 2, "only the first part of list 1 and list 2 were described");
    let batch = first.get().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.lookup((1, 1, 0), K1), Found::Absent);
}

#[test]
fn the_worker_ends_at_an_idle_tick_after_stop() {
    fn stopped() -> bool { true }
    let worker = DescribeWorker::start("test-describe", describe_test as Describe<TestRest>, stopped).expect("thread");
    assert!(eventually(|| worker.finished()));
    assert!(!worker.offer(Part { job: 1, rest: Vec::new(), cell: Arc::new(OnceLock::new()), last: true }), "gone: dropped");
}
