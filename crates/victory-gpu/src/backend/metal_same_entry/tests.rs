use super::*;
use crate::backend::metal_guest_fallback::GuestMiss;
use crate::backend::metal_texture_heap::RetryClock;

/// One slot write as `finish_write_record` sees it (the part after the
/// busy-lock early return, which runs before the short-circuit).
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
}

impl Input {
    fn buffer(key: [u32; 2], gpu_va: u64, guest_range: Option<(u64, u64)>) -> Self {
        Self {
            key: Some(key),
            entry: [gpu_va, 0, 256],
            sampled_address: None,
            guest_range,
            missing: false,
            provisional: None,
            token: false,
            denied: false,
            miss: GuestMiss::default(),
        }
    }

    fn texture(key: [u32; 2], view: u64, sampled_address: Option<u64>) -> Self {
        Self { entry: [0, view, 0], sampled_address, guest_range: None, ..Self::buffer(key, 0, None) }
    }
}

struct State {
    entries: Vec<[u64; 3]>,
    guest_slots: GuestSlots,
    gpu_slots: GuestSlots,
    pool_ranges: PoolRanges,
    provisional: ProvisionalSlots,
    provisional_tokens: crate::fx::Map<u32, u8>,
    evicted_slots: RetrySlots,
    texture_retries: TextureRetries,
    aliases: AliasSlots,
    texture_keys: SlotKeys,
}

impl State {
    fn new(count: usize, lean: bool) -> Self {
        let slots = || if lean { GuestSlots::new() } else { GuestSlots::default() };
        Self {
            entries: vec![NULL; count],
            guest_slots: slots(),
            gpu_slots: slots(),
            pool_ranges: PoolRanges::default(),
            provisional: ProvisionalSlots::default(),
            provisional_tokens: Default::default(),
            evicted_slots: RetrySlots::default(),
            texture_retries: TextureRetries::default(),
            aliases: AliasSlots::default(),
            texture_keys: SlotKeys::default(),
        }
    }

    fn tables(&mut self) -> SideTables<'_, u8> {
        SideTables {
            guest_slots: &mut self.guest_slots,
            gpu_slots: &mut self.gpu_slots,
            pool_ranges: &self.pool_ranges,
            provisional: &self.provisional,
            provisional_tokens: &self.provisional_tokens,
            evicted_slots: &self.evicted_slots,
            texture_retries: &self.texture_retries,
            aliases: &mut self.aliases,
            texture_keys: &mut self.texture_keys,
        }
    }

    fn write_of(&self, index: u32, input: &Input) -> Write {
        Write {
            key: input.key,
            old: self.entries[index as usize],
            entry: input.entry,
            sampled_address: input.sampled_address,
            guest_range: input.guest_range,
            missing: input.missing,
            provisional: input.provisional.is_some(),
            denied: input.denied,
        }
    }

    /// `finish_write_record`'s side-table bookkeeping and entry write, line
    /// for line (min-LOD, depth and writeback views aside).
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
        self.entries[index as usize] = input.entry;
    }

    /// As `finish_write_record` with the short-circuit on: whether it was taken.
    fn shortcut(&mut self, index: u32, input: &Input) -> Result<Plan, Skip> {
        let write = self.write_of(index, input);
        let checked = check(&self.tables(), index, &write);
        match checked {
            Ok(plan) => apply(&mut self.tables(), index, &plan),
            Err(_) => self.full(index, input),
        }
        checked
    }

    /// A pure-pass pool write (`pure_write` under `Index::Full`), which
    /// moves the slot out of `guest_slots`/`gpu_slots` into `pool_ranges`.
    fn pool_write(&mut self, index: u32, key: [u32; 2], range: (u64, u64), gpu_va: u64) {
        self.guest_slots.update(index, None);
        self.gpu_slots.update(index, None);
        self.pool_ranges.set(index, Some((range, key)));
        self.aliases.record(index, Some(key), None);
        let old = self.entries[index as usize];
        self.texture_keys.rewrite(index, Some(key), is_texture(old), false);
        self.entries[index as usize] = [gpu_va, 0, range.1 - range.0];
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
            pool_marked: false,
            gpu_range: self.gpu_slots.bounds(index),
            gpu_key: self.gpu_slots.key(index),
            provisional: self.provisional.get(index),
            has_provisional_token: self.provisional_tokens.contains_key(&index),
            evicted: self.evicted_slots.get(index),
            texture_retry: self.texture_retries.get(index),
            alias: self.aliases.entry(index),
            texture_key: self.texture_keys.get(index),
            has_depth_view: false,
            has_writeback_view: false,
        }
    }

    /// Every slot's state plus the queries that look across slots.
    fn all(&self) -> (Vec<SlotSnapshot>, Vec<Vec<u32>>, Vec<(u32, [u32; 2])>) {
        let slots = (0..self.entries.len() as u32).map(|i| self.snapshot(i)).collect();
        let mut overlapping: Vec<Vec<u32>> = [(0, u64::MAX), (0x1000, 0x2000), (0x10_0000, 0x20_0000)]
            .iter()
            .flat_map(|&(lo, hi)| [self.guest_slots.overlapping(lo, hi), self.gpu_slots.overlapping(lo, hi)])
            .collect();
        overlapping.iter_mut().for_each(|slots| slots.sort_unstable());
        let targets: std::collections::HashSet<u64> = (0..8u64).map(|n| 0xA000_0000 + n * 0x1000).collect();
        let mut affected = self.aliases.affected(&targets);
        affected.sort_unstable();
        (slots, overlapping, affected)
    }
}

/// Runs `prepare` then `input` on two heaps, one with the short-circuit and
/// one with the full path only, and checks they end equal. Returns the
/// short-circuit's verdict.
fn both(lean: bool, prepare: impl Fn(&mut State), index: u32, input: Input) -> Result<Plan, Skip> {
    let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
    prepare(&mut fast);
    prepare(&mut full);
    let before = fast.snapshot(index);
    let verdict = fast.shortcut(index, &input);
    full.full(index, &input);
    assert_eq!(fast.all(), full.all(), "{input:?} {verdict:?}");
    if let Ok(plan) = &verdict {
        assert_eq!(predict(&before, plan, None), full.snapshot(index));
    }
    verdict
}

const K1: [u32; 2] = [3, 1];
const K2: [u32; 2] = [3, 2];

#[test]
fn parse_mode_handles_all_values() {
    assert_eq!(parse_mode(None), Mode::On);
    assert_eq!(parse_mode(Some("")), Mode::On);
    assert_eq!(parse_mode(Some("0")), Mode::Off);
    assert_eq!(parse_mode(Some("off")), Mode::Off);
    assert_eq!(parse_mode(Some("shadow")), Mode::Shadow);
    assert_eq!(parse_mode(Some(" shadow ")), Mode::Shadow);
    assert_eq!(parse_mode(Some("1")), Mode::On);
    assert_eq!(parse_mode(Some("on")), Mode::On);
    assert_eq!(parse_mode(Some("2")), Mode::Off);
}

#[test]
fn an_unchanged_entry_takes_the_shortcut_with_its_new_key() {
    for lean in [false, true] {
        let guest = Input::buffer(K1, 0x9000_0000, Some((0x1000, 0x1100)));
        let gpu_only = Input::buffer(K1, 0x9000_1000, None);
        let tex = Input::texture(K1, 77, None);
        let alias = Input::texture(K1, 78, Some(0xA000_1000));
        for first in [guest, gpu_only, tex, alias] {
            for key in [K1, K2] {
                let again = Input { key: Some(key), ..first };
                let plan = both(lean, |s| s.full(3, &first), 3, again).expect("eligible");
                assert_eq!(plan.key, key);
                assert_eq!(plan.guest_range, first.guest_range);
                assert_eq!(plan.alias, first.sampled_address);
                assert_eq!(plan.texture, first.entry[1] != 0 && first.entry[0] == 0);
            }
        }
    }
}

#[test]
fn a_changed_or_null_entry_takes_the_full_path() {
    let first = Input::buffer(K1, 0x9000_0000, Some((0x1000, 0x1100)));
    let moved = Input { entry: [0x9000_2000, 0, 256], ..first };
    assert_eq!(both(false, |s| s.full(3, &first), 3, moved), Err(Skip::Changed));
    let resized = Input { entry: [0x9000_0000, 0, 128], ..first };
    assert_eq!(both(false, |s| s.full(3, &first), 3, resized), Err(Skip::Changed));
    let null = Input { entry: NULL, ..first };
    assert_eq!(both(false, |s| s.full(3, &null), 3, null), Err(Skip::Changed));
    let tex = Input::texture(K1, 77, None);
    let other_view = Input::texture(K2, 79, None);
    assert_eq!(both(false, |s| s.full(3, &tex), 3, other_view), Err(Skip::Changed));
}

#[test]
fn resolution_and_tracking_state_take_the_full_path() {
    let first = Input::buffer(K1, 0x9000_0000, Some((0x1000, 0x1100)));
    let tex = Input::texture(K1, 77, None);
    let prepare = |s: &mut State| s.full(3, &first);
    let cases = [
        Input { key: None, ..first },
        Input { missing: true, ..first },
        Input { missing: true, miss: GuestMiss { contended: true, ..GuestMiss::default() }, ..first },
        Input { provisional: Some(5), ..first },
        Input { provisional: Some(5), token: true, ..first },
        Input { missing: true, denied: true, ..first },
    ];
    for input in cases {
        assert_eq!(both(false, prepare, 3, input), Err(Skip::State), "{input:?}");
    }
    // The slot itself is tracked as provisional, with a token, evicted or
    // awaiting a texture retry: the full path clears that.
    let provisional = Input { provisional: Some(5), token: true, ..tex };
    assert_eq!(both(false, |s| s.full(3, &provisional), 3, tex), Err(Skip::State));
    let only_token = |s: &mut State| {
        s.full(3, &tex);
        s.provisional_tokens.insert(3, 9);
    };
    assert_eq!(both(false, only_token, 3, tex), Err(Skip::State));
    let only_provisional = |s: &mut State| {
        s.full(3, &tex);
        s.provisional.update(3, Some((K1, 4)));
    };
    assert_eq!(both(false, only_provisional, 3, tex), Err(Skip::State));
    let evicted = Input { missing: true, miss: GuestMiss { contended: true, ..GuestMiss::default() }, ..first };
    let after_eviction = |s: &mut State| {
        s.full(3, &evicted);
        s.entries[3] = first.entry;
    };
    assert_eq!(both(false, after_eviction, 3, first), Err(Skip::State));
    let denied = Input { missing: true, denied: true, entry: NULL, ..tex };
    let after_denial = |s: &mut State| {
        s.full(3, &denied);
        s.entries[3] = tex.entry;
        s.texture_keys.rewrite(3, Some(K1), false, true);
    };
    assert_eq!(both(false, after_denial, 3, tex), Err(Skip::State));
}

#[test]
fn side_tables_in_another_shape_take_the_full_path() {
    for lean in [false, true] {
        let first = Input::buffer(K1, 0x9000_0000, Some((0x1000, 0x1100)));
        // A pool range (the pure pass wrote it).
        let pool = |s: &mut State| s.pool_write(3, K1, (0x1000, 0x1100), 0x9000_0000);
        let as_pool = Input { entry: [0x9000_0000, 0, 0x100], ..first };
        assert_eq!(both(lean, pool, 3, as_pool), Err(Skip::Tables));
        // Another guest range, a guest range gained or lost.
        for guest_range in [Some((0x1000, 0x1200)), Some((0x2000, 0x2100)), None] {
            let input = Input { guest_range, ..first };
            assert_eq!(both(lean, |s| s.full(3, &first), 3, input), Err(Skip::Tables), "{guest_range:?}");
        }
        let gpu_only = Input::buffer(K1, 0x9000_0000, None);
        assert_eq!(both(lean, |s| s.full(3, &gpu_only), 3, first), Err(Skip::Tables));
        // A buffer slot missing from gpu_slots.
        let no_gpu = |s: &mut State| {
            s.full(3, &first);
            s.gpu_slots.update(3, None);
        };
        assert_eq!(both(lean, no_gpu, 3, first), Err(Skip::Tables));
        // Alias address gained, lost or moved; texture record missing.
        let tex = Input::texture(K1, 77, None);
        let alias = Input::texture(K1, 77, Some(0xA000_1000));
        let moved = Input::texture(K1, 77, Some(0xA000_2000));
        assert_eq!(both(lean, |s| s.full(3, &tex), 3, alias), Err(Skip::Tables));
        assert_eq!(both(lean, |s| s.full(3, &alias), 3, tex), Err(Skip::Tables));
        assert_eq!(both(lean, |s| s.full(3, &alias), 3, moved), Err(Skip::Tables));
        let unrecorded = |s: &mut State| {
            s.full(3, &tex);
            s.texture_keys.rewrite(3, None, true, false);
        };
        assert_eq!(both(lean, unrecorded, 3, tex), Err(Skip::Tables));
    }
}

/// Random writes over a few slots, ranges and keys, applied to a heap with
/// the short-circuit and one without: every slot and every cross-slot query
/// stays equal after each write.
#[test]
fn random_writes_match_the_full_path() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for lean in [false, true] {
        let (mut fast, mut full) = (State::new(8, lean), State::new(8, lean));
        let mut hits = 0;
        for _ in 0..20_000 {
            let index = next(8) as u32;
            if next(40) == 0 {
                let lo = 0x1000 * (1 + next(3));
                let range = (lo, lo + 0x100 + 0x1000 * next(2));
                let key = [index, next(3) as u32];
                fast.pool_write(index, key, range, 0x9000_0000);
                full.pool_write(index, key, range, 0x9000_0000);
                continue;
            }
            let key = (next(10) != 0).then(|| [index, next(3) as u32]);
            let mut input = match next(3) {
                0 => Input::buffer([0; 2], 0x9000_0000 + 0x1000 * next(2), [None, Some((0x1000, 0x1100)), Some((0x2000, 0x2100))][next(3) as usize]),
                1 => Input::texture([0; 2], 77 + next(2), [None, Some(0xA000_1000), Some(0xA000_2000)][next(3) as usize]),
                _ => Input { entry: NULL, ..Input::buffer([0; 2], 0, None) },
            };
            input.key = key;
            input.missing = next(12) == 0;
            input.denied = input.missing && next(2) == 0;
            input.provisional = (next(12) == 0).then_some(next(4));
            input.token = next(2) == 0;
            input.miss = GuestMiss { contended: next(3) == 0, denied: next(3) == 0, awaits_remap: next(3) == 0 };
            if fast.shortcut(index, &input).is_ok() {
                hits += 1;
            }
            full.full(index, &input);
            assert_eq!(fast.all(), full.all(), "lean={lean} {input:?}");
        }
        assert!(hits > 200, "lean={lean} hits={hits}");
    }
}
