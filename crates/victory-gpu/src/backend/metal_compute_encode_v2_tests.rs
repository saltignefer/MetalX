//! `VICTORY_METAL_COMPUTE_ENCODE_V2`: [`SoleCache`] against a reference
//! model (membership, collisions, duplicates, generation reset and wrap),
//! `shadow` and `1` against the default, the flat F2 memo against a map,
//! and mutants the checks must catch.

use std::cell::Cell;
use std::collections::HashMap;

use super::*;
use crate::backend::metal_fast_plan::PtrMemo;

/// xorshift64*: deterministic, no dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A cache under test: the real one or a mutant.
trait Cache {
    fn begin(&mut self);
    fn get(&self, key: &SoleKey) -> Option<bool>;
    fn insert(&mut self, key: SoleKey, answer: bool);
    fn set_generation(&mut self, generation: u32);
}

impl Cache for SoleCache {
    fn begin(&mut self) { SoleCache::begin(self) }
    fn get(&self, key: &SoleKey) -> Option<bool> { SoleCache::get(self, key, 0) }
    fn insert(&mut self, key: SoleKey, answer: bool) { SoleCache::insert(self, key, answer, 0) }
    fn set_generation(&mut self, generation: u32) { SoleCache::set_generation(self, generation) }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flaw {
    /// Entries of earlier encoders count.
    NoGeneration,
    /// An entry answers for any key of its slot.
    NoKeyCheck,
    /// The generation wraps to 0 without clearing.
    WrapWithoutClear,
}

/// [`SoleCache`] with one [`Flaw`].
struct Mutant {
    flaw: Flaw,
    generation: u32,
    entries: Vec<(u32, SoleKey, bool)>,
}

impl Mutant {
    fn new(flaw: Flaw) -> Self {
        Self { flaw, generation: 1, entries: vec![(0, [0; 4], false); SOLE_SLOTS] }
    }
}

impl Cache for Mutant {
    fn begin(&mut self) {
        if self.flaw == Flaw::NoGeneration {
            return;
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 && self.flaw != Flaw::WrapWithoutClear {
            self.entries.fill((0, [0; 4], false));
            self.generation = 1;
        }
    }

    fn get(&self, key: &SoleKey) -> Option<bool> {
        let (generation, at, answer) = self.entries[SoleCache::slot(key)];
        (generation == self.generation && (self.flaw == Flaw::NoKeyCheck || at == *key)).then_some(answer)
    }

    fn insert(&mut self, key: SoleKey, answer: bool) {
        self.entries[SoleCache::slot(&key)] = (self.generation, key, answer);
    }

    fn set_generation(&mut self, generation: u32) {
        self.generation = generation;
    }
}

/// Keys from a small pool (duplicates, overlapping and nested ranges),
/// with pairs that share a slot.
fn keys() -> Vec<SoleKey> {
    let mut keys = Vec::new();
    for gpu in [0x1000u64, 0x1040, 0x2000] {
        for len in [0x40u64, 0x80] {
            keys.push([gpu, gpu + len, gpu + 0x10_0000, gpu + 0x10_0000 + len]);
        }
    }
    // Colliding keys: the first key's slot, found by search.
    let slot = SoleCache::slot(&keys[0]);
    let mut probe = 0x9000_0000u64;
    let mut colliding = 0;
    while colliding < 3 {
        let key = [probe, probe + 0x40, probe + 0x20_0000, probe + 0x20_0040];
        if SoleCache::slot(&key) == slot {
            keys.push(key);
            colliding += 1;
        }
        probe += 0x40;
    }
    keys
}

/// Runs random encoders against `cache` as `sole_name_in(Mode::On)` does,
/// the registry answering `oracle(epoch, key)`, its answers changing only
/// between encoders. Returns whether every answer was the registry's.
fn holds(cache: &mut impl Cache, seed: u64, wrap: bool) -> bool {
    let keys = keys();
    let mut rng = Rng(seed);
    let oracle = |epoch: u64, key: &SoleKey| {
        let h = key.iter().fold(epoch.wrapping_add(1), |h, word| (h ^ word).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(17));
        h >> 63 == 0
    };
    if wrap {
        cache.set_generation(u32::MAX - 3);
    }
    for epoch in 0..2_000u64 {
        cache.begin();
        for _ in 0..rng.below(24) {
            let key = keys[rng.below(keys.len() as u64) as usize];
            let truth = oracle(epoch, &key);
            let answer = match cache.get(&key) {
                Some(answer) => answer,
                None => {
                    cache.insert(key, truth);
                    truth
                }
            };
            if answer != truth {
                return false;
            }
        }
    }
    true
}

#[test]
fn sole_cache_answers_as_the_registry() {
    for seed in 1..=8 {
        assert!(holds(&mut SoleCache::default(), seed, false), "seed {seed}");
        assert!(holds(&mut SoleCache::default(), seed, true), "seed {seed}, wrap");
    }
}

#[test]
fn sole_cache_mutants_are_caught() {
    for flaw in [Flaw::NoGeneration, Flaw::NoKeyCheck] {
        assert!(!(1..=8).all(|seed| holds(&mut Mutant::new(flaw), seed, false)), "flaw {}", flaw as u8);
    }
    // A wrap that keeps the entries: one of generation 1 reads as current.
    let mut wrapped = Mutant::new(Flaw::WrapWithoutClear);
    let key = keys()[0];
    wrapped.insert(key, true);
    wrapped.set_generation(u32::MAX);
    wrapped.begin();
    wrapped.begin();
    assert_eq!(wrapped.get(&key), Some(true), "the mutant reads a stale entry");
    let mut cache = SoleCache::default();
    cache.insert(key, true, 0);
    cache.set_generation(u32::MAX);
    cache.begin();
    assert_eq!(cache.get(&key, 0), None);
    cache.begin();
    assert_eq!(cache.get(&key, 0), None, "a wrap forgets every entry");
    // An entry of another provenance epoch does not count.
    cache.insert(key, true, 5);
    assert_eq!(cache.get(&key, 5), Some(true));
    assert_eq!(cache.get(&key, 6), None, "a moved epoch forgets the entry");
}

/// Exhaustive on a small domain: every sequence of up to 7 steps over
/// begin, and asks of three keys (two sharing a slot) with the registry's
/// answer flipping at each begin. The cache answers the registry's first
/// answer of the encoder, and asks it once per key per encoder.
#[test]
fn sole_cache_exhaustive_small_sequences() {
    let pool = keys();
    let domain = [pool[0], pool[1], pool[pool.len() - 1]];
    assert_eq!(SoleCache::slot(&domain[0]), SoleCache::slot(&domain[2]));
    // Step 0: begin; 1..=3: ask key k - 1.
    for len in 0..=7u32 {
        for code in 0..4u32.pow(len) {
            let mut cache = SoleCache::default();
            cache.begin();
            let (mut epoch, mut code) = (0u64, code);
            let mut asked: HashMap<SoleKey, u32> = HashMap::new();
            for _ in 0..len {
                let step = code % 4;
                code /= 4;
                if step == 0 {
                    cache.begin();
                    epoch += 1;
                    asked.clear();
                    continue;
                }
                let key = domain[step as usize - 1];
                let truth = (epoch + u64::from(step)) % 2 == 0;
                let answer = match cache.get(&key, 0) {
                    Some(answer) => answer,
                    None => {
                        *asked.entry(key).or_default() += 1;
                        cache.insert(key, truth, 0);
                        truth
                    }
                };
                assert_eq!(answer, truth);
            }
            // Colliding keys evict each other; others are asked once.
            assert!(asked.get(&domain[1]).is_none_or(|&n| n == 1));
        }
    }
}

/// `sole_name_in`: `1` asks once per key per encoder and epoch; `shadow`
/// asks every time, answers the registry, and counts each answer `1`'s
/// kept entry gets wrong.
#[test]
fn sole_name_modes() {
    let key = [1, 2, 3, 4];
    SOLE.with(|cache| cache.borrow_mut().begin());
    let mut asks = 0;
    for _ in 0..5 {
        assert!(sole_name_in(Mode::On, 7, key, || { asks += 1; true }));
    }
    assert_eq!(asks, 1);
    // Another provenance epoch: the entry no longer counts.
    assert!(!sole_name_in(Mode::On, 8, key, || { asks += 1; false }));
    assert_eq!(asks, 2);
    SOLE.with(|cache| cache.borrow_mut().begin());
    let before = THREAD_MISMATCHES.with(Cell::get);
    let mut answer = true;
    for _ in 0..4 {
        let got = sole_name_in(Mode::Shadow, 7, key, || answer);
        assert_eq!(got, answer, "shadow answers the registry");
        answer = !answer;
    }
    // `1` keeps `true`: the two `false` answers differ.
    assert_eq!(THREAD_MISMATCHES.with(Cell::get) - before, 2);
}

/// Astra Max P2: `shadow` keeps the entry `1` keeps, so `true, false,
/// false` counts the two answers `1` would get wrong, not one.
#[test]
fn shadow_counts_every_mismatch_of_the_kept_entry() {
    let key = [9, 10, 11, 12];
    for (answers, expected) in [
        (&[true, false, false][..], 2),
        (&[false, true, true, true][..], 3),
        (&[true, true, false, true, false][..], 2),
        (&[false, false][..], 0),
    ] {
        SOLE.with(|cache| cache.borrow_mut().begin());
        let before = THREAD_MISMATCHES.with(Cell::get);
        // What `1` answers: the first ask of the encoder, kept.
        let on = answers.iter().filter(|&&answer| answer != answers[0]).count() as u64;
        for &answer in answers {
            assert_eq!(sole_name_in(Mode::Shadow, 3, key, || answer), answer);
        }
        assert_eq!(THREAD_MISMATCHES.with(Cell::get) - before, expected, "{answers:?}");
        assert_eq!(on, expected, "{answers:?}");
        assert_eq!(SOLE.with(|cache| cache.borrow().get(&key, 3)), Some(answers[0]), "the kept entry");
    }
}

#[test]
fn parse_values() {
    assert_eq!(parse(None), Mode::Off);
    for off in ["", "0", "off", "2", "shadowy"] {
        assert_eq!(parse(Some(off)), Mode::Off, "{off}");
    }
    for on in ["1", " on ", "TRUE"] {
        assert_eq!(parse(Some(on)), Mode::On, "{on}");
    }
    assert_eq!(parse(Some(" Shadow ")), Mode::Shadow);
}

/// The flat memo against a map: same values, same counts, `get` and
/// `drain` (every value handed back once, the memo empty after).
#[test]
fn flat_memo_matches_a_map() {
    let items: Vec<u32> = (0..64).collect();
    let mut rng = Rng(0x244);
    for sorted in [false, true] {
        let mut memo = PtrMemo::<u64>::pinned(sorted);
        for _round in 0..300 {
            let mut model: HashMap<usize, u64> = HashMap::new();
            let (mut computed, mut reused) = (0, 0);
            for _ in 0..rng.below(120) {
                let n = rng.below(items.len() as u64) as usize;
                let value = rng.next();
                let got = *memo.get_or_insert_with(&items[n], || value);
                match model.entry(n) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        reused += 1;
                        assert_eq!(got, *entry.get());
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        computed += 1;
                        assert_eq!(got, value);
                        entry.insert(value);
                    }
                }
                let probe = rng.below(items.len() as u64) as usize;
                assert_eq!(memo.get(&items[probe]).copied(), model.get(&probe).copied());
            }
            assert_eq!((memo.computed, memo.reused), (computed, reused));
            let mut drained: Vec<u64> = Vec::new();
            memo.drain(|value| drained.push(value));
            let mut expected: Vec<u64> = model.into_values().collect();
            drained.sort_unstable();
            expected.sort_unstable();
            assert_eq!(drained, expected);
            assert!(items.iter().all(|item| memo.get(item).is_none()));
            assert_eq!((memo.computed, memo.reused), (0, 0));
        }
    }
}

thread_local! {
    static EPOCH: Cell<u64> = const { Cell::new(0) };
}

/// Both memos compute a value again once the provenance epoch moved, and
/// `get` no longer answers with it; an unmoved epoch reuses.
#[test]
fn memo_recomputes_after_the_epoch_moves() {
    for sorted in [false, true] {
        let mut memo = PtrMemo::<u64>::with_epoch(sorted, || EPOCH.with(Cell::get));
        let keys = [1u8, 2];
        assert_eq!(*memo.get_or_insert_with(&keys[0], || 10), 10);
        assert_eq!(*memo.get_or_insert_with(&keys[0], || 11), 10);
        assert_eq!(memo.get(&keys[0]), Some(&10));
        EPOCH.with(|epoch| epoch.set(epoch.get() + 1));
        assert_eq!(memo.get(&keys[0]), None, "a stale value is not a hit");
        assert_eq!(*memo.get_or_insert_with(&keys[0], || 12), 12);
        assert_eq!(*memo.get_or_insert_with(&keys[0], || 13), 12);
        assert_eq!((memo.computed, memo.reused), (2, 2));
        let mut drained = Vec::new();
        memo.drain(|value| drained.push(value));
        assert_eq!(drained, [12]);
    }
}

/// The kept room of `PassScratch::access_memo`: trimmed to its cap.
#[test]
fn memo_trim_caps_the_kept_room() {
    let items: Vec<u32> = (0..5000).collect();
    let mut memo = PtrMemo::<u32>::pinned(true);
    for item in &items {
        memo.get_or_insert_with(item, || *item);
    }
    assert!(memo.room() >= 5000);
    memo.drain(drop);
    memo.trim(4096);
    assert!(memo.room() <= 4096, "{}", memo.room());
    let mut small = PtrMemo::<u32>::pinned(true);
    small.get_or_insert_with(&items[0], || 0);
    let room = small.room();
    small.drain(drop);
    small.trim(4096);
    assert_eq!(small.room(), room, "a small room is kept");
}
