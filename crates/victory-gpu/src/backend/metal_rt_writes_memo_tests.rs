//! `VICTORY_METAL_RT_WRITES_MEMO`: the key splits on every input SPEC §1
//! (Loopy, `loopy/formal/rt-writes-memo`) names and the two past it, the
//! stamp and the call bound the memo, `shadow` answers as off.

use super::{Counters, Input, Memo, Mode, RootKey, Stamp, Tally, WritesKey, parse, same_answer};

/// A ray-resolve bin: every input set, as `fill` would set it.
fn bin() -> WritesKey {
    WritesKey {
        shader: 0x1000,
        pso: 0x2000,
        slot_access: 0x3000,
        heap: 0x4000,
        summary_set: true,
        translated: true,
        heap_access_set: true,
        args_in_bounds: true,
        heap_slots: None,
        binding_slots: Some(vec![7, 9]),
        deferred: vec![(0x5000, 9, None, 0xa0)],
        roots: vec![RootKey { at: 16, va: 0x7000_0000, extent: 256, table: false, gpu_address: 0x9_0000, len: 4096, guest_window: Some((0x7000_0000, 4096, 0)) }],
        tables: vec![(24, 0x9_1000, 512)],
        windows: vec![Some((0x5000, 3))],
    }
}

/// `bin()` with `input` alone changed, the way two bins can differ there.
fn changed(input: Input) -> WritesKey {
    let mut key = bin();
    match input {
        Input::Shader => key.shader += 8,
        Input::Pso => key.pso += 8,
        Input::SlotAccess => key.slot_access = 0,
        Input::Heap => key.heap += 8,
        Input::Summary => key.summary_set = false,
        Input::Translated => key.translated = false,
        Input::HeapAccess => key.heap_access_set = false,
        Input::ArgsInBounds => key.args_in_bounds = false,
        // An exact list where there was none (SPEC: `NoHeap`).
        Input::HeapSlots => key.heap_slots = Some(vec![7, 9]),
        Input::BindingSlots => key.binding_slots = Some(vec![7, 11]),
        Input::Deferred => key.deferred[0].1 = 10,
        // Same Metal range, another title range (SPEC: `NoRootTitle`, dual VA).
        Input::Roots => key.roots[0].va = 0x7100_0000,
        Input::Tables => key.tables[0].2 = 1024,
        Input::Windows => key.windows[0] = None,
    }
    key
}

const STAMP: Stamp = Stamp { epoch: 5, heap_epoch: 40 };

/// Asks `memo` for `key` at `stamp` under `mode`; `fresh` is what a collect
/// would answer, counted in `collects`.
fn ask(memo: &mut Memo<u64>, mode: Mode, stamp: Stamp, key: &WritesKey, fresh: u64, collects: &mut u64) -> u64 {
    *memo.key_mut() = key.clone();
    *memo.get_or_collect(mode, stamp, || {
        *collects += 1;
        fresh
    }, |a, b| a == b)
}

fn index(input: Input) -> usize {
    Input::ALL.iter().position(|&i| i == input).expect("an input")
}

/// Two bins that differ in `input` alone: two collects, two answers, and
/// the miss is counted under `input`.
fn splits_on(input: Input) {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    assert_eq!(ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects), 1);
    assert_eq!(ask(&mut memo, Mode::On, STAMP, &changed(input), 2, &mut collects), 2, "{input:?}: the other bin's write set");
    assert_eq!(collects, 2, "{input:?} must be in the key");
    let tally = memo.tally();
    let mut by = [0; Input::ALL.len()];
    // Reasons compare keys of one program and pipeline: another is new.
    let new = matches!(input, Input::Shader | Input::Pso);
    if !new {
        by[index(input)] = 1;
    }
    assert_eq!((tally.hits, tally.misses, tally.miss_new), (0, 2, 1 + u64::from(new)));
    assert_eq!(tally.miss_by, by, "{input:?}: the miss reason");
}

macro_rules! splits {
    ($($name:ident: $input:expr,)*) => {$(
        #[test]
        fn $name() {
            splits_on($input);
        }
    )*};
}

splits! {
    key_splits_on_the_shader: Input::Shader,
    key_splits_on_the_pipeline: Input::Pso,
    key_splits_on_the_slot_summary: Input::SlotAccess,
    key_splits_on_the_view_heap: Input::Heap,
    key_splits_on_the_access_summary_being_set: Input::Summary,
    key_splits_on_the_translation_being_set: Input::Translated,
    key_splits_on_the_heap_access_being_set: Input::HeapAccess,
    key_splits_on_indirect_args_out_of_bounds: Input::ArgsInBounds,
    key_splits_on_heap_slots: Input::HeapSlots,
    key_splits_on_binding_slots: Input::BindingSlots,
    key_splits_on_deferred_slots: Input::Deferred,
    key_splits_on_a_root_title_range: Input::Roots,
    key_splits_on_a_one_view_table: Input::Tables,
    key_splits_on_constant_window_slots: Input::Windows,
}

#[test]
fn every_input_is_in_the_key() {
    for input in Input::ALL {
        assert_ne!(bin(), changed(input), "{input:?}");
        assert!(!bin().same_in(&changed(input), input), "{input:?}");
    }
}

/// SPEC `NeverHits` (red): bins that differ in constants and arguments
/// alone collect once.
#[test]
fn equal_bins_collect_once_per_call() {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    for _ in 0..600 {
        assert_eq!(ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects), 1);
    }
    assert_eq!(collects, 1);
    let tally = memo.tally();
    assert_eq!((tally.checked, tally.hits, tally.misses, tally.distinct, tally.mismatches), (600, 599, 1, 1, 0));
}

/// SPEC `NoEpoch`: title memory moved (a decommit's release marker) between
/// two bins: the second collects again.
#[test]
fn a_provenance_epoch_move_empties_the_memo() {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects);
    let moved = Stamp { epoch: STAMP.epoch + 1, ..STAMP };
    assert_eq!(ask(&mut memo, Mode::On, moved, &bin(), 2, &mut collects), 2);
    assert_eq!(collects, 2);
    let tally = memo.tally();
    assert_eq!((tally.inval_epoch, tally.inval_heap_epoch, tally.miss_stamp), (1, 0, 1));
    // The new stamp's entry answers from then on.
    assert_eq!(ask(&mut memo, Mode::On, moved, &bin(), 3, &mut collects), 2);
    assert_eq!(collects, 2);
}

/// A remap re-encoded heap slots in place (`heap_epoch`) between two bins.
#[test]
fn a_heap_epoch_move_empties_the_memo() {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects);
    let moved = Stamp { heap_epoch: STAMP.heap_epoch + 1, ..STAMP };
    assert_eq!(ask(&mut memo, Mode::On, moved, &bin(), 2, &mut collects), 2);
    assert_eq!(collects, 2);
    let tally = memo.tally();
    assert_eq!((tally.inval_epoch, tally.inval_heap_epoch), (0, 1));
}

/// A stamp that moves back does not revive the entry made before it moved.
#[test]
fn no_entry_outlives_its_stamp() {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    let other = changed(Input::Roots);
    ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects);
    ask(&mut memo, Mode::On, Stamp { epoch: 6, ..STAMP }, &other, 2, &mut collects);
    assert_eq!(ask(&mut memo, Mode::On, Stamp { epoch: 6, ..STAMP }, &bin(), 3, &mut collects), 3);
    assert_eq!(collects, 3);
}

/// SPEC `Leak`: the next call's `Arc` addresses may name other programs.
#[test]
fn a_new_call_forgets_the_last_one() {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects);
    memo.begin();
    assert_eq!(ask(&mut memo, Mode::On, STAMP, &bin(), 2, &mut collects), 2);
    assert_eq!(collects, 2);
    assert_eq!(memo.tally().miss_new, 1, "the counts are the call's");
}

/// `shadow` answers the fresh collect and counts the cached one that
/// differs from it.
#[test]
fn shadow_answers_the_fresh_collect_and_counts_a_mismatch() {
    let mut memo = Memo::default();
    memo.begin();
    let mut collects = 0;
    assert_eq!(ask(&mut memo, Mode::Shadow, STAMP, &bin(), 1, &mut collects), 1);
    assert_eq!(ask(&mut memo, Mode::Shadow, STAMP, &bin(), 1, &mut collects), 1);
    assert_eq!(ask(&mut memo, Mode::Shadow, STAMP, &bin(), 2, &mut collects), 2, "shadow never applies the memo");
    assert_eq!(collects, 3);
    let tally = memo.tally();
    assert_eq!((tally.hits, tally.misses, tally.mismatches), (2, 1, 1));
}

/// A small LCG: the same sequence on every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

/// `MemoHitEquivalence` on random calls: bins drawn from every one-input
/// variant, stamps that move, a collect that is an injective function of
/// (key, stamp). `1` answers what a fresh collect would, every time;
/// `shadow` answers the fresh collect itself and never mismatches.
#[test]
fn memo_answers_what_a_fresh_collect_would() {
    let keys: Vec<WritesKey> = std::iter::once(bin()).chain(Input::ALL.map(changed)).collect();
    let truth = |k: usize, stamp: Stamp| (k as u64) << 32 | stamp.epoch << 16 | stamp.heap_epoch;
    let mut rng = Lcg(0x5eed);
    for mode in [Mode::On, Mode::Shadow] {
        let mut memo = Memo::default();
        let (mut asked, mut collects) = (0, 0);
        for _call in 0..200 {
            memo.begin();
            let mut stamp = STAMP;
            for _dispatch in 0..rng.next(40) {
                match rng.next(16) {
                    0 => stamp.epoch += 1,
                    1 => stamp.heap_epoch += 1,
                    _ => {}
                }
                let k = rng.next(keys.len() as u64) as usize;
                asked += 1;
                assert_eq!(ask(&mut memo, mode, stamp, &keys[k], truth(k, stamp), &mut collects), truth(k, stamp), "{mode:?}");
            }
            assert_eq!(memo.tally().mismatches, 0);
        }
        match mode {
            Mode::On => assert!(collects < asked, "hits happen ({collects} of {asked})"),
            _ => assert_eq!(collects, asked),
        }
    }
}

#[test]
fn the_switch_reads_one_and_shadow() {
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
    for off in [None, Some(""), Some("0"), Some("off"), Some("on")] {
        assert_eq!(parse(off), Mode::Off, "{off:?}");
    }
}

/// The line names every counter, one `miss_` per input, so "not wired"
/// (`checked=0`) reads apart from "nothing to save" (`hits=0`).
#[test]
fn the_line_names_every_counter() {
    let counters = Counters::new();
    let mut tally = Tally { checked: 600, hits: 598, misses: 2, distinct: 2, miss_new: 1, ..Tally::default() };
    tally.miss_by[index(Input::Roots)] = 1;
    counters.add(&tally, Mode::Shadow);
    let line = counters.line(Mode::Shadow);
    assert!(line.starts_with("mode=shadow calls=1 checked=600 hits=598 misses=2 mismatches=0 distinct=2 inval_epoch=0 inval_heap_epoch=0 miss_new=1 miss_stamp=0 "), "{line}");
    for input in Input::ALL {
        let want = format!(" miss_{}={}", input.name(), u64::from(input == Input::Roots));
        assert!(line.contains(&want), "{want} in {line}");
    }
}

/// `WritesKey`'s `PartialEq` and `Hash` go through `Input::ALL` by hand: every
/// variant is in it once, and every field of the key is one input's.
#[test]
fn input_all_covers_every_variant_and_field() {
    // Exhaustive: a new variant breaks the build until it has an ordinal.
    fn ordinal(input: Input) -> usize {
        match input {
            Input::Shader => 0,
            Input::Pso => 1,
            Input::SlotAccess => 2,
            Input::Heap => 3,
            Input::Summary => 4,
            Input::Translated => 5,
            Input::HeapAccess => 6,
            Input::ArgsInBounds => 7,
            Input::HeapSlots => 8,
            Input::BindingSlots => 9,
            Input::Deferred => 10,
            Input::Roots => 11,
            Input::Tables => 12,
            Input::Windows => 13,
        }
    }
    let mut seen: Vec<usize> = Input::ALL.iter().map(|&input| ordinal(input)).collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..Input::ALL.len()).collect::<Vec<_>>(), "each variant once");
    let names: std::collections::BTreeSet<_> = Input::ALL.iter().map(|input| input.name()).collect();
    assert_eq!(names.len(), Input::ALL.len(), "one counter name per input");
    // Exhaustive: a new field breaks the build until an input keys it.
    let WritesKey {
        shader: _,
        pso: _,
        slot_access: _,
        heap: _,
        summary_set: _,
        translated: _,
        heap_access_set: _,
        args_in_bounds: _,
        heap_slots: _,
        binding_slots: _,
        deferred: _,
        roots: _,
        tables: _,
        windows: _,
    } = bin();
    assert_eq!(Input::ALL.len(), 14, "one input per field");
}

#[test]
fn shadow_compares_the_write_list_and_what_the_collect_says() {
    let list = Ok::<Vec<u64>, u8>(vec![1, 2]);
    assert!(same_answer((&list, (false, 0u32)), (&list, (false, 0u32))));
    assert!(!same_answer((&list, (false, 0u32)), (&Ok(vec![1, 3]), (false, 0u32))), "another write list");
    assert!(!same_answer((&list, (false, 0u32)), (&Err(1), (false, 0u32))), "a fence");
    assert!(!same_answer((&list, (false, 0u32)), (&list, (true, 4u32))), "unknown, its reasons");
}

/// Each sub-field of a compound input splits the key (reviewer probes, Steely).
mod sub_fields {
    use super::*;

    fn two_of_each() -> WritesKey {
        let mut key = bin();
        key.roots.push(RootKey { at: 32, va: 0x7200_0000, extent: 64, table: true, gpu_address: 0, len: 0, guest_window: None });
        key.deferred.push((0x5000, 12, Some(40), 0xb0));
        key.windows.push(Some((0x5000, 5)));
        key.heap_slots = Some(vec![7, 9]);
        key
    }

    fn splits(a: &WritesKey, b: &WritesKey, what: &str) {
        let mut memo = Memo::default();
        memo.begin();
        let mut collects = 0;
        assert_eq!(ask(&mut memo, Mode::On, STAMP, a, 1, &mut collects), 1, "{what}");
        assert_eq!(ask(&mut memo, Mode::On, STAMP, b, 2, &mut collects), 2, "{what}: the other bin's write set");
        assert_eq!(ask(&mut memo, Mode::On, STAMP, a, 1, &mut collects), 1, "{what}");
        assert_eq!(collects, 2, "{what} must be in the key");
    }

    macro_rules! sub {
        ($($name:ident: |$k:ident| $edit:expr,)*) => {$(
            #[test]
            fn $name() {
                let a = two_of_each();
                let mut $k = two_of_each();
                $edit;
                splits(&a, &$k, stringify!($name));
            }
        )*};
    }

    sub! {
        root_extent: |k| k.roots[0].extent = 512,
        root_gpu_address: |k| k.roots[0].gpu_address = 0xa_0000,
        root_len: |k| k.roots[0].len = 8192,
        root_window: |k| k.roots[0].guest_window = Some((0x7000_0000, 4096, 64)),
        root_window_none: |k| k.roots[0].guest_window = None,
        root_table_flag: |k| k.roots[0].table = true,
        root_at: |k| k.roots[0].at = 20,
        root_second: |k| k.roots[1].va = 0x7300_0000,
        root_count: |k| { k.roots.pop(); },
        root_order: |k| k.roots.swap(0, 1),
        table_gpu_va: |k| k.tables[0].1 = 0x9_2000,
        table_offset: |k| k.tables[0].0 = 28,
        deferred_twin: |k| k.deferred[0].2 = Some(33),
        deferred_handle: |k| k.deferred[0].3 = 0xa1,
        deferred_heap: |k| k.deferred[0].0 = 0x6000,
        deferred_order: |k| k.deferred.swap(0, 1),
        window_index: |k| k.windows[0] = Some((0x5000, 4)),
        window_heap: |k| k.windows[0] = Some((0x6000, 3)),
        window_order: |k| k.windows.swap(0, 1),
        heap_slots_contents: |k| k.heap_slots = Some(vec![7, 10]),
        heap_slots_order: |k| k.heap_slots = Some(vec![9, 7]),
        binding_slots_none: |k| k.binding_slots = None,
    }

    /// The stamp moving back still empties the memo (a clear, not an ordering).
    #[test]
    fn a_stamp_that_moves_back_empties_the_memo() {
        let mut memo = Memo::default();
        memo.begin();
        let mut collects = 0;
        ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects);
        let back = Stamp { epoch: STAMP.epoch - 1, ..STAMP };
        assert_eq!(ask(&mut memo, Mode::On, back, &bin(), 2, &mut collects), 2);
        assert_eq!(collects, 2);
    }

    /// A new call starts with no stamp: its first ask counts no invalidation.
    #[test]
    fn a_new_call_counts_no_invalidation() {
        let mut memo = Memo::default();
        memo.begin();
        let mut collects = 0;
        ask(&mut memo, Mode::On, STAMP, &bin(), 1, &mut collects);
        memo.begin();
        ask(&mut memo, Mode::On, Stamp { epoch: STAMP.epoch + 1, heap_epoch: STAMP.heap_epoch + 1 }, &bin(), 2, &mut collects);
        let tally = memo.tally();
        assert_eq!((tally.inval_epoch, tally.inval_heap_epoch, tally.miss_stamp), (0, 0, 0));
    }

    /// `shadow` keeps the first answer of a key, as `1` would: every later
    /// answer that differs from it counts, even when it equals the one before.
    #[test]
    fn shadow_compares_with_the_first_answer() {
        let mut memo = Memo::default();
        memo.begin();
        let mut collects = 0;
        for fresh in [1, 2, 2] {
            assert_eq!(ask(&mut memo, Mode::Shadow, STAMP, &bin(), fresh, &mut collects), fresh);
        }
        assert_eq!(memo.tally().mismatches, 2);
    }
}

/// `shadow`'s content key (Loopy SPEC §4.4): tests (a)–(e), one split per
/// field, a read miss makes no key, and `shadow` answers the fresh collect.
mod content_key {
    use std::collections::HashMap;
    use std::hash::{Hash, Hasher};

    use super::super::{ContentKey, Counters, Fold, Memo, Mode, SlotContent, SlotRead, Tally, WritesKey};
    use super::{STAMP, bin};
    use crate::backend::metal_ccs_hazards::{TitleRange, ViewClass, ViewFacts};
    use crate::backend::metal_ccs_summary::{BindingAccess, SlotAccess};
    use crate::backend::metal_submit_plan::DeferredSlot;

    const H: usize = 0x5000;
    const OTHER: usize = 0x6000;

    fn facts(va: u64) -> ViewFacts {
        ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(va, 256), counter: None, texture: None, is_uav: true }
    }

    /// A title heap as the probes see it: `count` title slots (past them
    /// `None`), unset ones raw zeros (a NULL entry).
    #[derive(Clone, Default)]
    struct Heaps {
        count: u32,
        slots: HashMap<u32, SlotContent>,
        deferred: HashMap<(usize, u32), SlotContent>,
        own: HashMap<u64, ViewFacts>,
        miss: bool,
    }

    impl SlotRead for Heaps {
        fn view_slot(&self, index: u32) -> Result<Option<SlotContent>, ()> {
            if self.miss {
                return Err(());
            }
            Ok((index < self.count).then(|| self.slots.get(&index).copied().unwrap_or((0, 0, None))))
        }

        fn deferred(&self, slot: DeferredSlot) -> Result<Option<SlotContent>, ()> {
            Ok(self.deferred.get(&(slot.heap, slot.twin.unwrap_or(slot.index))).copied())
        }

        fn own(&self, handle: u64) -> Result<Option<ViewFacts>, ()> {
            Ok(self.own.get(&handle).copied())
        }
    }

    /// One ray-resolve bin whose descriptor table starts at slot `base` of
    /// `H`, its handle `base` too: binding slots `base`, `base + 2`, a
    /// window on `base + 1`, a deferred use of `base + 2`, the summary of
    /// `base` and `base + 2`. `heaps` holds the same contents at every base.
    fn shifted(base: u32) -> (WritesKey, SlotAccess) {
        let mut key = bin();
        key.slot_access = 0x3000 + base as usize;
        key.binding_slots = Some(vec![base, base + 2]);
        key.deferred = vec![(H, base + 2, None, u64::from(base))];
        key.windows = vec![Some((H, base + 1))];
        let access = SlotAccess {
            heap: H,
            slots: vec![(base, BindingAccess::Write), (base + 2, BindingAccess::Read)],
            unlisted: BindingAccess::Read,
            raw_write: false,
            index: Default::default(),
        };
        (key, access)
    }

    fn heaps() -> Heaps {
        let mut heaps = Heaps { count: 1024, ..Heaps::default() };
        for base in [100, 300, 500] {
            heaps.slots.insert(base, (0x9_0000, 0x100, Some(facts(0x7000_0000))));
            heaps.slots.insert(base + 1, (0x9_1000, 0x100, Some(facts(0x7100_0000))));
            heaps.slots.insert(base + 2, (0x9_2000, 0x100, Some(facts(0x7200_0000))));
            heaps.deferred.insert((H, base + 2), (0x9_2000, 0x100, Some(facts(0x7200_0000))));
            heaps.own.insert(u64::from(base), facts(0x7200_0000));
        }
        heaps
    }

    fn ckey(key: &WritesKey, access: Option<&SlotAccess>, heaps: &Heaps) -> ContentKey {
        let mut ckey = ContentKey::default();
        assert!(ckey.fill(key, access, heaps), "every read answered");
        ckey
    }

    fn hash(key: &ContentKey) -> u64 {
        let mut state = Fold::default();
        key.hash(&mut state);
        state.finish()
    }

    fn splits(a: &ContentKey, b: &ContentKey, what: &str) {
        assert_ne!(a, b, "{what} must be in the content key");
    }

    /// (e): two bins with shifted tables and equal contents: one key.
    #[test]
    fn e_shifted_tables_with_equal_contents_share_a_key() {
        let heaps = heaps();
        let (a, sa) = shifted(100);
        let (b, sb) = shifted(300);
        assert_ne!(a, b, "the index key splits them (0 hits, RCA)");
        let (ka, kb) = (ckey(&a, Some(&sa), &heaps), ckey(&b, Some(&sb), &heaps));
        assert_eq!(ka, kb);
        assert_eq!(hash(&ka), hash(&kb));
        assert_eq!(ka.binding_slots, Some(vec![0, 1]));
        assert_eq!(ka.windows, vec![Some(2)]);
        assert_eq!(ka.deferred[0].index, 1, "the deferred slot is the second binding slot");
    }

    /// (a): a slot past the heap's title slots against a NULL entry in
    /// them: `ProbeMiss` against `NoViewFacts`.
    #[test]
    fn a_a_slot_past_the_heap_and_a_null_slot_split() {
        let mut heaps = Heaps { count: 1024, ..Heaps::default() };
        heaps.slots.insert(5, (0, 0, None));
        let (mut a, mut b) = (bin(), bin());
        a.binding_slots = Some(vec![5]);
        b.binding_slots = Some(vec![2000]);
        a.deferred.clear();
        b.deferred.clear();
        splits(&ckey(&a, None, &heaps), &ckey(&b, None, &heaps), "the heap bound");
    }

    /// (b): `[s, s]` against `[s, s']` with equal contents (`reached`).
    #[test]
    fn b_a_slot_named_twice_and_two_equal_slots_split() {
        let mut heaps = heaps();
        heaps.slots.insert(101, heaps.slots[&100]);
        let (mut a, sa) = shifted(100);
        let mut b = a.clone();
        a.binding_slots = Some(vec![100, 100]);
        b.binding_slots = Some(vec![100, 101]);
        splits(&ckey(&a, Some(&sa), &heaps), &ckey(&b, Some(&sa), &heaps), "an index equality in the list");
    }

    /// (c): a deferred twin the list names against one it does not
    /// (`unresolved_deferred` skips the first).
    #[test]
    fn c_a_deferred_twin_in_the_list_and_outside_split() {
        let mut heaps = heaps();
        heaps.deferred.insert((H, 900), heaps.deferred[&(H, 102)]);
        let (mut a, sa) = shifted(100);
        let mut b = a.clone();
        a.deferred = vec![(H, 700, Some(102), 100)];
        b.deferred = vec![(H, 700, Some(900), 100)];
        splits(&ckey(&a, Some(&sa), &heaps), &ckey(&b, Some(&sa), &heaps), "the deferred twin's equality");
    }

    /// (d): a window on a listed slot against one on another slot of the
    /// same contents (`windows_at` adds a read).
    #[test]
    fn d_a_window_on_a_listed_slot_and_on_another_split() {
        let heaps = heaps();
        let (mut a, sa) = shifted(100);
        let mut b = a.clone();
        a.windows = vec![Some((H, 100))];
        b.windows = vec![Some((H, 101))];
        splits(&ckey(&a, Some(&sa), &heaps), &ckey(&b, Some(&sa), &heaps), "the window's slot equality");
    }

    /// Each field of the content key: `bin` shifted to 300 with one thing
    /// changed splits from the bin at 100.
    #[test]
    fn every_field_splits_the_content_key() {
        let heaps = heaps();
        let (a, sa) = shifted(100);
        let base = ckey(&a, Some(&sa), &heaps);
        let check = |what: &str, change: &dyn Fn(&mut WritesKey, &mut SlotAccess, &mut Heaps)| {
            let (mut b, mut sb) = shifted(300);
            let mut hb = heaps.clone();
            change(&mut b, &mut sb, &mut hb);
            splits(&base, &ckey(&b, Some(&sb), &hb), what);
        };
        // The index-free inputs stay as the index key has them.
        check("the shader", &|k, _, _| k.shader += 8);
        check("the pipeline", &|k, _, _| k.pso += 8);
        check("the view heap buffer", &|k, _, _| k.heap += 8);
        check("the summary being set", &|k, _, _| k.summary_set = false);
        check("the translation being set", &|k, _, _| k.translated = false);
        check("the heap access being set", &|k, _, _| k.heap_access_set = false);
        check("indirect args in bounds", &|k, _, _| k.args_in_bounds = false);
        check("a root", &|k, _, _| k.roots[0].va += 0x100);
        check("a table", &|k, _, _| k.tables[0].2 = 1024);
        // The template.
        check("an exact list where there was none", &|k, _, _| k.heap_slots = k.binding_slots.clone());
        check("the binding slots' order", &|k, _, _| k.binding_slots.as_mut().unwrap().reverse());
        check("no binding slots", &|k, _, _| k.binding_slots = None);
        check("a window's heap", &|k, _, _| k.windows[0] = Some((OTHER, 301)));
        check("no window slot", &|k, _, _| k.windows[0] = None);
        check("a deferred slot's heap", &|k, _, h| {
            k.deferred[0].0 = OTHER;
            h.deferred.insert((OTHER, 302), h.deferred[&(H, 302)]);
        });
        check("a deferred slot's index", &|k, _, _| k.deferred[0].1 = 300);
        check("a deferred slot's twin", &|k, _, _| k.deferred[0].2 = Some(302));
        // The slot summary by value.
        check("the summary's heap", &|_, s, _| s.heap = OTHER);
        check("the summary's slot", &|_, s, _| s.slots[1].0 = 301);
        check("the summary's access", &|_, s, _| s.slots[1].1 = BindingAccess::Write);
        check("the summary's unlisted access", &|_, s, _| s.unlisted = BindingAccess::Write);
        check("the summary's raw write", &|_, s, _| s.raw_write = true);
        check("another summary entry", &|_, s, _| s.slots.push((301, BindingAccess::Read)));
        // The contents.
        check("a slot's gpu_va", &|_, _, h| h.slots.get_mut(&300).unwrap().0 += 0x10);
        check("a slot's metadata", &|_, _, h| h.slots.get_mut(&302).unwrap().1 += 1);
        check("a slot's view facts", &|_, _, h| h.slots.get_mut(&300).unwrap().2 = Some(facts(0x7300_0000)));
        check("a slot with no view facts", &|_, _, h| h.slots.get_mut(&300).unwrap().2 = None);
        check("a slot past the heap", &|_, _, h| h.count = 301);
        check("a deferred slot's content", &|_, _, h| h.deferred.get_mut(&(H, 302)).unwrap().0 += 0x10);
        check("a deferred slot read as None", &|_, _, h| {
            h.deferred.remove(&(H, 302));
        });
        check("a deferred slot's own view", &|_, _, h| *h.own.get_mut(&300).unwrap() = facts(0x7400_0000));
        check("a deferred slot with no own view", &|_, _, h| {
            h.own.remove(&300);
        });
        // No slot summary: no view heap for the list.
        let (b, _) = shifted(300);
        splits(&base, &ckey(&b, None, &heaps), "the slot summary being there");
    }

    /// With deferred slots alone (no list, no window, no summary slot) the
    /// summary's heap is the one input that says whether a deferred slot
    /// is on the view heap (`Some(slot.heap) == view_heap`).
    #[test]
    fn the_summary_heap_splits_with_deferred_slots_alone() {
        let heaps = heaps();
        let (mut a, mut sa) = shifted(100);
        a.binding_slots = None;
        a.windows.clear();
        sa.slots.clear();
        let mut sb = sa.clone();
        sb.heap = OTHER;
        splits(&ckey(&a, Some(&sa), &heaps), &ckey(&a, Some(&sb), &heaps), "the view heap of a deferred-only bin");
    }

    /// The deferred slots keep their order (`unresolved_deferred` walks
    /// them backwards: the last one of a physical slot wins).
    #[test]
    fn the_deferred_order_splits() {
        let mut heaps = heaps();
        heaps.deferred.insert((H, 100), (0x9_3000, 0x100, Some(facts(0x7300_0000))));
        let (mut a, sa) = shifted(100);
        let mut b = a.clone();
        a.deferred = vec![(H, 102, None, 100), (H, 100, None, 100)];
        b.deferred = vec![(H, 100, None, 100), (H, 102, None, 100)];
        splits(&ckey(&a, Some(&sa), &heaps), &ckey(&b, Some(&sa), &heaps), "the deferred order");
    }

    /// A deferred slot's content is its physical slot's, the twin's.
    #[test]
    fn a_deferred_slot_reads_its_twin() {
        let heaps = heaps();
        let (mut a, sa) = shifted(100);
        a.deferred = vec![(H, 700, Some(102), 100)];
        let key = ckey(&a, Some(&sa), &heaps);
        assert_eq!(key.deferred[0].content, Some(heaps.deferred[&(H, 102)]));
    }

    /// Equal keys hash alike; keys of one template whose slot entries
    /// differ hash apart (one call's 600 bins are not one bucket).
    #[test]
    fn slot_entries_are_in_the_hash() {
        let heaps = heaps();
        let (a, sa) = shifted(100);
        let (b, sb) = shifted(300);
        assert_eq!(hash(&ckey(&a, Some(&sa), &heaps)), hash(&ckey(&b, Some(&sb), &heaps)));
        let mut hashes = std::collections::HashSet::new();
        for k in 0..600u64 {
            let mut view = heaps.clone();
            view.slots.get_mut(&300).unwrap().0 += 0x100 * (k + 1);
            let mut deferred = heaps.clone();
            deferred.deferred.get_mut(&(H, 302)).unwrap().1 += k + 1;
            hashes.insert(hash(&ckey(&b, Some(&sb), &view)));
            hashes.insert(hash(&ckey(&b, Some(&sb), &deferred)));
        }
        assert_eq!(hashes.len(), 1200, "every entry and deferred entry hashes apart");
    }

    /// A window's slot is no probe: its contents are not read (a bin whose
    /// window slot holds something else keeps the key).
    #[test]
    fn only_the_probed_list_is_read() {
        let mut heaps = heaps();
        let (a, sa) = shifted(100);
        let (b, sb) = shifted(300);
        heaps.slots.get_mut(&301).unwrap().0 += 0x10;
        assert_eq!(ckey(&a, Some(&sa), &heaps), ckey(&b, Some(&sb), &heaps));
        // With an exact list the binding slots are not probed either.
        let (mut a, mut b) = (a, b);
        a.heap_slots = Some(vec![100]);
        b.heap_slots = Some(vec![300]);
        heaps.slots.get_mut(&302).unwrap().0 += 0x10;
        assert_eq!(ckey(&a, Some(&sa), &heaps), ckey(&b, Some(&sb), &heaps));
    }

    /// SPEC R1: a read that does not answer makes no key.
    #[test]
    fn a_read_miss_makes_no_key() {
        let heaps = Heaps { miss: true, ..heaps() };
        let (a, sa) = shifted(100);
        assert!(!ContentKey::default().fill(&a, Some(&sa), &heaps));
    }

    /// Asks `memo` under `mode` for bin `base` whose fresh answer is `fresh`.
    fn ask(memo: &mut Memo<u64>, mode: Mode, heaps: &Heaps, base: u32, fresh: u64) -> u64 {
        let (key, access) = shifted(base);
        *memo.key_mut() = key;
        if mode == Mode::Shadow {
            memo.fill_content(Some(&access), heaps);
        }
        *memo.get_or_collect(mode, STAMP, || fresh, |a, b| a == b)
    }

    fn ckeys(tally: Tally) -> [u64; 4] {
        [tally.ckey_hits, tally.ckey_mismatches, tally.ckey_distinct, tally.ckey_skipped]
    }

    /// `shadow`: shifted bins hit the content dictionary (and not the index
    /// one); a later answer that differs counts and is still the one used.
    #[test]
    fn shadow_counts_content_hits_and_answers_fresh() {
        let heaps = heaps();
        let mut memo = Memo::default();
        memo.begin();
        assert_eq!(ask(&mut memo, Mode::Shadow, &heaps, 100, 1), 1);
        assert_eq!(ask(&mut memo, Mode::Shadow, &heaps, 300, 1), 1);
        assert_eq!(ask(&mut memo, Mode::Shadow, &heaps, 500, 2), 2, "shadow never answers from the content key");
        let tally = memo.tally();
        assert_eq!((tally.hits, tally.misses, tally.mismatches), (0, 3, 0));
        assert_eq!(ckeys(tally), [2, 1, 1, 0]);
        // The index key's hit is checked under the content key too.
        assert_eq!(ask(&mut memo, Mode::Shadow, &heaps, 100, 1), 1);
        assert_eq!((memo.tally().hits, ckeys(memo.tally())), (1, [3, 1, 1, 0]));
    }

    /// A dispatch with no content key counts as skipped, not as a hit, and
    /// a key does not carry over to the next dispatch.
    #[test]
    fn shadow_skips_a_dispatch_with_no_content_key() {
        let mut memo = Memo::default();
        memo.begin();
        assert_eq!(ask(&mut memo, Mode::Shadow, &heaps(), 100, 1), 1);
        assert_eq!(ask(&mut memo, Mode::Shadow, &Heaps { miss: true, ..heaps() }, 300, 1), 1);
        let (key, _) = shifted(500);
        *memo.key_mut() = key;
        assert_eq!(*memo.get_or_collect(Mode::Shadow, STAMP, || 1, |a, b| a == b), 1);
        assert_eq!(ckeys(memo.tally()), [0, 0, 1, 2]);
    }

    /// The content dictionary follows the stamp and the call.
    #[test]
    fn the_content_dictionary_empties_with_the_stamp_and_the_call() {
        let heaps = heaps();
        let mut memo = Memo::default();
        memo.begin();
        ask(&mut memo, Mode::Shadow, &heaps, 100, 1);
        let (key, access) = shifted(300);
        *memo.key_mut() = key;
        memo.fill_content(Some(&access), &heaps);
        let moved = super::super::Stamp { heap_epoch: STAMP.heap_epoch + 1, ..STAMP };
        assert_eq!(*memo.get_or_collect(Mode::Shadow, moved, || 2, |a, b| a == b), 2);
        assert_eq!(ckeys(memo.tally()), [0, 0, 2, 0], "a moved stamp: a new entry, no mismatch");
        memo.begin();
        ask(&mut memo, Mode::Shadow, &heaps, 300, 3);
        assert_eq!(ckeys(memo.tally()), [0, 0, 1, 0], "a new call: a new entry");
    }

    /// `1` (and off) never reads or counts the content key.
    #[test]
    fn one_counts_no_content_key() {
        let mut memo = Memo::default();
        memo.begin();
        for base in [100, 300, 100] {
            ask(&mut memo, Mode::On, &heaps(), base, 1);
        }
        assert_eq!(ckeys(memo.tally()), [0; 4]);
        assert_eq!(memo.tally().hits, 1);
    }

    /// The line carries the content counters under `shadow` alone: `1`'s
    /// line is as before.
    #[test]
    fn the_line_names_the_content_counters_under_shadow() {
        let counters = Counters::new();
        counters.add(&Tally { ckey_hits: 7, ckey_mismatches: 1, ckey_distinct: 2, ckey_skipped: 3, ..Tally::default() }, Mode::Shadow);
        let line = counters.line(Mode::Shadow);
        assert!(line.ends_with(" ckey_hits=7 ckey_mismatches=1 ckey_distinct=2 ckey_skipped=3"), "{line}");
        assert!(!counters.line(Mode::On).contains("ckey"));
        assert!(counters.line(Mode::On).ends_with(" miss_windows=0"));
    }
}
