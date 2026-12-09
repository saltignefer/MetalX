use std::collections::{BTreeMap, BTreeSet, HashMap};

use victory_metal::ir::DescriptorEntry;

use crate::descriptor::{SlotScope, View};

use super::*;

/// xorshift64*: the randomized sequences below, reproducible by seed.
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

fn placed(dimension: u32) -> [u32; 16] {
    let mut desc = [0; 16];
    desc[1] = dimension;
    desc
}

fn buffer(gpu_va: u64) -> DescriptorEntry {
    DescriptorEntry { gpu_va, texture_view_id: 0, metadata: 0x100 }
}

fn typed(gpu_va: u64, id: u64) -> DescriptorEntry {
    DescriptorEntry { gpu_va, texture_view_id: id, metadata: 0x40 }
}

fn texture(id: u64) -> DescriptorEntry {
    DescriptorEntry { gpu_va: 0, texture_view_id: id, metadata: 0 }
}

#[test]
fn the_switch_is_on_unless_turned_off() {
    for on in [None, Some(""), Some("1"), Some("on"), Some(" 1 "), Some("on\n"), Some("true"), Some("2")] {
        assert!(fast_for(on), "{on:?}");
    }
    for off in ["0", " 0 ", "off", "OFF", "false"] {
        assert!(!fast_for(Some(off)), "{off:?}");
    }
}

#[test]
fn plain_buffer_views_are_the_general_arms_buffers_only() {
    let named = Some((0x1000, 256));
    // Constant buffers, live buffer resources, placed buffers (SRV and UAV).
    assert!(plain_buffer(&View::Constant(0x1000, 256), None, None));
    assert!(plain_buffer(&View::Shader(0x77, None), None, named));
    assert!(plain_buffer(&View::Shader(0x77, Some([0; 10])), None, named));
    assert!(plain_buffer(&View::Unordered(0x77, 0, None), None, named));
    assert!(plain_buffer(&View::Unordered(0x77, 0x88, Some([0; 10])), None, named));
    assert!(plain_buffer(&View::Placed(false, [1; 14], placed(1)), None, None));
    assert!(plain_buffer(&View::Placed(true, [1; 14], placed(1)), None, None));
    // A shader or unordered view whose resource is no live buffer: the texture arms.
    assert!(!plain_buffer(&View::Shader(0x77, None), None, None));
    assert!(!plain_buffer(&View::Shader(0, None), None, None));
    assert!(!plain_buffer(&View::Unordered(0x77, 0, None), None, None));
    // Placed textures, samplers, and anything with a sampled alias address.
    for dimension in [0, 2, 3, 4] {
        assert!(!plain_buffer(&View::Placed(false, [1; 14], placed(dimension)), None, None), "{dimension}");
        assert!(!plain_buffer(&View::Placed(true, [1; 14], placed(dimension)), None, None), "{dimension}");
    }
    assert!(!plain_buffer(&View::Sampler([0; 13]), None, None));
    assert!(!plain_buffer(&View::ConsoleSampler([0; 27]), None, None));
    assert!(!plain_buffer(&View::Constant(0x1000, 256), Some(0x2000), None));
    assert!(!plain_buffer(&View::Shader(0x77, None), Some(0x2000), named));
    assert!(!plain_buffer(&View::Placed(false, [1; 14], placed(1)), Some(0x2000), None));
}

/// A record whose view was read as `view` (with `sampled` and `named`)
/// under the views lock, without a title view table behind it.
fn record_of(view: View, sampled: Option<u64>, named: Option<(u64, u64)>) -> SlotRecord {
    let record = SlotRecord::new(Some([3, 1]));
    let facts = super::super::SlotFacts { buffer: named, table: (0, 0) };
    assert!(record.resolved.set(Some(((view, sampled), facts))).is_ok());
    record
}

#[test]
fn every_plain_buffer_view_is_scoped_global_as_the_general_path_scopes_it() {
    let named = Some((0x1000, 256));
    let views = [
        (View::Constant(0x1000, 256), None),
        (View::Shader(0x77, None), named),
        (View::Shader(0x77, Some([7; 10])), named),
        (View::Unordered(0x77, 0, None), named),
        (View::Unordered(0x77, 0x88, Some([7; 10])), named),
        (View::Placed(false, [1; 14], placed(1)), None),
        (View::Placed(true, [1; 14], placed(1)), None),
    ];
    for (view, named) in views {
        assert!(plain_buffer(&view, None, named), "{view:?}");
        let record = record_of(view.clone(), None, named);
        // `resource_slot_scope` reads no resource for these: the facts answer.
        assert_eq!(super::super::resource_slot_scope(&record), SlotScope::Global, "{view:?}");
    }
}

#[test]
fn views_are_absent_only_between_two_non_texture_entries_with_the_switch_on() {
    let entries = [
        (DescriptorEntry::NULL, false),
        (buffer(0x1000), false),
        (buffer(0x2000), false),
        (typed(0x3000, 9), false),
        (texture(5), true),
        (texture(6), true),
    ];
    for &(old, old_texture) in &entries {
        for &(new, new_texture) in &entries {
            assert_eq!(views_absent(old, new, true), !old_texture && !new_texture, "{old:?} -> {new:?}");
            assert!(!views_absent(old, new, false), "{old:?} -> {new:?}");
        }
    }
}

#[test]
fn hot_answers_the_previous_key_and_asks_again_on_a_change() {
    for enabled in [false, true] {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(enabled));
        let mut map: HashMap<usize, u64> = (0..4).map(|k| (k, k as u64 * 100)).collect();
        let mut hot = Hot::<u64>::default();
        let (mut previous, mut misses, mut expected_misses) = (None, 0u64, 0u64);
        for _ in 0..4_000u64 {
            // Runs of one key, as a boundary's slots come by heap; new keys
            // now and then (an insert may move every value).
            let key = if rng.below(4) == 0 { rng.below(64) as usize } else { previous.unwrap_or(0) };
            if !enabled || previous != Some(key) { expected_misses += 1; }
            // SAFETY: `map` is reached only through `miss` below while `hot`
            // is used, and no returned reference outlives its step.
            let value = unsafe {
                hot.get(key, enabled, || {
                    misses += 1;
                    Some(map.entry(key).or_insert(key as u64 * 100))
                })
            }.expect("every key is present or inserted");
            *value += 1;
            previous = Some(key);
        }
        assert_eq!(misses, expected_misses, "enabled={enabled}");
        // Every increment landed in the map's own value.
        let total: u64 = map.iter().map(|(&k, &v)| v - k as u64 * 100).sum();
        assert_eq!(total, 4_000, "enabled={enabled}");
    }
}

#[test]
fn hot_remembers_nothing_a_failed_lookup_answered() {
    let mut map: HashMap<usize, u64> = HashMap::from([(1, 10)]);
    let mut hot = Hot::<u64>::default();
    let mut asked = 0;
    for key in [1, 2, 2, 1, 1] {
        // SAFETY: as above.
        let found = unsafe { hot.get(key, true, || { asked += 1; map.get_mut(&key) }) }.copied();
        assert_eq!(found, (key == 1).then_some(10));
    }
    // 1 (miss), 2 (miss, none), 2 (miss again: none was kept), 1 (miss), 1 (hit).
    assert_eq!(asked, 4);
}

/// The texture-side state of a heap's title slots that the depth and
/// writeback view skip depends on: the entries, and which slots hold a
/// depth or writeback view.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Slots {
    entries: BTreeMap<u32, DescriptorEntry>,
    depth: BTreeSet<u32>,
    writeback: BTreeSet<u32>,
    lookups: u64,
}

/// The texture views that have a depth or writeback view.
fn has_depth(id: u64) -> bool { id % 3 == 0 }
fn has_writeback(id: u64) -> bool { id % 4 == 0 }

impl Slots {
    fn entry(&self, slot: u32) -> DescriptorEntry {
        self.entries.get(&slot).copied().unwrap_or(DescriptorEntry::NULL)
    }

    /// `finish_write_record`'s entry write and view maps, the switch `on`.
    fn general_write(&mut self, slot: u32, entry: DescriptorEntry, on: bool) {
        let old = self.entry(slot);
        if old == entry { return; }
        self.entries.insert(slot, entry);
        if views_absent(old, entry, on) { return; }
        let id = texture_id(entry);
        self.lookups += 2;
        if id.is_some_and(has_depth) { self.depth.insert(slot); } else { self.depth.remove(&slot); }
        if id.is_some_and(has_writeback) { self.writeback.insert(slot); } else { self.writeback.remove(&slot); }
    }

    /// `pure_write`: a buffer entry, the views cleared as its slow path does.
    fn pure_write(&mut self, slot: u32, entry: DescriptorEntry) {
        assert!(texture_id(entry).is_none());
        self.entries.insert(slot, entry);
        self.depth.remove(&slot);
        self.writeback.remove(&slot);
    }

    /// Retirement, wrapper eviction, decommit: buffer entries nulled in place.
    fn null_buffers(&mut self, at_or_above: u64) {
        for entry in self.entries.values_mut() {
            if entry.gpu_va != 0 && entry.gpu_va >= at_or_above { *entry = DescriptorEntry::NULL; }
        }
    }

    /// `forget_heap_views`: a released texture's views leave every slot.
    fn forget(&mut self, id: u64) {
        let slots: Vec<u32> = self.entries.iter().filter(|(_, e)| texture_id(**e) == Some(id)).map(|(&s, _)| s).collect();
        for slot in slots {
            self.depth.remove(&slot);
            self.writeback.remove(&slot);
        }
    }

    /// The invariant the skip rests on: a slot with a view holds a texture.
    fn check(&self) {
        for slot in self.depth.iter().chain(&self.writeback) {
            assert!(texture_id(self.entry(*slot)).is_some(), "slot {slot} has a view over {:?}", self.entry(*slot));
        }
    }
}

#[test]
fn randomized_rewrites_leave_the_same_slots_with_the_view_skip_on() {
    for seed in 1..=64u64 {
        let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
        let (mut base, mut fast) = (Slots::default(), Slots::default());
        for _ in 0..2_000 {
            let slot = rng.below(24) as u32;
            match rng.below(10) {
                // General writes: buffer, typed buffer, NULL, texture (with and without views).
                0..=2 => {
                    let entry = buffer(0x1000 * (1 + rng.below(16)));
                    base.general_write(slot, entry, false);
                    fast.general_write(slot, entry, true);
                }
                3 => {
                    let entry = typed(0x1000 * (1 + rng.below(16)), 1 + rng.below(8));
                    base.general_write(slot, entry, false);
                    fast.general_write(slot, entry, true);
                }
                4 => {
                    base.general_write(slot, DescriptorEntry::NULL, false);
                    fast.general_write(slot, DescriptorEntry::NULL, true);
                }
                5 | 6 => {
                    let entry = texture(1 + rng.below(12));
                    base.general_write(slot, entry, false);
                    fast.general_write(slot, entry, true);
                }
                7 => {
                    let entry = buffer(0x1000 * (1 + rng.below(16)));
                    base.pure_write(slot, entry);
                    fast.pure_write(slot, entry);
                }
                8 => {
                    let at = 0x1000 * (1 + rng.below(16));
                    base.null_buffers(at);
                    fast.null_buffers(at);
                }
                _ => {
                    let id = 1 + rng.below(12);
                    base.forget(id);
                    fast.forget(id);
                }
            }
            base.check();
            fast.check();
            assert_eq!((&base.entries, &base.depth, &base.writeback), (&fast.entries, &fast.depth, &fast.writeback), "seed {seed}");
        }
        assert!(fast.lookups < base.lookups, "seed {seed}: the skip took no lookup out");
    }
}

#[test]
fn a_buffer_over_a_texture_slot_still_drops_its_views() {
    for on in [false, true] {
        let mut slots = Slots::default();
        // 12: both a depth and a writeback view.
        slots.general_write(4, texture(12), on);
        assert!(slots.depth.contains(&4) && slots.writeback.contains(&4));
        slots.general_write(4, buffer(0x4000), on);
        assert!(slots.depth.is_empty() && slots.writeback.is_empty(), "on={on}");
        // NULL over a texture, and a typed buffer over one.
        slots.general_write(5, texture(12), on);
        slots.general_write(5, DescriptorEntry::NULL, on);
        slots.general_write(6, texture(12), on);
        slots.general_write(6, typed(0x5000, 3), on);
        assert!(slots.depth.is_empty() && slots.writeback.is_empty(), "on={on}");
        slots.check();
    }
}
