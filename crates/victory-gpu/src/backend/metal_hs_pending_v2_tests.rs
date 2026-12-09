use super::*;

#[test]
fn on_unless_zero() {
    assert_eq!(parse(None), Mode::On, "unset is on");
    assert_eq!(parse(Some("")), Mode::On, "empty is on");
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("true")), Mode::Off);
    assert_eq!(parse(Some("2")), Mode::Off);
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some(" on ")), Mode::On);
    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
}

#[test]
fn the_drain_is_off_without_the_active_pass() {
    for mode in [Mode::Off, Mode::On, Mode::Shadow] {
        assert_eq!(drain_mode(mode, false), Mode::Off);
        assert_eq!(drain_mode(mode, true), mode);
    }
}

#[test]
fn record_kinds() {
    assert_eq!(Kind::of(true, false), Kind::Constant);
    assert_eq!(Kind::of(false, true), Kind::Table);
    assert_eq!(Kind::of(false, false), Kind::Placed);
}

/// Every (mode, outcome, pin shadow): only a pool or pinned answer leaves
/// the general path, only `1` writes, shadow never writes, and a pinned
/// answer under `DIRECT_PIN=shadow` is never taken or compared.
#[test]
fn decisions() {
    let outcomes = [Outcome::NoView, Outcome::Pool, Outcome::Pinned]
        .into_iter()
        .chain(Fallback::ALL.into_iter().map(Outcome::Refused));
    for outcome in outcomes {
        for mode in [Mode::Off, Mode::On, Mode::Shadow] {
            for pin_shadow in [false, true] {
                let got = decide(mode, outcome, pin_shadow);
                let answered = matches!(outcome, Outcome::Pool) || (outcome == Outcome::Pinned && !pin_shadow);
                let want = match mode {
                    Mode::Off => Decision::General,
                    _ if !answered => Decision::General,
                    Mode::On => Decision::Take,
                    Mode::Shadow => Decision::Compare,
                };
                assert_eq!(got, want, "{mode:?} {outcome:?} pin_shadow={pin_shadow}");
            }
        }
    }
}

#[test]
fn counts_are_named_once_each() {
    let line = fields([0; COUNTS]);
    let names: Vec<_> = line.split(' ').map(|f| f.split('=').next().unwrap()).collect();
    let unique: std::collections::HashSet<_> = names.iter().collect();
    assert_eq!(names.len(), COUNTS);
    assert_eq!(unique.len(), COUNTS);
    assert_eq!(Count::PinnedDiffers as usize + 1, OWN);
    assert!(line.starts_with("looked_constant=0 looked_table=0 looked_placed=0 taken_constant=0"));
    assert!(line.contains("shadow_mismatch=0"));
    assert!(line.contains("left_no_heap=0"));
}

#[test]
fn the_tally_counts_by_kind() {
    let mut tally = Tally::default();
    tally.looked(Kind::Placed);
    tally.looked(Kind::Table);
    tally.taken(Kind::Placed, true);
    tally.taken(Kind::Constant, false);
    tally.refused(Fallback::Guest);
    assert_eq!(tally.get(Count::LookedPlaced), 1);
    assert_eq!(tally.get(Count::LookedTable), 1);
    assert_eq!(tally.get(Count::TakenPlaced), 1);
    assert_eq!(tally.get(Count::TakenConstant), 1);
    assert_eq!(tally.get(Count::TakenPinned), 1);
    let guest = Fallback::ALL.iter().position(|&f| f == Fallback::Guest).unwrap();
    assert_eq!(tally.counts[OWN + guest], 1);
}

/// Devbox model of the drain's per-slot work (`VICTORY_HSPV2_BENCH=1`,
/// release; skipped otherwise), over a Series S-like mix of pending slots:
/// pool alias buffer slots of every record kind (placed, table, constant:
/// the `not_constant` 75% the write-through never prepared) and texture
/// slots, which both arms leave to the general path.
///
/// The side tables, stamps and `SlotMemory` are the backend's own types;
/// the views lock, buffer facts, title memory registry and pool sections
/// are a mutex, maps and B-trees of the same shape (the real ones are
/// Windows-only). Base: the general path (view read and clone under the
/// lock, facts twice, view-same miss, encode with a registry read and a
/// section walk, full bookkeeping, view-same record). V2: the same view
/// read (the record the general path would read), the lean page and
/// section kept for the drain, the pass's write and its Pool stamp.
#[test]
fn bench_pending_v2() {
    use std::collections::{BTreeMap, HashMap};
    use std::hint::black_box;
    use std::sync::{Mutex, RwLock};
    use std::time::Instant;

    use crate::backend::metal_alias_slots::AliasSlots;
    use crate::backend::metal_memory::{ViewTables, Words};
    use crate::backend::metal_pure_slots::{PoolRanges, SlotBits};
    use crate::backend::metal_retire::GuestSlots;
    use crate::backend::metal_tex_evict::SlotKeys;
    use crate::backend::metal_view_same::{HeapViewSame, SlotViewEntry, ViewGuard};
    use crate::descriptor::{SlotMemory, SlotStamp, View};

    if std::env::var_os("VICTORY_HSPV2_BENCH").is_none_or(|v| v != "1") {
        return;
    }
    const HEAP: u32 = 65_536;
    const VIEWS: usize = 200_000;
    let env = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    // Pending slots per frame and the share of pool buffer slots (W12-130: ~450 pool-excluded of ~700-900).
    let per_frame = env("VICTORY_HSPV2_SLOTS", 900);
    let pool_pct = env("VICTORY_HSPV2_POOL_PCT", 75);
    let frames = env("VICTORY_HSPV2_FRAMES", 301);
    const POOL: u64 = 0x10_0000_0000;

    struct Heap {
        entries: Vec<[u64; 3]>,
        stamps: Vec<SlotStamp>,
        guest: GuestSlots,
        gpu: GuestSlots,
        pool: PoolRanges,
        pool_marked: SlotBits,
        tables: ViewTables,
        aliases: AliasSlots,
        texture_keys: SlotKeys,
        view_same: HeapViewSame,
    }
    let new_heap = || Heap {
        entries: vec![[0; 3]; HEAP as usize],
        stamps: (0..HEAP).map(|_| SlotStamp::default()).collect(),
        guest: GuestSlots::new(),
        gpu: GuestSlots::new(),
        pool: PoolRanges::default(),
        pool_marked: SlotBits::default(),
        tables: ViewTables::new(Words::owned(ViewTables::bytes(HEAP) / 4), HEAP),
        aliases: AliasSlots::default(),
        texture_keys: SlotKeys::default(),
        view_same: HeapViewSame::default(),
    };
    let views: RwLock<Vec<(View, u32)>> = RwLock::new((0..VIEWS).map(|i| (View::Shader(0x7000_0000 + i * 64, Some([i as u32; 10])), 1)).collect());
    let buffers: HashMap<usize, (usize, u64)> = (0..VIEWS).map(|i| (0x7000_0000 + i * 64, (0x2_0000_0000 + (i % 4096) * 4096, 4096))).collect();
    // Title memory registry (alias pages, 1 MiB each) and pool sections (16 MiB).
    let registry: RwLock<BTreeMap<u64, (u64, u64)>> = RwLock::new((0..4096u64).map(|i| (0x2_0000_0000 + i * (1 << 20), (0x2_0000_0000 + (i + 1) * (1 << 20), POOL + i * (1 << 20)))).collect());
    let sections: Mutex<BTreeMap<u64, u64>> = Mutex::new((0..256u64).map(|i| (POOL + i * (16 << 20), POOL + (i + 1) * (16 << 20))).collect());
    let textures: Mutex<HashMap<usize, u64>> = Mutex::new((0..VIEWS).map(|i| (i, i as u64 * 7)).collect());

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    // (slot, view, pool): distinct slots per frame; pool slots name few pages (rings).
    let mut slots_of = |frame: usize| -> Vec<(u32, usize, bool)> {
        let mut seen = std::collections::HashSet::new();
        let mut slots = Vec::with_capacity(per_frame);
        while slots.len() < per_frame {
            let index = (next() % u64::from(HEAP)) as u32;
            let pool = (next() % 100) < pool_pct as u64;
            if seen.insert(index) { slots.push((index, (next() as usize).wrapping_add(frame) % VIEWS, pool)); }
        }
        slots
    };
    let read_view = |view_i: usize| -> (View, Option<(usize, u64)>) {
        let views = views.read().unwrap();
        let (view, _) = &views[view_i];
        (view.clone(), buffers.get(&(0x7000_0000 + view_i * 64)).copied())
    };
    let alias_of = |data: u64| -> (u64, u64, u64) {
        let reg = registry.read().unwrap();
        let (&start, &(end, alias)) = reg.range(..=data).next_back().unwrap();
        (start, end, alias)
    };
    let section_of = |alias: u64| -> (u64, u64) {
        let sections = sections.lock().unwrap();
        sections.range(..=alias).next_back().map(|(&s, &e)| (s, e)).unwrap()
    };

    // Off: the general path, for every slot.
    let general = |heap: &mut Heap, index: u32, view_i: usize, pool: bool, generation: u32| {
        let key = [view_i as u32, generation];
        let (view, facts) = read_view(view_i);
        black_box(heap.view_same.get(index));
        black_box(buffers.get(&(0x7000_0000 + view_i * 64)));
        if !pool {
            let id = *textures.lock().unwrap().get(&view_i).unwrap();
            heap.texture_keys.rewrite(index, Some(key), true, false);
            heap.entries[index as usize] = [0, id, 1];
            heap.view_same.clear(index);
            return;
        }
        let (data, bytes) = facts.unwrap();
        let (start, _, alias) = alias_of(data as u64);
        let alias = alias + (data as u64 - start);
        black_box(section_of(alias));
        let memory = SlotMemory::for_range(alias, bytes);
        let entry = [alias, 0, bytes];
        heap.stamps[index as usize].invalidate();
        heap.guest.update(index, Some(((alias, alias + bytes), key)));
        heap.pool.set(index, None);
        heap.gpu.update(index, Some(((alias, alias + 1), key)));
        heap.tables.set_if_changed(index, alias, 16);
        heap.tables.set_min_lod(index, 0.0);
        heap.aliases.record(index, Some(key), None);
        heap.texture_keys.rewrite(index, Some(key), false, false);
        if heap.entries[index as usize] != entry { heap.entries[index as usize] = entry; }
        heap.view_same.set(index, SlotViewEntry {
            key, view, entry, table_as: (alias, 16), sampled_address: None, guest_range: Some((alias, alias + bytes)),
            guard: ViewGuard::Buffer { check_at: alias, check_len: bytes, memory, resource_buf: facts.map(|(d, w)| (0, d, w)), is_pool: true },
        });
    };
    let base = |heap: &mut Heap, slots: &[(u32, usize, bool)], generation: u32| {
        for &(index, view_i, pool) in slots { general(heap, index, view_i, pool, generation); }
    };
    // `1`: the record read once, the lean page and section kept for the drain.
    let v2 = |heap: &mut Heap, slots: &[(u32, usize, bool)], generation: u32| {
        let mut page: Option<(u64, u64, u64)> = None;
        let mut section: Option<(u64, u64)> = None;
        let mut refused: HashMap<[u32; 2], ()> = HashMap::new();
        for &(index, view_i, pool) in slots {
            let key = [view_i as u32, generation];
            if refused.contains_key(&key) { general(heap, index, view_i, pool, generation); continue; }
            let (view, facts) = read_view(view_i);
            black_box(&view);
            if !pool {
                refused.insert(key, ());
                // The general path reuses the record read here.
                let id = *textures.lock().unwrap().get(&view_i).unwrap();
                heap.texture_keys.rewrite(index, Some(key), true, false);
                heap.entries[index as usize] = [0, id, 1];
                heap.view_same.clear(index);
                continue;
            }
            let (data, bytes) = facts.unwrap();
            let data = data as u64;
            let before = SlotMemory::for_pool_range(data, bytes);
            let (start, _, alias) = match page.filter(|&(s, e, _)| s <= data && data + bytes <= e) {
                Some(found) => found,
                None => *page.insert(alias_of(data)),
            };
            let alias = alias + (data - start);
            let (s, _) = match section.filter(|&(s, e)| s <= alias && alias < e) {
                Some(found) => found,
                None => *section.insert(section_of(alias)),
            };
            let entry = [POOL + (alias - s), 0, bytes];
            if heap.guest.key(index).is_some() { heap.guest.update(index, None); }
            heap.pool.set(index, Some(((data, data + bytes), key)));
            if heap.gpu.key(index).is_some() { heap.gpu.update(index, None); }
            heap.pool_marked.set(index);
            heap.tables.set_if_changed(index, data, 16);
            heap.tables.set_min_lod_if_changed(index, 0.0);
            heap.aliases.record(index, Some(key), None);
            heap.texture_keys.rewrite(index, Some(key), false, false);
            if heap.entries[index as usize] != entry { heap.entries[index as usize] = entry; }
            heap.stamps[index as usize].publish(key, 1, Some(before));
            heap.view_same.clear(index);
        }
    };

    let (mut heap_base, mut heap_v2) = (new_heap(), new_heap());
    let (mut t_base, mut t_v2) = (Vec::new(), Vec::new());
    for frame in 0..frames {
        let slots = slots_of(frame);
        let generation = 2 + frame as u32;
        let mut run = |which: bool| {
            let started = Instant::now();
            if which { v2(&mut heap_v2, &slots, generation) } else { base(&mut heap_base, &slots, generation) }
            started.elapsed().as_nanos() as f64 / 1000.0
        };
        // Interleaved, alternating which goes first.
        let (a, b) = if frame % 2 == 0 { let a = run(false); (a, run(true)) } else { let b = run(true); (run(false), b) };
        if frame >= 20 { t_base.push(a); t_v2.push(b); }
    }
    let median = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    let (mb, mv) = (median(&mut t_base), median(&mut t_v2));
    println!("hspv2_bench slots/frame={per_frame} pool_pct={pool_pct} frames={} base_us={mb:.1} v2_us={mv:.1} ratio={:.2}x saved_us={:.1} per_slot_base_ns={:.0} per_slot_v2_ns={:.0}",
        t_base.len(), mb / mv, mb - mv, mb * 1000.0 / per_frame as f64, mv * 1000.0 / per_frame as f64);
}
