use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use super::super::metal_deferred_ordinary_v3::StampPage;
use super::super::metal_fast_slots::{Fill, Lookup, Validity};
use super::super::metal_lockfree_facts::{SlotFact, SlotFactsTable};
use super::*;
use crate::descriptor::{SlotMemory, SlotScope};

const NULL_ENTRY: EntryWords = [0, 0, 0];

fn plain_entry(gpu_va: u64, bytes: u64) -> EntryWords {
    [gpu_va, 0, bytes]
}

fn typed_entry(gpu_va: u64, bytes: u64, tex_id: u64) -> EntryWords {
    [gpu_va, tex_id, bytes]
}

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
const BASE: u64 = 1 << 36;

#[derive(Clone, Debug, PartialEq, Eq)]
struct FakeBuffer {
    id: u32,
    gpu: u64,
}

struct FakeWorld {
    mem: RefCell<SlotMemory>,
    dead: RefCell<Vec<u32>>,
    version: u64,
}

impl FakeWorld {
    fn new(title: u64, wrappers: u64) -> Self {
        Self {
            mem: RefCell::new(SlotMemory { title, wrappers }),
            dead: RefCell::new(Vec::new()),
            version: 2,
        }
    }
}

impl Validity<FakeBuffer> for FakeWorld {
    type Version = u64;
    fn mapping(&self, _: u64, _: u64) -> Option<u64> {
        Some(self.version)
    }
    fn memory(&self, _: u64, _: u64) -> SlotMemory {
        *self.mem.borrow()
    }
    fn live(&self, buffer: &FakeBuffer) -> bool {
        !self.dead.borrow().contains(&buffer.id)
    }
}

fn make_fill(base: u64, id: u32, mem: SlotMemory) -> Fill<FakeBuffer> {
    let check = (base, base + 2 * MIB);
    Fill::new(
        base + 64 * KIB,
        256,
        FakeBuffer { id, gpu: 0x9000_0000 + u64::from(id) * MIB },
        64 * KIB,
        2 * MIB,
        check,
        mem,
        false,
    )
    .unwrap()
    .with_direct(true)
}

#[test]
fn mode_parsing_defaults_off_and_supports_on_and_shadow() {
    assert_eq!(mode_for(None), Mode::Off);
    assert_eq!(mode_for(Some("")), Mode::Off);
    assert_eq!(mode_for(Some("0")), Mode::Off);
    assert_eq!(mode_for(Some("off")), Mode::Off);
    assert_eq!(mode_for(Some("OFF")), Mode::Off);
    assert_eq!(mode_for(Some("false")), Mode::Off);
    assert_eq!(mode_for(Some("bogus")), Mode::Off);
    assert_eq!(mode_for(Some("1")), Mode::On);
    assert_eq!(mode_for(Some("on")), Mode::On);
    assert_eq!(mode_for(Some("ON")), Mode::On);
    assert_eq!(mode_for(Some(" true ")), Mode::On);
    assert_eq!(mode_for(Some("shadow")), Mode::Shadow);
    assert_eq!(mode_for(Some(" SHADOW ")), Mode::Shadow);
}

#[test]
fn persistent_windows_persist_across_boundaries_and_invalidate_on_every_epoch() {
    let world = FakeWorld::new(10, 20);
    let base_epochs = WindowEpochs {
        title_memory_gen: 1,
        wrapper_gen: 2,
        allocation_gen: 3,
        pool_retires: 4,
    };
    let mut pw = PersistentWindows::<FakeBuffer>::with_cap(16);

    // Boundary 1: cold miss -> fill -> return.
    let (mut w, r, dropped) = pw.take_for_boundary(base_epochs, false);
    assert!(dropped.is_empty());
    w.fill(make_fill(BASE, 1, *world.mem.borrow()));
    let outcome = pw.return_after_boundary(w, r, base_epochs, false, |_, _| Some(10));
    assert!(outcome.to_touch.is_empty());
    assert!(outcome.dropped.is_empty());
    assert_eq!(pw.len(), 1);

    // Boundary 2: same epochs -> warm hit!
    let (mut w, r, dropped) = pw.take_for_boundary(base_epochs, false);
    assert!(dropped.is_empty());
    match w.lookup(BASE + 128 * KIB, 256, &world) {
        Lookup::Hit(hit) => {
            assert_eq!(hit.buffer.id, 1);
            assert_eq!(hit.offset, 128 * KIB);
            assert!(hit.direct);
        }
        other => panic!("expected warm hit across boundary, got {other:?}"),
    }
    let _ = pw.return_after_boundary(w, r, base_epochs, false, |_, _| Some(10));
    assert_eq!(pw.len(), 1);

    // Every single provenance epoch bump must invalidate with zero stale returns.
    let bumped_cases = [
        WindowEpochs { title_memory_gen: 2, ..base_epochs },
        WindowEpochs { wrapper_gen: 3, ..base_epochs },
        WindowEpochs { allocation_gen: 4, ..base_epochs },
        WindowEpochs { pool_retires: 5, ..base_epochs },
    ];
    for bumped in bumped_cases {
        // Re-populate under base_epochs.
        let (mut w, r, _) = pw.take_for_boundary(base_epochs, false);
        w.fill(make_fill(BASE, 1, *world.mem.borrow()));
        let _ = pw.return_after_boundary(w, r, base_epochs, false, |_, _| Some(10));
        assert_eq!(pw.len(), 1);

        // Next boundary sees bumped epoch -> must drop and return Miss.
        let (mut w, r, dropped) = pw.take_for_boundary(bumped, false);
        assert_eq!(dropped.len(), 1, "bumped {bumped:?} must drop old buffer");
        assert_eq!(w.lookup(BASE + 128 * KIB, 256, &world), Lookup::Miss);
        let _ = pw.return_after_boundary(w, r, bumped, false, |_, _| Some(10));
        assert_eq!(pw.len(), 0);
    }

    // VRAM pressure / shutdown (`force_clear = true`) drops immediately WITHOUT touching.
    let (mut w, r, _) = pw.take_for_boundary(base_epochs, false);
    w.fill(make_fill(BASE, 7, *world.mem.borrow()));
    let outcome = pw.return_after_boundary(w, r, base_epochs, true, |_, _| Some(10));
    assert!(outcome.to_touch.is_empty(), "force_clear must NEVER touch dropped buffers");
    assert_eq!(outcome.dropped.len(), 1);
    assert_eq!(pw.len(), 0);
    assert_eq!(pw.epochs(), None);

    // Mid-boundary epoch move drops on return_after_boundary WITHOUT touching.
    let (mut w, r, _) = pw.take_for_boundary(base_epochs, false);
    w.fill(make_fill(BASE, 8, *world.mem.borrow()));
    let moved = WindowEpochs { wrapper_gen: base_epochs.wrapper_gen + 1, ..base_epochs };
    let outcome = pw.return_after_boundary(w, r, moved, false, |_, _| Some(10));
    assert!(outcome.to_touch.is_empty(), "epoch move must NEVER touch dropped buffers");
    assert_eq!(outcome.dropped.len(), 1);
    assert_eq!(pw.len(), 0);
}

#[test]
fn persistent_windows_only_touch_hit_windows_and_evict_idle_without_touch() {
    let world = FakeWorld::new(1, 1);
    let epochs = WindowEpochs { title_memory_gen: 1, wrapper_gen: 1, allocation_gen: 1, pool_retires: 1 };
    let mut pw = PersistentWindows::<FakeBuffer>::with_cap(8);

    // Fill window 1 (active) and window 2 (idle).
    let base_active = BASE;
    let base_idle = BASE + 16 * MIB;
    let (mut w, r, _) = pw.take_for_boundary(epochs, false);
    w.fill(make_fill(base_active, 1, *world.mem.borrow()));
    w.fill(make_fill(base_idle, 2, *world.mem.borrow()));
    let outcome = pw.return_after_boundary(w, r, epochs, false, |_, _| Some(1));
    assert!(outcome.to_touch.is_empty());
    assert!(outcome.dropped.is_empty());
    assert_eq!(pw.len(), 2);

    // Run IDLE_WINDOW_BOUNDARIES - 1 more boundaries, hitting ONLY window 1.
    let mut touched_ids = Vec::new();
    let mut dropped_ids = Vec::new();
    for _ in 1..IDLE_WINDOW_BOUNDARIES {
        let (mut w, r, _) = pw.take_for_boundary(epochs, false);
        assert!(matches!(w.lookup(base_active + 128 * KIB, 256, &world), Lookup::Hit(_)));
        let outcome = pw.return_after_boundary(w, r, epochs, false, |_, _| Some(1));
        touched_ids.extend(outcome.to_touch.iter().map(|b| b.id));
        dropped_ids.extend(outcome.dropped.iter().map(|b| b.id));
    }
    // Window 1 (active) was touched at TOUCH_INTERVAL; window 2 (idle) was NEVER touched and was evicted!
    assert_eq!(touched_ids, vec![1], "ONLY hit windows may be LRU-touched");
    assert_eq!(dropped_ids, vec![2], "idle window must drop proactively by IDLE_WINDOW_BOUNDARIES");
    assert_eq!(pw.len(), 1, "active window stays warm while idle window is released");

    // Reaching cap clears cleanly WITHOUT touching dropped windows.
    let (mut w, r, _) = pw.take_for_boundary(epochs, false);
    for i in 1..8u32 {
        w.fill(make_fill(BASE + u64::from(i) * 4 * MIB, i + 10, *world.mem.borrow()));
    }
    assert_eq!(w.len(), 8);
    let outcome = pw.return_after_boundary(w, r, epochs, false, |_, _| Some(1));
    assert!(outcome.to_touch.is_empty(), "cap clear must NEVER touch dropped buffers");
    assert_eq!(outcome.dropped.len(), 8);
    assert_eq!(pw.len(), 0);
}

#[test]
fn persistent_windows_pressure_clear_before_reclaim_unblocks_all_wrappers_200_boundaries() {
    // Reproduces Fable 5.2's 200-boundary pressure scenario:
    // 8 wrappers owned by Chunks (Arc strong_count == 1 when unreferenced elsewhere;
    // has_other_references() == Arc::strong_count(&buf) > 1).
    let mem = SlotMemory { title: 1, wrappers: 1 };
    let epochs = WindowEpochs { title_memory_gen: 1, wrapper_gen: 1, allocation_gen: 1, pool_retires: 1 };
    let mut pw = PersistentWindows::<Arc<u32>>::with_cap(64);
    let wrappers: Vec<Arc<u32>> = (0..8u32).map(Arc::new).collect();

    for boundary in 0..200u32 {
        // Fill all 8 wrappers into both FastWindows and RadixWindows.
        let (mut w, mut r, _) = pw.take_for_boundary(epochs, false);
        for (i, buf) in wrappers.iter().enumerate() {
            let base = BASE + (i as u64) * 4 * MIB;
            let fill = Fill::new(
                base + 64 * KIB,
                256,
                Arc::clone(buf),
                64 * KIB,
                2 * MIB,
                (base, base + 2 * MIB),
                mem,
                false,
            )
            .unwrap()
            .with_direct(true);
            let restarted = w.fill(fill.clone());
            r.follow(fill, Some(1), restarted);
        }
        let _ = pw.return_after_boundary(w, r, epochs, false, |_, _| Some(1));
        // While cached (no pressure yet), PersistentWindows + RadixWindows hold clones.
        assert!(wrappers.iter().all(|b| Arc::strong_count(b) > 1));

        // Pressure arrives at reclaim_wrapped_at_boundary BEFORE has_evictable / evict_lru:
        // clearing PersistentWindows drops ALL clones (both FastWindows and RadixWindows)
        // immediately, so has_other_references() == false for 8/8 wrappers on boundary 1!
        let dropped = pw.clear();
        drop(dropped);
        let stuck = wrappers.iter().filter(|b| Arc::strong_count(b) > 1).count();
        assert_eq!(stuck, 0, "boundary {boundary}: 0/8 wrappers may remain stuck under pressure");
        let has_evictable = wrappers.iter().any(|b| Arc::strong_count(b) == 1);
        assert!(has_evictable, "boundary {boundary}: has_evictable must be true immediately");
    }
}

#[test]
fn typed_mirror_invalidates_on_evict_gen_and_caps_memory() {
    let mut mirror = TypedMirror::with_cap(4);
    let backend_a = 0x1000usize;
    let backend_b = 0x2000usize;
    let k1 = (0x5000_0000, 1024, 41);
    let e1 = typed_entry(0x5000_0000, 1024, 0xaaaa_1111);

    // Miss -> insert -> hit under gen=1.
    assert_eq!(mirror.get(backend_a, 1, k1), None);
    assert!(mirror.insert(backend_a, 1, 1, k1, e1));
    assert_eq!(mirror.get(backend_a, 1, k1), Some(e1));

    // Eviction bumps gen 1 -> 2: mirror must clear and return None (zero stale handles).
    assert_eq!(mirror.get(backend_a, 2, k1), None);
    assert_eq!(mirror.len(), 0);

    // Concurrent eviction during locked read (gen_before != gen_after) refuses insert.
    assert!(!mirror.insert(backend_a, 2, 3, k1, e1));
    assert_eq!(mirror.get(backend_a, 3, k1), None);
    assert_eq!(mirror.evict_gen(), 3);

    // Multi-backend isolation on same thread.
    assert!(mirror.insert(backend_a, 3, 3, k1, e1));
    assert_eq!(mirror.get(backend_b, 3, k1), None);
    assert_eq!(mirror.len(), 0);

    // Bounded capacity cap prevents unbounded growth.
    for i in 0..10u64 {
        let key = (0x6000_0000 + i * 256, 256, 41);
        let entry = typed_entry(key.0, 256, 0xbb00 + i);
        assert!(mirror.insert(backend_a, 3, 3, key, entry));
        assert!(mirror.len() <= 4);
    }
}

#[test]
fn typed_mirror_concurrent_eviction_never_returns_stale_handle() {
    let canonical = Arc::new(Mutex::new(HashMap::<(u64, u64, u32), EntryWords>::new()));
    let evict_gen = Arc::new(AtomicU64::new(1));
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // Seed initial entries.
    {
        let mut map = canonical.lock().unwrap();
        for i in 0..16u64 {
            let key = (0x8000_0000 + i * 512, 512, 41);
            map.insert(key, typed_entry(key.0, 512, 1000 + i));
        }
    }

    let c_evict = Arc::clone(&canonical);
    let g_evict = Arc::clone(&evict_gen);
    let d_evict = Arc::clone(&done);
    let evictor = thread::spawn(move || {
        for round in 1..=200u64 {
            let mut map = c_evict.lock().unwrap();
            let key = (0x8000_0000 + (round % 16) * 512, 512, 41);
            map.remove(&key);
            // Bump evict_gen BEFORE releasing canonical lock (exact protocol).
            g_evict.fetch_add(1, Ordering::Release);
            drop(map);
            // Re-insert with a new texture_view_id.
            let mut map = c_evict.lock().unwrap();
            map.insert(key, typed_entry(key.0, 512, 10_000 + round * 16 + (round % 16)));
        }
        d_evict.store(true, Ordering::Release);
    });

    // Submit-thread simulation holding HeapsGuard-equivalent synchronization:
    // check mirror under Acquire load of evict_gen; verify against canonical
    // when gen didn't move.
    let mut mirror = TypedMirror::default();
    let backend_id = 0xdead_beefusize;
    let mut checks = 0u64;
    while !done.load(Ordering::Acquire) || checks < 500 {
        for i in 0..16u64 {
            let key = (0x8000_0000 + i * 512, 512, 41);
            let gb = evict_gen.load(Ordering::Acquire);
            if let Some(mirrored) = mirror.get(backend_id, gb, key) {
                // Verify: if evict_gen has not moved, canonical MUST still hold exact entry!
                let map = canonical.lock().unwrap();
                let ga = evict_gen.load(Ordering::Acquire);
                if gb == ga {
                    assert_eq!(map.get(&key).copied(), Some(mirrored), "stale mirror hit detected");
                }
            } else {
                let entry = canonical.lock().unwrap().get(&key).copied();
                let ga = evict_gen.load(Ordering::Acquire);
                if let Some(entry) = entry {
                    mirror.insert(backend_id, gb, ga, key, entry);
                }
            }
            checks += 1;
        }
    }
    evictor.join().unwrap();
}

#[test]
fn fast_direct_eligible_rejects_textures_nulls_and_all_dirty_side_tables() {
    let null = NULL_ENTRY;
    let plain = plain_entry(0x1_0000, 256);
    let typed = typed_entry(0x2_0000, 512, 0x99);
    let tex: EntryWords = [0, 0x77, 0];
    let clean = FastDirectSideTables::default();

    // Clean transitions: null/plain/typed -> plain/typed.
    for old in [null, plain, typed] {
        for new in [plain, typed] {
            assert!(fast_direct_eligible(old, new, &clean));
        }
    }
    // Rejects texture old entry, NULL/texture new entry, and every single dirty side table
    // (including restored texture_key, depth_view, and writeback_view checks).
    assert!(!fast_direct_eligible(tex, plain, &clean));
    assert!(!fast_direct_eligible(plain, null, &clean));
    assert!(!fast_direct_eligible(plain, tex, &clean));
    let dirty_cases = [
        FastDirectSideTables { in_encoded_records: true, ..clean },
        FastDirectSideTables { has_texture_key: true, ..clean },
        FastDirectSideTables { has_depth_view: true, ..clean },
        FastDirectSideTables { has_writeback_view: true, ..clean },
        FastDirectSideTables { has_provisional: true, ..clean },
        FastDirectSideTables { has_provisional_token: true, ..clean },
        FastDirectSideTables { has_evicted: true, ..clean },
        FastDirectSideTables { has_texture_retry: true, ..clean },
        FastDirectSideTables { has_alias: true, ..clean },
    ];
    for side in dirty_cases {
        assert!(!fast_direct_eligible(plain, plain, &side), "must reject dirty side table {side:?}");
    }
}

#[test]
fn revalidate_pre_resolved_detects_every_race_class() {
    let epochs = WindowEpochs { title_memory_gen: 10, wrapper_gen: 20, allocation_gen: 30, pool_retires: 40 };
    let mem = SlotMemory { title: 100, wrappers: 200 };
    let pre_typed = PreResolvedMeta {
        heap_ptr: 0x1000,
        index: 7,
        handle: 0x42,
        key: [1, 2],
        entry: typed_entry(0x9000, 256, 0x555),
        va: BASE,
        bytes: 256,
        table: (BASE, 256),
        uav: false,
        cut: false,
        is_typed: true,
        check: (BASE, BASE + 2 * MIB),
        window_memory: mem,
        window_epochs: epochs,
        typed_gen: Some(5),
    };

    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 2]), true, epochs, mem, 5, false, false),
        RevalidateResult::Valid
    );
    // Title mutated slot key between off-lock and HeapsGuard.
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 3]), true, epochs, mem, 5, false, false),
        RevalidateResult::RacedKey
    );
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, None, true, epochs, mem, 5, false, false),
        RevalidateResult::RacedKey
    );
    // Record died.
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 2]), false, epochs, mem, 5, false, false),
        RevalidateResult::RacedDeadRecord
    );
    // Each provenance epoch bump.
    for moved in [
        WindowEpochs { title_memory_gen: 11, ..epochs },
        WindowEpochs { wrapper_gen: 21, ..epochs },
        WindowEpochs { allocation_gen: 31, ..epochs },
        WindowEpochs { pool_retires: 41, ..epochs },
    ] {
        assert_eq!(
            revalidate_pre_resolved(&pre_typed, Some([1, 2]), true, moved, mem, 5, false, false),
            RevalidateResult::RacedWindowEpoch
        );
    }
    // Range SlotMemory changed.
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 2]), true, epochs, SlotMemory { title: 101, wrappers: 200 }, 5, false, false),
        RevalidateResult::RacedSlotMemory
    );
    // typed_evict_gen bumped for typed view -> RacedTypedEvict; plain buffer ignores typed_evict_gen.
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 2]), true, epochs, mem, 6, false, false),
        RevalidateResult::RacedTypedEvict
    );
    let pre_plain = PreResolvedMeta { is_typed: false, typed_gen: None, ..pre_typed };
    assert_eq!(
        revalidate_pre_resolved(&pre_plain, Some([1, 2]), true, epochs, mem, 6, false, false),
        RevalidateResult::Valid
    );
    // Encoded as texture this boundary.
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 2]), true, epochs, mem, 5, true, false),
        RevalidateResult::RacedEncodedTexture
    );
    // Pool stamp owns slot.
    assert_eq!(
        revalidate_pre_resolved(&pre_typed, Some([1, 2]), true, epochs, mem, 5, false, true),
        RevalidateResult::RacedPoolStamp
    );
}

#[test]
fn revalidate_plain_direct_slot_rejects_epoch_and_slot_memory_races() {
    // Kills the two surviving mutants Fable 5.2 identified:
    // 1. Plain (non-typed) Direct slot failing WindowEpochs revalidation MUST NOT commit.
    // 2. Plain (non-typed) Direct slot failing SlotMemory::for_range revalidation MUST NOT commit.
    let epochs = WindowEpochs { title_memory_gen: 10, wrapper_gen: 20, allocation_gen: 30, pool_retires: 40 };
    let mem = SlotMemory { title: 100, wrappers: 200 };
    let pre_plain = PreResolvedMeta {
        heap_ptr: 0x1000,
        index: 12,
        handle: 0x99,
        key: [7, 8],
        entry: plain_entry(0xdead_0000, 256),
        va: BASE,
        bytes: 256,
        table: (BASE, 256),
        uav: false,
        cut: false,
        is_typed: false,
        check: (BASE, BASE + 2 * MIB),
        window_memory: mem,
        window_epochs: epochs,
        typed_gen: None,
    };

    // Baseline valid plain Direct slot.
    assert_eq!(
        revalidate_pre_resolved(&pre_plain, Some([7, 8]), true, epochs, mem, 999, false, false),
        RevalidateResult::Valid
    );

    // Every single WindowEpochs field bump MUST reject a plain Direct slot!
    for moved in [
        WindowEpochs { title_memory_gen: 11, ..epochs },
        WindowEpochs { wrapper_gen: 21, ..epochs },
        WindowEpochs { allocation_gen: 31, ..epochs },
        WindowEpochs { pool_retires: 41, ..epochs },
    ] {
        let verdict = revalidate_pre_resolved(&pre_plain, Some([7, 8]), true, moved, mem, 1, false, false);
        assert_eq!(verdict, RevalidateResult::RacedWindowEpoch, "plain Direct slot must reject moved epoch {moved:?}");
        assert_ne!(verdict, RevalidateResult::Valid);
    }

    // Both SlotMemory::for_range fields (`title` and `wrappers`) MUST reject a plain Direct slot!
    for moved_mem in [
        SlotMemory { title: 101, wrappers: 200 },
        SlotMemory { title: 100, wrappers: 201 },
    ] {
        let verdict = revalidate_pre_resolved(&pre_plain, Some([7, 8]), true, epochs, moved_mem, 1, false, false);
        assert_eq!(verdict, RevalidateResult::RacedSlotMemory, "plain Direct slot must reject moved SlotMemory {moved_mem:?}");
        assert_ne!(verdict, RevalidateResult::Valid);
    }
}

#[test]
fn fast_direct_writer_and_offlock_parity_across_all_slot_transitions() {
    // Exercises fast_direct_eligible + side-table decision logic + off-lock
    // revalidation across every old-slot transition (Texture, BufferPool,
    // Direct, Typed, Null, Depth/Writeback/TextureKey) and verifies 100%
    // parity with LOCKFREE_FACTS (`SlotFactsTable`) and DEFERRED_ORDINARY_V3
    // (`StampPage::lined`).
    #[derive(Clone, Copy)]
    enum OldKind {
        Null,
        Direct,
        Typed,
        Texture,
        BufferPool,
        DepthView,
        WritebackView,
        TextureKeyResidue,
    }

    let cases: &[(OldKind, bool, bool, bool, bool)] = &[
        // (old_kind, is_typed_new, race_epoch, race_mem, expect_fast_commit)
        (OldKind::Null, false, false, false, true),
        (OldKind::Null, true, false, false, true),
        (OldKind::Direct, false, false, false, true),
        (OldKind::Direct, true, false, false, true),
        (OldKind::Typed, false, false, false, true),
        (OldKind::Typed, true, false, false, true),
        (OldKind::Texture, false, false, false, false),
        (OldKind::BufferPool, false, false, false, false),
        (OldKind::DepthView, false, false, false, false),
        (OldKind::WritebackView, false, false, false, false),
        (OldKind::TextureKeyResidue, false, false, false, false),
        // Plain Direct slot racing WindowEpochs or SlotMemory -> MUST fall back!
        (OldKind::Direct, false, true, false, false),
        (OldKind::Direct, false, false, true, false),
    ];

    let n = cases.len();
    let facts_v4 = SlotFactsTable::new(0x3000, 1, n as u32, n as u32, false);
    let facts_ref = SlotFactsTable::new(0x3000, 1, n as u32, n as u32, false);
    let page_v4 = StampPage::new(n, true);
    let page_ref = StampPage::new(n, false);

    let epochs = WindowEpochs { title_memory_gen: 7, wrapper_gen: 8, allocation_gen: 9, pool_retires: 10 };
    let mem = SlotMemory { title: 70, wrappers: 80 };
    let scope = SlotScope::Range(BASE, 2 * MIB, mem);

    let mut entries_v4 = vec![NULL_ENTRY; n];
    let mut entries_ref = vec![NULL_ENTRY; n];
    let mut handled = vec![false; n];
    let mut side_tables_cleared_on_fallback = vec![false; n];

    for (idx, &(old_kind, is_typed_new, race_epoch, race_mem, expect_fast_commit)) in cases.iter().enumerate() {
        let slot = idx as u32;
        let old_entry = match old_kind {
            OldKind::Null => NULL_ENTRY,
            OldKind::Direct | OldKind::BufferPool | OldKind::DepthView | OldKind::WritebackView | OldKind::TextureKeyResidue => {
                plain_entry(0x0100_0000 + u64::from(slot) * 256, 256)
            }
            OldKind::Typed => typed_entry(0x0200_0000 + u64::from(slot) * 256, 256, 0x333),
            OldKind::Texture => [0, 0x7777, 0],
        };
        entries_v4[idx] = old_entry;
        entries_ref[idx] = old_entry;

        let side = FastDirectSideTables {
            has_texture_key: matches!(old_kind, OldKind::Texture | OldKind::TextureKeyResidue),
            has_depth_view: matches!(old_kind, OldKind::DepthView),
            has_writeback_view: matches!(old_kind, OldKind::WritebackView),
            has_alias: matches!(old_kind, OldKind::BufferPool),
            ..FastDirectSideTables::default()
        };
        let is_pool_stamp = matches!(old_kind, OldKind::BufferPool);

        let key = [100 + slot, 1];
        let pre_entry = if is_typed_new {
            typed_entry(0x1000_0000 + u64::from(slot) * 256, 256, 0x5000 + u64::from(slot))
        } else {
            plain_entry(0x2000_0000 + u64::from(slot) * 256, 256)
        };
        // If raced, the reference path resolves a fresher GPU VA!
        let live_entry = if race_epoch || race_mem {
            plain_entry(0x3000_0000 + u64::from(slot) * 256, 256)
        } else {
            pre_entry
        };

        let pre = PreResolvedMeta {
            heap_ptr: 0x3000,
            index: slot,
            handle: u64::from(slot),
            key,
            entry: pre_entry,
            va: BASE + u64::from(slot) * 256,
            bytes: 256,
            table: (BASE + u64::from(slot) * 256, 256),
            uav: false,
            cut: false,
            is_typed: is_typed_new,
            check: (BASE, BASE + 2 * MIB),
            window_memory: mem,
            window_epochs: epochs,
            typed_gen: is_typed_new.then_some(1),
        };

        let cur_epochs = if race_epoch {
            WindowEpochs { wrapper_gen: epochs.wrapper_gen + 1, ..epochs }
        } else {
            epochs
        };
        let cur_mem = if race_mem {
            SlotMemory { title: mem.title + 1, ..mem }
        } else {
            mem
        };

        // Reference path always writes live_entry + clears side tables + updates facts & stamps.
        entries_ref[idx] = live_entry;
        facts_ref.mark(slot);
        page_ref[idx].publish_scoped(key, 1, Some(cur_mem), scope);

        // V4 path: revalidate -> fast_direct_eligible -> fast commit or fallback.
        let verdict = revalidate_pre_resolved(&pre, Some(key), true, cur_epochs, cur_mem, 1, false, is_pool_stamp);
        let fast_committed = verdict == RevalidateResult::Valid && fast_direct_eligible(entries_v4[idx], pre.entry, &side);
        assert_eq!(fast_committed, expect_fast_commit, "slot {slot} fast_committed mismatch");

        if fast_committed {
            entries_v4[idx] = pre.entry;
            facts_v4.mark(slot);
            page_v4[idx].publish_scoped(pre.key, 1, Some(cur_mem), scope);
            handled[idx] = true;
        } else {
            // Fallback path runs full writer (clears side tables + resolves live_entry).
            side_tables_cleared_on_fallback[idx] = true;
            entries_v4[idx] = live_entry;
            facts_v4.mark(slot);
            page_v4[idx].publish_scoped(key, 1, Some(cur_mem), scope);
        }
    }

    // Verify SkipHandled iterator skips ONLY fast-committed slots.
    let remaining_filtered: Vec<usize> = SkipHandled::Filtered {
        inner: 0..n,
        handled: &handled,
        idx: 0,
    }
    .collect();
    let expected_remaining: Vec<usize> = (0..n).filter(|&i| !handled[i]).collect();
    assert_eq!(remaining_filtered, expected_remaining);
    let all_unfiltered: Vec<usize> = SkipHandled::All(0..n).collect();
    assert_eq!(all_unfiltered, (0..n).collect::<Vec<_>>());

    // Flush SlotFactsTable and verify 100% parity with reference path.
    facts_v4.close(|s| {
        let e = entries_v4[s as usize];
        SlotFact { gpu_va: e[0], metadata: e[2], key: Some([100 + s, 1]), gpu_pool: false, is_pool_key: false, is_null_entry: false }
    });
    facts_ref.close(|s| {
        let e = entries_ref[s as usize];
        SlotFact { gpu_va: e[0], metadata: e[2], key: Some([100 + s, 1]), gpu_pool: false, is_pool_key: false, is_null_entry: false }
    });

    assert_eq!(entries_v4, entries_ref);
    for idx in 0..n {
        let slot = idx as u32;
        assert_eq!(facts_v4.read(slot), facts_ref.read(slot), "SlotFacts parity mismatch at slot {slot}");
        assert_eq!(
            page_v4[idx].holds_scoped([100 + slot, 1], || 1),
            page_ref[idx].holds_scoped([100 + slot, 1], || 1),
            "StampPage parity mismatch at slot {slot}"
        );
        if !handled[idx] {
            assert!(side_tables_cleared_on_fallback[idx]);
        }
    }
}

#[test]
fn w12_259b_radix_reindexes_surviving_windows_after_idle_prune_and_tracks_hits_without_btree() {
    let world = FakeWorld::new(7, 1);
    let epochs = WindowEpochs { title_memory_gen: 1, wrapper_gen: 1, allocation_gen: 1, pool_retires: 1 };
    let mut pw = PersistentWindows::<FakeBuffer>::with_cap(8);

    let base_active = BASE;
    let base_idle = BASE + 16 * MIB;
    let (mut w, mut r, _) = pw.take_for_boundary(epochs, false);
    let f_active = make_fill(base_active, 1, *world.mem.borrow());
    let f_idle = make_fill(base_idle, 2, *world.mem.borrow());
    let restarted = w.fill(f_active.clone());
    r.follow(f_active, world.mapping(0, 0), restarted);
    let restarted = w.fill(f_idle.clone());
    r.follow(f_idle, world.mapping(0, 0), restarted);
    let _ = pw.return_after_boundary(w, r, epochs, false, |at, len| world.mapping(at, len));
    assert_eq!(pw.len(), 2);

    // Hit ONLY window 1 via RadixWindows::lookup (never calling FastWindows::lookup or mark_hit!).
    let mut dropped_ids = Vec::new();
    let mut touched_ids = Vec::new();
    for _ in 1..IDLE_WINDOW_BOUNDARIES {
        let (w, mut r, _) = pw.take_for_boundary(epochs, false);
        assert!(
            matches!(r.lookup(base_active + 128 * KIB, 256, &world), Lookup::Hit(hit) if hit.buffer.id == 1),
            "active window must hit FAST_RADIX"
        );
        let outcome = pw.return_after_boundary(w, r, epochs, false, |at, len| world.mapping(at, len));
        dropped_ids.extend(outcome.dropped.iter().map(|b| b.id));
        touched_ids.extend(outcome.to_touch.iter().map(|b| b.id));
    }
    // Window 2 was idle-pruned; window 1 stayed alive and was touched via radix hit sync!
    assert_eq!(dropped_ids, vec![2], "idle window 2 must be dropped");
    assert_eq!(touched_ids, vec![1], "radix-hit window 1 must be LRU-touched");
    assert_eq!(pw.len(), 1);

    // After idle-prune on boundary 32, surviving window 1 MUST STILL HIT FAST_RADIX!
    let (_w, mut r, _) = pw.take_for_boundary(epochs, false);
    assert!(
        matches!(r.lookup(base_active + 256 * KIB, 256, &world), Lookup::Hit(hit) if hit.buffer.id == 1),
        "surviving window 1 must remain indexed in FAST_RADIX after idle-prune"
    );
    assert_eq!(
        r.lookup(base_idle + 128 * KIB, 256, &world),
        Lookup::Miss,
        "pruned idle window 2 must NOT remain in FAST_RADIX"
    );
}

#[test]
fn w12_259b_fast_windows_single_descent_lookup_marks_hit_and_drops_stale() {
    let world = FakeWorld::new(10, 20);
    let mut w = FastWindows::<FakeBuffer>::default();
    let f1 = make_fill(BASE, 1, *world.mem.borrow());
    let f2 = make_fill(BASE + 16 * MIB, 2, *world.mem.borrow());
    w.fill(f1);
    w.fill(f2);

    // Single-descent lookup hits window 1 and marks it hit; window 2 untouched.
    assert!(matches!(w.lookup(BASE + 64 * KIB, 256, &world), Lookup::Hit(h) if h.buffer.id == 1));
    let (to_touch, dropped) = w.end_boundary(1, true);
    assert_eq!(to_touch.iter().map(|b| b.id).collect::<Vec<_>>(), vec![1]);
    assert_eq!(dropped.iter().map(|b| b.id).collect::<Vec<_>>(), vec![2]);
    assert_eq!(w.len(), 1);

    // Stale window is removed cleanly on single-descent lookup.
    world.dead.borrow_mut().push(1);
    assert_eq!(w.lookup(BASE + 64 * KIB, 256, &world), Lookup::Stale);
    assert_eq!(w.len(), 0);
}

#[test]
fn w12_259b_plain_buffer_fast_writer_parity_across_transitions() {
    // Verify fast_direct_eligible admits clean plain/typed buffer transitions
    // (null -> buf, buf -> buf, buf -> typed, typed -> buf) and rejects every
    // texture-overwrite or dirty side-table transition.
    let null_entry = [0u64, 0, 0];
    let buf_entry = [0x1_0000_0000, 0, 256];
    let typed_entry = [0x1_0000_0000, 0x2000, 256 | (1u64 << 63)];
    let tex_entry = [0, 0x9999, 0x100];
    let clean = FastDirectSideTables::default();

    for (old, new) in [
        (null_entry, buf_entry),
        (buf_entry, buf_entry),
        (buf_entry, typed_entry),
        (typed_entry, buf_entry),
        (typed_entry, typed_entry),
    ] {
        assert!(fast_direct_eligible(old, new, &clean), "clean transition {old:?} -> {new:?} must be admitted");
    }
    assert!(!fast_direct_eligible(tex_entry, buf_entry, &clean), "texture -> buffer must reject");
    assert!(!fast_direct_eligible(buf_entry, null_entry, &clean), "buffer -> null must reject");
    assert!(!fast_direct_eligible(buf_entry, tex_entry, &clean), "buffer -> texture must reject");
}
