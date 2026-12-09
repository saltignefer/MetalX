//! W12-311 standalone benchmark + 100% byte-exact verification harness
//! (`encode_parallel_bench`, Host Linux + Windows MSVC `.exe`).
//!
//! Exercises the real production modules:
//! - `metal_e5_parallel_compute::{ForkJoinPool, PreEncodeSlot, SubmissionComputePreEncode}`
//! - `metal_lockfree_facts::{SlotFactsTable, RecordFacts, SlowRecordCell, record_facts_lockfree, record_facts_lockfree_v2}`
//! - `metal_ccs_hazards::{DispatchAccess, HazardFast, HazardWave, TextureExtent, ViewClass, ViewFacts}`
//! - `metal_e5_parallel_draw::{PreDrawSlot, PreDrawState, PreDrawStatus, DisjointRingPtr, assign_ring_offsets, compute_raster_bounds, PortablePassState, EncodedDrawPacket}`
//! - `metal_stage_dedup::{StageDedup, TopKind}`

use std::sync::Mutex;
use std::time::Instant;

use super::metal_ccs_hazards::{
    DispatchAccess, HazardFast, HazardWave, Kind as HazardKind, Origin, TextureExtent, TitleRange, ViewClass,
    ViewFacts, WaveDecision,
};
use super::metal_ccs_summary::BindingAccess;
use super::metal_e5_parallel_compute::{
    ForkJoinPool, MIN_DISPATCHES_FOR_PARALLEL, PreEncodeSlot, SubmissionComputePreEncode, V2_MAX_WORKERS,
    V2_MIN_DISPATCHES_FOR_PARALLEL,
};
use super::metal_e5_parallel_draw::{
    DisjointRingPtr, DrawStage, EncodedDrawPacket, MIN_DRAWS_FOR_PARALLEL, PortablePassState, PreDrawSlot,
    PreDrawState, PreDrawStatus, assign_ring_offsets, compute_raster_bounds, reserve_ring_bytes,
};
use super::metal_lockfree_facts::{
    CellRead, RecordFacts, RecordRead, SlotFact, SlotFactsTable, record_facts_lockfree, record_facts_lockfree_v2,
};
use super::metal_stage_dedup::{StageDedup, TopKind};

const COMPUTE_DISPATCH_TARGET: usize = 2_500;
const DRAW_TOTAL_TARGET: usize = 3_000;
const DRAW_MESH_COUNT: usize = 2_500;
const DRAW_RECT_COUNT: usize = 265;
const HEAP_SLOTS: u32 = 4_096;

#[inline]
fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

// ---------------------------------------------------------------------------
// Synthetic SX-RT Compute Workload (2,500 dispatches, mixed encoder sizes,
// indirect + RT + PRECISE_HAZARDS textures + UAV counters + cold misses)
// ---------------------------------------------------------------------------

struct BenchComputeDispatch {
    slots: Vec<u32>,
    write_mask: u32,
    is_indirect: bool,
    is_rt_resolve: bool,
    uses_optional_rule: bool,
    indirect_arg_va: u64,
    shader_hash: &'static str,
}

struct BenchComputeEncoder {
    rt_wave: bool,
    dispatches: Vec<BenchComputeDispatch>,
}

struct ComputeWorkload {
    encoders: Vec<BenchComputeEncoder>,
    total_dispatches: usize,
    table: SlotFactsTable,
    records: RecordFacts,
    /// Simulated locked `heaps` + `VIEWS` fallback table (canonical ground truth).
    locked_facts: Mutex<LockedComputeState>,
}

struct LockedComputeState {
    slots: Vec<SlotFact>,
    views: Vec<ViewFacts>,
}

fn build_compute_workload() -> ComputeWorkload {
    let mut rng = 0x5358_7274_3110u64 ^ 0x9e37_79b9_7f4a_7c15;
    let table = SlotFactsTable::new(0x1000_0000, 0x2000_0000, HEAP_SLOTS, HEAP_SLOTS, false);
    let records = RecordFacts::new();

    let mut canonical_slots = Vec::with_capacity(HEAP_SLOTS as usize);
    let mut canonical_views = Vec::with_capacity(HEAP_SLOTS as usize);

    for s in 0..HEAP_SLOTS {
        let r = lcg(&mut rng);
        let key = [s, 1u32];
        // ~40% of slots are buffer views (compact), ~45% are PRECISE_HAZARDS
        // texture views (RecordRead::Slow), ~15% are UAV buffers with counter (RecordRead::Slow).
        let vf = if (s % 100) < 45 {
            ViewFacts {
                class: ViewClass::Texture,
                title: TitleRange::Unknown,
                counter: None,
                texture: Some(Some(TextureExtent {
                    backing: 0x3_0000_0000u64 + u64::from(s % 64) * 0x10_0000,
                    resource: 0x3_8000_0000u64 + u64::from(s % 64) * 0x1000,
                    mips: (0, 1 + (s % 4)),
                    slices: (0, 1 + (s % 6)),
                })),
                is_uav: (s % 3) == 0,
            }
        } else if (s % 100) < 60 {
            ViewFacts {
                class: ViewClass::Buffer,
                title: TitleRange::Range(0x4_0000_0000u64 + u64::from(s) * 4096, 4096),
                counter: Some(Some(0x5_0000_0000u64 + u64::from(s) * 64)),
                texture: None,
                is_uav: true,
            }
        } else {
            ViewFacts {
                class: ViewClass::Buffer,
                title: TitleRange::Range(0x4_0000_0000u64 + u64::from(s) * 4096, 4096),
                counter: None,
                texture: None,
                is_uav: (r & 1) == 0,
            }
        };
        let fact = SlotFact {
            gpu_va: 0x6_0000_0000u64 + u64::from(s) * 4096,
            metadata: 4096,
            key: Some(key),
            gpu_pool: false,
            is_pool_key: false,
            is_null_entry: false,
        };
        canonical_slots.push(fact);
        canonical_views.push(vf);

        // Leave ~1.5% of slots cold/unfilled in `SlotFactsTable` so V2 also exercises
        // genuine cold-miss batched fallback ordering!
        if (s % 67) != 0 {
            table.fill(s, fact);
        }
        records.fill_full(key, &vf);
    }

    // Build encoders reproducing the live M3 Max `a2_off.clean.log` distribution:
    // ~83% of compute encoders have 2..15 dispatches (< MIN_DISPATCHES_FOR_PARALLEL=16)
    // and ~17% have 16..72 dispatches, totaling 2,500 dispatches.
    let shaders = [
        "4e7bba07ffbe5625",
        "a1b2c3d4e5f60718",
        "9f8e7d6c5b4a3210",
        "deadbeefcafebabe",
    ];
    let mut encoders = Vec::new();
    let mut total = 0usize;
    let mut enc_id = 0usize;
    while total < COMPUTE_DISPATCH_TARGET {
        let r = lcg(&mut rng);
        let small = !enc_id.is_multiple_of(6); // 5/6 == 83.3% small encoders (< 16)
        let target_len = if small {
            2 + (r as usize % 12) // 2..=13 dispatches
        } else {
            24 + (r as usize % 48) // 24..=71 dispatches
        };
        let len = target_len.min(COMPUTE_DISPATCH_TARGET - total);
        let rt_wave = enc_id.is_multiple_of(5);
        let mut dispatches = Vec::with_capacity(len);
        for d in 0..len {
            let dr = lcg(&mut rng);
            let is_indirect = dr.is_multiple_of(3);
            let is_rt_resolve = rt_wave && d.is_multiple_of(4);
            // ~51% of dispatches touch a Slow record (texture or UAV counter) or optional rule:
            // - 42% touch a Slow texture/counter slot
            // - 9% use an optional hazard rule (SplitReads / ConstWindow / HeapResolve)
            // - 49% touch only compact buffer slots (hit in both v1 and v2!)
            let bucket = (total + d) % 100;
            let touches_slow = bucket < 42;
            let uses_optional_rule = (42..51).contains(&bucket);
            let probe_count = 8 + (dr as usize % 9); // 8..=16 slot probes per dispatch
            let mut slots = Vec::with_capacity(probe_count);
            for p in 0..probe_count {
                let pr = lcg(&mut rng);
                let mut slot = (pr as u32) % HEAP_SLOTS;
                if p == 0 && touches_slow {
                    // Force a Slow slot (texture or UAV counter: mod 100 < 60)
                    slot = ((slot / 100) * 100 + (slot % 55)).min(HEAP_SLOTS - 1);
                } else if !touches_slow {
                    // Force a compact buffer slot (mod 100 >= 60)
                    slot = ((slot / 100) * 100 + 60 + (slot % 39)).min(HEAP_SLOTS - 1);
                }
                // Keep cold misses rare (~1.5% of dispatches)
                if slot.is_multiple_of(67) && !(total + d).is_multiple_of(70) {
                    slot = (slot + 1) % HEAP_SLOTS;
                    if !touches_slow && (slot % 100) < 60 {
                        slot = ((slot / 100) * 100 + 60).min(HEAP_SLOTS - 1);
                    }
                }
                slots.push(slot);
            }
            let write_mask = if (dr & 3) == 0 { 1u32 } else { 0u32 };
            dispatches.push(BenchComputeDispatch {
                slots,
                write_mask,
                is_indirect,
                is_rt_resolve,
                uses_optional_rule,
                indirect_arg_va: 0x7_0000_0000u64 + ((total + d) as u64) * 64,
                shader_hash: shaders[(enc_id + d) % shaders.len()],
            });
        }
        total += len;
        encoders.push(BenchComputeEncoder { rt_wave, dispatches });
        enc_id += 1;
    }

    ComputeWorkload {
        encoders,
        total_dispatches: total,
        table,
        records,
        locked_facts: Mutex::new(LockedComputeState {
            slots: canonical_slots,
            views: canonical_views,
        }),
    }
}

/// Pure lock-free dispatch collector into an existing `&mut DispatchAccess`
/// (reuses `accesses`/`textures` `Vec` capacity IN PLACE — zero malloc/free!).
fn try_collect_bench_compute_into(
    w: &ComputeWorkload,
    disp: &BenchComputeDispatch,
    rt_wave: bool,
    v2: bool,
    acc: &mut DispatchAccess,
) -> Result<(), ()> {
    if !v2 && disp.uses_optional_rule {
        return Err(());
    }
    acc.reset_in_place();
    let rt_resolve = rt_wave && disp.is_rt_resolve;
    for (p, &slot) in disp.slots.iter().enumerate() {
        let Some((CellRead::Hit(fact), _)) = w.table.read_counted(slot) else {
            return Err(());
        };
        let vf = if let Some(key) = fact.key {
            let res = if v2 {
                record_facts_lockfree_v2(&w.records, key, true, || true, || None)
            } else {
                record_facts_lockfree(&w.records, key, true, || true, || None)
            };
            res?.ok_or(())?
        } else {
            return Err(());
        };
        let kind = if ((disp.write_mask >> (p & 31)) & 1) != 0 || (vf.is_uav && p == 0) {
            HazardKind::Write
        } else {
            HazardKind::Read
        };
        apply_view_to_access(acc, fact, vf, kind, rt_resolve);
    }
    if disp.is_indirect {
        acc.push_from_in(
            HazardFast::On,
            Origin::Indirect,
            (disp.indirect_arg_va, 12),
            (disp.indirect_arg_va, 12),
            HazardKind::Read,
        );
    }
    Ok(())
}

fn try_collect_bench_compute(
    w: &ComputeWorkload,
    disp: &BenchComputeDispatch,
    rt_wave: bool,
    v2: bool,
) -> Result<DispatchAccess, ()> {
    let mut acc = DispatchAccess::default();
    try_collect_bench_compute_into(w, disp, rt_wave, v2, &mut acc)?;
    Ok(acc)
}

/// Locked fallback collector (acquires `locked_facts`, mirrors `heaps.lock()` + `VIEWS` read).
fn collect_bench_compute_locked_into(
    w: &ComputeWorkload,
    disp: &BenchComputeDispatch,
    rt_wave: bool,
    acc: &mut DispatchAccess,
) {
    let guard = w.locked_facts.lock().unwrap_or_else(|e| e.into_inner());
    collect_bench_compute_with_guard_into(&guard, disp, rt_wave, acc);
}

fn collect_bench_compute_with_guard_into(
    guard: &LockedComputeState,
    disp: &BenchComputeDispatch,
    rt_wave: bool,
    acc: &mut DispatchAccess,
) {
    acc.reset_in_place();
    let rt_resolve = rt_wave && disp.is_rt_resolve;
    for (p, &slot) in disp.slots.iter().enumerate() {
        let fact = guard.slots[slot as usize];
        let vf = guard.views[slot as usize];
        let kind = if ((disp.write_mask >> (p & 31)) & 1) != 0 || (vf.is_uav && p == 0) {
            HazardKind::Write
        } else {
            HazardKind::Read
        };
        apply_view_to_access(acc, fact, vf, kind, rt_resolve);
    }
    if disp.is_indirect {
        acc.push_from_in(
            HazardFast::On,
            Origin::Indirect,
            (disp.indirect_arg_va, 12),
            (disp.indirect_arg_va, 12),
            HazardKind::Read,
        );
    }
}

fn collect_bench_compute_with_guard(
    guard: &LockedComputeState,
    disp: &BenchComputeDispatch,
    rt_wave: bool,
) -> DispatchAccess {
    let mut acc = DispatchAccess::default();
    collect_bench_compute_with_guard_into(guard, disp, rt_wave, &mut acc);
    acc
}

#[inline]
fn apply_view_to_access(
    acc: &mut DispatchAccess,
    fact: SlotFact,
    vf: ViewFacts,
    kind: HazardKind,
    rt_resolve: bool,
) {
    match vf.class {
        ViewClass::Buffer => {
            if let TitleRange::Range(tva, tbytes) = vf.title {
                let bytes = (fact.metadata & 0xffff_ffff).min(tbytes);
                let origin = if rt_resolve { Origin::Root } else { Origin::Slot };
                acc.push_from_in(HazardFast::On, origin, (fact.gpu_va, bytes), (tva, bytes), kind);
            }
            if let Some(Some(cva)) = vf.counter {
                acc.push_from_in(HazardFast::On, Origin::Counter, (cva, 4), (cva, 4), HazardKind::Write);
            }
        }
        ViewClass::Texture | ViewClass::NoResource => {
            let ba = if kind == HazardKind::Write {
                BindingAccess::Write
            } else {
                BindingAccess::Read
            };
            acc.texture(vf.texture, &ba);
        }
        ViewClass::Sampler => {}
    }
}

fn serialize_compute_decision(out: &mut Vec<u8>, acc: &DispatchAccess, decision: WaveDecision) {
    let barrier_bit = u8::from(!matches!(
        decision,
        WaveDecision::First
            | WaveDecision::Concurrent
            | WaveDecision::ParticleBatchElided
            | WaveDecision::RtResolveBatchElided
    ));
    out.push(barrier_bit);
    acc.serialize_packet(out);
}

#[derive(Clone, Copy, Debug, Default)]
struct ComputeRunStats {
    batches_forked: u64,
    batches_inline: u64,
    dispatches_parallel: u64,
    dispatches_fallback: u64,
    barriers: u64,
}

/// Single-threaded `VICTORY_METAL_LOCKFREE_FACTS=1` baseline collector matching
/// production `metal_ccs_lockfree::Facts::run` (`E5=0`):
/// - Reads `SlotFactsTable::read_counted(slot)` lock-free
/// - Reads `RecordFacts::read(key)` lock-free; acquires `locked_facts` (`VIEWS` lock)
///   on `RecordRead::Slow` (PRECISE_HAZARDS textures & UAV counters)
/// - Acquires `locked_facts` (`heaps.lock()`) on `CellRead::Miss`
fn collect_bench_compute_serial_lf_into(
    w: &ComputeWorkload,
    disp: &BenchComputeDispatch,
    rt_wave: bool,
    acc: &mut DispatchAccess,
) {
    acc.reset_in_place();
    let rt_resolve = rt_wave && disp.is_rt_resolve;
    for (p, &slot) in disp.slots.iter().enumerate() {
        let Some((CellRead::Hit(fact), _)) = w.table.read_counted(slot) else {
            collect_bench_compute_locked_into(w, disp, rt_wave, acc);
            return;
        };
        let vf = match fact.key {
            Some(key) => match w.records.read(key) {
                RecordRead::Hit((class, title, is_uav)) => ViewFacts {
                    class,
                    title,
                    counter: None,
                    texture: None,
                    is_uav,
                },
                RecordRead::Slow | RecordRead::Miss => {
                    // Production `Facts::record()` acquires `VIEWS` lock on every Slow record.
                    let guard = w.locked_facts.lock().unwrap_or_else(|e| e.into_inner());
                    guard.views[key[0] as usize]
                }
            },
            None => {
                collect_bench_compute_locked_into(w, disp, rt_wave, acc);
                return;
            }
        };
        let kind = if ((disp.write_mask >> (p & 31)) & 1) != 0 || (vf.is_uav && p == 0) {
            HazardKind::Write
        } else {
            HazardKind::Read
        };
        apply_view_to_access(acc, fact, vf, kind, rt_resolve);
    }
    if disp.is_indirect {
        acc.push_from_in(
            HazardFast::On,
            Origin::Indirect,
            (disp.indirect_arg_va, 12),
            (disp.indirect_arg_va, 12),
            HazardKind::Read,
        );
    }
}

fn run_compute_serial(w: &ComputeWorkload, out_bytes: &mut Vec<u8>, verify: bool) -> ComputeRunStats {
    if verify {
        out_bytes.clear();
    }
    let mut stats = ComputeRunStats::default();
    let mut acc = DispatchAccess::default();
    for enc in &w.encoders {
        stats.batches_inline += 1;
        let mut wave = HazardWave::default().with_fast(HazardFast::On);
        for disp in &enc.dispatches {
            collect_bench_compute_serial_lf_into(w, disp, enc.rt_wave, &mut acc);
            let dec = wave.decide_shader(&acc, disp.shader_hash, disp.is_indirect, None).0;
            if !matches!(
                dec,
                WaveDecision::First
                    | WaveDecision::Concurrent
                    | WaveDecision::ParticleBatchElided
                    | WaveDecision::RtResolveBatchElided
            ) {
                stats.barriers += 1;
            }
            if verify {
                serialize_compute_decision(out_bytes, &acc, dec);
            }
        }
    }
    std::hint::black_box(stats.barriers);
    stats
}

fn run_compute_e5_v1(
    w: &ComputeWorkload,
    pool: &ForkJoinPool,
    pre_slots: &mut Vec<PreEncodeSlot>,
    out_bytes: &mut Vec<u8>,
    verify: bool,
) -> ComputeRunStats {
    if verify {
        out_bytes.clear();
    }
    let mut stats = ComputeRunStats::default();
    for enc in &w.encoders {
        let mut wave = HazardWave::default().with_fast(HazardFast::On);
        if enc.dispatches.len() < MIN_DISPATCHES_FOR_PARALLEL {
            stats.batches_inline += 1;
            stats.dispatches_fallback += enc.dispatches.len() as u64;
            let mut acc = DispatchAccess::default();
            for disp in &enc.dispatches {
                collect_bench_compute_serial_lf_into(w, disp, enc.rt_wave, &mut acc);
                let dec = wave.decide_shader(&acc, disp.shader_hash, disp.is_indirect, None).0;
                if !matches!(
                    dec,
                    WaveDecision::First
                        | WaveDecision::Concurrent
                        | WaveDecision::ParticleBatchElided
                        | WaveDecision::RtResolveBatchElided
                ) {
                    stats.barriers += 1;
                }
                if verify {
                    serialize_compute_decision(out_bytes, &acc, dec);
                }
            }
            continue;
        }
        let forked = pool.preencode_batch(enc.dispatches.len(), pre_slots, || 1, |_cache, ord| {
            try_collect_bench_compute(w, &enc.dispatches[ord], enc.rt_wave, false)
        });
        if forked {
            stats.batches_forked += 1;
        } else {
            stats.batches_inline += 1;
        }
        let (fb, _) = PreEncodeSlot::resolve_fallbacks_batched(
            pre_slots.as_mut_slice(),
            1,
            |_| false,
            || 1,
            |probe: &mut Option<std::sync::MutexGuard<'_, LockedComputeState>>, ord| {
                let guard = probe.get_or_insert_with(|| w.locked_facts.lock().unwrap_or_else(|e| e.into_inner()));
                (collect_bench_compute_with_guard(guard, &enc.dispatches[ord], enc.rt_wave), true)
            },
        );
        stats.dispatches_fallback += fb;
        stats.dispatches_parallel += (enc.dispatches.len() as u64).saturating_sub(fb);
        for (disp, slot) in enc.dispatches.iter().zip(pre_slots.drain(..)) {
            let PreEncodeSlot::Ready { access, .. } = slot else {
                unreachable!()
            };
            let dec = wave.decide_shader(&access, disp.shader_hash, disp.is_indirect, None).0;
            if !matches!(
                dec,
                WaveDecision::First
                    | WaveDecision::Concurrent
                    | WaveDecision::ParticleBatchElided
                    | WaveDecision::RtResolveBatchElided
            ) {
                stats.barriers += 1;
            }
            if verify {
                serialize_compute_decision(out_bytes, &access, dec);
            }
            access.recycle();
        }
    }
    std::hint::black_box(stats.barriers);
    stats
}

struct ComputeV2Scratch {
    sub_pre: SubmissionComputePreEncode,
    flat_refs: Vec<(usize, usize, bool)>,
    items: Vec<(usize, bool)>,
}

impl ComputeV2Scratch {
    fn new(cap: usize) -> Self {
        Self {
            sub_pre: SubmissionComputePreEncode::default(),
            flat_refs: Vec::with_capacity(cap),
            items: Vec::with_capacity(cap),
        }
    }
}

fn run_compute_e5_v2(
    w: &ComputeWorkload,
    pool: &ForkJoinPool,
    scratch: &mut ComputeV2Scratch,
    out_bytes: &mut Vec<u8>,
    verify: bool,
) -> ComputeRunStats {
    if verify {
        out_bytes.clear();
    }
    let mut stats = ComputeRunStats::default();

    // 1. Submission-level coalesced Fork-Join across ALL compute encoders,
    //    reusing `entry.access` IN PLACE (zero cross-thread malloc/free churn!).
    scratch.flat_refs.clear();
    scratch.items.clear();
    let mut op_idx = 0usize;
    for (enc_idx, enc) in w.encoders.iter().enumerate() {
        for (disp_idx, disp) in enc.dispatches.iter().enumerate() {
            let rt_resolve = enc.rt_wave && disp.is_rt_resolve;
            scratch.flat_refs.push((enc_idx, disp_idx, enc.rt_wave));
            scratch.items.push((op_idx, rt_resolve));
            op_idx += 1;
        }
    }
    scratch.sub_pre.prepare(op_idx, &scratch.items);
    let flat_refs = scratch.flat_refs.as_slice();
    let forked = pool.parallel_fill_slice_min(
        scratch.sub_pre.entries_mut(),
        V2_MIN_DISPATCHES_FOR_PARALLEL,
        |_wid, _start, slice| {
            for entry in slice.iter_mut() {
                let (enc_idx, disp_idx, rt_wave) = flat_refs[entry.op_index];
                let disp = &w.encoders[enc_idx].dispatches[disp_idx];
                entry.ready = try_collect_bench_compute_into(w, disp, rt_wave, true, &mut entry.access).is_ok();
                entry.epoch = 1;
            }
        },
    );
    scratch.sub_pre.set_forked(forked);

    // 2. Deterministic replay per encoder in exact original barrier order,
    //    borrowing `entry.access` IN PLACE (zero Vec drop/re-alloc!).
    let mut cursor = 0usize;
    for enc in &w.encoders {
        if forked {
            stats.batches_forked += 1;
        } else {
            stats.batches_inline += 1;
        }
        let mut probe: Option<std::sync::MutexGuard<'_, LockedComputeState>> = None;
        let mut wave = HazardWave::default().with_fast(HazardFast::On);
        for disp in &enc.dispatches {
            let rt_resolve = enc.rt_wave && disp.is_rt_resolve;
            let entry = scratch.sub_pre.borrow_op(cursor, rt_resolve).expect("coalesced entry");
            cursor += 1;
            if entry.ready && entry.epoch == 1 {
                stats.dispatches_parallel += 1;
            } else {
                let guard = probe.get_or_insert_with(|| w.locked_facts.lock().unwrap_or_else(|e| e.into_inner()));
                collect_bench_compute_with_guard_into(guard, disp, enc.rt_wave, &mut entry.access);
                stats.dispatches_fallback += 1;
            }
            let dec = wave.decide_shader(&entry.access, disp.shader_hash, disp.is_indirect, None).0;
            if !matches!(
                dec,
                WaveDecision::First
                    | WaveDecision::Concurrent
                    | WaveDecision::ParticleBatchElided
                    | WaveDecision::RtResolveBatchElided
            ) {
                stats.barriers += 1;
            }
            if verify {
                serialize_compute_decision(out_bytes, &entry.access, dec);
            }
        }
        drop(probe);
    }
    scratch.sub_pre.clear();
    std::hint::black_box(stats.barriers);
    stats
}

// ---------------------------------------------------------------------------
// Synthetic Series S / SX-RT Draw Workload (3,000 draws: 2,500 mesh + 265 rect
// + 235 vertex/indexed + 5% sequential fallback draws)
// ---------------------------------------------------------------------------

struct BenchDraw {
    is_mesh: bool,
    is_rect: bool,
    is_fallback: bool,
    stored: bool,
    pipeline: u64,
    depth_stencil: u64,
    rasterizer: [u32; 7],
    viewport: Option<[f32; 6]>,
    scissor: Option<[i32; 4]>,
    blend_factor: Option<[f32; 4]>,
    stencil_ref: Option<u8>,
    primary_top: Vec<u8>,
    primary_tables: Vec<(u32, u64)>,
    pixel_top: Vec<u8>,
    pixel_tables: Vec<(u32, u64)>,
    staged_vbs: Vec<(u8, Vec<u8>)>,
    rect_vt: Option<Vec<u8>>,
    rect_direct: Option<([u8; 32], [u8; 16], [u32; 3])>,
    draw_params: Option<[u32; 5]>,
    index_type: Option<u16>,
    mesh_grid: [u32; 3],
    mesh_tg: [u32; 3],
}

struct BenchRenderPass {
    pw: u32,
    ph: u32,
    draws: Vec<BenchDraw>,
}

struct DrawWorkload {
    passes: Vec<BenchRenderPass>,
    ring_cap: usize,
    table_cap: usize,
}

fn build_draw_workload() -> DrawWorkload {
    let mut rng = 0x5345_5249_4553_5300u64;
    // 10 render passes totaling 3,000 draws:
    // 2,500 mesh draws + 265 rect draws + 235 vertex/indexed draws, 5% fallback (150 draws).
    let pass_sizes = [640usize, 520, 480, 380, 320, 260, 180, 110, 70, 40];
    assert_eq!(pass_sizes.iter().sum::<usize>(), DRAW_TOTAL_TARGET);

    let mut passes = Vec::with_capacity(pass_sizes.len());
    let mut global_idx = 0usize;
    for (p_idx, &count) in pass_sizes.iter().enumerate() {
        let mut draws: Vec<BenchDraw> = Vec::with_capacity(count);
        for local in 0..count {
            let r = lcg(&mut rng);
            let is_fallback = global_idx.is_multiple_of(20); // exact 5% (150 draws)
            let is_mesh = global_idx < DRAW_MESH_COUNT;
            let is_rect = !is_mesh && global_idx < DRAW_MESH_COUNT + DRAW_RECT_COUNT;
            let repeat_prev = local > 0 && !is_fallback && !draws[local - 1].is_fallback && r.is_multiple_of(4);

            let primary_top = if repeat_prev {
                draws[local - 1].primary_top.clone()
            } else {
                let len = 128 + (((r >> 8) as usize % 3) * 64);
                (0..len).map(|b| ((r.wrapping_add(b as u64 * 17)) & 0xff) as u8).collect()
            };
            let primary_tables = if repeat_prev {
                draws[local - 1].primary_tables.clone()
            } else {
                vec![
                    (16, 0x10_0000 + (global_idx as u64) * 32),
                    (32, 0x20_0000 + (global_idx as u64) * 32),
                    (48, 0x30_0000 + (global_idx as u64) * 32),
                ]
            };
            let pixel_top = if repeat_prev {
                draws[local - 1].pixel_top.clone()
            } else {
                let len = 96 + (((r >> 12) as usize % 2) * 32);
                (0..len).map(|b| ((r.wrapping_mul(5).wrapping_add(b as u64)) & 0xff) as u8).collect()
            };
            let pixel_tables = if repeat_prev {
                draws[local - 1].pixel_tables.clone()
            } else {
                vec![
                    (8, 0x40_0000 + (global_idx as u64) * 16),
                    (24, 0x50_0000 + (global_idx as u64) * 16),
                ]
            };
            let staged_vbs = if !is_mesh && !is_rect && r.is_multiple_of(3) {
                vec![(6, vec![(global_idx & 0xff) as u8; 64])]
            } else {
                Vec::new()
            };
            let (rect_vt, rect_direct) = if is_rect {
                (
                    Some(vec![((global_idx * 13) & 0xff) as u8; 64]),
                    Some((
                        [((global_idx + 1) & 0xff) as u8; 32],
                        [((global_idx + 2) & 0xff) as u8; 16],
                        [1 + (r % 8) as u32, 1, 1],
                    )),
                )
            } else {
                (None, None)
            };
            let (draw_params, index_type) = if !is_mesh && !is_rect {
                if (r & 1) == 0 {
                    (Some([36 + (r % 96) as u32, 1, 0, 0, 0]), Some(1))
                } else {
                    (Some([6, 1, 0, 0, 0]), Some(0))
                }
            } else {
                (None, None)
            };

            draws.push(BenchDraw {
                is_mesh,
                is_rect,
                is_fallback,
                stored: r.is_multiple_of(64),
                pipeline: 0x1000 + ((p_idx as u64) * 16) + (r % 6),
                depth_stencil: 0x2000 + ((r >> 4) % 4),
                rasterizer: [0, (r % 3) as u32, 0, 1, 0, 0, 0],
                viewport: Some([0.0, 0.0, 2560.0, 1440.0, 0.0, 1.0]),
                scissor: Some([0, 0, 2560, 1440]),
                blend_factor: ((r & 0x20) != 0).then_some([1.0, 1.0, 1.0, 1.0]),
                stencil_ref: ((r & 0x40) != 0).then_some((r & 0x7f) as u8),
                primary_top,
                primary_tables,
                pixel_top,
                pixel_tables,
                staged_vbs,
                rect_vt,
                rect_direct,
                draw_params,
                index_type,
                mesh_grid: [1 + (r % 128) as u32, 1, 1],
                mesh_tg: [32, 1, 1],
            });
            global_idx += 1;
        }
        passes.push(BenchRenderPass { pw: 2560, ph: 1440, draws });
    }

    DrawWorkload {
        passes,
        ring_cap: 8 << 20,
        table_cap: 65_536,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct DrawRunStats {
    passes_forked: u64,
    passes_inline: u64,
    draws_parallel: u64,
    draws_fallback: u64,
    packets: u64,
}

fn serialize_draw_packets(packets: &[EncodedDrawPacket], out: &mut Vec<u8>) {
    for pkt in packets {
        match *pkt {
            EncodedDrawPacket::Barrier => out.push(0),
            EncodedDrawPacket::Pipeline(h) => {
                out.push(1);
                out.extend_from_slice(&h.to_le_bytes());
            }
            EncodedDrawPacket::DepthStencil(h) => {
                out.push(2);
                out.extend_from_slice(&h.to_le_bytes());
            }
            EncodedDrawPacket::Rasterizer(r) => {
                out.push(3);
                for w in r {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            EncodedDrawPacket::Viewport(v) => {
                out.push(4);
                for w in v {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            EncodedDrawPacket::Scissor(s) => {
                out.push(5);
                for w in s {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            EncodedDrawPacket::BlendFactor(b) => {
                out.push(6);
                for w in b {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            EncodedDrawPacket::StencilRef(v) => {
                out.push(7);
                out.push(v);
            }
            EncodedDrawPacket::BindBuffer { stage, index, handle, offset } => {
                out.push(8);
                out.push(stage);
                out.push(index);
                out.extend_from_slice(&handle.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            EncodedDrawPacket::Draw {
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            } => {
                out.push(9);
                out.extend_from_slice(&vertex_start.to_le_bytes());
                out.extend_from_slice(&vertex_count.to_le_bytes());
                out.extend_from_slice(&instance_count.to_le_bytes());
                out.extend_from_slice(&base_instance.to_le_bytes());
            }
            EncodedDrawPacket::DrawIndexed {
                index_type,
                index_count,
                index_offset,
                instance_count,
                base_vertex,
                base_instance,
            } => {
                out.push(10);
                out.push(index_type);
                out.extend_from_slice(&index_count.to_le_bytes());
                out.extend_from_slice(&index_offset.to_le_bytes());
                out.extend_from_slice(&instance_count.to_le_bytes());
                out.extend_from_slice(&base_vertex.to_le_bytes());
                out.extend_from_slice(&base_instance.to_le_bytes());
            }
            EncodedDrawPacket::DrawMesh { grid, mesh_tg } => {
                out.push(11);
                for w in grid {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for w in mesh_tg {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            EncodedDrawPacket::DrawRect {
                vertex_table,
                zero_tlab,
                args_off,
                info_off,
                groups,
            } => {
                out.push(12);
                out.extend_from_slice(&vertex_table.to_le_bytes());
                out.extend_from_slice(&zero_tlab.to_le_bytes());
                out.extend_from_slice(&args_off.to_le_bytes());
                out.extend_from_slice(&info_off.to_le_bytes());
                for w in groups {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
    }
}

struct DrawScratchBuffers {
    ring: Vec<u8>,
    tables: Vec<u64>,
    slots: Vec<PreDrawSlot>,
    packets: Vec<EncodedDrawPacket>,
    packet_bytes: Vec<u8>,
}

impl DrawScratchBuffers {
    fn new(ring_cap: usize, table_cap: usize) -> Self {
        Self {
            ring: vec![0u8; ring_cap],
            tables: vec![0u64; table_cap],
            slots: Vec::with_capacity(1024),
            packets: Vec::with_capacity(8192),
            packet_bytes: Vec::with_capacity(512 * 1024),
        }
    }
}

fn run_draw_serial(
    w: &DrawWorkload,
    bufs: &mut DrawScratchBuffers,
    verify: bool,
) -> (DrawRunStats, usize, usize) {
    if verify {
        bufs.packet_bytes.clear();
    }
    let mut stats = DrawRunStats::default();
    let mut next_byte = 0usize;
    let mut next_table = 0usize;
    let table_gpu_base = 0x9000_0000u64;
    let ring_cap = w.ring_cap;
    let table_cap = w.table_cap;

    let push_bytes = |ring: &mut [u8], cursor: &mut usize, bytes: &[u8]| -> Option<u64> {
        let off = reserve_ring_bytes(cursor, ring_cap, bytes.len())?;
        ring[off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
        Some(off)
    };

    for pass in &w.passes {
        stats.passes_inline += 1;
        let mut staged = Vec::with_capacity(pass.draws.len());
        let mut dedup = StageDedup::<u64, ()>::new(true);
        for d in &pass.draws {
            if d.is_fallback {
                let _ = dedup.top(TopKind::Primary, false, &[], &[], &(), || None);
                let _ = dedup.top(TopKind::Pixel, false, &[], &[], &(), || None);
                staged.push((None, None, Vec::new(), None, None, None));
                stats.draws_fallback += 1;
                continue;
            }
            let eligible = !d.is_rect;
            let primary_off = dedup.top(TopKind::Primary, eligible, &d.primary_top, &d.primary_tables, &(), || {
                if d.primary_top.is_empty() {
                    return None;
                }
                let off = push_bytes(&mut bufs.ring, &mut next_byte, &d.primary_top)?;
                for &(at, entry) in &d.primary_tables {
                    if next_table < table_cap {
                        bufs.tables[next_table] = entry;
                        let gpu = table_gpu_base + (next_table as u64) * 24;
                        let dst = off as usize + at as usize;
                        if dst + 8 <= off as usize + d.primary_top.len() {
                            bufs.ring[dst..dst + 8].copy_from_slice(&gpu.to_le_bytes());
                        }
                        next_table += 1;
                    }
                }
                Some(off)
            });
            let pixel_off = dedup.top(TopKind::Pixel, eligible, &d.pixel_top, &d.pixel_tables, &(), || {
                if d.pixel_top.is_empty() {
                    return None;
                }
                let off = push_bytes(&mut bufs.ring, &mut next_byte, &d.pixel_top)?;
                for &(at, entry) in &d.pixel_tables {
                    if next_table < table_cap {
                        bufs.tables[next_table] = entry;
                        let gpu = table_gpu_base + (next_table as u64) * 24;
                        let dst = off as usize + at as usize;
                        if dst + 8 <= off as usize + d.pixel_top.len() {
                            bufs.ring[dst..dst + 8].copy_from_slice(&gpu.to_le_bytes());
                        }
                        next_table += 1;
                    }
                }
                Some(off)
            });
            let mut vb_offs = Vec::new();
            for (bi, bytes) in &d.staged_vbs {
                if let Some(off) = push_bytes(&mut bufs.ring, &mut next_byte, bytes) {
                    vb_offs.push((*bi, off));
                }
            }
            let rect_offs = if d.is_rect
                && let Some(vt) = &d.rect_vt
                && let Some(vt_off) = push_bytes(&mut bufs.ring, &mut next_byte, vt)
                && let Some(zero_off) = push_bytes(&mut bufs.ring, &mut next_byte, &[0u8; 16])
            {
                let direct = d.rect_direct.as_ref().and_then(|(a, info, _)| {
                    let ao = push_bytes(&mut bufs.ring, &mut next_byte, a)?;
                    let io = push_bytes(&mut bufs.ring, &mut next_byte, info)?;
                    Some((ao, io))
                });
                Some((vt_off, zero_off, direct))
            } else {
                None
            };
            let dp_off = d.draw_params.and_then(|dp| {
                let mut bytes = [0u8; 20];
                for (k, w) in dp.iter().enumerate() {
                    bytes[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
                }
                push_bytes(&mut bufs.ring, &mut next_byte, &bytes)
            });
            let it_off = d
                .index_type
                .and_then(|val| dedup.index_type(val, |b| push_bytes(&mut bufs.ring, &mut next_byte, b)));
            staged.push((primary_off, pixel_off, vb_offs, rect_offs, dp_off, it_off));
        }
        drop(dedup);

        bufs.packets.clear();
        let mut state = PortablePassState::default();
        let mut prev_stored = false;
        for (idx, d) in pass.draws.iter().enumerate() {
            if prev_stored || (idx > 0 && d.stored) {
                bufs.packets.push(EncodedDrawPacket::Barrier);
            }
            prev_stored = d.stored;
            let (vp, sc) = compute_raster_bounds(pass.pw, pass.ph, d.viewport, d.scissor);
            let blend = d.blend_factor.unwrap_or([0.0; 4]);
            let stage = if d.is_rect {
                DrawStage::Object
            } else if d.is_mesh {
                DrawStage::Mesh
            } else {
                DrawStage::Vertex
            };
            let st = PreDrawState {
                stage,
                stored: d.stored,
                pipeline_handle: d.pipeline,
                depth_stencil_handle: d.depth_stencil,
                rasterizer_key: d.rasterizer,
                viewport: vp,
                viewport_key: vp.map(f64::to_bits),
                scissor: sc,
                blend_factor: blend,
                blend_key: blend.map(f32::to_bits),
                stencil_ref: d.stencil_ref.unwrap_or(0),
            };
            state.emit_state(&st, &mut bufs.packets);

            let (p_off, px_off, vb_offs, rect_offs, dp_off, it_off) = if d.is_fallback {
                let p_off = if !d.primary_top.is_empty() {
                    push_bytes(&mut bufs.ring, &mut next_byte, &d.primary_top)
                } else {
                    None
                };
                (p_off, None, Vec::new(), None, None, None)
            } else {
                staged[idx].clone()
            };

            if let Some(off) = p_off {
                state.bind_buffer(stage as u8, 2, 0xa000, off, &mut bufs.packets);
            }
            if let Some(off) = px_off {
                state.bind_buffer(3, 2, 0xa000, off, &mut bufs.packets);
            }
            for (bi, off) in vb_offs {
                state.bind_buffer(0, bi, 0xa000, off, &mut bufs.packets);
            }
            if let Some(off) = dp_off {
                state.bind_buffer(0, 4, 0xa000, off, &mut bufs.packets);
            }
            if let Some(off) = it_off {
                state.bind_buffer(0, 5, 0xa000, off, &mut bufs.packets);
            }
            if let Some((vt, zt, Some((ao, io)))) = rect_offs {
                let groups = d.rect_direct.map_or([1, 1, 1], |(_, _, g)| g);
                bufs.packets.push(EncodedDrawPacket::DrawRect {
                    vertex_table: vt,
                    zero_tlab: zt,
                    args_off: ao,
                    info_off: io,
                    groups,
                });
            } else if d.is_mesh || d.is_fallback {
                bufs.packets.push(EncodedDrawPacket::DrawMesh {
                    grid: d.mesh_grid,
                    mesh_tg: d.mesh_tg,
                });
            } else if let Some(dp) = d.draw_params {
                if d.index_type == Some(1) {
                    bufs.packets.push(EncodedDrawPacket::DrawIndexed {
                        index_type: 1,
                        index_count: dp[0],
                        index_offset: u64::from(dp[2]),
                        instance_count: dp[1],
                        base_vertex: dp[3] as i32,
                        base_instance: dp[4],
                    });
                } else {
                    bufs.packets.push(EncodedDrawPacket::Draw {
                        vertex_start: dp[2],
                        vertex_count: dp[0],
                        instance_count: dp[1],
                        base_instance: dp[3],
                    });
                }
            }
        }
        stats.packets += bufs.packets.len() as u64;
        if verify {
            serialize_draw_packets(&bufs.packets, &mut bufs.packet_bytes);
        }
        std::hint::black_box(bufs.packets.len());
    }

    (stats, next_byte, next_table)
}

fn run_draw_parallel(
    w: &DrawWorkload,
    pool: &ForkJoinPool,
    bufs: &mut DrawScratchBuffers,
    verify: bool,
) -> (DrawRunStats, usize, usize) {
    if verify {
        bufs.packet_bytes.clear();
    }
    let mut stats = DrawRunStats::default();
    let mut next_byte = 0usize;
    let mut next_table = 0usize;
    let table_gpu_base = 0x9000_0000u64;
    let ring_cap = w.ring_cap;
    let table_cap = w.table_cap;

    for pass in &w.passes {
        let pass_len = pass.draws.len();
        if bufs.slots.len() < pass_len {
            bufs.slots.resize_with(pass_len, PreDrawSlot::default);
        }
        let draws = pass.draws.as_slice();
        let (pw, ph) = (pass.pw, pass.ph);

        // Phase 1: parallel read-only layout + StageDedup adjacency + raster_bounds.
        let forked = pool.parallel_fill_slice_min(
            &mut bufs.slots[..pass_len],
            MIN_DRAWS_FOR_PARALLEL,
            |_wid, start, sub| {
                for (local, slot) in sub.iter_mut().enumerate() {
                    let idx = start + local;
                    let d = &draws[idx];
                    if d.is_fallback {
                        slot.status = PreDrawStatus::Fallback;
                        continue;
                    }
                    let eligible = !d.is_rect;
                    slot.dedup_eligible = eligible;
                    slot.primary_dedup_hit = false;
                    slot.pixel_dedup_hit = false;
                    if eligible && idx > 0 {
                        let prev = &draws[idx - 1];
                        if !prev.is_fallback && !prev.is_rect {
                            slot.primary_dedup_hit = !d.primary_top.is_empty()
                                && !prev.primary_top.is_empty()
                                && prev.primary_top == d.primary_top
                                && prev.primary_tables == d.primary_tables;
                            slot.pixel_dedup_hit = !d.pixel_top.is_empty()
                                && !prev.pixel_top.is_empty()
                                && prev.pixel_top == d.pixel_top
                                && prev.pixel_tables == d.pixel_tables;
                        }
                    }
                    slot.primary_len = d.primary_top.len();
                    slot.primary_table_count = d.primary_tables.len();
                    slot.pixel_len = d.pixel_top.len();
                    slot.pixel_table_count = d.pixel_tables.len();
                    slot.clear_vb_lens();
                    for (bi, b) in &d.staged_vbs {
                        slot.push_vb_len(*bi, b.len());
                    }
                    slot.rect_lens = if d.is_rect {
                        d.rect_vt.as_ref().map(|vt| {
                            let (a, i) = d.rect_direct.as_ref().map_or((0, 0), |(a, i, _)| (a.len(), i.len()));
                            (vt.len(), a, i)
                        })
                    } else {
                        None
                    };
                    slot.draw_params = d.draw_params;
                    slot.index_type_val = d.index_type;

                    let (vp, sc) = compute_raster_bounds(pw, ph, d.viewport, d.scissor);
                    let blend = d.blend_factor.unwrap_or([0.0; 4]);
                    let stage = if d.is_rect {
                        DrawStage::Object
                    } else if d.is_mesh {
                        DrawStage::Mesh
                    } else {
                        DrawStage::Vertex
                    };
                    slot.state = PreDrawState {
                        stage,
                        stored: d.stored,
                        pipeline_handle: d.pipeline,
                        depth_stencil_handle: d.depth_stencil,
                        rasterizer_key: d.rasterizer,
                        viewport: vp,
                        viewport_key: vp.map(f64::to_bits),
                        scissor: sc,
                        blend_factor: blend,
                        blend_key: blend.map(f32::to_bits),
                        stencil_ref: d.stencil_ref.unwrap_or(0),
                    };
                    slot.status = PreDrawStatus::Ready;
                }
            },
        );
        if forked {
            stats.passes_forked += 1;
        } else {
            stats.passes_inline += 1;
        }

        // Serial prefix-sum offset assignment (byte-exact with StageDedup + push_bytes).
        let summary = assign_ring_offsets(
            &mut bufs.slots[..pass_len],
            true,
            true,
            next_byte,
            ring_cap,
            next_table,
            table_cap,
        );
        next_byte = summary.next_byte;
        next_table = summary.next_table;
        stats.draws_parallel += summary.ready_draws;
        stats.draws_fallback += summary.fallback_draws;

        // Phase 2: parallel disjoint staging writes into ring & table buffers.
        let ring_ptr = DisjointRingPtr::new(bufs.ring.as_mut_ptr());
        let table_ptr = DisjointRingPtr::new(bufs.tables.as_mut_ptr());
        pool.parallel_fill_slice_min(
            &mut bufs.slots[..pass_len],
            MIN_DRAWS_FOR_PARALLEL,
            |_wid, start, sub| {
                for (local, slot) in sub.iter().enumerate() {
                    if slot.status != PreDrawStatus::Ready {
                        continue;
                    }
                    let d = &draws[start + local];
                    // SAFETY: disjoint ranges assigned by `assign_ring_offsets`.
                    unsafe {
                        let stage_top = |off: u64, src: &[u8], tbls: &[(u32, u64)], t_base: usize| {
                            let dst = std::slice::from_raw_parts_mut(ring_ptr.ptr().add(off as usize), src.len());
                            dst.copy_from_slice(src);
                            let mut t = t_base;
                            for &(at, entry) in tbls {
                                if t < table_cap {
                                    table_ptr.ptr().add(t).write(entry);
                                    let gpu = table_gpu_base + (t as u64) * 24;
                                    let at = at as usize;
                                    if at + 8 <= dst.len() {
                                        dst[at..at + 8].copy_from_slice(&gpu.to_le_bytes());
                                    }
                                    t += 1;
                                }
                            }
                        };
                        if slot.primary_stage_here
                            && let Some(off) = slot.primary_off
                        {
                            stage_top(off, &d.primary_top, &d.primary_tables, slot.primary_table_base);
                        }
                        if slot.pixel_stage_here
                            && let Some(off) = slot.pixel_off
                        {
                            stage_top(off, &d.pixel_top, &d.pixel_tables, slot.pixel_table_base);
                        }
                        for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
                            debug_assert_eq!(*bi, off_bi);
                            if let Some(off) = off
                                && !bytes.is_empty()
                            {
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    ring_ptr.ptr().add(off as usize),
                                    bytes.len(),
                                );
                            }
                        }
                        if let Some((vt_off, zero_off, direct)) = slot.rect_offs
                            && let Some(vt) = &d.rect_vt
                        {
                            std::ptr::copy_nonoverlapping(
                                vt.as_ptr(),
                                ring_ptr.ptr().add(vt_off as usize),
                                vt.len(),
                            );
                            std::ptr::write_bytes(ring_ptr.ptr().add(zero_off as usize), 0, 16);
                            if let (Some((a_off, i_off)), Some((a, info, _))) = (direct, &d.rect_direct) {
                                std::ptr::copy_nonoverlapping(
                                    a.as_ptr(),
                                    ring_ptr.ptr().add(a_off as usize),
                                    a.len(),
                                );
                                std::ptr::copy_nonoverlapping(
                                    info.as_ptr(),
                                    ring_ptr.ptr().add(i_off as usize),
                                    info.len(),
                                );
                            }
                        }
                        if let (Some(dp), Some(dp_off)) = (slot.draw_params, slot.draw_params_off) {
                            let mut bytes = [0u8; 20];
                            for (k, w) in dp.iter().enumerate() {
                                bytes[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
                            }
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                ring_ptr.ptr().add(dp_off as usize),
                                20,
                            );
                        }
                        if let Some((val, it_off)) = slot.index_type_write {
                            let bytes = val.to_le_bytes();
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                ring_ptr.ptr().add(it_off as usize),
                                2,
                            );
                        }
                    }
                }
            },
        );

        // Deterministic serial join emission in strict 0..N order.
        bufs.packets.clear();
        let mut state = PortablePassState::default();
        let mut prev_stored = false;
        let mut emitted = 0usize;
        for (d, slot) in draws.iter().zip(bufs.slots[..pass_len].iter()) {
            if slot.status == PreDrawStatus::Fallback {
                if prev_stored || (emitted > 0 && d.stored) {
                    bufs.packets.push(EncodedDrawPacket::Barrier);
                }
                prev_stored = d.stored;
                let (vp, sc) = compute_raster_bounds(pw, ph, d.viewport, d.scissor);
                let blend = d.blend_factor.unwrap_or([0.0; 4]);
                let stage = if d.is_rect {
                    DrawStage::Object
                } else if d.is_mesh {
                    DrawStage::Mesh
                } else {
                    DrawStage::Vertex
                };
                let st = PreDrawState {
                    stage,
                    stored: d.stored,
                    pipeline_handle: d.pipeline,
                    depth_stencil_handle: d.depth_stencil,
                    rasterizer_key: d.rasterizer,
                    viewport: vp,
                    viewport_key: vp.map(f64::to_bits),
                    scissor: sc,
                    blend_factor: blend,
                    blend_key: blend.map(f32::to_bits),
                    stencil_ref: d.stencil_ref.unwrap_or(0),
                };
                state.emit_state(&st, &mut bufs.packets);
                if !d.primary_top.is_empty()
                    && let Some(off) = reserve_ring_bytes(&mut next_byte, ring_cap, d.primary_top.len())
                {
                    bufs.ring[off as usize..off as usize + d.primary_top.len()].copy_from_slice(&d.primary_top);
                    state.bind_buffer(stage as u8, 2, 0xa000, off, &mut bufs.packets);
                }
                bufs.packets.push(EncodedDrawPacket::DrawMesh {
                    grid: d.mesh_grid,
                    mesh_tg: d.mesh_tg,
                });
                emitted += 1;
                continue;
            }
            if prev_stored || (emitted > 0 && slot.state.stored) {
                bufs.packets.push(EncodedDrawPacket::Barrier);
            }
            prev_stored = slot.state.stored;
            state.emit_state(&slot.state, &mut bufs.packets);
            if let Some(off) = slot.primary_off {
                state.bind_buffer(slot.state.stage as u8, 2, 0xa000, off, &mut bufs.packets);
            }
            if let Some(off) = slot.pixel_off {
                state.bind_buffer(3, 2, 0xa000, off, &mut bufs.packets);
            }
            for (bi, off) in slot.vb_offs_iter() {
                state.bind_buffer(0, bi, 0xa000, off, &mut bufs.packets);
            }
            if let Some(off) = slot.draw_params_off {
                state.bind_buffer(0, 4, 0xa000, off, &mut bufs.packets);
            }
            if let Some(off) = slot.index_type_off {
                state.bind_buffer(0, 5, 0xa000, off, &mut bufs.packets);
            }
            if let Some((vt, zt, Some((ao, io)))) = slot.rect_offs {
                let groups = d.rect_direct.map_or([1, 1, 1], |(_, _, g)| g);
                bufs.packets.push(EncodedDrawPacket::DrawRect {
                    vertex_table: vt,
                    zero_tlab: zt,
                    args_off: ao,
                    info_off: io,
                    groups,
                });
            } else if d.is_mesh {
                bufs.packets.push(EncodedDrawPacket::DrawMesh {
                    grid: d.mesh_grid,
                    mesh_tg: d.mesh_tg,
                });
            } else if let Some(dp) = slot.draw_params {
                if slot.index_type_val == Some(1) {
                    bufs.packets.push(EncodedDrawPacket::DrawIndexed {
                        index_type: 1,
                        index_count: dp[0],
                        index_offset: u64::from(dp[2]),
                        instance_count: dp[1],
                        base_vertex: dp[3] as i32,
                        base_instance: dp[4],
                    });
                } else {
                    bufs.packets.push(EncodedDrawPacket::Draw {
                        vertex_start: dp[2],
                        vertex_count: dp[0],
                        instance_count: dp[1],
                        base_instance: dp[3],
                    });
                }
            }
            emitted += 1;
        }
        stats.packets += bufs.packets.len() as u64;
        if verify {
            serialize_draw_packets(&bufs.packets, &mut bufs.packet_bytes);
        }
        std::hint::black_box(bufs.packets.len());
    }

    (stats, next_byte, next_table)
}

fn percentiles(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let p50 = samples[n / 2];
    let p90 = samples[((n * 9) / 10).min(n - 1)];
    (p50, p90)
}

fn count_byte_diffs(a: &[u8], b: &[u8]) -> usize {
    let min_len = a.len().min(b.len());
    let mut diffs = a.len().abs_diff(b.len());
    for i in 0..min_len {
        if a[i] != b[i] {
            diffs += 1;
        }
    }
    diffs
}

fn count_u64_diffs(a: &[u64], b: &[u64]) -> usize {
    let min_len = a.len().min(b.len());
    let mut diffs = a.len().abs_diff(b.len());
    for i in 0..min_len {
        if a[i] != b[i] {
            diffs += 1;
        }
    }
    diffs
}

/// CLI entrypoint for `encode_parallel_bench`.
pub fn main_cli() -> i32 {
    let mut warmup = 5usize;
    let mut frames = 25usize;
    let args: Vec<String> = std::env::args().collect();
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--warmup" if idx + 1 < args.len() => {
                warmup = args[idx + 1].parse().unwrap_or(warmup);
                idx += 2;
            }
            "--frames" if idx + 1 < args.len() => {
                frames = args[idx + 1].parse().unwrap_or(frames);
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    let comp = build_compute_workload();
    let draw = build_draw_workload();

    println!(
        "=== W12-311 encode_parallel_bench (warmup={warmup}, frames={frames}) ==="
    );
    println!(
        "Compute workload: {} dispatches across {} encoders (small<16: {}, large>=16: {})",
        comp.total_dispatches,
        comp.encoders.len(),
        comp.encoders.iter().filter(|e| e.dispatches.len() < MIN_DISPATCHES_FOR_PARALLEL).count(),
        comp.encoders.iter().filter(|e| e.dispatches.len() >= MIN_DISPATCHES_FOR_PARALLEL).count(),
    );
    println!(
        "Draw workload:    {} draws across {} render passes ({} mesh, {} rect, {} vertex/indexed, 5% fallback)",
        DRAW_TOTAL_TARGET,
        draw.passes.len(),
        DRAW_MESH_COUNT,
        DRAW_RECT_COUNT,
        DRAW_TOTAL_TARGET - DRAW_MESH_COUNT - DRAW_RECT_COUNT,
    );

    // Reference Serial (1T)
    let mut ref_comp_bytes = Vec::with_capacity(comp.total_dispatches * 8);
    let mut ref_draw_bufs = DrawScratchBuffers::new(draw.ring_cap, draw.table_cap);
    let mut ser_comp_ms = Vec::with_capacity(frames);
    let mut ser_draw_ms = Vec::with_capacity(frames);
    let mut ser_comp_stats = ComputeRunStats::default();
    let mut ser_draw_stats = DrawRunStats::default();
    let mut ref_draw_nb = 0usize;
    let mut ref_draw_nt = 0usize;

    for f in 0..(warmup + frames) {
        let verify = f == warmup + frames - 1;
        let t0 = Instant::now();
        ser_comp_stats = run_compute_serial(&comp, &mut ref_comp_bytes, verify);
        let c_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if verify {
            ref_draw_bufs.ring.fill(0);
            ref_draw_bufs.tables.fill(0);
        }
        let t1 = Instant::now();
        let (ds, nb, nt) = run_draw_serial(&draw, &mut ref_draw_bufs, verify);
        let d_ms = t1.elapsed().as_secs_f64() * 1000.0;
        ser_draw_stats = ds;
        ref_draw_nb = nb;
        ref_draw_nt = nt;
        if f >= warmup && !verify {
            ser_comp_ms.push(c_ms);
            ser_draw_ms.push(d_ms);
        }
    }
    let (ser_c_p50, ser_c_p90) = percentiles(&mut ser_comp_ms);
    let (ser_d_p50, ser_d_p90) = percentiles(&mut ser_draw_ms);

    let mut total_byte_diffs = 0usize;
    println!();
    println!(
        "{:<26} | {:>13} | {:>13} | {:>11} | {:>10} | {:>10}",
        "Configuration", "Compute p50/90", "Draw p50/90", "Total p50", "Inline%", "Fallback%"
    );
    println!("{}", "-".repeat(100));
    println!(
        "{:<26} | {:>6.3}/{:<6.3} | {:>6.3}/{:<6.3} | {:>8.3} ms | {:>9.1}% | {:>9.1}%",
        "serial (1T)",
        ser_c_p50,
        ser_c_p90,
        ser_d_p50,
        ser_d_p90,
        ser_c_p50 + ser_d_p50,
        100.0,
        100.0,
    );

    // E5 v1 (4T compute, 1T draw)
    {
        let pool = ForkJoinPool::new(4, || false);
        let mut pre_slots = Vec::new();
        let mut comp_bytes = Vec::with_capacity(ref_comp_bytes.len());
        let mut draw_bufs = DrawScratchBuffers::new(draw.ring_cap, draw.table_cap);
        let mut c_times = Vec::with_capacity(frames);
        let mut d_times = Vec::with_capacity(frames);
        let mut c_stats = ComputeRunStats::default();
        let mut nb = 0usize;
        let mut nt = 0usize;
        for f in 0..(warmup + frames) {
            let verify = f == warmup + frames - 1;
            let t0 = Instant::now();
            c_stats = run_compute_e5_v1(&comp, &pool, &mut pre_slots, &mut comp_bytes, verify);
            let c_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if verify {
                draw_bufs.ring.fill(0);
                draw_bufs.tables.fill(0);
            }
            let t1 = Instant::now();
            let (_, d_nb, d_nt) = run_draw_serial(&draw, &mut draw_bufs, verify);
            let d_ms = t1.elapsed().as_secs_f64() * 1000.0;
            nb = d_nb;
            nt = d_nt;
            if f >= warmup && !verify {
                c_times.push(c_ms);
                d_times.push(d_ms);
            }
        }
        let diffs = count_byte_diffs(&ref_comp_bytes, &comp_bytes)
            + count_byte_diffs(&ref_draw_bufs.ring[..ref_draw_nb], &draw_bufs.ring[..nb])
            + count_u64_diffs(&ref_draw_bufs.tables[..ref_draw_nt], &draw_bufs.tables[..nt])
            + count_byte_diffs(&ref_draw_bufs.packet_bytes, &draw_bufs.packet_bytes);
        total_byte_diffs += diffs;
        let (cp50, cp90) = percentiles(&mut c_times);
        let (dp50, dp90) = percentiles(&mut d_times);
        let total_batches = (c_stats.batches_forked + c_stats.batches_inline).max(1) as f64;
        let inline_pct = (c_stats.batches_inline as f64 / total_batches) * 100.0;
        let total_disps = (c_stats.dispatches_parallel + c_stats.dispatches_fallback).max(1) as f64;
        let fb_pct = (c_stats.dispatches_fallback as f64 / total_disps) * 100.0;
        println!(
            "{:<26} | {:>6.3}/{:<6.3} | {:>6.3}/{:<6.3} | {:>8.3} ms | {:>9.1}% | {:>9.1}%",
            "E5 v1 (4T comp / 1T draw)",
            cp50,
            cp90,
            dp50,
            dp90,
            cp50 + dp50,
            inline_pct,
            fb_pct,
        );
    }

    // E5 v2 + Parallel Draw (2T / 4T / 6T) using ONE unified ForkJoinPool
    // (matching production: zero cross-pool spinner contention between compute & draw!).
    for &threads in &[2usize, 4, 6] {
        let unified_pool = ForkJoinPool::new_capped(threads, V2_MAX_WORKERS, "bench-e5v2-unified", || false);
        let mut comp_scratch = ComputeV2Scratch::new(comp.total_dispatches);
        let mut comp_bytes = Vec::with_capacity(ref_comp_bytes.len());
        let mut draw_bufs = DrawScratchBuffers::new(draw.ring_cap, draw.table_cap);
        let mut c_times = Vec::with_capacity(frames);
        let mut d_times = Vec::with_capacity(frames);
        let mut c_stats = ComputeRunStats::default();
        let mut d_stats = DrawRunStats::default();
        let mut nb = 0usize;
        let mut nt = 0usize;

        for f in 0..(warmup + frames) {
            let verify = f == warmup + frames - 1;
            let t0 = Instant::now();
            c_stats = run_compute_e5_v2(&comp, &unified_pool, &mut comp_scratch, &mut comp_bytes, verify);
            let c_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if verify {
                draw_bufs.ring.fill(0);
                draw_bufs.tables.fill(0);
            }
            let t1 = Instant::now();
            let (ds, d_nb, d_nt) = run_draw_parallel(&draw, &unified_pool, &mut draw_bufs, verify);
            let d_ms = t1.elapsed().as_secs_f64() * 1000.0;
            d_stats = ds;
            nb = d_nb;
            nt = d_nt;
            if f >= warmup && !verify {
                c_times.push(c_ms);
                d_times.push(d_ms);
            }
        }
        let diffs = count_byte_diffs(&ref_comp_bytes, &comp_bytes)
            + count_byte_diffs(&ref_draw_bufs.ring[..ref_draw_nb], &draw_bufs.ring[..nb])
            + count_u64_diffs(&ref_draw_bufs.tables[..ref_draw_nt], &draw_bufs.tables[..nt])
            + count_byte_diffs(&ref_draw_bufs.packet_bytes, &draw_bufs.packet_bytes);
        total_byte_diffs += diffs;

        let (cp50, cp90) = percentiles(&mut c_times);
        let (dp50, dp90) = percentiles(&mut d_times);
        let total_batches = (c_stats.batches_forked + c_stats.batches_inline).max(1) as f64;
        let inline_pct = (c_stats.batches_inline as f64 / total_batches) * 100.0;
        let total_disps = (c_stats.dispatches_parallel + c_stats.dispatches_fallback).max(1) as f64;
        let fb_pct = (c_stats.dispatches_fallback as f64 / total_disps) * 100.0;
        let label = format!("E5 v2 + ParDraw ({threads}T)");
        println!(
            "{:<26} | {:>6.3}/{:<6.3} | {:>6.3}/{:<6.3} | {:>8.3} ms | {:>9.1}% | {:>9.1}%",
            label,
            cp50,
            cp90,
            dp50,
            dp90,
            cp50 + dp50,
            inline_pct,
            fb_pct,
        );
        assert_eq!(d_stats.packets, ser_draw_stats.packets);
        assert_eq!(c_stats.barriers, ser_comp_stats.barriers);
    }

    println!();
    println!(
        "Serialized stream sizes: compute={} bytes, draw_ring={} bytes, draw_tables={} entries, draw_packets={} bytes",
        ref_comp_bytes.len(),
        ref_draw_nb,
        ref_draw_nt,
        ref_draw_bufs.packet_bytes.len(),
    );
    if total_byte_diffs == 0 {
        println!("VERIFY PASS: 0 byte diffs across all encoded compute & draw packets");
        0
    } else {
        eprintln!("VERIFY FAIL: {total_byte_diffs} byte diffs detected!");
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_verify_zero_byte_diffs_compute_and_draw() {
        let comp = build_compute_workload();
        let draw = build_draw_workload();

        let mut ref_c = Vec::new();
        let ser_c = run_compute_serial(&comp, &mut ref_c, true);

        let pool4 = ForkJoinPool::new_capped(4, V2_MAX_WORKERS, "test-bench-c", || false);
        let mut pre_slots = Vec::new();
        let mut v1_c = Vec::new();
        let v1_stats = run_compute_e5_v1(&comp, &pool4, &mut pre_slots, &mut v1_c, true);
        assert_eq!(ref_c, v1_c, "E5 v1 compute output must match serial byte-for-byte");
        assert_eq!(ser_c.barriers, v1_stats.barriers);

        let v1_inline_pct =
            (v1_stats.batches_inline as f64 / (v1_stats.batches_inline + v1_stats.batches_forked) as f64) * 100.0;
        let v1_fb_pct = (v1_stats.dispatches_fallback as f64
            / (v1_stats.dispatches_parallel + v1_stats.dispatches_fallback) as f64)
            * 100.0;
        assert!(v1_inline_pct >= 75.0, "v1 reproduces high inline rate: {v1_inline_pct:.1}%");
        assert!(v1_fb_pct >= 45.0, "v1 reproduces high fallback rate: {v1_fb_pct:.1}%");

        let mut comp_scratch = ComputeV2Scratch::new(comp.total_dispatches);
        let mut v2_c = Vec::new();
        let v2_stats = run_compute_e5_v2(&comp, &pool4, &mut comp_scratch, &mut v2_c, true);
        assert_eq!(ref_c, v2_c, "E5 v2 compute output must match serial byte-for-byte");
        assert_eq!(ser_c.barriers, v2_stats.barriers);
        assert_eq!(v2_stats.batches_inline, 0, "V2 submission coalescing eliminates inline batches");
        let v2_fb_pct = (v2_stats.dispatches_fallback as f64
            / (v2_stats.dispatches_parallel + v2_stats.dispatches_fallback) as f64)
            * 100.0;
        assert!(v2_fb_pct <= 5.0, "V2 drops fallback rate dramatically: {v2_fb_pct:.1}%");

        // Verify Draw 1T vs 4T byte-for-byte across ring, tables, and packets
        let mut ser_bufs = DrawScratchBuffers::new(draw.ring_cap, draw.table_cap);
        let (ser_d, s_nb, s_nt) = run_draw_serial(&draw, &mut ser_bufs, true);

        let mut par_bufs = DrawScratchBuffers::new(draw.ring_cap, draw.table_cap);
        let (par_d, p_nb, p_nt) = run_draw_parallel(&draw, &pool4, &mut par_bufs, true);

        assert_eq!(s_nb, p_nb);
        assert_eq!(s_nt, p_nt);
        assert_eq!(ser_d.packets, par_d.packets);
        assert_eq!(ser_bufs.ring[..s_nb], par_bufs.ring[..p_nb]);
        assert_eq!(ser_bufs.tables[..s_nt], par_bufs.tables[..p_nt]);
        assert_eq!(ser_bufs.packet_bytes, par_bufs.packet_bytes);
        assert_eq!(par_d.passes_inline, 0);
        assert_eq!(par_d.draws_fallback, 150);
    }
}
