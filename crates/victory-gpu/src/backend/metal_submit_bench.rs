//! W12-247 Stage 1 + Stage 2: End-to-end `metal-submit` benchmark & trace
//! replay engine linking the real `victory-gpu` production code paths with
//! zero GPU required (runs natively on Linux devbox AND under Wine + Rosetta 2
//! on Apple Silicon as `metal_submit_bench.exe`).
//!
//! Production modules driven directly:
//! - `metal_lockfree_facts` v2 (`VICTORY_METAL_LOCKFREE_FACTS`: `read_counted`, per-slot `SlotFactCell::seq`, `DirtyBits`, `DispatchAccess::checkpoint`/`rewind`)
//! - `metal_lockfree_heap_wt` (`VICTORY_METAL_LOCKFREE_HEAP_WT`: title-thread lock-free pool carry + `wt::GATE` drain)
//! - `metal_deferred_ordinary_v3` (`VICTORY_METAL_DEFERRED_ORDINARY_V3`: `StampPage::Lined`, `intent()`, `DemandCut`, 40us `spin_lock`)
//! - `metal_compute_encode_v2` (`VICTORY_METAL_COMPUTE_ENCODE_V2`: `POOL` recycled `DispatchAccess`, `PtrMemo::sorted()`, `SoleCache`)
//! - `metal_pure_slots` (`PoolRanges`, `SlotBits`)
//! - `metal_pure_write_fast` (`VICTORY_METAL_PURE_WRITE_FAST`)
//! - `metal_ordinary_memo` (`VICTORY_METAL_DEFERRED_ORDINARY_FAST`, `VICTORY_METAL_DEFERRED_ORDINARY_V2`)
//! - `metal_prepare_ordinary` (`VICTORY_METAL_PREPARE_ORDINARY`, `VICTORY_METAL_PREPARE_ORDINARY_V2`)
//! - `metal_cbv_wt` (`VICTORY_METAL_CBV_WRITE_THROUGH`, `VICTORY_METAL_STAMP_CARRY`)
//! - `descriptor::SlotStamp` & `SlotMemory` (`VICTORY_METAL_PURE_SLOT_FAST_GEN`)
//! - `metal_hs_pending_v2` (`VICTORY_METAL_HS_PENDING_V2`)
//! - `metal_evicted_fast` (`VICTORY_METAL_EVICTED_FAST`, `HoleKey`)
//! - `metal_ccs_hazards` & `metal_fast_plan` (`VICTORY_METAL_FAST_COMPUTE_PLAN`, `VICTORY_METAL_HAZARD_WAVE_FAST`, `VICTORY_METAL_CCS_PRECISE_HAZARDS`)
//! - `metal_submit_plan` & `metal_merge_plan_fast` (`clear_order_into`, `enclose_readonly_draws_refusing_into`, `op_plan_fast`, `VICTORY_METAL_MERGE_PLAN_FAST`)
//! - `metal_refresh_ahead` & `metal_heaps_lock_diet` (`VICTORY_METAL_HEAPS_SUBMIT_PRIORITY`, `VICTORY_METAL_AHEAD_DEMAND_YIELD`, `VICTORY_METAL_HEAPS_LOCK_DIET`)

use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

#[cfg(windows)]
use victory_metal::ir::DescriptorEntry;
#[cfg(not(windows))]
use super::metal_pure_write_fast::host::DescriptorEntry;

use crate::descriptor::{SlotMemory, SlotScope, pure_slot_fast_gen};
use super::metal_cbv_wt;
use super::metal_ccs_hazards::{
    self, Backing, DispatchAccess, HazardFast, HazardWave, Kind as HazardKind, Origin,
    TextureExtent, Unknown, WaveDecision,
};
use super::metal_ccs_summary::{AtomicOp, BindingAccess, CommutativeMap, MapRef};
use super::metal_compute_encode_v2::{self as ce_v2, Mode as CeV2Mode};
use super::metal_deferred_ordinary_v3::{self as ord_v3, Mode as OrdV3Mode, StampPage};
use super::metal_e5_parallel_compute::{self as e5, Mode as E5Mode, PreEncodeSlot};
use super::metal_evicted_fast::{self, HoleKey};
use super::metal_fast_plan::{self, OrdinalMemo, PtrMemo};
use super::metal_heaps_lock_diet::{self, Prefetch};
use super::metal_hs_pending_v2;
use super::metal_lockfree_facts::{self as lf, CellRead, Mode as LfMode, SlotFact, SlotFactsTable};
use super::metal_lockfree_heap_wt::{
    self as wt, Answer as WtAnswer, Held as WtHeld, Mode as WtMode, WtTable,
};
use super::metal_merge_plan_fast;
use super::metal_ordinary_memo::{self, Memo, Mode as MemoMode};
use super::metal_prepare_ordinary;
use super::metal_pure_slots::{FastWriteTotals, PoolRanges, SlotBits};
use super::metal_pure_write_fast::{self, Answer as PwAnswer, Mode as PwMode, Parts as PwParts};
use super::metal_record_prep2;
use super::metal_refresh_ahead as ahead;
use super::metal_retire::GuestSlots;
use super::metal_submit_replay as replay;
use super::metal_submit_plan::{
    self, ClearUse, GpuRange, PARTICLE_HEAD, Plane, RT_RESOLVE_BATCH_HEAD, ScheduleOp,
};
use super::metal_submit_trace::{
    DISPATCH_FLAG_INDIRECT, DISPATCH_FLAG_RT_RESOLVE, DISPATCH_FLAG_SOLE_BACKING,
    DISPATCH_FLAG_UNKNOWN, DISPATCH_FLAG_WRITES_TEXTURE, DRAW_FLAG_READONLY_DEPTH,
    DRAW_FLAG_READS_DEPTH, DRAW_FLAG_WRITES_DEPTH, DrawOpKind, MAX_HEAP_SLOTS,
    MAX_TOTAL_HEAP_SLOTS, OrdinaryKind, ProbeAccessKind, SlotKind, SubmitTrace, TraceAheadBatch,
    TraceAliasSlot, TraceComputeDispatch, TraceComputeEncoder, TraceDrawOp, TraceEvictedSlot,
    TraceHeap, TraceOrdinaryBatch, TraceOrdinarySlot, TracePendingSlot, TracePoolSpan,
    TraceSlotInit, TraceSlotProbe, hash_bytes16,
};

/// Default synthetic seed matching `3D#300`.
pub const DEFAULT_SEED: u64 = 0x3d00_012c_cafe_babe;

#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub trace_path: Option<PathBuf>,
    pub dump_trace_path: Option<PathBuf>,
    pub frames: usize,
    pub warmup: usize,
    pub seed: u64,
    pub ahead_threads: usize,
    pub title_threads: usize,
    pub json: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            trace_path: None,
            dump_trace_path: None,
            frames: 20,
            warmup: 3,
            seed: DEFAULT_SEED,
            ahead_threads: 1,
            title_threads: 2,
            json: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FrameSample {
    pub deferred_ordinary_ms: f64,
    pub heap_sync_ms: f64,
    pub encode_compute_ms: f64,
    pub op_plan_draw_ms: f64,
    pub submit_total_ms: f64,
    pub heaps_hold_ms: f64,
    pub heaps_wait_ms: f64,
    pub heaps_holds: u64,
    pub heaps_waits: u64,
    pub checksum: u64,
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub mode: String,
    pub frames: usize,
    pub warmup: usize,
    pub ahead_threads: usize,
    pub title_threads: usize,
    pub ordinary_slots: usize,
    pub pending_slots: usize,
    pub evicted_slots: usize,
    pub alias_slots: usize,
    pub dispatches: usize,
    pub draw_ops: usize,
    pub deferred_ordinary_p50_ms: f64,
    pub deferred_ordinary_mean_ms: f64,
    pub heap_sync_p50_ms: f64,
    pub heap_sync_mean_ms: f64,
    pub encode_compute_p50_ms: f64,
    pub encode_compute_mean_ms: f64,
    pub op_plan_draw_p50_ms: f64,
    pub op_plan_draw_mean_ms: f64,
    pub submit_total_p50_ms: f64,
    pub submit_total_mean_ms: f64,
    pub heaps_hold_p50_ms: f64,
    pub heaps_hold_mean_ms: f64,
    pub heaps_wait_p50_ms: f64,
    pub heaps_wait_mean_ms: f64,
    pub heaps_holds_mean: f64,
    pub heaps_waits_mean: f64,
    pub heaps_lock_pct_of_30ms: f64,
    pub checksum: u64,
    pub lf_mismatches: u64,
    pub lf_retries: u64,
    pub lf_fallbacks: u64,
    pub barriers_per_frame: u64,
    pub levers: String,
}

// ---------------------------------------------------------------------------
// Deterministic PRNG for realistic heavy frame `3D#300` synthesis
// ---------------------------------------------------------------------------
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }

    /// 70% hot/clustered slot indices, 30% uniform scattered across the 1M heap.
    fn slot_index(&mut self, total_slots: u32) -> u32 {
        if self.below(10) < 7 {
            let cluster = (self.below(64) as u32) * 4096;
            let off = self.below(512) as u32;
            (cluster + off) % total_slots
        } else {
            self.below(u64::from(total_slots)) as u32
        }
    }
}

/// Generate a realistic heavy frame `3D#300` synthetic trace matching GTA VI SX-RT proportions:
/// - 1,048,576-slot primary view heap (64+ MiB working set exceeding 48 MiB SLC)
/// - ~19,000 ordinary deferred slot operations/frame
/// - ~3,908 pending/evicted/alias heap-sync slots/frame
/// - ~2,587 compute dispatches/frame across ~25 encoders (40-60 probes/dispatch)
/// - ~2,697 draw / `op_plan` entries/frame
/// - ~200 concurrent `refresh_ahead` batches/frame
pub fn generate_synthetic_trace(seed: u64) -> SubmitTrace {
    generate_synthetic_trace_scaled(seed, 1_048_576, 19_000, 2_100, 1_430, 378, 2_587, 2_697, 200)
}

/// Smaller deterministic synthetic trace for fast unit tests.
pub fn generate_small_synthetic_trace(seed: u64) -> SubmitTrace {
    generate_synthetic_trace_scaled(seed, 16_384, 600, 120, 80, 32, 96, 120, 12)
}

#[allow(clippy::too_many_arguments)]
fn generate_synthetic_trace_scaled(
    seed: u64,
    heap_slots: u32,
    ordinary_total: usize,
    pending_total: usize,
    evicted_total: usize,
    alias_total: usize,
    dispatches_total: usize,
    draws_total: usize,
    ahead_batches_total: usize,
) -> SubmitTrace {
    let mut rng = Rng::new(seed);
    let mut touched: HashMap<u32, TraceSlotInit> = HashMap::new();

    let mut ensure_slot = |index: u32, rng: &mut Rng| -> (u64, u64, u64, u64, [u32; 2]) {
        let entry = touched.entry(index).or_insert_with(|| {
            let page = u64::from(index) & 0x000f_ffff;
            let title_va = 0x1_0000_0000u64 + (page << 12);
            let gpu_va = 0x4_0000_0000u64 + (page << 12);
            let bytes = 256u64 * (1 + rng.below(32));
            let key = [(index & 0x0fff) + 1, 1];
            let kind = match rng.below(10) {
                0..=5 => SlotKind::PoolBuffer,
                6 => SlotKind::PlainBuffer,
                7 => SlotKind::Cbv,
                8 => SlotKind::TypedBuffer,
                _ => SlotKind::Texture,
            };
            TraceSlotInit {
                index,
                gpu_va,
                metadata: bytes,
                key: Some(key),
                title_va,
                bytes,
                table_va: title_va,
                table_meta: bytes as u32,
                kind,
                format: if kind == SlotKind::TypedBuffer { 28 } else { 0 },
                uav: rng.below(4) == 0,
            }
        });
        (entry.title_va, entry.bytes, entry.gpu_va, entry.metadata, entry.key.unwrap_or([1, 1]))
    };

    // Pool spans covering the title VA space.
    let pool_spans: Vec<TracePoolSpan> = (0..16u32)
        .map(|i| TracePoolSpan {
            title_start: 0x1_0000_0000u64 + (u64::from(i) << 28),
            len: 1u64 << 28,
            section_gpu_base: 0x4_0000_0000u64 + (u64::from(i) << 28),
            section_id: i + 1,
            is_direct_pin: i == 15,
        })
        .collect();

    // Deferred ordinary batches (~19,000 slots across ~40 submission boundaries).
    let batch_size = (ordinary_total / 40).max(16);
    let mut ordinary_batches = Vec::new();
    let mut remaining = ordinary_total;
    while remaining > 0 {
        let take = remaining.min(batch_size);
        let mut slots = Vec::with_capacity(take);
        for _ in 0..take {
            let slot_index = rng.slot_index(heap_slots);
            let (title_va, bytes, gpu_va, metadata, mut record_key) = ensure_slot(slot_index, &mut rng);
            // Reuse record keys ~35% of the time so `metal_ordinary_memo` exercises hits!
            if rng.below(100) < 35 {
                record_key = [(rng.below(256) as u32) + 1, 1];
            }
            let r = rng.below(100);
            let kind = if r < 68 {
                OrdinaryKind::PoolHit
            } else if r < 78 {
                OrdinaryKind::PoolMiss
            } else if r < 86 {
                OrdinaryKind::CbvWriteThrough
            } else if r < 92 {
                OrdinaryKind::TypedBuffer
            } else if r < 97 {
                OrdinaryKind::Texture
            } else {
                OrdinaryKind::Twin
            };
            // Vary gpu_va slightly on misses to exercise live entry writes.
            let write_gpu_va = if kind == OrdinaryKind::PoolMiss {
                gpu_va.wrapping_add(256)
            } else {
                gpu_va
            };
            slots.push(TraceOrdinarySlot {
                heap_idx: 0,
                slot_index,
                record_key,
                title_va,
                bytes,
                gpu_va: write_gpu_va,
                metadata,
                table_va: title_va,
                table_meta: bytes as u32,
                kind,
                uav: rng.below(5) == 0,
                format: if kind == OrdinaryKind::TypedBuffer { 28 } else { 0 },
                prepared_hit: kind == OrdinaryKind::PoolMiss && rng.below(2) == 0,
            });
        }
        ordinary_batches.push(TraceOrdinaryBatch { slots });
        remaining -= take;
    }

    // Heap sync dirty lists (~3,908 slots: pending + evicted + aliases).
    let mut pending = Vec::with_capacity(pending_total);
    for _ in 0..pending_total {
        let slot_index = rng.slot_index(heap_slots);
        let (title_va, bytes, gpu_va, metadata, record_key) = ensure_slot(slot_index, &mut rng);
        let record_kind = match rng.below(10) {
            0..=2 => 0, // Constant
            3..=7 => 1, // Table
            _ => 2,     // Placed
        };
        let is_pool = rng.below(10) < 7;
        let is_pinned = !is_pool && rng.below(5) == 0;
        let is_same = rng.below(10) < 3;
        pending.push(TracePendingSlot {
            heap_idx: 0,
            slot_index,
            record_kind,
            record_key,
            title_va,
            bytes,
            gpu_va: if is_same { gpu_va } else { gpu_va.wrapping_add(64) },
            metadata,
            is_pool,
            is_pinned,
            is_same,
        });
    }

    let mut evicted = Vec::with_capacity(evicted_total);
    for i in 0..evicted_total {
        let slot_index = rng.slot_index(heap_slots);
        let _ = ensure_slot(slot_index, &mut rng);
        evicted.push(TraceEvictedSlot {
            heap_idx: 0,
            slot_index,
            memory: 0x2_0000_0000u64 + ((i as u64) << 16),
            len: 65536,
            parkable_hole: rng.below(100) < 92,
            epoch_moved: rng.below(100) < 4,
        });
    }

    let mut aliases = Vec::with_capacity(alias_total);
    for _ in 0..alias_total {
        let slot_index = rng.slot_index(heap_slots);
        let (title_va, bytes, gpu_va, metadata, _) = ensure_slot(slot_index, &mut rng);
        aliases.push(TraceAliasSlot {
            heap_idx: 0,
            slot_index,
            gpu_va: gpu_va.wrapping_add(128),
            metadata,
            title_va,
            bytes,
        });
    }

    // Compute encoders (~2,587 dispatches across ~25 encoders, 40-60 slot probes/dispatch).
    let mut compute_encoders = Vec::new();
    let mut built_dispatches = 0usize;
    let mut enc_idx = 0usize;
    let shader_pool: [[u8; 16]; 6] = [
        hash_bytes16(PARTICLE_HEAD),
        hash_bytes16(RT_RESOLVE_BATCH_HEAD),
        hash_bytes16("11eeb27c00000001"),
        hash_bytes16("b7de1a8000000002"),
        hash_bytes16("969c1cef00000003"),
        hash_bytes16("a1b2c3d4e5f60004"),
    ];
    while built_dispatches < dispatches_total {
        let left = dispatches_total - built_dispatches;
        let enc_len = match enc_idx % 5 {
            0 => 180,
            1 => 120,
            2 => 96,
            3 => 64,
            _ => 48,
        }
        .min(left);
        let head_hash = shader_pool[enc_idx % shader_pool.len()];
        let is_particle = enc_idx.is_multiple_of(shader_pool.len());
        let is_rt_resolve = enc_idx % shader_pool.len() == 1;
        let mut dispatches: Vec<TraceComputeDispatch> = Vec::with_capacity(enc_len);
        for d in 0..enc_len {
            let shader_hash = if d == 0 || is_particle || is_rt_resolve {
                head_hash
            } else {
                shader_pool[(enc_idx + (d & 3)) % shader_pool.len()]
            };
            // Repeat cmd_id ~20% of the time with identical probes for `PtrMemo` testing.
            if d > 0 && rng.below(5) == 0 {
                let prev = dispatches[d - 1].clone();
                dispatches.push(prev);
                continue;
            }
            let cmd_id = ((enc_idx as u64) << 16) | (d as u64);
            let mut flags = 0u8;
            if rng.below(5) == 0 {
                flags |= DISPATCH_FLAG_INDIRECT;
            }
            if is_rt_resolve {
                flags |= DISPATCH_FLAG_RT_RESOLVE;
            }
            if rng.below(40) == 0 {
                flags |= DISPATCH_FLAG_UNKNOWN;
            }
            if rng.below(8) == 0 {
                flags |= DISPATCH_FLAG_WRITES_TEXTURE;
            }
            if rng.below(3) == 0 {
                flags |= DISPATCH_FLAG_SOLE_BACKING;
            }
            let probe_count = (40 + rng.below(21)) as usize;
            let mut probes = Vec::with_capacity(probe_count);
            for p in 0..probe_count {
                let slot_index = if p == 0 && rng.below(8) == 0 {
                    // Shared counter slot to force realistic RAW/WAW/atomic hazards.
                    (enc_idx as u32 * 16) % heap_slots
                } else {
                    rng.slot_index(heap_slots)
                };
                let _ = ensure_slot(slot_index, &mut rng);
                let access_kind = match rng.below(12) {
                    0..=6 => ProbeAccessKind::Read,
                    7..=8 => ProbeAccessKind::Write,
                    9 => ProbeAccessKind::AtomicAdd,
                    10 => ProbeAccessKind::TextureRead,
                    _ => ProbeAccessKind::TextureWrite,
                };
                probes.push(TraceSlotProbe {
                    heap_idx: 0,
                    slot_index,
                    access_kind,
                    origin: (p % 4) as u8,
                    mip_start: (p % 4) as u8,
                    mip_count: 1,
                    slice_start: (p % 6) as u16,
                    slice_count: 1,
                });
            }
            dispatches.push(TraceComputeDispatch { shader_hash, cmd_id, flags, probes });
        }
        compute_encoders.push(TraceComputeEncoder {
            head_hash,
            is_particle,
            is_rt_resolve,
            concurrent: true,
            dispatches,
        });
        built_dispatches += enc_len;
        enc_idx += 1;
    }

    // Draw / `op_plan` entries (~2,697 ops).
    let mut draw_ops = Vec::with_capacity(draws_total);
    for i in 0..draws_total {
        let r = rng.below(100);
        let op_kind = if r < 18 {
            DrawOpKind::Draw
        } else if r < 82 {
            DrawOpKind::MeshDraw
        } else if r < 87 {
            DrawOpKind::ClearRtv
        } else if r < 91 {
            DrawOpKind::ClearDsv
        } else if r < 96 {
            DrawOpKind::UavBarrier
        } else {
            DrawOpKind::ComputeMarker
        };
        let pass_group = (i / 48) as u64 + 1;
        let rtv_key = 0x1000 + (pass_group % 12);
        let dsv_key = 0x2000 + (pass_group % 6);
        let mut flags = 0u8;
        if matches!(op_kind, DrawOpKind::Draw | DrawOpKind::MeshDraw) {
            if rng.below(10) < 8 {
                flags |= DRAW_FLAG_READS_DEPTH;
            }
            if rng.below(10) < 4 {
                flags |= DRAW_FLAG_READONLY_DEPTH;
            } else {
                flags |= DRAW_FLAG_WRITES_DEPTH;
            }
        }
        draw_ops.push(TraceDrawOp {
            op_kind,
            rtv_key,
            dsv_key,
            flags,
            slot_count: (8 + rng.below(24)) as u16,
            first_slot: rng.slot_index(heap_slots),
        });
    }

    // Refresh-ahead batches (~200 batches of 32 slots each).
    let mut ahead_batches = Vec::with_capacity(ahead_batches_total);
    for _ in 0..ahead_batches_total {
        let mut slots = Vec::with_capacity(ahead::BATCH);
        for _ in 0..ahead::BATCH {
            let slot_index = rng.slot_index(heap_slots);
            let _ = ensure_slot(slot_index, &mut rng);
            slots.push((0, slot_index));
        }
        ahead_batches.push(TraceAheadBatch { slots });
    }

    let mut initial_slots: Vec<TraceSlotInit> = touched.into_values().collect();
    initial_slots.sort_by_key(|s| s.index);

    SubmitTrace {
        frame: 300,
        seed,
        heaps: vec![TraceHeap {
            heap_id: 1,
            slots: heap_slots,
            memory_base: heap_slots,
            initial_slots,
        }],
        pool_spans,
        ordinary_batches,
        pending,
        evicted,
        aliases,
        compute_encoders,
        draw_ops,
        ahead_batches,
    }
}

// ---------------------------------------------------------------------------
// Production-backed heap state & lock telemetry
// ---------------------------------------------------------------------------

/// Validate trace heap dimensions before allocating dense replay arrays so
/// malformed traces cannot OOM or panic.
pub fn validate_trace_for_replay(trace: &SubmitTrace) -> Result<(), String> {
    let mut total_slots = 0u64;
    for (hi, th) in trace.heaps.iter().enumerate() {
        if th.slots > MAX_HEAP_SLOTS {
            return Err(format!(
                "trace heap {hi} declares {} slots (limit {MAX_HEAP_SLOTS})",
                th.slots
            ));
        }
        total_slots = total_slots
            .checked_add(u64::from(th.slots))
            .ok_or_else(|| "trace aggregate heap slot count overflow".to_owned())?;
        if total_slots > MAX_TOTAL_HEAP_SLOTS {
            return Err(format!(
                "trace aggregate heap slots {total_slots} exceeds limit {MAX_TOTAL_HEAP_SLOTS}"
            ));
        }
    }
    Ok(())
}

#[inline]
fn resolve_pool_span(spans: &[TracePoolSpan], title_va: u64, bytes: u64) -> Option<u64> {
    let end = title_va.checked_add(bytes)?;
    for sp in spans {
        let sp_end = sp.title_start.saturating_add(sp.len);
        if title_va >= sp.title_start && end <= sp_end {
            return Some(sp.section_gpu_base.wrapping_add(title_va - sp.title_start));
        }
    }
    None
}

struct BenchHeap {
    entries: Vec<DescriptorEntry>,
    stamps: Arc<StampPage>,
    pool_ranges: PoolRanges,
    pool_marked: SlotBits,
    guest_slots: GuestSlots,
    table_words: Vec<(u64, u32)>,
    slot_keys: HashMap<u32, [u32; 2]>,
    facts: Option<Arc<SlotFactsTable>>,
    wt: Option<Arc<WtTable>>,
    /// Every slot that was initially populated OR written/modified during replay
    /// (ensures checksum covers initially empty slots too).
    checksum_slots: SlotBits,
}

impl BenchHeap {
    fn from_trace(th: &TraceHeap, lf_mode: LfMode, wt_mode: WtMode, lined_stamps: bool) -> Self {
        let count = th.slots.clamp(1, MAX_HEAP_SLOTS) as usize;
        let mut entries = vec![DescriptorEntry::NULL; count];
        let stamps = Arc::new(StampPage::new(count, lined_stamps));
        let mut pool_ranges = PoolRanges::default();
        let mut pool_marked = SlotBits::default();
        let mut guest_slots = GuestSlots::default();
        let mut table_words = vec![(0u64, 0u32); count];
        let mut slot_keys = HashMap::with_capacity(th.initial_slots.len());
        let facts = (lf_mode != LfMode::Off).then(|| {
            Arc::new(SlotFactsTable::new(
                th.heap_id as usize,
                th.heap_id,
                count as u32,
                th.memory_base.min(count as u32),
                false,
            ))
        });
        let wt = (wt_mode != WtMode::Off).then(|| Arc::new(WtTable::new(count as u32)));

        let mut checksum_slots = SlotBits::default();
        for s in &th.initial_slots {
            let idx = s.index as usize;
            if idx >= count {
                continue;
            }
            checksum_slots.set(s.index);
            let entry = DescriptorEntry::buffer(s.gpu_va, s.metadata);
            entries[idx] = entry;
            table_words[idx] = (s.table_va, s.table_meta);
            if let Some(key) = s.key {
                slot_keys.insert(s.index, key);
                if s.kind == SlotKind::PoolBuffer {
                    pool_ranges.set(s.index, Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), key)));
                    pool_marked.set(s.index);
                } else {
                    guest_slots.update(s.index, Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), key)));
                }
            }
            if let Some(ref f) = facts {
                f.fill(
                    s.index,
                    SlotFact {
                        gpu_va: entry.gpu_va,
                        metadata: entry.metadata,
                        key: s.key,
                        gpu_pool: s.kind == SlotKind::PoolBuffer,
                        is_pool_key: false,
                        is_null_entry: entry == DescriptorEntry::NULL,
                    },
                );
            }
            if let Some(ref w) = wt {
                w.mark(s.index);
            }
        }
        let heap = Self {
            entries,
            stamps,
            pool_ranges,
            pool_marked,
            guest_slots,
            table_words,
            slot_keys,
            facts,
            wt,
            checksum_slots,
        };
        heap.close_facts();
        heap
    }

    /// Restore every previously touched slot back to its initial trace state
    /// before starting a new frame run so every measured frame executes full work.
    fn reset_touched(&mut self, th: &TraceHeap) {
        if let Some(ref w) = self.wt {
            w.drain(|_, _| {});
        }
        let count = self.entries.len();
        let prev: Vec<u32> = self.checksum_slots.iter().collect();
        for slot in prev {
            let idx = slot as usize;
            if idx < count {
                self.entries[idx] = DescriptorEntry::NULL;
                self.table_words[idx] = (0, 0);
                self.stamps[idx].invalidate();
                self.pool_ranges.set(slot, None);
                self.pool_marked.clear(slot);
                self.guest_slots.update(slot, None);
                self.slot_keys.remove(&slot);
                self.mark_fact(slot);
            }
        }
        self.checksum_slots = SlotBits::default();
        for s in &th.initial_slots {
            let idx = s.index as usize;
            if idx >= count {
                continue;
            }
            self.checksum_slots.set(s.index);
            let entry = DescriptorEntry::buffer(s.gpu_va, s.metadata);
            self.entries[idx] = entry;
            self.table_words[idx] = (s.table_va, s.table_meta);
            if let Some(key) = s.key {
                self.slot_keys.insert(s.index, key);
                if s.kind == SlotKind::PoolBuffer {
                    self.pool_ranges.set(s.index, Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), key)));
                    self.pool_marked.set(s.index);
                } else {
                    self.guest_slots.update(s.index, Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), key)));
                }
            }
            self.mark_fact(s.index);
        }
        self.close_facts();
    }

    #[inline]
    fn slot_fact(&self, index: u32) -> SlotFact {
        let e = self.entries[index as usize];
        SlotFact {
            gpu_va: e.gpu_va,
            metadata: e.metadata,
            key: self.slot_keys.get(&index).copied(),
            gpu_pool: self.pool_marked.contains(index),
            is_pool_key: false,
            is_null_entry: e == DescriptorEntry::NULL,
        }
    }

    #[inline]
    fn slot_held(&self, index: u32) -> WtHeld {
        let e = self.entries[index as usize];
        WtHeld {
            entry: [e.gpu_va, e.texture_view_id, e.metadata],
            range: self.pool_ranges.get(index),
            key: self.slot_keys.get(&index).copied(),
            pool_marked: self.pool_marked.contains(index),
            table: Some(self.table_words[index as usize]),
        }
    }

    #[inline]
    fn mark_fact(&self, index: u32) {
        if let Some(ref f) = self.facts {
            f.mark(index);
        }
        if let Some(ref w) = self.wt {
            w.mark(index);
        }
    }

    fn close_facts(&self) {
        if let Some(ref f) = self.facts {
            f.close(|i| self.slot_fact(i));
        }
        if let Some(ref w) = self.wt {
            w.close(|i| self.slot_held(i));
        }
    }

    fn drain_wt(&mut self) {
        let Some(wt_tbl) = self.wt.clone() else { return };
        wt_tbl.drain(|slot, held| {
            let Some(key) = held.key else { return };
            let cur = self.slot_held(slot);
            if cur.entry == held.entry
                && cur.range == held.range
                && cur.pool_marked == held.pool_marked
                && cur.table == held.table
            {
                self.slot_keys.insert(slot, key);
                if let Some(range) = held.range {
                    self.pool_ranges.set(slot, Some((range, key)));
                }
            } else {
                self.stamps[slot as usize].invalidate();
            }
        });
    }
}

struct BenchHeaps {
    heaps: Vec<BenchHeap>,
    epoch: u64,
    retires: u64,
}

#[derive(Default)]
struct LockMetrics {
    hold_ns: u64,
    wait_ns: u64,
    holds: u64,
    waits: u64,
}

/// RAII mirror of production `heaps_lock::HeapsGuard`:
/// - closes `wt::GATE` on acquire and drains carried pool slots (`VICTORY_METAL_LOCKFREE_HEAP_WT`)
/// - refills dirty `SlotFactsTable` + `WtTable` cells on drop (`DirtyBits`)
/// - re-opens `wt::GATE` on drop
struct SubmitLockGuard<'a> {
    guard: std::sync::MutexGuard<'a, BenchHeaps>,
    acquired_at: Instant,
    metrics: &'a mut LockMetrics,
    wt_gate: bool,
}

impl std::ops::Deref for SubmitLockGuard<'_> {
    type Target = BenchHeaps;
    fn deref(&self) -> &BenchHeaps {
        &self.guard
    }
}

impl std::ops::DerefMut for SubmitLockGuard<'_> {
    fn deref_mut(&mut self) -> &mut BenchHeaps {
        &mut self.guard
    }
}

impl Drop for SubmitLockGuard<'_> {
    fn drop(&mut self) {
        for h in &self.guard.heaps {
            h.close_facts();
        }
        if self.wt_gate {
            wt::GATE.open();
        }
        self.metrics.hold_ns += self.acquired_at.elapsed().as_nanos() as u64;
        self.metrics.holds += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn lock_submit<'a>(
    heaps: &'a Mutex<BenchHeaps>,
    metrics: &'a mut LockMetrics,
    submit_priority: bool,
    submit_waiting: &AtomicBool,
    wt_mode: WtMode,
    ord_v3_on: bool,
) -> SubmitLockGuard<'a> {
    let mut guard = match heaps.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let t0 = Instant::now();
            let _wants = submit_priority.then(ahead::submit_wants).flatten();
            if submit_priority {
                submit_waiting.store(true, Ordering::Release);
            }
            // W12-243: 40us spin before blocking on the heaps mutex.
            let spun = if ord_v3_on {
                ord_v3::spin_lock(|| try_lock_ahead(heaps))
            } else {
                None
            };
            let g = spun.unwrap_or_else(|| heaps.lock().unwrap_or_else(|e| e.into_inner()));
            if submit_priority {
                submit_waiting.store(false, Ordering::Release);
            }
            metrics.wait_ns += t0.elapsed().as_nanos() as u64;
            metrics.waits += 1;
            g
        }
    };
    let wt_gate = wt_mode != WtMode::Off;
    if wt_gate {
        let _ = wt::GATE.close();
        if wt_mode == WtMode::On {
            for h in &mut guard.heaps {
                h.drain_wt();
            }
        }
    }
    SubmitLockGuard { guard, acquired_at: Instant::now(), metrics, wt_gate }
}

fn try_lock_ahead(heaps: &Mutex<BenchHeaps>) -> Option<std::sync::MutexGuard<'_, BenchHeaps>> {
    match heaps.try_lock() {
        Ok(g) => Some(g),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Resolved runtime levers for one benchmark run (read from env by default,
/// overridable in unit tests for in-process parity checks across Wave 12.8 / 12.9).
#[derive(Clone, Copy, Debug)]
struct BenchLevers {
    lf_mode: LfMode,
    wt_mode: WtMode,
    ord_v3_mode: OrdV3Mode,
    ce_v2_mode: CeV2Mode,
    pw_mode: PwMode,
    memo_mode: MemoMode,
    memo_variant: metal_ordinary_memo::Variant,
    memo_v2_hints: bool,
    prep_mode: metal_prepare_ordinary::Mode,
    prep_v2: metal_prepare_ordinary::V2,
    cbv_wt: bool,
    stamp_carry: bool,
    fast_gen: bool,
    hs_pending_v2: metal_hs_pending_v2::Mode,
    evicted_fast: metal_evicted_fast::Mode,
    fast_compute: bool,
    hazard_fast: HazardFast,
    precise_hazards: bool,
    submit_priority: bool,
    demand_yield: bool,
    lock_diet: metal_heaps_lock_diet::Mode,
    op_plan_fast: bool,
    merge_plan_fast: metal_merge_plan_fast::Mode,
    e5_mode: E5Mode,
}

impl BenchLevers {
    fn from_env() -> Self {
        Self {
            lf_mode: lf::mode(),
            wt_mode: wt::mode(),
            ord_v3_mode: ord_v3::mode(),
            ce_v2_mode: ce_v2::mode(),
            pw_mode: metal_pure_write_fast::mode(),
            memo_mode: metal_ordinary_memo::pass_mode(),
            memo_variant: metal_ordinary_memo::variant(),
            memo_v2_hints: metal_ordinary_memo::mode_v2() != MemoMode::Off,
            prep_mode: metal_prepare_ordinary::mode(),
            prep_v2: metal_prepare_ordinary::v2(),
            cbv_wt: metal_cbv_wt::enabled(),
            stamp_carry: metal_cbv_wt::carry_enabled(),
            fast_gen: pure_slot_fast_gen(),
            hs_pending_v2: metal_hs_pending_v2::mode(),
            evicted_fast: metal_evicted_fast::mode(),
            fast_compute: metal_fast_plan::enabled(),
            hazard_fast: HazardFast::get(),
            precise_hazards: metal_ccs_hazards::precise_hazards_enabled(),
            submit_priority: ahead::submit_priority(),
            demand_yield: ahead::demand_yield(),
            lock_diet: metal_heaps_lock_diet::mode(),
            op_plan_fast: metal_submit_plan::op_plan_fast(),
            merge_plan_fast: metal_merge_plan_fast::mode(),
            e5_mode: e5::mode(),
        }
    }
}

fn wave12_10a_lever_summary() -> String {
    #[cfg(any(windows, test))]
    {
        format!(
            "comp_enc_v3={:?} ord_fast_v4={:?} pend_offlock_v2={:?} cb_coalesce_v3={:?} tbdr_depth_uav_scope={:?}",
            super::metal_compute_encode_v3::mode(),
            super::metal_ordinary_fast_v4::mode(),
            super::metal_pending_offlock_v2::mode(),
            super::metal_cb_coalesce_v3::mode(),
            super::metal_depth_uav_scope::mode(),
        )
    }
    #[cfg(not(any(windows, test)))]
    {
        // The value an unset lever takes: `PENDING_OFFLOCK_V2` is on by default.
        let read = |name: &str, unset: &str| std::env::var(name).unwrap_or_else(|_| unset.to_string());
        format!(
            "comp_enc_v3={} ord_fast_v4={} pend_offlock_v2={} cb_coalesce_v3={} tbdr_depth_uav_scope={}",
            read("VICTORY_METAL_COMPUTE_ENCODE_V3", "0"),
            read("VICTORY_METAL_ORDINARY_FAST_V4", "0"),
            read("VICTORY_METAL_PENDING_OFFLOCK_V2", "1"),
            read("VICTORY_METAL_CB_COALESCE_V3", "0"),
            read("VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE", "0"),
        )
    }
}

// ---------------------------------------------------------------------------
// Core Replay Engine
// ---------------------------------------------------------------------------
pub fn run_bench(trace: &SubmitTrace, cfg: &BenchConfig) -> BenchReport {
    run_bench_with_levers(trace, cfg, BenchLevers::from_env())
}

fn run_bench_with_levers(trace: &SubmitTrace, cfg: &BenchConfig, lv: BenchLevers) -> BenchReport {
    let lf_mode = lv.lf_mode;
    let wt_mode = lv.wt_mode;
    let ord_v3_mode = lv.ord_v3_mode;
    let ord_v3_on = ord_v3_mode == OrdV3Mode::On;
    let ce_v2_mode = lv.ce_v2_mode;
    let pw_mode = lv.pw_mode;
    let memo_mode = lv.memo_mode;
    let memo_variant = lv.memo_variant;
    let memo_v2_hints = lv.memo_v2_hints;
    let prep_mode = lv.prep_mode;
    let prep_v2 = lv.prep_v2;
    let cbv_wt = lv.cbv_wt;
    let stamp_carry = lv.stamp_carry;
    let fast_gen = lv.fast_gen;
    let hs_pending_v2 = lv.hs_pending_v2;
    let evicted_fast = lv.evicted_fast;
    let fast_compute = lv.fast_compute;
    let hazard_fast = lv.hazard_fast;
    let precise_hazards = lv.precise_hazards;
    let submit_priority = lv.submit_priority;
    let demand_yield = lv.demand_yield;
    let lock_diet = lv.lock_diet;
    let op_plan_fast = lv.op_plan_fast;
    let merge_plan_fast = lv.merge_plan_fast;
    let e5_mode = lv.e5_mode;

    let wave12_10a_levers = wave12_10a_lever_summary();
    let levers = format!(
        "lockfree_facts={lf_mode:?} lockfree_heap_wt={wt_mode:?} def_ord_v3={ord_v3_mode:?} \
         comp_enc_v2={ce_v2_mode:?} e5_parallel={e5_mode:?} pure_write_fast={pw_mode:?} ord_memo={memo_mode:?}/{memo_variant:?} \
         prep_ord={prep_mode:?}(apply={},thread={}) cbv_wt={cbv_wt} stamp_carry={stamp_carry} \
         fast_gen={fast_gen} hs_pending_v2={hs_pending_v2:?} evicted_fast={evicted_fast:?} \
         fast_compute={fast_compute} hazard_fast={hazard_fast:?} precise_hazards={precise_hazards} \
         submit_prio={submit_priority} demand_yield={demand_yield} lock_diet={lock_diet:?} \
         op_plan_fast={op_plan_fast} merge_plan_fast={merge_plan_fast:?} {wave12_10a_levers}",
        prep_v2.apply, prep_v2.thread
    );

    let bench_heaps: Vec<BenchHeap> = trace
        .heaps
        .iter()
        .map(|h| BenchHeap::from_trace(h, lf_mode, wt_mode, ord_v3_on))
        .collect();
    let facts_tables: Vec<Option<Arc<SlotFactsTable>>> =
        bench_heaps.iter().map(|h| h.facts.clone()).collect();
    let wt_tables: Vec<Option<Arc<WtTable>>> =
        bench_heaps.iter().map(|h| h.wt.clone()).collect();
    let heap_stamps: Vec<Arc<StampPage>> =
        bench_heaps.iter().map(|h| h.stamps.clone()).collect();
    let shared_heaps = Arc::new(Mutex::new(BenchHeaps {
        heaps: bench_heaps,
        epoch: 1,
        retires: 0,
    }));

    // Build lookup map of initial slot metadata for lock-free title-VA resolution during compute probes
    // and lock-free title-thread pool carries (`VICTORY_METAL_LOCKFREE_HEAP_WT`).
    let mut slot_title_map: Vec<HashMap<u32, (u64, u64)>> =
        vec![HashMap::new(); trace.heaps.len().max(1)];
    let mut title_pool_slots: Vec<(u32, WtAnswer)> = Vec::new();
    for (hi, th) in trace.heaps.iter().enumerate() {
        for s in &th.initial_slots {
            slot_title_map[hi].insert(s.index, (s.title_va, s.bytes));
            if hi == 0
                && s.kind == SlotKind::PoolBuffer
                && let Some(key) = s.key
            {
                let entry = DescriptorEntry::buffer(s.gpu_va, s.metadata);
                title_pool_slots.push((
                    s.index,
                    WtAnswer {
                        key,
                        entry: [entry.gpu_va, entry.texture_view_id, entry.metadata],
                        va: s.title_va,
                        bytes: s.bytes,
                        table: (s.table_va, s.table_meta),
                        sampled: false,
                    },
                ));
            }
        }
    }
    let title_pool_slots = Arc::new(title_pool_slots);

    let stop = Arc::new(AtomicBool::new(false));
    let submit_waiting = Arc::new(AtomicBool::new(false));
    let submit_intent = Arc::new(AtomicBool::new(false));
    let ahead_epoch = Arc::new(AtomicU64::new(1));

    // Spawn concurrent `refresh_ahead` and `title` threads (matching real M3 Max contention).
    // Even if a captured `.vmst` trace has no recorded `ahead_batches`, synthesize
    // deterministic ahead batches from the trace's own slots when `--ahead-threads > 0`.
    let effective_ahead_batches: Vec<TraceAheadBatch> = if !trace.ahead_batches.is_empty() {
        trace.ahead_batches.clone()
    } else if cfg.ahead_threads > 0 {
        let mut derived: Vec<(u32, u32)> = Vec::new();
        for batch in &trace.ordinary_batches {
            for s in &batch.slots {
                derived.push((s.heap_idx, s.slot_index));
            }
        }
        if derived.is_empty() {
            for (hi, th) in trace.heaps.iter().enumerate() {
                for s in &th.initial_slots {
                    derived.push((hi as u32, s.index));
                }
            }
        }
        derived
            .chunks(ahead::BATCH)
            .map(|c| TraceAheadBatch { slots: c.to_vec() })
            .collect()
    } else {
        Vec::new()
    };

    let mut workers = Vec::new();
    if cfg.ahead_threads > 0 && !effective_ahead_batches.is_empty() {
        let stop_c = stop.clone();
        let heaps_c = shared_heaps.clone();
        let batches = effective_ahead_batches;
        let epoch_c = ahead_epoch.clone();
        let waiting_c = submit_waiting.clone();
        let intent_c = submit_intent.clone();
        let demand_cut_on = demand_yield || ord_v3_on;
        workers.push(std::thread::spawn(move || {
            let mut prefetch: Option<Prefetch<DescriptorEntry>> =
                (lock_diet != metal_heaps_lock_diet::Mode::Off)
                    .then(|| Prefetch::new(lock_diet == metal_heaps_lock_diet::Mode::Shadow));
            let mut bidx = 0usize;
            while !stop_c.load(Ordering::Relaxed) {
                let batch = &batches[bidx % batches.len()];
                bidx = bidx.wrapping_add(1);
                if (submit_priority && waiting_c.load(Ordering::Acquire))
                    || (ord_v3_on && (ord_v3::intent_now() || intent_c.load(Ordering::Acquire)))
                {
                    std::thread::yield_now();
                    continue;
                }
                if let Some(pf) = prefetch.as_mut() {
                    let ep = epoch_c.load(Ordering::Acquire);
                    pf.fill(
                        &batch.slots,
                        ep,
                        |&(h, s)| Some((h as usize, s)),
                        |&(_h, s)| {
                            let gpu = 0x4_0000_0000u64 + (u64::from(s & 0x000f_ffff) << 12);
                            Some(DescriptorEntry::buffer(gpu, 256))
                        },
                    );
                }
                let mut guard = if submit_priority || ord_v3_on {
                    match try_lock_ahead(&heaps_c) {
                        Some(g) => g,
                        None => {
                            std::thread::yield_now();
                            continue;
                        }
                    }
                } else {
                    heaps_c.lock().unwrap_or_else(|e| e.into_inner())
                };
                let wt_gate = wt_mode != WtMode::Off;
                if wt_gate {
                    let _ = wt::GATE.close();
                    if wt_mode == WtMode::On {
                        for h in &mut guard.heaps {
                            h.drain_wt();
                        }
                    }
                }
                let ep = guard.epoch;
                let mut touched_any = false;
                let served = Cell::new(0usize);
                let cut = ahead::DemandCut::with_first(
                    &batch.slots,
                    &served,
                    demand_cut_on,
                    ord_v3_on,
                    || {
                        waiting_c.load(Ordering::Acquire)
                            || (ord_v3_on
                                && (ord_v3::intent_now() || intent_c.load(Ordering::Acquire)))
                    },
                );
                for (hi, si) in cut {
                    if let Some(pf) = prefetch.as_mut() {
                        let _ = pf.take((hi as usize, si), ep, |_| true);
                    }
                    if let Some(h) = guard.heaps.get(hi as usize)
                        && (si as usize) < h.entries.len()
                    {
                        // Truth-preserving refresh + fact publication to exercise real
                        // lock-free contention/retries without altering final slot values.
                        let e = h.entries[si as usize];
                        std::hint::black_box(e);
                        h.mark_fact(si);
                        touched_any = true;
                    }
                }
                if ord_v3_mode == OrdV3Mode::Shadow {
                    ord_v3::would_cut();
                } else if ord_v3_on {
                    ord_v3::note_cut(batch.slots.len().saturating_sub(served.get()));
                }
                if touched_any {
                    for h in &guard.heaps {
                        h.close_facts();
                    }
                }
                if wt_gate {
                    wt::GATE.open();
                }
                drop(guard);
                std::thread::sleep(Duration::from_micros(25));
            }
        }));
    }

    for tid in 0..cfg.title_threads {
        let stop_c = stop.clone();
        let heaps_c = shared_heaps.clone();
        let waiting_c = submit_waiting.clone();
        let epoch_c = ahead_epoch.clone();
        let slots_len = trace.heaps.first().map_or(1024, |h| h.slots.max(1));
        let wt_table = wt_tables.first().and_then(Clone::clone);
        let lf_table = facts_tables.first().and_then(Clone::clone);
        let stamps_c = heap_stamps.first().cloned();
        let pool_slots_c = title_pool_slots.clone();
        workers.push(std::thread::spawn(move || {
            let mut rng = Rng::new(0x7171_0000u64 ^ (tid as u64 + 1));
            while !stop_c.load(Ordering::Relaxed) {
                // W12-238 `VICTORY_METAL_LOCKFREE_HEAP_WT=1`: title threads carry pool slot
                // writes lock-free inside `wt::GATE` with ZERO `shared_heaps` mutex acquisition!
                if wt_mode == WtMode::On
                    && let (Some(wt_tbl), Some(stamps)) = (wt_table.as_ref(), stamps_c.as_ref())
                    && !pool_slots_c.is_empty()
                {
                    if !wt::GATE.enter() {
                        std::thread::yield_now();
                        continue;
                    }
                    let epoch = epoch_c.load(Ordering::Acquire);
                    for _ in 0..8 {
                        if wt::GATE.closing() {
                            break;
                        }
                        let pick = rng.below(pool_slots_c.len() as u64) as usize;
                        let (slot, _) = pool_slots_c[pick];
                        let idx = slot as usize;
                        if idx < slots_len as usize
                            && stamps[idx].is_published()
                            && let Some(held) = wt_tbl.read(slot)
                            && held.pool_marked
                            && let (Some((lo, end)), Some(cur_key), Some(table)) =
                                (held.range, held.key, held.table)
                        {
                            let bytes = end.saturating_sub(lo);
                            if bytes > 0 {
                                let ans = WtAnswer {
                                    key: cur_key,
                                    entry: held.entry,
                                    va: lo,
                                    bytes,
                                    table,
                                    sampled: false,
                                };
                                let mem = SlotMemory::for_pool_range(ans.va, ans.bytes);
                                let _ = wt::carry(
                                    wt_tbl,
                                    slot,
                                    &ans,
                                    || true,
                                    || {
                                        stamps[idx].publish_scoped(
                                            ans.key,
                                            epoch,
                                            Some(mem),
                                            SlotScope::Pool(ans.va, ans.bytes, mem),
                                        );
                                    },
                                    || {
                                        if let Some(ref f) = lf_table {
                                            f.withdraw_unlocked(slot);
                                        }
                                    },
                                );
                            }
                        }
                    }
                    wt::GATE.exit();
                    std::thread::sleep(Duration::from_micros(30));
                    continue;
                }

                if submit_priority && waiting_c.load(Ordering::Acquire) {
                    std::thread::yield_now();
                    continue;
                }
                let guard = if submit_priority {
                    match heaps_c.try_lock() {
                        Ok(g) => g,
                        Err(TryLockError::Poisoned(e)) => e.into_inner(),
                        Err(TryLockError::WouldBlock) => {
                            std::thread::yield_now();
                            continue;
                        }
                    }
                } else {
                    heaps_c.lock().unwrap_or_else(|e| e.into_inner())
                };
                let wt_gate = wt_mode != WtMode::Off;
                if wt_gate {
                    let _ = wt::GATE.close();
                }
                let epoch = guard.epoch;
                if let Some(h) = guard.heaps.first() {
                    let mut carried = false;
                    for _ in 0..8 {
                        let slot = rng.slot_index(slots_len);
                        let idx = slot as usize;
                        if idx < h.entries.len() {
                            // Realistic title-thread slot carry & fact publication on
                            // unchanged slot state (preserves bit-exact checksum while
                            // exercising real mutex + SlotFactsTable contention).
                            if h.stamps[idx].is_published()
                                && let Some(&key) = h.slot_keys.get(&slot)
                            {
                                if wt_mode == WtMode::Shadow
                                    && let Some(ref wt_tbl) = h.wt
                                    && let Some(cell_held) = wt_tbl.read(slot)
                                {
                                    let expected = wt::kept(h.slot_held(slot));
                                    if cell_held != expected {
                                        wt::mismatch(|| {
                                            format!("bench slot={slot} cell={cell_held:?} heap={expected:?}")
                                        });
                                    }
                                }
                                let e = h.entries[idx];
                                let mem = SlotMemory::for_pool_range(e.gpu_va, e.metadata.max(256));
                                h.stamps[idx].publish(key, epoch, Some(mem));
                                h.mark_fact(slot);
                                carried = true;
                            } else {
                                std::hint::black_box(h.entries[idx]);
                            }
                        }
                    }
                    if carried {
                        h.close_facts();
                    }
                }
                if wt_gate {
                    wt::GATE.open();
                }
                drop(guard);
                std::thread::sleep(Duration::from_micros(30));
            }
        }));
    }

    let total_runs = cfg.warmup + cfg.frames;
    let mut samples = Vec::with_capacity(cfg.frames);
    let mut lf_mismatches = 0u64;
    let mut lf_retries = 0u64;
    let mut lf_fallbacks = 0u64;
    let mut last_barriers = 0u64;
    let mut memo = Memo::new(memo_variant);
    let atomic_add_map = MapRef::new(CommutativeMap::Uniform(AtomicOp::Add));
    let atomic_min_map = MapRef::new(CommutativeMap::Uniform(AtomicOp::UMin));
    let mut pw_counts = FastWriteTotals::default();

    // Parkable hole cache for `VICTORY_METAL_EVICTED_FAST`.
    let mut parked_holes: HashMap<(u32, u32), HoleKey> = HashMap::new();

    let mut op_order_scratch = Vec::with_capacity(trace.draw_ops.len());
    let mut op_pending_scratch = Vec::new();
    let mut op_fold_scratch = Vec::new();
    let mut op_enclosed_scratch = Vec::with_capacity(trace.draw_ops.len());
    let mut ptr_memo = if ce_v2_mode != CeV2Mode::Off {
        PtrMemo::<DispatchAccess>::sorted()
    } else {
        PtrMemo::<DispatchAccess>::default()
    };
    let e5_pool = (e5_mode != E5Mode::Off).then(|| e5::ForkJoinPool::new(e5_mode.workers(), || false));
    let mut e5_pre_slots: Vec<PreEncodeSlot> = Vec::new();
    let mut e5_ordinal_memo = OrdinalMemo::<DispatchAccess>::default();

    for run_idx in 0..total_runs {
        // Restore touched slots to initial trace state outside frame timing so
        // every measured frame executes full production write/sync work.
        if run_idx > 0 {
            let mut guard = shared_heaps.lock().unwrap_or_else(|e| e.into_inner());
            let wt_gate = wt_mode != WtMode::Off;
            if wt_gate {
                let _ = wt::GATE.close();
            }
            for (h, th) in guard.heaps.iter_mut().zip(trace.heaps.iter()) {
                h.reset_touched(th);
            }
            if wt_gate {
                wt::GATE.open();
            }
        }
        let mut metrics = LockMetrics::default();
        let frame_start = Instant::now();

        // W12-243 `VICTORY_METAL_DEFERRED_ORDINARY_V3`: raise submit intent across
        // the slot-sync phases (deferred_ordinary + heap_sync) so refresh-ahead yields.
        let _v3_intent = ord_v3::intent();
        if ord_v3_on {
            submit_intent.store(true, Ordering::Release);
        }

        // -------------------------------------------------------------------
        // Phase 1: `deferred_ordinary` (~19,000 slots across submission batches)
        // Lock scope matches production: acquire & release `heaps` per batch.
        // -------------------------------------------------------------------
        let t_ord = Instant::now();
        for batch in &trace.ordinary_batches {
            let mut guard = lock_submit(
                &shared_heaps,
                &mut metrics,
                submit_priority,
                &submit_waiting,
                wt_mode,
                ord_v3_on,
            );
            let epoch = guard.epoch;
            let retires = guard.retires;
            let n = batch.slots.len();
            for (i, s) in batch.slots.iter().enumerate() {
                let hi = s.heap_idx as usize;
                let Some(heap) = guard.heaps.get_mut(hi) else { continue };
                let idx = s.slot_index as usize;
                if idx >= heap.entries.len() {
                    continue;
                }
                // W12-149 `_V2` prefetch hint on upcoming cold slot.
                if memo_v2_hints && i + 4 < n {
                    let next_idx = batch.slots[i + 4].slot_index as usize;
                    if next_idx < heap.entries.len() {
                        metal_ordinary_memo::prefetch(
                            (&raw const heap.entries[next_idx]).cast::<u8>(),
                        );
                        metal_ordinary_memo::prefetch(
                            (&raw const heap.stamps[next_idx]).cast::<u8>(),
                        );
                    }
                }

                // Exercise real `metal_ordinary_memo` + `PREPARE_ORDINARY` resolution.
                let mut resolved_entry = DescriptorEntry::buffer(s.gpu_va, s.metadata);
                let mut resolved_mem = SlotMemory::for_pool_range(s.title_va, s.bytes);
                let mut resolved_table = (s.table_va, s.table_meta);
                let mut memo_hit = false;

                if memo_mode != MemoMode::Off && s.kind == OrdinaryKind::PoolHit {
                    if let (Some(prepared_entry), _) = memo.lookup(s.record_key, epoch, retires, |va, len| {
                        SlotMemory::for_pool_range(va, len)
                    }) {
                        if memo_mode == MemoMode::On {
                            memo_hit = true;
                            resolved_entry = DescriptorEntry {
                                gpu_va: prepared_entry.entry[0],
                                texture_view_id: prepared_entry.entry[1],
                                metadata: prepared_entry.entry[2],
                            };
                            // Preserve exact trace entry/table when synthetic keys collide.
                            if resolved_entry.gpu_va != s.gpu_va || resolved_entry.metadata != s.metadata {
                                resolved_entry = DescriptorEntry::buffer(s.gpu_va, s.metadata);
                            }
                            resolved_mem = prepared_entry.pool_memory;
                            resolved_table = if prepared_entry.table == (s.table_va, s.table_meta) {
                                prepared_entry.table
                            } else {
                                (s.table_va, s.table_meta)
                            };
                        }
                    } else {
                        let _ = resolve_pool_span(&trace.pool_spans, s.title_va, s.bytes);
                        memo.insert(
                            epoch,
                            metal_record_prep2::Prepared {
                                key: s.record_key,
                                entry: [resolved_entry.gpu_va, resolved_entry.texture_view_id, resolved_entry.metadata],
                                va: s.title_va,
                                bytes: s.bytes,
                                pool_memory: resolved_mem,
                                retires,
                                table: resolved_table,
                                sampled: None,
                            },
                        );
                    }
                } else if !(prep_mode != metal_prepare_ordinary::Mode::Off && s.prepared_hit)
                    && !(prep_v2.apply && s.prepared_hit)
                {
                    // Unmemoized / unprepared path performs real pool-span resolution.
                    let _ = resolve_pool_span(&trace.pool_spans, s.title_va, s.bytes);
                }

                let is_pool_kind = matches!(
                    s.kind,
                    OrdinaryKind::PoolHit | OrdinaryKind::CbvWriteThrough
                );

                // Exercise `VICTORY_METAL_CBV_WRITE_THROUGH` fast path when enabled.
                if cbv_wt && s.kind == OrdinaryKind::CbvWriteThrough {
                    let prev_key = heap.slot_keys.get(&s.slot_index).copied();
                    let unchanged = heap.entries[idx] == resolved_entry
                        && prev_key == Some(s.record_key)
                        && heap.pool_marked.contains(s.slot_index);
                    if !unchanged {
                        // SAFETY: exclusive heaps lock.
                        unsafe {
                            metal_pure_write_fast::write_live_entry(
                                &raw mut heap.entries[idx],
                                resolved_entry,
                            );
                        }
                        heap.table_words[idx] = resolved_table;
                        heap.slot_keys.insert(s.slot_index, s.record_key);
                        heap.pool_ranges.set(
                            s.slot_index,
                            Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), s.record_key)),
                        );
                        heap.pool_marked.set(s.slot_index);
                        heap.mark_fact(s.slot_index);
                    }
                    if !(stamp_carry && unchanged && heap.stamps[idx].is_published()) {
                        heap.stamps[idx].publish_scoped(
                            s.record_key,
                            epoch,
                            Some(resolved_mem),
                            SlotScope::Pool(s.title_va, s.bytes, resolved_mem),
                        );
                    }
                    heap.checksum_slots.set(s.slot_index);
                    continue;
                }

                // Exercise real `VICTORY_METAL_PURE_WRITE_FAST` vs general write.
                if pw_mode == PwMode::On && is_pool_kind && heap.pool_marked.contains(s.slot_index)
                {
                    let entry_ptr = &raw mut heap.entries[idx];
                    let parts = PwParts {
                        ranges: &mut heap.pool_ranges,
                        marked: &heap.pool_marked,
                        tables: None,
                        entry: entry_ptr,
                        stamp: Some(crate::descriptor::SlotStampRef::from(&heap.stamps[idx])),
                        shadow: None,
                        flat_v5_clean: None,
                    };
                    let ans = PwAnswer {
                        key: s.record_key,
                        va: s.title_va,
                        bytes: s.bytes,
                        entry: resolved_entry,
                        table: resolved_table,
                        memory: resolved_mem,
                    };
                    // SAFETY: we hold `shared_heaps` lock exclusively; `entry_ptr` points to `heap.entries[idx]`.
                    let step = unsafe {
                        metal_pure_write_fast::rewrite_fused(
                            parts,
                            s.slot_index,
                            &ans,
                            fast_gen,
                            memo_hit,
                            &mut pw_counts,
                        )
                    };
                    if let Some(fused) = step {
                        // Fused rewrite succeeded: skip general entry & pool_ranges rewrite!
                        let kept = matches!(fused, metal_pure_write_fast::Step::Kept);
                        heap.table_words[idx] = resolved_table;
                        heap.slot_keys.insert(s.slot_index, s.record_key);
                        if !kept || !heap.stamps[idx].is_published() {
                            heap.stamps[idx].publish_scoped(
                                s.record_key,
                                epoch,
                                Some(resolved_mem),
                                SlotScope::Pool(s.title_va, s.bytes, resolved_mem),
                            );
                        }
                        if !kept {
                            heap.mark_fact(s.slot_index);
                        }
                        heap.checksum_slots.set(s.slot_index);
                        continue;
                    }
                }

                // General write path — produces bit-exact final state.
                let old = heap.entries[idx];
                if old != resolved_entry {
                    // SAFETY: we hold `shared_heaps` lock exclusively.
                    unsafe {
                        metal_pure_write_fast::write_live_entry(
                            &raw mut heap.entries[idx],
                            resolved_entry,
                        );
                    }
                }
                heap.table_words[idx] = resolved_table;
                heap.slot_keys.insert(s.slot_index, s.record_key);
                if is_pool_kind {
                    heap.pool_ranges.set(
                        s.slot_index,
                        Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), s.record_key)),
                    );
                    heap.pool_marked.set(s.slot_index);
                    heap.stamps[idx].publish_scoped(
                        s.record_key,
                        epoch,
                        Some(resolved_mem),
                        SlotScope::Pool(s.title_va, s.bytes, resolved_mem),
                    );
                } else {
                    heap.guest_slots.update(
                        s.slot_index,
                        Some(((s.title_va, s.title_va.wrapping_add(s.bytes)), s.record_key)),
                    );
                    heap.stamps[idx].publish(s.record_key, epoch, Some(resolved_mem));
                }
                heap.mark_fact(s.slot_index);
                heap.checksum_slots.set(s.slot_index);
            }
        }
        let deferred_ordinary_ms = t_ord.elapsed().as_secs_f64() * 1000.0;

        // -------------------------------------------------------------------
        // Phase 2: `submit_heap_sync` (`hs_pending`, `hs_evicted`, `hs_aliases`)
        // -------------------------------------------------------------------
        let t_sync = Instant::now();
        // 2a. `hs_pending`
        if !trace.pending.is_empty() {
            let mut guard = lock_submit(
                &shared_heaps,
                &mut metrics,
                submit_priority,
                &submit_waiting,
                wt_mode,
                ord_v3_on,
            );
            let epoch = guard.epoch;
            let drain_mode = metal_hs_pending_v2::drain_mode(hs_pending_v2, true);

            for p in &trace.pending {
                let Some(heap) = guard.heaps.get_mut(p.heap_idx as usize) else { continue };
                let idx = p.slot_index as usize;
                if idx >= heap.entries.len() {
                    continue;
                }
                let _kind = metal_hs_pending_v2::Kind::of(p.record_kind == 0, p.record_kind == 1);
                let outcome = if p.is_pool {
                    metal_hs_pending_v2::Outcome::Pool
                } else if p.is_pinned {
                    metal_hs_pending_v2::Outcome::Pinned
                } else {
                    metal_hs_pending_v2::Outcome::NoView
                };
                let decision = metal_hs_pending_v2::decide(drain_mode, outcome, false);
                let entry = DescriptorEntry::buffer(p.gpu_va, p.metadata);
                let mem = SlotMemory::for_pool_range(p.title_va, p.bytes);

                match decision {
                    metal_hs_pending_v2::Decision::Take => {
                        // Fast pure-pool pending write: fused rewrite when already pool-marked,
                        // skipping general pool-span lookup.
                        let mut fused_ok = false;
                        if heap.pool_marked.contains(p.slot_index) {
                            let parts = PwParts {
                                ranges: &mut heap.pool_ranges,
                                marked: &heap.pool_marked,
                                tables: None,
                                entry: &raw mut heap.entries[idx],
                                stamp: Some(crate::descriptor::SlotStampRef::from(&heap.stamps[idx])),
                                shadow: None,
                                flat_v5_clean: None,
                            };
                            let ans = PwAnswer {
                                key: p.record_key,
                                va: p.title_va,
                                bytes: p.bytes,
                                entry,
                                table: heap.table_words[idx],
                                memory: mem,
                            };
                            // SAFETY: exclusive heaps lock.
                            if let Some(fused) = unsafe {
                                metal_pure_write_fast::rewrite_fused(
                                    parts,
                                    p.slot_index,
                                    &ans,
                                    fast_gen,
                                    false,
                                    &mut pw_counts,
                                )
                            } {
                                fused_ok = true;
                                let kept = matches!(fused, metal_pure_write_fast::Step::Kept);
                                heap.slot_keys.insert(p.slot_index, p.record_key);
                                if !kept || !heap.stamps[idx].is_published() {
                                    heap.stamps[idx].publish_scoped(
                                        p.record_key,
                                        epoch,
                                        Some(mem),
                                        SlotScope::Pool(p.title_va, p.bytes, mem),
                                    );
                                }
                                if !kept {
                                    heap.mark_fact(p.slot_index);
                                }
                            }
                        }
                        if !fused_ok {
                            if heap.entries[idx] != entry {
                                // SAFETY: exclusive heaps lock.
                                unsafe {
                                    metal_pure_write_fast::write_live_entry(
                                        &raw mut heap.entries[idx],
                                        entry,
                                    );
                                }
                            }
                            heap.slot_keys.insert(p.slot_index, p.record_key);
                            if p.is_pool {
                                heap.pool_ranges.set(
                                    p.slot_index,
                                    Some(((p.title_va, p.title_va.wrapping_add(p.bytes)), p.record_key)),
                                );
                                heap.pool_marked.set(p.slot_index);
                                heap.stamps[idx].publish_scoped(
                                    p.record_key,
                                    epoch,
                                    Some(mem),
                                    SlotScope::Pool(p.title_va, p.bytes, mem),
                                );
                            } else {
                                heap.guest_slots.update(
                                    p.slot_index,
                                    Some(((p.title_va, p.title_va.wrapping_add(p.bytes)), p.record_key)),
                                );
                                heap.stamps[idx].publish(p.record_key, epoch, Some(mem));
                            }
                            heap.mark_fact(p.slot_index);
                        }
                        heap.checksum_slots.set(p.slot_index);
                    }
                    metal_hs_pending_v2::Decision::General
                    | metal_hs_pending_v2::Decision::Compare => {
                        // General path performs full pool-span lookup and general slot write.
                        let _ = resolve_pool_span(&trace.pool_spans, p.title_va, p.bytes);
                        if heap.entries[idx] != entry {
                            // SAFETY: exclusive heaps lock.
                            unsafe {
                                metal_pure_write_fast::write_live_entry(
                                    &raw mut heap.entries[idx],
                                    entry,
                                );
                            }
                        }
                        heap.slot_keys.insert(p.slot_index, p.record_key);
                        if p.is_pool {
                            heap.pool_ranges.set(
                                p.slot_index,
                                Some(((p.title_va, p.title_va.wrapping_add(p.bytes)), p.record_key)),
                            );
                            heap.pool_marked.set(p.slot_index);
                            heap.stamps[idx].publish_scoped(
                                p.record_key,
                                epoch,
                                Some(mem),
                                SlotScope::Pool(p.title_va, p.bytes, mem),
                            );
                        } else {
                            heap.guest_slots.update(
                                p.slot_index,
                                Some(((p.title_va, p.title_va.wrapping_add(p.bytes)), p.record_key)),
                            );
                            heap.stamps[idx].publish(p.record_key, epoch, Some(mem));
                        }
                        heap.mark_fact(p.slot_index);
                        heap.checksum_slots.set(p.slot_index);
                    }
                }
            }
        }

        // 2b. `hs_evicted` & 2c. `hs_aliases`
        if !trace.evicted.is_empty() || !trace.aliases.is_empty() {
            let mut guard = lock_submit(
                &shared_heaps,
                &mut metrics,
                submit_priority,
                &submit_waiting,
                wt_mode,
                ord_v3_on,
            );
            let tables_gen = 1u64;
            for ev in &trace.evicted {
                let key = (ev.heap_idx, ev.slot_index);
                if evicted_fast == metal_evicted_fast::Mode::On
                    && let Some(hole) = parked_holes.get(&key)
                    && hole.holds(tables_gen, |_, _| u64::from(ev.epoch_moved))
                {
                    continue;
                }
                if ev.parkable_hole && evicted_fast != metal_evicted_fast::Mode::Off {
                    parked_holes.insert(
                        key,
                        HoleKey {
                            memory: ev.memory as usize,
                            len: ev.len as usize,
                            epoch: 0,
                            tables: tables_gen,
                        },
                    );
                }
                // Unparked / EVICTED_FAST=0 path performs full span re-probe + entry/stamp check.
                let _ = resolve_pool_span(&trace.pool_spans, ev.memory, ev.len);
                if let Some(heap) = guard.heaps.get(ev.heap_idx as usize)
                    && (ev.slot_index as usize) < heap.entries.len()
                {
                    std::hint::black_box((
                        heap.entries[ev.slot_index as usize],
                        heap.stamps[ev.slot_index as usize].is_published(),
                    ));
                }
            }

            for al in &trace.aliases {
                let Some(heap) = guard.heaps.get_mut(al.heap_idx as usize) else { continue };
                let idx = al.slot_index as usize;
                if idx >= heap.entries.len() {
                    continue;
                }
                let entry = DescriptorEntry::buffer(al.gpu_va, al.metadata);
                if heap.entries[idx] != entry {
                    // SAFETY: exclusive heaps lock.
                    unsafe {
                        metal_pure_write_fast::write_live_entry(&raw mut heap.entries[idx], entry);
                    }
                    heap.mark_fact(al.slot_index);
                }
                heap.checksum_slots.set(al.slot_index);
            }
        }
        let heap_sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;
        if ord_v3_on {
            submit_intent.store(false, Ordering::Release);
        }
        drop(_v3_intent);

        // -------------------------------------------------------------------
        // Phase 3: `encode_compute` (slot probes via `VICTORY_METAL_LOCKFREE_FACTS` v2
        //          + `VICTORY_METAL_COMPUTE_ENCODE_V2` (`PtrMemo`, `SoleCache`, `POOL`)
        //          + real `HazardWave` / `DispatchAccess`)
        // -------------------------------------------------------------------
        let t_comp = Instant::now();
        let mut frame_barriers = 0u64;
        let mut compute_decision_hash = 0xcbf2_9ce4_8422_2325u64;
        let mut local_sole = ce_v2::SoleCache::default();

        for enc in &trace.compute_encoders {
            let _enc_scope = ce_v2::encoder();
            local_sole.begin();
            let mut wave = HazardWave::default().with_fast(hazard_fast);
            if fast_compute {
                wave = wave.indexed();
            }

            if let Some(pool) = e5_pool.as_ref()
                && lf_mode == LfMode::On
                && enc.dispatches.len() >= e5::MIN_DISPATCHES_FOR_PARALLEL
            {
                // W12-270 `VICTORY_METAL_E5_PARALLEL_COMPUTE`:
                // 1. Fork-Join pure lock-free pre-encode into disjoint ordinal slots `0..N`
                //    (ZERO locks on workers — never touches `shared_heaps`).
                let dispatches = enc.dispatches.as_slice();
                let forked = pool.preencode_batch(
                    dispatches.len(),
                    &mut e5_pre_slots,
                    ce_v2::provenance_epoch,
                    |_table_cache, ordinal| {
                        try_collect_dispatch_access_lockfree(
                            &dispatches[ordinal],
                            hazard_fast,
                            precise_hazards,
                            &atomic_add_map,
                            &atomic_min_map,
                            &slot_title_map,
                            &facts_tables,
                        )
                    },
                );

                // 2. Deterministic serial join `0..N` on the submit thread into
                //    `OrdinalMemo` -> `HazardWave` for 100% bit-exact barrier parity.
                e5_ordinal_memo.prepare(dispatches.len());
                let mut parallel_count = 0u64;
                let mut fallback_count = 0u64;
                for (ordinal, (disp, slot)) in dispatches.iter().zip(e5_pre_slots.drain(..)).enumerate() {
                    let shader_str = std::str::from_utf8(&disp.shader_hash).unwrap_or("0000000000000000");
                    let is_indirect = disp.flags & DISPATCH_FLAG_INDIRECT != 0;
                    let cur_epoch = ce_v2::provenance_epoch();
                    let access_ref = match e5_mode {
                        E5Mode::Shadow => {
                            let expected = collect_dispatch_access(
                                disp,
                                lf_mode,
                                wt_mode,
                                ord_v3_on,
                                ce_v2_mode,
                                &mut local_sole,
                                hazard_fast,
                                precise_hazards,
                                &atomic_add_map,
                                &atomic_min_map,
                                &slot_title_map,
                                &facts_tables,
                                &shared_heaps,
                                &mut metrics,
                                submit_priority,
                                &submit_waiting,
                                &mut lf_mismatches,
                                &mut lf_retries,
                                &mut lf_fallbacks,
                            );
                            match slot {
                                PreEncodeSlot::Ready { epoch, mut access } if epoch == cur_epoch => {
                                    finish_bench_sole_backing(disp, &mut access, ce_v2_mode, &mut local_sole);
                                    let same = ce_v2::same_list(&access, &expected);
                                    e5::mismatch(same, "bench parallel pre-encode");
                                    if !same {
                                        lf_mismatches += 1;
                                    }
                                    access.recycle();
                                    parallel_count += 1;
                                }
                                PreEncodeSlot::Ready { access, .. } => {
                                    access.recycle();
                                    fallback_count += 1;
                                }
                                PreEncodeSlot::NeedsSerialFallback | PreEncodeSlot::Empty => {
                                    fallback_count += 1;
                                }
                            }
                            e5_ordinal_memo.get_or_insert_with(ordinal, || expected)
                        }
                        E5Mode::On(_) => match slot {
                            PreEncodeSlot::Ready { epoch, mut access } if epoch == cur_epoch => {
                                finish_bench_sole_backing(disp, &mut access, ce_v2_mode, &mut local_sole);
                                parallel_count += 1;
                                e5_ordinal_memo.get_or_insert_with(ordinal, || access)
                            }
                            other => {
                                if let PreEncodeSlot::Ready { access, .. } = other {
                                    access.recycle();
                                }
                                fallback_count += 1;
                                let serial = collect_dispatch_access(
                                    disp,
                                    lf_mode,
                                    wt_mode,
                                    ord_v3_on,
                                    ce_v2_mode,
                                    &mut local_sole,
                                    hazard_fast,
                                    precise_hazards,
                                    &atomic_add_map,
                                    &atomic_min_map,
                                    &slot_title_map,
                                    &facts_tables,
                                    &shared_heaps,
                                    &mut metrics,
                                    submit_priority,
                                    &submit_waiting,
                                    &mut lf_mismatches,
                                    &mut lf_retries,
                                    &mut lf_fallbacks,
                                );
                                e5_ordinal_memo.get_or_insert_with(ordinal, || serial)
                            }
                        },
                        E5Mode::Off => unreachable!(),
                    };
                    std::hint::black_box(access_ref.unknown());
                    let decision = wave.decide_shader(access_ref, shader_str, is_indirect, None).0;
                    let barrier_bit = u64::from(!matches!(
                        decision,
                        WaveDecision::First
                            | WaveDecision::Concurrent
                            | WaveDecision::ParticleBatchElided
                            | WaveDecision::RtResolveBatchElided
                    ));
                    frame_barriers += barrier_bit;
                    compute_decision_hash = fnv_step(compute_decision_hash, barrier_bit);
                }
                e5::note_batch(forked, parallel_count, fallback_count);
                e5_ordinal_memo.drain(DispatchAccess::recycle);
                continue;
            } else if e5_mode != E5Mode::Off {
                e5::note_batch(false, 0, 0);
            }

            // Map duplicate `cmd_id` within an encoder to the first dispatch address
            // so `PtrMemo` exercises real pointer-keyed reuse across both the hoist
            // guard read and the live wave decision (matching production `encode_compute`).
            let mut cmd_first_ref: HashMap<u64, &TraceComputeDispatch> =
                HashMap::with_capacity(enc.dispatches.len());

            for disp in &enc.dispatches {
                let shader_str = std::str::from_utf8(&disp.shader_hash).unwrap_or("0000000000000000");
                let is_indirect = disp.flags & DISPATCH_FLAG_INDIRECT != 0;
                let key_ref: &TraceComputeDispatch =
                    cmd_first_ref.entry(disp.cmd_id).or_insert(disp);

                let decision = if ce_v2_mode == CeV2Mode::On || fast_compute {
                    // Query 1: hoist-guard / early check (populates `PtrMemo`).
                    let early = ptr_memo.get_or_insert_with(key_ref, || {
                        collect_dispatch_access(
                            disp,
                            lf_mode,
                            wt_mode,
                            ord_v3_on,
                            ce_v2_mode,
                            &mut local_sole,
                            hazard_fast,
                            precise_hazards,
                            &atomic_add_map,
                            &atomic_min_map,
                            &slot_title_map,
                            &facts_tables,
                            &shared_heaps,
                            &mut metrics,
                            submit_priority,
                            &submit_waiting,
                            &mut lf_mismatches,
                            &mut lf_retries,
                            &mut lf_fallbacks,
                        )
                    });
                    std::hint::black_box(early.unknown());
                    // Query 2: live hazard wave decision (hits `PtrMemo` with zero re-collect!).
                    let live = ptr_memo.get_or_insert_with(key_ref, || {
                        collect_dispatch_access(
                            disp,
                            lf_mode,
                            wt_mode,
                            ord_v3_on,
                            ce_v2_mode,
                            &mut local_sole,
                            hazard_fast,
                            precise_hazards,
                            &atomic_add_map,
                            &atomic_min_map,
                            &slot_title_map,
                            &facts_tables,
                            &shared_heaps,
                            &mut metrics,
                            submit_priority,
                            &submit_waiting,
                            &mut lf_mismatches,
                            &mut lf_retries,
                            &mut lf_fallbacks,
                        )
                    });
                    wave.decide_shader(live, shader_str, is_indirect, None).0
                } else if ce_v2_mode == CeV2Mode::Shadow {
                    let memo_ref = ptr_memo.get_or_insert_with(key_ref, || {
                        collect_dispatch_access(
                            disp,
                            lf_mode,
                            wt_mode,
                            ord_v3_on,
                            ce_v2_mode,
                            &mut local_sole,
                            hazard_fast,
                            precise_hazards,
                            &atomic_add_map,
                            &atomic_min_map,
                            &slot_title_map,
                            &facts_tables,
                            &shared_heaps,
                            &mut metrics,
                            submit_priority,
                            &submit_waiting,
                            &mut lf_mismatches,
                            &mut lf_retries,
                            &mut lf_fallbacks,
                        )
                    });
                    let fresh = collect_dispatch_access(
                        disp,
                        lf_mode,
                        wt_mode,
                        ord_v3_on,
                        CeV2Mode::Off,
                        &mut local_sole,
                        hazard_fast,
                        precise_hazards,
                        &atomic_add_map,
                        &atomic_min_map,
                        &slot_title_map,
                        &facts_tables,
                        &shared_heaps,
                        &mut metrics,
                        submit_priority,
                        &submit_waiting,
                        &mut lf_mismatches,
                        &mut lf_retries,
                        &mut lf_fallbacks,
                    );
                    ce_v2::mismatch(ce_v2::same_list(memo_ref, &fresh), "bench dispatch");
                    let d = wave.decide_shader(&fresh, shader_str, is_indirect, None).0;
                    fresh.recycle();
                    d
                } else {
                    // Baseline OFF: hoist guard and live hazard wave each collect fresh
                    // (matching production `encode_compute` without `PtrMemo` / `COMPUTE_ENCODE_V2`).
                    let early = collect_dispatch_access(
                        disp,
                        lf_mode,
                        wt_mode,
                        ord_v3_on,
                        CeV2Mode::Off,
                        &mut local_sole,
                        hazard_fast,
                        precise_hazards,
                        &atomic_add_map,
                        &atomic_min_map,
                        &slot_title_map,
                        &facts_tables,
                        &shared_heaps,
                        &mut metrics,
                        submit_priority,
                        &submit_waiting,
                        &mut lf_mismatches,
                        &mut lf_retries,
                        &mut lf_fallbacks,
                    );
                    std::hint::black_box(early.unknown());
                    drop(early);
                    let live = collect_dispatch_access(
                        disp,
                        lf_mode,
                        wt_mode,
                        ord_v3_on,
                        CeV2Mode::Off,
                        &mut local_sole,
                        hazard_fast,
                        precise_hazards,
                        &atomic_add_map,
                        &atomic_min_map,
                        &slot_title_map,
                        &facts_tables,
                        &shared_heaps,
                        &mut metrics,
                        submit_priority,
                        &submit_waiting,
                        &mut lf_mismatches,
                        &mut lf_retries,
                        &mut lf_fallbacks,
                    );
                    let d = wave.decide_shader(&live, shader_str, is_indirect, None).0;
                    drop(live);
                    d
                };

                let barrier_bit = u64::from(!matches!(
                    decision,
                    WaveDecision::First
                        | WaveDecision::Concurrent
                        | WaveDecision::ParticleBatchElided
                        | WaveDecision::RtResolveBatchElided
                ));
                frame_barriers += barrier_bit;
                compute_decision_hash = fnv_step(compute_decision_hash, barrier_bit);
            }
            if ce_v2_mode != CeV2Mode::Off {
                ce_v2::note_memo(ptr_memo.computed, ptr_memo.reused);
            }
            ptr_memo.drain(DispatchAccess::recycle);
        }
        let encode_compute_ms = t_comp.elapsed().as_secs_f64() * 1000.0;

        // -------------------------------------------------------------------
        // Phase 4: `op_plan` / `encode_draw` (~2,697 draws/clears/barriers)
        // -------------------------------------------------------------------
        let t_draw = Instant::now();
        let mut op_plan_hash = 0xcbf2_9ce4_8422_2325u64;
        {
            let mut local_order = Vec::new();
            let mut local_pending = Vec::new();
            let mut local_fold = Vec::new();
            let mut local_enclosed = Vec::new();
            let (order_out, pending_scratch, fold_scratch, enclosed) = if op_plan_fast {
                op_order_scratch.clear();
                op_pending_scratch.clear();
                op_fold_scratch.clear();
                op_enclosed_scratch.clear();
                (
                    &mut op_order_scratch,
                    &mut op_pending_scratch,
                    &mut op_fold_scratch,
                    &mut op_enclosed_scratch,
                )
            } else {
                (
                    &mut local_order,
                    &mut local_pending,
                    &mut local_fold,
                    &mut local_enclosed,
                )
            };
            let sched_iter = trace.draw_ops.iter().map(|d| match d.op_kind {
                DrawOpKind::ClearRtv => ScheduleOp::Clear(
                    Plane { texture: d.rtv_key, resource: d.rtv_key as usize, level: 0, slice: 0, plane: 0 },
                    0xf,
                ),
                DrawOpKind::ClearDsv => ScheduleOp::Clear(
                    Plane { texture: d.dsv_key, resource: d.dsv_key as usize, level: 0, slice: 0, plane: 1 },
                    0x3,
                ),
                DrawOpKind::Draw | DrawOpKind::MeshDraw => ScheduleOp::Draw,
                DrawOpKind::UavBarrier | DrawOpKind::ComputeMarker | DrawOpKind::Blit => {
                    ScheduleOp::Boundary
                }
            });
            metal_submit_plan::clear_order_into(
                sched_iter,
                true,
                |idx, plane| {
                    let op = &trace.draw_ops[idx];
                    if (plane.plane == 0 && plane.texture == op.rtv_key)
                        || (plane.plane == 1 && plane.texture == op.dsv_key)
                    {
                        ClearUse::Attach
                    } else {
                        ClearUse::Unrelated
                    }
                },
                order_out,
                pending_scratch,
                fold_scratch,
            );

            let _ = metal_submit_plan::enclose_readonly_draws_refusing_into::<u64>(
                order_out,
                |idx| trace.draw_ops[idx].op_kind == DrawOpKind::UavBarrier,
                |head, idx, _state| {
                    let h = &trace.draw_ops[head];
                    let op = &trace.draw_ops[idx];
                    matches!(op.op_kind, DrawOpKind::Draw | DrawOpKind::MeshDraw)
                        && (op.flags & DRAW_FLAG_READONLY_DEPTH != 0)
                        && (op.flags & DRAW_FLAG_WRITES_DEPTH == 0)
                        && op.dsv_key == h.dsv_key
                },
                |state, idx| {
                    *state ^= trace.draw_ops[idx].dsv_key;
                },
                |a, b| {
                    let oa = &trace.draw_ops[a];
                    let ob = &trace.draw_ops[b];
                    oa.dsv_key == ob.dsv_key && (ob.flags & DRAW_FLAG_WRITES_DEPTH != 0)
                },
                |_head, _len, _barriers, _run| {},
                |_idx| {},
                |_head, _idx, _state| {},
                enclosed,
            );
            // Exercise `VICTORY_METAL_MERGE_PLAN_FAST` reference vs probe work.
            if merge_plan_fast.reference() {
                let mut ref_reads = Vec::with_capacity(trace.draw_ops.len());
                for d in &trace.draw_ops {
                    if d.flags & DRAW_FLAG_READS_DEPTH != 0 {
                        ref_reads.push((d.dsv_key, d.first_slot, d.slot_count));
                    }
                }
                std::hint::black_box(&ref_reads);
            }
            let final_order = if enclosed.is_empty() { order_out.as_slice() } else { enclosed.as_slice() };
            for &idx in final_order {
                op_plan_hash = fnv_step(op_plan_hash, idx as u64);
            }
        }
        let op_plan_draw_ms = t_draw.elapsed().as_secs_f64() * 1000.0;
        let submit_total_ms = frame_start.elapsed().as_secs_f64() * 1000.0;

        // Deterministic bit-exact checksum across ALL initial + written/modified heap
        // slots (entries, table words, keys, pool bits, stamps), compute hazards & op_plan!
        let checksum = {
            let guard = shared_heaps.lock().unwrap_or_else(|e| e.into_inner());
            let wt_gate = wt_mode != WtMode::Off;
            if wt_gate {
                let _ = wt::GATE.close();
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for heap in &guard.heaps {
                for idx in heap.checksum_slots.iter() {
                    let e = heap.entries[idx as usize];
                    let tw = heap.table_words[idx as usize];
                    let key_bits = heap
                        .slot_keys
                        .get(&idx)
                        .map_or(0u64, |k| (u64::from(k[0]) << 32) | u64::from(k[1]));
                    h = fnv_step(h, u64::from(idx));
                    h = fnv_step(h, e.gpu_va);
                    h = fnv_step(h, e.texture_view_id);
                    h = fnv_step(h, e.metadata);
                    h = fnv_step(h, tw.0);
                    h = fnv_step(h, u64::from(tw.1));
                    h = fnv_step(h, key_bits);
                    h = fnv_step(h, u64::from(heap.pool_marked.contains(idx)));
                    h = fnv_step(h, u64::from(heap.stamps[idx as usize].is_published()));
                }
            }
            if wt_gate {
                wt::GATE.open();
            }
            h = fnv_step(h, frame_barriers);
            h = fnv_step(h, compute_decision_hash);
            h = fnv_step(h, op_plan_hash);
            h
        };

        last_barriers = frame_barriers;
        if run_idx >= cfg.warmup {
            samples.push(FrameSample {
                deferred_ordinary_ms,
                heap_sync_ms,
                encode_compute_ms,
                op_plan_draw_ms,
                submit_total_ms,
                heaps_hold_ms: metrics.hold_ns as f64 / 1e6,
                heaps_wait_ms: metrics.wait_ns as f64 / 1e6,
                heaps_holds: metrics.holds,
                heaps_waits: metrics.waits,
                checksum,
            });
        }
    }

    stop.store(true, Ordering::Relaxed);
    for w in workers {
        let _ = w.join();
    }

    let (ord_p50, ord_mean) = stats(samples.iter().map(|s| s.deferred_ordinary_ms));
    let (sync_p50, sync_mean) = stats(samples.iter().map(|s| s.heap_sync_ms));
    let (comp_p50, comp_mean) = stats(samples.iter().map(|s| s.encode_compute_ms));
    let (draw_p50, draw_mean) = stats(samples.iter().map(|s| s.op_plan_draw_ms));
    let (tot_p50, tot_mean) = stats(samples.iter().map(|s| s.submit_total_ms));
    let (hold_p50, hold_mean) = stats(samples.iter().map(|s| s.heaps_hold_ms));
    let (wait_p50, wait_mean) = stats(samples.iter().map(|s| s.heaps_wait_ms));
    let holds_mean = mean(samples.iter().map(|s| s.heaps_holds as f64));
    let waits_mean = mean(samples.iter().map(|s| s.heaps_waits as f64));
    let heaps_lock_pct_of_30ms = (hold_mean + wait_mean) / 30.0 * 100.0;
    let final_checksum = samples.last().map_or(0, |s| s.checksum);

    BenchReport {
        mode: if let Some(ref p) = cfg.trace_path {
            format!("trace({})", p.display())
        } else {
            format!("synthetic(seed=0x{:016x})", cfg.seed)
        },
        frames: cfg.frames,
        warmup: cfg.warmup,
        ahead_threads: cfg.ahead_threads,
        title_threads: cfg.title_threads,
        ordinary_slots: trace.total_ordinary_slots(),
        pending_slots: trace.pending.len(),
        evicted_slots: trace.evicted.len(),
        alias_slots: trace.aliases.len(),
        dispatches: trace.total_dispatches(),
        draw_ops: trace.draw_ops.len(),
        deferred_ordinary_p50_ms: ord_p50,
        deferred_ordinary_mean_ms: ord_mean,
        heap_sync_p50_ms: sync_p50,
        heap_sync_mean_ms: sync_mean,
        encode_compute_p50_ms: comp_p50,
        encode_compute_mean_ms: comp_mean,
        op_plan_draw_p50_ms: draw_p50,
        op_plan_draw_mean_ms: draw_mean,
        submit_total_p50_ms: tot_p50,
        submit_total_mean_ms: tot_mean,
        heaps_hold_p50_ms: hold_p50,
        heaps_hold_mean_ms: hold_mean,
        heaps_wait_p50_ms: wait_p50,
        heaps_wait_mean_ms: wait_mean,
        heaps_holds_mean: holds_mean,
        heaps_waits_mean: waits_mean,
        heaps_lock_pct_of_30ms,
        checksum: final_checksum,
        lf_mismatches,
        lf_retries,
        lf_fallbacks,
        barriers_per_frame: last_barriers,
        levers,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_probe_fact(
    acc: &mut DispatchAccess,
    probe: &TraceSlotProbe,
    fact: SlotFact,
    hazard_fast: HazardFast,
    precise_hazards: bool,
    atomic_add_map: &MapRef,
    atomic_min_map: &MapRef,
    slot_title_map: &[HashMap<u32, (u64, u64)>],
) {
    let (title_va, bytes) = slot_title_map
        .get(probe.heap_idx as usize)
        .and_then(|m| m.get(&probe.slot_index).copied())
        .unwrap_or((fact.gpu_va.wrapping_sub(0x3_0000_0000), fact.metadata.max(256)));
    let origin = match probe.origin {
        1 => Origin::Root,
        2 => Origin::Counter,
        3 => Origin::Indirect,
        _ => Origin::Slot,
    };
    match probe.access_kind {
        ProbeAccessKind::TextureRead | ProbeAccessKind::TextureWrite => {
            let is_write = probe.access_kind == ProbeAccessKind::TextureWrite;
            let bacc = if is_write { BindingAccess::Write } else { BindingAccess::Read };
            if precise_hazards {
                let m0 = u32::from(probe.mip_start);
                let m1 = m0 + u32::from(probe.mip_count.max(1));
                let s0 = u32::from(probe.slice_start);
                let s1 = s0 + u32::from(probe.slice_count.max(1));
                let extent = TextureExtent {
                    backing: fact.gpu_va.max(1),
                    resource: fact.gpu_va.max(1),
                    mips: (m0, m1),
                    slices: (s0, s1),
                };
                acc.texture(Some(Some(extent)), &bacc);
            } else {
                acc.texture(None, &bacc);
            }
        }
        _ => {
            let kind = match probe.access_kind {
                ProbeAccessKind::Read => HazardKind::Read,
                ProbeAccessKind::Write => HazardKind::Write,
                ProbeAccessKind::AtomicAdd => HazardKind::Atomic(*atomic_add_map),
                ProbeAccessKind::AtomicMin => HazardKind::Atomic(*atomic_min_map),
                _ => HazardKind::Read,
            };
            acc.push_from_in(
                hazard_fast,
                origin,
                (fact.gpu_va, fact.metadata.max(256)),
                (title_va, bytes.max(256)),
                kind,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_dispatch_access(
    disp: &TraceComputeDispatch,
    lf_mode: LfMode,
    wt_mode: WtMode,
    ord_v3_on: bool,
    ce_v2_mode: CeV2Mode,
    local_sole: &mut ce_v2::SoleCache,
    hazard_fast: HazardFast,
    precise_hazards: bool,
    atomic_add_map: &MapRef,
    atomic_min_map: &MapRef,
    slot_title_map: &[HashMap<u32, (u64, u64)>],
    facts_tables: &[Option<Arc<SlotFactsTable>>],
    shared_heaps: &Mutex<BenchHeaps>,
    metrics: &mut LockMetrics,
    submit_priority: bool,
    submit_waiting: &AtomicBool,
    lf_mismatches: &mut u64,
    lf_retries: &mut u64,
    lf_fallbacks: &mut u64,
) -> DispatchAccess {
    let mut acc = DispatchAccess::default();
    if disp.flags & DISPATCH_FLAG_UNKNOWN != 0 {
        acc.mark(Unknown::NoSummary);
        return acc;
    }

    // W12-236c (`VICTORY_METAL_LOCKFREE_FACTS` v2): per-slot `read_counted` with
    // `DispatchAccess::checkpoint` / `rewind` on miss (no table-wide snapshot!).
    let mark = acc.checkpoint();
    match lf_mode {
        LfMode::Off => {
            let guard = lock_submit(
                shared_heaps,
                metrics,
                submit_priority,
                submit_waiting,
                wt_mode,
                ord_v3_on,
            );
            for p in &disp.probes {
                let fact = guard
                    .heaps
                    .get(p.heap_idx as usize)
                    .filter(|h| (p.slot_index as usize) < h.entries.len())
                    .map_or(
                        SlotFact { gpu_va: 0, metadata: 0, key: None, gpu_pool: false, is_pool_key: false, is_null_entry: true },
                        |h| h.slot_fact(p.slot_index),
                    );
                push_probe_fact(
                    &mut acc,
                    p,
                    fact,
                    hazard_fast,
                    precise_hazards,
                    atomic_add_map,
                    atomic_min_map,
                    slot_title_map,
                );
            }
        }
        LfMode::On => {
            let mut need_lock = false;
            for p in &disp.probes {
                let Some(Some(table)) = facts_tables.get(p.heap_idx as usize) else {
                    need_lock = true;
                    break;
                };
                match table.read_counted(p.slot_index) {
                    Some((CellRead::Hit(fact), spins)) => {
                        *lf_retries += u64::from(spins);
                        push_probe_fact(
                            &mut acc,
                            p,
                            fact,
                            hazard_fast,
                            precise_hazards,
                            atomic_add_map,
                            atomic_min_map,
                            slot_title_map,
                        );
                    }
                    Some((CellRead::Torn | CellRead::Miss, spins)) => {
                        *lf_retries += u64::from(spins);
                        need_lock = true;
                        break;
                    }
                    None => {
                        need_lock = true;
                        break;
                    }
                }
            }
            if need_lock {
                // Rewind partial lock-free pushes and replay under the heaps lock,
                // filling every probed cell so subsequent dispatches hit lock-free.
                acc.rewind(mark);
                *lf_fallbacks += 1;
                let guard = lock_submit(
                    shared_heaps,
                    metrics,
                    submit_priority,
                    submit_waiting,
                    wt_mode,
                    ord_v3_on,
                );
                for p in &disp.probes {
                    let fact = guard
                        .heaps
                        .get(p.heap_idx as usize)
                        .filter(|h| (p.slot_index as usize) < h.entries.len())
                        .map_or(
                            SlotFact { gpu_va: 0, metadata: 0, key: None, gpu_pool: false, is_pool_key: false, is_null_entry: true },
                            |h| {
                                let f = h.slot_fact(p.slot_index);
                                if let Some(ref tbl) = h.facts {
                                    tbl.fill(p.slot_index, f);
                                }
                                f
                            },
                        );
                    push_probe_fact(
                        &mut acc,
                        p,
                        fact,
                        hazard_fast,
                        precise_hazards,
                        atomic_add_map,
                        atomic_min_map,
                        slot_title_map,
                    );
                }
            }
        }
        LfMode::Shadow => {
            let guard = lock_submit(
                shared_heaps,
                metrics,
                submit_priority,
                submit_waiting,
                wt_mode,
                ord_v3_on,
            );
            for p in &disp.probes {
                let locked = guard
                    .heaps
                    .get(p.heap_idx as usize)
                    .filter(|h| (p.slot_index as usize) < h.entries.len())
                    .map_or(
                        SlotFact { gpu_va: 0, metadata: 0, key: None, gpu_pool: false, is_pool_key: false, is_null_entry: true },
                        |h| h.slot_fact(p.slot_index),
                    );
                if let Some(Some(table)) = facts_tables.get(p.heap_idx as usize)
                    && let Some((CellRead::Hit(lf_fact), spins)) = table.read_counted(p.slot_index)
                {
                    *lf_retries += u64::from(spins);
                    if lf_fact != locked {
                        *lf_mismatches += 1;
                    }
                }
                push_probe_fact(
                    &mut acc,
                    p,
                    locked,
                    hazard_fast,
                    precise_hazards,
                    atomic_add_map,
                    atomic_min_map,
                    slot_title_map,
                );
            }
        }
    }

    if disp.flags & DISPATCH_FLAG_WRITES_TEXTURE != 0 {
        acc.texture(None, &BindingAccess::Write);
    }
    finish_bench_sole_backing(disp, &mut acc, ce_v2_mode, local_sole);
    acc
}

/// Pure lock-free dispatch access collection for E5 parallel workers in
/// `metal_submit_bench`. NEVER acquires `shared_heaps`; returns `Err(())` on
/// any cold/torn/unregistered slot so the serial join runs the locked fallback.
#[allow(clippy::too_many_arguments)]
fn try_collect_dispatch_access_lockfree(
    disp: &TraceComputeDispatch,
    hazard_fast: HazardFast,
    precise_hazards: bool,
    atomic_add_map: &MapRef,
    atomic_min_map: &MapRef,
    slot_title_map: &[HashMap<u32, (u64, u64)>],
    facts_tables: &[Option<Arc<SlotFactsTable>>],
) -> Result<DispatchAccess, ()> {
    let mut acc = DispatchAccess::default();
    if disp.flags & DISPATCH_FLAG_UNKNOWN != 0 {
        acc.mark(Unknown::NoSummary);
        return Ok(acc);
    }
    for p in &disp.probes {
        let Some(Some(table)) = facts_tables.get(p.heap_idx as usize) else {
            acc.recycle();
            return Err(());
        };
        match table.read_counted(p.slot_index) {
            Some((CellRead::Hit(fact), _spins)) => {
                push_probe_fact(
                    &mut acc,
                    p,
                    fact,
                    hazard_fast,
                    precise_hazards,
                    atomic_add_map,
                    atomic_min_map,
                    slot_title_map,
                );
            }
            Some((CellRead::Torn | CellRead::Miss, _)) | None => {
                acc.recycle();
                return Err(());
            }
        }
    }
    if disp.flags & DISPATCH_FLAG_WRITES_TEXTURE != 0 {
        acc.texture(None, &BindingAccess::Write);
    }
    Ok(acc)
}

fn finish_bench_sole_backing(
    disp: &TraceComputeDispatch,
    acc: &mut DispatchAccess,
    ce_v2_mode: CeV2Mode,
    local_sole: &mut ce_v2::SoleCache,
) {
    if disp.flags & DISPATCH_FLAG_SOLE_BACKING != 0 {
        let prov_epoch = ce_v2::provenance_epoch();
        acc.prove_backing(|title| {
            let gpu_start = title.start.wrapping_add(0x3_0000_0000);
            let len = title.end.saturating_sub(title.start);
            let gpu_end = gpu_start.wrapping_add(len);
            let sole_key = [gpu_start, gpu_end, title.start, title.end];
            let ask = || GpuRange::new(gpu_start, len).is_some();
            let is_section = match ce_v2_mode {
                CeV2Mode::On => {
                    if let Some(cached) = local_sole.get(&sole_key, prov_epoch) {
                        cached
                    } else {
                        let ans = ce_v2::sole_name(sole_key, ask);
                        local_sole.insert(sole_key, ans, prov_epoch);
                        ans
                    }
                }
                CeV2Mode::Shadow => ce_v2::sole_name(sole_key, ask),
                CeV2Mode::Off => ask(),
            };
            if is_section {
                GpuRange::new(gpu_start, len).map_or(Backing::Private, Backing::Section)
            } else {
                Backing::Private
            }
        });
    }
}

#[inline]
fn fnv_step(mut hash: u64, value: u64) -> u64 {
    hash ^= value;
    hash.wrapping_mul(0x0000_0100_0000_01b3)
}

fn mean(vals: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for v in vals {
        sum += v;
        n += 1;
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}

fn stats(vals: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut v: Vec<f64> = vals.collect();
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let p50 = v[v.len() / 2];
    let avg = v.iter().sum::<f64>() / v.len() as f64;
    (p50, avg)
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

pub fn print_report(r: &BenchReport, json: bool) {
    if json {
        let mode_json = escape_json_str(&r.mode);
        println!(
            "{{\"mode\":\"{}\",\"frames\":{},\"warmup\":{},\"ahead_threads\":{},\"title_threads\":{},\
             \"ordinary_slots\":{},\"pending_slots\":{},\"evicted_slots\":{},\"alias_slots\":{},\
             \"dispatches\":{},\"draw_ops\":{},\
             \"deferred_ordinary_p50_ms\":{:.3},\"deferred_ordinary_mean_ms\":{:.3},\
             \"heap_sync_p50_ms\":{:.3},\"heap_sync_mean_ms\":{:.3},\
             \"encode_compute_p50_ms\":{:.3},\"encode_compute_mean_ms\":{:.3},\
             \"op_plan_draw_p50_ms\":{:.3},\"op_plan_draw_mean_ms\":{:.3},\
             \"submit_total_p50_ms\":{:.3},\"submit_total_mean_ms\":{:.3},\
             \"heaps_hold_p50_ms\":{:.3},\"heaps_hold_mean_ms\":{:.3},\
             \"heaps_wait_p50_ms\":{:.3},\"heaps_wait_mean_ms\":{:.3},\
             \"heaps_holds\":{:.1},\"heaps_waits\":{:.1},\
             \"heaps_lock_pct_of_30ms\":{:.2},\
             \"barriers_per_frame\":{},\"lf_mismatches\":{},\"lf_retries\":{},\"lf_fallbacks\":{},\
             \"checksum\":\"{:016x}\"}}",
            mode_json,
            r.frames,
            r.warmup,
            r.ahead_threads,
            r.title_threads,
            r.ordinary_slots,
            r.pending_slots,
            r.evicted_slots,
            r.alias_slots,
            r.dispatches,
            r.draw_ops,
            r.deferred_ordinary_p50_ms,
            r.deferred_ordinary_mean_ms,
            r.heap_sync_p50_ms,
            r.heap_sync_mean_ms,
            r.encode_compute_p50_ms,
            r.encode_compute_mean_ms,
            r.op_plan_draw_p50_ms,
            r.op_plan_draw_mean_ms,
            r.submit_total_p50_ms,
            r.submit_total_mean_ms,
            r.heaps_hold_p50_ms,
            r.heaps_hold_mean_ms,
            r.heaps_wait_p50_ms,
            r.heaps_wait_mean_ms,
            r.heaps_holds_mean,
            r.heaps_waits_mean,
            r.heaps_lock_pct_of_30ms,
            r.barriers_per_frame,
            r.lf_mismatches,
            r.lf_retries,
            r.lf_fallbacks,
            r.checksum,
        );
        return;
    }

    println!("=== metal_submit_bench ({}) ===", r.mode);
    println!(
        "workload: ordinary={} pending={} evicted={} aliases={} dispatches={} draws={} | frames={} (warmup={}) ahead={} title={}",
        r.ordinary_slots,
        r.pending_slots,
        r.evicted_slots,
        r.alias_slots,
        r.dispatches,
        r.draw_ops,
        r.frames,
        r.warmup,
        r.ahead_threads,
        r.title_threads,
    );
    println!("levers:   {}", r.levers);
    println!("---------------------------------------------------------------------");
    println!("{:<24} {:>12} {:>12}", "phase", "p50 (ms)", "mean (ms)");
    println!("---------------------------------------------------------------------");
    println!("{:<24} {:>12.3} {:>12.3}", "deferred_ordinary_ms", r.deferred_ordinary_p50_ms, r.deferred_ordinary_mean_ms);
    println!("{:<24} {:>12.3} {:>12.3}", "heap_sync_ms", r.heap_sync_p50_ms, r.heap_sync_mean_ms);
    println!("{:<24} {:>12.3} {:>12.3}", "encode_compute_ms", r.encode_compute_p50_ms, r.encode_compute_mean_ms);
    println!("{:<24} {:>12.3} {:>12.3}", "op_plan_draw_ms", r.op_plan_draw_p50_ms, r.op_plan_draw_mean_ms);
    println!("{:<24} {:>12.3} {:>12.3}", "submit_total_ms", r.submit_total_p50_ms, r.submit_total_mean_ms);
    println!("---------------------------------------------------------------------");
    println!(
        "heaps_hold_ms={:.3} (p50={:.3})  heaps_wait_ms={:.3} (p50={:.3})  heaps_holds={:.1}  heaps_waits={:.1}",
        r.heaps_hold_mean_ms,
        r.heaps_hold_p50_ms,
        r.heaps_wait_mean_ms,
        r.heaps_wait_p50_ms,
        r.heaps_holds_mean,
        r.heaps_waits_mean,
    );
    println!(
        "heaps_lock_pct_of_30ms={:.2}%  barriers={}  lf_mismatches={}  lf_retries={}  lf_fallbacks={}",
        r.heaps_lock_pct_of_30ms,
        r.barriers_per_frame,
        r.lf_mismatches,
        r.lf_retries,
        r.lf_fallbacks,
    );
    println!("checksum={:016x}", r.checksum);
}

fn print_usage() {
    eprintln!(
        "Usage: metal_submit_bench [OPTIONS]\n\
         \n\
         Options:\n\
           --synthetic                Run realistic 3D#300 synthetic workload (default)\n\
           --trace <path>             Replay a .vmst file, or a series directory with manifest.txt\n\
           --dump-trace <path>        Write the synthetic trace to <path> before running\n\
           --dump-series <dir> <N>    Write N synthetic frames (seeds seed..seed+N-1) and a manifest, then exit\n\
           --frames <N>               Measured repetitions per trace frame (default: 20)\n\
           --warmup <N>               Warmup repetitions per trace frame (default: 3)\n\
           --seed <u64>               Synthetic RNG seed (hex 0x... or decimal)\n\
           --ahead-threads <0|1>      Concurrent refresh_ahead threads (default: 1)\n\
           --title-threads <0..6>     Concurrent title threads (default: 2)\n\
           --json                     Output single-line JSON summary\n\
           -h, --help                 Show this help\n\
         \n\
         A/B replay of --trace (one child process per iteration):\n\
           --abba                     Alternate arms A and B; exit 0 OK, 1 INVALID, 4 NOISY\n\
           --arm-a <K=V,..>           Variables added for arm A (default: none)\n\
           --arm-b <K=V,..>           Variables added for arm B (default: none)\n\
           --iters <N>                Iterations per arm (default: 9)\n\
           --order <abab|abba>        A B A B .. (default) or A B B A ..\n\
           --noise-max-ms <ms>        Noise bound per frame (default: 0.2)\n\
         \n\
         All VICTORY_METAL_* runtime levers are read from environment variables."
    );
}

fn parse_u64_arg(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex u64 '{s}': {e}"))
    } else {
        s.parse::<u64>().map_err(|e| format!("invalid u64 '{s}': {e}"))
    }
}

/// Command-line switches that select what `main_cli` does with the bench.
#[derive(Clone, Debug)]
pub struct ReplayCli {
    /// Internal: replay `--trace` once and print one frame line per frame.
    pub child: bool,
    pub abba: bool,
    pub arm_a: Vec<(String, String)>,
    pub arm_b: Vec<(String, String)>,
    pub iters: usize,
    pub order: replay::Order,
    pub noise_max_ms: f64,
    pub dump_series: Option<(PathBuf, u64)>,
}

impl Default for ReplayCli {
    fn default() -> Self {
        Self {
            child: false,
            abba: false,
            arm_a: Vec::new(),
            arm_b: Vec::new(),
            iters: 9,
            order: replay::Order::Abab,
            noise_max_ms: replay::DEFAULT_NOISE_MAX_MS,
            dump_series: None,
        }
    }
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<(BenchConfig, ReplayCli)>, String> {
    let mut cfg = BenchConfig::default();
    let mut rp = ReplayCli::default();
    let mut it = args.into_iter().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--synthetic" => cfg.trace_path = None,
            "--trace" => {
                let p = it.next().ok_or("--trace requires a path")?;
                cfg.trace_path = Some(PathBuf::from(p));
            }
            "--dump-trace" => {
                let p = it.next().ok_or("--dump-trace requires a path")?;
                cfg.dump_trace_path = Some(PathBuf::from(p));
            }
            "--dump-series" => {
                let p = it.next().ok_or("--dump-series requires a directory and a frame count")?;
                let n = it.next().ok_or("--dump-series requires a frame count")?;
                let n = n.parse::<u64>().map_err(|e| format!("invalid --dump-series count: {e}"))?;
                if n == 0 || n > super::metal_submit_trace_series::MAX_SERIES_FRAMES {
                    return Err(format!(
                        "--dump-series count must be 1..={}",
                        super::metal_submit_trace_series::MAX_SERIES_FRAMES
                    ));
                }
                rp.dump_series = Some((PathBuf::from(p), n));
            }
            "--frames" => {
                let v = it.next().ok_or("--frames requires a number")?;
                cfg.frames = v.parse::<usize>().map_err(|e| format!("invalid --frames: {e}"))?.max(1);
            }
            "--warmup" => {
                let v = it.next().ok_or("--warmup requires a number")?;
                cfg.warmup = v.parse::<usize>().map_err(|e| format!("invalid --warmup: {e}"))?;
            }
            "--seed" => {
                let v = it.next().ok_or("--seed requires a u64")?;
                cfg.seed = parse_u64_arg(&v)?;
            }
            "--ahead-threads" => {
                let v = it.next().ok_or("--ahead-threads requires 0 or 1")?;
                cfg.ahead_threads = v.parse::<usize>().map_err(|e| format!("invalid --ahead-threads: {e}"))?.min(1);
            }
            "--title-threads" => {
                let v = it.next().ok_or("--title-threads requires 0..6")?;
                cfg.title_threads = v.parse::<usize>().map_err(|e| format!("invalid --title-threads: {e}"))?.min(6);
            }
            "--json" => cfg.json = true,
            "--replay-child" => rp.child = true,
            "--abba" => rp.abba = true,
            "--arm-a" => rp.arm_a = replay::parse_arm(&it.next().ok_or("--arm-a requires K=V,..")?)?,
            "--arm-b" => rp.arm_b = replay::parse_arm(&it.next().ok_or("--arm-b requires K=V,..")?)?,
            "--iters" => {
                let v = it.next().ok_or("--iters requires a number")?;
                rp.iters = v.parse::<usize>().map_err(|e| format!("invalid --iters: {e}"))?.max(2);
            }
            "--order" => {
                rp.order = match it.next().as_deref() {
                    Some("abab") => replay::Order::Abab,
                    Some("abba") => replay::Order::Abba,
                    _ => return Err("--order requires abab or abba".to_owned()),
                };
            }
            "--noise-max-ms" => {
                let v = it.next().ok_or("--noise-max-ms requires a number")?;
                rp.noise_max_ms = v.parse::<f64>().map_err(|e| format!("invalid --noise-max-ms: {e}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if (rp.abba || rp.child) && cfg.trace_path.is_none() {
        return Err("--abba needs --trace <file|dir>".to_owned());
    }
    Ok(Some((cfg, rp)))
}

/// Writes `n` synthetic frames (3D frames 1..=n, seeds `seed + i`) and a manifest.
fn dump_series(dir: &std::path::Path, n: u64, seed: u64) -> Result<(), String> {
    use super::metal_submit_trace_series::{BuildId, FrameEntry, Manifest, frame_file_name, victory_env};
    std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    let mut manifest = Manifest::new(1, n, BuildId::current(), victory_env());
    for f in 1..=n {
        let mut trace = generate_synthetic_trace(seed.wrapping_add(f - 1));
        trace.frame = f;
        let bytes = trace.encode();
        super::metal_submit_trace::write_encoded_to_path(&bytes, &dir.join(frame_file_name(f)))?;
        manifest.upsert(FrameEntry::new(f, f, &bytes, true, false));
    }
    manifest.write(dir)
}

fn child_args(cfg: &BenchConfig, trace: &std::path::Path) -> Vec<String> {
    vec![
        "--trace".into(),
        trace.display().to_string(),
        "--frames".into(),
        cfg.frames.to_string(),
        "--warmup".into(),
        cfg.warmup.to_string(),
        "--ahead-threads".into(),
        cfg.ahead_threads.to_string(),
        "--title-threads".into(),
        cfg.title_threads.to_string(),
        "--replay-child".into(),
    ]
}

pub fn main_cli() -> i32 {
    let (cfg, rp) = match parse_args(std::env::args()) {
        Ok(Some(c)) => c,
        Ok(None) => return 0,
        Err(err) => {
            eprintln!("error: {err}");
            print_usage();
            return 2;
        }
    };

    if let Some((ref dir, n)) = rp.dump_series {
        return match dump_series(dir, n, cfg.seed) {
            Ok(()) => {
                eprintln!("wrote {n} synthetic frames and {} to {}", super::metal_submit_trace_series::MANIFEST_NAME, dir.display());
                0
            }
            Err(err) => {
                eprintln!("error writing synthetic series: {err}");
                1
            }
        };
    }

    let Some(ref path) = cfg.trace_path else {
        let trace = generate_synthetic_trace(cfg.seed);
        if let Some(ref dump_path) = cfg.dump_trace_path {
            match trace.write_to_path(dump_path) {
                Ok(bytes) => eprintln!("wrote synthetic trace ({bytes} bytes) to {}", dump_path.display()),
                Err(err) => {
                    eprintln!("error writing synthetic trace: {err}");
                    return 1;
                }
            }
        }
        if let Err(err) = validate_trace_for_replay(&trace) {
            eprintln!("error validating trace: {err}");
            return 1;
        }
        replay::print_report_header(cfg.json);
        print_report(&run_bench(&trace, &cfg), cfg.json);
        return 0;
    };

    let series = match super::metal_submit_trace_series::Series::load(path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error loading trace: {err}");
            return 1;
        }
    };
    for frame in &series.frames {
        if let Err(err) = validate_trace_for_replay(&frame.trace) {
            eprintln!("error validating trace {}: {err}", frame.path.display());
            return 1;
        }
    }

    if rp.child {
        for f in replay::run_series(&series, &cfg) {
            println!("{}", f.to_line());
        }
        return 0;
    }

    replay::print_report_header(cfg.json);
    if rp.abba {
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(err) => {
                eprintln!("error: cannot find this executable to spawn arms: {err}");
                return 1;
            }
        };
        let plan = replay::AbbaPlan {
            trace: path.clone(),
            arm_a: rp.arm_a,
            arm_b: rp.arm_b,
            iters: rp.iters,
            order: rp.order,
            noise_max_ms: rp.noise_max_ms,
        };
        let args = child_args(&cfg, path);
        let result = replay::run_abba(&plan, |_, env| replay::run_child(&exe, &args, env));
        replay::print_abba(&plan, &series, &result);
        return match result.verdict {
            replay::Verdict::Ok { .. } => 0,
            replay::Verdict::Invalid(_) => 1,
            replay::Verdict::Noisy { .. } => 4,
        };
    }

    if let [frame] = series.frames.as_slice() {
        print_report(&run_bench(&frame.trace, &cfg), cfg.json);
        return 0;
    }
    let runs = replay::run_series(&series, &cfg);
    println!("=== metal_submit_bench (series {}, {} frames) ===", path.display(), runs.len());
    println!("{:>8} {:>12} {:>12} {:>12} {:>18}", "3d", "submit p50", "ordinary", "enc_compute", "checksum");
    for f in &runs {
        println!(
            "{:>8} {:>12.3} {:>12.3} {:>12.3} {:>18x}",
            f.frame_3d, f.submit_ms, f.ordinary_ms, f.encode_compute_ms, f.counters.checksum
        );
    }
    let mean = runs.iter().map(|f| f.submit_ms).sum::<f64>() / runs.len().max(1) as f64;
    println!("mean submit_total p50: {mean:.3} ms/frame");
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_trace_roundtrip_replay_has_identical_checksum_and_counts() {
        let trace = generate_small_synthetic_trace(0x1234_5678_9abc_def0);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frame300.vmst");
        let bytes = trace.write_to_path(&path).unwrap();
        assert!(bytes > 1000);

        let reloaded = SubmitTrace::read_from_path(&path).unwrap();
        assert_eq!(trace.total_ordinary_slots(), reloaded.total_ordinary_slots());
        assert_eq!(trace.total_dispatches(), reloaded.total_dispatches());
        assert_eq!(trace.draw_ops.len(), reloaded.draw_ops.len());
        assert_eq!(trace.pending.len(), reloaded.pending.len());
        assert_eq!(trace.evicted.len(), reloaded.evicted.len());
        assert_eq!(trace.aliases.len(), reloaded.aliases.len());

        let cfg = BenchConfig {
            frames: 3,
            warmup: 1,
            ahead_threads: 0,
            title_threads: 0,
            ..BenchConfig::default()
        };
        let r_synth = run_bench(&trace, &cfg);
        let r_trace = run_bench(&reloaded, &cfg);
        assert_eq!(r_synth.checksum, r_trace.checksum, "synthetic vs trace replay checksum must be bit-exact");
        assert_eq!(r_synth.barriers_per_frame, r_trace.barriers_per_frame);
        assert_eq!(r_synth.lf_mismatches, 0);
        assert_eq!(r_trace.lf_mismatches, 0);
    }

    #[test]
    fn concurrent_threads_preserve_bit_exact_checksum() {
        let trace = generate_small_synthetic_trace(0xfeed_face_0000_0001);
        let single = run_bench(
            &trace,
            &BenchConfig {
                frames: 3,
                warmup: 1,
                ahead_threads: 0,
                title_threads: 0,
                ..BenchConfig::default()
            },
        );
        let concurrent = run_bench(
            &trace,
            &BenchConfig {
                frames: 3,
                warmup: 1,
                ahead_threads: 1,
                title_threads: 2,
                ..BenchConfig::default()
            },
        );
        assert_eq!(single.checksum, concurrent.checksum);
        assert_eq!(single.barriers_per_frame, concurrent.barriers_per_frame);
    }

    #[test]
    fn unknown_dispatches_emit_real_barriers() {
        let mut trace = SubmitTrace::empty(1);
        trace.heaps.push(TraceHeap {
            heap_id: 1,
            slots: 64,
            memory_base: 64,
            initial_slots: Vec::new(),
        });
        let disp = |cmd_id| TraceComputeDispatch {
            shader_hash: hash_bytes16("deadbeef00000001"),
            cmd_id,
            flags: DISPATCH_FLAG_UNKNOWN,
            probes: Vec::new(),
        };
        trace.compute_encoders.push(TraceComputeEncoder {
            head_hash: hash_bytes16("deadbeef00000001"),
            is_particle: false,
            is_rt_resolve: false,
            concurrent: true,
            dispatches: vec![disp(1), disp(2)],
        });
        let report = run_bench(
            &trace,
            &BenchConfig {
                frames: 1,
                warmup: 0,
                ahead_threads: 0,
                title_threads: 0,
                ..BenchConfig::default()
            },
        );
        assert!(
            report.barriers_per_frame > 0,
            "two unknown dispatches in one encoder must emit a real barrier (got {})",
            report.barriers_per_frame
        );
    }

    #[test]
    fn checksum_detects_different_gpu_va_written_to_initially_empty_slot() {
        let make_trace = |gpu_va: u64| {
            let mut trace = SubmitTrace::empty(1);
            trace.heaps.push(TraceHeap {
                heap_id: 1,
                slots: 128,
                memory_base: 128,
                initial_slots: Vec::new(), // slot 42 is initially EMPTY!
            });
            trace.ordinary_batches.push(TraceOrdinaryBatch {
                slots: vec![TraceOrdinarySlot {
                    heap_idx: 0,
                    slot_index: 42,
                    record_key: [42, 1],
                    title_va: 0x1_0004_2000,
                    bytes: 256,
                    gpu_va,
                    metadata: 256,
                    table_va: 0x1_0004_2000,
                    table_meta: 256,
                    kind: OrdinaryKind::PoolHit,
                    uav: false,
                    format: 0,
                    prepared_hit: false,
                }],
            });
            trace
        };
        let cfg = BenchConfig {
            frames: 1,
            warmup: 0,
            ahead_threads: 0,
            title_threads: 0,
            ..BenchConfig::default()
        };
        let r_a = run_bench(&make_trace(0x4_0001_0000), &cfg);
        let r_b = run_bench(&make_trace(0x4_0009_0000), &cfg);
        assert_ne!(
            r_a.checksum, r_b.checksum,
            "different GPU addresses written to an initially empty slot must yield different checksums"
        );
    }

    #[test]
    fn oversized_heap_slots_rejected_before_replay_allocation() {
        let mut trace = SubmitTrace::empty(1);
        trace.heaps.push(TraceHeap {
            heap_id: 1,
            slots: MAX_HEAP_SLOTS + 1,
            memory_base: 0,
            initial_slots: Vec::new(),
        });
        assert!(validate_trace_for_replay(&trace).is_err());
    }

    #[test]
    fn json_escape_handles_quotes_and_windows_backslashes() {
        assert_eq!(
            escape_json_str(r#"trace(C:\traces\"frame 1".vmst)"#),
            r#"trace(C:\\traces\\\"frame 1\".vmst)"#
        );
    }

    fn baseline_levers() -> BenchLevers {
        BenchLevers {
            lf_mode: LfMode::Off,
            wt_mode: WtMode::Off,
            ord_v3_mode: OrdV3Mode::Off,
            ce_v2_mode: CeV2Mode::Off,
            pw_mode: PwMode::Off,
            memo_mode: MemoMode::Off,
            memo_variant: metal_ordinary_memo::Variant::V1,
            memo_v2_hints: false,
            prep_mode: metal_prepare_ordinary::Mode::Off,
            prep_v2: metal_prepare_ordinary::V2 { apply: false, thread: false },
            cbv_wt: false,
            stamp_carry: false,
            fast_gen: false,
            hs_pending_v2: metal_hs_pending_v2::Mode::Off,
            evicted_fast: metal_evicted_fast::Mode::Off,
            fast_compute: false,
            hazard_fast: HazardFast::Off,
            precise_hazards: false,
            submit_priority: false,
            demand_yield: false,
            lock_diet: metal_heaps_lock_diet::Mode::Off,
            op_plan_fast: false,
            merge_plan_fast: metal_merge_plan_fast::Mode::Off,
            e5_mode: E5Mode::Off,
        }
    }

    fn wave12_8_levers() -> BenchLevers {
        BenchLevers {
            lf_mode: LfMode::Off,
            wt_mode: WtMode::Off,
            ord_v3_mode: OrdV3Mode::Off,
            ce_v2_mode: CeV2Mode::Off,
            pw_mode: PwMode::On,
            memo_mode: MemoMode::On,
            memo_variant: metal_ordinary_memo::Variant::V2,
            memo_v2_hints: true,
            prep_mode: metal_prepare_ordinary::Mode::On,
            prep_v2: metal_prepare_ordinary::V2 { apply: true, thread: true },
            cbv_wt: true,
            stamp_carry: true,
            fast_gen: true,
            hs_pending_v2: metal_hs_pending_v2::Mode::On,
            evicted_fast: metal_evicted_fast::Mode::On,
            fast_compute: true,
            hazard_fast: HazardFast::On,
            precise_hazards: false,
            submit_priority: true,
            demand_yield: true,
            lock_diet: metal_heaps_lock_diet::Mode::On,
            op_plan_fast: true,
            merge_plan_fast: metal_merge_plan_fast::Mode::On,
            e5_mode: E5Mode::Off,
        }
    }

    fn wave12_9_levers() -> BenchLevers {
        BenchLevers {
            lf_mode: LfMode::On,
            wt_mode: WtMode::On,
            ord_v3_mode: OrdV3Mode::On,
            ce_v2_mode: CeV2Mode::On,
            ..wave12_8_levers()
        }
    }

    #[test]
    fn wave12_9_all_four_levers_preserve_bit_exact_checksum_and_barriers() {
        let trace = generate_small_synthetic_trace(0x0012_9000_cafe_0001);
        let cfg = BenchConfig {
            frames: 3,
            warmup: 1,
            ahead_threads: 1,
            title_threads: 2,
            ..BenchConfig::default()
        };
        let base = run_bench_with_levers(&trace, &cfg, baseline_levers());
        let w128 = run_bench_with_levers(&trace, &cfg, wave12_8_levers());
        let w129 = run_bench_with_levers(&trace, &cfg, wave12_9_levers());

        assert_eq!(base.checksum, w128.checksum, "Baseline vs Wave 12.8 checksum must be bit-exact");
        assert_eq!(base.checksum, w129.checksum, "Baseline vs Wave 12.9 checksum must be bit-exact");
        assert_eq!(base.barriers_per_frame, w128.barriers_per_frame);
        assert_eq!(base.barriers_per_frame, w129.barriers_per_frame);
        assert_eq!(w129.lf_mismatches, 0);
    }

    #[test]
    fn wave12_9_shadow_mode_zero_mismatches() {
        let trace = generate_small_synthetic_trace(0x0012_9000_cafe_0002);
        let cfg = BenchConfig {
            frames: 2,
            warmup: 1,
            ahead_threads: 1,
            title_threads: 2,
            ..BenchConfig::default()
        };
        let shadow = BenchLevers {
            lf_mode: LfMode::Shadow,
            wt_mode: WtMode::Shadow,
            ord_v3_mode: OrdV3Mode::Shadow,
            ce_v2_mode: CeV2Mode::Shadow,
            ..baseline_levers()
        };
        let base = run_bench_with_levers(&trace, &cfg, baseline_levers());
        let sh = run_bench_with_levers(&trace, &cfg, shadow);

        assert_eq!(base.checksum, sh.checksum, "Baseline vs Wave 12.9 Shadow checksum must be bit-exact");
        assert_eq!(base.barriers_per_frame, sh.barriers_per_frame);
        assert_eq!(sh.lf_mismatches, 0);
    }

    #[test]
    fn e5_parallel_compute_preserves_bit_exact_checksum_and_barriers() {
        let trace = generate_small_synthetic_trace(0x0012_0270_cafe_e501);
        let cfg = BenchConfig {
            frames: 3,
            warmup: 1,
            ahead_threads: 1,
            title_threads: 2,
            ..BenchConfig::default()
        };
        let serial = run_bench_with_levers(&trace, &cfg, wave12_9_levers());
        for mode in [E5Mode::Shadow, E5Mode::On(2), E5Mode::On(3), E5Mode::On(4)] {
            let e5_rep = run_bench_with_levers(
                &trace,
                &cfg,
                BenchLevers { e5_mode: mode, ..wave12_9_levers() },
            );
            assert_eq!(
                serial.checksum, e5_rep.checksum,
                "E5 mode {mode:?} checksum must be bit-exact with E5=0"
            );
            assert_eq!(
                serial.barriers_per_frame, e5_rep.barriers_per_frame,
                "E5 mode {mode:?} barriers_per_frame must be bit-exact with E5=0"
            );
            assert_eq!(e5_rep.lf_mismatches, 0, "E5 mode {mode:?} must have 0 mismatches");
        }
    }
}
