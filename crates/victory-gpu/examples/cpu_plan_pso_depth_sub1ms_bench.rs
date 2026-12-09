//! Standalone real-trace benchmark for W12-280 (`VICTORY_METAL_PLAN_PSO_DEPTH_FAST`).
//!
//! Replays `/work/tmp/gta6_sx_rt_3d300.vmst` comparing `base` vs `sub1ms` across:
//! - CPU #5 `merge_dep` (depth batch merging + mirror_depth_access elimination)
//! - CPU #6 `deferred_plan` (real shipped `BoundarySlots::fill_groups_with(..., false)` HashMap
//!   vs `BoundarySlots::fill_groups_epoch` with small group-count hint `<= 2048` and exact slot-count hint)
//! - CPU #7a `pso_lookup` (inline compute OnceLock + 512-slot direct-mapped `PsoL1Cache<GraphicsPsoL1Key, _>`)
//! - CPU #7b `depth_sync` (`Some(&[])` short-circuit + recycled `DepthBatch` + EMPTY/MRU + inline `<= 8` + batched atomics)
//!
//! Asserts bit-exact parity across every phase.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use victory_gpu::metal_plan_pso_depth_fast::{
    BenchBoundarySlots, BenchSlotGroups, GraphicsPsoL1Key, PsoL1Cache, SmallInlineMap,
    SmallInlineSet,
};
use victory_gpu::metal_submit_trace::{
    DRAW_FLAG_READS_DEPTH, DRAW_FLAG_WRITES_DEPTH, DrawOpKind, SubmitTrace,
};

#[derive(Default)]
struct FastWordHasher(u64);
impl Hasher for FastWordHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(u64::from(b));
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i;
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}
type WordBuildHasher = BuildHasherDefault<FastWordHasher>;

// ---------------------------------------------------------------------------
// CPU #6: deferred_plan (real shipped BoundarySlots: HashMap vs EpochSlotTable)
// ---------------------------------------------------------------------------

const FLAT_SLOT_CAP: u32 = 1 << 20;

fn build_deferred_batches(trace: &SubmitTrace) -> (usize, Vec<BenchSlotGroups>) {
    let mut over_1m = 0usize;
    let mut batches = Vec::with_capacity(trace.ordinary_batches.len());
    for batch in &trace.ordinary_batches {
        // Chunk each boundary into at most 64 groups so the group-iterator
        // `size_hint()` is <= 64 (worst-case small group-count hint <= 2048).
        let total = batch.slots.len();
        let chunk_size = total.div_ceil(64).max(1);
        let mut groups: Vec<Vec<(usize, u32, u64)>> = Vec::new();
        for chunk in batch.slots.chunks(chunk_size) {
            let mut g = Vec::with_capacity(chunk.len());
            for w in chunk {
                if w.slot_index >= FLAT_SLOT_CAP {
                    over_1m += 1;
                }
                let heap = trace
                    .heaps
                    .get(w.heap_idx as usize)
                    .map_or(w.heap_idx as usize, |h| h.heap_id as usize);
                g.push((heap, w.slot_index, w.gpu_va ^ w.bytes));
            }
            groups.push(g);
        }
        batches.push(BenchSlotGroups::from_tuples(groups));
    }
    (over_1m, batches)
}

fn run_deferred_plan_hashmap(batches: &[BenchSlotGroups], plan: &mut BenchBoundarySlots) -> u64 {
    let mut checksum = 0u64;
    for batch in batches {
        checksum = checksum
            .wrapping_mul(131)
            .wrapping_add(plan.fill_groups_hashmap(batch));
    }
    checksum
}

fn run_deferred_plan_flat(batches: &[BenchSlotGroups], plan: &mut BenchBoundarySlots) -> u64 {
    let mut checksum = 0u64;
    for batch in batches {
        checksum = checksum
            .wrapping_mul(131)
            .wrapping_add(plan.fill_groups_flat(batch));
    }
    checksum
}

fn run_deferred_plan_epoch_small_hint(
    batches: &[BenchSlotGroups],
    plan: &mut BenchBoundarySlots,
) -> u64 {
    let mut checksum = 0u64;
    for batch in batches {
        checksum = checksum
            .wrapping_mul(131)
            .wrapping_add(plan.fill_groups_epoch(batch));
    }
    checksum
}

fn run_deferred_plan_epoch_exact_hint(
    batches: &[BenchSlotGroups],
    plan: &mut BenchBoundarySlots,
) -> u64 {
    let mut checksum = 0u64;
    for batch in batches {
        checksum = checksum
            .wrapping_mul(131)
            .wrapping_add(plan.fill_epoch_exact_hint(batch));
    }
    checksum
}

// ---------------------------------------------------------------------------
// CPU #7a: pso_lookup (Mutex<HashMap> + Arc::clone vs OnceLock + 512-slot PsoL1Cache)
// ---------------------------------------------------------------------------

struct ComputeShaderObj {
    hash_hex: String,
    inline_pso: OnceLock<Arc<u64>>,
}

struct PsoWorkload {
    shaders: Vec<Arc<ComputeShaderObj>>,
    dispatch_shader_idx: Vec<usize>,
    draw_keys: Vec<GraphicsPsoL1Key>,
    compute_cache: Mutex<HashMap<[u8; 32], Arc<u64>>>,
    graphics_cache: Mutex<HashMap<GraphicsPsoL1Key, Arc<u64>>>,
}

fn build_pso_workload(trace: &SubmitTrace) -> PsoWorkload {
    let mut shader_map: HashMap<[u8; 16], usize> = HashMap::new();
    let mut shaders: Vec<Arc<ComputeShaderObj>> = Vec::new();
    let mut dispatch_shader_idx = Vec::new();
    let mut compute_map: HashMap<[u8; 32], Arc<u64>> = HashMap::new();

    for enc in &trace.compute_encoders {
        for d in &enc.dispatches {
            let idx = *shader_map.entry(d.shader_hash).or_insert_with(|| {
                let mut hex = String::with_capacity(32);
                for b in d.shader_hash {
                    hex.push_str(&format!("{b:02x}"));
                }
                let pso_key = *blake3::hash(hex.as_bytes()).as_bytes();
                let pso_val = Arc::new(u64::from_le_bytes(pso_key[..8].try_into().unwrap()));
                compute_map.insert(pso_key, Arc::clone(&pso_val));
                let obj = Arc::new(ComputeShaderObj {
                    hash_hex: hex,
                    inline_pso: OnceLock::new(),
                });
                let _ = obj.inline_pso.set(pso_val);
                shaders.push(obj);
                shaders.len() - 1
            });
            dispatch_shader_idx.push(idx);
        }
    }

    let mut draw_keys = Vec::new();
    let mut graphics_map: HashMap<GraphicsPsoL1Key, Arc<u64>> = HashMap::new();
    for op in &trace.draw_ops {
        if !matches!(op.op_kind, DrawOpKind::Draw | DrawOpKind::MeshDraw) {
            continue;
        }
        let mut colors = [0u32; 8];
        colors[0] = (op.rtv_key & 0xFFFF_FFFF) as u32;
        colors[1] = (op.rtv_key >> 32) as u32;
        let key = GraphicsPsoL1Key {
            pipeline_ptr: (op.rtv_key & 0xFFFF_FFFF) ^ (u64::from(op.first_slot) << 16),
            strides: [0; 32],
            colors,
            depth: (op.dsv_key & 0xFFFF_FFFF) as u32,
            stencil: (op.dsv_key >> 32) as u32,
            rects: (op.flags & 1) != 0,
            masked: (op.flags & 2) != 0,
            blend_hash: 0,
            ds_hash: 0,
        };
        graphics_map
            .entry(key)
            .or_insert_with(|| Arc::new(key.fast_hash()));
        draw_keys.push(key);
    }

    PsoWorkload {
        shaders,
        dispatch_shader_idx,
        draw_keys,
        compute_cache: Mutex::new(compute_map),
        graphics_cache: Mutex::new(graphics_map),
    }
}

fn run_pso_lookup_base(w: &PsoWorkload) -> u64 {
    let mut sum = 0u64;
    for &idx in &w.dispatch_shader_idx {
        let shader = &w.shaders[idx];
        let key = *blake3::hash(shader.hash_hex.as_bytes()).as_bytes();
        let pso = {
            let guard = w.compute_cache.lock().unwrap();
            Arc::clone(guard.get(&key).unwrap())
        };
        sum = sum.wrapping_add(*pso);
    }
    for key in &w.draw_keys {
        let pso = {
            let guard = w.graphics_cache.lock().unwrap();
            Arc::clone(guard.get(key).unwrap())
        };
        sum = sum.wrapping_add(*pso);
    }
    sum
}

fn run_pso_lookup_sub1ms(w: &PsoWorkload, l1: &mut PsoL1Cache<GraphicsPsoL1Key, Arc<u64>>) -> u64 {
    let mut sum = 0u64;
    for &idx in &w.dispatch_shader_idx {
        let shader = &w.shaders[idx];
        if let Some(pso) = shader.inline_pso.get() {
            sum = sum.wrapping_add(**pso);
        } else {
            let key = *blake3::hash(shader.hash_hex.as_bytes()).as_bytes();
            let pso = Arc::clone(w.compute_cache.lock().unwrap().get(&key).unwrap());
            let _ = shader.inline_pso.set(Arc::clone(&pso));
            sum = sum.wrapping_add(*pso);
        }
    }
    const EPOCH: u64 = 1;
    for key in &w.draw_keys {
        let h = key.fast_hash();
        if let Some(pso) = l1.get(EPOCH, h, key) {
            sum = sum.wrapping_add(**pso);
        } else {
            let pso = Arc::clone(w.graphics_cache.lock().unwrap().get(key).unwrap());
            sum = sum.wrapping_add(*pso);
            l1.insert(EPOCH, h, *key, pso);
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// CPU #7b depth_sync & CPU #5 merge_dep
// ---------------------------------------------------------------------------

struct DrawDepthRec {
    encoder_id: usize,
    read_slots: Vec<u32>,
    write_slots: Vec<u32>,
    attachment: u64,
    writes_depth: bool,
}

fn build_depth_workload(trace: &SubmitTrace) -> (BTreeMap<u32, (u64, bool)>, Vec<DrawDepthRec>) {
    let mut heap_views: BTreeMap<u32, (u64, bool)> = BTreeMap::new();
    let mut draws = Vec::new();
    let mut encoder_id = 0usize;
    let mut prev_rtv = u64::MAX;
    let mut prev_dsv = u64::MAX;

    for op in &trace.draw_ops {
        if !matches!(op.op_kind, DrawOpKind::Draw | DrawOpKind::MeshDraw) {
            if prev_rtv != u64::MAX {
                encoder_id += 1;
                prev_rtv = u64::MAX;
                prev_dsv = u64::MAX;
            }
            continue;
        }
        if op.rtv_key != prev_rtv || op.dsv_key != prev_dsv {
            if prev_rtv != u64::MAX {
                encoder_id += 1;
            }
            prev_rtv = op.rtv_key;
            prev_dsv = op.dsv_key;
        }
        let reads_depth = (op.flags & DRAW_FLAG_READS_DEPTH) != 0;
        let writes_depth = (op.flags & DRAW_FLAG_WRITES_DEPTH) != 0;
        let tex_id = op.dsv_key;
        let read_slot = ((op.dsv_key as u32) & 0xFF) * 2;
        let write_slot = read_slot + 1;
        if tex_id != 0 {
            heap_views.entry(read_slot).or_insert((tex_id, false));
            heap_views.entry(write_slot).or_insert((tex_id, true));
        }
        let read_slots = if reads_depth && tex_id != 0 {
            vec![read_slot]
        } else {
            Vec::new()
        };
        let write_slots = if writes_depth && tex_id != 0 {
            vec![write_slot]
        } else {
            Vec::new()
        };
        draws.push(DrawDepthRec {
            encoder_id,
            read_slots,
            write_slots,
            attachment: op.dsv_key,
            writes_depth,
        });
    }
    (heap_views, draws)
}

static BENCH_ATOMICS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

struct BaseDepthBatch {
    read_index: HashMap<(usize, u64), usize>,
    write_seen: HashSet<(usize, u64)>,
    writes: BTreeMap<u64, u64>,
    pending_native: Vec<u64>,
}

impl BaseDepthBatch {
    fn new() -> Self {
        Self {
            read_index: HashMap::new(),
            write_seen: HashSet::new(),
            writes: BTreeMap::new(),
            pending_native: Vec::new(),
        }
    }
    fn try_extend(
        &mut self,
        read_id: usize,
        write_id: usize,
        att: u64,
        native_reads: &[u64],
        shadow_writes: &[u64],
    ) -> bool {
        BENCH_ATOMICS[0].fetch_add(1, Ordering::Relaxed);
        let merged = self.read_index.get(&(read_id, att)).copied();
        if merged.is_none() && native_reads.iter().any(|k| self.writes.contains_key(k)) {
            BENCH_ATOMICS[1].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if merged.is_none() {
            self.pending_native.extend_from_slice(native_reads);
            self.read_index.insert((read_id, att), self.pending_native.len());
            BENCH_ATOMICS[2].fetch_add(1, Ordering::Relaxed);
        }
        if self.write_seen.insert((write_id, att)) {
            for &w in shadow_writes {
                self.writes.insert(w, w);
            }
            BENCH_ATOMICS[3].fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

struct FastDepthBatch {
    read_index: SmallInlineMap<(usize, u64), WordBuildHasher>,
    write_seen: SmallInlineSet<(usize, u64), WordBuildHasher>,
    writes: BTreeMap<u64, u64>,
    pending_native: Vec<u64>,
    mru: Option<(usize, usize, u64, usize)>,
    local_counts: [u64; 4],
}

impl FastDepthBatch {
    fn new() -> Self {
        Self {
            read_index: SmallInlineMap::new(),
            write_seen: SmallInlineSet::new(),
            writes: BTreeMap::new(),
            pending_native: Vec::new(),
            mru: None,
            local_counts: [0; 4],
        }
    }
    fn reset(&mut self) {
        for i in 0..4 {
            if self.local_counts[i] != 0 {
                BENCH_ATOMICS[i].fetch_add(self.local_counts[i], Ordering::Relaxed);
                self.local_counts[i] = 0;
            }
        }
        self.read_index.clear();
        self.write_seen.clear();
        self.writes.clear();
        self.pending_native.clear();
        self.mru = None;
    }
    #[inline]
    fn try_extend(
        &mut self,
        read_id: usize,
        write_id: usize,
        att: u64,
        native_reads: &[u64],
        shadow_writes: &[u64],
    ) -> bool {
        if read_id == 0 && write_id == 0 {
            return true;
        }
        let writes_before = self.writes.len();
        if self.mru == Some((read_id, write_id, att, writes_before)) {
            return true;
        }
        self.local_counts[0] += 1;
        let merged = self.read_index.get(&(read_id, att));
        if merged.is_none()
            && !self.writes.is_empty()
            && native_reads.iter().any(|k| self.writes.contains_key(k))
        {
            self.local_counts[1] += 1;
            return false;
        }
        if merged.is_none() {
            self.pending_native.extend_from_slice(native_reads);
            self.read_index.insert((read_id, att), self.pending_native.len());
            self.local_counts[2] += 1;
        }
        if self.write_seen.insert((write_id, att)) {
            for &w in shadow_writes {
                self.writes.insert(w, w);
            }
            self.local_counts[3] += 1;
        }
        self.mru = if self.writes.len() == writes_before {
            Some((read_id, write_id, att, writes_before))
        } else {
            None
        };
        true
    }
}

fn run_depth_sync_base(
    views: &BTreeMap<u32, (u64, bool)>,
    draws: &[DrawDepthRec],
    with_mirror: bool,
) -> u64 {
    let mut read_parts: Vec<Vec<u64>> = vec![Vec::new()];
    let mut write_parts: Vec<Vec<u64>> = vec![Vec::new()];
    let mut read_ids: HashMap<&[u32], usize, WordBuildHasher> = HashMap::default();
    let mut write_ids: HashMap<&[u32], usize, WordBuildHasher> = HashMap::default();

    let mut cur_enc = usize::MAX;
    let mut batch = BaseDepthBatch::new();
    let mut mirror: Option<BaseDepthBatch> = None;
    let mut checksum = 0u64;

    for (idx, d) in draws.iter().enumerate() {
        if d.encoder_id != cur_enc {
            checksum =
                checksum.wrapping_add(batch.pending_native.len() as u64 + batch.writes.len() as u64);
            batch = BaseDepthBatch::new();
            mirror = if with_mirror && d.writes_depth {
                Some(BaseDepthBatch::new())
            } else {
                None
            };
            cur_enc = d.encoder_id;
        }
        let r_id = *read_ids.entry(&d.read_slots).or_insert_with(|| {
            let v: Vec<u64> = d
                .read_slots
                .iter()
                .filter_map(|s| views.get(s).filter(|(_, sh)| !sh).map(|(t, _)| *t))
                .collect();
            read_parts.push(v);
            read_parts.len() - 1
        });
        let w_id = *write_ids.entry(&d.write_slots).or_insert_with(|| {
            let v: Vec<u64> = d
                .write_slots
                .iter()
                .filter_map(|s| views.get(s).filter(|(_, sh)| *sh).map(|(t, _)| *t))
                .collect();
            write_parts.push(v);
            write_parts.len() - 1
        });
        let joined = batch.try_extend(r_id, w_id, d.attachment, &read_parts[r_id], &write_parts[w_id]);
        if let Some(m) = mirror.as_mut() {
            let _ = m.try_extend(r_id, w_id, d.attachment, &read_parts[r_id], &write_parts[w_id]);
        }
        checksum ^= (u64::from(joined) << (idx & 63)) ^ (batch.writes.len() as u64);
    }
    checksum.wrapping_add(batch.pending_native.len() as u64 + batch.writes.len() as u64)
}

fn run_depth_sync_sub1ms(
    views: &BTreeMap<u32, (u64, bool)>,
    draws: &[DrawDepthRec],
    batch: &mut FastDepthBatch,
) -> u64 {
    let mut read_parts: Vec<Vec<u64>> = vec![Vec::new()];
    let mut write_parts: Vec<Vec<u64>> = vec![Vec::new()];
    let mut read_ids: HashMap<&[u32], usize, WordBuildHasher> = HashMap::default();
    let mut write_ids: HashMap<&[u32], usize, WordBuildHasher> = HashMap::default();

    let mut cur_enc = usize::MAX;
    batch.reset();
    let mut checksum = 0u64;

    for (idx, d) in draws.iter().enumerate() {
        if d.encoder_id != cur_enc {
            checksum =
                checksum.wrapping_add(batch.pending_native.len() as u64 + batch.writes.len() as u64);
            batch.reset();
            cur_enc = d.encoder_id;
        }
        let r_id = if d.read_slots.is_empty() {
            0
        } else {
            *read_ids.entry(&d.read_slots).or_insert_with(|| {
                let v: Vec<u64> = d
                    .read_slots
                    .iter()
                    .filter_map(|s| views.get(s).filter(|(_, sh)| !sh).map(|(t, _)| *t))
                    .collect();
                read_parts.push(v);
                read_parts.len() - 1
            })
        };
        let w_id = if d.write_slots.is_empty() {
            0
        } else {
            *write_ids.entry(&d.write_slots).or_insert_with(|| {
                let v: Vec<u64> = d
                    .write_slots
                    .iter()
                    .filter_map(|s| views.get(s).filter(|(_, sh)| *sh).map(|(t, _)| *t))
                    .collect();
                write_parts.push(v);
                write_parts.len() - 1
            })
        };
        let joined = batch.try_extend(r_id, w_id, d.attachment, &read_parts[r_id], &write_parts[w_id]);
        checksum ^= (u64::from(joined) << (idx & 63)) ^ (batch.writes.len() as u64);
    }
    checksum.wrapping_add(batch.pending_native.len() as u64 + batch.writes.len() as u64)
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_phase(warmup: usize, frames: usize, mut f: impl FnMut() -> u64) -> (f64, u64) {
    let mut last = 0u64;
    for _ in 0..warmup {
        last = std::hint::black_box(f());
    }
    let mut samples = Vec::with_capacity(frames);
    for _ in 0..frames {
        let t0 = Instant::now();
        last = std::hint::black_box(f());
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    (median_ms(&mut samples), last)
}

fn main() {
    let mut trace_path = PathBuf::from("/work/tmp/gta6_sx_rt_3d300.vmst");
    let mut frames = 15usize;
    let mut warmup = 3usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--trace" => trace_path = PathBuf::from(args.next().expect("--trace requires path")),
            "--frames" => frames = args.next().expect("--frames requires N").parse().unwrap(),
            "--warmup" => warmup = args.next().expect("--warmup requires N").parse().unwrap(),
            other => panic!("unknown arg: {other}"),
        }
    }

    let trace = SubmitTrace::read_from_path(&trace_path).expect("failed to load .vmst trace");
    let (over_1m, deferred_batches) = build_deferred_batches(&trace);
    let pso = build_pso_workload(&trace);
    let (depth_views, depth_draws) = build_depth_workload(&trace);

    let total_writes: usize = deferred_batches.iter().map(BenchSlotGroups::total_slots).sum();

    println!(
        "Trace: {} | boundaries={} writes={} (>=1M: {}) | dispatches={} draws={} | warmup={} frames={}",
        trace_path.display(),
        deferred_batches.len(),
        total_writes,
        over_1m,
        pso.dispatch_shader_idx.len(),
        pso.draw_keys.len(),
        warmup,
        frames,
    );

    // CPU #6 deferred_plan — real shipped BoundarySlots:
    // Baseline HashMap vs EpochSlotTable (small group-count hint <= 64) vs EpochSlotTable (exact slot-count hint)
    let mut plan_hashmap = BenchBoundarySlots::default();
    let (p6_base, c6_base) = bench_phase(warmup, frames, || {
        run_deferred_plan_hashmap(&deferred_batches, &mut plan_hashmap)
    });

    let mut plan_flat = BenchBoundarySlots::default();
    let (p6_flat, c6_flat) = bench_phase(warmup, frames, || {
        run_deferred_plan_flat(&deferred_batches, &mut plan_flat)
    });
    assert_eq!(
        c6_base, c6_flat,
        "CPU #6 deferred_plan (FlatSeen) parity MISMATCH!"
    );

    let mut plan_epoch_small = BenchBoundarySlots::default();
    let (p6_epoch_small, c6_epoch_small) = bench_phase(warmup, frames, || {
        run_deferred_plan_epoch_small_hint(&deferred_batches, &mut plan_epoch_small)
    });
    assert_eq!(
        c6_base, c6_epoch_small,
        "CPU #6 deferred_plan (small hint <= 64) parity MISMATCH!"
    );

    let mut plan_epoch_exact = BenchBoundarySlots::default();
    let (p6_epoch_exact, c6_epoch_exact) = bench_phase(warmup, frames, || {
        run_deferred_plan_epoch_exact_hint(&deferred_batches, &mut plan_epoch_exact)
    });
    assert_eq!(
        c6_base, c6_epoch_exact,
        "CPU #6 deferred_plan (exact hint) parity MISMATCH!"
    );

    // CPU #7a pso_lookup
    let (p7a_base, c7a_base) = bench_phase(warmup, frames, || run_pso_lookup_base(&pso));
    let mut pso_l1: PsoL1Cache<GraphicsPsoL1Key, Arc<u64>> = PsoL1Cache::new();
    let (p7a_fast, c7a_fast) =
        bench_phase(warmup, frames, || run_pso_lookup_sub1ms(&pso, &mut pso_l1));
    assert_eq!(c7a_base, c7a_fast, "CPU #7a pso_lookup parity MISMATCH!");

    // CPU #7b depth_sync
    let (p7b_base, c7b_base) =
        bench_phase(warmup, frames, || run_depth_sync_base(&depth_views, &depth_draws, false));
    let mut fast_batch = FastDepthBatch::new();
    let (p7b_fast, c7b_fast) = bench_phase(warmup, frames, || {
        run_depth_sync_sub1ms(&depth_views, &depth_draws, &mut fast_batch)
    });
    assert_eq!(c7b_base, c7b_fast, "CPU #7b depth_sync parity MISMATCH!");

    // CPU #5 merge_dep (with mirror_depth_access in base vs skipped in sub1ms)
    let (p5_base, c5_base) =
        bench_phase(warmup, frames, || run_depth_sync_base(&depth_views, &depth_draws, true));
    let (p5_fast, c5_fast) = bench_phase(warmup, frames, || {
        run_depth_sync_sub1ms(&depth_views, &depth_draws, &mut fast_batch)
    });
    assert_eq!(c5_base, c5_fast, "CPU #5 merge_dep parity MISMATCH!");

    let rows = [
        ("CPU #5 merge_dep", p5_base, p5_fast),
        ("CPU #6 deferred_plan (FlatSeen)", p6_base, p6_flat),
        ("CPU #6 deferred_plan (small hint <=64)", p6_base, p6_epoch_small),
        ("CPU #6 deferred_plan (exact hint)", p6_base, p6_epoch_exact),
        ("CPU #7a pso_lookup", p7a_base, p7a_fast),
        ("CPU #7b depth_sync", p7b_base, p7b_fast),
        ("CPU #7 subtotal (7a+7b)", p7a_base + p7b_base, p7a_fast + p7b_fast),
    ];

    println!();
    println!("| Phase | Base (x86_64 ms) | Sub1ms (x86_64 ms) | Speedup | Est. M3 Max Rosetta 2 (2.3x) | Parity |");
    println!("|---|---:|---:|---:|---:|---|");
    for (name, b, f) in rows {
        let speedup = if f > 0.0 { b / f } else { 0.0 };
        println!(
            "| {name} | {b:.4} | {f:.4} | {speedup:.2}x | {:.4} ms | PASS |",
            f * 2.3
        );
    }
}
