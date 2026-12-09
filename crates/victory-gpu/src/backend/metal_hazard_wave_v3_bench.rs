//! W12-279 / W12-279b: Sub-1ms Compute Pre-Encode Benchmark (`cpu_compute_sub1ms_bench`).
//!
//! Replays a captured `.vmst` 1-frame trace (e.g. `gta6_sx_rt_3d300.vmst`)
//! comparing:
//!   1. `ref_waveindex (1T)`              — Wave 12.10a2 baseline (`HazardWave::indexed`, `HazardFast::V2`, `title_count >= 2` skip)
//!   2. `hazard_wave_v3 (1T)`             — `WaveState::Single` + fused `collect+uav_ind` + `WorkerLocalAccessPool`
//!   3. `hazard_wave_v3 + par (2T/4T/6T/8T)` — probe-balanced parallel fused `collect+uav_ind` +
//!      largest-first dynamic work-stealing `SingleWavePlanner`
//!   4. `hazard_wave_v3 shadow (1T)`      — `Mode::Shadow` parity check (`mismatches == 0`)
//!
//! Asserts bit-exact barrier count AND FNV-1a checksum parity across all configs.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::metal_ccs_hazards::hazard_fast::HazardFast;
use super::metal_ccs_hazards::{
    DispatchAccess, HazardWave, Kind as HazardKind, Origin, TitleRange, Unknown, ViewClass,
    ViewFacts, WaveDecision,
};
use super::metal_compute_encode_v3::{
    read_deferred_slot_lockfree, read_table_slot_lockfree, resolve_indirect_heap_binding_lockfree,
    resolve_uav_entries_lockfree,
};
use super::metal_hazard_wave_v3::{
    CUT_DECOMPOSE_MIN_CHUNK_LEN, CUT_DECOMPOSE_MIN_ENCODER_LEN, Mode, SingleWavePlanner,
    WorkerLocalAccessPool, decompose_encoder_at_conflict_cuts_into, snapshot_telemetry,
};
use super::metal_lockfree_facts::{CellRead, RecordFacts, SlotFact, SlotFactsTable, record_facts};
use super::metal_submit_plan::{DeferredSlot, GpuRange};
use super::metal_submit_trace::{
    DISPATCH_FLAG_INDIRECT, DISPATCH_FLAG_UNKNOWN, ProbeAccessKind, SubmitTrace,
    TraceComputeDispatch, TraceComputeEncoder,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline(always)]
fn fnv_step(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(FNV_PRIME)
}

#[derive(Clone, Debug)]
pub struct Sub1msBenchRow {
    pub label: String,
    pub threads: usize,
    pub encoders: usize,
    pub dispatches: usize,
    pub collect_uav_ms: f64,
    pub haz_wave_ms: f64,
    pub total_p50_ms: f64,
    pub barriers: u64,
    pub checksum: u64,
    pub single_enc_skipped: u64,
    pub single_wave_barriers: u64,
    pub single_wave_concurrent: u64,
    pub hotrows_materialized: u64,
    pub shadow_mismatches: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Sub1msBenchOpts {
    pub warmup: usize,
    pub frames: usize,
}

impl Default for Sub1msBenchOpts {
    fn default() -> Self {
        Self { warmup: 2, frames: 10 }
    }
}

struct TraceFixture {
    heap_slots: u32,
    table: Arc<SlotFactsTable>,
    records: RecordFacts,
    slot_ranges: Vec<(u64, u64)>,
}

impl TraceFixture {
    fn from_trace(trace: &SubmitTrace) -> Self {
        let heap_slots = trace
            .heaps
            .iter()
            .map(|h| h.slots)
            .max()
            .unwrap_or(4096)
            .clamp(4096, 65536);
        let table = Arc::new(SlotFactsTable::new(0, 0, heap_slots, heap_slots, false));
        let records = RecordFacts::new();
        let mut slot_ranges = Vec::with_capacity(heap_slots as usize);

        for i in 0..heap_slots {
            let gpu_va = 0x0000_0010_0000_0000u64 + (u64::from(i) << 12);
            let title_va = 0x0000_0020_0000_0000u64 + (u64::from(i) << 12);
            let len = 256u64 + u64::from((i & 7) * 64);
            let is_uav = (i % 3) != 0;
            let key = [i, 1];
            let fact = SlotFact {
                gpu_va,
                metadata: len,
                key: Some(key),
                is_null_entry: false,
                is_pool_key: false,
                gpu_pool: false,
            };
            table.fill(i, fact);
            let vf = ViewFacts {
                class: ViewClass::Buffer,
                title: TitleRange::Range(title_va, len),
                counter: None,
                texture: None,
                is_uav,
            };
            let _ = record_facts(&records, key, true, || true, || Some(vf));
            slot_ranges.push((title_va, len));
        }

        Self { heap_slots, table, records, slot_ranges }
    }

    #[inline]
    fn read_record_lockfree(&self, key: [u32; 2]) -> Option<ViewFacts> {
        record_facts(&self.records, key, true, || true, || None).0
    }
}

fn collect_one_dispatch_ref(
    disp: &TraceComputeDispatch,
    fixture: &TraceFixture,
) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    if disp.flags & DISPATCH_FLAG_UNKNOWN != 0 {
        access.mark(Unknown::NoSummary);
        return access;
    }
    for p in &disp.probes {
        let idx = p.slot_index % fixture.heap_slots;
        let origin = match p.origin {
            0 => Origin::Root,
            2 => Origin::Indirect,
            _ => Origin::Slot,
        };
        let kind = match p.access_kind {
            ProbeAccessKind::Read | ProbeAccessKind::TextureRead => HazardKind::Read,
            ProbeAccessKind::Write
            | ProbeAccessKind::AtomicAdd
            | ProbeAccessKind::AtomicMin
            | ProbeAccessKind::TextureWrite => HazardKind::Write,
        };
        let (gpu_va, gpu_len, title_va, title_len) = match fixture.table.read_counted(idx) {
            Some((CellRead::Hit(fact), _)) => {
                let len = (fact.metadata & 0xffff_ffff).max(256);
                let (tva, tlen) = fact
                    .key
                    .and_then(|k| fixture.read_record_lockfree(k))
                    .and_then(|vf| match vf.title {
                        TitleRange::Range(va, b) => Some((va, b)),
                        _ => None,
                    })
                    .unwrap_or(fixture.slot_ranges[idx as usize]);
                (fact.gpu_va, len, tva, tlen.max(256))
            }
            _ => {
                let (tva, tlen) = fixture.slot_ranges[idx as usize];
                (tva, tlen.max(256), tva, tlen.max(256))
            }
        };
        access.push_from_in(HazardFast::V2, origin, (gpu_va, gpu_len), (title_va, title_len), kind);
    }
    access
}

fn resolve_uav_and_indirect_ref(
    disp: &TraceComputeDispatch,
    fixture: &TraceFixture,
) -> u64 {
    let mut deferred = [DeferredSlot { heap: 0, index: 0, handle: 0, twin: None }; 8];
    let mut def_len = 0usize;
    let mut heap_slots = [0u32; 16];
    let mut heap_len = 0usize;
    let mut indirect_slot: Option<u32> = None;

    for p in &disp.probes {
        let idx = p.slot_index % fixture.heap_slots;
        if p.origin == 3 && def_len < deferred.len() {
            deferred[def_len] = DeferredSlot { heap: 0, index: idx, handle: 0, twin: None };
            def_len += 1;
        } else if p.origin == 2 && indirect_slot.is_none() {
            indirect_slot = Some(idx);
        } else if heap_len < heap_slots.len() {
            heap_slots[heap_len] = idx;
            heap_len += 1;
        }
    }

    let mut h = FNV_OFFSET;
    if let Ok(entries) = resolve_uav_entries_lockfree(
        &deferred[..def_len],
        Some(&heap_slots[..heap_len]),
        false,
        |slot| {
            let fact = read_deferred_slot_lockfree(&fixture.table, slot.index).ok()??;
            let key = fact.key?;
            Some(fixture.read_record_lockfree(key)?.is_uav)
        },
        |_heap, phys| read_deferred_slot_lockfree(&fixture.table, phys),
        |slot| read_table_slot_lockfree(&fixture.table, slot),
        |key| fixture.read_record_lockfree(key),
    ) {
        for &(va, meta) in entries.as_slice() {
            h = fnv_step(h, va ^ meta);
        }
    }

    if let Some(ind_slot) = indirect_slot
        && let Ok(fact) = read_table_slot_lockfree(&fixture.table, ind_slot)
        && let Ok(Some(Some(range))) =
            resolve_indirect_heap_binding_lockfree(fact, false, |key| {
                fixture.read_record_lockfree(key)
            })
    {
        h = fnv_step(h, range.gpu.start ^ range.gpu.end);
        if let Some(t) = range.title {
            h = fnv_step(h, t.start ^ t.end);
        }
    }
    h
}

/// Single-pass fused `collect + uav_ind`:
/// probes each slot in `SlotFactsTable` + `RecordFacts` ONCE per probe
/// (avoiding the separate second pass of `resolve_uav_and_indirect_ref`),
/// producing the bit-exact `DispatchAccess` and `uav_h` hash of the separate
/// two-pass reference path.
#[inline]
fn collect_and_uav_fused_into(
    disp: &TraceComputeDispatch,
    fixture: &TraceFixture,
    access: Option<&mut DispatchAccess>,
) -> u64 {
    let is_unknown = disp.flags & DISPATCH_FLAG_UNKNOWN != 0;
    let mut access = access;
    if let Some(acc) = access.as_deref_mut() {
        acc.clear_for_v3_reuse();
        if is_unknown {
            acc.mark(Unknown::NoSummary);
        }
    }

    let mut deferred_slots = [(0u32, 0u64, 0u64, false); 8];
    let mut def_len = 0usize;
    let mut heap_entries = [(0u32, 0u64, 0u64, false); 16];
    let mut heap_len = 0usize;
    let mut ind_entry: Option<(SlotFact, Option<ViewFacts>)> = None;

    for p in &disp.probes {
        let idx = p.slot_index % fixture.heap_slots;
        let fact_opt = read_table_slot_lockfree(&fixture.table, idx).ok().flatten();
        let view_opt = fact_opt
            .and_then(|f| f.key)
            .and_then(|k| fixture.read_record_lockfree(k));

        if let Some(acc) = access.as_deref_mut()
            && !is_unknown
        {
            let origin = match p.origin {
                0 => Origin::Root,
                2 => Origin::Indirect,
                _ => Origin::Slot,
            };
            let kind = match p.access_kind {
                ProbeAccessKind::Read | ProbeAccessKind::TextureRead => HazardKind::Read,
                ProbeAccessKind::Write
                | ProbeAccessKind::AtomicAdd
                | ProbeAccessKind::AtomicMin
                | ProbeAccessKind::TextureWrite => HazardKind::Write,
            };
            let (gpu_va, gpu_len, title_va, title_len) = match fact_opt {
                Some(fact) => {
                    let len = (fact.metadata & 0xffff_ffff).max(256);
                    let (tva, tlen) = view_opt
                        .and_then(|vf| match vf.title {
                            TitleRange::Range(va, b) => Some((va, b)),
                            _ => None,
                        })
                        .unwrap_or(fixture.slot_ranges[idx as usize]);
                    (fact.gpu_va, len, tva, tlen.max(256))
                }
                None => {
                    let (tva, tlen) = fixture.slot_ranges[idx as usize];
                    (tva, tlen.max(256), tva, tlen.max(256))
                }
            };
            acc.push_from_in(HazardFast::V2, origin, (gpu_va, gpu_len), (title_va, title_len), kind);
        }

        if p.origin == 3 && def_len < deferred_slots.len() {
            let (va, meta) = fact_opt.map_or((0, 0), |f| (f.gpu_va, f.metadata));
            let is_uav = view_opt.is_some_and(|vf| vf.is_uav);
            deferred_slots[def_len] = (idx, va, meta, is_uav);
            def_len += 1;
        } else if p.origin == 2 && ind_entry.is_none() {
            if let Some(f) = fact_opt {
                ind_entry = Some((f, view_opt));
            }
        } else if heap_len < heap_entries.len() {
            let (va, meta) = fact_opt.map_or((0, 0), |f| (f.gpu_va, f.metadata));
            let is_uav =
                fact_opt.is_some_and(|f| !f.is_pool_key) && view_opt.is_some_and(|vf| vf.is_uav);
            heap_entries[heap_len] = (idx, va, meta, is_uav);
            heap_len += 1;
        }
    }

    let mut h = FNV_OFFSET;
    let mut seen = [0u32; 24];
    let mut seen_len = 0usize;
    for &(slot, va, meta, is_uav) in &deferred_slots[..def_len] {
        if seen[..seen_len].contains(&slot) {
            continue;
        }
        seen[seen_len] = slot;
        seen_len += 1;
        if is_uav {
            h = fnv_step(h, va ^ meta);
        }
    }
    for &(slot, va, meta, is_uav) in &heap_entries[..heap_len] {
        if seen[..seen_len].contains(&slot) {
            continue;
        }
        seen[seen_len] = slot;
        seen_len += 1;
        if is_uav {
            h = fnv_step(h, va ^ meta);
        }
    }
    if let Some((fact, Some(vf))) = ind_entry
        && !fact.is_null_entry
        && !fact.is_pool_key
        && vf.counter.is_none()
        && let TitleRange::Range(tva, tbytes) = vf.title
        && tbytes < u32::MAX as u64
        && let Some(title) = GpuRange::new(tva, tbytes)
        && let Some(gpu) = GpuRange::new(fact.gpu_va, fact.metadata & 0xffff_ffff)
        && title.end - title.start >= gpu.end - gpu.start
    {
        h = fnv_step(h, gpu.start ^ gpu.end);
        h = fnv_step(h, title.start ^ title.end);
    }

    h
}

fn median_ms(mut samples_ns: Vec<u128>) -> f64 {
    samples_ns.sort_unstable();
    let mid = samples_ns.len() / 2;
    samples_ns[mid] as f64 / 1_000_000.0
}

fn run_ref_baseline(
    trace: &SubmitTrace,
    fixture: &TraceFixture,
    opts: Sub1msBenchOpts,
) -> Sub1msBenchRow {
    let total_dispatches: usize = trace.compute_encoders.iter().map(|e| e.dispatches.len()).sum();
    let mut total_samples = Vec::with_capacity(opts.frames);
    let mut cu_samples = Vec::with_capacity(opts.frames);
    let mut wave_samples = Vec::with_capacity(opts.frames);
    let mut last_barriers = 0u64;
    let mut last_checksum = 0u64;
    let mut last_skipped = 0u64;

    for frame in 0..(opts.warmup + opts.frames) {
        let t0 = Instant::now();
        let mut cu_ns = 0u128;
        let mut w_ns = 0u128;
        let mut barriers = 0u64;
        let mut skipped = 0u64;
        let mut hash = FNV_OFFSET;

        for enc in &trace.compute_encoders {
            // Production requires `title_count >= 2` to enter `ConcurrentCs::Hazards`.
            if enc.dispatches.len() <= 1 {
                skipped += 1;
                let t_cu = Instant::now();
                for disp in &enc.dispatches {
                    let uav_h = resolve_uav_and_indirect_ref(disp, fixture);
                    hash = fnv_step(hash, 0);
                    hash = fnv_step(hash, uav_h);
                }
                cu_ns += t_cu.elapsed().as_nanos();
                continue;
            }
            let mut wave = HazardWave::default().indexed();
            for disp in &enc.dispatches {
                let t_cu = Instant::now();
                let acc = collect_one_dispatch_ref(disp, fixture);
                let uav_h = resolve_uav_and_indirect_ref(disp, fixture);
                cu_ns += t_cu.elapsed().as_nanos();

                let tw = Instant::now();
                let shader = std::str::from_utf8(&disp.shader_hash).unwrap_or("0000000000000000");
                let indirect = disp.flags & DISPATCH_FLAG_INDIRECT != 0;
                let dec = wave.decide_shader(&acc, shader, indirect, None).0;
                w_ns += tw.elapsed().as_nanos();

                let b = dec == WaveDecision::Barrier;
                barriers += u64::from(b);
                hash = fnv_step(hash, u64::from(b));
                hash = fnv_step(hash, uav_h);
            }
        }
        let tot = t0.elapsed().as_nanos();
        if frame >= opts.warmup {
            total_samples.push(tot);
            cu_samples.push(cu_ns);
            wave_samples.push(w_ns);
            last_barriers = barriers;
            last_checksum = hash;
            last_skipped = skipped;
        }
    }

    Sub1msBenchRow {
        label: "ref_waveindex (1T)".to_owned(),
        threads: 1,
        encoders: trace.compute_encoders.len(),
        dispatches: total_dispatches,
        collect_uav_ms: median_ms(cu_samples),
        haz_wave_ms: median_ms(wave_samples),
        total_p50_ms: median_ms(total_samples),
        barriers: last_barriers,
        checksum: last_checksum,
        single_enc_skipped: last_skipped,
        single_wave_barriers: 0,
        single_wave_concurrent: 0,
        hotrows_materialized: 0,
        shadow_mismatches: 0,
    }
}

struct WorkerScratch {
    pool: WorkerLocalAccessPool,
    planner: SingleWavePlanner,
    dispatches_buf: Vec<DispatchAccess>,
    uav_buf: Vec<u64>,
    barriers_buf: Vec<bool>,
}

impl WorkerScratch {
    fn new(max_enc_len: usize) -> Self {
        Self {
            pool: WorkerLocalAccessPool::with_capacity(max_enc_len),
            planner: SingleWavePlanner::new(),
            dispatches_buf: Vec::with_capacity(max_enc_len),
            uav_buf: Vec::with_capacity(max_enc_len),
            barriers_buf: Vec::with_capacity(max_enc_len),
        }
    }
}

#[inline]
fn process_encoder_1t(
    enc: &TraceComputeEncoder,
    fixture: &TraceFixture,
    ws: &mut WorkerScratch,
    out_barriers: &mut u64,
    out_hash: &mut u64,
) -> (u128, u128) {
    let n = enc.dispatches.len();
    if n <= 1 {
        let t_cu = Instant::now();
        for disp in &enc.dispatches {
            let uav_h = collect_and_uav_fused_into(disp, fixture, None);
            *out_hash = fnv_step(*out_hash, 0);
            *out_hash = fnv_step(*out_hash, uav_h);
        }
        return (t_cu.elapsed().as_nanos(), 0);
    }

    let t_cu = Instant::now();
    ws.dispatches_buf.clear();
    ws.uav_buf.clear();
    for disp in &enc.dispatches {
        let mut acc = ws.pool.take();
        let uav_h = collect_and_uav_fused_into(disp, fixture, Some(&mut acc));
        ws.dispatches_buf.push(acc);
        ws.uav_buf.push(uav_h);
    }
    let cu_ns = t_cu.elapsed().as_nanos();

    let t_w = Instant::now();
    *out_barriers += ws.planner.plan_encoder_slice(&ws.dispatches_buf, &mut ws.barriers_buf);
    let w_ns = t_w.elapsed().as_nanos();

    for (&b, &uav_h) in ws.barriers_buf.iter().zip(ws.uav_buf.iter()) {
        *out_hash = fnv_step(*out_hash, u64::from(b));
        *out_hash = fnv_step(*out_hash, uav_h);
    }
    ws.pool.recycle_slice(&mut ws.dispatches_buf);
    (cu_ns, w_ns)
}

/// Raw base pointer to a pre-allocated buffer owned by the calling thread for
/// the duration of `std::thread::scope`. Never creates `&mut Vec` across
/// threads; workers only form disjoint `&mut [T]` or post-barrier `&[T]` slices.
struct DisjointBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for DisjointBuf<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DisjointBuf<T> {}

// SAFETY: `DisjointBuf<T>` is only used with disjoint index ranges per worker
// in write phases and read-only `&[T]` after Acquire/Release `SpinBarrier`.
unsafe impl<T: Send> Send for DisjointBuf<T> {}
unsafe impl<T: Send> Sync for DisjointBuf<T> {}

impl<T> DisjointBuf<T> {
    fn from_vec(v: &mut [T]) -> Self {
        Self { ptr: v.as_mut_ptr(), len: v.len() }
    }

    /// # Safety
    /// Caller must ensure `start..end <= self.len` and no other thread holds a
    /// reference to any element in `start..end` during this phase.
    #[inline]
    unsafe fn range_mut<'a>(self, start: usize, end: usize) -> &'a mut [T] {
        debug_assert!(start <= end && end <= self.len);
        // SAFETY: Disjoint index range per worker, synchronized by `SpinBarrier`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }

    /// # Safety
    /// Caller must ensure `start..end <= self.len` and no thread mutates any
    /// element in `start..end` until after the next `SpinBarrier`.
    #[inline]
    unsafe fn range_ref<'a>(self, start: usize, end: usize) -> &'a [T] {
        debug_assert!(start <= end && end <= self.len);
        // SAFETY: Read-only slice after Acquire/Release barrier completion.
        unsafe { std::slice::from_raw_parts(self.ptr.add(start), end - start) }
    }
}

struct SpinBarrier {
    parties: usize,
    count: AtomicUsize,
    epoch: AtomicUsize,
}

impl SpinBarrier {
    fn new(parties: usize) -> Self {
        Self { parties, count: AtomicUsize::new(0), epoch: AtomicUsize::new(0) }
    }

    #[inline]
    fn wait(&self) {
        let g = self.epoch.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.parties {
            self.count.store(0, Ordering::Relaxed);
            self.epoch.fetch_add(1, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.epoch.load(Ordering::Acquire) == g {
                if spins < 4096 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct WorkerStats {
    barriers: u64,
    sw_b: u64,
    sw_c: u64,
    hr_m: u64,
}

/// Partition `0..flat_refs.len()` into `threads` contiguous ranges balanced by
/// probe weight (`probes.len() + 1`) so one probe-heavy encoder never stalls a
/// single worker in Stage 1.
fn probe_balanced_ranges(flat_refs: &[(&TraceComputeDispatch, bool)], threads: usize) -> Vec<(usize, usize)> {
    let n = flat_refs.len();
    let total_weight: usize = flat_refs.iter().map(|(d, _)| d.probes.len() + 1).sum();
    let mut ranges = Vec::with_capacity(threads);
    let mut start = 0usize;
    let mut acc_weight = 0usize;
    for t in 0..threads {
        if t + 1 == threads {
            ranges.push((start, n));
            break;
        }
        let target = total_weight * (t + 1) / threads;
        let mut end = start;
        while end < n && acc_weight < target {
            acc_weight += flat_refs[end].0.probes.len() + 1;
            end += 1;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges
}

fn run_v3(
    trace: &SubmitTrace,
    fixture: &TraceFixture,
    threads: usize,
    opts: Sub1msBenchOpts,
) -> Sub1msBenchRow {
    let total_dispatches: usize = trace.compute_encoders.iter().map(|e| e.dispatches.len()).sum();
    let max_enc_len = trace
        .compute_encoders
        .iter()
        .map(|e| e.dispatches.len())
        .max()
        .unwrap_or(64);
    let skipped_const = trace
        .compute_encoders
        .iter()
        .filter(|e| e.dispatches.len() <= 1)
        .count() as u64;

    let mut total_samples = Vec::with_capacity(opts.frames);
    let mut cu_samples = Vec::with_capacity(opts.frames);
    let mut wave_samples = Vec::with_capacity(opts.frames);
    let mut last_barriers = 0u64;
    let mut last_checksum = 0u64;
    let mut last_sw_b = 0u64;
    let mut last_sw_c = 0u64;
    let mut last_hr_m = 0u64;

    if threads <= 1 {
        let mut ws = WorkerScratch::new(max_enc_len);
        for frame in 0..(opts.warmup + opts.frames) {
            let t0 = Instant::now();
            let mut cu_ns = 0u128;
            let mut w_ns = 0u128;
            let mut barriers = 0u64;
            let mut hash = FNV_OFFSET;
            let sw_b_before = ws.planner.single_wave_barriers;
            let sw_c_before = ws.planner.single_wave_concurrent;
            let hr_m_before = ws.planner.hotrows_materialized;

            for enc in &trace.compute_encoders {
                let (c, w) = process_encoder_1t(enc, fixture, &mut ws, &mut barriers, &mut hash);
                cu_ns += c;
                w_ns += w;
            }

            let tot = t0.elapsed().as_nanos();
            if frame >= opts.warmup {
                total_samples.push(tot);
                cu_samples.push(cu_ns);
                wave_samples.push(w_ns);
                last_barriers = barriers;
                last_checksum = hash;
                last_sw_b = ws.planner.single_wave_barriers - sw_b_before;
                last_sw_c = ws.planner.single_wave_concurrent - sw_c_before;
                last_hr_m = ws.planner.hotrows_materialized - hr_m_before;
            }
        }
    } else {
        let mut flat_refs: Vec<(&TraceComputeDispatch, bool)> = Vec::with_capacity(total_dispatches);
        let mut multi_enc_ranges: Vec<(usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        for enc in &trace.compute_encoders {
            let len = enc.dispatches.len();
            let need_acc = len > 1;
            if need_acc {
                multi_enc_ranges.push((cursor, cursor + len));
            }
            cursor += len;
            for disp in &enc.dispatches {
                flat_refs.push((disp, need_acc));
            }
        }
        // Compute upper bound on Stage 2 chunks after exact conflict cut-point decomposition.
        let max_chunks: usize = multi_enc_ranges
            .iter()
            .map(|&(es, ee)| {
                let len = ee - es;
                if len >= CUT_DECOMPOSE_MIN_ENCODER_LEN {
                    threads.min(len / CUT_DECOMPOSE_MIN_CHUNK_LEN).max(1)
                } else {
                    1
                }
            })
            .sum();
        let stage1_ranges = probe_balanced_ranges(&flat_refs, threads);

        // Pre-allocated frame buffers (zero per-frame heap allocations).
        let mut flat_acc_vec: Vec<DispatchAccess> =
            (0..total_dispatches).map(|_| DispatchAccess::default()).collect();
        let mut flat_uav_vec = vec![0u64; total_dispatches];
        let mut flat_barriers_vec = vec![false; total_dispatches];
        let mut stage2_chunks_vec = vec![(0usize, 0usize, false); max_chunks.max(1)];

        let flat_acc = DisjointBuf::from_vec(&mut flat_acc_vec);
        let flat_uav = DisjointBuf::from_vec(&mut flat_uav_vec);
        let flat_barriers = DisjointBuf::from_vec(&mut flat_barriers_vec);
        let stage2_chunks = DisjointBuf::from_vec(&mut stage2_chunks_vec);
        let worker_stats: Vec<Mutex<WorkerStats>> =
            (0..threads).map(|_| Mutex::new(WorkerStats::default())).collect();

        let num_chunks = AtomicUsize::new(0);
        let next_chunk = AtomicUsize::new(0);
        let b_start = SpinBarrier::new(threads);
        let b_mid = SpinBarrier::new(threads);
        let b_cuts = SpinBarrier::new(threads);
        let b_end = SpinBarrier::new(threads);
        let total_iters = opts.warmup + opts.frames;

        let flat_refs_ref = &flat_refs;
        let multi_enc_ref = &multi_enc_ranges;
        let stage1_ref = &stage1_ranges;
        let worker_stats_ref = &worker_stats;
        let num_chunks_ref = &num_chunks;
        let next_chunk_ref = &next_chunk;
        let b_start_ref = &b_start;
        let b_mid_ref = &b_mid;
        let b_cuts_ref = &b_cuts;
        let b_end_ref = &b_end;

        let run_stage1 = |tid: usize| {
            let (d_start, d_end) = stage1_ref[tid];
            // SAFETY: `stage1_ref` partitions `0..total_dispatches` into pairwise
            // disjoint ranges; each thread writes only its own slice before `b_mid`.
            let acc_slice = unsafe { flat_acc.range_mut(d_start, d_end) };
            let uav_slice = unsafe { flat_uav.range_mut(d_start, d_end) };
            for (i, &(disp, need_acc)) in flat_refs_ref[d_start..d_end].iter().enumerate() {
                uav_slice[i] = collect_and_uav_fused_into(
                    disp,
                    fixture,
                    need_acc.then_some(&mut acc_slice[i]),
                );
            }
        };

        let run_stage2 = |tid: usize, planner: &mut SingleWavePlanner, b_tmp: &mut Vec<bool>| {
            let mut l_b = 0u64;
            let swb0 = planner.single_wave_barriers;
            let swc0 = planner.single_wave_concurrent;
            let hrm0 = planner.hotrows_materialized;
            let total_chunks = num_chunks_ref.load(Ordering::Relaxed);
            // SAFETY: `b_cuts` synchronized tid 0's writes to `stage2_chunks[..total_chunks]`.
            let chunks = unsafe { stage2_chunks.range_ref(0, total_chunks) };
            loop {
                let work_idx = next_chunk_ref.fetch_add(1, Ordering::Relaxed);
                if work_idx >= total_chunks {
                    break;
                }
                let (cs, ce, starts_with_barrier) = chunks[work_idx];
                // SAFETY: `b_mid` synchronized Stage 1 writes; `flat_acc` is read-only
                // in Stage 2, and `next_chunk` assigns each disjoint `(cs..ce)` barrier
                // range to at most one worker.
                let chunk_acc = unsafe { flat_acc.range_ref(cs, ce) };
                let chunk_barriers = unsafe { flat_barriers.range_mut(cs, ce) };
                l_b += planner.plan_encoder_chunk(chunk_acc, starts_with_barrier, b_tmp);
                chunk_barriers.copy_from_slice(b_tmp);
            }
            let mut st = worker_stats_ref[tid].lock().expect("uncontended worker stats");
            *st = WorkerStats {
                barriers: l_b,
                sw_b: planner.single_wave_barriers - swb0,
                sw_c: planner.single_wave_concurrent - swc0,
                hr_m: planner.hotrows_materialized - hrm0,
            };
        };

        std::thread::scope(|s| {
            for tid in 1..threads {
                s.spawn(move || {
                    let mut planner = SingleWavePlanner::new();
                    let mut b_tmp = Vec::with_capacity(max_enc_len);
                    for _ in 0..total_iters {
                        b_start_ref.wait();
                        run_stage1(tid);
                        b_mid_ref.wait();
                        b_cuts_ref.wait();
                        run_stage2(tid, &mut planner, &mut b_tmp);
                        b_end_ref.wait();
                    }
                });
            }

            let mut planner = SingleWavePlanner::new();
            let mut b_tmp = Vec::with_capacity(max_enc_len);
            let mut chunks_tmp: Vec<(usize, usize, bool)> = Vec::with_capacity(max_chunks.max(1));
            for frame in 0..total_iters {
                let t0 = Instant::now();
                b_start_ref.wait();
                let t_cu = Instant::now();
                run_stage1(0);
                b_mid_ref.wait();
                let cu_ns = t_cu.elapsed().as_nanos();

                let t_w = Instant::now();
                chunks_tmp.clear();
                for &(es, ee) in multi_enc_ref {
                    let len = ee - es;
                    if len >= CUT_DECOMPOSE_MIN_ENCODER_LEN {
                        // SAFETY: `b_mid` synchronized Stage 1 writes; `flat_acc` is read-only.
                        let enc_acc = unsafe { flat_acc.range_ref(es, ee) };
                        decompose_encoder_at_conflict_cuts_into(
                            enc_acc,
                            threads,
                            CUT_DECOMPOSE_MIN_CHUNK_LEN,
                            es,
                            &mut chunks_tmp,
                        );
                    } else {
                        chunks_tmp.push((es, ee, false));
                    }
                }
                chunks_tmp.sort_unstable_by(|a, b| {
                    (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0))
                });
                let n_chunks = chunks_tmp.len();
                // SAFETY: Only tid 0 writes `stage2_chunks[..n_chunks]` before `b_cuts`.
                unsafe { stage2_chunks.range_mut(0, n_chunks) }.copy_from_slice(&chunks_tmp);
                num_chunks_ref.store(n_chunks, Ordering::Relaxed);
                next_chunk_ref.store(0, Ordering::Relaxed);
                b_cuts_ref.wait();

                run_stage2(0, &mut planner, &mut b_tmp);
                b_end_ref.wait();
                let w_ns = t_w.elapsed().as_nanos();

                let mut barriers = 0u64;
                let mut sw_b = 0u64;
                let mut sw_c = 0u64;
                let mut hr_m = 0u64;
                for st_mtx in worker_stats_ref {
                    let st = *st_mtx.lock().expect("post-barrier worker stats");
                    barriers += st.barriers;
                    sw_b += st.sw_b;
                    sw_c += st.sw_c;
                    hr_m += st.hr_m;
                }
                // SAFETY: `b_end` synchronized all Stage 1 & Stage 2 writes;
                // workers are parked at `b_start` until the next iteration.
                let all_b = unsafe { flat_barriers.range_ref(0, total_dispatches) };
                let all_uav = unsafe { flat_uav.range_ref(0, total_dispatches) };
                let mut hash = FNV_OFFSET;
                for (&b, &uav_h) in all_b.iter().zip(all_uav.iter()) {
                    hash = fnv_step(hash, u64::from(b));
                    hash = fnv_step(hash, uav_h);
                }
                let tot = t0.elapsed().as_nanos();
                if frame >= opts.warmup {
                    total_samples.push(tot);
                    cu_samples.push(cu_ns);
                    wave_samples.push(w_ns);
                    last_barriers = barriers;
                    last_checksum = hash;
                    last_sw_b = sw_b;
                    last_sw_c = sw_c;
                    last_hr_m = hr_m;
                }
            }
        });
    }

    let label = if threads <= 1 {
        "hazard_wave_v3 (1T)".to_owned()
    } else {
        format!("hazard_wave_v3 + par ({threads}T)")
    };

    Sub1msBenchRow {
        label,
        threads,
        encoders: trace.compute_encoders.len(),
        dispatches: total_dispatches,
        collect_uav_ms: median_ms(cu_samples),
        haz_wave_ms: median_ms(wave_samples),
        total_p50_ms: median_ms(total_samples),
        barriers: last_barriers,
        checksum: last_checksum,
        single_enc_skipped: skipped_const,
        single_wave_barriers: last_sw_b,
        single_wave_concurrent: last_sw_c,
        hotrows_materialized: last_hr_m,
        shadow_mismatches: 0,
    }
}

fn run_v3_shadow(trace: &SubmitTrace, fixture: &TraceFixture) -> Sub1msBenchRow {
    let total_dispatches: usize = trace.compute_encoders.iter().map(|e| e.dispatches.len()).sum();
    let before = snapshot_telemetry().mismatches;
    let t0 = Instant::now();
    let mut barriers = 0u64;
    let mut hash = FNV_OFFSET;
    for enc in &trace.compute_encoders {
        if enc.dispatches.len() <= 1 {
            for disp in &enc.dispatches {
                let uav_h = resolve_uav_and_indirect_ref(disp, fixture);
                hash = fnv_step(hash, 0);
                hash = fnv_step(hash, uav_h);
            }
            continue;
        }
        let mut wave = HazardWave::default().with_v3(Mode::Shadow);
        for disp in &enc.dispatches {
            let acc = collect_one_dispatch_ref(disp, fixture);
            let uav_h = resolve_uav_and_indirect_ref(disp, fixture);
            let shader = std::str::from_utf8(&disp.shader_hash).unwrap_or("0000000000000000");
            let indirect = disp.flags & DISPATCH_FLAG_INDIRECT != 0;
            let dec = wave.decide_shader(&acc, shader, indirect, None).0;
            let b = dec == WaveDecision::Barrier;
            barriers += u64::from(b);
            hash = fnv_step(hash, u64::from(b));
            hash = fnv_step(hash, uav_h);
        }
    }
    let elapsed_ms = t0.elapsed().as_nanos() as f64 / 1_000_000.0;
    let mismatches = snapshot_telemetry().mismatches - before;

    Sub1msBenchRow {
        label: "hazard_wave_v3 shadow (1T)".to_owned(),
        threads: 1,
        encoders: trace.compute_encoders.len(),
        dispatches: total_dispatches,
        collect_uav_ms: 0.0,
        haz_wave_ms: 0.0,
        total_p50_ms: elapsed_ms,
        barriers,
        checksum: hash,
        single_enc_skipped: 0,
        single_wave_barriers: 0,
        single_wave_concurrent: 0,
        hotrows_materialized: 0,
        shadow_mismatches: mismatches,
    }
}

pub fn run_sub1ms_compute_bench(
    trace: &SubmitTrace,
    opts: Sub1msBenchOpts,
) -> Result<Vec<Sub1msBenchRow>, String> {
    let fixture = TraceFixture::from_trace(trace);
    let ref_row = run_ref_baseline(trace, &fixture, opts);
    let v3_1t = run_v3(trace, &fixture, 1, opts);
    let v3_2t = run_v3(trace, &fixture, 2, opts);
    let v3_4t = run_v3(trace, &fixture, 4, opts);
    let v3_6t = run_v3(trace, &fixture, 6, opts);
    let v3_8t = run_v3(trace, &fixture, 8, opts);
    let shadow = run_v3_shadow(trace, &fixture);

    let rows = vec![ref_row, v3_1t, v3_2t, v3_4t, v3_6t, v3_8t, shadow];
    let expected_barriers = rows[0].barriers;
    let expected_checksum = rows[0].checksum;
    for r in &rows[1..] {
        if r.barriers != expected_barriers {
            return Err(format!(
                "BARRIER MISMATCH in {}: got {} vs ref {}",
                r.label, r.barriers, expected_barriers
            ));
        }
        if r.checksum != expected_checksum {
            return Err(format!(
                "CHECKSUM MISMATCH in {}: got 0x{:016x} vs ref 0x{:016x}",
                r.label, r.checksum, expected_checksum
            ));
        }
        if r.shadow_mismatches != 0 {
            return Err(format!(
                "SHADOW MISMATCH in {}: {} mismatches",
                r.label, r.shadow_mismatches
            ));
        }
    }
    Ok(rows)
}
