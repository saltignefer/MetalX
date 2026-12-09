//! W12-247 Stage 2: binary trace capturer & reader (`.vmst`) for the
//! `metal-submit` thread (`VICTORY_METAL_SUBMIT_TRACE_FRAME=<N>` with
//! `VICTORY_METAL_SUBMIT_TRACE_OUT=<file>`, or `=<A>..<B>` with
//! `VICTORY_METAL_SUBMIT_TRACE_OUT=<dir>` for a series, see
//! [`super::metal_submit_trace_series`]).
//!
//! Zero overhead when unset: [`active`] is a single `Relaxed` atomic byte load
//! once initialized, and flips to off right after the last captured frame.
//! Self-contained explicit little-endian binary encoding with IEEE 802.3 CRC32
//! validation (zero external serialization crates).

#[cfg(any(windows, test))]
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::Mutex;

pub const MAGIC: [u8; 4] = *b"VMST";
pub const VERSION: u32 = 1;

/// Hard upper bound on `.vmst` file size accepted by the decoder (256 MiB).
pub const MAX_VMST_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Hard upper bound on in-memory live capture buffer size (256 MiB).
pub const MAX_LIVE_CAPTURE_BYTES: usize = 256 * 1024 * 1024;
/// Hard upper bound on declared heaps per trace.
pub const MAX_HEAPS: usize = 4_096;
/// Hard upper bound on declared slots per heap (4M slots).
pub const MAX_HEAP_SLOTS: u32 = 4_194_304;
/// Hard upper bound on aggregate slots across all heaps in one trace (8M slots).
pub const MAX_TOTAL_HEAP_SLOTS: u64 = 8_388_608;
/// Hard upper bound on record count for any single section or nested list.
pub const MAX_RECORDS_PER_SECTION: usize = 4_194_304;

// Minimum serialized byte size per record type (used to bound Vec::with_capacity
// before allocation in `SubmitTrace::decode`).
const MIN_HEAP_BYTES: usize = 8 + 4 + 4 + 4;
const MIN_SLOT_INIT_BYTES: usize = 4 + 8 + 8 + 1 + 4 + 4 + 8 + 8 + 8 + 4 + 1 + 4 + 1;
const MIN_POOL_SPAN_BYTES: usize = 8 + 8 + 8 + 4 + 1;
const MIN_ORD_BATCH_BYTES: usize = 4;
const MIN_ORD_SLOT_BYTES: usize = 4 + 4 + 4 + 4 + 8 + 8 + 8 + 8 + 8 + 4 + 1 + 1 + 4 + 1;
const MIN_PENDING_BYTES: usize = 4 + 4 + 1 + 4 + 4 + 8 + 8 + 8 + 8 + 1 + 1 + 1;
const MIN_EVICTED_BYTES: usize = 4 + 4 + 8 + 8 + 1 + 1;
const MIN_ALIAS_BYTES: usize = 4 + 4 + 8 + 8 + 8 + 8;
const MIN_ENCODER_BYTES: usize = 16 + 1 + 1 + 1 + 4;
const MIN_DISPATCH_BYTES: usize = 16 + 8 + 1 + 4;
const MIN_PROBE_BYTES: usize = 4 + 4 + 1 + 1 + 1 + 1 + 2 + 2;
const MIN_DRAW_OP_BYTES: usize = 1 + 8 + 8 + 1 + 2 + 4;
const MIN_AHEAD_BATCH_BYTES: usize = 4;
const MIN_AHEAD_SLOT_BYTES: usize = 8;

const STATE_UNREAD: u8 = 0;
const STATE_OFF: u8 = 1;
const STATE_ACTIVE: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(STATE_UNREAD);
static CONFIG: OnceLock<Option<TraceConfig>> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceConfig {
    /// First and last 3D frame to capture, inclusive (equal for one frame).
    pub first: u64,
    pub last: u64,
    /// `FRAME=A..B`: `out` is a directory of `frame-<n>.vmst` files plus
    /// `manifest.txt`. `FRAME=N`: `out` is the `.vmst` file itself.
    pub series: bool,
    pub out: PathBuf,
}

impl TraceConfig {
    pub fn path_for(&self, frame_3d: u64) -> PathBuf {
        if self.series {
            self.out.join(super::metal_submit_trace_series::frame_file_name(frame_3d))
        } else {
            self.out.clone()
        }
    }

    /// The next 3D frame to capture after `frame_3d` closed, if any.
    pub fn next_after(&self, frame_3d: u64) -> Option<u64> {
        (frame_3d < self.last).then_some(frame_3d + 1)
    }
}

/// `Ok(None)`: capture off (`FRAME` unset, empty or `0`). `Err`: `FRAME` is set
/// but malformed, or `OUT` is missing, relative or inside a source tree; the
/// capture then stays off and the error is logged.
pub fn parse_config(frame_val: Option<&str>, out_val: Option<&str>) -> Result<Option<TraceConfig>, String> {
    let Some(frame_val) = frame_val.map(str::trim).filter(|v| !v.is_empty() && *v != "0") else {
        return Ok(None);
    };
    let (first, last, series) = super::metal_submit_trace_series::parse_frames(frame_val)
        .map_err(|e| format!("VICTORY_METAL_SUBMIT_TRACE_FRAME: {e}"))?;
    let out = out_val.map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from).ok_or_else(|| {
        "VICTORY_METAL_SUBMIT_TRACE_OUT is required: an absolute path outside the VIctory \
         source tree (a .vmst file for FRAME=N, a directory for FRAME=A..B)"
            .to_owned()
    })?;
    super::out_policy::ensure_capture_out(&out, "submit trace output (VICTORY_METAL_SUBMIT_TRACE_OUT)")?;
    Ok(Some(TraceConfig { first, last, series, out }))
}

#[cold]
#[inline(never)]
fn init_state() -> bool {
    let cfg = CONFIG.get_or_init(|| {
        let frame = victory_flags::flag_var!("VICTORY_METAL_SUBMIT_TRACE_FRAME");
        let out = victory_flags::flag_var!("VICTORY_METAL_SUBMIT_TRACE_OUT");
        let parsed = parse_config(frame.as_deref(), out.as_deref()).unwrap_or_else(|err| {
            tracing::warn!("Metal: submit trace capture not armed: {err}");
            None
        });
        if let Some(ref c) = parsed {
            tracing::info!(
                first = c.first,
                last = c.last,
                path = %c.out.display(),
                "Metal: armed submit trace capture (VICTORY_METAL_SUBMIT_TRACE_FRAME)"
            );
        }
        parsed
    });
    let next = if cfg.is_some() { STATE_ACTIVE } else { STATE_OFF };
    let _ = STATE.compare_exchange(STATE_UNREAD, next, Ordering::Relaxed, Ordering::Relaxed);
    next == STATE_ACTIVE
}

/// Fast-path check guarded around trace hooks. When unset or already finished,
/// executes a single `Relaxed` atomic byte load.
#[inline]
pub fn active() -> bool {
    match STATE.load(Ordering::Relaxed) {
        STATE_OFF => false,
        STATE_ACTIVE => true,
        _ => init_state(),
    }
}

/// Slot descriptor kind recorded in trace.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotKind {
    PoolBuffer = 0,
    PlainBuffer = 1,
    TypedBuffer = 2,
    Texture = 3,
    Cbv = 4,
    Twin = 5,
    Null = 6,
}

impl SlotKind {
    pub fn try_from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::PoolBuffer),
            1 => Ok(Self::PlainBuffer),
            2 => Ok(Self::TypedBuffer),
            3 => Ok(Self::Texture),
            4 => Ok(Self::Cbv),
            5 => Ok(Self::Twin),
            6 => Ok(Self::Null),
            _ => Err(format!("invalid vmst SlotKind discriminant: {v}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceSlotInit {
    pub index: u32,
    pub gpu_va: u64,
    pub metadata: u64,
    pub key: Option<[u32; 2]>,
    pub title_va: u64,
    pub bytes: u64,
    pub table_va: u64,
    pub table_meta: u32,
    pub kind: SlotKind,
    pub format: u32,
    pub uav: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceHeap {
    pub heap_id: u64,
    pub slots: u32,
    pub memory_base: u32,
    pub initial_slots: Vec<TraceSlotInit>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TracePoolSpan {
    pub title_start: u64,
    pub len: u64,
    pub section_gpu_base: u64,
    pub section_id: u32,
    pub is_direct_pin: bool,
}

/// Deferred ordinary slot operation kind.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrdinaryKind {
    PoolHit = 0,
    PoolMiss = 1,
    CbvWriteThrough = 2,
    TypedBuffer = 3,
    Texture = 4,
    Twin = 5,
}

impl OrdinaryKind {
    pub fn try_from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::PoolHit),
            1 => Ok(Self::PoolMiss),
            2 => Ok(Self::CbvWriteThrough),
            3 => Ok(Self::TypedBuffer),
            4 => Ok(Self::Texture),
            5 => Ok(Self::Twin),
            _ => Err(format!("invalid vmst OrdinaryKind discriminant: {v}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceOrdinarySlot {
    pub heap_idx: u32,
    pub slot_index: u32,
    pub record_key: [u32; 2],
    pub title_va: u64,
    pub bytes: u64,
    pub gpu_va: u64,
    pub metadata: u64,
    pub table_va: u64,
    pub table_meta: u32,
    pub kind: OrdinaryKind,
    pub uav: bool,
    pub format: u32,
    pub prepared_hit: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceOrdinaryBatch {
    pub slots: Vec<TraceOrdinarySlot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TracePendingSlot {
    pub heap_idx: u32,
    pub slot_index: u32,
    /// 0 = Constant, 1 = Table, 2 = Placed
    pub record_kind: u8,
    pub record_key: [u32; 2],
    pub title_va: u64,
    pub bytes: u64,
    pub gpu_va: u64,
    pub metadata: u64,
    pub is_pool: bool,
    pub is_pinned: bool,
    pub is_same: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceEvictedSlot {
    pub heap_idx: u32,
    pub slot_index: u32,
    pub memory: u64,
    pub len: u64,
    pub parkable_hole: bool,
    pub epoch_moved: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceAliasSlot {
    pub heap_idx: u32,
    pub slot_index: u32,
    pub gpu_va: u64,
    pub metadata: u64,
    pub title_va: u64,
    pub bytes: u64,
}

/// Probe access kind for compute hazard collection.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeAccessKind {
    Read = 0,
    Write = 1,
    AtomicAdd = 2,
    AtomicMin = 3,
    TextureRead = 4,
    TextureWrite = 5,
}

impl ProbeAccessKind {
    pub fn try_from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Read),
            1 => Ok(Self::Write),
            2 => Ok(Self::AtomicAdd),
            3 => Ok(Self::AtomicMin),
            4 => Ok(Self::TextureRead),
            5 => Ok(Self::TextureWrite),
            _ => Err(format!("invalid vmst ProbeAccessKind discriminant: {v}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceSlotProbe {
    pub heap_idx: u32,
    pub slot_index: u32,
    pub access_kind: ProbeAccessKind,
    /// 0 = Slot, 1 = Root, 2 = Deferred, 3 = ConstWindow
    pub origin: u8,
    pub mip_start: u8,
    pub mip_count: u8,
    pub slice_start: u16,
    pub slice_count: u16,
}

pub const DISPATCH_FLAG_INDIRECT: u8 = 1 << 0;
pub const DISPATCH_FLAG_RT_RESOLVE: u8 = 1 << 1;
pub const DISPATCH_FLAG_UNKNOWN: u8 = 1 << 2;
pub const DISPATCH_FLAG_WRITES_TEXTURE: u8 = 1 << 3;
pub const DISPATCH_FLAG_SOLE_BACKING: u8 = 1 << 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceComputeDispatch {
    pub shader_hash: [u8; 16],
    pub cmd_id: u64,
    pub flags: u8,
    pub probes: Vec<TraceSlotProbe>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceComputeEncoder {
    pub head_hash: [u8; 16],
    pub is_particle: bool,
    pub is_rt_resolve: bool,
    pub concurrent: bool,
    pub dispatches: Vec<TraceComputeDispatch>,
}

/// Draw / schedule op kind for `op_plan`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawOpKind {
    Draw = 0,
    MeshDraw = 1,
    ClearRtv = 2,
    ClearDsv = 3,
    UavBarrier = 4,
    ComputeMarker = 5,
    Blit = 6,
}

impl DrawOpKind {
    pub fn try_from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Draw),
            1 => Ok(Self::MeshDraw),
            2 => Ok(Self::ClearRtv),
            3 => Ok(Self::ClearDsv),
            4 => Ok(Self::UavBarrier),
            5 => Ok(Self::ComputeMarker),
            6 => Ok(Self::Blit),
            _ => Err(format!("invalid vmst DrawOpKind discriminant: {v}")),
        }
    }
}

pub const DRAW_FLAG_READS_DEPTH: u8 = 1 << 0;
pub const DRAW_FLAG_WRITES_DEPTH: u8 = 1 << 1;
pub const DRAW_FLAG_INDIRECT: u8 = 1 << 2;
pub const DRAW_FLAG_READONLY_DEPTH: u8 = 1 << 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceDrawOp {
    pub op_kind: DrawOpKind,
    pub rtv_key: u64,
    pub dsv_key: u64,
    pub flags: u8,
    pub slot_count: u16,
    pub first_slot: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceAheadBatch {
    pub slots: Vec<(u32, u32)>,
}

/// Complete self-contained 1-frame `metal-submit` trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitTrace {
    pub frame: u64,
    pub seed: u64,
    pub heaps: Vec<TraceHeap>,
    pub pool_spans: Vec<TracePoolSpan>,
    pub ordinary_batches: Vec<TraceOrdinaryBatch>,
    pub pending: Vec<TracePendingSlot>,
    pub evicted: Vec<TraceEvictedSlot>,
    pub aliases: Vec<TraceAliasSlot>,
    pub compute_encoders: Vec<TraceComputeEncoder>,
    pub draw_ops: Vec<TraceDrawOp>,
    pub ahead_batches: Vec<TraceAheadBatch>,
}

fn check_count(
    name: &str,
    count: usize,
    min_record_bytes: usize,
    max_count: usize,
    remaining: usize,
) -> Result<usize, String> {
    if count > max_count {
        return Err(format!("vmst {name} count {count} exceeds limit {max_count}"));
    }
    let min_bytes = count
        .checked_mul(min_record_bytes)
        .ok_or_else(|| format!("vmst {name} count {count} overflows byte size"))?;
    if min_bytes > remaining {
        return Err(format!(
            "vmst {name} count {count} requires at least {min_bytes} bytes, only {remaining} remaining"
        ));
    }
    Ok(count)
}

impl SubmitTrace {
    pub fn empty(frame: u64) -> Self {
        Self {
            frame,
            seed: 0,
            heaps: Vec::new(),
            pool_spans: Vec::new(),
            ordinary_batches: Vec::new(),
            pending: Vec::new(),
            evicted: Vec::new(),
            aliases: Vec::new(),
            compute_encoders: Vec::new(),
            draw_ops: Vec::new(),
            ahead_batches: Vec::new(),
        }
    }

    pub fn total_ordinary_slots(&self) -> usize {
        self.ordinary_batches.iter().map(|b| b.slots.len()).sum()
    }

    pub fn total_dispatches(&self) -> usize {
        self.compute_encoders.iter().map(|e| e.dispatches.len()).sum()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(&MAGIC);
        put_u32(&mut out, VERSION);
        put_u32(&mut out, 0); // flags
        put_u64(&mut out, self.frame);
        put_u64(&mut out, self.seed);

        put_u32(&mut out, self.heaps.len() as u32);
        put_u32(&mut out, self.pool_spans.len() as u32);
        put_u32(&mut out, self.ordinary_batches.len() as u32);
        put_u32(&mut out, self.pending.len() as u32);
        put_u32(&mut out, self.evicted.len() as u32);
        put_u32(&mut out, self.aliases.len() as u32);
        put_u32(&mut out, self.compute_encoders.len() as u32);
        put_u32(&mut out, self.draw_ops.len() as u32);
        put_u32(&mut out, self.ahead_batches.len() as u32);

        for h in &self.heaps {
            put_u64(&mut out, h.heap_id);
            put_u32(&mut out, h.slots);
            put_u32(&mut out, h.memory_base);
            put_u32(&mut out, h.initial_slots.len() as u32);
            for s in &h.initial_slots {
                put_u32(&mut out, s.index);
                put_u64(&mut out, s.gpu_va);
                put_u64(&mut out, s.metadata);
                match s.key {
                    Some([a, b]) => {
                        out.push(1);
                        put_u32(&mut out, a);
                        put_u32(&mut out, b);
                    }
                    None => {
                        out.push(0);
                        put_u32(&mut out, 0);
                        put_u32(&mut out, 0);
                    }
                }
                put_u64(&mut out, s.title_va);
                put_u64(&mut out, s.bytes);
                put_u64(&mut out, s.table_va);
                put_u32(&mut out, s.table_meta);
                out.push(s.kind as u8);
                put_u32(&mut out, s.format);
                out.push(u8::from(s.uav));
            }
        }

        for sp in &self.pool_spans {
            put_u64(&mut out, sp.title_start);
            put_u64(&mut out, sp.len);
            put_u64(&mut out, sp.section_gpu_base);
            put_u32(&mut out, sp.section_id);
            out.push(u8::from(sp.is_direct_pin));
        }

        for batch in &self.ordinary_batches {
            put_u32(&mut out, batch.slots.len() as u32);
            for s in &batch.slots {
                put_u32(&mut out, s.heap_idx);
                put_u32(&mut out, s.slot_index);
                put_u32(&mut out, s.record_key[0]);
                put_u32(&mut out, s.record_key[1]);
                put_u64(&mut out, s.title_va);
                put_u64(&mut out, s.bytes);
                put_u64(&mut out, s.gpu_va);
                put_u64(&mut out, s.metadata);
                put_u64(&mut out, s.table_va);
                put_u32(&mut out, s.table_meta);
                out.push(s.kind as u8);
                out.push(u8::from(s.uav));
                put_u32(&mut out, s.format);
                out.push(u8::from(s.prepared_hit));
            }
        }

        for p in &self.pending {
            put_u32(&mut out, p.heap_idx);
            put_u32(&mut out, p.slot_index);
            out.push(p.record_kind);
            put_u32(&mut out, p.record_key[0]);
            put_u32(&mut out, p.record_key[1]);
            put_u64(&mut out, p.title_va);
            put_u64(&mut out, p.bytes);
            put_u64(&mut out, p.gpu_va);
            put_u64(&mut out, p.metadata);
            out.push(u8::from(p.is_pool));
            out.push(u8::from(p.is_pinned));
            out.push(u8::from(p.is_same));
        }

        for e in &self.evicted {
            put_u32(&mut out, e.heap_idx);
            put_u32(&mut out, e.slot_index);
            put_u64(&mut out, e.memory);
            put_u64(&mut out, e.len);
            out.push(u8::from(e.parkable_hole));
            out.push(u8::from(e.epoch_moved));
        }

        for a in &self.aliases {
            put_u32(&mut out, a.heap_idx);
            put_u32(&mut out, a.slot_index);
            put_u64(&mut out, a.gpu_va);
            put_u64(&mut out, a.metadata);
            put_u64(&mut out, a.title_va);
            put_u64(&mut out, a.bytes);
        }

        for enc in &self.compute_encoders {
            out.extend_from_slice(&enc.head_hash);
            out.push(u8::from(enc.is_particle));
            out.push(u8::from(enc.is_rt_resolve));
            out.push(u8::from(enc.concurrent));
            put_u32(&mut out, enc.dispatches.len() as u32);
            for d in &enc.dispatches {
                out.extend_from_slice(&d.shader_hash);
                put_u64(&mut out, d.cmd_id);
                out.push(d.flags);
                put_u32(&mut out, d.probes.len() as u32);
                for pr in &d.probes {
                    put_u32(&mut out, pr.heap_idx);
                    put_u32(&mut out, pr.slot_index);
                    out.push(pr.access_kind as u8);
                    out.push(pr.origin);
                    out.push(pr.mip_start);
                    out.push(pr.mip_count);
                    put_u16(&mut out, pr.slice_start);
                    put_u16(&mut out, pr.slice_count);
                }
            }
        }

        for d in &self.draw_ops {
            out.push(d.op_kind as u8);
            put_u64(&mut out, d.rtv_key);
            put_u64(&mut out, d.dsv_key);
            out.push(d.flags);
            put_u16(&mut out, d.slot_count);
            put_u32(&mut out, d.first_slot);
        }

        for ab in &self.ahead_batches {
            put_u32(&mut out, ab.slots.len() as u32);
            for &(heap_idx, slot_idx) in &ab.slots {
                put_u32(&mut out, heap_idx);
                put_u32(&mut out, slot_idx);
            }
        }

        let crc = crc32(&out);
        put_u32(&mut out, crc);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if (bytes.len() as u64) > MAX_VMST_FILE_BYTES {
            return Err(format!(
                "vmst trace too large ({} bytes, limit {} bytes)",
                bytes.len(),
                MAX_VMST_FILE_BYTES
            ));
        }
        if bytes.len() < 4 + 4 + 4 + 8 + 8 + 9 * 4 + 4 {
            return Err(format!("vmst trace too short ({} bytes)", bytes.len()));
        }
        let body = &bytes[..bytes.len() - 4];
        let expected_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        let actual_crc = crc32(body);
        if expected_crc != actual_crc {
            return Err(format!(
                "vmst CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            ));
        }

        let mut r = Reader::new(body);
        let magic = r.take_fixed::<4>()?;
        if magic != MAGIC {
            return Err(format!("invalid vmst magic: {magic:?}"));
        }
        let version = r.get_u32()?;
        if version != VERSION {
            return Err(format!("unsupported vmst version: {version} (expected {VERSION})"));
        }
        let _flags = r.get_u32()?;
        let frame = r.get_u64()?;
        let seed = r.get_u64()?;

        let heaps_n = r.get_u32()? as usize;
        let spans_n = r.get_u32()? as usize;
        let ord_n = r.get_u32()? as usize;
        let pend_n = r.get_u32()? as usize;
        let evict_n = r.get_u32()? as usize;
        let alias_n = r.get_u32()? as usize;
        let enc_n = r.get_u32()? as usize;
        let draw_n = r.get_u32()? as usize;
        let ahead_n = r.get_u32()? as usize;

        // Validate every top-level section count against remaining bytes and hard caps
        // BEFORE reserving any Vec capacity.
        let rem = r.remaining();
        let min_total = [
            check_count("heaps", heaps_n, MIN_HEAP_BYTES, MAX_HEAPS, rem)? * MIN_HEAP_BYTES,
            check_count("pool_spans", spans_n, MIN_POOL_SPAN_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_POOL_SPAN_BYTES,
            check_count("ordinary_batches", ord_n, MIN_ORD_BATCH_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_ORD_BATCH_BYTES,
            check_count("pending", pend_n, MIN_PENDING_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_PENDING_BYTES,
            check_count("evicted", evict_n, MIN_EVICTED_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_EVICTED_BYTES,
            check_count("aliases", alias_n, MIN_ALIAS_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_ALIAS_BYTES,
            check_count("compute_encoders", enc_n, MIN_ENCODER_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_ENCODER_BYTES,
            check_count("draw_ops", draw_n, MIN_DRAW_OP_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_DRAW_OP_BYTES,
            check_count("ahead_batches", ahead_n, MIN_AHEAD_BATCH_BYTES, MAX_RECORDS_PER_SECTION, rem)? * MIN_AHEAD_BATCH_BYTES,
        ]
        .into_iter()
        .try_fold(0usize, |acc, n| acc.checked_add(n))
        .ok_or_else(|| "vmst aggregate section size overflow".to_owned())?;
        if min_total > rem {
            return Err(format!(
                "vmst sections require at least {min_total} bytes, only {rem} remaining"
            ));
        }

        let mut heaps = Vec::with_capacity(heaps_n);
        let mut total_heap_slots = 0u64;
        for _ in 0..heaps_n {
            let heap_id = r.get_u64()?;
            let slots = r.get_u32()?;
            let memory_base = r.get_u32()?;
            if slots > MAX_HEAP_SLOTS {
                return Err(format!(
                    "vmst heap slots {slots} exceeds per-heap limit {MAX_HEAP_SLOTS}"
                ));
            }
            total_heap_slots = total_heap_slots
                .checked_add(u64::from(slots))
                .ok_or_else(|| "vmst aggregate heap slots overflow".to_owned())?;
            if total_heap_slots > MAX_TOTAL_HEAP_SLOTS {
                return Err(format!(
                    "vmst aggregate heap slots {total_heap_slots} exceeds limit {MAX_TOTAL_HEAP_SLOTS}"
                ));
            }
            let init_n = check_count(
                "heap.initial_slots",
                r.get_u32()? as usize,
                MIN_SLOT_INIT_BYTES,
                MAX_RECORDS_PER_SECTION,
                r.remaining(),
            )?;
            let mut initial_slots = Vec::with_capacity(init_n);
            for _ in 0..init_n {
                let index = r.get_u32()?;
                let gpu_va = r.get_u64()?;
                let metadata = r.get_u64()?;
                let has_key = r.get_u8()? != 0;
                let k0 = r.get_u32()?;
                let k1 = r.get_u32()?;
                let title_va = r.get_u64()?;
                let bytes = r.get_u64()?;
                let table_va = r.get_u64()?;
                let table_meta = r.get_u32()?;
                let kind = SlotKind::try_from_u8(r.get_u8()?)?;
                let format = r.get_u32()?;
                let uav = r.get_u8()? != 0;
                initial_slots.push(TraceSlotInit {
                    index,
                    gpu_va,
                    metadata,
                    key: has_key.then_some([k0, k1]),
                    title_va,
                    bytes,
                    table_va,
                    table_meta,
                    kind,
                    format,
                    uav,
                });
            }
            heaps.push(TraceHeap { heap_id, slots, memory_base, initial_slots });
        }

        let mut pool_spans = Vec::with_capacity(spans_n);
        for _ in 0..spans_n {
            pool_spans.push(TracePoolSpan {
                title_start: r.get_u64()?,
                len: r.get_u64()?,
                section_gpu_base: r.get_u64()?,
                section_id: r.get_u32()?,
                is_direct_pin: r.get_u8()? != 0,
            });
        }

        let mut ordinary_batches = Vec::with_capacity(ord_n);
        for _ in 0..ord_n {
            let n = check_count(
                "ordinary_batch.slots",
                r.get_u32()? as usize,
                MIN_ORD_SLOT_BYTES,
                MAX_RECORDS_PER_SECTION,
                r.remaining(),
            )?;
            let mut slots = Vec::with_capacity(n);
            for _ in 0..n {
                slots.push(TraceOrdinarySlot {
                    heap_idx: r.get_u32()?,
                    slot_index: r.get_u32()?,
                    record_key: [r.get_u32()?, r.get_u32()?],
                    title_va: r.get_u64()?,
                    bytes: r.get_u64()?,
                    gpu_va: r.get_u64()?,
                    metadata: r.get_u64()?,
                    table_va: r.get_u64()?,
                    table_meta: r.get_u32()?,
                    kind: OrdinaryKind::try_from_u8(r.get_u8()?)?,
                    uav: r.get_u8()? != 0,
                    format: r.get_u32()?,
                    prepared_hit: r.get_u8()? != 0,
                });
            }
            ordinary_batches.push(TraceOrdinaryBatch { slots });
        }

        let mut pending = Vec::with_capacity(pend_n);
        for _ in 0..pend_n {
            pending.push(TracePendingSlot {
                heap_idx: r.get_u32()?,
                slot_index: r.get_u32()?,
                record_kind: r.get_u8()?,
                record_key: [r.get_u32()?, r.get_u32()?],
                title_va: r.get_u64()?,
                bytes: r.get_u64()?,
                gpu_va: r.get_u64()?,
                metadata: r.get_u64()?,
                is_pool: r.get_u8()? != 0,
                is_pinned: r.get_u8()? != 0,
                is_same: r.get_u8()? != 0,
            });
        }

        let mut evicted = Vec::with_capacity(evict_n);
        for _ in 0..evict_n {
            evicted.push(TraceEvictedSlot {
                heap_idx: r.get_u32()?,
                slot_index: r.get_u32()?,
                memory: r.get_u64()?,
                len: r.get_u64()?,
                parkable_hole: r.get_u8()? != 0,
                epoch_moved: r.get_u8()? != 0,
            });
        }

        let mut aliases = Vec::with_capacity(alias_n);
        for _ in 0..alias_n {
            aliases.push(TraceAliasSlot {
                heap_idx: r.get_u32()?,
                slot_index: r.get_u32()?,
                gpu_va: r.get_u64()?,
                metadata: r.get_u64()?,
                title_va: r.get_u64()?,
                bytes: r.get_u64()?,
            });
        }

        let mut compute_encoders = Vec::with_capacity(enc_n);
        for _ in 0..enc_n {
            let head_hash = r.take_fixed::<16>()?;
            let is_particle = r.get_u8()? != 0;
            let is_rt_resolve = r.get_u8()? != 0;
            let concurrent = r.get_u8()? != 0;
            let dn = check_count(
                "encoder.dispatches",
                r.get_u32()? as usize,
                MIN_DISPATCH_BYTES,
                MAX_RECORDS_PER_SECTION,
                r.remaining(),
            )?;
            let mut dispatches = Vec::with_capacity(dn);
            for _ in 0..dn {
                let shader_hash = r.take_fixed::<16>()?;
                let cmd_id = r.get_u64()?;
                let flags = r.get_u8()?;
                let pn = check_count(
                    "dispatch.probes",
                    r.get_u32()? as usize,
                    MIN_PROBE_BYTES,
                    MAX_RECORDS_PER_SECTION,
                    r.remaining(),
                )?;
                let mut probes = Vec::with_capacity(pn);
                for _ in 0..pn {
                    probes.push(TraceSlotProbe {
                        heap_idx: r.get_u32()?,
                        slot_index: r.get_u32()?,
                        access_kind: ProbeAccessKind::try_from_u8(r.get_u8()?)?,
                        origin: r.get_u8()?,
                        mip_start: r.get_u8()?,
                        mip_count: r.get_u8()?,
                        slice_start: r.get_u16()?,
                        slice_count: r.get_u16()?,
                    });
                }
                dispatches.push(TraceComputeDispatch { shader_hash, cmd_id, flags, probes });
            }
            compute_encoders.push(TraceComputeEncoder {
                head_hash,
                is_particle,
                is_rt_resolve,
                concurrent,
                dispatches,
            });
        }

        let mut draw_ops = Vec::with_capacity(draw_n);
        for _ in 0..draw_n {
            draw_ops.push(TraceDrawOp {
                op_kind: DrawOpKind::try_from_u8(r.get_u8()?)?,
                rtv_key: r.get_u64()?,
                dsv_key: r.get_u64()?,
                flags: r.get_u8()?,
                slot_count: r.get_u16()?,
                first_slot: r.get_u32()?,
            });
        }

        let mut ahead_batches = Vec::with_capacity(ahead_n);
        for _ in 0..ahead_n {
            let n = check_count(
                "ahead_batch.slots",
                r.get_u32()? as usize,
                MIN_AHEAD_SLOT_BYTES,
                MAX_RECORDS_PER_SECTION,
                r.remaining(),
            )?;
            let mut slots = Vec::with_capacity(n);
            for _ in 0..n {
                slots.push((r.get_u32()?, r.get_u32()?));
            }
            ahead_batches.push(TraceAheadBatch { slots });
        }

        if r.remaining() != 0 {
            return Err(format!("trailing {} bytes in vmst trace", r.remaining()));
        }

        Ok(Self {
            frame,
            seed,
            heaps,
            pool_spans,
            ordinary_batches,
            pending,
            evicted,
            aliases,
            compute_encoders,
            draw_ops,
            ahead_batches,
        })
    }

    /// Atomically write the trace via a sibling `.tmp` file + rename so an
    /// existing valid trace at `path` is never truncated on error or crash.
    pub fn write_to_path(&self, path: &Path) -> Result<usize, String> {
        write_encoded_to_path(&self.encode(), path)
    }

    pub fn read_from_path(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("stat trace {}: {e}", path.display()))?;
        if meta.len() > MAX_VMST_FILE_BYTES {
            return Err(format!(
                "vmst trace {} too large ({} bytes, limit {} bytes)",
                path.display(),
                meta.len(),
                MAX_VMST_FILE_BYTES
            ));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("reading trace {}: {e}", path.display()))?;
        Self::decode(&bytes)
    }
}

/// Atomically write encoded trace bytes via a sibling `.tmp` file + rename so
/// an existing valid trace at `path` is never truncated on error or crash.
pub fn write_encoded_to_path(bytes: &[u8], path: &Path) -> Result<usize, String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating trace parent dir {}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("metal-submit-trace.vmst");
    let tmp_name = format!(".{file_name}.{pid}.{seq}.tmp");
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    if let Err(e) = std::fs::write(&tmp_path, bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("writing temp trace {}: {e}", tmp_path.display()));
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        #[cfg(windows)]
        {
            // On Windows `rename` can fail if destination already exists;
            // replace only after the `.tmp` file is completely written.
            if path.exists() {
                let _ = std::fs::remove_file(path);
                if std::fs::rename(&tmp_path, path).is_ok() {
                    return Ok(bytes.len());
                }
            }
        }
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "renaming temp trace {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(bytes.len())
}

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take_fixed<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self.pos.checked_add(N).ok_or_else(|| "vmst offset overflow".to_owned())?;
        if end > self.buf.len() {
            return Err(format!("vmst unexpected EOF at byte {}", self.pos));
        }
        let mut arr = [0u8; N];
        arr.copy_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        Ok(arr)
    }

    fn get_u8(&mut self) -> Result<u8, String> {
        Ok(self.take_fixed::<1>()?[0])
    }

    fn get_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take_fixed::<2>()?))
    }

    fn get_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take_fixed::<4>()?))
    }

    fn get_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take_fixed::<8>()?))
    }
}

/// IEEE 802.3 CRC32 (polynomial 0xedb88320).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Convert a shader hash string into a fixed 16-byte ASCII prefix.
pub fn hash_bytes16(hash: &str) -> [u8; 16] {
    let mut out = [b'0'; 16];
    let src = hash.as_bytes();
    let n = src.len().min(16);
    out[..n].copy_from_slice(&src[..n]);
    out
}

// ---------------------------------------------------------------------------
// Cross-platform capture state machine (tested on Linux, driven live on Windows)
// ---------------------------------------------------------------------------
#[cfg(any(windows, test))]
#[derive(Debug)]
pub(crate) struct CaptureState {
    pub(crate) target_frame: u64,
    pub(crate) out_path: PathBuf,
    /// Presenter frame number of the present that closed this 3D frame
    /// (`0` when later submissions closed it first).
    pub(crate) present_frame: u64,
    pub(crate) started: bool,
    pub(crate) capped: bool,
    pub(crate) approx_bytes: usize,
    pub(crate) max_bytes: usize,
    pub(crate) total_heap_slots: u64,
    by_title_ptr: HashMap<usize, u32>,
    by_buffer_handle: HashMap<u64, u32>,
    touched_slots: HashMap<u32, HashMap<u32, SlotKind>>,
    current_kind: HashMap<u32, HashMap<u32, SlotKind>>,
    pub(crate) trace: SubmitTrace,
}

/// Resolve `(title_va, byte_len)` for a slot from `GuestSlots` or `PoolRanges`.
///
/// `GuestSlots::range()` already returns `(at, len)` whereas `PoolRanges::get()`
/// returns `(lo, hi)`.
#[cfg(any(windows, test))]
pub(super) fn slot_range_len(
    guest_slots: &super::metal_retire::GuestSlots,
    pool_ranges: &super::metal_pure_slots::PoolRanges,
    is_pool: bool,
    slot: u32,
) -> (u64, u64) {
    if is_pool {
        pool_ranges
            .get(slot)
            .map_or((0, 0), |(lo, hi)| (lo, hi.saturating_sub(lo)))
    } else {
        guest_slots.range(slot).unwrap_or((0, 0))
    }
}

/// Resolve `(memory, byte_len)` for an evicted/provisional slot, preferring
/// `GuestSlots::range()` (`(at, len)`) and falling back to `PoolRanges::get()`
/// (`(lo, hi)`).
#[cfg(any(windows, test))]
pub(super) fn evicted_slot_range_len(
    guest_slots: &super::metal_retire::GuestSlots,
    pool_ranges: &super::metal_pure_slots::PoolRanges,
    slot: u32,
) -> (u64, u64) {
    guest_slots
        .range(slot)
        .or_else(|| pool_ranges.get(slot).map(|(lo, hi)| (lo, hi.saturating_sub(lo))))
        .unwrap_or((0, 0))
}

#[cfg(any(windows, test))]
impl CaptureState {
    pub(crate) fn new(target_frame: u64, out_path: PathBuf, max_bytes: usize) -> Self {
        Self {
            target_frame,
            out_path,
            present_frame: 0,
            started: false,
            capped: false,
            approx_bytes: 0,
            max_bytes,
            total_heap_slots: 0,
            by_title_ptr: HashMap::new(),
            by_buffer_handle: HashMap::new(),
            touched_slots: HashMap::new(),
            current_kind: HashMap::new(),
            trace: SubmitTrace::empty(target_frame),
        }
    }

    /// Clear all in-progress capture data for the current candidate frame
    /// (called on every non-3D present, failed present, or pre-target 3D present).
    pub(crate) fn reset_frame(&mut self) {
        self.started = false;
        self.capped = false;
        self.approx_bytes = 0;
        self.total_heap_slots = 0;
        self.by_title_ptr.clear();
        self.by_buffer_handle.clear();
        self.touched_slots.clear();
        self.current_kind.clear();
        self.trace = SubmitTrace::empty(self.target_frame);
    }

    fn reserve_bytes(&mut self, bytes: usize) -> bool {
        if self.capped {
            return false;
        }
        match self.approx_bytes.checked_add(bytes) {
            Some(next) if next <= self.max_bytes => {
                self.approx_bytes = next;
                true
            }
            _ => {
                self.capped = true;
                false
            }
        }
    }

    /// Register a view heap with BOTH its `title_heap_ptr` and `metal_buffer_handle`
    /// so deferred writes (`title_heap_ptr`) and compute probes (`metal_buffer_handle`)
    /// always resolve to the exact same `heap_idx`.
    pub(crate) fn register_heap(
        &mut self,
        title_ptr: usize,
        buffer_handle: u64,
        slots: u32,
        memory_base: u32,
    ) -> Option<u32> {
        if title_ptr == 0 && buffer_handle == 0 {
            return None;
        }
        let clamped_slots = slots.clamp(1, MAX_HEAP_SLOTS);
        let clamped_base = memory_base.min(clamped_slots);
        let existing = (title_ptr != 0)
            .then(|| self.by_title_ptr.get(&title_ptr).copied())
            .flatten()
            .or_else(|| {
                (buffer_handle != 0)
                    .then(|| self.by_buffer_handle.get(&buffer_handle).copied())
                    .flatten()
            });
        if let Some(idx) = existing {
            if title_ptr != 0 {
                self.by_title_ptr.insert(title_ptr, idx);
            }
            if buffer_handle != 0 {
                self.by_buffer_handle.insert(buffer_handle, idx);
            }
            if let Some(h) = self.trace.heaps.get_mut(idx as usize) {
                if clamped_slots > h.slots {
                    let delta = u64::from(clamped_slots - h.slots);
                    let remaining = MAX_TOTAL_HEAP_SLOTS.saturating_sub(self.total_heap_slots);
                    let grow = delta.min(remaining) as u32;
                    if grow > 0 {
                        h.slots += grow;
                        self.total_heap_slots += u64::from(grow);
                    }
                }
                let capped_base = clamped_base.min(h.slots);
                if capped_base > h.memory_base {
                    h.memory_base = capped_base;
                }
            }
            return Some(idx);
        }
        if self.trace.heaps.len() >= MAX_HEAPS {
            return None;
        }
        let next_total = match self.total_heap_slots.checked_add(u64::from(clamped_slots)) {
            Some(next) if next <= MAX_TOTAL_HEAP_SLOTS => next,
            _ => return None,
        };
        if !self.reserve_bytes(MIN_HEAP_BYTES) {
            return None;
        }
        self.total_heap_slots = next_total;
        let idx = self.trace.heaps.len() as u32;
        let canonical_id = if title_ptr != 0 { title_ptr as u64 } else { buffer_handle };
        if title_ptr != 0 {
            self.by_title_ptr.insert(title_ptr, idx);
        }
        if buffer_handle != 0 {
            self.by_buffer_handle.insert(buffer_handle, idx);
        }
        self.trace.heaps.push(TraceHeap {
            heap_id: canonical_id,
            slots: clamped_slots,
            memory_base: clamped_base,
            initial_slots: Vec::new(),
        });
        Some(idx)
    }

    pub(crate) fn heap_idx_by_title(&self, title_ptr: usize) -> Option<u32> {
        (title_ptr != 0).then(|| self.by_title_ptr.get(&title_ptr).copied()).flatten()
    }

    pub(crate) fn heap_idx_by_buffer(&self, buffer_handle: u64) -> Option<u32> {
        (buffer_handle != 0)
            .then(|| self.by_buffer_handle.get(&buffer_handle).copied())
            .flatten()
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn update_slot_kind(&mut self, heap_idx: u32, slot_index: u32, kind: SlotKind) {
        self.current_kind.entry(heap_idx).or_default().insert(slot_index, kind);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn is_texture_slot(&self, heap_idx: u32, slot_index: u32) -> bool {
        self.current_kind
            .get(&heap_idx)
            .and_then(|s| s.get(&slot_index))
            .or_else(|| self.touched_slots.get(&heap_idx).and_then(|s| s.get(&slot_index)))
            .is_some_and(|&kind| kind == SlotKind::Texture)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn record_slot_init(&mut self, heap_idx: u32, init: TraceSlotInit) {
        if self.capped {
            return;
        }
        let already = self
            .touched_slots
            .get(&heap_idx)
            .is_some_and(|s| s.contains_key(&init.index));
        if already {
            return;
        }
        if !self.reserve_bytes(MIN_SLOT_INIT_BYTES) {
            return;
        }
        self.touched_slots.entry(heap_idx).or_default().insert(init.index, init.kind);
        self.current_kind.entry(heap_idx).or_default().entry(init.index).or_insert(init.kind);
        if let Some(h) = self.trace.heaps.get_mut(heap_idx as usize) {
            if init.index >= h.slots && init.index < MAX_HEAP_SLOTS {
                let wanted = init.index + 1;
                let delta = u64::from(wanted - h.slots);
                let remaining = MAX_TOTAL_HEAP_SLOTS.saturating_sub(self.total_heap_slots);
                let grow = delta.min(remaining) as u32;
                if grow > 0 {
                    h.slots += grow;
                    self.total_heap_slots += u64::from(grow);
                }
                h.memory_base = h.memory_base.max(h.slots);
            }
            h.initial_slots.push(init);
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn push_ordinary_batch(&mut self, slots: Vec<TraceOrdinarySlot>) {
        if slots.is_empty() || self.capped {
            return;
        }
        let bytes = MIN_ORD_BATCH_BYTES.saturating_add(slots.len().saturating_mul(MIN_ORD_SLOT_BYTES));
        if !self.reserve_bytes(bytes) {
            return;
        }
        self.trace.ordinary_batches.push(TraceOrdinaryBatch { slots });
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn push_pending(&mut self, slot: TracePendingSlot) {
        if !self.reserve_bytes(MIN_PENDING_BYTES) {
            return;
        }
        self.trace.pending.push(slot);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn push_evicted(&mut self, slot: TraceEvictedSlot) {
        if !self.reserve_bytes(MIN_EVICTED_BYTES) {
            return;
        }
        self.trace.evicted.push(slot);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn push_alias(&mut self, slot: TraceAliasSlot) {
        if !self.reserve_bytes(MIN_ALIAS_BYTES) {
            return;
        }
        self.trace.aliases.push(slot);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn push_compute_encoder(&mut self, enc: TraceComputeEncoder) {
        if enc.dispatches.is_empty() || self.capped {
            return;
        }
        let probe_count: usize = enc.dispatches.iter().map(|d| d.probes.len()).sum();
        let bytes = MIN_ENCODER_BYTES
            .saturating_add(enc.dispatches.len().saturating_mul(MIN_DISPATCH_BYTES))
            .saturating_add(probe_count.saturating_mul(MIN_PROBE_BYTES));
        if !self.reserve_bytes(bytes) {
            return;
        }
        self.trace.compute_encoders.push(enc);
    }

    pub(crate) fn push_draw_op(&mut self, op: TraceDrawOp) {
        if !self.reserve_bytes(MIN_DRAW_OP_BYTES) {
            return;
        }
        self.trace.draw_ops.push(op);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn push_ahead_batch(&mut self, slots: Vec<(u32, u32)>) {
        if slots.is_empty() || self.capped {
            return;
        }
        let bytes = MIN_AHEAD_BATCH_BYTES.saturating_add(slots.len().saturating_mul(MIN_AHEAD_SLOT_BYTES));
        if !self.reserve_bytes(bytes) {
            return;
        }
        self.trace.ahead_batches.push(TraceAheadBatch { slots });
    }

    /// Handle the end of any present.
    /// - `None`: non-3D present or failed present -> resets the candidate frame buffer.
    /// - `Some(f)` with `f < target_frame`: pre-target 3D present -> resets any stray buffer.
    /// - `Some(f)` with `f >= target_frame`: returns the completed capture (even if 0
    ///   submissions occurred on the target frame) and re-arms `slot` for the next
    ///   frame of a series, or leaves it `None` after the last one.
    pub(crate) fn on_present_end(
        slot: &mut Option<Self>,
        cfg: &TraceConfig,
        present_frame: u64,
        completed_frame_3d: Option<u64>,
    ) -> Option<Self> {
        let cap = slot.as_mut()?;
        match completed_frame_3d {
            None => {
                cap.reset_frame();
                None
            }
            Some(f) if f < cap.target_frame => {
                cap.reset_frame();
                None
            }
            Some(f) => {
                let mut done = slot.take()?;
                done.present_frame = present_frame;
                *slot = cfg.next_after(f).map(|n| Self::new(n, cfg.path_for(n), done.max_bytes));
                Some(done)
            }
        }
    }

    /// Submissions for 3D frame `frame_3d` arrived while `slot` still targets an
    /// earlier frame (its present never reported it): close that frame and, in a
    /// series, re-arm for `frame_3d` so its submissions are recorded.
    pub(crate) fn take_if_past_target(
        slot: &mut Option<Self>,
        cfg: &TraceConfig,
        frame_3d: u64,
    ) -> Option<Self> {
        if !slot.as_ref().is_some_and(|cap| frame_3d > cap.target_frame) {
            return None;
        }
        let done = slot.take()?;
        *slot = (cfg.series && frame_3d <= cfg.last)
            .then(|| Self::new(frame_3d, cfg.path_for(frame_3d), done.max_bytes));
        Some(done)
    }
}

// ---------------------------------------------------------------------------
// Live Windows `metal-submit` capturer (zero overhead when `active()` is false)
// ---------------------------------------------------------------------------
#[cfg(windows)]
mod live {
    use super::*;
    use crate::backend::metal::ComputeGrid;
    use crate::backend::metal_ccs_summary::{AtomicOp, BindingAccess, CommutativeMap};
    use crate::backend::metal_render::{MetalDrawCall, MetalOp};
    use crate::backend::metal_submit_plan::{PARTICLE_HEAD, RT_RESOLVE_BATCH_HEAD};

    static CAPTURE: OnceLock<Mutex<Option<CaptureState>>> = OnceLock::new();

    fn with_capture<R>(f: impl FnOnce(&mut Option<CaptureState>) -> R) -> R {
        let lock = CAPTURE.get_or_init(|| {
            let state = config().map(|cfg| {
                CaptureState::new(cfg.first, cfg.path_for(cfg.first), MAX_LIVE_CAPTURE_BYTES)
            });
            Mutex::new(state)
        });
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }

    fn flush_capture(cap: CaptureState) {
        let heaps = cap.trace.heaps.len();
        let ordinary = cap.trace.total_ordinary_slots();
        let pending = cap.trace.pending.len();
        let evicted = cap.trace.evicted.len();
        let aliases = cap.trace.aliases.len();
        let ahead = cap.trace.ahead_batches.len();
        let dispatches = cap.trace.total_dispatches();
        let draws = cap.trace.draw_ops.len();
        let encoded = cap.trace.encode();
        match write_encoded_to_path(&encoded, &cap.out_path) {
            Ok(bytes) => {
                if let Some(cfg) = config().filter(|c| c.series) {
                    record_in_manifest(cfg, &cap, &encoded);
                }
                tracing::info!(
                    "[vm-submit-trace] captured frame={} started={} capped={} bytes={} heaps={} ordinary={} pending={} evicted={} aliases={} ahead_batches={} dispatches={} draws={} path={}",
                    cap.target_frame,
                    cap.started,
                    cap.capped,
                    bytes,
                    heaps,
                    ordinary,
                    pending,
                    evicted,
                    aliases,
                    ahead,
                    dispatches,
                    draws,
                    cap.out_path.display()
                );
            }
            Err(err) => {
                tracing::warn!(
                    "[vm-submit-trace] failed to write frame={} path={}: {}",
                    cap.target_frame,
                    cap.out_path.display(),
                    err
                );
            }
        }
    }

    /// Adds the frame to `<dir>/manifest.txt` and rewrites it. Flush threads of
    /// a series may finish out of order; the lock keeps one writer at a time.
    fn record_in_manifest(cfg: &TraceConfig, cap: &CaptureState, encoded: &[u8]) {
        use super::super::metal_submit_trace_series::{BuildId, FrameEntry, Manifest, victory_env};
        static MANIFEST: Mutex<Option<Manifest>> = Mutex::new(None);
        let mut guard = MANIFEST.lock().unwrap_or_else(|e| e.into_inner());
        let manifest = guard
            .get_or_insert_with(|| Manifest::new(cfg.first, cfg.last, BuildId::current(), victory_env()));
        manifest.upsert(FrameEntry::new(
            cap.target_frame,
            cap.present_frame,
            encoded,
            cap.started,
            cap.capped,
        ));
        if let Err(err) = manifest.write(&cfg.out) {
            tracing::warn!("[vm-submit-trace] failed to write manifest: {err}");
        }
    }

    fn dispatch_flush(cap: CaptureState) {
        // Never block rendering or hold capture/presenter locks during encode + disk I/O.
        if let Err(err) = std::thread::Builder::new()
            .name("vm-submit-trace".to_owned())
            .spawn(move || flush_capture(cap))
        {
            tracing::warn!("[vm-submit-trace] flush thread spawn failed: {err}");
        }
    }

    fn config() -> Option<&'static TraceConfig> {
        CONFIG.get().and_then(Option::as_ref)
    }

    /// Closes a frame whose present never reported it; disarms after the last.
    fn take_if_past_target(slot: &mut Option<CaptureState>, frame_3d: u64) -> Option<CaptureState> {
        let done = config().and_then(|cfg| CaptureState::take_if_past_target(slot, cfg, frame_3d));
        if slot.is_none() {
            STATE.store(STATE_OFF, Ordering::Relaxed);
        }
        done
    }

    /// Record real `(title_heap_ptr, metal_buffer_handle, slots, memory_base)` mappings
    /// from `MetalHeaps` at a submission boundary.
    pub(crate) fn on_boundary_heaps(frame_3d: u64, heaps: &[(usize, u64, u32, u32)]) {
        let finished = with_capture(|slot| {
            let done = take_if_past_target(slot, frame_3d);
            let Some(cap) = slot.as_mut() else {
                STATE.store(STATE_OFF, Ordering::Relaxed);
                return done;
            };
            if frame_3d != cap.target_frame {
                return done;
            }
            cap.started = true;
            for &(title_ptr, buffer_handle, slots, memory_base) in heaps {
                let _ = cap.register_heap(title_ptr, buffer_handle, slots, memory_base);
            }
            done
        });
        if let Some(cap) = finished {
            dispatch_flush(cap);
        }
    }

    /// Record real initial slot facts read directly from `MetalHeap` (zero invented addresses).
    pub(crate) fn on_boundary_slot_inits(frame_3d: u64, inits: Vec<(usize, TraceSlotInit)>) {
        if inits.is_empty() {
            return;
        }
        with_capture(|slot| {
            let Some(cap) = slot.as_mut() else { return };
            if frame_3d != cap.target_frame {
                return;
            }
            cap.started = true;
            for (title_ptr, init) in inits {
                if let Some(heap_idx) = cap.heap_idx_by_title(title_ptr) {
                    cap.record_slot_init(heap_idx, init);
                }
            }
        });
    }

    /// Record a real `deferred_ordinary` batch captured at `boundary_slots`.
    pub(crate) fn on_boundary_ordinary(
        frame_3d: u64,
        raw: Vec<(usize, TraceOrdinarySlot, SlotKind)>,
    ) {
        if raw.is_empty() {
            return;
        }
        with_capture(|slot| {
            let Some(cap) = slot.as_mut() else { return };
            if frame_3d != cap.target_frame {
                return;
            }
            cap.started = true;
            let mut batch = Vec::with_capacity(raw.len());
            for (title_ptr, mut entry, after_kind) in raw {
                if let Some(heap_idx) = cap.heap_idx_by_title(title_ptr) {
                    entry.heap_idx = heap_idx;
                    cap.update_slot_kind(heap_idx, entry.slot_index, after_kind);
                    batch.push(entry);
                }
            }
            cap.push_ordinary_batch(batch);
        });
    }

    /// Record real `hs_pending` slots observed during `boundary_slots`.
    pub(crate) fn on_boundary_pending(
        frame_3d: u64,
        raw: Vec<(usize, TracePendingSlot, SlotKind)>,
    ) {
        if raw.is_empty() {
            return;
        }
        with_capture(|slot| {
            let Some(cap) = slot.as_mut() else { return };
            if frame_3d != cap.target_frame {
                return;
            }
            cap.started = true;
            for (title_ptr, mut p, after_kind) in raw {
                if let Some(heap_idx) = cap.heap_idx_by_title(title_ptr) {
                    p.heap_idx = heap_idx;
                    cap.update_slot_kind(heap_idx, p.slot_index, after_kind);
                    cap.push_pending(p);
                }
            }
        });
    }

    /// Record real `hs_evicted` slots observed during `boundary_slots`.
    pub(crate) fn on_boundary_evicted(
        frame_3d: u64,
        raw: Vec<(usize, TraceEvictedSlot)>,
    ) {
        if raw.is_empty() {
            return;
        }
        with_capture(|slot| {
            let Some(cap) = slot.as_mut() else { return };
            if frame_3d != cap.target_frame {
                return;
            }
            cap.started = true;
            for (title_ptr, mut e) in raw {
                if let Some(heap_idx) = cap.heap_idx_by_title(title_ptr) {
                    e.heap_idx = heap_idx;
                    cap.push_evicted(e);
                }
            }
        });
    }

    /// Record real `hs_aliases` slots observed during `boundary_slots`.
    pub(crate) fn on_boundary_aliases(
        frame_3d: u64,
        raw: Vec<(usize, TraceAliasSlot, SlotKind)>,
    ) {
        if raw.is_empty() {
            return;
        }
        with_capture(|slot| {
            let Some(cap) = slot.as_mut() else { return };
            if frame_3d != cap.target_frame {
                return;
            }
            cap.started = true;
            for (title_ptr, mut a, after_kind) in raw {
                if let Some(heap_idx) = cap.heap_idx_by_title(title_ptr) {
                    a.heap_idx = heap_idx;
                    cap.update_slot_kind(heap_idx, a.slot_index, after_kind);
                    cap.push_alias(a);
                }
            }
        });
    }

    /// Record a real `refresh_ahead` slot batch `(title_heap_ptr, slot_index)`.
    pub(crate) fn on_refresh_ahead(frame_3d: u64, raw: &[(usize, u32)]) {
        if raw.is_empty() {
            return;
        }
        with_capture(|slot| {
            let Some(cap) = slot.as_mut() else { return };
            if frame_3d != cap.target_frame {
                return;
            }
            cap.started = true;
            let mut mapped = Vec::with_capacity(raw.len());
            for &(title_ptr, slot_index) in raw {
                if let Some(heap_idx) = cap.heap_idx_by_title(title_ptr) {
                    mapped.push((heap_idx, slot_index));
                }
            }
            cap.push_ahead_batch(mapped);
        });
    }

    fn probe_kind_from_binding(access: &BindingAccess, is_texture: bool) -> ProbeAccessKind {
        match access {
            BindingAccess::Read => {
                if is_texture { ProbeAccessKind::TextureRead } else { ProbeAccessKind::Read }
            }
            BindingAccess::Write => {
                if is_texture { ProbeAccessKind::TextureWrite } else { ProbeAccessKind::Write }
            }
            BindingAccess::Atomic(map) => match &**map {
                CommutativeMap::Uniform(AtomicOp::UMin | AtomicOp::SMin) => ProbeAccessKind::AtomicMin,
                _ => ProbeAccessKind::AtomicAdd,
            },
        }
    }

    /// Record compute dispatches (with real `SlotAccess` probe kinds and real
    /// `ComputeGrid::Indirect` flags) and draw ops (with real `MeshDraw` and
    /// render-target texture handles).
    pub(crate) fn on_submit(frame_3d: u64, ops: &[&MetalOp]) {
        let finished = with_capture(|slot| {
            let done = take_if_past_target(slot, frame_3d);
            let Some(cap) = slot.as_mut() else {
                STATE.store(STATE_OFF, Ordering::Relaxed);
                return done;
            };
            if frame_3d != cap.target_frame {
                return done;
            }
            cap.started = true;

            let mut cur_enc: Option<TraceComputeEncoder> = None;

            for &op in ops {
                match op {
                    MetalOp::Compute(cmd) => {
                        let buffer_handle = cmd.heap.as_deref().map_or(0, |b| b.handle());
                        let title_ptr = cmd.slot_access.as_deref().map_or(0, |sa| sa.heap);
                        let heap_idx = if buffer_handle == 0 && title_ptr == 0 {
                            0
                        } else {
                            cap.heap_idx_by_buffer(buffer_handle)
                                .or_else(|| cap.heap_idx_by_title(title_ptr))
                                .or_else(|| cap.register_heap(title_ptr, buffer_handle, 1024, 1024))
                                .unwrap_or(0)
                        };

                        let hash = hash_bytes16(&cmd.shader.hash);
                        let enc = cur_enc.get_or_insert_with(|| TraceComputeEncoder {
                            head_hash: hash,
                            is_particle: cmd.shader.hash.starts_with(PARTICLE_HEAD),
                            is_rt_resolve: cmd.shader.hash.starts_with(RT_RESOLVE_BATCH_HEAD),
                            concurrent: true,
                            dispatches: Vec::new(),
                        });
                        let mut flags = 0u8;
                        if matches!(cmd.grid, ComputeGrid::Indirect(_)) {
                            flags |= DISPATCH_FLAG_INDIRECT;
                        }
                        if cmd.resolve_slots.is_some() {
                            flags |= DISPATCH_FLAG_RT_RESOLVE;
                        }
                        let slot_list = cmd.heap_slots.as_deref().or(cmd.binding_slots.as_deref());
                        if slot_list.is_none() || cmd.slot_access.is_none() {
                            flags |= DISPATCH_FLAG_UNKNOWN;
                        }

                        // Build a lookup of texture slots from already-recorded real initial_slots.
                        let mut probes = Vec::new();
                        if let Some(slots) = slot_list {
                            let mut slot_counts: HashMap<u32, usize> = HashMap::new();
                            if cmd.heap_slots.is_some() {
                                for &s in slots {
                                    *slot_counts.entry(s).or_insert(0) += 1;
                                }
                            }
                            for &slot_index in slots {
                                let is_texture = cap.is_texture_slot(heap_idx, slot_index);
                                let access_kind = if let Some(sa) = cmd.slot_access.as_deref() {
                                    let reached = cmd
                                        .heap_slots
                                        .as_ref()
                                        .and_then(|_| slot_counts.get(&slot_index).copied());
                                    let bacc = sa.of_in(slot_index, reached, false);
                                    probe_kind_from_binding(&bacc, is_texture)
                                } else if is_texture {
                                    ProbeAccessKind::TextureRead
                                } else {
                                    ProbeAccessKind::Read
                                };
                                probes.push(TraceSlotProbe {
                                    heap_idx,
                                    slot_index,
                                    access_kind,
                                    origin: 0,
                                    mip_start: 0,
                                    mip_count: 1,
                                    slice_start: 0,
                                    slice_count: 1,
                                });
                            }
                        }
                        enc.dispatches.push(TraceComputeDispatch {
                            shader_hash: hash,
                            cmd_id: std::ptr::from_ref(cmd.as_ref()) as u64,
                            flags,
                            probes,
                        });
                    }
                    MetalOp::Draw(cmd) => {
                        if let Some(enc) = cur_enc.take() {
                            cap.push_compute_encoder(enc);
                        }
                        let mut flags = 0u8;
                        if cmd.depth.is_some() {
                            flags |= DRAW_FLAG_READS_DEPTH;
                            if cmd.dsv_read_only.depth {
                                flags |= DRAW_FLAG_READONLY_DEPTH;
                            } else {
                                flags |= DRAW_FLAG_WRITES_DEPTH;
                            }
                        }
                        if matches!(
                            cmd.call,
                            MetalDrawCall::DrawIndirect { .. }
                                | MetalDrawCall::DrawIndexedIndirect { .. }
                                | MetalDrawCall::DrawExpandedIndirect { .. }
                                | MetalDrawCall::DrawMeshIndirect { .. }
                        ) {
                            flags |= DRAW_FLAG_INDIRECT;
                        }
                        let op_kind = if matches!(
                            cmd.call,
                            MetalDrawCall::DrawMesh { .. } | MetalDrawCall::DrawMeshIndirect { .. }
                        ) {
                            DrawOpKind::MeshDraw
                        } else {
                            DrawOpKind::Draw
                        };
                        let rtv_key = cmd
                            .targets
                            .iter()
                            .flatten()
                            .fold(0u64, |acc, t| acc.rotate_left(7) ^ t.texture.texture.handle());
                        let dsv_key = cmd
                            .depth
                            .as_ref()
                            .map_or(0, |d| d.texture.texture.handle());
                        cap.push_draw_op(TraceDrawOp {
                            op_kind,
                            rtv_key,
                            dsv_key,
                            flags,
                            slot_count: cmd
                                .heap_slots
                                .as_ref()
                                .map_or(0, |v| v.len().min(u16::MAX as usize) as u16),
                            first_slot: cmd
                                .heap_slots
                                .as_ref()
                                .and_then(|v| v.first().copied())
                                .unwrap_or(0),
                        });
                    }
                    MetalOp::UavBarrier(_) => {
                        cap.push_draw_op(TraceDrawOp {
                            op_kind: DrawOpKind::UavBarrier,
                            rtv_key: 0,
                            dsv_key: 0,
                            flags: 0,
                            slot_count: 0,
                            first_slot: 0,
                        });
                    }
                    MetalOp::ClearRtv { target, .. } => {
                        if let Some(enc) = cur_enc.take() {
                            cap.push_compute_encoder(enc);
                        }
                        cap.push_draw_op(TraceDrawOp {
                            op_kind: DrawOpKind::ClearRtv,
                            rtv_key: target.texture.texture.handle(),
                            dsv_key: 0,
                            flags: 0,
                            slot_count: 0,
                            first_slot: 0,
                        });
                    }
                    MetalOp::ClearDsv { target, .. } => {
                        if let Some(enc) = cur_enc.take() {
                            cap.push_compute_encoder(enc);
                        }
                        cap.push_draw_op(TraceDrawOp {
                            op_kind: DrawOpKind::ClearDsv,
                            rtv_key: 0,
                            dsv_key: target.texture.texture.handle(),
                            flags: DRAW_FLAG_WRITES_DEPTH,
                            slot_count: 0,
                            first_slot: 0,
                        });
                    }
                    _ => {}
                }
            }
            if let Some(enc) = cur_enc.take() {
                cap.push_compute_encoder(enc);
            }
            done
        });
        if let Some(cap) = finished {
            dispatch_flush(cap);
        }
    }

    /// Called at the end of EVERY present (after `presenter` lock is released):
    /// - `Some(frames_3d)` for a successful qualifying 3D present
    /// - `None` for any non-3D present or failed present (resets in-progress buffer)
    pub(crate) fn on_present_end(present_frame: u64, completed_frame_3d: Option<u64>) {
        let finished = with_capture(|slot| {
            let done = config().and_then(|cfg| {
                CaptureState::on_present_end(slot, cfg, present_frame, completed_frame_3d)
            });
            if slot.is_none() {
                STATE.store(STATE_OFF, Ordering::Relaxed);
            }
            done
        });
        // Mutex is now dropped: encode & atomically publish off-thread!
        if let Some(cap) = finished {
            dispatch_flush(cap);
        }
    }
}

#[cfg(windows)]
pub(crate) use live::{
    on_boundary_aliases, on_boundary_evicted, on_boundary_heaps, on_boundary_ordinary,
    on_boundary_pending, on_boundary_slot_inits, on_present_end, on_refresh_ahead, on_submit,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn one(frame: u64) -> TraceConfig {
        TraceConfig { first: frame, last: frame, series: false, out: PathBuf::from("unused.vmst") }
    }

    fn series(first: u64, last: u64) -> TraceConfig {
        TraceConfig { first, last, series: true, out: PathBuf::from("/series") }
    }

    fn draw(key: u64) -> TraceDrawOp {
        TraceDrawOp { op_kind: DrawOpKind::Draw, rtv_key: key, dsv_key: 0, flags: 0, slot_count: 0, first_slot: 0 }
    }

    #[test]
    fn series_rearms_per_frame_and_disarms_after_the_last() {
        let cfg = series(3, 5);
        let mut slot = Some(CaptureState::new(3, cfg.path_for(3), MAX_LIVE_CAPTURE_BYTES));
        // 2D presents and a pre-target 3D present keep the series armed on 3.
        assert!(CaptureState::on_present_end(&mut slot, &cfg, 10, None).is_none());
        assert!(CaptureState::on_present_end(&mut slot, &cfg, 11, Some(2)).is_none());
        let mut got = Vec::new();
        for (present, f) in [(12u64, 3u64), (13, 4), (14, 5)] {
            let cap = slot.as_mut().expect("armed");
            assert_eq!(cap.target_frame, f);
            cap.started = true;
            cap.push_draw_op(draw(f));
            let done = CaptureState::on_present_end(&mut slot, &cfg, present, Some(f)).unwrap();
            got.push((done.target_frame, done.present_frame, done.out_path.clone(), done.trace.draw_ops.len()));
        }
        assert!(slot.is_none(), "series must disarm after its last frame");
        assert_eq!(
            got,
            vec![
                (3, 12, PathBuf::from("/series/frame-000003.vmst"), 1),
                (4, 13, PathBuf::from("/series/frame-000004.vmst"), 1),
                (5, 14, PathBuf::from("/series/frame-000005.vmst"), 1),
            ]
        );
    }

    #[test]
    fn series_late_submissions_close_the_frame_and_rearm_on_theirs() {
        let cfg = series(3, 4);
        let mut slot = Some(CaptureState::new(3, cfg.path_for(3), MAX_LIVE_CAPTURE_BYTES));
        slot.as_mut().unwrap().push_draw_op(draw(3));
        assert!(CaptureState::take_if_past_target(&mut slot, &cfg, 3).is_none());
        let done = CaptureState::take_if_past_target(&mut slot, &cfg, 4).expect("frame 3 closes");
        assert_eq!((done.target_frame, done.present_frame, done.trace.draw_ops.len()), (3, 0, 1));
        assert_eq!(slot.as_ref().map(|c| c.target_frame), Some(4));
        // Past the last frame: closes 4 and disarms.
        assert!(CaptureState::take_if_past_target(&mut slot, &cfg, 6).is_some());
        assert!(slot.is_none());
        // One-frame capture never re-arms.
        let mut single = Some(CaptureState::new(3, PathBuf::from("a.vmst"), 64));
        assert!(CaptureState::take_if_past_target(&mut single, &one(3), 4).is_some());
        assert!(single.is_none());
    }

    fn build_valid_crc_packet(body: &[u8]) -> Vec<u8> {
        let mut out = body.to_vec();
        put_u32(&mut out, crc32(body));
        out
    }

    #[test]
    fn parse_config_handles_off_ranges_and_paths() {
        let abs = std::env::temp_dir().join("vmst-out");
        let abs_s = abs.to_str().unwrap();
        assert_eq!(parse_config(None, None), Ok(None));
        assert_eq!(parse_config(Some("0"), None), Ok(None));
        assert_eq!(parse_config(Some(""), Some("a.bin")), Ok(None));
        assert!(parse_config(Some("abc"), Some(abs_s)).unwrap_err().contains("FRAME"));
        let cfg = parse_config(Some(" 300 "), Some(abs_s)).unwrap().unwrap();
        assert_eq!((cfg.first, cfg.last, cfg.series), (300, 300, false));
        assert_eq!(cfg.path_for(300), abs);
        let cfg3 = parse_config(Some("300..359"), Some(abs_s)).unwrap().unwrap();
        assert_eq!((cfg3.first, cfg3.last, cfg3.series), (300, 359, true));
        assert_eq!(cfg3.path_for(301), abs.join("frame-000301.vmst"));
        assert!(parse_config(Some("1..61"), Some(abs_s)).unwrap_err().contains("limit is 60"));
    }

    #[test]
    fn parse_config_refuses_missing_relative_and_in_repo_paths() {
        let missing = parse_config(Some("300"), None).unwrap_err();
        assert!(missing.contains("VICTORY_METAL_SUBMIT_TRACE_OUT is required"), "{missing}");
        let relative = parse_config(Some("300..301"), Some("traces/sxrt")).unwrap_err();
        assert!(relative.contains("absolute path") && relative.contains("traces/sxrt"), "{relative}");
        let in_repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("vmst-series");
        let err = parse_config(Some("300..301"), Some(in_repo.to_str().unwrap())).unwrap_err();
        assert!(err.contains("VICTORY_METAL_SUBMIT_TRACE_OUT") && err.contains("refusing"), "{err}");
        // A path that only reaches the checkout through `..` is refused too.
        let sneaky = in_repo.join("..").join("crates").join("..").join("frame.vmst");
        assert!(parse_config(Some("300"), Some(sneaky.to_str().unwrap())).unwrap_err().contains("refusing"));
    }

    #[test]
    fn crc32_matches_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn encode_decode_roundtrip_and_corruption_rejected() {
        let trace = SubmitTrace {
            frame: 300,
            seed: 0xdead_beef,
            heaps: vec![TraceHeap {
                heap_id: 1,
                slots: 1024,
                memory_base: 1024,
                initial_slots: vec![TraceSlotInit {
                    index: 7,
                    gpu_va: 0x4000_7000,
                    metadata: 256,
                    key: Some([7, 1]),
                    title_va: 0x1_0000_7000,
                    bytes: 256,
                    table_va: 0x1_0000_7000,
                    table_meta: 256,
                    kind: SlotKind::PoolBuffer,
                    format: 0,
                    uav: false,
                }],
            }],
            pool_spans: vec![TracePoolSpan {
                title_start: 0x1_0000_0000,
                len: 1 << 20,
                section_gpu_base: 0x4000_0000,
                section_id: 1,
                is_direct_pin: false,
            }],
            ordinary_batches: vec![TraceOrdinaryBatch {
                slots: vec![TraceOrdinarySlot {
                    heap_idx: 0,
                    slot_index: 7,
                    record_key: [7, 1],
                    title_va: 0x1_0000_7000,
                    bytes: 256,
                    gpu_va: 0x4000_7000,
                    metadata: 256,
                    table_va: 0x1_0000_7000,
                    table_meta: 256,
                    kind: OrdinaryKind::PoolHit,
                    uav: false,
                    format: 0,
                    prepared_hit: true,
                }],
            }],
            pending: vec![TracePendingSlot {
                heap_idx: 0,
                slot_index: 9,
                record_kind: 1,
                record_key: [9, 1],
                title_va: 0x1_0000_9000,
                bytes: 512,
                gpu_va: 0x4000_9000,
                metadata: 512,
                is_pool: true,
                is_pinned: false,
                is_same: false,
            }],
            evicted: vec![TraceEvictedSlot {
                heap_idx: 0,
                slot_index: 12,
                memory: 0x2_0000_0000,
                len: 4096,
                parkable_hole: true,
                epoch_moved: false,
            }],
            aliases: vec![TraceAliasSlot {
                heap_idx: 0,
                slot_index: 15,
                gpu_va: 0x4000_f000,
                metadata: 1024,
                title_va: 0x1_0000_f000,
                bytes: 1024,
            }],
            compute_encoders: vec![TraceComputeEncoder {
                head_hash: hash_bytes16("4e7bba07ffbe5625"),
                is_particle: true,
                is_rt_resolve: false,
                concurrent: true,
                dispatches: vec![TraceComputeDispatch {
                    shader_hash: hash_bytes16("4e7bba07ffbe5625"),
                    cmd_id: 99,
                    flags: DISPATCH_FLAG_INDIRECT,
                    probes: vec![TraceSlotProbe {
                        heap_idx: 0,
                        slot_index: 7,
                        access_kind: ProbeAccessKind::AtomicAdd,
                        origin: 0,
                        mip_start: 0,
                        mip_count: 1,
                        slice_start: 0,
                        slice_count: 1,
                    }],
                }],
            }],
            draw_ops: vec![TraceDrawOp {
                op_kind: DrawOpKind::MeshDraw,
                rtv_key: 1,
                dsv_key: 2,
                flags: DRAW_FLAG_READS_DEPTH | DRAW_FLAG_WRITES_DEPTH,
                slot_count: 12,
                first_slot: 7,
            }],
            ahead_batches: vec![TraceAheadBatch { slots: vec![(0, 7), (0, 9)] }],
        };
        let mut encoded = trace.encode();
        let decoded = SubmitTrace::decode(&encoded).unwrap();
        assert_eq!(decoded, trace);

        // Corrupt a byte -> CRC32 must catch it.
        encoded[12] ^= 0x55;
        assert!(SubmitTrace::decode(&encoded).is_err());

        // Truncate -> must fail cleanly.
        assert!(SubmitTrace::decode(&encoded[..10]).is_err());
    }

    #[test]
    fn malformed_vmst_huge_counts_and_truncated_buffers_fail_without_oom() {
        // 1. Huge top-level section counts (u32::MAX) with valid CRC -> clean Err, no OOM.
        let mut body = Vec::new();
        body.extend_from_slice(&MAGIC);
        put_u32(&mut body, VERSION);
        put_u32(&mut body, 0);
        put_u64(&mut body, 1);
        put_u64(&mut body, 0);
        put_u32(&mut body, u32::MAX); // heaps_n
        for _ in 0..8 {
            put_u32(&mut body, 0);
        }
        let pkt = build_valid_crc_packet(&body);
        assert!(SubmitTrace::decode(&pkt).is_err());

        // 2. Huge nested `initial_slots` count (1_000_000) in a tiny buffer -> clean Err.
        let mut body2 = Vec::new();
        body2.extend_from_slice(&MAGIC);
        put_u32(&mut body2, VERSION);
        put_u32(&mut body2, 0);
        put_u64(&mut body2, 1);
        put_u64(&mut body2, 0);
        put_u32(&mut body2, 1); // 1 heap
        for _ in 0..8 {
            put_u32(&mut body2, 0);
        }
        put_u64(&mut body2, 0x1000); // heap_id
        put_u32(&mut body2, 1024); // slots
        put_u32(&mut body2, 1024); // memory_base
        put_u32(&mut body2, 1_000_000); // initial_slots count > remaining bytes
        let pkt2 = build_valid_crc_packet(&body2);
        assert!(SubmitTrace::decode(&pkt2).is_err());

        // 3. Declared heap slots exceeding MAX_HEAP_SLOTS -> clean Err.
        let mut body3 = Vec::new();
        body3.extend_from_slice(&MAGIC);
        put_u32(&mut body3, VERSION);
        put_u32(&mut body3, 0);
        put_u64(&mut body3, 1);
        put_u64(&mut body3, 0);
        put_u32(&mut body3, 1); // 1 heap
        for _ in 0..8 {
            put_u32(&mut body3, 0);
        }
        put_u64(&mut body3, 0x1000);
        put_u32(&mut body3, MAX_HEAP_SLOTS + 1);
        put_u32(&mut body3, 0);
        put_u32(&mut body3, 0);
        let pkt3 = build_valid_crc_packet(&body3);
        let err3 = SubmitTrace::decode(&pkt3).unwrap_err();
        assert!(err3.contains("per-heap limit"), "unexpected err: {err3}");

        // 4. Huge nested `dispatch.probes` count -> clean Err.
        let mut body4 = Vec::new();
        body4.extend_from_slice(&MAGIC);
        put_u32(&mut body4, VERSION);
        put_u32(&mut body4, 0);
        put_u64(&mut body4, 1);
        put_u64(&mut body4, 0);
        put_u32(&mut body4, 0); // heaps
        put_u32(&mut body4, 0); // spans
        put_u32(&mut body4, 0); // ord
        put_u32(&mut body4, 0); // pend
        put_u32(&mut body4, 0); // evict
        put_u32(&mut body4, 0); // alias
        put_u32(&mut body4, 1); // 1 compute encoder
        put_u32(&mut body4, 0); // draws
        put_u32(&mut body4, 0); // ahead
        body4.extend_from_slice(&[b'a'; 16]); // head_hash
        body4.push(0); // is_particle
        body4.push(0); // is_rt_resolve
        body4.push(1); // concurrent
        put_u32(&mut body4, 1); // 1 dispatch
        body4.extend_from_slice(&[b'a'; 16]); // shader_hash
        put_u64(&mut body4, 1); // cmd_id
        body4.push(0); // flags
        put_u32(&mut body4, 500_000); // probes count > remaining bytes
        let pkt4 = build_valid_crc_packet(&body4);
        assert!(SubmitTrace::decode(&pkt4).is_err());

        // 5. Invalid enum discriminant -> clean Err.
        let mut body5 = Vec::new();
        body5.extend_from_slice(&MAGIC);
        put_u32(&mut body5, VERSION);
        put_u32(&mut body5, 0);
        put_u64(&mut body5, 1);
        put_u64(&mut body5, 0);
        for _ in 0..7 {
            put_u32(&mut body5, 0);
        }
        put_u32(&mut body5, 1); // 1 draw_op
        put_u32(&mut body5, 0); // ahead
        body5.push(99); // invalid DrawOpKind
        put_u64(&mut body5, 0);
        put_u64(&mut body5, 0);
        body5.push(0);
        put_u16(&mut body5, 0);
        put_u32(&mut body5, 0);
        let pkt5 = build_valid_crc_packet(&body5);
        assert!(SubmitTrace::decode(&pkt5).is_err());
    }

    #[test]
    fn non_3d_present_resets_capture_before_target_3d_frame() {
        let mut slot = Some(CaptureState::new(
            1,
            PathBuf::from("unused.vmst"),
            MAX_LIVE_CAPTURE_BYTES,
        ));
        // Simulate 2D loading frame submissions before 3D#1.
        {
            let cap = slot.as_mut().unwrap();
            cap.started = true;
            cap.push_draw_op(TraceDrawOp {
                op_kind: DrawOpKind::Draw,
                rtv_key: 0xaa,
                dsv_key: 0,
                flags: 0,
                slot_count: 1,
                first_slot: 0,
            });
            assert_eq!(cap.trace.draw_ops.len(), 1);
        }
        // Non-3D present (`None`) must reset the candidate buffer and keep capture armed.
        assert!(CaptureState::on_present_end(&mut slot, &one(1), 0, None).is_none());
        assert!(slot.is_some());
        assert!(slot.as_ref().unwrap().trace.draw_ops.is_empty());
        assert!(!slot.as_ref().unwrap().started);

        // Now real 3D#1 submits one draw and presents as 3D#1.
        {
            let cap = slot.as_mut().unwrap();
            cap.started = true;
            cap.push_draw_op(TraceDrawOp {
                op_kind: DrawOpKind::MeshDraw,
                rtv_key: 0xbb,
                dsv_key: 0xcc,
                flags: DRAW_FLAG_READS_DEPTH,
                slot_count: 4,
                first_slot: 10,
            });
        }
        let done = CaptureState::on_present_end(&mut slot, &one(1), 9, Some(1)).expect("target 3D#1 should finish");
        assert!(slot.is_none(), "capture must disarm after finishing");
        assert_eq!(done.trace.draw_ops.len(), 1);
        assert_eq!(done.trace.draw_ops[0].rtv_key, 0xbb);
    }

    #[test]
    fn empty_target_frame_disarms_cleanly() {
        let mut slot = Some(CaptureState::new(
            5,
            PathBuf::from("unused.vmst"),
            MAX_LIVE_CAPTURE_BYTES,
        ));
        // Target 3D#5 completes with 0 submissions (`started == false`).
        let done = CaptureState::on_present_end(&mut slot, &one(5), 9, Some(5))
            .expect("empty target frame must still finish and disarm");
        assert!(slot.is_none());
        assert!(!done.started);
        assert!(done.trace.draw_ops.is_empty());
        assert!(done.trace.ordinary_batches.is_empty());
    }

    #[test]
    fn heap_title_ptr_and_buffer_handle_resolve_to_same_heap_idx() {
        let mut cap = CaptureState::new(1, PathBuf::from("unused.vmst"), MAX_LIVE_CAPTURE_BYTES);
        let title_ptr: usize = 0x7ff0_1234_0000;
        let buffer_handle: u64 = 0xdead_beef_cafe_0001;
        let idx_a = cap.register_heap(title_ptr, buffer_handle, 65_536, 65_536).unwrap();
        let idx_b = cap.heap_idx_by_title(title_ptr).unwrap();
        let idx_c = cap.heap_idx_by_buffer(buffer_handle).unwrap();
        assert_eq!(idx_a, idx_b);
        assert_eq!(idx_a, idx_c);
        assert_eq!(cap.trace.heaps.len(), 1);
    }

    #[test]
    fn live_capture_enforces_hard_byte_cap() {
        // Tiny 256-byte cap: stops recording cleanly instead of growing unbounded.
        let mut cap = CaptureState::new(1, PathBuf::from("unused.vmst"), 256);
        for i in 0..100u64 {
            cap.push_draw_op(TraceDrawOp {
                op_kind: DrawOpKind::Draw,
                rtv_key: i,
                dsv_key: 0,
                flags: 0,
                slot_count: 0,
                first_slot: 0,
            });
        }
        assert!(cap.capped);
        assert!(cap.trace.draw_ops.len() < 20);
    }

    #[test]
    fn atomic_write_to_path_preserves_existing_file_and_replaces_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.vmst");
        let t1 = SubmitTrace::empty(1);
        let t2 = SubmitTrace::empty(2);
        t1.write_to_path(&path).unwrap();
        assert_eq!(SubmitTrace::read_from_path(&path).unwrap().frame, 1);
        t2.write_to_path(&path).unwrap();
        assert_eq!(SubmitTrace::read_from_path(&path).unwrap().frame, 2);
        // No leftover `.tmp` files in directory.
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn guest_slot_range_len_preserves_non_pool_len_and_pool_subtraction() {
        let mut guest_slots = super::super::metal_retire::GuestSlots::default();
        let mut pool_ranges = super::super::metal_pure_slots::PoolRanges::default();

        // GuestSlots::update takes `(lo, hi)` and GuestSlots::range() returns `(at, len)`.
        guest_slots.update(10, Some(((0x1_0000_0000, 0x1_0000_4000), [1, 2])));
        // PoolRanges::set takes `(lo, hi)` and PoolRanges::get() returns `(lo, hi)`.
        pool_ranges.set(20, Some(((0x2_0000_0000, 0x2_0000_8000), [3, 4])));

        assert_eq!(
            slot_range_len(&guest_slots, &pool_ranges, false, 10),
            (0x1_0000_0000, 0x4000),
            "non-pool guest slot must preserve len (not saturate to 0)"
        );
        assert_eq!(
            evicted_slot_range_len(&guest_slots, &pool_ranges, 10),
            (0x1_0000_0000, 0x4000),
            "evicted non-pool guest slot must preserve len"
        );
        assert_eq!(
            slot_range_len(&guest_slots, &pool_ranges, true, 20),
            (0x2_0000_0000, 0x8000),
            "pool slot must compute hi - lo"
        );
        assert_eq!(
            evicted_slot_range_len(&guest_slots, &pool_ranges, 20),
            (0x2_0000_0000, 0x8000),
            "evicted fallback pool slot must compute hi - lo"
        );
    }

    #[test]
    fn pre_write_slot_init_differs_from_post_write_ordinary_slot() {
        let mut cap = CaptureState::new(1, PathBuf::from("unused.vmst"), MAX_LIVE_CAPTURE_BYTES);
        let heap_idx = cap.register_heap(0x7ff0_0001_0000, 0xdead_0001, 256, 256).unwrap();

        // Pre-write snapshot captured before boundary_slots mutates slot 7.
        cap.record_slot_init(
            heap_idx,
            TraceSlotInit {
                index: 7,
                gpu_va: 0x1000,
                metadata: 0x1111,
                key: Some([1, 2]),
                title_va: 0x1_0000_0000,
                bytes: 0x1000,
                table_va: 0x1_0000_0000,
                table_meta: 0x1000,
                kind: SlotKind::PlainBuffer,
                format: 0,
                uav: false,
            },
        );
        // Post-write ordinary batch records the new value written during the boundary.
        cap.push_ordinary_batch(vec![TraceOrdinarySlot {
            heap_idx,
            slot_index: 7,
            record_key: [3, 4],
            title_va: 0x1_0000_2000,
            bytes: 0x4000,
            gpu_va: 0x2000,
            metadata: 0x2222,
            table_va: 0x1_0000_2000,
            table_meta: 0x4000,
            kind: OrdinaryKind::PoolMiss,
            uav: false,
            format: 0,
            prepared_hit: false,
        }]);
        // A later touch of slot 7 in the same frame must not overwrite the pre-frame init.
        cap.record_slot_init(
            heap_idx,
            TraceSlotInit {
                index: 7,
                gpu_va: 0x2000,
                metadata: 0x2222,
                key: Some([3, 4]),
                title_va: 0x1_0000_2000,
                bytes: 0x4000,
                table_va: 0x1_0000_2000,
                table_meta: 0x4000,
                kind: SlotKind::PlainBuffer,
                format: 0,
                uav: false,
            },
        );

        let decoded = SubmitTrace::decode(&cap.trace.encode()).unwrap();
        assert_eq!(decoded.heaps[0].initial_slots.len(), 1);
        let init = &decoded.heaps[0].initial_slots[0];
        let ord = &decoded.ordinary_batches[0].slots[0];
        assert_eq!(init.gpu_va, 0x1000);
        assert_eq!(ord.gpu_va, 0x2000);
        assert_ne!(init.gpu_va, ord.gpu_va);
        assert_ne!(init.bytes, ord.bytes);
    }

    #[test]
    fn register_heap_enforces_max_total_heap_slots_and_decodes_cleanly() {
        let mut cap = CaptureState::new(1, PathBuf::from("unused.vmst"), MAX_LIVE_CAPTURE_BYTES);
        let h0 = cap.register_heap(0x1000, 0x1001, 4_194_304, 4_194_304);
        let h1 = cap.register_heap(0x2000, 0x2001, 4_194_304, 4_194_304);
        let h2 = cap.register_heap(0x3000, 0x3001, 4_194_304, 4_194_304);

        assert_eq!(h0, Some(0));
        assert_eq!(h1, Some(1));
        assert_eq!(h2, None, "3rd 4M-slot heap must be rejected by MAX_TOTAL_HEAP_SLOTS");
        assert_eq!(cap.total_heap_slots, MAX_TOTAL_HEAP_SLOTS);

        let encoded = cap.trace.encode();
        let decoded = SubmitTrace::decode(&encoded).expect("capped trace must decode cleanly");
        assert_eq!(decoded.heaps.len(), 2);
        let total: u64 = decoded.heaps.iter().map(|h| u64::from(h.slots)).sum();
        assert_eq!(total, MAX_TOTAL_HEAP_SLOTS);
    }

    #[test]
    fn texture_slot_o1_lookup_and_no_anonymous_heap() {
        let mut cap = CaptureState::new(1, PathBuf::from("unused.vmst"), MAX_LIVE_CAPTURE_BYTES);
        assert_eq!(cap.register_heap(0, 0, 1024, 1024), None);
        assert!(cap.trace.heaps.is_empty());

        let heap_idx = cap.register_heap(0x4000, 0x4001, 64, 64).unwrap();
        cap.record_slot_init(
            heap_idx,
            TraceSlotInit {
                index: 3,
                gpu_va: 0,
                metadata: 0x55,
                key: None,
                title_va: 0,
                bytes: 0,
                table_va: 0,
                table_meta: 0,
                kind: SlotKind::Texture,
                format: 0,
                uav: false,
            },
        );
        cap.record_slot_init(
            heap_idx,
            TraceSlotInit {
                index: 4,
                gpu_va: 0x9000,
                metadata: 0,
                key: None,
                title_va: 0x1000,
                bytes: 0x100,
                table_va: 0x1000,
                table_meta: 0x100,
                kind: SlotKind::PlainBuffer,
                format: 0,
                uav: false,
            },
        );
        assert!(cap.is_texture_slot(heap_idx, 3));
        assert!(!cap.is_texture_slot(heap_idx, 4));
        assert!(!cap.is_texture_slot(heap_idx, 99));
    }

    #[test]
    fn null_to_texture_transition_updates_current_kind_without_mutating_init() {
        let mut cap = CaptureState::new(1, PathBuf::from("unused.vmst"), MAX_LIVE_CAPTURE_BYTES);
        let heap_idx = cap.register_heap(0x5000, 0x5001, 64, 64).unwrap();
        cap.record_slot_init(
            heap_idx,
            TraceSlotInit {
                index: 7,
                gpu_va: 0,
                metadata: 0,
                key: None,
                title_va: 0,
                bytes: 0,
                table_va: 0,
                table_meta: 0,
                kind: SlotKind::Null,
                format: 0,
                uav: false,
            },
        );
        assert!(!cap.is_texture_slot(heap_idx, 7));
        cap.update_slot_kind(heap_idx, 7, SlotKind::Texture);
        assert!(cap.is_texture_slot(heap_idx, 7));
        assert_eq!(cap.trace.heaps[heap_idx as usize].initial_slots[0].kind, SlotKind::Null);
    }
}
