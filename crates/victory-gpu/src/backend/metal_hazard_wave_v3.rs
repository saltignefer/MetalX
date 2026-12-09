//! `VICTORY_METAL_HAZARD_WAVE_V3` (W12-279, strictly OFF by default):
//! lazy single-dispatch hazard wave (`WaveState::Single`) + zero-alloc reusable
//! `HotRows::v2()` materialization + worker-local `DispatchAccess` recycling +
//! fused single-pass slot-fact cache for `collect + uav_ind`.
//!
//! Why: on GTA VI SX-RT (`gta6_sx_rt_3d300.vmst`), 96.3% (`2,746 / 2,851`) of
//! compute dispatches hit a barrier immediately after a 1-dispatch wave (avg
//! wave length = 1.04). Eagerly building `WaveIndex` or `HotRows` on `First`
//! and after every `Barrier` causes ~56K `Vec<u32>` alloc/free pairs and
//! `Pages`/`Bloom` churn per frame.
//!
//! State machine (`WaveState`):
//! - 1-dispatch encoders skip planning entirely (`0` barriers needed).
//! - `Empty` -> (`First`) -> `Single(first_dispatch_idx)` with ZERO `HotRows`
//!   or `WaveIndex` work.
//! - `Single` + conflict (`Barrier`, 96.3%) -> `Single(next_dispatch_idx)`
//!   with ZERO `HotRows`, ZERO `WaveIndex`, ZERO `Bloom`/`Pages` churn.
//! - `Single` + no conflict (`Concurrent`, 3.7%) -> materialize reusable
//!   `HotRows::v2()` (`WaveState::HotRows`), promoting to lazy `WaveIndex`
//!   (`WaveState::Indexed`) only when accumulated wave accesses `>= 1024`.
//! - `Mode::Shadow`: runs `WaveState::Single` in parallel with the reference
//!   `HazardWave`, compares every decision + state, counts `mismatches` (must
//!   be 0), and emits the reference decision.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::metal_ccs_hazards::fast_wave::{self, WaveIndex};
use super::metal_ccs_hazards::hazard_fast::HotRows;
use super::metal_ccs_hazards::{Access, DispatchAccess, Found, Kind};
#[cfg(test)]
use super::metal_ccs_hazards::{HazardWave, WaveDecision};

/// Wave access count at which `WaveState::HotRows` promotes to lazy `WaveIndex`.
pub(crate) const PROMOTE_INDEX_AT: usize = 1024;

/// Minimum compute encoder length eligible for intra-encoder exact conflict
/// cut-point decomposition.
pub(crate) const CUT_DECOMPOSE_MIN_ENCODER_LEN: usize = 128;

/// Minimum sub-range length produced by `decompose_encoder_at_conflict_cuts`.
pub(crate) const CUT_DECOMPOSE_MIN_CHUNK_LEN: usize = 32;

/// `VICTORY_METAL_HAZARD_WAVE_V3` mode (strictly `Off` by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Mode {
    Off = 0,
    On = 1,
    Shadow = 2,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Shadow => "shadow",
        }
    }
}

static MODE: AtomicU8 = AtomicU8::new(u8::MAX);

#[inline]
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::On,
        2 => Mode::Shadow,
        _ => init_mode(),
    }
}

#[cold]
fn init_mode() -> Mode {
    static ONCE: OnceLock<Mode> = OnceLock::new();
    let parsed = *ONCE.get_or_init(|| {
        let parsed = Mode::parse(std::env::var("VICTORY_METAL_HAZARD_WAVE_V3").ok().as_deref());
        if parsed != Mode::Off {
            tracing::info!(
                "Metal hazard wave v3 enabled (VICTORY_METAL_HAZARD_WAVE_V3={})",
                parsed.name()
            );
        }
        parsed
    });
    MODE.store(parsed as u8, Ordering::Relaxed);
    parsed
}

#[inline]
#[cfg(test)]
pub(crate) fn is_shadow() -> bool {
    mode() == Mode::Shadow
}

#[inline]
#[cfg(test)]
pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// Lazy state of a V3 hazard wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum WaveState {
    /// No dispatches in the current wave yet (initial state or after `reset()`).
    #[default]
    Empty,
    /// Exactly one dispatch in the current wave (at encoder-local ordinal
    /// `first_dispatch_idx`). Neither `HotRows` nor `WaveIndex` is populated.
    Single(usize),
    /// 2+ concurrent dispatches: materialized in reusable `HotRows::v2()`.
    HotRows,
    /// Accumulated wave accesses reached `>= PROMOTE_INDEX_AT`: promoted to
    /// lazy `WaveIndex`.
    Indexed,
}

#[cfg(test)]
impl WaveState {
    #[inline]
    pub(crate) const fn is_single(self) -> bool {
        matches!(self, Self::Single(_))
    }

    #[inline]
    pub(crate) const fn single_index(self) -> Option<usize> {
        match self {
            Self::Single(idx) => Some(idx),
            _ => None,
        }
    }
}

/// Returns `true` when accumulated wave accesses should promote from `HotRows`
/// to lazy `WaveIndex`.
#[inline]
pub(crate) const fn should_promote_index(access_count: usize) -> bool {
    access_count >= PROMOTE_INDEX_AT
}

// ---------------------------------------------------------------------------
// Telemetry (`[vm-hazard-wave-v3]`)
// ---------------------------------------------------------------------------

static ENCODERS: AtomicU64 = AtomicU64::new(0);
static SINGLE_WAVE_BARRIERS: AtomicU64 = AtomicU64::new(0);
static SINGLE_WAVE_CONCURRENT: AtomicU64 = AtomicU64::new(0);
static HOTROWS_MATERIALIZED: AtomicU64 = AtomicU64::new(0);
static MISMATCHES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TelemetrySnapshot {
    pub(crate) encoders: u64,
    pub(crate) single_wave_barriers: u64,
    pub(crate) single_wave_concurrent: u64,
    pub(crate) hotrows_materialized: u64,
    pub(crate) mismatches: u64,
}

pub(crate) fn snapshot_telemetry() -> TelemetrySnapshot {
    TelemetrySnapshot {
        encoders: ENCODERS.load(Ordering::Relaxed),
        single_wave_barriers: SINGLE_WAVE_BARRIERS.load(Ordering::Relaxed),
        single_wave_concurrent: SINGLE_WAVE_CONCURRENT.load(Ordering::Relaxed),
        hotrows_materialized: HOTROWS_MATERIALIZED.load(Ordering::Relaxed),
        mismatches: MISMATCHES.load(Ordering::Relaxed),
    }
}

/// Flushes per-encoder batched counters once per encoder (zero per-dispatch
/// atomic RMWs in the hot loop).
pub(crate) fn note_encoder_batch(
    single_barriers: u64,
    single_concurrent: u64,
    hotrows_mat: u64,
) {
    if single_barriers != 0 {
        SINGLE_WAVE_BARRIERS.fetch_add(single_barriers, Ordering::Relaxed);
    }
    if single_concurrent != 0 {
        SINGLE_WAVE_CONCURRENT.fetch_add(single_concurrent, Ordering::Relaxed);
    }
    if hotrows_mat != 0 {
        HOTROWS_MATERIALIZED.fetch_add(hotrows_mat, Ordering::Relaxed);
    }
    let enc = ENCODERS.fetch_add(1, Ordering::Relaxed) + 1;
    maybe_log_at(enc, false);
}

/// Per-encoder batched telemetry accumulator owned by `HazardWave`.
/// Flushes once on drop when `active == true` (zero per-dispatch atomic RMWs).
#[derive(Default)]
pub(crate) struct V3EncoderStats {
    pub(crate) active: bool,
    pub(crate) single_wave_barriers: u64,
    pub(crate) single_wave_concurrent: u64,
    pub(crate) hotrows_materialized: u64,
}

impl Drop for V3EncoderStats {
    fn drop(&mut self) {
        if self.active {
            note_encoder_batch(
                self.single_wave_barriers,
                self.single_wave_concurrent,
                self.hotrows_materialized,
            );
        }
    }
}

/// Records one shadow-mode comparison between `WaveState::Single` and the
/// reference `HazardWave`. Any mismatch logs immediately at `WARN`.
pub(crate) fn note_shadow(same: bool) {
    if !same {
        MISMATCHES.fetch_add(1, Ordering::Relaxed);
        maybe_log_at(ENCODERS.load(Ordering::Relaxed), true);
    }
}

fn maybe_log_at(encoders: u64, force_warn: bool) {
    if !force_warn && (encoders == 0 || !encoders.is_power_of_two()) {
        return;
    }
    let s = snapshot_telemetry();
    let m = mode().name();
    if force_warn {
        tracing::warn!(
            "[vm-hazard-wave-v3] mode={m} encoders={} single_wave_barriers={} single_wave_concurrent={} hotrows_materialized={} mismatches={}",
            s.encoders,
            s.single_wave_barriers,
            s.single_wave_concurrent,
            s.hotrows_materialized,
            s.mismatches,
        );
    } else {
        tracing::info!(
            "[vm-hazard-wave-v3] mode={m} encoders={} single_wave_barriers={} single_wave_concurrent={} hotrows_materialized={} mismatches={}",
            s.encoders,
            s.single_wave_barriers,
            s.single_wave_concurrent,
            s.hotrows_materialized,
            s.mismatches,
        );
    }
}

// ---------------------------------------------------------------------------
// Direct O(small) Single-Dispatch Buffer Conflict Check
// ---------------------------------------------------------------------------

/// Direct buffer conflict check between a single buffered dispatch (`wave`)
/// and the next dispatch (`next`).
///
/// Exact same semantics and `(next, wave)` discovery order as
/// `DispatchAccess::find_conflict_with(next, None)`:
/// - Returns the first access `n` in `next` that conflicts with some access
///   `e` in `wave` (and the first such `e` in `wave`).
/// - Fast-skips `(Kind::Read, Kind::Read)` pairs before touching ranges
///   (two reads always commute).
#[inline]
pub(super) fn find_buffer_conflict_direct<'a>(
    wave: &'a [Access],
    next: &'a [Access],
) -> Option<Found<'a>> {
    if wave.is_empty() || next.is_empty() {
        return None;
    }
    let wave_has_store = wave.iter().any(|e| !matches!(e.kind, Kind::Read));
    for n in next {
        let n_read = matches!(n.kind, Kind::Read);
        if n_read && !wave_has_store {
            continue;
        }
        let n_write = matches!(n.kind, Kind::Write);
        for e in wave {
            if n_read && matches!(e.kind, Kind::Read) {
                continue;
            }
            if n.overlaps(e) && (n_write || matches!(e.kind, Kind::Write) || !n.commutes(e)) {
                return Some(Found::Buffer(e, n));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Exact Conflict Cut-Point Decomposition (Zero-Speculation Renewal Points)
// ---------------------------------------------------------------------------

/// Appends disjoint, gap-free `(base_offset + start, base_offset + end, starts_with_barrier)`
/// sub-ranges covering `base_offset..base_offset + dispatches.len()`.
///
/// Exactness theorem: immediately before deciding dispatch `k >= 1`,
/// `dispatches[k - 1]` is always a member of the active wave `W`. Because
/// `SingleWavePlanner`'s conflict relation is monotone
/// (`conflict(W ∪ {d_{k-1}}, d_k) ⊇ conflict({d_{k-1}}, d_k)`), any index
/// `k >= 1` where `dispatches[k - 1].find_conflict_direct(&dispatches[k]).is_some()`
/// is a mathematically proven `Barrier` renewal point that resets the active
/// wave to `WaveState::Single(k)`.
///
/// If no conflict cut exists after a target offset, stops splitting further so
/// an all-concurrent encoder stays 100% exact as one chunk.
pub(super) fn decompose_encoder_at_conflict_cuts_into(
    dispatches: &[DispatchAccess],
    target_chunks: usize,
    min_chunk_len: usize,
    base_offset: usize,
    out: &mut Vec<(usize, usize, bool)>,
) {
    let n = dispatches.len();
    if n == 0 {
        return;
    }
    let min_len = min_chunk_len.max(1);
    if target_chunks <= 1 || n < min_len.saturating_mul(2) {
        out.push((base_offset, base_offset + n, false));
        return;
    }
    let chunks = target_chunks.min(n / min_len);
    let search_end = n - min_len;
    let mut start = 0usize;
    let mut starts_with_barrier = false;

    for c in 1..chunks {
        let target = (n * c) / chunks;
        let search_start = target.max(start + min_len);
        if search_start > search_end {
            break;
        }
        let mut found_cut = None;
        for k in search_start..=search_end {
            if dispatches[k - 1].find_conflict_direct(&dispatches[k]).is_some() {
                found_cut = Some(k);
                break;
            }
        }
        if let Some(cut) = found_cut {
            out.push((base_offset + start, base_offset + cut, starts_with_barrier));
            start = cut;
            starts_with_barrier = true;
        } else {
            break;
        }
    }
    out.push((base_offset + start, base_offset + n, starts_with_barrier));
}

/// Decomposes a single compute encoder into exact independent conflict-cut
/// sub-ranges `(start, end, starts_with_barrier)` covering `0..dispatches.len()`
/// with zero gaps and zero overlaps.
#[cfg(test)]
pub(super) fn decompose_encoder_at_conflict_cuts(
    dispatches: &[DispatchAccess],
    target_chunks: usize,
    min_chunk_len: usize,
) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::with_capacity(target_chunks.max(1));
    decompose_encoder_at_conflict_cuts_into(dispatches, target_chunks, min_chunk_len, 0, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Zero-Copy Single-Dispatch Planner for Pre-Collected Slices (E5 / Bench)
// ---------------------------------------------------------------------------

/// Per-encoder / per-worker reusable hazard planner over a pre-collected slice
/// of `&[DispatchAccess]`.
///
/// 100% encoder-local (zero shared mutable state across encoders), so parallel
/// workers (e.g. E5 Fork-Join) can each own one `SingleWavePlanner` and reuse
/// its backing buffers (`wave`, `hot`, `spare`) across encoders in L1/L2 cache.
#[derive(Default)]
pub(super) struct SingleWavePlanner {
    state: WaveState,
    wave: DispatchAccess,
    hot: Option<Box<HotRows>>,
    index: Option<WaveIndex>,
    spare: Option<WaveIndex>,
    pub(crate) single_wave_barriers: u64,
    pub(crate) single_wave_concurrent: u64,
    pub(crate) hotrows_materialized: u64,
}

impl SingleWavePlanner {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Resets planner state for a new encoder while keeping all allocated
    /// backing `Vec`s (`wave`, `hot`, `spare`) for zero-alloc reuse.
    #[inline]
    pub(crate) fn reset_for_encoder(&mut self) {
        match self.state {
            WaveState::Empty | WaveState::Single(_) => {}
            WaveState::HotRows => {
                self.wave.clear_for_v3_reuse();
                if let Some(hot) = &mut self.hot {
                    hot.clear();
                }
            }
            WaveState::Indexed => {
                self.wave.clear_for_v3_reuse();
                if let Some(idx) = self.index.take() {
                    self.spare = Some(idx);
                }
            }
        }
        self.state = WaveState::Empty;
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn state(&self) -> WaveState {
        self.state
    }

    /// Plans an entire compute encoder's dispatches (`&[DispatchAccess]`),
    /// pushing `true` for each dispatch that requires a barrier before it and
    /// `false` otherwise (`First` or `Concurrent`). Returns total barriers.
    ///
    /// - 1-dispatch encoders return `0` immediately without touching any wave
    ///   state.
    /// - In `WaveState::Single(first_idx)`, `Barrier` transitions directly to
    ///   `WaveState::Single(idx)` with ZERO copy, ZERO clear, ZERO alloc!
    pub(crate) fn plan_encoder_slice(
        &mut self,
        dispatches: &[DispatchAccess],
        out_barriers: &mut Vec<bool>,
    ) -> u64 {
        self.plan_encoder_chunk(dispatches, false, out_barriers)
    }

    /// Plans an exact conflict-cut sub-range of a compute encoder's dispatches
    /// starting from `WaveState::Single(0)`.
    ///
    /// When `starts_with_barrier` is `true`, dispatch 0 of this chunk is a
    /// mathematically proven renewal `Barrier` cut-point (`out_barriers[0] = true`,
    /// barrier count += 1).
    pub(crate) fn plan_encoder_chunk(
        &mut self,
        dispatches: &[DispatchAccess],
        starts_with_barrier: bool,
        out_barriers: &mut Vec<bool>,
    ) -> u64 {
        out_barriers.clear();
        if dispatches.is_empty() {
            return 0;
        }
        out_barriers.reserve(dispatches.len());
        if dispatches.len() == 1 {
            out_barriers.push(starts_with_barrier);
            if starts_with_barrier {
                self.single_wave_barriers += 1;
                return 1;
            }
            return 0;
        }
        self.reset_for_encoder();
        let mut barriers = u64::from(starts_with_barrier);
        if starts_with_barrier {
            self.single_wave_barriers += 1;
        }
        // Dispatch 0 is `First` (or proven renewal `Barrier`) — keep index only, zero copy!
        self.state = WaveState::Single(0);
        out_barriers.push(starts_with_barrier);

        for (idx, next) in dispatches.iter().enumerate().skip(1) {
            match self.state {
                WaveState::Single(first_idx) => {
                    if dispatches[first_idx].find_conflict_direct(next).is_some() {
                        barriers += 1;
                        self.single_wave_barriers += 1;
                        out_barriers.push(true);
                        self.state = WaveState::Single(idx);
                    } else {
                        self.single_wave_concurrent += 1;
                        self.hotrows_materialized += 1;
                        out_barriers.push(false);
                        self.wave.clear_for_v3_reuse();
                        self.wave.copy_single_from(&dispatches[first_idx]);
                        let hot = self.hot.get_or_insert_with(|| Box::new(HotRows::v2()));
                        hot.seed_from_cleared(self.wave.accesses_slice());
                        hot.join(&mut self.wave, next);
                        hot.done();
                        if should_promote_index(self.wave.accesses_slice().len()) {
                            self.index = Some(fast_wave::index_of(
                                self.spare.take().unwrap_or_default(),
                                self.wave.accesses_slice(),
                            ));
                            hot.clear();
                            self.state = WaveState::Indexed;
                        } else {
                            self.state = WaveState::HotRows;
                        }
                    }
                }
                WaveState::HotRows => {
                    let hot = self.hot.as_mut().expect("HotRows materialized");
                    if self.wave.find_conflict_hot_pub(next, hot).is_some() {
                        barriers += 1;
                        out_barriers.push(true);
                        self.wave.clear_for_v3_reuse();
                        hot.clear();
                        hot.done();
                        self.state = WaveState::Single(idx);
                    } else {
                        out_barriers.push(false);
                        hot.join(&mut self.wave, next);
                        hot.done();
                        if should_promote_index(self.wave.accesses_slice().len()) {
                            self.index = Some(fast_wave::index_of(
                                self.spare.take().unwrap_or_default(),
                                self.wave.accesses_slice(),
                            ));
                            hot.clear();
                            self.state = WaveState::Indexed;
                        }
                    }
                }
                WaveState::Indexed => {
                    if self.wave.find_conflict_with_pub(next, self.index.as_ref()).is_some() {
                        barriers += 1;
                        out_barriers.push(true);
                        self.wave.clear_for_v3_reuse();
                        if let Some(index) = self.index.take() {
                            self.spare = Some(index);
                        }
                        self.state = WaveState::Single(idx);
                    } else {
                        out_barriers.push(false);
                        let index = self.index.as_mut().expect("WaveIndex present");
                        self.wave.join_indexed_pub(next, index);
                    }
                }
                WaveState::Empty => unreachable!("state initialized to Single(0)"),
            }
        }
        barriers
    }

    /// Shadow verification helper: runs `plan_encoder_slice` alongside a
    /// reference `HazardWave` and returns `(reference_barriers, mismatches)`.
    #[cfg(test)]
    pub(crate) fn plan_encoder_slice_shadow(
        &mut self,
        dispatches: &[DispatchAccess],
        out_barriers: &mut Vec<bool>,
    ) -> (u64, u64) {
        let mut v3_barriers = Vec::with_capacity(dispatches.len());
        let _ = self.plan_encoder_slice(dispatches, &mut v3_barriers);

        out_barriers.clear();
        out_barriers.reserve(dispatches.len());
        let mut ref_wave = HazardWave::default();
        let mut ref_barriers = 0u64;
        let mut mismatches = 0u64;
        for (idx, disp) in dispatches.iter().enumerate() {
            let dec = ref_wave.decide_shader(disp, "0000000000000000", false, None).0;
            let ref_b = dec == WaveDecision::Barrier;
            ref_barriers += u64::from(ref_b);
            out_barriers.push(ref_b);
            if v3_barriers.get(idx).copied().unwrap_or(false) != ref_b {
                mismatches += 1;
                note_shadow(false);
            }
        }
        (ref_barriers, mismatches)
    }
}

// ---------------------------------------------------------------------------
// Worker-Local DispatchAccess Pool (Zero Cross-Thread TLS Hoarding)
// ---------------------------------------------------------------------------

/// Worker-local buffer pool for `DispatchAccess` recycling.
///
/// Unlike global/main-thread TLS recycling (where workers allocate fresh `Vec`s
/// and the main thread hoards all recycled `Vec`s), each worker owns a
/// `WorkerLocalAccessPool` so `DispatchAccess` buffers stay warm in that
/// worker's L1/L2 cache across dispatches and encoders.
#[derive(Default)]
pub(super) struct WorkerLocalAccessPool {
    spare: Vec<Vec<Access>>,
}

impl WorkerLocalAccessPool {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self { spare: Vec::with_capacity(cap) }
    }

    #[inline]
    pub(crate) fn take(&mut self) -> DispatchAccess {
        match self.spare.pop() {
            Some(buf) => DispatchAccess::from_reused_vec(buf),
            None => DispatchAccess::default(),
        }
    }

    #[inline]
    pub(crate) fn recycle(&mut self, access: DispatchAccess) {
        if let Some(buf) = access.into_reusable_vec()
            && buf.capacity() <= PROMOTE_INDEX_AT
            && self.spare.len() < 1024
        {
            self.spare.push(buf);
        }
    }

    #[inline]
    pub(crate) fn recycle_slice(&mut self, dispatches: &mut Vec<DispatchAccess>) {
        for access in dispatches.drain(..) {
            self.recycle(access);
        }
    }
}
