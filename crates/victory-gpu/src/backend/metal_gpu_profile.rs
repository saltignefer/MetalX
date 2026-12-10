//! Per-encoder GPU time and modelled tile traffic of the Metal backend,
//! opt-in with `VICTORY_METAL_GPU_PROFILE=1` (a window every
//! `VICTORY_METAL_GPU_PROFILE_EVERY` frames, default 120) or `=2` (every
//! frame). Off, every entry point is one cached flag check and no bridge
//! call: victory-metal makes no profile for the command buffer.
//!
//! `VICTORY_METAL_GPU_PROFILE_DISPATCH_HASHES` selects comma-separated shader
//! hashes for isolated direct-dispatch measurements. The per-hash process
//! budget is `VICTORY_METAL_GPU_PROFILE_DISPATCH_LIMIT` (default 32, max 256).
//! Each result is an inclusive encoder span, with the actual Metal grid and
//! threads per group. Isolation adds encoder boundaries and can affect timing.
//! The first present warns once about each token this list drops (not 16 hex
//! digits, past the first 64) and `VICTORY_WAVE64_PAIRED_DIGESTS` drops (not
//! 32 hex digits, all zero).
//!
//! The samples come from victory-metal (`gpu_profile.rs`, unix call 171).
//! Here they become time:
//! - **Clock.** GPU ticks map onto `CLOCK_UPTIME_RAW` ns, the clock of the
//!   command buffers' `GPUStartTime`/`GPUEndTime`, through two calibration
//!   points ([`Clock`]); one point alone assumes ns ticks (Apple GPUs).
//! - **Exclusive time.** A sweep line over every sampled encoder of the
//!   window: a stretch k encoders cover counts 1/k to each ([`sweep`]), so
//!   the exclusive times sum to the busy union.
//! - **Idle.** `bubble_ms` is the union of the command buffers' spans minus
//!   the busy union: fence chain stalls, event drains, raw (unsampled)
//!   encoders. `gap_ms` is the part between the sampled encoders of one
//!   command buffer.
//!
//! Tile traffic is a model, not a counter (Metal exposes only timestamps on
//! Apple GPUs): a `Load` reads the attachment plane, a `Store` writes it, a
//! resolve writes the single-sample target ([`pass_traffic`]). Lossless
//! compression is off in MetalVI, so it is an upper bound on raw bytes.
//! `mergeable_mb` is the store-then-load traffic between adjacent render
//! passes of one command buffer ([`mergeable_bytes`]): what merging them
//! (U2 A2/A4) removes.
//!
//! Two lines per window, values per frame (the window's mean):
//! `[vm-gpuprof] ...` and up to [`TOP`] `[vm-gpuprof-top] #i ...` lines, the
//! passes by exclusive time keyed by kind, class, first shader and
//! attachments.
//!
//! `VICTORY_METAL_GPU_PROFILE_ALL_GROUPS=1` adds one `[vm-gpuprof-enc]` line
//! per sampled encoder of the window, in completion order, with window
//! totals (not per frame): `cb=` the submission serial, `rf=` the frame
//! being recorded when it was committed, `ord=` its place in the command
//! buffer, `kind=` r/c/b, `class=` ([`EncoderClass::key`], `other` when no
//! branch labelled it), `head=` the title's first shader, then `draws=` or
//! `dispatches= helpers=` (backend dispatches in a title compute encoder).
//! Its `excl_us` are the same sweep shares the `r_ms`/`c_ms`/`b_ms` columns
//! sum, so per kind they add up to that column times `frames` by
//! construction.
//!
//! ## Per-hash GPU timing by `VICTORY_AB` side (differing shaders only)
//!
//! When `VICTORY_AB` is active with a shader lever and
//! `VICTORY_METAL_GPU_PROFILE` is enabled, compute programs paired with
//! `differ == true` are isolated into single-dispatch compute encoders and
//! timed separately for side A and side B ([`AbGpuTracker`]). Non-differing
//! programs (`differ == false`, including `a_vs_a=true` controls) are left
//! untouched so the rest of the frame is not distorted. Both sides are
//! profiled identically, so any single-dispatch encoder isolation distortion
//! cancels out when comparing side B against side A. Every N frames and at
//! run end (`flush`), one `[vm-ab-gpu]` line per differing hash and one
//! `[vm-ab-gpu-total]` summary line are logged.
#![cfg(any(windows, test))]

use std::collections::HashMap;
use std::fmt::Write;

// `metal_render` builds only for Windows; its census accumulator is pure,
// so the host test build takes it from here.
#[cfg(all(test, not(windows)))]
#[path = "metal_render/dispatch_census.rs"]
mod dispatch_census;

use victory_metal::gpu_profile::{
    AbDispatchSample, AttachSummary, COUNTER_ERROR, Calibration, EncoderClass, EncoderMeta, Kind, PlaneKey, PlaneUse, Resolved, Traffic,
};

/// Passes listed per window.
pub(crate) const TOP: usize = 20;
/// How far outside its command buffer's `GPUStartTime..GPUEndTime` an
/// encoder sample may land before the pair is discarded.
const DRIFT_NS: u64 = 50_000;
/// Frames between calibration points.
const CALIBRATE_FRAMES: u64 = 120;

// --- the load/store model ---

/// Metal load and store actions (`MTLLoadAction`, `MTLStoreAction`).
pub(crate) const LOAD: u32 = 1;
pub(crate) const STORE: u32 = 1;
pub(crate) const MULTISAMPLE_RESOLVE: u32 = 2;
pub(crate) const STORE_AND_MULTISAMPLE_RESOLVE: u32 = 3;

/// Plane aspects of [`PlaneKey::aspect`].
pub(crate) const COLOR: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const STENCIL: u8 = 2;

/// One attachment plane of a render pass, as the model sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Attachment {
    pub(crate) plane: PlaneKey,
    pub(crate) load_action: u32,
    pub(crate) store_action: u32,
    /// The texture's level-0 size.
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: u8,
    /// Bytes per sample of this plane ([`plane_bytes`]).
    pub(crate) bytes: u32,
    /// Bytes per pixel of the resolve target, when the store resolves.
    pub(crate) resolve_bytes: u32,
}

impl Attachment {
    fn pixels(&self) -> u64 {
        let level = u32::from(self.plane.level);
        let w = u64::from(self.width.checked_shr(level).unwrap_or(0).max(1));
        let h = u64::from(self.height.checked_shr(level).unwrap_or(0).max(1));
        w * h
    }

    fn plane_bytes(&self) -> u64 {
        self.pixels() * u64::from(self.samples.max(1)) * u64::from(self.bytes)
    }
}

/// The modelled bytes of a render pass with these attachment planes, and
/// what it did with each plane (for [`mergeable_bytes`]).
pub(crate) fn pass_traffic(attachments: &[Attachment]) -> (Traffic, Vec<PlaneUse>) {
    let mut traffic = Traffic::default();
    let mut planes = Vec::with_capacity(attachments.len());
    for a in attachments {
        let bytes = a.plane_bytes();
        let load = if a.load_action == LOAD { bytes } else { 0 };
        let store = if matches!(a.store_action, STORE | STORE_AND_MULTISAMPLE_RESOLVE) { bytes } else { 0 };
        if matches!(a.store_action, MULTISAMPLE_RESOLVE | STORE_AND_MULTISAMPLE_RESOLVE) {
            traffic.resolve += a.pixels() * u64::from(a.resolve_bytes);
        }
        traffic.load += load;
        traffic.store += store;
        if load != 0 || store != 0 {
            planes.push(PlaneUse { plane: a.plane, load, store });
        }
    }
    (traffic, planes)
}

/// Logical bytes in the native and shadow blit legs, excluding scratch row padding.
pub(super) fn depth_copy_bytes(width: u64, height: u64, native_bpp: u32, packed: bool) -> [u64; 2] {
    let pixels = width * height;
    [native_bpp, if packed { 2 } else { native_bpp }].map(|bpp| pixels * u64::from(bpp))
}

/// Store-then-load bytes between adjacent encoders of one command buffer
/// that are both render passes: a plane the first stores and the next
/// loads again. Merged, the two passes keep it in tile memory.
pub(crate) fn mergeable_bytes(encoders: &[EncoderMeta]) -> u64 {
    encoders
        .windows(2)
        .filter(|pair| pair[0].kind == Kind::Render && pair[1].kind == Kind::Render)
        .map(|pair| {
            pair[1]
                .planes
                .iter()
                .filter(|next| next.load != 0)
                .filter_map(|next| {
                    let stored = pair[0].planes.iter().find(|prev| prev.plane == next.plane && prev.store != 0)?;
                    Some(stored.store + next.load)
                })
                .sum::<u64>()
        })
        .sum()
}

/// Bytes per sample of plane `aspect` of Metal pixel format `pixel`: a
/// combined depth-stencil format has a depth and a stencil plane. 0 for an
/// aspect the format lacks; 4 for a color format the table does not know.
pub(crate) fn plane_bytes(pixel: u32, aspect: u8) -> u32 {
    match aspect {
        DEPTH => match pixel {
            250 => 2,       // Depth16Unorm
            255 => 3,       // Depth24Unorm_Stencil8
            252 | 260 => 4, // Depth32Float, Depth32Float_Stencil8
            _ => 0,
        },
        STENCIL => match pixel {
            253 | 255 | 260 | 261 | 262 => 1, // Stencil8 and the combined formats
            _ => 0,
        },
        _ => match pixel {
            1 | 10..=14 => 1,
            20..=25 | 30..=34 | 40..=43 => 2,
            53..=55 | 60..=65 | 70..=74 | 80 | 81 | 90..=94 | 554 | 555 => 4,
            103..=105 | 110..=115 | 552 | 553 => 8,
            123..=125 => 16,
            _ => 4,
        },
    }
}

/// A short name of a Metal pixel format for the `att=` column.
pub(crate) fn format_name(pixel: u32) -> String {
    let name = match pixel {
        10 => "R8",
        20 => "R16",
        25 => "R16F",
        30 => "RG8",
        53 => "R32U",
        55 => "R32F",
        60 => "RG16",
        65 => "RG16F",
        70 => "RGBA8",
        71 => "RGBA8s",
        80 => "BGRA8",
        81 => "BGRA8s",
        90 => "RGB10A2",
        92 => "RG11B10F",
        93 => "RGB9E5",
        105 => "RG32F",
        110 => "RGBA16",
        115 => "RGBA16F",
        125 => "RGBA32F",
        250 => "D16",
        252 => "D32",
        253 => "S8",
        260 => "D32S8",
        _ => return format!("f{pixel}"),
    };
    name.to_owned()
}

/// `2560x1440:RGBA16Fx4+D32S8`, `@4` after the size for MSAA.
pub(crate) fn attach_text(a: &AttachSummary) -> String {
    let mut out = format!("{}x{}", a.width, a.height);
    if a.samples > 1 {
        let _ = write!(out, "@{}", a.samples);
    }
    let mut parts: Vec<(u32, usize)> = Vec::new();
    for &pixel in a.colors.iter().filter(|&&p| p != 0) {
        match parts.last_mut() {
            Some((last, n)) if *last == pixel => *n += 1,
            _ => parts.push((pixel, 1)),
        }
    }
    let depth = if a.depth != 0 { a.depth } else { a.stencil };
    if depth != 0 {
        parts.push((depth, 1));
    }
    for (i, (pixel, n)) in parts.iter().enumerate() {
        out.push(if i == 0 { ':' } else { '+' });
        out.push_str(&format_name(*pixel));
        if *n > 1 {
            let _ = write!(out, "x{n}");
        }
    }
    out
}

/// The first 8 bytes of a shader hash (hex), as `EncoderMeta::head`.
pub(crate) fn head(hash: &str) -> u64 {
    let hex = hash.get(..16).unwrap_or(hash);
    u64::from_str_radix(hex, 16).unwrap_or_else(|_| {
        // Not hex: FNV-1a keeps distinct names apart.
        hash.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    })
}

/// The `(head, pixel)` a pass is stamped with: the primary (vertex, mesh
/// or compute) and pixel shader of the first draw or dispatch it encoded,
/// as [`head`]s; `(0, 0)` for a pass that encoded none. A draw dropped
/// before encoding (a failed indirect translation or staging) names none.
pub(crate) fn pass_stamp<'a>(mut encoded: impl Iterator<Item = (&'a str, Option<&'a str>)>) -> (u64, u64) {
    encoded.next().map_or((0, 0), |(primary, pixel)| (head(primary), pixel.map_or(0, head)))
}

// --- time ---

/// GPU ticks to `CLOCK_UPTIME_RAW` ns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Clock {
    gpu0: u64,
    ns0: u64,
    ns_per_tick: f64,
}

impl Clock {
    /// From an earlier and the latest calibration point. Points too close
    /// together (< 1 ms of ticks) or a ratio outside 1/100..100 keep the
    /// ns-tick assumption, anchored at the latest point.
    pub(crate) fn new(earlier: Option<Calibration>, latest: Calibration) -> Self {
        let ratio = earlier
            .filter(|e| latest.gpu_ticks > e.gpu_ticks.saturating_add(1_000_000) && latest.uptime_ns > e.uptime_ns)
            .map(|e| (latest.uptime_ns - e.uptime_ns) as f64 / (latest.gpu_ticks - e.gpu_ticks) as f64)
            .filter(|r| (0.01..100.0).contains(r))
            .unwrap_or(1.0);
        Self { gpu0: latest.gpu_ticks, ns0: latest.uptime_ns, ns_per_tick: ratio }
    }

    pub(crate) fn ns(&self, ticks: u64) -> u64 {
        let delta = (i128::from(ticks) - i128::from(self.gpu0)) as f64 * self.ns_per_tick;
        (i128::from(self.ns0) + delta.round() as i128).clamp(0, i128::from(u64::MAX)) as u64
    }
}

/// An encoder's sampled stretch in ns: start to end, and its vertex and
/// fragment stage lengths (render).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) vertex: u64,
    pub(crate) fragment: u64,
}

fn sample_pair(samples: &[u64], at: usize, clock: &Clock) -> Option<(u64, u64)> {
    let valid = |s: &u64| *s != COUNTER_ERROR && *s != 0;
    let start = *samples.get(at).filter(|s| valid(s))?;
    let end = *samples.get(at + 1).filter(|s| valid(s))?;
    (end >= start).then(|| (clock.ns(start), clock.ns(end)))
}

/// The span of `meta` from its samples; `None` when it was not sampled or
/// the GPU wrote no usable pair (`MTLCounterErrorValue`).
fn encoder_span(meta: &EncoderMeta, mut pair: impl FnMut(usize) -> Option<(u64, u64)>) -> Option<Span> {
    let base = meta.base? as usize;
    match meta.kind {
        Kind::Render => {
            let vertex = pair(base);
            let fragment = pair(base + 2);
            let pairs = [vertex, fragment];
            let start = pairs.iter().flatten().map(|p| p.0).min()?;
            let end = pairs.iter().flatten().map(|p| p.1).max()?;
            let len = |p: Option<(u64, u64)>| p.map_or(0, |(s, e)| e - s);
            Some(Span { start, end, vertex: len(vertex), fragment: len(fragment) })
        }
        Kind::Compute | Kind::Blit | Kind::Accel => {
            let (start, end) = pair(base)?;
            Some(Span { start, end, vertex: 0, fragment: 0 })
        }
    }
}

/// The exclusive ns of each `[start, end)` and their union: a stretch k
/// intervals cover counts 1/k to each of them, so the exclusive times sum
/// to the union. Empty intervals get 0. O(n log n).
pub(crate) fn sweep(spans: &[(u64, u64)]) -> (Vec<f64>, u64) {
    let mut events: Vec<(u64, bool, usize)> = Vec::with_capacity(spans.len() * 2);
    for (i, &(start, end)) in spans.iter().enumerate() {
        let end = end.max(start);
        // Starts sort before ends at the same time: a zero stretch.
        events.push((start, false, i));
        events.push((end, true, i));
    }
    events.sort_unstable();
    let mut exclusive = vec![0.0; spans.len()];
    let mut opened = vec![0.0; spans.len()];
    let (mut share, mut union, mut active, mut last) = (0.0f64, 0u64, 0usize, 0u64);
    for (at, is_end, i) in events {
        if active != 0 {
            let d = at - last;
            share += d as f64 / active as f64;
            union += d;
        }
        last = at;
        if is_end {
            exclusive[i] = share - opened[i];
            active -= 1;
        } else {
            opened[i] = share;
            active += 1;
        }
    }
    (exclusive, union)
}

// --- the window ---

/// What the top list groups passes by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Key {
    kind: Kind,
    class: EncoderClass,
    head: u64,
    /// The first draw's pixel shader of a render pass ([`EncoderMeta::pixel`]).
    pixel: u64,
    attach: Option<AttachSummary>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    exclusive_ns: f64,
    inclusive_ns: u64,
    vertex_ns: u64,
    fragment_ns: u64,
    count: u64,
    draws: u64,
    dispatches: u64,
    traffic: Traffic,
}

/// Where a command buffer came from: its submission serial and the frame
/// being recorded when it was committed (0 when unknown).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Origin {
    pub(crate) serial: u64,
    pub(crate) recording_frame: u64,
}

/// One sampled encoder, kept for `VICTORY_METAL_GPU_PROFILE_ALL_GROUPS`.
#[derive(Clone, Copy, Debug)]
struct EncoderRecord {
    origin: Origin,
    /// The encoder's place in its command buffer.
    ordinal: u32,
    kind: Kind,
    class: EncoderClass,
    head: u64,
    pixel: u64,
    draws: u32,
    dispatches: u32,
    helpers: u32,
}

/// Command buffers resolved since the last line, and the frames they span.
#[derive(Debug, Default)]
pub(crate) struct Window {
    frames: u64,
    cbs: u64,
    encoders: u64,
    sampled: u64,
    raw_encoders: u64,
    cb_spans: Vec<(u64, u64)>,
    gap_ns: u64,
    keys: HashMap<Key, usize>,
    entries: Vec<(Key, Entry)>,
    /// Sampled encoders: their entry and span.
    spans: Vec<(usize, Span)>,
    traffic: Traffic,
    mergeable: u64,
    calib_drift: u64,
    stale_pairs: u64,
    /// One per entry of `spans` while every encoder is listed.
    records: Option<Vec<EncoderRecord>>,
}

impl Window {
    pub(crate) fn add_frame(&mut self) {
        self.frames += 1;
    }

    pub(crate) fn frames(&self) -> u64 {
        self.frames
    }

    /// One finished command buffer.
    #[cfg(test)]
    pub(crate) fn add(&mut self, cb: &Resolved, clock: &Clock) {
        self.add_from(cb, clock, None);
    }

    /// [`Self::add`], also listing each sampled encoder with `origin`
    /// when it is `Some` (`VICTORY_METAL_GPU_PROFILE_ALL_GROUPS`).
    #[cfg(test)]
    pub(crate) fn add_from(&mut self, cb: &Resolved, clock: &Clock, origin: Option<Origin>) {
        self.add_from_ab(cb, clock, origin, None);
    }

    /// [`Self::add_from`], also recording differing `VICTORY_AB` dispatch timings into `ab_gpu`.
    pub(crate) fn add_from_ab(&mut self, cb: &Resolved, clock: &Clock, origin: Option<Origin>, mut ab_gpu: Option<&mut AbGpuTracker>) {
        self.cbs += 1;
        self.encoders += cb.encoders.len() as u64 + u64::from(cb.raw_encoders);
        self.raw_encoders += u64::from(cb.raw_encoders);
        self.mergeable += mergeable_bytes(&cb.encoders);
        let first_span = self.spans.len();
        let has_gpu_time = cb.gpu_start_ns != 0 && cb.gpu_end_ns >= cb.gpu_start_ns;
        let lower = cb.gpu_start_ns.saturating_sub(DRIFT_NS);
        let upper = cb.gpu_end_ns.saturating_add(DRIFT_NS);
        let mut stale_pairs = 0;
        for (ordinal, meta) in cb.encoders.iter().enumerate() {
            let key = Key { kind: meta.kind, class: meta.class, head: meta.head, pixel: meta.pixel, attach: meta.attach };
            let index = *self.keys.entry(key).or_insert_with(|| {
                self.entries.push((key, Entry::default()));
                self.entries.len() - 1
            });
            let entry = &mut self.entries[index].1;
            entry.count += 1;
            entry.draws += u64::from(meta.draws);
            entry.dispatches += u64::from(meta.dispatches);
            entry.traffic += meta.traffic;
            self.traffic += meta.traffic;
            // A pooled buffer can still hold a previous command buffer's samples.
            // Validate each stage independently so a good sibling stage survives.
            let span = encoder_span(meta, |at| {
                if !has_gpu_time {
                    return None;
                }
                let (start, end) = sample_pair(&cb.samples, at, clock)?;
                if start < lower || end > upper {
                    stale_pairs += 1;
                    return None;
                }
                Some((start, end))
            });
            if let Some(sample) = meta.dispatch_sample {
                let duration_ns = span.map(|span| span.end - span.start);
                tracing::info!("[vm-gpuprof-dispatch] frame={} hash={:016x} ordinal={} groups={:?} threads={:?} duration_ns={duration_ns:?}",
                    sample.frame, meta.head, sample.ordinal, sample.groups, sample.threads);
            }
            if let (Some(sample), Some(span)) = (meta.ab_sample, span)
                && let Some(ab_gpu) = ab_gpu.as_deref_mut()
            {
                ab_gpu.record(meta.head, sample, span.end - span.start);
            }
            if let Some(span) = span {
                if meta.kind == Kind::Compute && meta.class == EncoderClass::Rt {
                    crate::rt_gpu_sanitize::note_gpu_ns(span.end - span.start);
                }
                entry.inclusive_ns = entry.inclusive_ns.saturating_add(span.end - span.start);
                entry.vertex_ns = entry.vertex_ns.saturating_add(span.vertex);
                entry.fragment_ns = entry.fragment_ns.saturating_add(span.fragment);
                self.spans.push((index, span));
                // The switch is fixed for the process: records stay one per span.
                if let Some(origin) = origin {
                    self.records.get_or_insert_with(Vec::new).push(EncoderRecord {
                        origin,
                        ordinal: u32::try_from(ordinal).unwrap_or(u32::MAX),
                        kind: meta.kind,
                        class: meta.class,
                        head: meta.head,
                        pixel: meta.pixel,
                        draws: meta.draws,
                        dispatches: meta.dispatches,
                        helpers: meta.helpers,
                    });
                }
            }
        }
        let own = &self.spans[first_span..];
        self.sampled += own.len() as u64;
        if let (Some(start), Some(end)) = (own.iter().map(|s| s.1.start).min(), own.iter().map(|s| s.1.end).max()) {
            let intervals: Vec<_> = own.iter().map(|s| (s.1.start, s.1.end)).collect();
            self.gap_ns = self.gap_ns.saturating_add((end - start).saturating_sub(sweep(&intervals).1));
        }
        self.stale_pairs += stale_pairs;
        self.calib_drift += u64::from(stale_pairs != 0);
        if cb.gpu_start_ns != 0 && cb.gpu_end_ns > cb.gpu_start_ns {
            self.cb_spans.push((cb.gpu_start_ns, cb.gpu_end_ns));
        }
    }

    /// The window's lines (values per frame) and a fresh window.
    pub(crate) fn finish(&mut self, frame: u64, skipped_cbs: u64) -> Vec<String> {
        let window = std::mem::take(self);
        window.lines(frame, skipped_cbs)
    }

    fn lines(mut self, frame: u64, skipped_cbs: u64) -> Vec<String> {
        let frames = self.frames.max(1);
        let per = |v: f64| v / frames as f64;
        let ms = |ns: f64| per(ns) / 1e6;
        let mb = |bytes: u64| per(bytes as f64) / (1024.0 * 1024.0);
        let intervals: Vec<_> = self.spans.iter().map(|(_, s)| (s.start, s.end)).collect();
        let (exclusive, busy) = sweep(&intervals);
        let mut by_kind = [0.0f64; 4];
        for ((index, _), excl) in self.spans.iter().zip(&exclusive) {
            let entry = &mut self.entries[*index];
            entry.1.exclusive_ns += excl;
            by_kind[entry.0.kind as usize - 1] += excl;
        }
        // `VICTORY_METAL_CCS_MEMBERS` ranks its heads by this window's compute time.
        super::metal_ccs_hazards::members::note_costs(
            self.entries.iter().filter(|(key, _)| key.kind == Kind::Compute).map(|(key, entry)| (key.head, ms(entry.exclusive_ns))),
        );
        let inclusive: u64 = self.spans.iter().map(|(_, s)| s.end - s.start).sum();
        let span = sweep(&self.cb_spans).1;
        let overlap = if busy == 0 { 0.0 } else { inclusive as f64 / busy as f64 };
        let mut lines = Vec::with_capacity(1 + TOP);
        let mut head = String::with_capacity(512);
        let _ = write!(
            head,
            "[vm-gpuprof] frame={frame} frames={} cbs={:.1} encoders={:.1} sampled={:.1} raw={:.1} \
             union_busy_ms={:.3} span_ms={:.3} bubble_ms={:.3} gap_ms={:.3} overlap={:.3} \
             r_ms={:.3} c_ms={:.3} b_ms={:.3} a_ms={:.3} load_mb={:.2} store_mb={:.2} resolve_mb={:.2} copy_mb={:.2} \
             mergeable_mb={:.2} skipped_cbs={skipped_cbs} calib_drift={} stale_pairs={}",
            self.frames,
            per(self.cbs as f64),
            per(self.encoders as f64),
            per(self.sampled as f64),
            per(self.raw_encoders as f64),
            ms(busy as f64),
            ms(span as f64),
            ms(span.saturating_sub(busy) as f64),
            ms(self.gap_ns as f64),
            overlap,
            ms(by_kind[Kind::Render as usize - 1]),
            ms(by_kind[Kind::Compute as usize - 1]),
            ms(by_kind[Kind::Blit as usize - 1]),
            ms(by_kind[Kind::Accel as usize - 1]),
            mb(self.traffic.load),
            mb(self.traffic.store),
            mb(self.traffic.resolve),
            mb(self.traffic.copy),
            mb(self.mergeable),
            self.calib_drift,
            self.stale_pairs,
        );
        lines.push(head);
        let mut top: Vec<&(Key, Entry)> = self.entries.iter().collect();
        top.sort_by(|a, b| {
            b.1.exclusive_ns.total_cmp(&a.1.exclusive_ns).then(b.1.inclusive_ns.cmp(&a.1.inclusive_ns)).then(a.0.cmp(&b.0))
        });
        for (rank, (key, entry)) in top.into_iter().take(TOP).enumerate() {
            let mut line = format!(
                "[vm-gpuprof-top] #{} {}:{:016x} class={} ms_excl={:.3} ms_incl={:.3}",
                rank + 1,
                key.kind.letter(),
                key.head,
                key.class.key(),
                ms(entry.exclusive_ns),
                ms(entry.inclusive_ns as f64),
            );
            if key.kind == Kind::Render {
                let _ = write!(line, " vs_ms={:.3} fs_ms={:.3}", ms(entry.vertex_ns as f64), ms(entry.fragment_ns as f64));
            }
            let _ = write!(line, " n={:.1}", per(entry.count as f64));
            match key.kind {
                Kind::Render => {
                    let _ = write!(line, " draws={:.1}", per(entry.draws as f64));
                    if key.pixel != 0 {
                        let _ = write!(line, " ps={:016x}", key.pixel);
                    }
                }
                Kind::Compute => {
                    let _ = write!(line, " dispatches={:.1}", per(entry.dispatches as f64));
                }
                Kind::Blit | Kind::Accel => {}
            }
            if let Some(attach) = &key.attach {
                let _ = write!(line, " att={}", attach_text(attach));
            }
            let t = entry.traffic;
            if t.load != 0 || t.store != 0 || t.resolve != 0 {
                let _ = write!(line, " load_mb={:.2} store_mb={:.2}", mb(t.load), mb(t.store));
                if t.resolve != 0 {
                    let _ = write!(line, " resolve_mb={:.2}", mb(t.resolve));
                }
            }
            if t.copy != 0 {
                let _ = write!(line, " copy_mb={:.2}", mb(t.copy));
            }
            let _ = write!(line, " frame={frame}");
            lines.push(line);
        }
        if let Some(records) = &self.records {
            for (i, (((_, span), excl), record)) in self.spans.iter().zip(&exclusive).zip(records).enumerate() {
                lines.push(encoder_line(frame, i, record, *excl, span.end - span.start));
            }
        }
        lines
    }
}

/// One `[vm-gpuprof-enc]` line: a sampled encoder, window totals in us.
fn encoder_line(frame: u64, index: usize, record: &EncoderRecord, exclusive_ns: f64, inclusive_ns: u64) -> String {
    let mut line = format!(
        "[vm-gpuprof-enc] frame={frame} i={index} cb={} rf={} ord={} kind={} class={} head={:016x}",
        record.origin.serial, record.origin.recording_frame, record.ordinal, record.kind.letter(), class_key(record.class), record.head,
    );
    match record.kind {
        Kind::Render => {
            let _ = write!(line, " draws={}", record.draws);
            if record.pixel != 0 {
                let _ = write!(line, " ps={:016x}", record.pixel);
            }
        }
        Kind::Compute => { let _ = write!(line, " dispatches={} helpers={}", record.dispatches, record.helpers); }
        Kind::Blit | Kind::Accel => {}
    }
    let _ = write!(line, " excl_us={:.3} incl_us={:.3}", exclusive_ns / 1e3, inclusive_ns as f64 / 1e3);
    line
}

/// The `class=` of a `[vm-gpuprof-enc]` line: `other` for an encoder no
/// backend branch labelled, so it is listed rather than dropped (its `head=`
/// is the title shader when one was noted, else 0).
fn class_key(class: EncoderClass) -> &'static str {
    if class == EncoderClass::Unknown { "other" } else { class.key() }
}

/// Whether `VICTORY_METAL_GPU_PROFILE_ALL_GROUPS=1`.
#[cfg(windows)]
fn all_groups() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_PROFILE_ALL_GROUPS").is_some_and(|v| v == "1"))
}

/// `VICTORY_METAL_GPU_PROFILE_EVERY` for mode 1 (default 120, at least 1).
fn every_frames(value: Option<&str>) -> u64 {
    value.and_then(|v| v.parse().ok()).unwrap_or(CALIBRATE_FRAMES).max(1)
}

/// A hash list switch that keeps only tokens of `digits` hex digits and
/// drops the rest silently; `zero`: it drops an all-zero token too; `keep`:
/// it keeps the first that many distinct tokens in sorted order.
// Host builds read only the token rules; the warnings run on Windows.
#[cfg_attr(not(windows), allow(dead_code))]
struct HashList {
    switch: &'static str,
    digits: usize,
    what: &'static str,
    zero: bool,
    keep: Option<usize>,
}

const HASH_LISTS: [HashList; 2] = [
    HashList { switch: "VICTORY_METAL_GPU_PROFILE_DISPATCH_HASHES", digits: 16, what: "a shader hash", zero: false, keep: Some(64) },
    HashList { switch: "VICTORY_WAVE64_PAIRED_DIGESTS", digits: 32, what: "a DXBC header digest", zero: true, keep: None },
];

/// Why a token of a [`HashList`] is dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Dropped {
    Malformed,
    Zero,
    PastKeep,
}

fn is_hex(token: &str, digits: usize) -> bool {
    token.len() == digits && token.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The tokens of the comma-separated `list` that `rule` drops, each once.
fn dropped_tokens<'a>(list: &'a str, rule: &HashList) -> Vec<(&'a str, Dropped)> {
    let tokens: Vec<&str> = list.split(',').map(str::trim).filter(|token| !token.is_empty()).collect();
    let (mut valid, mut dropped): (Vec<&str>, Vec<(&str, Dropped)>) = (Vec::new(), Vec::new());
    for token in tokens {
        if !is_hex(token, rule.digits) {
            dropped.push((token, Dropped::Malformed));
        } else if rule.zero && token.bytes().all(|byte| byte == b'0') {
            dropped.push((token, Dropped::Zero));
        } else {
            valid.push(token);
        }
    }
    if let Some(keep) = rule.keep {
        valid.sort_by_key(|token| token.to_ascii_lowercase());
        valid.dedup_by_key(|token| token.to_ascii_lowercase());
        dropped.extend(valid.iter().skip(keep).map(|&token| (token, Dropped::PastKeep)));
    }
    dropped.sort_unstable();
    dropped.dedup();
    dropped
}

// --- per-hash AB GPU timing (differing shaders only) ---

/// Maximum samples retained per side per hash for exact/reservoir p50 computation.
const AB_P50_RESERVOIR: usize = 65_536;

/// Whether a compute dispatch should be isolated for `VICTORY_AB` per-hash GPU profiling.
/// Only paired programs whose two sides differ (`ab_differ == true`) are isolated; non-differing
/// programs (including `a_vs_a=true` controls), zero grids and ambient or RT-probe dispatches are
/// left untouched. Indirect dispatches are isolated too: their encoder also runs the argument
/// translation (the same on both sides), and they add 0 to `groups_a`/`groups_b`.
pub(crate) fn ab_wants_dispatch(
    ab_side: Option<u8>,
    ab_differ: bool,
    zero_grid: bool,
    has_ambient: bool,
    has_rt_probe: bool,
) -> bool {
    ab_side.is_some() && ab_differ && !zero_grid && !has_ambient && !has_rt_probe
}

#[derive(Clone, Debug, Default)]
struct AbSideStats {
    n: u64,
    ns_sum: u64,
    groups: u64,
    samples_ns: Vec<u64>,
}

impl AbSideStats {
    fn add(&mut self, duration_ns: u64, groups: u64) {
        self.n = self.n.saturating_add(1);
        self.ns_sum = self.ns_sum.saturating_add(duration_ns);
        self.groups = self.groups.saturating_add(groups);
        if self.samples_ns.len() < AB_P50_RESERVOIR {
            self.samples_ns.push(duration_ns);
        } else {
            // Deterministic reservoir replacement so memory stays bounded on very long runs.
            let mut z = self.n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let slot = (z ^ (z >> 31)) % self.n;
            if (slot as usize) < self.samples_ns.len() {
                self.samples_ns[slot as usize] = duration_ns;
            }
        }
    }

    fn p50_us(&self) -> f64 {
        if self.samples_ns.is_empty() {
            return 0.0;
        }
        let mut sorted = self.samples_ns.clone();
        sorted.sort_unstable();
        let mid = sorted.len() / 2;
        let ns = if sorted.len() % 2 == 1 {
            sorted[mid] as f64
        } else {
            (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
        };
        ns / 1e3
    }
}

/// Cumulative per-hash, per-side GPU timing for differing `VICTORY_AB` compute shaders.
#[derive(Clone, Debug, Default)]
pub(crate) struct AbGpuTracker {
    by_hash: HashMap<u64, [AbSideStats; 2]>,
}

impl AbGpuTracker {
    pub(crate) fn record(&mut self, hash: u64, sample: AbDispatchSample, duration_ns: u64) {
        let entry = self.by_hash.entry(hash).or_default();
        entry[usize::from(sample.side & 1)].add(duration_ns, sample.groups);
    }

    pub(crate) fn lines(&self) -> Vec<String> {
        if self.by_hash.is_empty() {
            return Vec::new();
        }
        let mut items: Vec<(u64, &[AbSideStats; 2])> = self.by_hash.iter().map(|(&h, s)| (h, s)).collect();
        items.sort_by(|(ha, sa), (hb, sb)| {
            let ta = sa[0].ns_sum.saturating_add(sa[1].ns_sum);
            let tb = sb[0].ns_sum.saturating_add(sb[1].ns_sum);
            tb.cmp(&ta).then_with(|| ha.cmp(hb))
        });
        let mut out = Vec::with_capacity(items.len() + 1);
        let (mut total_a_n, mut total_a_ns, mut total_b_n, mut total_b_ns) = (0u64, 0u64, 0u64, 0u64);
        for (hash, [a, b]) in items {
            total_a_n = total_a_n.saturating_add(a.n);
            total_a_ns = total_a_ns.saturating_add(a.ns_sum);
            total_b_n = total_b_n.saturating_add(b.n);
            total_b_ns = total_b_ns.saturating_add(b.ns_sum);
            out.push(format!(
                "[vm-ab-gpu] hash={hash:016x} a_n={} a_us_sum={:.3} a_us_p50={:.3} b_n={} b_us_sum={:.3} b_us_p50={:.3} groups_a={} groups_b={}",
                a.n,
                a.ns_sum as f64 / 1e3,
                a.p50_us(),
                b.n,
                b.ns_sum as f64 / 1e3,
                b.p50_us(),
                a.groups,
                b.groups,
            ));
        }
        out.push(format!(
            "[vm-ab-gpu-total] a_n={total_a_n} a_us={:.3} b_n={total_b_n} b_us={:.3}",
            total_a_ns as f64 / 1e3,
            total_b_ns as f64 / 1e3,
        ));
        out
    }
}

// --- the process-wide profile (Windows backend) ---

#[cfg(windows)]
pub(crate) use live::{
    claim_ab_dispatch, claim_dispatch, completed, enable, flush, frame, mark, note, note_ab_dispatch, note_copy, note_dispatch,
    note_helpers, note_kept_copies, note_render, note_sanitize, note_title, scope, wants_dispatch,
};

#[cfg(windows)]
mod live {
    use std::sync::{Mutex, OnceLock};
    use std::sync::atomic::{AtomicU32, Ordering};

    use victory_metal::gpu_profile::{self as vm, AbDispatchSample, AttachSummary, Calibration, DispatchSample, EncoderClass, Mode};
    use victory_metal::render::RenderPassDesc;
    use victory_metal::{CommandBuffer, Device};

    use super::{AbGpuTracker, Attachment, Clock, Window};
    use crate::backend::metal_texture::MetalTexture;
    use crate::backend::metal::{ComputeGrid, MetalCmd};

    struct DispatchSelection {
        hash: String,
        claimed: AtomicU32,
        limit: u32,
    }

    fn dispatch_selection(cmd: &MetalCmd) -> Option<&'static DispatchSelection> {
        static SELECTED: OnceLock<Vec<DispatchSelection>> = OnceLock::new();
        // Helper dispatches follow in the same encoder: the timing would not be the title's alone.
        if !matches!(cmd.grid, ComputeGrid::Direct(groups) if !groups.contains(&0)) || cmd.ambient.is_some() || cmd.rt_probe.is_some() {
            return None;
        }
        SELECTED.get_or_init(|| {
            let hashes = std::env::var("VICTORY_METAL_GPU_PROFILE_DISPATCH_HASHES").unwrap_or_default();
            let limit = std::env::var("VICTORY_METAL_GPU_PROFILE_DISPATCH_LIMIT").ok()
                .and_then(|value| value.parse::<u32>().ok()).unwrap_or(32).min(256);
            let mut hashes: Vec<_> = hashes.split(',').map(str::trim)
                .filter(|hash| super::is_hex(hash, super::HASH_LISTS[0].digits))
                .map(str::to_ascii_lowercase).collect();
            hashes.sort_unstable();
            hashes.dedup();
            hashes.into_iter().take(super::HASH_LISTS[0].keep.unwrap_or(usize::MAX))
                .map(|hash| DispatchSelection { hash, claimed: AtomicU32::new(0), limit })
                .collect()
        }).iter().find(|selection| selection.hash.eq_ignore_ascii_case(&cmd.shader.hash)
            && selection.claimed.load(Ordering::Relaxed) < selection.limit)
    }

    fn wants_ab_dispatch(cmd: &MetalCmd) -> bool {
        super::ab_wants_dispatch(
            cmd.pso.ab_side,
            cmd.pso.ab_differ,
            matches!(cmd.grid, ComputeGrid::Direct(groups) if groups.contains(&0)),
            cmd.ambient.is_some(),
            cmd.rt_probe.is_some(),
        )
    }

    pub(crate) fn wants_dispatch(cb: &CommandBuffer, cmd: &MetalCmd) -> bool {
        cb.has_gpu_profile() && (dispatch_selection(cmd).is_some() || wants_ab_dispatch(cmd))
    }

    pub(crate) fn claim_ab_dispatch(cb: &CommandBuffer, cmd: &MetalCmd) -> Option<AbDispatchSample> {
        if !cb.has_gpu_profile() || !wants_ab_dispatch(cmd) {
            return None;
        }
        let side = cmd.pso.ab_side?;
        let groups = match cmd.grid {
            ComputeGrid::Direct([x, y, z]) => u64::from(x).saturating_mul(u64::from(y)).saturating_mul(u64::from(z)),
            ComputeGrid::Indirect { .. } => 0,
        };
        Some(AbDispatchSample { side, groups })
    }

    pub(crate) fn note_ab_dispatch(cb: &CommandBuffer, mark: Option<usize>, sample: AbDispatchSample) {
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Compute && m.dispatches == 1 {
                m.ab_sample = Some(sample);
            }
        });
    }

    pub(crate) fn claim_dispatch(cb: &CommandBuffer, cmd: &MetalCmd, frame: u64) -> Option<DispatchSample> {
        if !cb.has_gpu_profile() { return None; }
        let ComputeGrid::Direct(groups) = cmd.grid else { return None; };
        let selection = dispatch_selection(cmd)?;
        let ordinal = selection.claimed.try_update(Ordering::Relaxed, Ordering::Relaxed,
            |claimed| (claimed < selection.limit).then_some(claimed + 1)).ok()? + 1;
        let threads = cmd.pso.threadgroup;
        tracing::info!("[vm-gpuprof-dispatch-claim] frame={frame} hash={} ordinal={ordinal} groups={groups:?} threads={threads:?}", cmd.shader.hash);
        Some(DispatchSample { frame, ordinal, groups, threads })
    }

    pub(crate) fn note_dispatch(cb: &CommandBuffer, mark: Option<usize>, sample: DispatchSample) {
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Compute && m.dispatches == 1 {
                m.dispatch_sample = Some(sample);
            }
        });
    }


    #[derive(Default)]
    struct State {
        window: Window,
        ab_gpu: AbGpuTracker,
        first: Option<Calibration>,
        latest: Option<Calibration>,
        clock: Option<Clock>,
        calibrated_at: u64,
    }

    fn state() -> std::sync::MutexGuard<'static, State> {
        static STATE: OnceLock<Mutex<State>> = OnceLock::new();
        STATE.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
    }

    fn every() -> u64 {
        static EVERY: OnceLock<u64> = OnceLock::new();
        *EVERY.get_or_init(|| match vm::configured() {
            Some(Mode::EveryFrame) => 1,
            _ => super::every_frames(std::env::var("VICTORY_METAL_GPU_PROFILE_EVERY").ok().as_deref()),
        })
    }

    impl State {
        /// A new calibration point; the clock from it and the one before.
        fn calibrate(&mut self, frame: u64) {
            let Some(point) = vm::calibrate() else { return };
            let earlier = self.latest.or(self.first);
            self.first.get_or_insert(point);
            self.latest = Some(point);
            self.clock = Some(Clock::new(earlier, point));
            self.calibrated_at = frame;
        }
    }

    /// Profiles `cb` when `VICTORY_METAL_GPU_PROFILE` is on (before its
    /// first encoder); off, one cached check.
    pub(crate) fn enable(cb: &mut CommandBuffer, device: &Device) {
        if vm::configured().is_some() {
            cb.enable_gpu_profile(device);
        }
    }

    /// A finished command buffer (completion worker): its samples into the
    /// window. `serial` and `recording_frame` label its encoders in the
    /// `VICTORY_METAL_GPU_PROFILE_ALL_GROUPS` list.
    pub(crate) fn completed(cb: &CommandBuffer, serial: u64, recording_frame: u64) {
        if !cb.has_gpu_profile() {
            return;
        }
        let Some(resolved) = cb.take_gpu_profile() else { return };
        if crate::ab::active() && resolved.gpu_start_ns != 0 && resolved.gpu_end_ns > resolved.gpu_start_ns {
            crate::ab::note_gpu_span(resolved.gpu_start_ns, resolved.gpu_end_ns);
        }
        let mut state = state();
        if state.clock.is_none() {
            state.calibrate(0);
        }
        let clock = state.clock.unwrap_or(Clock { gpu0: 0, ns0: 0, ns_per_tick: 1.0 });
        let origin = super::all_groups().then_some(super::Origin { serial, recording_frame });
        let State { window, ab_gpu, .. } = &mut *state;
        window.add_from_ab(&resolved, &clock, origin, Some(ab_gpu));
    }

    /// Warns once per process about each token the [`super::HASH_LISTS`] drop.
    fn warn_dropped_hash_tokens() {
        for rule in &super::HASH_LISTS {
            let Ok(list) = std::env::var(rule.switch) else { continue };
            let (switch, digits, what) = (rule.switch, rule.digits, rule.what);
            for (token, why) in super::dropped_tokens(&list, rule) {
                match why {
                    super::Dropped::Malformed => tracing::warn!(switch, token, digits, "hash list token dropped: {what} is exactly {digits} hex digits"),
                    super::Dropped::Zero => tracing::warn!(switch, token, "hash list token dropped: an all-zero {what} is never selected"),
                    super::Dropped::PastKeep => tracing::warn!(switch, token, keep = rule.keep,
                        "hash list token dropped: past the first {} distinct (sorted) tokens", rule.keep.unwrap_or(0)),
                }
            }
        }
    }

    /// The title's present `frame`: logs the window when it is complete
    /// (the first one checks the hash lists).
    pub(crate) fn frame(frame: u64) {
        static CHECKED: std::sync::Once = std::sync::Once::new();
        CHECKED.call_once(warn_dropped_hash_tokens);
        if vm::configured().is_none() {
            return;
        }
        let (mut lines, ab_gpu) = {
            let mut state = state();
            state.window.add_frame();
            if state.window.frames() < every() {
                return;
            }
            if frame.saturating_sub(state.calibrated_at) >= super::CALIBRATE_FRAMES || state.latest.is_none() {
                state.calibrate(frame);
            }
            // (a copy: the p50 sorts run after the lock the completion worker takes is dropped)
            let ab_gpu = state.ab_gpu.clone();
            (state.window.finish(frame, vm::take_skipped_cbs()), ab_gpu)
        };
        lines.extend(ab_gpu.lines());
        for line in lines {
            tracing::info!("{line}");
        }
    }

    /// Run-end flush: emits final `[vm-ab-gpu]` and `[vm-ab-gpu-total]` lines if any differing
    /// `VICTORY_AB` compute dispatches were profiled.
    pub(crate) fn flush() {
        if vm::configured().is_none() {
            return;
        }
        let ab_gpu = state().ab_gpu.clone();
        for line in ab_gpu.lines() {
            tracing::info!("{line}");
        }
    }

    /// Sets `class` on the encoders `cb` makes until the guard drops, unless
    /// a nested guard set theirs first.
    #[must_use]
    pub(crate) struct Scope<'a> {
        cb: &'a CommandBuffer,
        mark: Option<usize>,
        class: EncoderClass,
    }

    pub(crate) fn scope(cb: &CommandBuffer, class: EncoderClass) -> Scope<'_> {
        Scope { cb, mark: cb.gpu_profile_mark(), class }
    }

    impl Drop for Scope<'_> {
        fn drop(&mut self) {
            note(self.cb, self.mark, self.class);
        }
    }

    /// Encoders `cb` noted so far, for the `note*` calls; `None` (and no
    /// lock) without a profile.
    pub(crate) fn mark(cb: &CommandBuffer) -> Option<usize> {
        cb.gpu_profile_mark()
    }

    /// Sets `class` on the encoders made since `mark` that have none yet.
    pub(crate) fn note(cb: &CommandBuffer, mark: Option<usize>, class: EncoderClass) {
        cb.gpu_profile_annotate(mark, |m| {
            if m.class == EncoderClass::Unknown {
                m.class = class;
            }
        });
    }

    /// Adds the `bytes` copied (only asked with a profile) to the blit
    /// encoders made since `mark`, as `class`.
    pub(crate) fn note_copy(cb: &CommandBuffer, mark: Option<usize>, class: EncoderClass, bytes: impl FnOnce() -> u64) {
        if mark.is_none() {
            return;
        }
        let mut left = Some(bytes());
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Blit && m.class == EncoderClass::Unknown {
                m.class = class;
                // One copy run is one encoder: the bytes go to the first.
                m.traffic.copy += left.take().unwrap_or(0);
            }
        });
    }

    /// Adds the `bytes` (only asked with a profile) of the buffer copies a
    /// title compute encoder made since `mark` kept in place of their blit
    /// (`VICTORY_METAL_COPY_BUFFER_IN_CS`) to that encoder's copy traffic,
    /// as [`note_copy`] did for the blit.
    pub(crate) fn note_kept_copies(cb: &CommandBuffer, mark: Option<usize>, bytes: impl FnOnce() -> u64) {
        if mark.is_none() {
            return;
        }
        let mut left = Some(bytes()).filter(|&bytes| bytes != 0);
        if left.is_none() {
            return;
        }
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Compute {
                // One title pass is one compute encoder: the bytes go to the first.
                m.traffic.copy += left.take().unwrap_or(0);
            }
        });
    }

    /// Marks the encoders made since `mark` as the title's pass stamped
    /// `(head, pixel)` ([`super::pass_stamp`]; `class`: `Title`, or
    /// `Attachmentless` for a render pass without attachments), with its
    /// draws or dispatches.
    pub(crate) fn note_title(
        cb: &CommandBuffer,
        mark: Option<usize>,
        class: EncoderClass,
        (head, pixel): (u64, u64),
        draws: usize,
        dispatches: usize,
    ) {
        if mark.is_none() {
            return;
        }
        cb.gpu_profile_annotate(mark, |m| {
            m.class = class;
            m.head = head;
            m.pixel = pixel;
            m.draws = draws as u32;
            m.dispatches = dispatches as u32;
        });
    }

    /// Marks the sanitize compute encoder made since `mark` with its class and
    /// dispatch count so GPU timestamps resolve into `[vm-rt-gpu-sanitize]`.
    pub(crate) fn note_sanitize(cb: &CommandBuffer, mark: Option<usize>, dispatches: u64) {
        if mark.is_none() {
            return;
        }
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Compute {
                m.class = EncoderClass::Rt;
                m.dispatches = u32::try_from(dispatches).unwrap_or(u32::MAX);
            }
        });
    }

    /// Sets the backend dispatches of the compute encoders made since `mark`
    /// beside their title's own (translations, helpers, the no-op probe).
    pub(crate) fn note_helpers(cb: &CommandBuffer, mark: Option<usize>, helpers: u64) {
        if mark.is_none() {
            return;
        }
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Compute {
                m.helpers = u32::try_from(helpers).unwrap_or(u32::MAX);
            }
        });
    }

    /// Notes the attachments and modelled traffic of the render pass `pass`
    /// on the encoders made since `mark`; `textures` hold its attachments.
    pub(crate) fn note_render(cb: &CommandBuffer, mark: Option<usize>, pass: &RenderPassDesc, textures: &[&MetalTexture]) {
        if mark.is_none() {
            return;
        }
        let (summary, attachments) = render_attachments(pass, textures);
        let (traffic, planes) = super::pass_traffic(&attachments);
        cb.gpu_profile_annotate(mark, |m| {
            if m.kind == vm::Kind::Render {
                m.attach = Some(summary);
                m.traffic = traffic;
                m.planes.clone_from(&planes);
            }
        });
    }

    fn render_attachments(pass: &RenderPassDesc, textures: &[&MetalTexture]) -> (AttachSummary, Vec<Attachment>) {
        // A color attachment may be a texture's render target twin view; its
        // plane is the texture's.
        let find = |handle| textures.iter().find(|t| t.is_attachment(handle));
        let mut summary = AttachSummary {
            width: pass.width,
            height: pass.height,
            samples: pass.sample_count,
            ..AttachSummary::default()
        };
        let mut attachments = Vec::new();
        let mut plane = |handle, level: u16, slice: u16, aspect: u8, load: u32, store: u32| -> u32 {
            let Some(texture) = find(handle) else { return 0 };
            let pixel = texture.pixel.0;
            attachments.push(Attachment {
                plane: vm::PlaneKey { texture: texture.texture.handle(), level, slice, aspect },
                load_action: load,
                store_action: store,
                width: texture.desc.width as u32,
                height: texture.desc.height,
                samples: texture.desc.sample_count.max(1) as u8,
                bytes: super::plane_bytes(pixel, aspect),
                // Inline color resolves require matching source and destination formats.
                resolve_bytes: if aspect == super::COLOR { super::plane_bytes(pixel, aspect) } else { 0 },
            });
            pixel
        };
        for (slot, color) in pass.colors.iter().enumerate().take(8) {
            if let Some(c) = color {
                summary.colors[slot] =
                    plane(c.texture, c.level, c.slice, super::COLOR, c.load_action.0, c.store_action.0);
            }
        }
        if let Some(d) = &pass.depth {
            summary.depth = plane(d.texture, d.level, d.slice, super::DEPTH, d.load_action.0, d.store_action.0);
        }
        if let Some(s) = &pass.stencil {
            summary.stencil = plane(s.texture, s.level, s.slice, super::STENCIL, s.load_action.0, s.store_action.0);
        }
        (summary, attachments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_copy_bytes_count_each_leg_without_row_padding() {
        assert_eq!(depth_copy_bytes(853, 480, 1, false), [409_440, 409_440]); // stencil
        assert_eq!(depth_copy_bytes(853, 480, 2, false), [818_880, 818_880]); // Depth16
        assert_eq!(depth_copy_bytes(853, 480, 4, false), [1_637_760, 1_637_760]); // Depth32
        assert_eq!(depth_copy_bytes(853, 480, 4, true), [1_637_760, 818_880]); // packed
    }

    fn ns_clock() -> Clock {
        Clock::new(None, Calibration { cpu_ns: 0, gpu_ticks: 0, uptime_ns: 0 })
    }

    #[test]
    fn sweep_line_exclusive_sums_to_union() {
        // Overlap, nesting, a touch, an empty interval and a gap.
        let spans = [(0, 10), (5, 15), (20, 40), (25, 30), (40, 50), (60, 60), (70, 80)];
        let (exclusive, union) = sweep(&spans);
        assert_eq!(union, 15 + 30 + 10);
        let sum: f64 = exclusive.iter().sum();
        assert!((sum - union as f64).abs() < 1e-9, "{sum} vs {union}");
        // (0,10): 5 alone + 5 shared; (5,15): 5 shared + 5 alone.
        assert_eq!(exclusive[0], 7.5);
        assert_eq!(exclusive[1], 7.5);
        // (20,40) holds (25,30): 15 alone + 5 shared.
        assert_eq!(exclusive[2], 17.5);
        assert_eq!(exclusive[3], 2.5);
        assert_eq!(exclusive[4], 10.0);
        assert_eq!(exclusive[5], 0.0);
        assert_eq!(exclusive[6], 10.0);
        assert_eq!(sweep(&[]), (Vec::new(), 0));
        // Three identical intervals split evenly.
        let (thirds, union) = sweep(&[(0, 9), (0, 9), (0, 9)]);
        assert_eq!(union, 9);
        assert!(thirds.iter().all(|t| (*t - 3.0).abs() < 1e-9));
    }

    #[test]
    fn calibration_maps_ticks_to_ns_with_offset() {
        let a = Calibration { cpu_ns: 1_000, gpu_ticks: 10_000_000, uptime_ns: 5_000_000_000 };
        // 24 MHz-style ticks: 1 tick = 41.666.. ns.
        let b = Calibration { cpu_ns: 2_000, gpu_ticks: 10_000_000 + 24_000_000, uptime_ns: 6_000_000_000 };
        let clock = Clock::new(Some(a), b);
        assert_eq!(clock.ns(b.gpu_ticks), b.uptime_ns);
        assert_eq!(clock.ns(a.gpu_ticks), a.uptime_ns);
        assert_eq!(clock.ns(b.gpu_ticks + 24), b.uptime_ns + 1_000);
        // One point: ns ticks, offset to the uptime clock.
        let single = Clock::new(None, a);
        assert_eq!(single.ns(a.gpu_ticks + 123), a.uptime_ns + 123);
        assert_eq!(single.ns(a.gpu_ticks - 7), a.uptime_ns - 7);
        // Points too close or a wild ratio keep 1 ns per tick.
        let close = Calibration { gpu_ticks: a.gpu_ticks + 10, uptime_ns: a.uptime_ns + 1_000_000, ..a };
        assert_eq!(Clock::new(Some(a), close).ns_per_tick, 1.0);
        let wild = Calibration { gpu_ticks: a.gpu_ticks + 2_000_000, uptime_ns: a.uptime_ns + 1, ..a };
        assert_eq!(Clock::new(Some(a), wild).ns_per_tick, 1.0);
    }

    #[test]
    fn spans_skip_error_samples_and_split_render_stages() {
        let render = EncoderMeta { kind: Kind::Render, base: Some(0), ..EncoderMeta::default() };
        let clock = ns_clock();
        let span = |meta: &EncoderMeta, samples: &[u64]| encoder_span(meta, |at| sample_pair(samples, at, &clock));
        let samples = [100, 140, 120, 200];
        assert_eq!(span(&render, &samples), Some(Span { start: 100, end: 200, vertex: 40, fragment: 80 }));
        // No vertex samples: the fragment pair alone.
        let samples = [COUNTER_ERROR, COUNTER_ERROR, 120, 200];
        assert_eq!(span(&render, &samples), Some(Span { start: 120, end: 200, vertex: 0, fragment: 80 }));
        assert_eq!(span(&render, &[COUNTER_ERROR; 4]), None);
        let blit = EncoderMeta { kind: Kind::Blit, base: Some(4), ..EncoderMeta::default() };
        assert_eq!(span(&blit, &[0, 0, 0, 0, 300, 350]), Some(Span { start: 300, end: 350, ..Span::default() }));
        // Reversed or zero samples are unusable.
        assert_eq!(span(&blit, &[0, 0, 0, 0, 350, 300]), None);
        assert_eq!(span(&blit, &[0, 0, 0, 0, 0, 300]), None);
        let unsampled = EncoderMeta { kind: Kind::Compute, base: None, ..EncoderMeta::default() };
        assert_eq!(span(&unsampled, &[1, 2]), None);
        // Out of range.
        assert_eq!(span(&blit, &[1, 2]), None);
    }

    fn color(texture: u64, pixel: u32, load: u32, store: u32) -> Attachment {
        Attachment {
            plane: PlaneKey { texture, level: 0, slice: 0, aspect: COLOR },
            load_action: load,
            store_action: store,
            width: 2560,
            height: 1440,
            samples: 1,
            bytes: plane_bytes(pixel, COLOR),
            resolve_bytes: 0,
        }
    }

    #[test]
    fn pass_traffic_counts_load_store_resolve_by_action() {
        const PIXELS: u64 = 2560 * 1440;
        // RGBA16F: loaded and stored; cleared and stored; loaded, not stored.
        let (t, planes) = pass_traffic(&[color(1, 115, LOAD, STORE), color(2, 115, 2, STORE), color(3, 115, LOAD, 0)]);
        assert_eq!(t, Traffic { load: 2 * PIXELS * 8, store: 2 * PIXELS * 8, resolve: 0, copy: 0 });
        assert_eq!(planes.len(), 3);
        // D32S8: depth 4 and stencil 1 byte planes, DontCare stencil store.
        let depth = Attachment {
            plane: PlaneKey { texture: 9, aspect: DEPTH, ..PlaneKey::default() },
            bytes: plane_bytes(260, DEPTH),
            ..color(9, 260, LOAD, STORE)
        };
        let stencil = Attachment {
            plane: PlaneKey { texture: 9, aspect: STENCIL, ..PlaneKey::default() },
            bytes: plane_bytes(260, STENCIL),
            ..color(9, 260, LOAD, 0)
        };
        let (t, _) = pass_traffic(&[depth, stencil]);
        assert_eq!(t.load, PIXELS * 5);
        assert_eq!(t.store, PIXELS * 4);
        // MSAA 4x RGBA8 resolved into a single-sample RGBA8: store all
        // samples and the resolve, or the resolve alone.
        let msaa = Attachment { samples: 4, resolve_bytes: 4, ..color(5, 70, 0, STORE_AND_MULTISAMPLE_RESOLVE) };
        let (t, _) = pass_traffic(&[msaa]);
        assert_eq!((t.load, t.store, t.resolve), (0, PIXELS * 4 * 4, PIXELS * 4));
        let (t, planes) = pass_traffic(&[Attachment { store_action: MULTISAMPLE_RESOLVE, ..msaa }]);
        assert_eq!((t.store, t.resolve), (0, PIXELS * 4));
        assert!(planes.is_empty(), "a resolve-only plane is neither loaded nor stored");
        // Mip 2 of a 2560x1440 R32F.
        let mip = Attachment { plane: PlaneKey { level: 2, ..PlaneKey::default() }, ..color(6, 55, LOAD, STORE) };
        let (t, _) = pass_traffic(&[mip]);
        assert_eq!(t.load, 640 * 360 * 4);
        // Mips past 1x1 stay one pixel.
        let tiny = Attachment { plane: PlaneKey { level: 40, ..PlaneKey::default() }, ..color(6, 55, LOAD, 0) };
        assert_eq!(pass_traffic(&[tiny]).0.load, 4);
    }

    #[test]
    fn plane_bytes_know_the_render_target_formats() {
        for (pixel, bytes) in [(70, 4), (80, 4), (115, 8), (125, 16), (25, 2), (55, 4), (92, 4), (105, 8), (10, 1)] {
            assert_eq!(plane_bytes(pixel, COLOR), bytes, "format {pixel}");
        }
        assert_eq!((plane_bytes(252, DEPTH), plane_bytes(252, STENCIL)), (4, 0));
        assert_eq!((plane_bytes(260, DEPTH), plane_bytes(260, STENCIL)), (4, 1));
        assert_eq!((plane_bytes(250, DEPTH), plane_bytes(253, STENCIL), plane_bytes(253, DEPTH)), (2, 1, 0));
        assert_eq!(plane_bytes(9999, COLOR), 4);
    }

    fn render_pass(planes: &[(u64, u64, u64)]) -> EncoderMeta {
        EncoderMeta {
            kind: Kind::Render,
            planes: planes
                .iter()
                .map(|&(texture, load, store)| PlaneUse { plane: PlaneKey { texture, ..PlaneKey::default() }, load, store })
                .collect(),
            ..EncoderMeta::default()
        }
    }

    #[test]
    fn avoidable_store_load_pairs() {
        let a = render_pass(&[(1, 0, 100), (2, 50, 50)]);
        let b = render_pass(&[(1, 100, 100), (2, 0, 50), (3, 30, 0)]);
        // 1: stored then loaded (100 + 100); 2: not loaded by b; 3: not stored by a.
        assert_eq!(mergeable_bytes(&[a.clone(), b.clone()]), 200);
        // A compute pass in between breaks the pair.
        let compute = EncoderMeta { kind: Kind::Compute, ..EncoderMeta::default() };
        assert_eq!(mergeable_bytes(&[a.clone(), compute, b.clone()]), 0);
        // Only adjacent passes pair: b with c too.
        let c = render_pass(&[(1, 100, 0)]);
        assert_eq!(mergeable_bytes(&[a, b, c]), 200 + 200);
        assert_eq!(mergeable_bytes(&[]), 0);
    }

    fn resolved(start: u64, end: u64, encoders: Vec<EncoderMeta>, samples: Vec<u64>, raw: u32) -> Resolved {
        Resolved { gpu_start_ns: start, gpu_end_ns: end, samples, encoders, raw_encoders: raw }
    }

    #[test]
    fn bubble_is_span_minus_union() {
        let clock = ns_clock();
        let meta = |kind, base, head| EncoderMeta { kind, base: Some(base), head, class: EncoderClass::Title, ..EncoderMeta::default() };
        let us = |v: u64| v * 1_000;
        let mut window = Window::default();
        // CB 1 runs 1000..2000 us: a render 1100..1300 (vertex 1100..1200,
        // fragment 1150..1300) and a compute 1500..1600; 1300..1500 is idle
        // between them, and one raw encoder went unsampled.
        window.add(
            &resolved(us(1_000), us(2_000), vec![meta(Kind::Render, 0, 0xaa), meta(Kind::Compute, 4, 0xbb)],
                [1_100, 1_200, 1_150, 1_300, 1_500, 1_600].map(us).to_vec(), 1),
            &clock,
        );
        // CB 2 runs 3000..3500 with two overlapping blits 3000..3400 and 3200..3500.
        window.add(
            &resolved(us(3_000), us(3_500), vec![meta(Kind::Blit, 0, 0xcc), meta(Kind::Blit, 2, 0xcc)],
                [3_000, 3_400, 3_200, 3_500].map(us).to_vec(), 0),
            &clock,
        );
        window.add_frame();
        let lines = window.finish(7, 3);
        let head = &lines[0];
        assert!(head.starts_with("[vm-gpuprof] "));
        // Busy 200 + 100 + 500 us of a 1000 + 500 us span; the CB 1 gap is 200.
        // Inclusive 200 + 100 + 400 + 300 over busy 800: overlap 1.25.
        for field in ["frame=7", "frames=1", "cbs=2.0", "encoders=5.0", "sampled=4.0", "raw=1.0", "union_busy_ms=0.800",
            "span_ms=1.500", "bubble_ms=0.700", "gap_ms=0.200", "overlap=1.250", "r_ms=0.200", "c_ms=0.100", "b_ms=0.500",
            "skipped_cbs=3", "calib_drift=0"]
        {
            assert!(head.split(' ').any(|f| f == field), "{field} in {head}");
        }
        assert_eq!(lines.len(), 1 + 3);
        assert!(lines[1].starts_with("[vm-gpuprof-top] #1 b:00000000000000cc class=Title ms_excl=0.500 ms_incl=0.700 n=2.0"),
            "the most exclusive time first: {}", lines[1]);
        assert!(lines[2].starts_with("[vm-gpuprof-top] #2 r:00000000000000aa class=Title ms_excl=0.200 ms_incl=0.200 \
            vs_ms=0.100 fs_ms=0.150 n=1.0 draws=0.0"), "{}", lines[2]);
        assert!(lines[3].contains("c:00000000000000bb") && lines[3].contains(" dispatches=0.0"), "{}", lines[3]);
        // Finishing starts a fresh window.
        assert_eq!((window.frames(), window.cbs, window.spans.len()), (0, 0, 0));
    }

    /// Acceleration structure encoders are their own kind: `a_ms` and
    /// `a:` lines, class as the scope set it.
    #[test]
    fn accel_encoders_have_their_own_column() {
        let clock = ns_clock();
        let us = |v: u64| v * 1_000;
        let mut window = Window::default();
        let accel = |base| EncoderMeta { kind: Kind::Accel, base: Some(base), class: EncoderClass::Rt, ..EncoderMeta::default() };
        window.add(
            &resolved(us(1_000), us(2_000), vec![accel(0), accel(2)], [1_000, 1_300, 1_400, 1_500].map(us).to_vec(), 0),
            &clock,
        );
        window.add_frame();
        let lines = window.finish(9, 0);
        for field in ["a_ms=0.400", "b_ms=0.000", "c_ms=0.000", "r_ms=0.000", "sampled=2.0"] {
            assert!(lines[0].split(' ').any(|f| f == field), "{field} in {}", lines[0]);
        }
        assert!(lines[1].starts_with("[vm-gpuprof-top] #1 a:0000000000000000 class=Rt ms_excl=0.400 ms_incl=0.400 n=2.0"), "{}", lines[1]);
    }

    #[test]
    fn all_groups_lists_every_sampled_encoder_with_its_exclusive_share() {
        let clock = ns_clock();
        let us = |v: u64| v * 1_000;
        let meta = |kind, base, head, dispatches, helpers| EncoderMeta {
            kind, base: Some(base), head, dispatches, helpers, class: EncoderClass::Title, ..EncoderMeta::default()
        };
        let mut window = Window::default();
        // Two computes overlapping 1100..1300 and 1200..1400, an unsampled one, and a render 1500..1600.
        let metas = vec![meta(Kind::Compute, 0, 0xaa, 3, 2), meta(Kind::Compute, 2, 0xbb, 1, 0),
            EncoderMeta { kind: Kind::Compute, ..EncoderMeta::default() }, meta(Kind::Render, 4, 0xcc, 0, 0)];
        let samples = [1_100, 1_300, 1_200, 1_400, 1_500, 1_550, 1_520, 1_600].map(us).to_vec();
        window.add_from(&resolved(us(1_000), us(2_000), metas, samples, 0), &clock, Some(Origin { serial: 42, recording_frame: 9 }));
        window.add_frame();
        window.add_frame();
        let lines = window.finish(10, 0);
        let encoders: Vec<_> = lines.iter().filter(|line| line.starts_with("[vm-gpuprof-enc] ")).collect();
        assert_eq!(encoders.len(), 3, "{lines:?}");
        assert_eq!(encoders[0].as_str(), "[vm-gpuprof-enc] frame=10 i=0 cb=42 rf=9 ord=0 kind=c class=Title \
            head=00000000000000aa dispatches=3 helpers=2 excl_us=150.000 incl_us=200.000");
        assert!(encoders[1].contains(" ord=1 ") && encoders[1].contains(" excl_us=150.000 "), "{}", encoders[1]);
        assert!(encoders[2].contains(" ord=3 kind=r ") && encoders[2].contains(" excl_us=100.000 "), "{}", encoders[2]);
        // Per kind the exclusive shares sum to the c_ms / r_ms column times frames.
        assert!(lines[0].split(' ').any(|f| f == "c_ms=0.150") && lines[0].split(' ').any(|f| f == "r_ms=0.050"), "{}", lines[0]);
        // Without an origin nothing is listed.
        let mut plain = Window::default();
        plain.add(&resolved(1, 1_000, vec![meta(Kind::Compute, 0, 1, 1, 0)], vec![10, 20], 0), &clock);
        assert!(plain.finish(1, 0).iter().all(|line| !line.starts_with("[vm-gpuprof-enc]")));
    }

    #[test]
    fn all_groups_lists_an_unlabelled_encoder_as_other() {
        let clock = ns_clock();
        let mut window = Window::default();
        let metas = vec![
            EncoderMeta { kind: Kind::Render, base: Some(0), ..EncoderMeta::default() },
            EncoderMeta { kind: Kind::Compute, base: Some(4), class: EncoderClass::TranslateBatch, ..EncoderMeta::default() },
        ];
        window.add_from(&resolved(1, 1_000, metas, vec![10, 20, 20, 30, 40, 50], 0), &clock, Some(Origin { serial: 7, recording_frame: 3 }));
        window.add_frame();
        let lines = window.finish(4, 0);
        let encoders: Vec<_> = lines.iter().filter(|line| line.starts_with("[vm-gpuprof-enc] ")).collect();
        assert_eq!(encoders.len(), 2, "{lines:?}");
        assert!(encoders[0].contains(" kind=r class=other head=0000000000000000 draws=0 "), "{}", encoders[0]);
        assert!(encoders[1].contains(" kind=c class=TranslateBatch "), "{}", encoders[1]);
        // The top list keeps the base's key.
        assert!(lines.iter().any(|line| line.starts_with("[vm-gpuprof-top] ") && line.contains(" class=Unknown ")), "{lines:?}");
    }

    #[test]
    fn exclusive_times_per_pass_sum_to_the_busy_union() {
        let clock = ns_clock();
        let mut window = Window::default();
        let metas: Vec<_> = (0..6u32)
            .map(|i| EncoderMeta { kind: Kind::Compute, base: Some(2 * i), head: u64::from(i % 2), ..EncoderMeta::default() })
            .collect();
        let samples = vec![10, 50, 20, 70, 60, 90, 100, 130, 110, 120, 200, 260];
        window.add(&resolved(1, 1_000, metas, samples.clone(), 0), &clock);
        let intervals: Vec<_> = samples.chunks(2).map(|p| (p[0], p[1])).collect();
        let (_, union) = sweep(&intervals);
        let mut w = window;
        let (exclusive, busy) = sweep(&w.spans.iter().map(|(_, s)| (s.start, s.end)).collect::<Vec<_>>());
        assert_eq!(busy, union);
        for ((index, _), e) in w.spans.iter().zip(&exclusive) {
            w.entries[*index].1.exclusive_ns += e;
        }
        let total: f64 = w.entries.iter().map(|e| e.1.exclusive_ns).sum();
        assert!((total - union as f64).abs() < 1e-6);
        assert_eq!(w.entries.len(), 2, "grouped by head");
    }

    #[test]
    fn drift_counts_encoders_outside_their_command_buffer() {
        let clock = ns_clock();
        let meta = EncoderMeta { kind: Kind::Blit, base: Some(0), ..EncoderMeta::default() };
        let mut window = Window::default();
        window.add(&resolved(1_000_000, 2_000_000, vec![meta.clone()], vec![1_000_000 - DRIFT_NS + 1, 1_500_000], 0), &clock);
        assert_eq!(window.calib_drift, 0, "inside the tolerance");
        window.add(&resolved(1_000_000, 2_000_000, vec![meta.clone()], vec![1_100_000, 2_000_000 + DRIFT_NS + 1], 0), &clock);
        assert_eq!(window.calib_drift, 1);
        // Without GPU times no check, and no span.
        window.add(&resolved(0, 0, vec![meta], vec![5, 9], 0), &clock);
        assert_eq!(window.calib_drift, 1);
        assert_eq!(window.cb_spans.len(), 2);
        assert_eq!((window.sampled, window.stale_pairs), (1, 1));
        assert_eq!(window.entries[0].1.inclusive_ns, 500_000 + DRIFT_NS - 1);
    }

    #[test]
    fn stale_render_pairs_are_discarded_independently() {
        let meta = EncoderMeta { kind: Kind::Render, base: Some(0), ..EncoderMeta::default() };
        let mut window = Window::default();
        let (start, end) = (1_000_000, 2_000_000);
        let samples = vec![start - DRIFT_NS - 1, end, start - DRIFT_NS, end + DRIFT_NS];
        window.add(&resolved(start, end, vec![meta.clone()], samples, 0), &ns_clock());
        assert_eq!((window.sampled, window.stale_pairs), (1, 1));
        let entry = &window.entries[0].1;
        assert_eq!((entry.inclusive_ns, entry.vertex_ns, entry.fragment_ns), (1_100_000, 0, 1_100_000));
        window.add(&resolved(start, end, vec![meta], vec![1, 10, start, end + DRIFT_NS + 1], 0), &ns_clock());
        assert_eq!((window.sampled, window.stale_pairs, window.calib_drift), (1, 3, 2));
        assert_eq!(window.entries[0].1.inclusive_ns, 1_100_000);
    }

    #[test]
    fn top_twenty_aggregates_by_kind_class_head_and_attachments() {
        let clock = ns_clock();
        let mut window = Window::default();
        let attach = AttachSummary { width: 2560, height: 1440, samples: 1, colors: [115, 115, 115, 115, 0, 0, 0, 0], depth: 260, stencil: 260 };
        let mut metas = Vec::new();
        let mut samples = Vec::new();
        for i in 0..30u64 {
            metas.push(EncoderMeta {
                kind: Kind::Render,
                class: EncoderClass::Title,
                base: Some(samples.len() as u32),
                head: i,
                draws: 2,
                attach: Some(attach),
                traffic: Traffic { load: 1 << 20, store: 2 << 20, ..Traffic::default() },
                ..EncoderMeta::default()
            });
            // Pass i runs (i + 1) * 10 ns, one after another.
            let start = 10_000 * i;
            samples.extend([start, start + 5, start, start + (i + 1) * 10]);
        }
        // A second encoder of pass 29: same key.
        metas.push(EncoderMeta { base: Some(samples.len() as u32), ..metas[29].clone() });
        samples.extend([900_000, 900_100, 900_000, 900_100]);
        window.add(&resolved(1, 1_000_000, metas, samples, 0), &clock);
        window.add_frame();
        window.add_frame();
        let lines = window.finish(120, 0);
        assert_eq!(lines.len(), 1 + TOP);
        assert!(lines[1].starts_with("[vm-gpuprof-top] #1 r:000000000000001d class=Title "), "{}", lines[1]);
        assert!(lines[1].contains(" n=1.0 draws=2.0 att=2560x1440:RGBA16Fx4+D32S8 load_mb=1.00 store_mb=2.00"), "{}", lines[1]);
        assert!(lines[2].starts_with("[vm-gpuprof-top] #2 r:000000000000001c "), "{}", lines[2]);
        assert!(lines[TOP].starts_with("[vm-gpuprof-top] #20 r:000000000000000a "), "{}", lines[TOP]);
        // Totals per frame: 31 passes of 1 + 2 MiB over 2 frames.
        assert!(lines[0].contains(" load_mb=15.50 store_mb=31.00 "), "{}", lines[0]);
    }

    #[test]
    fn render_lines_name_the_first_pixel_shader_and_split_by_it() {
        let clock = ns_clock();
        let mut window = Window::default();
        let pass = |base, pixel| EncoderMeta {
            kind: Kind::Render, class: EncoderClass::Title, base: Some(base), head: 0x25eb_c920, pixel, draws: 3,
            ..EncoderMeta::default()
        };
        // Two passes of one vertex shader with different pixel shaders, and a depth-only pass.
        let metas = vec![pass(0, 0xaa), pass(4, 0xbb), pass(8, 0)];
        let samples = vec![10, 20, 10, 40, 100, 110, 100, 120, 200, 210, 200, 205];
        window.add_from(&resolved(1, 1_000, metas, samples, 0), &clock, Some(Origin { serial: 1, recording_frame: 2 }));
        window.add_frame();
        let lines = window.finish(3, 0);
        let top: Vec<_> = lines.iter().filter(|line| line.starts_with("[vm-gpuprof-top] ")).collect();
        assert_eq!(top.len(), 3, "one entry per pixel shader: {lines:?}");
        assert!(top.iter().any(|line| line.contains(" draws=3.0 ps=00000000000000aa ")), "{top:?}");
        assert!(top.iter().any(|line| line.contains(" draws=3.0 ps=00000000000000bb ")), "{top:?}");
        assert!(top.iter().any(|line| line.contains(" draws=3.0 ") && !line.contains(" ps=")), "{top:?}");
        let encoders: Vec<_> = lines.iter().filter(|line| line.starts_with("[vm-gpuprof-enc] ")).collect();
        assert!(encoders[0].contains(" head=0000000025ebc920 draws=3 ps=00000000000000aa excl_us="), "{}", encoders[0]);
        assert!(encoders[2].contains(" draws=3 excl_us="), "{}", encoders[2]);
    }

    #[test]
    fn lines_stay_out_of_the_overnight_summary_patterns() {
        let mut window = Window::default();
        window.add_frame();
        for line in window.finish(1, 0) {
            for pattern in ["MetalFrameProfile ", "[vm-topcb]", "unix_top=", "gpu fault", "gpu_fault", "Metal residency"] {
                assert!(!line.contains(pattern), "{pattern} in {line}");
            }
        }
    }

    #[test]
    fn attachment_text_groups_formats() {
        let a = AttachSummary { width: 1920, height: 1080, samples: 4, colors: [70, 70, 115, 0, 0, 0, 0, 0], depth: 252, stencil: 0 };
        assert_eq!(attach_text(&a), "1920x1080@4:RGBA8x2+RGBA16F+D32");
        let s = AttachSummary { width: 8, height: 8, samples: 1, stencil: 253, ..AttachSummary::default() };
        assert_eq!(attach_text(&s), "8x8:S8");
        assert_eq!(attach_text(&AttachSummary { width: 1, height: 1, colors: [7777, 0, 0, 0, 0, 0, 0, 0], ..AttachSummary::default() }), "1x1:f7777");
    }

    #[test]
    fn passes_are_stamped_by_the_first_encoded_draw_or_none() {
        let (vs, ps) = ("dfafaf3812345678ffff", "aabbccdd00112233eeee");
        assert_eq!(pass_stamp([(vs, Some(ps)), ("1111", Some("2222"))].into_iter()), (head(vs), head(ps)));
        // A depth-only first draw names no pixel shader.
        assert_eq!(pass_stamp([(vs, None), ("1111", Some("2222"))].into_iter()), (head(vs), 0));
        // An encoder whose draws were all dropped names no shader at all.
        assert_eq!(pass_stamp(std::iter::empty::<(&str, Option<&str>)>()), (0, 0));
    }

    #[test]
    fn heads_take_the_first_eight_hash_bytes() {
        assert_eq!(head("dfafaf3812345678ffff0000"), 0xdfaf_af38_1234_5678);
        assert_eq!(head("abc"), 0xabc);
        assert_ne!(head("not hex"), head("other"));
    }

    #[test]
    fn hash_lists_flag_each_token_they_drop_once() {
        let [dispatch, paired] = &HASH_LISTS;
        let malformed = |tokens: &[&'static str]| tokens.iter().map(|&token| (token, Dropped::Malformed)).collect::<Vec<_>>();
        assert_eq!(dropped_tokens("a1bf269d5b19f025, A1BF269D5B19F025,,", dispatch), vec![]);
        assert_eq!(dropped_tokens("a1bf269d,0a5ecfee6b79e13b, a1bf269d ,a1bf269d5b19f02g", dispatch), malformed(&["a1bf269d", "a1bf269d5b19f02g"]));
        assert_eq!(dropped_tokens("a1bf269d5b19f0250,zz,a1,zz", dispatch), malformed(&["a1", "a1bf269d5b19f0250", "zz"]), "too long; once each");
        assert_eq!(dropped_tokens("0a5ecfee6b79e13b,ee48bcb10000000000000000000000ff", paired), malformed(&["0a5ecfee6b79e13b"]));
        assert_eq!(dropped_tokens("00000000000000000000000000000000,ee48bcb10000000000000000000000ff", paired),
            vec![("00000000000000000000000000000000", Dropped::Zero)]);
        assert_eq!(dropped_tokens("0000000000000000", dispatch), vec![], "a zero shader hash is only never matched");
        assert_eq!(dropped_tokens("", paired), vec![]);
        // 66 distinct hashes, given backwards, one twice in upper case: the two largest are past the 64 kept.
        let hashes: Vec<String> = (0..66u64).rev().map(|n| format!("{n:016x}")).chain(["000000000000000A".to_string()]).collect();
        assert_eq!(dropped_tokens(&hashes.join(","), dispatch),
            vec![("0000000000000040", Dropped::PastKeep), ("0000000000000041", Dropped::PastKeep)]);
    }

    #[test]
    fn every_defaults_to_120_frames() {
        assert_eq!(every_frames(None), 120);
        assert_eq!(every_frames(Some("2")), 2);
        assert_eq!(every_frames(Some("0")), 1);
        assert_eq!(every_frames(Some("x")), 120);
    }

    #[test]
    fn ab_gpu_profile_filters_out_non_differing_and_ordinary_programs() {
        // Non-differing paired shader (differ == false, including a_vs_a=true): NEVER isolated.
        assert!(!ab_wants_dispatch(Some(0), false, false, false, false));
        assert!(!ab_wants_dispatch(Some(1), false, false, false, false));
        // Ordinary / excluded / VICTORY_AB-off shader (ab_side == None): NEVER isolated.
        assert!(!ab_wants_dispatch(None, false, false, false, false));
        assert!(!ab_wants_dispatch(None, true, false, false, false));
        // Zero-grid or helper-bearing dispatches: NEVER isolated.
        assert!(!ab_wants_dispatch(Some(0), true, true, false, false));
        assert!(!ab_wants_dispatch(Some(0), true, false, true, false));
        assert!(!ab_wants_dispatch(Some(1), true, false, false, true));
        // Differing paired shader on side A or side B: isolated identically on both sides.
        assert!(ab_wants_dispatch(Some(0), true, false, false, false));
        assert!(ab_wants_dispatch(Some(1), true, false, false, false));
    }

    #[test]
    fn ab_gpu_tracker_accumulates_per_side_and_formats_lines() {
        let mut tracker = AbGpuTracker::default();
        assert!(tracker.lines().is_empty(), "no lines emitted when no differing dispatches ran");

        let clock = Clock { gpu0: 0, ns0: 0, ns_per_tick: 1.0 };
        let mut window = Window::default();
        let h1 = 0x0a4e_9523_aa00_1122u64;
        let h2 = 0x11ee_b27c_0000_0000u64;
        let make_compute = |base: u32, hash: u64, ab_sample: Option<AbDispatchSample>| EncoderMeta {
            kind: Kind::Compute,
            class: EncoderClass::Title,
            base: Some(base),
            head: hash,
            dispatches: 1,
            ab_sample,
            ..EncoderMeta::default()
        };
        let resolved = Resolved {
            gpu_start_ns: 1_000,
            gpu_end_ns: 100_000,
            samples: vec![
                1_000, 11_000, // h1 A: 10 us
                12_000, 42_000, // h1 A: 30 us
                43_000, 63_000, // h1 A: 20 us -> p50 = 20 us, sum = 60 us
                64_000, 74_000, // h1 B: 10 us
                75_000, 95_000, // h1 B: 20 us -> p50 = 15 us, sum = 30 us
                95_000, 96_000, // non-differing: ignored by tracker
                96_000, 98_000, // h2 A: 2 us
                98_000, 99_500, // h2 B: 1.5 us
            ],
            encoders: vec![
                make_compute(0, h1, Some(AbDispatchSample { side: 0, groups: 120 })),
                make_compute(2, h1, Some(AbDispatchSample { side: 0, groups: 120 })),
                make_compute(4, h1, Some(AbDispatchSample { side: 0, groups: 120 })),
                make_compute(6, h1, Some(AbDispatchSample { side: 1, groups: 120 })),
                make_compute(8, h1, Some(AbDispatchSample { side: 1, groups: 120 })),
                // Non-differing shader has ab_sample == None and must NOT appear in AbGpuTracker.
                make_compute(10, 0xdead_beef_0000_0001, None),
                make_compute(12, h2, Some(AbDispatchSample { side: 0, groups: 64 })),
                make_compute(14, h2, Some(AbDispatchSample { side: 1, groups: 64 })),
            ],
            raw_encoders: 0,
        };
        window.add_from_ab(&resolved, &clock, None, Some(&mut tracker));

        let lines = tracker.lines();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(
            lines[0],
            "[vm-ab-gpu] hash=0a4e9523aa001122 a_n=3 a_us_sum=60.000 a_us_p50=20.000 b_n=2 b_us_sum=30.000 b_us_p50=15.000 groups_a=360 groups_b=240"
        );
        assert_eq!(
            lines[1],
            "[vm-ab-gpu] hash=11eeb27c00000000 a_n=1 a_us_sum=2.000 a_us_p50=2.000 b_n=1 b_us_sum=1.500 b_us_p50=1.500 groups_a=64 groups_b=64"
        );
        assert_eq!(
            lines[2],
            "[vm-ab-gpu-total] a_n=4 a_us=62.000 b_n=3 b_us=31.500"
        );
    }

    #[test]
    fn rt_compute_encoder_timestamps_accumulate_into_sanitize_gpu_us() {
        let clock = Clock { gpu0: 0, ns0: 0, ns_per_tick: 1.0 };
        let mut window = Window::default();
        let before = crate::rt_gpu_sanitize::cost_snapshot();
        let resolved = Resolved {
            gpu_start_ns: 1_000,
            gpu_end_ns: 250_000,
            samples: vec![
                1_000, 26_000,   // RT Compute (sanitize): 25 us
                30_000, 80_000,  // RT Accel (BLAS/TLAS): ignored
                90_000, 130_000, // Title Compute: ignored
                140_000, 215_000, // RT Compute (sanitize): 75 us
            ],
            encoders: vec![
                EncoderMeta { kind: Kind::Compute, class: EncoderClass::Rt, base: Some(0), dispatches: 12, ..EncoderMeta::default() },
                EncoderMeta { kind: Kind::Accel, class: EncoderClass::Rt, base: Some(2), ..EncoderMeta::default() },
                EncoderMeta { kind: Kind::Compute, class: EncoderClass::Title, base: Some(4), ..EncoderMeta::default() },
                EncoderMeta { kind: Kind::Compute, class: EncoderClass::Rt, base: Some(6), dispatches: 8, ..EncoderMeta::default() },
            ],
            raw_encoders: 0,
        };
        window.add_from_ab(&resolved, &clock, None, None);
        let delta = crate::rt_gpu_sanitize::cost_snapshot().delta(&before);
        assert_eq!(delta.gpu_ns, 100_000);
        assert_eq!(delta.gpu_us(), 100);
        assert_eq!(delta.gpu_samples, 2);
        assert_eq!(delta.pass_gpu_us(), 50);
    }
}
