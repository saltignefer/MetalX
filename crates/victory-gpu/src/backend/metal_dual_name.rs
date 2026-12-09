//! `MetalDualName` (POOL-DIRECT.md §10): while a Direct pin lives, the same
//! title bytes can reach the GPU under two names, the pin's GPU address
//! (the pure pass's buffer slots) and a 2 MiB chunk window's (every other
//! path). This counts, per frame profile window, the 2 MiB windows inside
//! live pins named through each, and their intersections:
//! - `pin_uav` / `pin_read`: windows a pinned slot names, UAV or SRV/CBV;
//! - `chunk_write` / `chunk_read`, and per site (root SRV/UAV, vertices,
//!   indices, indirect arguments, copy source and destination, dispatch
//!   constants, general slot path, catalogue, RT geometry, other): windows a
//!   chunk wrapper names;
//! - `x_pin_uav_chunk_read`, `x_chunk_write_pin_read`: windows in both.
//!
//! Only with `VICTORY_METAL_FRAME_PROFILE=1` and a live pin; otherwise one
//! relaxed load per call. With `VICTORY_METAL_DIRECT_PIN=sole` no chunk
//! name should occur inside a pin: a site that still counts is one that
//! was not rerouted.
//!
//! The sites resolve on different threads and at different times (record
//! time on title threads, boundaries on the submit thread), so their CPU
//! order is not the GPU order: no "encoders between" figure is kept.
//!
//! `VICTORY_METAL_DUAL_NAME_PROBE=<n>` (diagnostic, separate): every `n` 3D
//! frames, in up to [`PROBE_WINDOWS`] windows of the last intersections,
//! one compute encoder reads 4 KiB three times per 32-bit word, through the
//! pin, through a chunk wrapper, through the pin again, in one thread
//! (the second pin read at an index the compiler cannot prove equal, so it
//! is a real load). A word whose two pin reads differ was being written
//! (title CPU or GPU work in flight): `unstable`, not compared. A word whose
//! pin reads agree and whose chunk read differs is a `mismatch`: the two
//! names returned different bytes for the same page in one thread, with no
//! writer between. The probe writes no title memory.

// Host tests build the window arithmetic only; the hooks are the guest build's.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// Where a chunk name came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    Other,
    Root,
    Vertex,
    Index,
    Args,
    CopySrc,
    CopyDst,
    Constants,
    Slot,
    Catalogue,
    Rt,
}

const SITES: [&str; 11] = ["other", "root", "vertex", "index", "args", "copy_src", "copy_dst", "constants", "slot", "catalogue", "rt"];

thread_local! {
    static SITE: Cell<(Site, bool)> = const { Cell::new((Site::Other, false)) };
}

/// Runs `f` with chunk names counted for `site` (`write`: the name is written through).
pub(crate) fn at<R>(site: Site, write: bool, f: impl FnOnce() -> R) -> R {
    if !active() { return f(); }
    let before = SITE.replace((site, write));
    let result = f();
    SITE.set(before);
    result
}

/// 2 MiB windows, up to 8 GiB of pins.
const WINDOW_SHIFT: u32 = 21;
const WINDOWS: usize = 4096;
const WORDS: usize = WINDOWS / 64;

struct Bits([AtomicU64; WORDS]);

impl Bits {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; WORDS])
    }

    fn set_range(&self, first: usize, last: usize) {
        for w in first..=last.min(WINDOWS - 1) {
            self.0[w / 64].fetch_or(1 << (w % 64), Ordering::Relaxed);
        }
    }

    fn take(&self) -> [u64; WORDS] {
        std::array::from_fn(|i| self.0[i].swap(0, Ordering::Relaxed))
    }
}

fn count(bits: &[u64; WORDS]) -> u32 {
    bits.iter().map(|w| w.count_ones()).sum()
}

fn and(a: &[u64; WORDS], b: &[u64; WORDS]) -> [u64; WORDS] {
    std::array::from_fn(|i| a[i] & b[i])
}

fn or(a: &[u64; WORDS], b: &[u64; WORDS]) -> [u64; WORDS] {
    std::array::from_fn(|i| a[i] | b[i])
}

static PIN_UAV: Bits = Bits::new();
static PIN_READ: Bits = Bits::new();
static CHUNK_WRITE: Bits = Bits::new();
static CHUNK_READ: Bits = Bits::new();
static BY_SITE: [Bits; SITES.len()] = [const { Bits::new() }; SITES.len()];

/// The union of live pins: title VA `[lo, hi)` and GPU `[lo, hi)`; 0 none.
static VA: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static GPU: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// The last frame's intersection windows, for the probe.
static LAST_X: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// The live pins changed: `(start, end, gpu)` each.
pub(crate) fn set_pins(pins: impl Iterator<Item = (u64, u64, u64)>) {
    let (mut va, mut gpu) = ([u64::MAX, 0], [u64::MAX, 0]);
    for (start, end, at) in pins {
        va = [va[0].min(start), va[1].max(end)];
        gpu = [gpu[0].min(at), gpu[1].max(at + (end - start))];
    }
    if va[1] == 0 { va = [0, 0]; gpu = [0, 0]; }
    for (slot, v) in VA.iter().zip(va) { slot.store(v, Ordering::Relaxed); }
    for (slot, v) in GPU.iter().zip(gpu) { slot.store(v, Ordering::Release); }
}

fn profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_FRAME_PROFILE").is_some_and(|v| v == "1"))
}

/// Counting: the frame profile is on and a pin lives.
pub(crate) fn active() -> bool {
    GPU[1].load(Ordering::Acquire) != 0 && profile()
}

/// The windows of `[va, va+len)` inside the pins, if any.
fn windows(va: u64, len: u64) -> Option<(usize, usize)> {
    windows_in(va, len, [VA[0].load(Ordering::Relaxed), VA[1].load(Ordering::Relaxed)])
}

pub(crate) fn windows_in(va: u64, len: u64, [lo, hi]: [u64; 2]) -> Option<(usize, usize)> {
    let end = va.checked_add(len.max(1))?;
    if hi == 0 || end <= lo || va >= hi { return None; }
    let (a, b) = (va.max(lo), end.min(hi) - 1);
    Some((((a - lo) >> WINDOW_SHIFT) as usize, ((b - lo) >> WINDOW_SHIFT) as usize))
}

/// A pinned slot names `[va, va+len)` (`uav`: unordered access).
pub(crate) fn note_pin(va: u64, len: u64, uav: bool) {
    if !active() { return; }
    if let Some((a, b)) = windows(va, len) {
        (if uav { &PIN_UAV } else { &PIN_READ }).set_range(a, b);
    }
}

/// A resolution gave `[va, va+len)` the GPU address `gpu`: a chunk name if
/// it is not the pin's, counted for the thread's current site.
pub(crate) fn note_resolved(va: u64, len: u64, gpu: u64) {
    if !active() { return; }
    if (GPU[0].load(Ordering::Relaxed)..GPU[1].load(Ordering::Relaxed)).contains(&gpu) { return; }
    let Some((a, b)) = windows(va, len) else { return };
    let (site, write) = SITE.get();
    (if write { &CHUNK_WRITE } else { &CHUNK_READ }).set_range(a, b);
    BY_SITE[site as usize].set_range(a, b);
}

/// Probe results since the start: probes, words compared, mismatches, unstable words.
static PROBE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn note_probe(words: u64, mismatches: u64, unstable: u64) {
    PROBE[0].fetch_add(1, Ordering::Relaxed);
    PROBE[1].fetch_add(words, Ordering::Relaxed);
    PROBE[2].fetch_add(mismatches, Ordering::Relaxed);
    PROBE[3].fetch_add(unstable, Ordering::Relaxed);
}

/// Up to `n` windows of the last line's intersections (pin UAV and chunk
/// read first), as title VAs.
pub(crate) fn probe_windows(n: usize) -> Vec<u64> {
    let lo = VA[0].load(Ordering::Relaxed);
    if lo == 0 { return Vec::new(); }
    LAST_X.lock().unwrap_or_else(|e| e.into_inner()).iter().take(n).map(|&w| lo + ((w as u64) << WINDOW_SHIFT)).collect()
}

/// Sole mode bookkeeping: a pin made or ended rerouted its range.
static SOLE_SWITCHES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_sole_switch() {
    SOLE_SWITCHES.fetch_add(1, Ordering::Relaxed);
}

/// The line for one frame profile window, while a pin lives (or once more
/// after the last ended, to close its counts).
pub(crate) fn take_line(frame: u64, frames: u64, mode: &str) -> Option<String> {
    use std::fmt::Write;
    static PRINTED_IDLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !profile() { return None; }
    let live = GPU[1].load(Ordering::Acquire) != 0;
    if !live && PRINTED_IDLE.swap(true, Ordering::Relaxed) { return None; }
    if live { PRINTED_IDLE.store(false, Ordering::Relaxed); }
    let (pin_uav, pin_read, chunk_write, chunk_read) = (PIN_UAV.take(), PIN_READ.take(), CHUNK_WRITE.take(), CHUNK_READ.take());
    let pin_any = or(&pin_uav, &pin_read);
    let (x1, x2) = (and(&pin_uav, &chunk_read), and(&chunk_write, &pin_read));
    let x_any = and(&pin_any, &or(&chunk_write, &chunk_read));
    // Probe candidates: pin UAV against chunk reads first, then any overlap.
    let mut candidates: Vec<usize> = Vec::new();
    for set in [&x1, &x2, &x_any] {
        for (i, word) in set.iter().enumerate() {
            let mut w = *word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let window = i * 64 + bit;
                if !candidates.contains(&window) { candidates.push(window); }
            }
        }
    }
    *LAST_X.lock().unwrap_or_else(|e| e.into_inner()) = candidates;
    let mib = |n: u32| u64::from(n) << (WINDOW_SHIFT - 20);
    let mut out = format!(
        "MetalDualName frame={frame} frames={frames} mode={mode} pins_live={} pin_uav={} pin_read={} chunk_write={} chunk_read={} \
         x_pin_uav_chunk_read={} x_pin_uav_chunk_read_mib={} x_chunk_write_pin_read={} x_chunk_write_pin_read_mib={} x_any={}",
        u8::from(live), count(&pin_uav), count(&pin_read), count(&chunk_write), count(&chunk_read),
        count(&x1), mib(count(&x1)), count(&x2), mib(count(&x2)), count(&x_any));
    for (i, name) in SITES.iter().enumerate() {
        let site = BY_SITE[i].take();
        let _ = write!(out, " site_{name}={} x_{name}={}", count(&site), count(&and(&site, &pin_any)));
    }
    let _ = write!(out, " sole_switches={} probes={} probe_words={} probe_mismatch={} probe_unstable={}",
        SOLE_SWITCHES.load(Ordering::Relaxed), PROBE[0].load(Ordering::Relaxed), PROBE[1].load(Ordering::Relaxed),
        PROBE[2].load(Ordering::Relaxed), PROBE[3].load(Ordering::Relaxed));
    Some(out)
}

/// Windows the probe checks per run, and words per window (4 KiB).
pub(crate) const PROBE_WINDOWS: usize = 8;
pub(crate) const PROBE_WORDS: u64 = 1024;

/// `VICTORY_METAL_DUAL_NAME_PROBE=<n>`: every `n` 3D frames; `None` off.
pub(crate) fn probe_every_for(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0)
}

pub(crate) fn probe_every() -> Option<u64> {
    static EVERY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let every = probe_every_for(std::env::var("VICTORY_METAL_DUAL_NAME_PROBE").ok().as_deref());
        if let Some(n) = every {
            tracing::warn!(every = n, windows = PROBE_WINDOWS, words = PROBE_WORDS,
                "Metal: TEST: the same title bytes read through the pin and a chunk wrapper (VICTORY_METAL_DUAL_NAME_PROBE)");
        }
        every
    })
}

/// The probe kernel: `out[3*w + 0]` mismatches, `+1` unstable, `+2` words.
pub(crate) const PROBE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Probe { uint zero; uint words; uint window; uint pad; };
kernel void dual_name_probe(device const uint* pin [[buffer(0)]], device const uint* chunk [[buffer(1)]],
                            device atomic_uint* out [[buffer(2)]], constant Probe& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.words) return;
    uint a = pin[i];
    uint c = chunk[i];
    uint b = pin[i + p.zero];
    device atomic_uint* o = out + 3 * p.window;
    if (a != b) { atomic_fetch_add_explicit(o + 1, 1u, memory_order_relaxed); return; }
    if (c != a) atomic_fetch_add_explicit(o, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(o + 2, 1u, memory_order_relaxed);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_clip_to_the_pins_in_2_mib_steps() {
        let pins = [0x1_0000_0000, 0x1_0000_0000 + (5 << 21)];
        assert_eq!(windows_in(0x1_0000_0000 - 16, 8, pins), None);
        assert_eq!(windows_in(0x1_0000_0000 - 16, 32, pins), Some((0, 0)));
        assert_eq!(windows_in(0x1_0000_0000 + (2 << 21) - 4, 8, pins), Some((1, 2)));
        assert_eq!(windows_in(0x1_0000_0000 + (4 << 21), 64 << 20, pins), Some((4, 4)));
        assert_eq!(windows_in(0x1_0000_0000, 4, [0, 0]), None);
    }

    #[test]
    fn bits_count_and_intersect() {
        let a = Bits::new();
        let b = Bits::new();
        a.set_range(3, 70);
        b.set_range(60, 100);
        let (a, b) = (a.take(), b.take());
        assert_eq!((count(&a), count(&b)), (68, 41));
        assert_eq!(count(&and(&a, &b)), 11);
        assert_eq!(count(&or(&a, &b)), 98);
        let c = Bits::new();
        c.set_range(WINDOWS - 2, WINDOWS + 5);
        assert_eq!(count(&c.take()), 2);
    }

    #[test]
    fn the_probe_switch_takes_a_positive_count() {
        assert_eq!(probe_every_for(None), None);
        assert_eq!(probe_every_for(Some("0")), None);
        assert_eq!(probe_every_for(Some(" 30 ")), Some(30));
        assert_eq!(probe_every_for(Some("x")), None);
    }
}

#[cfg(windows)]
mod probe {
    use std::cell::RefCell;

    use victory_metal::{Buffer, CommandBuffer, Compute, ComputePipeline};

    use super::super::metal::MetalBackend;
    use super::{PROBE_SOURCE, PROBE_WINDOWS, PROBE_WORDS, note_probe, probe_every, probe_windows};

    /// The results page: `3 * PROBE_WINDOWS` counters, ours for the run.
    const OUT_BYTES: usize = 16 << 10;

    struct Pending {
        cb: CommandBuffer,
        windows: usize,
        committed_3d: u64,
    }

    struct Probe {
        pipeline: ComputePipeline,
        out: Buffer,
        words: *mut u32,
    }

    thread_local! {
        static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
        static PROBE: RefCell<Option<Option<Probe>>> = const { RefCell::new(None) };
    }

    impl MetalBackend {
        /// `VICTORY_METAL_DUAL_NAME_PROBE` at a present: reads back the
        /// probe committed two or more 3D frames ago, then every `n` 3D
        /// frames commits one for the last intersection windows. Only with
        /// pins on in their old form (`1`): under `sole` there is no second
        /// name to compare.
        pub(crate) fn dual_name_probe(&self, frames_3d: u64) {
            let Some(every) = probe_every() else { return };
            PENDING.with_borrow_mut(|pending| {
                if pending.as_ref().is_some_and(|p| frames_3d >= p.committed_3d + 2)
                    && let Some(done) = pending.take()
                    && done.cb.wait().is_ok()
                {
                    PROBE.with_borrow(|probe| {
                        if let Some(Some(probe)) = probe {
                            for w in 0..done.windows {
                                // SAFETY: our page, written by the finished probe only.
                                let [m, u, n] = std::array::from_fn(|i| unsafe { probe.words.add(3 * w + i).read_volatile() });
                                note_probe(u64::from(n), u64::from(m), u64::from(u));
                            }
                        }
                    });
                }
                if pending.is_some() || !frames_3d.is_multiple_of(every) || frames_3d == 0 { return; }
                if super::super::metal_direct_pin::setting() != super::super::metal_direct_pin::Pin::On { return; }
                *pending = self.dual_name_probe_commit(frames_3d);
            });
        }

        fn dual_name_probe_commit(&self, frames_3d: u64) -> Option<Pending> {
            let windows = probe_windows(PROBE_WINDOWS);
            if windows.is_empty() { return None; }
            PROBE.with_borrow_mut(|probe| {
                let probe = probe.get_or_insert_with(|| {
                    let pipeline = self.device.compute_pipeline_msl(PROBE_SOURCE, "dual_name_probe").ok()?;
                    let layout = std::alloc::Layout::from_size_align(OUT_BYTES, OUT_BYTES).ok()?;
                    // SAFETY: a fresh allocation, kept for the run (the probe's results page).
                    let words = unsafe { std::alloc::alloc_zeroed(layout) };
                    if words.is_null() { return None; }
                    // SAFETY: our page-aligned memory, never freed.
                    let out = unsafe { self.device.wrap(words.cast(), OUT_BYTES as u64) }.ok()?;
                    Some(Probe { pipeline, out, words: words.cast() })
                }).as_ref()?;
                // One 4 KiB sample per window: through the pin and through a chunk wrapper.
                let mut named: Vec<(Buffer, u64, Buffer, u64)> = Vec::new();
                for va in windows {
                    let bytes = PROBE_WORDS * 4;
                    let victory_metal::chunks::TitleRange::Direct { start, end } = super::super::title_memory::title_memory_resolve(va, bytes) else { continue };
                    let Some((gpu, Some(pin))) = super::super::metal_direct_pin::answer(va, bytes, start, end, true) else { continue };
                    let Some((chunk, offset)) = self.title_window_now(va, bytes) else { continue };
                    if chunk.gpu_address == pin.gpu_address { continue; }
                    named.push((pin.clone(), gpu - pin.gpu_address, chunk, offset));
                }
                if named.is_empty() { return None; }
                // SAFETY: our page; no probe of it is in flight (one at a time).
                unsafe { std::ptr::write_bytes(probe.words, 0, 3 * named.len()) };
                let params: Vec<[u32; 4]> = (0..named.len()).map(|w| [0, PROBE_WORDS as u32, w as u32, 0]).collect();
                let params_bytes: Vec<&[u8]> = params.iter().map(|p| {
                    // SAFETY: four plain words.
                    unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>(), 16) }
                }).collect();
                let mut steps = vec![
                    Compute::Pipeline { pipeline: &probe.pipeline, threads_per_group: [64, 1, 1] },
                    Compute::UseBuffer { buffer: &probe.out },
                    Compute::Buffer { buffer: &probe.out, offset: 0, index: 2 },
                ];
                for (i, (pin, pin_offset, chunk, chunk_offset)) in named.iter().enumerate() {
                    steps.push(Compute::Buffer { buffer: pin, offset: *pin_offset, index: 0 });
                    steps.push(Compute::Buffer { buffer: chunk, offset: *chunk_offset, index: 1 });
                    steps.push(Compute::Bytes { bytes: params_bytes[i], index: 3 });
                    steps.push(Compute::Dispatch { groups: [PROBE_WORDS.div_ceil(64), 1, 1] });
                }
                let cb = self.queue.command_buffer().ok()?;
                cb.compute_labeled(&steps, Some("dual name probe")).ok()?;
                cb.commit();
                Some(Pending { cb, windows: named.len(), committed_3d: frames_3d })
            })
        }
    }
}
