//! `VICTORY_METAL_COMPILE_SPLASH_GATE` (on by default; `0`, `off` or `false`
//! turns it off): the first 3D frame waits behind a splash screen until
//! startup shader and PSO compilation drains, so the intro never plays on
//! half-compiled pipelines. Only a present waits, so `victory warm` (no
//! window) never does.
//!
//! While held, the present thread shows the title's own `xbs_splash.png`
//! (read from the game folder at run time, never shipped) with a
//! full-width progress bar along the bottom and the [`write_status_line`] above
//! it, about ten frames a second. The compile HUD card shows as usual
//! through the 2D boot, gate armed or not; right before the first splash
//! frame the hold covers it and enqueues its hide
//! (`metal_compile_hud::cover_for_splash`), and it stays off until the
//! first title frame after the gate has completed on the GPU
//! (`metal_compile_hud::SplashCover`). A gate that opens before any splash
//! frame never covers it, and a hold that covered it but presented no
//! frame (no drawable, every frame dropped) uncovers it as it opens.
//! The held 3D frame itself is not shown. Before the first 3D frame the
//! title presents its own 2D boot screens and nothing is held: holding a
//! 2D present would stall the title's boot, which queues the shaders. The gate opens once
//! and for good: when the queue has stayed empty for [`Limits::quiet_ms`]
//! (from the first look too, so a job between queue and worker does not
//! open it), when all that is left is graphics PSOs the compiler paused
//! until the next title frame and no worker is busy, on [`cancel`] (backend
//! close), shutdown or device loss, or when work is pending with no worker
//! busy and nothing has moved for [`Limits::stall_ms`] (a leaked counter).
//! A busy worker is progress: one slow shader at 99% holds as long as it
//! takes. There is no time cap unless `VICTORY_METAL_COMPILE_SPLASH_MAX_S`
//! sets one ([`Limits::max_ms`]).
//!
//! Off, nothing here runs: no file is read and no present waits.

use std::ffi::OsString;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const SWITCH: &str = "VICTORY_METAL_COMPILE_SPLASH_GATE";
/// An explicit splash image; when set, the only one tried.
const IMAGE: &str = "VICTORY_METAL_SPLASH_IMAGE";
/// Seconds the gate may hold at most, 1 to 86 400. Unset, empty, `0`,
/// `off`, `none` or anything else that is not a positive number: no cap,
/// the gate holds until compilation drains.
const MAX_SECS: &str = "VICTORY_METAL_COMPILE_SPLASH_MAX_S";
const SPLASH_NAME: &str = "xbs_splash.png";
/// The largest splash file read; a longer one is refused unread past this.
const MAX_FILE_BYTES: u64 = 64 << 20;

/// Set once by [`cancel`]: the gate opens and never holds again.
static CANCELLED: AtomicBool = AtomicBool::new(false);

/// Opens the gate for good, before the submit worker is joined on a close:
/// a frame held now, or one still queued behind the close, never waits.
/// Seen on the next gate tick and before any hold starts.
pub(super) fn cancel() {
    CANCELLED.store(true, Ordering::Release);
}

fn cancelled() -> bool {
    CANCELLED.load(Ordering::Acquire)
}

/// On unless `0`, `off` or `false` (any case, surrounding spaces ignored):
/// unset, empty, `1`, `on` and any other value leave the gate on.
fn switch_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        let v = v.trim();
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Limits {
    /// The longest the gate holds in all; `None` (the default) holds until
    /// compilation drains.
    max_ms: Option<u64>,
    /// The longest it holds while work is pending, no worker is busy and
    /// neither finished nor pending work changes.
    stall_ms: u64,
    /// How long the queue must stay empty before the gate opens, so a gap
    /// between two bursts does not open it.
    quiet_ms: u64,
}

impl Limits {
    const DEFAULT: Self = Self { max_ms: None, stall_ms: 60_000, quiet_ms: 250 };

    fn with_max_secs(value: Option<&str>) -> Self {
        let max_ms = value
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&secs| secs != 0)
            .map(|secs| secs.min(86_400) * 1_000);
        Self { max_ms, ..Self::DEFAULT }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sample {
    /// Queued plus in-flight shader and PSO jobs.
    pending: u64,
    /// Jobs finished so far, failed ones included.
    done: u64,
    /// Pending graphics PSO jobs the compiler paused until the next title
    /// frame (a compiler-service error or timeout); none can finish while
    /// the frame is held.
    paused: u64,
    /// Shader and PSO workers busy, from the same progress snapshot as
    /// `done`, so the status line never mixes two instants.
    shader_workers: u64,
    pso_workers: u64,
    now_ms: u64,
    shutdown: bool,
    device_lost: bool,
    cancelled: bool,
}

impl Sample {
    fn workers_busy(&self) -> bool {
        self.shader_workers != 0 || self.pso_workers != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Release {
    Drained,
    /// Everything left is paused until the next title frame.
    CompilerPaused,
    Cancelled,
    Shutdown,
    DeviceLost,
    Stalled,
    Timeout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Hold,
    Release(Release),
}

#[derive(Clone, Copy, Debug)]
enum Phase {
    /// Not asked yet: no 3D frame has reached the gate.
    Armed,
    Holding {
        since_ms: u64,
        /// Since when work has been pending with no worker busy and
        /// neither `done` nor `pending` changing; `None` while a worker is
        /// busy or nothing is pending.
        idle_since_ms: Option<u64>,
        last: (u64, u64),
        /// Since when nothing has been pending and no worker busy.
        empty_since_ms: Option<u64>,
    },
    Released(Release),
}

struct Gate {
    phase: Phase,
    limits: Limits,
}

impl Gate {
    const fn new(limits: Limits) -> Self {
        Self { phase: Phase::Armed, limits }
    }

    fn poll(&mut self, sample: Sample) -> Decision {
        let decision = self.decide(sample);
        if let Decision::Release(reason) = decision {
            self.phase = Phase::Released(reason);
        }
        decision
    }

    fn decide(&mut self, s: Sample) -> Decision {
        let (since_ms, mut idle_since_ms, last, mut empty_since_ms) = match self.phase {
            Phase::Released(reason) => return Decision::Release(reason),
            _ if s.device_lost => return Decision::Release(Release::DeviceLost),
            _ if s.shutdown => return Decision::Release(Release::Shutdown),
            _ if s.cancelled => return Decision::Release(Release::Cancelled),
            // Paused jobs resume only on a title frame, which the hold
            // keeps back; a busy worker is still finishing real work.
            _ if s.pending != 0 && s.paused >= s.pending && !s.workers_busy() => {
                return Decision::Release(Release::CompilerPaused);
            }
            // Even an empty first look waits out the quiet window: a job
            // leaves the queue before it counts as in flight.
            Phase::Armed => (s.now_ms, None, (s.done, s.pending), None),
            Phase::Holding { since_ms, idle_since_ms, last, empty_since_ms } => {
                (since_ms, idle_since_ms, last, empty_since_ms)
            }
        };
        let changed = last != (s.done, s.pending);
        // Drained means no job pending and no worker busy in one snapshot,
        // quiet for the whole window.
        if s.pending == 0 && !s.workers_busy() {
            if changed {
                // New work started and finished between polls: restart the
                // quiet window from this poll so short bursts do not slip by.
                empty_since_ms = Some(s.now_ms);
            } else {
                let empty = *empty_since_ms.get_or_insert(s.now_ms);
                if s.now_ms.saturating_sub(empty) >= self.limits.quiet_ms {
                    return Decision::Release(Release::Drained);
                }
            }
        } else {
            empty_since_ms = None;
        }
        if s.workers_busy() || s.pending == 0 {
            // A busy worker is progress even when no count moves: one slow
            // shader can take minutes.
            idle_since_ms = None;
        } else if changed || idle_since_ms.is_none() {
            // The stall clock starts on the first idle look, never at the
            // last busy one, however long the gap between the two.
            idle_since_ms = Some(s.now_ms);
        } else if idle_since_ms.is_some_and(|idle| s.now_ms.saturating_sub(idle) >= self.limits.stall_ms) {
            return Decision::Release(Release::Stalled);
        }
        let last = (s.done, s.pending);
        if self.limits.max_ms.is_some_and(|max_ms| s.now_ms.saturating_sub(since_ms) >= max_ms) {
            return Decision::Release(Release::Timeout);
        }
        self.phase = Phase::Holding { since_ms, idle_since_ms, last, empty_since_ms };
        Decision::Hold
    }

    fn held_ms(&self, now_ms: u64) -> u64 {
        match self.phase {
            Phase::Holding { since_ms, .. } => now_ms.saturating_sub(since_ms),
            Phase::Armed | Phase::Released(_) => 0,
        }
    }
}

/// The bar's fill: finished jobs over all jobs seen, 0.99 at most while
/// anything is pending (as the line's percent); full when nothing is.
fn progress(done: u64, pending: u64) -> f32 {
    if pending == 0 { 1.0 } else { ((done as f64 / (done as f64 + pending as f64)) as f32).clamp(0.0, 0.99) }
}

/// Room for any status line, so writing one never grows the buffer.
const STATUS_CAPACITY: usize = 128;

/// Writes the splash's status line for `s` into `out`, replacing what was
/// there; it counts the same jobs as the bar: whole session, 99% at most
/// while anything is pending.
fn write_status_line(out: &mut String, s: &Sample) {
    use std::fmt::Write as _;
    let (done, pending) = (s.done, s.pending);
    let total = done.saturating_add(pending);
    let percent = if pending == 0 { 100 } else { ((u128::from(done) * 100 / u128::from(total)) as u64).min(99) };
    out.clear();
    let _ = write!(out, "Compiling shaders {done}/{total} ({percent}%)  S:{} PSO:{}", s.shader_workers, s.pso_workers);
}

/// Runs a hold until the gate opens: each tick samples and polls the gate
/// first (so a cancel before or during the hold opens it without another
/// frame), then shows a frame when one is due, then waits a tick.
/// `first_frame` runs once, right before the first frame is tried, and
/// never when the gate opens before one. `show` returns whether its frame
/// was presented; when `first_frame` ran but no frame was presented by the
/// time the gate opens, `unused_cover` runs once, before returning. Returns
/// why the gate opened, how long it held, and the last sample.
fn run_hold(
    gate: &Mutex<Gate>,
    mut sample: impl FnMut() -> Sample,
    mut frame_due: impl FnMut() -> bool,
    first_frame: impl FnOnce(),
    mut show: impl FnMut(f32, &Sample) -> bool,
    unused_cover: impl FnOnce(),
    mut tick: impl FnMut(),
) -> (Release, u64, Sample) {
    let mut first_frame = Some(first_frame);
    let mut presented_any = false;
    loop {
        let sample = sample();
        {
            let mut gate = gate.lock().unwrap_or_else(|e| e.into_inner());
            let held_ms = gate.held_ms(sample.now_ms);
            if let Decision::Release(reason) = gate.poll(sample) {
                if first_frame.is_none() && !presented_any {
                    unused_cover();
                }
                return (reason, held_ms, sample);
            }
        }
        if frame_due() {
            if let Some(first_frame) = first_frame.take() {
                first_frame();
            }
            presented_any |= show(progress(sample.done, sample.pending), &sample);
        }
        tick();
    }
}

/// Splash texture slots, each with the submission serial that last read
/// it: a slot is rewritten on the CPU only once the GPU has completed that
/// submission, so no frame is overwritten while it is still sampled.
#[derive(Debug)]
struct SlotRing<const N: usize> {
    /// 0: never submitted.
    serials: [u64; N],
    next: usize,
}

impl<const N: usize> Default for SlotRing<N> {
    fn default() -> Self {
        Self { serials: [0; N], next: 0 }
    }
}

impl<const N: usize> SlotRing<N> {
    /// The next slot the GPU is done with (round robin), or `None` when
    /// every slot is still in flight: skip this frame.
    fn take(&mut self, completed: u64) -> Option<usize> {
        let slot = (0..N).map(|i| (self.next + i) % N).find(|&slot| self.serials[slot] <= completed)?;
        self.next = (slot + 1) % N;
        Some(slot)
    }

    /// `slot` was read by the submission `serial`.
    fn submitted(&mut self, slot: usize, serial: u64) {
        self.serials[slot] = self.serials[slot].max(serial);
    }

    /// The textures were dropped (a new size): no slot is in use.
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Reads at most `limit` bytes from `reader` ([`MAX_FILE_BYTES`] for the
/// splash); a longer stream is an error, found one byte past the limit.
fn read_bounded(reader: impl Read, limit: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    reader.take(limit.saturating_add(1)).read_to_end(&mut bytes).map_err(|error| error.to_string())?;
    if bytes.len() as u64 > limit {
        return Err(format!("larger than {limit} bytes"));
    }
    Ok(bytes)
}

/// Where the splash image is looked for, in order, without duplicates: the
/// explicit image alone when one is set; otherwise `xbs_splash.png` next to
/// `VICTORY_GAME_EXE_WIN`, in `VICTORY_GAME_DIR`, next to each `.exe` on
/// the command line (`victory run <title>.exe`), next to this executable,
/// and in the working directory.
fn candidates(
    explicit: Option<OsString>,
    game_exe: Option<OsString>,
    game_dir: Option<OsString>,
    args: impl IntoIterator<Item = OsString>,
    current_exe: Option<PathBuf>,
    cwd: Option<PathBuf>,
) -> Vec<PathBuf> {
    if let Some(explicit) = explicit.filter(|v| !v.is_empty()) {
        return vec![PathBuf::from(explicit)];
    }
    let parent = |path: PathBuf| path.parent().map(|dir| dir.to_path_buf());
    let exe_args = args.into_iter().map(PathBuf::from).filter(|path| {
        path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
    });
    let dirs = game_exe
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .and_then(parent)
        .into_iter()
        .chain(game_dir.filter(|v| !v.is_empty()).map(PathBuf::from))
        .chain(exe_args.filter_map(parent))
        .chain(current_exe.and_then(parent))
        .chain(cwd);
    let mut out: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let path = dir.join(SPLASH_NAME);
        if !out.contains(&path) {
            out.push(path);
        }
    }
    out
}

/// Handles a 3D frame reaching the compile splash gate: returns `true` if the
/// frame is held behind the splash (still pre-splash), or `false` if the frame
/// proceeds — unconditionally marking post-splash in the latter case so
/// `VICTORY_METAL_PSO_THROTTLE=1` engages even when the splash gate is
/// disabled, cancelled, or lacks a presenter window.
#[cfg_attr(not(windows), allow(dead_code))]
pub(in crate::backend) fn gate_3d_present(
    armed: bool,
    try_hold: impl FnOnce() -> bool,
    mark_post_splash: impl FnOnce(),
) -> bool {
    if armed && try_hold() {
        return true;
    }
    mark_post_splash();
    false
}

/// Fits a drawable size into `metal_splash_canvas::MAX_SIDE` per axis while
/// preserving its aspect ratio, so 5K+ windows (e.g. `5120x2880`) render a
/// full-aspect splash texture (`4096x2304`) that Metal composites onto the
/// full drawable.
fn fit_canvas_size(width: u32, height: u32) -> Option<[u32; 2]> {
    let max_side = super::metal_splash_canvas::MAX_SIDE;
    if width == 0 || height == 0 {
        return None;
    }
    if width <= max_side && height <= max_side {
        return Some([width, height]);
    }
    let longest = u64::from(width.max(height));
    let cap = u64::from(max_side);
    let cw = ((u64::from(width) * cap + longest / 2) / longest).clamp(1, cap) as u32;
    let ch = ((u64::from(height) * cap + longest / 2) / longest).clamp(1, cap) as u32;
    Some([cw, ch])
}

#[cfg(windows)]
mod native {
    use super::super::metal::MetalBackend;
    use super::super::{metal_compile_hud, metal_shutdown};
    use super::super::metal_splash_canvas::Canvas;
    use super::super::metal_splash_png::{self, RgbaImage};
    use super::*;
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};
    use victory_metal::texture::{Texture, TextureDescriptor};
    use victory_metal::{Device, sys};

    /// Between gate checks; also the most a shutdown waits for the gate.
    const TICK: Duration = Duration::from_millis(25);
    const FRAME_INTERVAL: Duration = Duration::from_millis(100);
    /// Splash textures: a frame waits for a slot whose last reader completed.
    const SLOTS: usize = 3;

    static GATE: OnceLock<Mutex<Gate>> = OnceLock::new();
    static HOLDING: AtomicBool = AtomicBool::new(false);
    static RELEASED: AtomicBool = AtomicBool::new(false);

    pub(in crate::backend) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = switch_on(std::env::var(SWITCH).ok().as_deref());
            if on {
                tracing::info!("{SWITCH}: the first 3D frame waits behind the splash until compilation drains");
            }
            on
        })
    }

    /// Whether a 3D frame may still be held: on, not opened, not cancelled.
    /// Cheap; [`hold_scene`] decides.
    pub(in crate::backend) fn armed() -> bool {
        !RELEASED.load(Ordering::Acquire) && !cancelled() && enabled()
    }

    fn gate() -> &'static Mutex<Gate> {
        GATE.get_or_init(|| Mutex::new(Gate::new(Limits::with_max_secs(std::env::var(MAX_SECS).ok().as_deref()))))
    }

    fn now_ms() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    fn sample(backend: &MetalBackend) -> Sample {
        // `paused` and every job count come from one read under the
        // compiler state lock, and the job counts from one snapshot: a job
        // is never seen half retired (gone from `pending`, not yet `done`).
        let (paused, progress) = backend.pso_compiler.paused_and_progress();
        Sample {
            pending: progress.outstanding,
            done: progress.completed.saturating_add(progress.failed),
            paused,
            shader_workers: progress.active_shader_workers,
            pso_workers: progress.active_pso_workers,
            now_ms: now_ms(),
            shutdown: metal_shutdown::requested(),
            device_lost: metal_shutdown::device_lost(),
            cancelled: cancelled(),
        }
    }

    /// Whether a frame is held behind the splash, which draws the status
    /// line itself.
    pub(in crate::backend) fn holding() -> bool {
        HOLDING.load(Ordering::Acquire)
    }

    /// Whether the splash should stop now: cancelled, shutting down or the
    /// device lost. Checked again after a drawable wait.
    pub(in crate::backend) fn stopping() -> bool {
        cancelled() || metal_shutdown::requested() || metal_shutdown::device_lost()
    }

    /// Asked for a 3D frame about to present: `true` holds it (it is not
    /// shown; [`hold`] runs once the native state is released). Always
    /// `false` when the gate is off, cancelled or has opened.
    pub(in crate::backend) fn hold_scene(backend: &MetalBackend) -> bool {
        if !armed() {
            backend.pso_compiler.mark_post_splash();
            return false;
        }
        let (decision, held_ms, sample) = {
            let mut gate = gate().lock().unwrap_or_else(|e| e.into_inner());
            let sample = sample(backend);
            let held_ms = gate.held_ms(sample.now_ms);
            (gate.poll(sample), held_ms, sample)
        };
        match decision {
            Decision::Hold => {
                if !HOLDING.swap(true, Ordering::AcqRel) {
                    tracing::info!(pending = sample.pending, done = sample.done, "compile splash gate holds the first 3D frame");
                }
                true
            }
            Decision::Release(reason) => {
                open(backend, reason, held_ms, sample);
                false
            }
        }
    }

    /// Opens the gate. A card the splash covered stays off: the last splash
    /// drawable stays on screen until the next title present completes
    /// (`metal_compile_hud::guest_presented`). With no splash frame shown,
    /// nothing was covered.
    fn open(backend: &MetalBackend, reason: Release, held_ms: u64, sample: Sample) {
        RELEASED.store(true, Ordering::Release);
        HOLDING.store(false, Ordering::Release);
        backend.pso_compiler.mark_post_splash();
        tracing::info!(?reason, held_ms, pending = sample.pending, paused = sample.paused, done = sample.done, "compile splash gate opened");
    }

    /// After a held frame, with no native state held: shows the splash
    /// until the gate opens. Returns at once when nothing is held; a
    /// cancel seen before the first tick opens the gate without a frame,
    /// without reading the image and without covering the HUD card. Right
    /// before the first splash frame is tried the card is covered and its
    /// hide enqueued (`metal_compile_hud::cover_for_splash`); if no splash
    /// frame was presented by the time the gate opens, nothing hides the
    /// card any more and it comes back at once
    /// (`metal_compile_hud::uncover_if_unused`).
    pub(in crate::backend) fn hold(backend: &MetalBackend) {
        if !holding() {
            return;
        }
        let mut surface: Option<SplashSurface> = None;
        let mut last_frame: Option<Instant> = None;
        let (reason, held_ms, sample) = run_hold(
            gate(),
            || sample(backend),
            || {
                let due = last_frame.is_none_or(|at| at.elapsed() >= FRAME_INTERVAL);
                if due {
                    last_frame = Some(Instant::now());
                }
                due
            },
            metal_compile_hud::cover_for_splash,
            |progress, sample| {
                let surface = surface.get_or_insert_with(SplashSurface::load);
                // Formatted by `frame` only once a drawable and a slot are had.
                surface.sample = *sample;
                backend.present_splash(surface, progress)
            },
            metal_compile_hud::uncover_if_unused,
            || std::thread::sleep(TICK),
        );
        open(backend, reason, held_ms, sample);
    }

    /// The splash pixels and the textures they rotate through; a texture is
    /// rewritten only once the submission that last read it completed.
    pub(in crate::backend) struct SplashSurface {
        image: Option<RgbaImage>,
        /// The counts the next frame's status line shows.
        sample: Sample,
        /// That line, rewritten in place each drawn frame.
        status: String,
        canvas: Option<Canvas>,
        textures: [Option<Texture>; SLOTS],
        slots: SlotRing<SLOTS>,
        pixels: Vec<u8>,
    }

    impl SplashSurface {
        fn load() -> Self {
            Self {
                image: load_image(),
                sample: Sample::default(),
                status: String::with_capacity(STATUS_CAPACITY),
                canvas: None,
                textures: Default::default(),
                slots: SlotRing::default(),
                pixels: Vec::new(),
            }
        }

        /// Writes the splash frame at `progress` into a free `width` x
        /// `height` BGRA8 texture and returns its slot ([`Self::texture`]).
        /// `None` when the size is refused, no texture could be made, or
        /// every slot is still read by a submission after `completed`.
        pub(in crate::backend) fn frame(&mut self, device: &Device, width: u32, height: u32, progress: f32, completed: u64) -> Option<usize> {
            let [width, height] = fit_canvas_size(width, height)?;
            if self.canvas.as_ref().is_none_or(|canvas| canvas.size() != [width, height]) {
                // Dropping a texture a command buffer still uses is safe:
                // the buffer retains it.
                self.textures = Default::default();
                self.slots.reset();
                self.canvas = Canvas::new(self.image.as_ref(), width, height);
                if self.canvas.is_none() {
                    tracing::warn!(width, height, "compile splash canvas too large; no splash frame");
                    return None;
                }
            }
            let slot = self.slots.take(completed)?;
            let canvas = self.canvas.as_mut()?;
            write_status_line(&mut self.status, &self.sample);
            canvas.frame_into(progress, &self.status, &mut self.pixels);
            if self.textures[slot].is_none() {
                let texture = device.new_texture(&TextureDescriptor {
                    pixel_format: sys::WMTPixelFormat::WMTPixelFormatBGRA8Unorm,
                    width,
                    height,
                    usage: sys::WMTTextureUsage::WMTTextureUsageShaderRead,
                    options: sys::WMTResourceOptions::WMTResourceStorageModeShared,
                    ..TextureDescriptor::default()
                });
                match texture {
                    Ok(texture) => self.textures[slot] = Some(texture),
                    Err(error) => {
                        tracing::warn!(%error, width, height, "compile splash texture unavailable");
                        return None;
                    }
                }
            }
            let texture = self.textures[slot].as_ref()?;
            let row = u64::from(width) * 4;
            // SAFETY: `texture` is a live shared BGRA8 texture of `width` x
            // `height`; `pixels` holds exactly `row * height` bytes, rows
            // `row` apart, and outlives the call, which copies them. No
            // command reads this texture now: `slots.take` returned it only
            // once the submission that last read it completed.
            unsafe {
                sys::MTLTexture_replaceRegion(
                    texture.handle(),
                    sys::WMTOrigin { x: 0, y: 0, z: 0 },
                    sys::WMTSize { width: u64::from(width), height: u64::from(height), depth: 1 },
                    0,
                    0,
                    sys::WMTMemoryPointer { ptr: self.pixels.as_ptr().cast_mut().cast() },
                    row,
                    row * u64::from(height),
                );
            }
            Some(slot)
        }

        pub(in crate::backend) fn texture(&self, slot: usize) -> Option<&Texture> {
            self.textures.get(slot)?.as_ref()
        }

        /// The texture in `slot` is read by the submission `serial`.
        pub(in crate::backend) fn submitted(&mut self, slot: usize, serial: u64) {
            self.slots.submitted(slot, serial);
        }
    }

    fn load_image() -> Option<RgbaImage> {
        let paths = candidates(
            std::env::var_os(IMAGE),
            std::env::var_os("VICTORY_GAME_EXE_WIN"),
            std::env::var_os("VICTORY_GAME_DIR"),
            std::env::args_os().skip(1),
            std::env::current_exe().ok(),
            std::env::current_dir().ok(),
        );
        for path in &paths {
            let Ok(file) = std::fs::File::open(path) else { continue };
            if !file.metadata().is_ok_and(|meta| meta.is_file()) {
                continue;
            }
            let image = read_bounded(file, MAX_FILE_BYTES)
                .and_then(|bytes| metal_splash_png::decode(&bytes, metal_splash_png::MAX_PIXELS).map_err(|error| error.to_string()));
            return match image {
                Ok(image) => {
                    tracing::info!(path = %path.display(), width = image.width, height = image.height, "compile splash image loaded");
                    Some(image)
                }
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "compile splash image unreadable; dark splash");
                    None
                }
            };
        }
        tracing::info!(tried = ?paths, "no compile splash image found; dark splash");
        None
    }
}

#[cfg(windows)]
pub(super) use native::{SplashSurface, armed, hold, hold_scene, holding, stopping};

#[cfg(test)]
mod tests {
    use super::*;

    fn at(now_ms: u64, done: u64, pending: u64) -> Sample {
        Sample { pending, done, now_ms, ..Sample::default() }
    }

    const LIMITS: Limits = Limits { max_ms: Some(10_000), stall_ms: 3_000, quiet_ms: 250 };

    fn with_workers(sample: Sample, shader_workers: u64, pso_workers: u64) -> Sample {
        Sample { shader_workers, pso_workers, ..sample }
    }

    fn status_line(done: u64, pending: u64, shader_workers: u64, pso_workers: u64) -> String {
        let mut out = String::new();
        write_status_line(&mut out, &with_workers(at(0, done, pending), shader_workers, pso_workers));
        out
    }

    #[test]
    fn switch_is_on_unless_zero_off_or_false() {
        let on = [None, Some(""), Some(" "), Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("on\n"), Some("true")];
        for value in on.into_iter().chain([Some("2")]) {
            assert!(switch_on(value), "{value:?}");
        }
        for value in ["0", " 0 ", "off", "OFF", "Off", "off\n", "false", "FALSE"] {
            assert!(!switch_on(Some(value)), "{value:?}");
        }
    }

    #[test]
    fn max_hold_is_off_unless_set_and_bounded() {
        assert_eq!(Limits::DEFAULT.max_ms, None);
        for value in [None, Some(""), Some(" "), Some("x"), Some("0"), Some(" 0 "), Some("off"), Some("none"), Some("-5")] {
            assert_eq!(Limits::with_max_secs(value), Limits::DEFAULT, "{value:?}");
        }
        assert_eq!(Limits::with_max_secs(Some("1")).max_ms, Some(1_000));
        assert_eq!(Limits::with_max_secs(Some(" 90 ")).max_ms, Some(90_000));
        assert_eq!(Limits::with_max_secs(Some("120")).max_ms, Some(120_000));
        assert_eq!(Limits::with_max_secs(Some("999999")).max_ms, Some(86_400_000));
        assert_eq!(Limits::with_max_secs(Some("120")).stall_ms, Limits::DEFAULT.stall_ms);
    }

    #[test]
    fn by_default_the_gate_holds_until_drained_however_long() {
        let mut gate = Gate::new(Limits::with_max_secs(None));
        const HOURS_2: u64 = 2 * 3_600_000;
        assert_eq!(gate.poll(with_workers(at(0, 0, 11_804), 4, 4)), Decision::Hold);
        // Slow but steady for two hours, past the old 600 s cap.
        for step in 1..=720 {
            let sample = with_workers(at(step * 10_000, step * 16, 11_804 - step * 16), 1, 0);
            assert_eq!(gate.poll(sample), Decision::Hold, "step {step}");
        }
        assert_eq!(gate.poll(with_workers(at(HOURS_2 + 1, 11_803, 1), 1, 0)), Decision::Hold);
        assert_eq!(gate.held_ms(HOURS_2 + 1), HOURS_2 + 1);
        // 100%: open once the quiet window passes.
        assert_eq!(gate.poll(at(HOURS_2 + 100, 11_804, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(HOURS_2 + 350, 11_804, 0)), Decision::Release(Release::Drained));
    }

    #[test]
    fn a_busy_worker_on_one_slow_shader_never_stalls_the_gate() {
        for limits in [Limits::DEFAULT, Limits { max_ms: None, ..LIMITS }] {
            let mut gate = Gate::new(limits);
            // `Compiling shaders 11803/11804 (99%) S:1 PSO:0`, unchanged for 10 min.
            for now_ms in (0..=600_000).step_by(25) {
                let sample = with_workers(at(now_ms, 11_803, 1), 1, 0);
                assert_eq!(gate.poll(sample), Decision::Hold, "{now_ms} ms");
            }
            // A PSO worker alone counts too.
            assert_eq!(gate.poll(with_workers(at(700_000, 11_803, 1), 0, 1)), Decision::Hold);
            assert_eq!(gate.poll(at(700_025, 11_804, 0)), Decision::Hold);
            assert_eq!(gate.poll(at(700_275, 11_804, 0)), Decision::Release(Release::Drained));
        }
    }

    #[test]
    fn the_stall_clock_starts_when_the_last_worker_goes_idle() {
        let mut gate = Gate::new(Limits { max_ms: None, ..LIMITS });
        assert_eq!(gate.poll(with_workers(at(0, 10, 1), 1, 0)), Decision::Hold);
        assert_eq!(gate.poll(with_workers(at(50_000, 10, 1), 1, 0)), Decision::Hold);
        // The worker is gone but the queue still counts one job: a leak.
        assert_eq!(gate.poll(at(50_001, 10, 1)), Decision::Hold);
        // Three seconds from the first idle poll.
        assert_eq!(gate.poll(at(53_000, 10, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(53_001, 10, 1)), Decision::Release(Release::Stalled));
        // The production stall window too, with no cap.
        let mut gate = Gate::new(Limits::DEFAULT);
        assert_eq!(gate.poll(at(0, 11_803, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(59_999, 11_803, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(60_000, 11_803, 1)), Decision::Release(Release::Stalled));
    }

    #[test]
    fn a_long_gap_after_the_last_busy_poll_does_not_stall_at_once() {
        let mut gate = Gate::new(Limits::DEFAULT);
        assert_eq!(gate.poll(with_workers(at(0, 10, 1), 1, 0)), Decision::Hold);
        // The first idle look comes two minutes later: the clock starts here.
        assert_eq!(gate.poll(at(120_000, 10, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(179_999, 10, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(180_000, 10, 1)), Decision::Release(Release::Stalled));
        // A count that moves while idle restarts it.
        let mut gate = Gate::new(Limits::DEFAULT);
        assert_eq!(gate.poll(at(0, 10, 2)), Decision::Hold);
        assert_eq!(gate.poll(at(59_999, 11, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(119_998, 11, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(119_999, 11, 1)), Decision::Release(Release::Stalled));
    }

    #[test]
    fn an_empty_queue_with_a_busy_worker_is_not_drained() {
        // `pending` is read before the workers: a job can start between.
        for (shader_workers, pso_workers) in [(1, 0), (0, 1)] {
            let mut gate = Gate::new(Limits::DEFAULT);
            for now_ms in (0..=500).step_by(25) {
                let sample = with_workers(at(now_ms, 10, 0), shader_workers, pso_workers);
                assert_eq!(gate.poll(sample), Decision::Hold, "{now_ms} ms S:{shader_workers} PSO:{pso_workers}");
            }
            // The quiet window starts once both are quiet.
            assert_eq!(gate.poll(at(525, 10, 0)), Decision::Hold);
            assert_eq!(gate.poll(at(774, 10, 0)), Decision::Hold);
            // A worker back mid-window restarts it.
            assert_eq!(gate.poll(with_workers(at(775, 10, 0), shader_workers, pso_workers)), Decision::Hold);
            assert_eq!(gate.poll(at(800, 10, 0)), Decision::Hold);
            assert_eq!(gate.poll(at(1_049, 10, 0)), Decision::Hold);
            assert_eq!(gate.poll(at(1_050, 10, 0)), Decision::Release(Release::Drained));
        }
    }

    #[test]
    fn an_explicit_cap_still_times_out_and_stops_open_at_once() {
        let limits = Limits::with_max_secs(Some("120"));
        let mut gate = Gate::new(limits);
        assert_eq!(gate.poll(with_workers(at(0, 0, 100), 1, 0)), Decision::Hold);
        assert_eq!(gate.poll(with_workers(at(119_999, 50, 50), 1, 0)), Decision::Hold);
        assert_eq!(gate.poll(with_workers(at(120_000, 50, 50), 1, 0)), Decision::Release(Release::Timeout));
        for (shutdown, device_lost, cancelled, reason) in [
            (true, false, false, Release::Shutdown),
            (false, true, false, Release::DeviceLost),
            (false, false, true, Release::Cancelled),
        ] {
            for limits in [Limits::DEFAULT, limits] {
                let mut gate = Gate::new(limits);
                assert_eq!(gate.poll(with_workers(at(0, 11_803, 1), 1, 0)), Decision::Hold);
                let sample = Sample { shutdown, device_lost, cancelled, ..with_workers(at(25, 11_803, 1), 1, 0) };
                assert_eq!(gate.poll(sample), Decision::Release(reason));
            }
        }
    }

    #[test]
    fn an_empty_first_look_still_waits_out_the_quiet_window() {
        let mut gate = Gate::new(LIMITS);
        // A job between `queued -= 1` and `in_flight += 1` reads as empty.
        assert_eq!(gate.poll(at(5_000, 13_043, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(5_025, 13_043, 1)), Decision::Hold);
        assert_eq!(gate.poll(at(5_050, 13_043, 0)), Decision::Hold);
        // A short job that starts and finishes between polls advances `done`
        // and restarts the 250 ms quiet window.
        assert_eq!(gate.poll(at(5_299, 13_044, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(5_300, 13_044, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(5_548, 13_044, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(5_549, 13_044, 0)), Decision::Release(Release::Drained));
        // Opened for good: later work never holds again.
        assert_eq!(gate.poll(at(5_600, 13_044, 500)), Decision::Release(Release::Drained));

        // Nothing at all at startup: open after the quiet window.
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(at(0, 0, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(249, 0, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(250, 0, 0)), Decision::Release(Release::Drained));
    }

    #[test]
    fn oversized_windows_fit_canvas_within_max_side() {
        assert_eq!(fit_canvas_size(0, 1080), None);
        assert_eq!(fit_canvas_size(1920, 1080), Some([1920, 1080]));
        assert_eq!(fit_canvas_size(4096, 2160), Some([4096, 2160]));
        assert_eq!(fit_canvas_size(5120, 2880), Some([4096, 2304]));
        assert_eq!(fit_canvas_size(2880, 5120), Some([2304, 4096]));
    }

    #[test]
    fn compiler_paused_work_opens_the_gate() {
        let paused = |now_ms, done, pending, paused| Sample { paused, ..at(now_ms, done, pending) };
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(paused(0, 10, 7, 0)), Decision::Hold);
        // Some work paused, other work still runs: held.
        assert_eq!(gate.poll(paused(25, 10, 7, 4)), Decision::Hold);
        // Only paused graphics PSOs left: no new title frame can resume them.
        assert_eq!(gate.poll(paused(50, 13, 4, 4)), Decision::Release(Release::CompilerPaused));
        assert_eq!(gate.poll(at(75, 13, 4)), Decision::Release(Release::CompilerPaused));
        // Before the first hold too.
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(paused(0, 0, 3, 3)), Decision::Release(Release::CompilerPaused));
        // Never while a worker is still busy; it opens once the worker is idle.
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(with_workers(paused(0, 13, 4, 4), 1, 0)), Decision::Hold);
        assert_eq!(gate.poll(with_workers(paused(25, 13, 4, 4), 0, 1)), Decision::Hold);
        assert_eq!(gate.poll(paused(50, 14, 4, 4)), Decision::Release(Release::CompilerPaused));
        // A stale paused count with nothing pending is just a quiet queue.
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(paused(0, 0, 0, 2)), Decision::Hold);
    }

    #[test]
    fn holds_while_pending_and_opens_after_a_quiet_queue() {
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(at(1_000, 9_804, 3_239)), Decision::Hold);
        assert_eq!(gate.poll(at(1_100, 12_000, 1_043)), Decision::Hold);
        // Empty for less than the quiet window: still held.
        assert_eq!(gate.poll(at(1_200, 13_043, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(1_449, 13_043, 0)), Decision::Hold);
        // New work in the gap restarts the quiet window.
        assert_eq!(gate.poll(at(1_460, 13_043, 2)), Decision::Hold);
        assert_eq!(gate.poll(at(1_500, 13_045, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(1_749, 13_045, 0)), Decision::Hold);
        assert_eq!(gate.poll(at(1_750, 13_045, 0)), Decision::Release(Release::Drained));
        assert_eq!(gate.held_ms(1_750), 0);
        assert_eq!(gate.poll(at(1_800, 13_045, 9)), Decision::Release(Release::Drained));
    }

    #[test]
    fn shutdown_and_device_loss_open_at_once() {
        for (shutdown, device_lost, cancelled, reason) in [
            (true, false, false, Release::Shutdown),
            (false, true, false, Release::DeviceLost),
            (true, true, false, Release::DeviceLost),
            (false, false, true, Release::Cancelled),
            (true, false, true, Release::Shutdown),
        ] {
            // While holding.
            let mut gate = Gate::new(LIMITS);
            assert_eq!(gate.poll(at(0, 0, 100)), Decision::Hold);
            let sample = Sample { shutdown, device_lost, cancelled, ..at(10, 1, 99) };
            assert_eq!(gate.poll(sample), Decision::Release(reason));
            assert_eq!(gate.poll(at(20, 1, 99)), Decision::Release(reason));
            // Before the first hold.
            let mut gate = Gate::new(LIMITS);
            assert_eq!(gate.poll(Sample { shutdown, device_lost, cancelled, ..at(0, 0, 100) }), Decision::Release(reason));
        }
    }

    #[test]
    fn stalled_compilation_opens_the_gate() {
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(at(0, 10, 5)), Decision::Hold);
        assert_eq!(gate.poll(at(2_999, 10, 5)), Decision::Hold);
        // Progress restarts the stall clock.
        assert_eq!(gate.poll(at(3_000, 11, 4)), Decision::Hold);
        assert_eq!(gate.held_ms(3_000), 3_000);
        assert_eq!(gate.poll(at(5_999, 11, 4)), Decision::Hold);
        assert_eq!(gate.poll(at(6_000, 11, 4)), Decision::Release(Release::Stalled));
    }

    #[test]
    fn the_safety_cap_opens_the_gate_while_work_still_moves() {
        let mut gate = Gate::new(LIMITS);
        assert_eq!(gate.poll(at(100, 0, 1_000)), Decision::Hold);
        for step in 1..=9 {
            assert_eq!(gate.poll(at(100 + step * 1_000, step, 1_000 - step)), Decision::Hold, "step {step}");
        }
        assert_eq!(gate.poll(at(10_099, 10, 990)), Decision::Hold);
        assert_eq!(gate.poll(at(10_100, 11, 989)), Decision::Release(Release::Timeout));
        assert_eq!(gate.poll(at(10_200, 11, 0)), Decision::Release(Release::Timeout));
    }

    #[test]
    fn progress_is_finished_over_seen() {
        assert_eq!(progress(0, 0), 1.0);
        assert_eq!(progress(9_804, 0), 1.0);
        assert_eq!(progress(0, 10), 0.0);
        assert_eq!(progress(5, 5), 0.5);
        assert_eq!(progress(u64::MAX, u64::MAX), 0.5);
        // Pending work never reads as a full bar, however close, matching
        // the line's 99% cap.
        assert_eq!(progress(99_999_999, 1), 0.99);
        assert_eq!(progress(13_047, 2), 0.99);
        assert_eq!(progress(3, 1), 0.75);
    }

    #[test]
    fn splash_is_looked_for_beside_the_game() {
        let os = |s: &str| Some(OsString::from(s));
        let found = candidates(
            None,
            os("/games/gta/game_scarlett_master.exe"),
            os("/games/gta"),
            [OsString::from("run"), OsString::from("/titles/other/Title.EXE"), OsString::from("--strict")],
            Some(PathBuf::from("/stage/victory.exe")),
            Some(PathBuf::from("/work")),
        );
        let want: Vec<PathBuf> = ["/games/gta", "/titles/other", "/stage", "/work"]
            .iter()
            .map(|dir| PathBuf::from(dir).join(SPLASH_NAME))
            .collect();
        assert_eq!(found, want);

        // An explicit image is the only one tried.
        assert_eq!(
            candidates(os("/art/mine.png"), os("/games/gta/game.exe"), None, [], None, None),
            vec![PathBuf::from("/art/mine.png")]
        );
        // Empty settings are ignored.
        assert_eq!(
            candidates(os(""), os(""), os(""), [], None, Some(PathBuf::from("/work"))),
            vec![PathBuf::from("/work").join(SPLASH_NAME)]
        );
        assert!(candidates(None, None, None, [], None, None).is_empty());
    }

    /// Drives [`run_hold`] over scripted samples; a frame is due every tick.
    /// Returns the outcome and the progress of each frame shown.
    fn hold_over(gate: &Mutex<Gate>, samples: &[Sample], cancel_at_tick: Option<usize>) -> ((Release, u64, Sample), Vec<f32>) {
        hold_over_covering(gate, samples, cancel_at_tick, || {})
    }

    /// [`hold_over`] with `cover` as the hold's first-frame hook; every
    /// frame tried is presented. Asserts it ran once, before any frame,
    /// when a frame was shown, and never without one.
    fn hold_over_covering(
        gate: &Mutex<Gate>,
        samples: &[Sample],
        cancel_at_tick: Option<usize>,
        cover: impl FnOnce(),
    ) -> ((Release, u64, Sample), Vec<f32>) {
        let (outcome, shown) = hold_over_presenting(gate, samples, cancel_at_tick, |_| true, cover, || panic!("a frame was presented"));
        (outcome, shown.into_iter().map(|(progress, _)| progress).collect())
    }

    /// [`hold_over_covering`] where `presents(i)` says whether the `i`th
    /// frame tried was presented, with `uncover` as the hold's unused-cover
    /// hook. Returns each frame tried with whether it was presented.
    fn hold_over_presenting(
        gate: &Mutex<Gate>,
        samples: &[Sample],
        cancel_at_tick: Option<usize>,
        mut presents: impl FnMut(usize) -> bool,
        cover: impl FnOnce(),
        uncover: impl FnOnce(),
    ) -> ((Release, u64, Sample), Vec<(f32, bool)>) {
        let shown = std::cell::RefCell::new(Vec::new());
        let covered_at = std::cell::Cell::new(None);
        let cancel = AtomicBool::new(false);
        let mut next = 0;
        let mut ticks = 0;
        let outcome = run_hold(
            gate,
            || {
                let base = samples[next.min(samples.len() - 1)];
                let sample = Sample { cancelled: base.cancelled || cancel.load(Ordering::Relaxed), ..base };
                next += 1;
                sample
            },
            || true,
            || {
                covered_at.set(Some(shown.borrow().len()));
                cover();
            },
            |progress, _| {
                let presented = presents(shown.borrow().len());
                shown.borrow_mut().push((progress, presented));
                presented
            },
            uncover,
            || {
                ticks += 1;
                if cancel_at_tick == Some(ticks) {
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        );
        let shown = shown.into_inner();
        let want = if shown.is_empty() { None } else { Some(0) };
        assert_eq!(covered_at.get(), want, "covered right before the first frame, never without one");
        (outcome, shown)
    }

    #[test]
    fn cancel_before_the_hold_shows_no_frame() {
        let gate = Mutex::new(Gate::new(LIMITS));
        assert_eq!(gate.lock().unwrap().poll(at(0, 0, 100)), Decision::Hold);
        let cancelled = Sample { cancelled: true, ..at(10, 0, 100) };
        let ((reason, _, _), shown) = hold_over(&gate, &[cancelled], None);
        assert_eq!(reason, Release::Cancelled);
        assert!(shown.is_empty());
    }

    #[test]
    fn cancel_during_the_hold_opens_on_the_next_tick() {
        let gate = Mutex::new(Gate::new(LIMITS));
        assert_eq!(gate.lock().unwrap().poll(at(0, 0, 100)), Decision::Hold);
        let samples: Vec<Sample> = (1..=10).map(|i| at(i * 25, i, 100 - i)).collect();
        let ((reason, held_ms, last), shown) = hold_over(&gate, &samples, Some(3));
        assert_eq!(reason, Release::Cancelled);
        assert_eq!(shown.len(), 3, "frames before the cancel only");
        assert_eq!(last.now_ms, 100);
        assert_eq!(held_ms, 100);
        // The gate stays open.
        assert_eq!(gate.lock().unwrap().poll(at(200, 9, 91)), Decision::Release(Release::Cancelled));
    }

    #[test]
    fn the_hold_covers_the_card_before_its_first_frame_and_opening_leaves_it_covered() {
        use super::super::metal_compile_hud::SplashCover;
        let cover = SplashCover::new();
        let gate = Mutex::new(Gate::new(LIMITS));
        // 2D boot with the gate armed: a boot screen records nothing and
        // the card is not covered.
        cover.title_presented(1, || true);
        assert!(!cover.covers(0));
        // The first 3D frame is held: still uncovered until a splash frame.
        assert_eq!(gate.lock().unwrap().poll(at(0, 0, 4)), Decision::Hold);
        assert!(!cover.covers(1));
        let samples = [at(25, 2, 2), at(50, 4, 0), at(300, 4, 0)];
        let ((reason, _, _), shown) = hold_over_covering(&gate, &samples, None, || cover.cover());
        assert_eq!(reason, Release::Drained);
        assert_eq!(shown.len(), 2);
        // Opening hands nothing back: the last splash drawable (submission
        // 3) is still on screen. The first title present after it (4)
        // brings the card back once it has completed.
        assert!(cover.covers(3));
        cover.title_presented(4, || false);
        assert!(cover.covers(3));
        assert!(!cover.covers(4));
    }

    #[test]
    fn a_gate_opened_before_any_splash_frame_never_covers_the_card() {
        use super::super::metal_compile_hud::SplashCover;
        let cover = SplashCover::new();
        // Cancelled between the held frame and the hold's first tick.
        let gate = Mutex::new(Gate::new(LIMITS));
        assert_eq!(gate.lock().unwrap().poll(at(0, 0, 100)), Decision::Hold);
        let cancelled = Sample { cancelled: true, ..at(10, 0, 100) };
        let ((reason, _, _), shown) = hold_over_covering(&gate, &[cancelled], None, || cover.cover());
        assert_eq!(reason, Release::Cancelled);
        assert!(shown.is_empty());
        assert!(!cover.covers(0));
        // Opened on the first 3D frame itself (`hold_scene` releases, `hold`
        // never runs): only paused PSOs left.
        let mut gate = Gate::new(LIMITS);
        let paused = Sample { paused: 3, ..at(0, 10, 3) };
        assert_eq!(gate.poll(paused), Decision::Release(Release::CompilerPaused));
        // Title presents after it are no-ops: nothing to uncover.
        cover.title_presented(2, || false);
        assert!(!cover.covers(0));
    }

    #[test]
    fn a_hold_that_covered_but_presented_no_frame_uncovers_the_card_as_it_opens() {
        use super::super::metal_compile_hud::SplashCover;
        let opened = |reason: Release| match reason {
            Release::Cancelled => Sample { cancelled: true, ..at(50, 2, 98) },
            Release::Shutdown => Sample { shutdown: true, ..at(50, 2, 98) },
            Release::DeviceLost => Sample { device_lost: true, ..at(50, 2, 98) },
            _ => at(50, 4, 0),
        };
        for reason in [Release::Cancelled, Release::Shutdown, Release::DeviceLost, Release::Drained] {
            let cover = SplashCover::new();
            let gate = Mutex::new(Gate::new(LIMITS));
            assert_eq!(gate.lock().unwrap().poll(at(0, 0, 100)), Decision::Hold);
            // Every frame tried fails (no drawable, a cancel after the
            // drawable wait), then the gate opens.
            let mut samples = vec![at(25, 1, 99), opened(reason)];
            if reason == Release::Drained {
                samples.push(at(300, 4, 0));
            }
            let uncovered = std::cell::Cell::new(0);
            let ((got, _, _), shown) = hold_over_presenting(
                &gate,
                &samples,
                None,
                |_| false,
                || cover.cover(),
                || {
                    uncovered.set(uncovered.get() + 1);
                    assert!(cover.uncover_unused(), "covered by this hold");
                },
            );
            assert_eq!(got, reason);
            assert!(!shown.is_empty() && shown.iter().all(|&(_, presented)| !presented), "{reason:?}");
            assert_eq!(uncovered.get(), 1, "{reason:?}");
            // No splash drawable ever reached the screen: the card is back
            // at once, without waiting for a title present.
            assert!(!cover.covers(0), "{reason:?}");
            cover.title_presented(9, || panic!("nothing covered: the gate is not asked"));
            assert!(!cover.covers(0), "{reason:?}");
        }
    }

    #[test]
    fn a_hold_whose_later_frame_presents_keeps_the_card_covered_until_the_title_present_completes() {
        use super::super::metal_compile_hud::SplashCover;
        let cover = SplashCover::new();
        let gate = Mutex::new(Gate::new(LIMITS));
        assert_eq!(gate.lock().unwrap().poll(at(0, 0, 4)), Decision::Hold);
        let samples = [at(25, 2, 2), at(50, 4, 0), at(300, 4, 0)];
        // The first frame finds no drawable, the second goes out.
        let ((reason, _, _), shown) = hold_over_presenting(
            &gate,
            &samples,
            None,
            |frame| frame != 0,
            || cover.cover(),
            || panic!("a splash frame was presented"),
        );
        assert_eq!(reason, Release::Drained);
        assert_eq!(shown.iter().map(|&(_, presented)| presented).collect::<Vec<_>>(), [false, true]);
        assert!(cover.covers(3));
        cover.title_presented(4, || false);
        assert!(cover.covers(3));
        assert!(!cover.covers(4));
    }

    #[test]
    fn hold_loop_opens_after_the_quiet_window_and_shows_progress() {
        let gate = Mutex::new(Gate::new(LIMITS));
        let samples = [at(0, 0, 4), at(100, 2, 2), at(200, 4, 0), at(300, 4, 0), at(450, 4, 0)];
        let ((reason, _, _), shown) = hold_over(&gate, &samples, None);
        assert_eq!(reason, Release::Drained);
        assert_eq!(shown, vec![0.0, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn status_line_counts_the_bars_jobs() {
        assert_eq!(status_line(13_047, 2, 1, 1), "Compiling shaders 13047/13049 (99%)  S:1 PSO:1");
        assert_eq!(status_line(3_000, 3_043, 2, 1), "Compiling shaders 3000/6043 (49%)  S:2 PSO:1");
        // Pending work never reads 100%; a drained queue always does.
        assert_eq!(status_line(99_999, 1, 0, 0), "Compiling shaders 99999/100000 (99%)  S:0 PSO:0");
        assert_eq!(status_line(0, 0, 0, 0), "Compiling shaders 0/0 (100%)  S:0 PSO:0");
        assert_eq!(status_line(0, 5, 4, 4), "Compiling shaders 0/5 (0%)  S:4 PSO:4");
        assert!(status_line(u64::MAX, u64::MAX, 0, 0).contains("(99%)"));
    }

    #[test]
    fn status_line_is_rewritten_in_place() {
        let mut out = String::with_capacity(STATUS_CAPACITY);
        let (buffer, capacity) = (out.as_ptr(), out.capacity());
        write_status_line(&mut out, &with_workers(at(0, 3_000, 3_043), 2, 1));
        assert_eq!(out, "Compiling shaders 3000/6043 (49%)  S:2 PSO:1");
        // The longest line there is still fits the first buffer.
        let widest = with_workers(at(0, u64::MAX, 0), u64::MAX, u64::MAX);
        write_status_line(&mut out, &widest);
        assert!(out.len() <= STATUS_CAPACITY, "{}", out.len());
        write_status_line(&mut out, &at(0, 1, 0));
        assert_eq!(out, "Compiling shaders 1/1 (100%)  S:0 PSO:0");
        assert_eq!(out.as_ptr(), buffer);
        assert_eq!(out.capacity(), capacity);
    }

    #[test]
    fn hold_frames_see_the_sample_they_show() {
        let gate = Mutex::new(Gate::new(LIMITS));
        // Worker counts ride in the sample with the job counts.
        let samples = [
            with_workers(at(0, 13_040, 9), 4, 4),
            with_workers(at(100, 13_047, 2), 1, 1),
            with_workers(at(200, 13_049, 0), 0, 0),
            at(450, 13_049, 0),
        ];
        let mut lines = Vec::new();
        let mut line = String::new();
        let mut next = 0;
        let (reason, _, _) = run_hold(
            &gate,
            || {
                next += 1;
                samples[(next - 1).min(samples.len() - 1)]
            },
            || true,
            || {},
            |progress, sample| {
                write_status_line(&mut line, sample);
                lines.push((progress, line.clone()));
                true
            },
            || panic!("frames were presented"),
            || {},
        );
        assert_eq!(reason, Release::Drained);
        assert_eq!(lines[1], (progress(13_047, 2), "Compiling shaders 13047/13049 (99%)  S:1 PSO:1".to_string()));
        assert_eq!(lines[0].1, "Compiling shaders 13040/13049 (99%)  S:4 PSO:4");
        assert_eq!(lines[2], (1.0, "Compiling shaders 13049/13049 (100%)  S:0 PSO:0".to_string()));
    }

    #[test]
    fn the_global_cancel_sticks() {
        cancel();
        assert!(cancelled());
        cancel();
        assert!(cancelled());
    }

    #[test]
    fn slots_are_reused_only_after_their_submission_completes() {
        let mut ring = SlotRing::<3>::default();
        // Fresh slots are free.
        assert_eq!(ring.take(0), Some(0));
        ring.submitted(0, 5);
        assert_eq!(ring.take(0), Some(1));
        ring.submitted(1, 6);
        assert_eq!(ring.take(0), Some(2));
        ring.submitted(2, 7);
        // All three in flight: no slot, the frame is skipped.
        assert_eq!(ring.take(4), None);
        // Slot 0's reader (serial 5) completed; the others still run.
        assert_eq!(ring.take(5), Some(0));
        ring.submitted(0, 8);
        assert_eq!(ring.take(6), Some(1));
        ring.submitted(1, 9);
        assert_eq!(ring.take(6), None);
        // Round robin among free slots.
        assert_eq!(ring.take(100), Some(2));
        assert_eq!(ring.take(100), Some(0));
        // A slot's serial never goes back.
        let mut ring = SlotRing::<2>::default();
        assert_eq!(ring.take(0), Some(0));
        ring.submitted(0, 3);
        ring.submitted(0, 2);
        assert_eq!(ring.take(2), Some(1));
        assert_eq!(ring.take(2), Some(1));
        assert_eq!(ring.take(3), Some(0));
        // A new size drops every texture: all free.
        ring.submitted(1, 50);
        ring.reset();
        assert_eq!(ring.take(0), Some(0));
        assert_eq!(ring.serials, [0, 0]);
    }

    #[test]
    fn splash_reads_are_bounded() {
        let small = vec![7u8; 1_000];
        assert_eq!(read_bounded(small.as_slice(), 1_000).unwrap(), small);
        assert!(read_bounded(small.as_slice(), 999).is_err());
        // An endless stream is refused one byte past the limit.
        let mut endless = std::io::repeat(1);
        assert!(read_bounded(&mut endless, 4_096).is_err());
        let mut endless = std::io::repeat(1).take(1 << 30);
        assert!(read_bounded(&mut endless, 100).is_err());
        assert_eq!(endless.limit(), (1 << 30) - 101, "read stops at limit + 1");
        assert_eq!(MAX_FILE_BYTES, 64 << 20);
    }

    #[test]
    fn first_3d_marks_post_splash_even_when_splash_gate_is_disabled_or_cancelled() {
        use super::super::metal_pso_worker::Compiler;

        // Disabled via `VICTORY_METAL_COMPILE_SPLASH_GATE=0`: `armed` is false.
        let disabled_gate = switch_on(Some("0"));
        assert!(!disabled_gate);
        let compiler = Compiler::for_tests(4);
        assert!(!compiler.is_post_splash());
        let held = gate_3d_present(
            disabled_gate,
            || panic!("try_hold must not run when splash gate is disabled"),
            || compiler.mark_post_splash(),
        );
        assert!(!held);
        assert!(compiler.is_post_splash());

        // Armed gate that holds: stays pre-splash until released.
        let held_compiler = Compiler::for_tests(4);
        assert!(!held_compiler.is_post_splash());
        let held = gate_3d_present(true, || true, || held_compiler.mark_post_splash());
        assert!(held);
        assert!(!held_compiler.is_post_splash());

        // Armed gate whose hold_scene releases immediately (or presenter unavailable): marks post-splash.
        let released = gate_3d_present(true, || false, || held_compiler.mark_post_splash());
        assert!(!released);
        assert!(held_compiler.is_post_splash());
    }
}
