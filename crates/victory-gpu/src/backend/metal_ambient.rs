//! Ray-off indirect lighting for the title's Metal passes. The renderer
//! resolves the dispatch's views when recording it and encodes the
//! stand-in directly after that dispatch at submission time.
//!
//! The diffuse light (port of VIctory-NVIDIA's `ambient.rs`, trustno1-coder
//! 1316d08..826ba15, which builds on beloooo's VIctory-Belobug-AMD
//! 06031237/4f45ab88/cd9f78ce): right after the title's
//! `CS_ScreenProbes_TemporalResolve` the probes' light is raised to an
//! estimate and bounded by a multiple of it. The estimate is the light the
//! visible surfaces send out, which the title keeps for its own screen traces
//! (`CS_CacheScreenSpaceRadiance`, [`Pass::Radiance`]): averaged in 64x36
//! cells, then every one of 160x90 points gets the mean of the cells weighted
//! by the share of its surroundings they cover, as a directional value
//! (first-order harmonics), taken between the points by depth. So the
//! ambient light follows the streetlamps, neon and headlights on screen.
//! The adapted sky supplies the diffuse floor, including before the first
//! radiance capture. Clear-depth sky cells do not weigh down surface bounce.
//!
//! Settings:
//! - `VICTORY_AMBIENT`: unset, a number (the estimate's share, 0.8 by
//!   default as VIctory-NVIDIA ships it), `sky` (the sky's mean only, the
//!   former stand-in), or `off`/`0` (nothing of this module runs).
//! - `VICTORY_AMBIENT_SPECULAR`: the reflection rays that found nothing
//!   (`CS_RayMiss_<hash>_`, opaque and alpha layers) take this share of the
//!   estimate along the reflected direction (1 by default; the sky's light
//!   before a cache is kept); `off`/`0` keeps the title's.
//! - The alpha layer gets our reflections too (port of
//!   trustno1-coder/VIctory-NVIDIA 64d4931).
//! - `VICTORY_AMBIENT_AIR=<multiple>`: what the air scatters
//!   (`CS_AccumulateLocalLightInscatteringVolume`, [`Pass::Air`]) is bounded
//!   by a multiple of the light around (off by default, as upstream; the
//!   NVIDIA play script sets 1.5).
//! - `VICTORY_AMBIENT_REFLECT=<cap>[,<floor>]` (Belobug 44dcd43, c3bd561):
//!   after `CS_UpdateHistory` the title's reflections are held to at most
//!   `cap` and at least `floor` of the ambient light ([`Pass::History`]).
//!   Off by default: the estimate in the miss rays already takes the sky out
//!   of dark rooms, and a cap would also dim the lamps the screen-space
//!   reflections find on wet asphalt at night.
//! - `VICTORY_AMBIENT_FLOOR=<level>`: the least light the sky term gives,
//!   the night minimum of `0.36 * sky^0.4 + floor` (0.05 by default;
//!   halfwave50 ca1a66f runs 0.01). It is under the diffuse light, the
//!   reflections' sky share and the skin fill.
//! - `VICTORY_AMBIENT_KEEP_MAGENTA=1` keeps the title's magenta and
//!   blue-violet probe light, which the diffuse pass and the skin atlas
//!   otherwise take for garbage and zero (halfwave50 finds such lamp light
//!   real on the opening). Off by default.
//! - `VICTORY_AMBIENT_DROP=<magenta,blue,green>`: which colours of the
//!   title's probe light are dropped as garbage, beside the magenta and
//!   blue-violet the default filter drops (`KEEP_MAGENTA=1` keeps those).
//!   Neon green after mandy fe612066a (lobomfz/VIctory-xmem 5a60834,
//!   GPL-3.0).
//! - `VICTORY_AMBIENT_NEAR=1` (off): surfaces nearer than 100 m take the
//!   estimate instead of the larger of it and the title's probe light, whose
//!   ray-less resolve leaves stale 16x16 tiles (a mosaic on faces and hair);
//!   from 100 m to 250 m the title's light comes back. Mandy b0306ef42
//!   (after DoubleGhosty/cool_fox b0906d4, GPL-3.0).
//! - `VICTORY_AMBIENT_TRY=<estimate_only,shade_title,title_bound1,still>`
//!   (unset: `estimate_only` alone; set: the names given, `0` none): probes
//!   of the diffuse pass for lifted shadows and speckle on skin
//!   (d-shadows). `estimate_only`: once the estimate is ready the sky
//!   term is not under it, as mandy's diffuse has it; `shade_title`: the
//!   title's probe light is shaded in creases as the stand-in's is;
//!   `title_bound1`: the title's probe light is no brighter than the
//!   stand-in's (not 4 times); `still`: no per-pixel dither in the estimate's
//!   points or the creases' samples.
//!
//! These are compiled into the kernels (`#define` ahead of [`SOURCE`]) when
//! the stand-in is made, so they cost nothing per dispatch.
//!
//! - `VICTORY_AMBIENT_ALPHA=<multiple>` (4 by default; `0`/`off`: the
//!   title's): the light of transparent surfaces and particles, which the
//!   title's own rays fill (`CS_SpatialFilterAlpha`, [`Pass::Alpha`]), is
//!   bounded by a multiple of the light around as the air's is. Without ray
//!   structures those rays find the sky from everywhere, so the dust of a
//!   room is lit as under the open sky: white specks. Mandy 915f7654b and
//!   dc644c6ee (after KyleS98/VIctory-Neo a6e85c6, GPL-3.0-or-later).
//! - `VICTORY_AMBIENT_FILL=<level>` (off): the diffuse light is at least a
//!   warm fill, shaded in creases; the estimate holds direct light only, so
//!   rooms lit by bounced light stay near black. Mandy c69d42845 (its
//!   `LEONIDA_AMBIENT_FLOOR`, after DoubleGhosty/cool_fox 98c3333, GPL-3.0).
//! - `VICTORY_AMBIENT_SETTLE=<time constant ms>[,<jump>[,<fresh s>]]` (`1`:
//!   250,3; unset: 400 ms, no jump): the kept light's slow mean; a change by
//!   more than `jump` either way (a new room) is taken at once, and for
//!   `fresh` seconds after one the title's light is bounded by the estimate
//!   itself rather than 4 times it. Mandy 156ecd72a (after
//!   ZigZagBoi1/ScarlettPort f059bbf, GPL-3.0-or-later).
//! - `VICTORY_AMBIENT_TRUE_DEPTH=1` (off): the diffuse resolve's depth is
//!   looked for at table 0 dword 688 first. Mandy 326028745 (after
//!   edsuuu/VI-BR-PORT 783b2e1, GPL-3.0).
//!
//! Skin (port of Linox-IDK/LNX-victory 0f9a0719): the `_SSS` lighting
//! materials read the screen probes' radiance atlas and their layered
//! light volume themselves, which only the traced probe passes fill; with
//! rays off skin and faces stayed black while every other surface had the
//! ambient light. Before the frame's first such draw the two get the same
//! ambient floor ([`SkinFill`]). Part of the ray-off path: off whenever
//! the ambient light is (rays on, `VICTORY_AMBIENT=off`), and with
//! `VICTORY_SKIN_FILL=0`.
//!
//! Every outcome of [`AmbientDispatch::resolve`] and of the submission is
//! counted ([`Outcome`]) and reported with `Metal dropped work`'s cadence, so
//! a run shows whether the stand-in ran, and if not, why.

#![cfg(any(windows, test))]
#![allow(dead_code)] // The renderer will wire in the submission hook.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Duration;

/// The share of a change a mean takes after `elapsed`, for a time constant
/// `tau` (63% of a change in one). Seeds from the first sample.
fn follow_after(elapsed: Option<Duration>, tau: f32) -> f32 {
    elapsed.map_or(1.0, |elapsed| -(-elapsed.as_secs_f32() / tau).exp_m1())
}

fn sky_follow(elapsed: Option<Duration>) -> f32 {
    follow_after(elapsed, 0.25)
}

/// The slow mean of the kept light: VIctory-NVIDIA takes 0.04 of each frame's
/// at 60 frames a second, a time constant of 0.4 s.
fn kept_follow(elapsed: Option<Duration>) -> f32 {
    Settle::DEFAULT.follow(elapsed)
}

/// How the kept light's slow mean follows (`VICTORY_AMBIENT_SETTLE`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Settle {
    /// The time constant, in seconds.
    tau: f32,
    /// A change by more than this factor either way is taken at once (0: never).
    jump: f32,
    /// Seconds after a jump in which the title's light is bounded by the estimate (0: none).
    fresh: f32,
}

impl Settle {
    const DEFAULT: Self = Self { tau: 0.4, jump: 0.0, fresh: 0.0 };

    fn parse(set: Option<&str>) -> Self {
        let Some(set) = set.map(str::trim).filter(|set| !set.is_empty()) else {
            return Self::DEFAULT;
        };
        let set = if set == "1" { "250,3" } else { set };
        let mut parts = set.split(',').map(|part| part.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
        let Some(ms) = parts.next().flatten().filter(|v| *v > 0.0) else {
            return Self::DEFAULT;
        };
        // A factor of 1 or less would take every frame for a jump.
        let jump = parts.next().flatten().filter(|v| *v == 0.0 || *v > 1.0).unwrap_or(3.0);
        let fresh = parts.next().flatten().filter(|v| *v >= 0.0).unwrap_or(0.0);
        Self { tau: ms / 1000.0, jump, fresh }
    }

    fn follow(self, elapsed: Option<Duration>) -> f32 {
        follow_after(elapsed, self.tau)
    }

    /// `keep_mean`'s constants (buffer 3): the share, the jump factor and the
    /// seconds since the last keep.
    fn keep_bytes(self, elapsed: Option<Duration>) -> [u8; 16] {
        let words = [self.follow(elapsed), self.jump, elapsed.map_or(0.0, |e| e.as_secs_f32()), 0.0];
        let mut bytes = [0u8; 16];
        for (to, value) in bytes.chunks_exact_mut(4).zip(words) {
            to.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// An on/off switch: `1` or `on`.
fn switched_on(set: Option<&str>) -> bool {
    set.is_some_and(|v| matches!(v.trim(), "1" | "on"))
}

/// Where a variant of the diffuse resolve reads its scene depth when the
/// usual place holds the stencil plane (`VICTORY_AMBIENT_TRUE_DEPTH`).
const TRUE_DEPTH: (u8, u32) = (0, 688);

/// The place the pass's depth is looked for before the usual one.
fn preferred_depth(pass: Pass, true_depth: bool) -> Option<(u8, u32)> {
    (true_depth && pass == Pass::Diffuse).then_some(TRUE_DEPTH)
}

/// The title's programs the stand-in follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    /// `CS_ScreenProbes_TemporalResolve`: the probes' diffuse light.
    Diffuse,
    /// `CS_RayMiss_<hash>_` of the opaque (or alpha) layer: reflection rays that found nothing.
    Reflection,
    /// `CS_CacheScreenSpaceRadiance`: the light visible surfaces send out.
    Radiance,
    /// `CS_AccumulateLocalLightInscatteringVolume`: what the air scatters.
    Air,
    /// `CS_UpdateHistory`: the title's reflections, written for the last time.
    History,
    /// `CS_SpatialFilterAlpha`: the light of transparent surfaces and
    /// particles, a volume before the eye, written for the last time.
    Alpha,
}

const PASSES: [Pass; 6] = [Pass::Diffuse, Pass::Reflection, Pass::Radiance, Pass::Air, Pass::History, Pass::Alpha];

impl Pass {
    pub(crate) fn for_container(container: &[u8], layer: Option<u32>) -> Option<Self> {
        const MISS: &[u8] = b"CS_RayMiss_";
        if has_name(container, b"CS_ScreenProbes_TemporalResolve") {
            Some(Self::Diffuse)
        } else if has_name(container, b"CS_CacheScreenSpaceRadiance") {
            Some(Self::Radiance)
        } else if has_name(container, b"CS_AccumulateLocalLightInscatteringVolume") {
            Some(Self::Air)
        } else if has_name(container, b"CS_SpatialFilterAlpha") {
            Some(Self::Alpha)
        } else if reflection_layer(layer)
            && container.windows(MISS.len() + 9).any(|part| {
                part.starts_with(MISS)
                    && part[MISS.len()..MISS.len() + 8]
                        .iter()
                        .all(u8::is_ascii_hexdigit)
                    && part[MISS.len() + 8] == b'_'
            })
        {
            Some(Self::Reflection)
        } else if has_name(container, b"CS_UpdateHistory") {
            Some(Self::History)
        } else {
            None
        }
    }

    fn depth_size_matches(self, image: [u64; 2], depth: [u64; 2]) -> bool {
        match self {
            Self::Reflection => image
                .into_iter()
                .zip(depth)
                .all(|(half, full)| full.abs_diff(2 * half) <= 1),
            _ => image == depth,
        }
    }

    /// Where the pass's image is (root parameter and table dword), where its
    /// scene depth usually is (if it needs one), and the image's format.
    fn places(self) -> ((u8, u32), Option<(u8, u32)>, u32) {
        match self {
            // R32_UINT holding R9G9B9E5; the scene depth beside it.
            Self::Diffuse => ((1, 176), Some((0, 464)), 42),
            // R11G11B10_FLOAT at half the picture's size, a 32-bit depth of the whole.
            Self::Reflection => ((1, 104), Some((0, 1000)), 26),
            // R11G11B10_FLOAT (VIctory-NVIDIA's RADIANCE).
            Self::Radiance => ((1, 16), None, 26),
            // An R11G11B10_FLOAT volume (VIctory-NVIDIA's AIR).
            Self::Air => ((1, 32), None, 26),
            // R32_UINT holding R9G9B9E5 (Belobug's REFLECTIONS).
            Self::History => ((1, 40), None, 42),
            // An R11G11B10_FLOAT volume (KyleS98/VIctory-Neo's ALPHA); its
            // direction, beside it at (1, 16), is left alone.
            Self::Alpha => ((1, 24), None, 26),
        }
    }

    /// Whether the image may be looked for elsewhere in the tables when the
    /// usual place has none: only where one view of that kind is
    /// unambiguous. `CS_UpdateHistory` is matched by a prefix shared with
    /// other history passes, and `CS_SpatialFilterAlpha` writes two volumes
    /// of one format, so only their own places are trusted.
    fn scans(self) -> bool {
        !matches!(self, Self::History | Self::Alpha)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Diffuse => "diffuse",
            Self::Reflection => "reflect",
            Self::Radiance => "radiance",
            Self::Air => "air",
            Self::History => "history",
            Self::Alpha => "alpha",
        }
    }
}

fn reflection_layer(layer: Option<u32>) -> bool {
    matches!(layer, Some(0 | 1))
}

/// Finds scene depth in table 0 when a ray-miss shader binds a placeholder.
fn reflection_depth<T>(
    image_size: [u64; 2],
    mut read: impl FnMut(u32) -> Option<(T, [u64; 2], u32)>,
) -> Option<T> {
    let mut plain = None;
    for offset in (0..1600).step_by(8) {
        let Some((view, size, format)) = read(offset) else { continue };
        if !Pass::Reflection.depth_size_matches(image_size, size) {
            continue;
        }
        match format {
            19 | 20 => return Some(view), // R32G8X24_TYPELESS or D32_FLOAT_S8X24_UINT
            39..=41 if plain.is_none() => plain = Some(view), // R32_TYPELESS, D32_FLOAT, R32_FLOAT
            _ => {}
        }
    }
    plain
}

pub(crate) fn has_name(container: &[u8], name: &[u8]) -> bool {
    container.windows(name.len()).any(|part| part == name)
}

/// Which colours of the title's probe light are dropped as garbage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Drops {
    /// Green far below red and blue.
    magenta: bool,
    /// Blue far above green and above red.
    blue: bool,
    /// Neon green far above red and blue.
    green: bool,
}

/// The diffuse pass's shadow probes (`VICTORY_AMBIENT_TRY`); each off is
/// the kernel before d-shadows. Unset takes `estimate_only`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tries {
    /// `estimate_only`: once the estimate is ready, the sky term is not under
    /// it (mandy's diffuse; the sky stays until the first capture).
    estimate_only: bool,
    /// `shade_title`: the title's probe light is shaded in creases as the
    /// stand-in's is.
    shade_title: bool,
    /// `title_bound1`: the title's probe light is no brighter than the
    /// stand-in's, not 4 times it.
    title_bound1: bool,
    /// `still`: no per-pixel dither in which estimate points a pixel takes
    /// nor in the creases' sample rotation.
    still: bool,
}

impl Tries {
    fn parse(set: Option<&str>) -> Self {
        // Unset: the sky term is not under a ready estimate (lifted shadows
        // and car-interior skin match the PS5 reference, d-shadows).
        let Some(set) = set else { return Self { estimate_only: true, ..Self::default() } };
        let named = |name| set.split(',').any(|part| part.trim() == name);
        Self {
            estimate_only: named("estimate_only"),
            shade_title: named("shade_title"),
            title_bound1: named("title_bound1"),
            still: named("still"),
        }
    }
}

/// The constants compiled into the kernels: `VICTORY_AMBIENT_FLOOR`,
/// `VICTORY_AMBIENT_KEEP_MAGENTA`, `VICTORY_AMBIENT_DROP`,
/// `VICTORY_AMBIENT_NEAR` and `VICTORY_AMBIENT_TRY`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shading {
    /// The sky term's least level.
    floor: f32,
    drops: Drops,
    /// Whether near surfaces take the estimate rather than the larger of it
    /// and the title's probe light.
    near: bool,
    tries: Tries,
}

impl Shading {
    const FLOOR: f32 = 0.05;

    fn parse(floor: Option<&str>, keep_magenta: Option<&str>, drop: Option<&str>, near: Option<&str>) -> Self {
        let floor = floor
            .and_then(|set| set.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(Self::FLOOR);
        // Magenta and blue-violet are dropped unless `KEEP_MAGENTA=1`.
        let legacy = !keep_magenta.is_some_and(|v| v.trim() == "1");
        let named = |colour| drop.unwrap_or_default().split(',').any(|part| part.trim() == colour);
        let drops = Drops {
            magenta: legacy || named("magenta"),
            blue: legacy || named("blue"),
            green: named("green"),
        };
        Self { floor, drops, near: switched_on(near), tries: Tries::default() }
    }

    fn tried(self, set: Option<&str>) -> Self {
        Self { tries: Tries::parse(set), ..self }
    }

    /// The lines put ahead of [`SOURCE`].
    fn defines(self) -> String {
        let Drops { magenta, blue, green } = self.drops;
        let Tries { estimate_only, shade_title, title_bound1, still } = self.tries;
        format!(
            "#define AMBIENT_FLOOR {:?}\n#define PROBE_MAGENTA {}\n#define PROBE_BLUE {}\n#define PROBE_GREEN {}\n#define NEAR_FOUND {}\n\
             #define SKY_UNDER_ESTIMATE {}\n#define SHADE_TITLE {}\n#define TITLE_BOUND {}\n#define DIFFUSE_DITHER {}\n",
            self.floor,
            u8::from(magenta),
            u8::from(blue),
            u8::from(green),
            u8::from(self.near),
            u8::from(!estimate_only),
            u8::from(shade_title),
            if title_bound1 { "1.0" } else { "4.0" },
            u8::from(!still),
        )
    }
}

/// The diffuse light's source (`VICTORY_AMBIENT`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Light {
    /// Nothing of the stand-in (rays on, or `off`/`0`).
    Off,
    /// The sky's mean only.
    Sky,
    /// This share of the screen-space estimate (the sky's mean until a cache is kept).
    Estimate(f32),
}

/// VIctory-NVIDIA's share as its play script sets it.
const DEFAULT_SHARE: f32 = 0.8;

fn positive(set: &str) -> Option<f32> {
    set.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

fn is_off(set: &str) -> bool {
    matches!(set.trim(), "off" | "0") || set.trim().parse::<f32>().is_ok_and(|v| v == 0.0)
}

fn parse_light(rays: bool, setting: Option<&str>) -> Light {
    match setting.map(str::trim) {
        _ if rays => Light::Off,
        Some(set) if is_off(set) => Light::Off,
        Some("sky") => Light::Sky,
        Some(set) => positive(set).map_or(Light::Estimate(DEFAULT_SHARE), Light::Estimate),
        None => Light::Estimate(DEFAULT_SHARE),
    }
}

fn enabled(rays: bool, setting: Option<&str>) -> bool {
    parse_light(rays, setting) != Light::Off
}

/// Everything the stand-in is set to, read once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Settings {
    light: Light,
    /// The reflections' stand-in: `None` leaves the title's, else the
    /// estimate's share along the reflected direction (0: the sky's alone).
    specular: Option<f32>,
    /// The most the air scatters, as a multiple of the light around (0: the title's).
    air: f32,
    /// The most and least the title's reflections hold, as parts of the ambient light.
    held: f32,
    least: f32,
    /// The most transparent surfaces and particles are lit, as a multiple of
    /// the light around (0: the title's).
    alpha: f32,
    /// The least diffuse light, a warm fill (0: none).
    fill: f32,
    settle: Settle,
}

impl Settings {
    /// `VICTORY_AMBIENT_ALPHA` unless set: mandy's launcher's.
    const ALPHA: f32 = 4.0;

    fn parse(rays: bool, ambient: Option<&str>, specular: Option<&str>, air: Option<&str>, reflect: Option<&str>) -> Self {
        let light = parse_light(rays, ambient);
        let estimate = matches!(light, Light::Estimate(_));
        let specular = match specular {
            Some(set) if is_off(set) => None,
            _ if !estimate => Some(0.0),
            Some(set) => Some(positive(set).unwrap_or(1.0)),
            None => Some(1.0),
        };
        let air = air.and_then(positive).filter(|_| estimate).unwrap_or(0.0);
        let mut hold = [0.0f32; 2];
        for (to, part) in hold.iter_mut().zip(reflect.unwrap_or_default().split(',')) {
            *to = positive(part).unwrap_or(0.0);
        }
        let [held, least] = hold;
        let alpha = if estimate { Self::ALPHA } else { 0.0 };
        Self { light, specular, air, held, least, alpha, fill: 0.0, settle: Settle::DEFAULT }
    }

    /// `VICTORY_AMBIENT_ALPHA`, `VICTORY_AMBIENT_FILL` and `VICTORY_AMBIENT_SETTLE`.
    fn tune(self, alpha: Option<&str>, fill: Option<&str>, settle: Option<&str>) -> Self {
        let alpha = match alpha {
            Some(set) if is_off(set) => 0.0,
            Some(set) => positive(set).unwrap_or(Self::ALPHA),
            None => Self::ALPHA,
        };
        // Bounded by the kept light: only beside the estimate.
        let alpha = if matches!(self.light, Light::Estimate(_)) { alpha } else { 0.0 };
        let fill = fill.and_then(positive).filter(|_| self.on()).unwrap_or(0.0);
        Self { alpha, fill, settle: Settle::parse(settle), ..self }
    }

    fn on(&self) -> bool {
        self.light != Light::Off
    }

    /// The estimate's share of the diffuse light (0: the sky's mean only).
    fn level(&self) -> f32 {
        match self.light {
            Light::Estimate(level) => level,
            _ => 0.0,
        }
    }

    fn specular_level(&self) -> f32 {
        self.specular.unwrap_or(0.0)
    }

    /// Whether anything uses the kept light.
    fn keeps(&self) -> bool {
        self.level() > 0.0 || self.specular_level() > 0.0 || self.air > 0.0 || self.alpha > 0.0
    }

    fn holds(&self) -> bool {
        self.held > 0.0 || self.least > 0.0
    }

    /// The kernels' `Settings` (buffer 4).
    fn bytes(&self) -> [u8; 32] {
        let floats =
            [self.level(), self.specular_level(), self.air, self.held, self.least, self.alpha, self.fill, self.settle.fresh];
        let mut bytes = [0u8; 32];
        for (to, value) in bytes.chunks_exact_mut(4).zip(floats) {
            to.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// What came of a dispatch of one of the passes: at recording
/// ([`AmbientDispatch::resolve`]) and at submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// A dispatch of the pass's program.
    Seen,
    /// Of those, through ExecuteIndirect.
    Indirect,
    /// The views were found: the stand-in follows the dispatch.
    Resolved,
    /// The image was found at another place of the tables than the usual one.
    Fallback,
    /// The stand-in was encoded after the dispatch.
    Applied,
    // Why a dispatch got none:
    /// A ray-miss dispatch of another layer than the opaque or alpha one (by design).
    Layer,
    /// The settings leave that pass to the title.
    Off,
    /// No view of the image's kind and format in the tables.
    ImageMissing,
    /// The usual place holds a view of another format or shape.
    ImageView,
    /// Several views could be the image.
    ImageAmbiguous,
    /// No scene depth among the tables.
    DepthMissing,
    /// The usual depth place holds a depth of another size.
    DepthSize,
    /// The image and depth are one texture.
    SameTexture,
    /// A Metal view could not be made.
    NoHandle,
    /// At submission: the helper's kernels are not there.
    NoKernel,
}

const OUTCOMES: [Outcome; 15] = [
    Outcome::Seen,
    Outcome::Indirect,
    Outcome::Resolved,
    Outcome::Fallback,
    Outcome::Applied,
    Outcome::Layer,
    Outcome::Off,
    Outcome::ImageMissing,
    Outcome::ImageView,
    Outcome::ImageAmbiguous,
    Outcome::DepthMissing,
    Outcome::DepthSize,
    Outcome::SameTexture,
    Outcome::NoHandle,
    Outcome::NoKernel,
];

impl Outcome {
    fn label(self, pass: Pass) -> &'static str {
        match (self, pass) {
            (Self::Applied, Pass::Radiance) => "captured",
            (Self::Applied, Pass::Air | Pass::Alpha) => "capped",
            (Self::Applied, Pass::History) => "held",
            (Self::Applied, _) => "applied",
            (Self::Seen, _) => "seen",
            (Self::Indirect, _) => "indirect",
            (Self::Resolved, _) => "resolved",
            (Self::Fallback, _) => "image_fallback",
            (Self::Layer, _) => "none_layer",
            (Self::Off, _) => "none_off",
            (Self::ImageMissing, _) => "none_image_missing",
            (Self::ImageView, _) => "none_image_view",
            (Self::ImageAmbiguous, _) => "none_image_ambiguous",
            (Self::DepthMissing, _) => "none_depth_missing",
            (Self::DepthSize, _) => "none_depth_size",
            (Self::SameTexture, _) => "none_same_texture",
            (Self::NoHandle, _) => "none_no_handle",
            (Self::NoKernel, _) => "none_no_kernel",
        }
    }

    /// Whether a once-log names the tables: the outcomes that say where
    /// the views were not.
    fn names_tables(self) -> bool {
        matches!(
            self,
            Self::Fallback
                | Self::ImageMissing
                | Self::ImageView
                | Self::ImageAmbiguous
                | Self::DepthMissing
                | Self::DepthSize
                | Self::SameTexture
        )
    }
}

/// Picks the image: the usual place's view when that place is declared,
/// or else, where `scans`, the one other candidate. A declared usual place
/// whose view is rejected (another format or shape) is `ImageView`, never a
/// look elsewhere: the other UAVs of that dispatch are the title's own
/// outputs then, and writing one of them could corrupt it. `fallback` is
/// set when the image came from another place.
fn pick_image<T>(
    usual_declared: bool,
    usual: impl FnOnce() -> Option<T>,
    scans: bool,
    others: impl FnOnce() -> Vec<T>,
    fallback: &mut bool,
) -> std::result::Result<T, Outcome> {
    if usual_declared {
        return usual().ok_or(Outcome::ImageView);
    }
    if !scans {
        return Err(Outcome::ImageMissing);
    }
    let mut others = others();
    match others.len() {
        0 => Err(Outcome::ImageMissing),
        1 => {
            *fallback = true;
            Ok(others.pop().expect("one"))
        }
        _ => Err(Outcome::ImageAmbiguous),
    }
}

fn slot(pass: Pass, outcome: Outcome) -> usize {
    pass as usize * OUTCOMES.len() + outcome as usize
}

/// The counts behind the report line.
struct Tally {
    counts: [AtomicU64; PASSES.len() * OUTCOMES.len()],
    /// Gather kernels encoded (`VICTORY_METAL_AMBIENT_GATHER_V2`), the mode they run
    /// in ([`GatherV2::index`]: what was built, not what was asked for) and the
    /// stand-ins whose `1` fell back to the base kernels.
    gathers: AtomicU64,
    gather_mode: AtomicU8,
    gather_fallbacks: AtomicU64,
    report: Mutex<Report>,
}

struct Report {
    cadence: super::metal_telemetry::Cadence,
    /// The counts at the last report.
    shown: [u64; PASSES.len() * OUTCOMES.len()],
    shown_gathers: u64,
    /// Frames since then; of those, frames with a diffuse dispatch seen and
    /// with the stand-in encoded after one.
    frames: u64,
    resolve_frames: u64,
    diffuse_frames: u64,
    last_seen: u64,
    last_applied: u64,
    /// The once-logs given: a bit for each pass and outcome.
    said: u128,
}

impl Tally {
    const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; PASSES.len() * OUTCOMES.len()],
            gathers: AtomicU64::new(0),
            gather_mode: AtomicU8::new(0),
            gather_fallbacks: AtomicU64::new(0),
            report: Mutex::new(Report {
                cadence: super::metal_telemetry::Cadence::new(),
                shown: [0; PASSES.len() * OUTCOMES.len()],
                shown_gathers: 0,
                frames: 0,
                resolve_frames: 0,
                diffuse_frames: 0,
                last_seen: 0,
                last_applied: 0,
                said: 0,
            }),
        }
    }

    fn note(&self, pass: Pass, outcome: Outcome) {
        self.counts[slot(pass, outcome)].fetch_add(1, Ordering::Relaxed);
    }

    fn note_gather(&self) {
        self.gathers.fetch_add(1, Ordering::Relaxed);
    }

    /// The gather mode a stand-in was built with, and whether that is `0` after `1`
    /// failed to build.
    fn set_gather(&self, built: GatherV2, fell_back: bool) {
        self.gather_mode.store(built.index(), Ordering::Relaxed);
        if fell_back {
            self.gather_fallbacks.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn total(&self, pass: Pass, outcome: Outcome) -> u64 {
        self.counts[slot(pass, outcome)].load(Ordering::Relaxed)
    }

    /// Whether this pass and outcome are new (each is said once).
    fn first(&self, pass: Pass, outcome: Outcome) -> bool {
        let bit = 1u128 << slot(pass, outcome);
        let mut report = self.report.lock().unwrap_or_else(|e| e.into_inner());
        let new = report.said & bit == 0;
        report.said |= bit;
        new
    }

    /// At the end of each presented frame: the report line, when one is due
    /// and anything was counted since the last.
    /// With the gather kernels encoded (`gather_v2_<built mode>=window/total`) while
    /// the built mode is not `0` or a `1` fell back (`gather_v2_fallbacks=<total>`).
    fn finish_frame(&self, frame: u64, frames_3d: u64) -> Option<String> {
        let mut report = self.report.lock().unwrap_or_else(|e| e.into_inner());
        report.frames += 1;
        let seen = self.total(Pass::Diffuse, Outcome::Seen);
        if seen != report.last_seen {
            report.last_seen = seen;
            report.resolve_frames += 1;
        }
        let applied = self.total(Pass::Diffuse, Outcome::Applied);
        if applied != report.last_applied {
            report.last_applied = applied;
            report.diffuse_frames += 1;
        }
        if !report.cadence.due(frame, frames_3d) {
            return None;
        }
        let mut entries = Vec::new();
        let mut any = false;
        for pass in PASSES {
            for outcome in OUTCOMES {
                let i = slot(pass, outcome);
                let total = self.counts[i].load(Ordering::Relaxed);
                if total == 0 {
                    continue;
                }
                let window = total - report.shown[i].min(total);
                any |= window != 0;
                report.shown[i] = total;
                entries.push(format!("{}_{}={window}/{total}", pass.label(), outcome.label(pass)));
            }
        }
        let gathers = self.gathers.load(Ordering::Relaxed);
        let built = GatherV2::from_index(self.gather_mode.load(Ordering::Relaxed));
        let fallbacks = self.gather_fallbacks.load(Ordering::Relaxed);
        if (built != GatherV2::Off || fallbacks != 0) && gathers != 0 {
            let window = gathers - report.shown_gathers.min(gathers);
            any |= window != 0;
            report.shown_gathers = gathers;
            entries.push(format!("gather_v2_{}={window}/{gathers}", built.label()));
            if fallbacks != 0 {
                entries.push(format!("gather_v2_fallbacks={fallbacks}"));
            }
        }
        let frames = std::mem::take(&mut report.frames);
        let resolve_frames = std::mem::take(&mut report.resolve_frames);
        let diffuse_frames = std::mem::take(&mut report.diffuse_frames);
        if !any {
            return None;
        }
        report.cadence.reported();
        Some(format!(
            "frames={frames} resolve_frames={resolve_frames} diffuse_frames={diffuse_frames} {}",
            entries.join(" ")
        ))
    }
}

#[cfg(windows)]
static TALLY: Tally = Tally::new();

/// Counts what came of a dispatch of `pass`.
#[cfg(windows)]
fn note(pass: Pass, outcome: Outcome) {
    TALLY.note(pass, outcome);
}

/// After each presented frame, with `Metal dropped work`: the stand-in's
/// counts (window/total) when a report is due.
#[cfg(windows)]
pub(crate) fn finish_frame(frame: u64, frames_3d: u64) {
    if let Some(summary) = TALLY.finish_frame(frame, frames_3d) {
        tracing::info!(frame, frames_3d, %summary, "Metal ambient stand-in (window/total)");
    }
}

/// Root parameter and table dword of the probes' radiance atlas skin
/// reads (R32_UINT, 7680x90 on Series S: RGB9E5 light).
pub(crate) const SKIN_ATLAS: (u8, u32) = (0, 968);
/// Root parameter and table dword of the probes' layered light skin reads
/// beside it (R32_UINT, 160x90x13: a spherical-harmonic set per texel).
pub(crate) const SKIN_LAYERS: (u8, u32) = (1, 80);

/// Whether skin's probe inputs get the ambient light: only on the ray-off
/// ambient path (`ambient`), and only with `VICTORY_SKIN_FILL=1` / `on`.
/// Off by default since 2026-12-01: with the fill the irises go black
/// (characters-skin: turquoise iris in 19 of 27 frames without it, 0 of 29
/// with it), and the skin without it is as bright (face Y 19.7 vs 19.8),
/// only slightly less saturated.
fn skin_enabled(ambient: bool, setting: Option<&str>) -> bool {
    ambient && setting.is_some_and(|v| matches!(v.trim(), "1" | "on"))
}

/// Which layers of [`SKIN_LAYERS`] get the light (`VICTORY_SKIN_LAYERS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkinLayers {
    Off,
    /// The first alone, the others 0: a spherical-harmonic set's constant
    /// term (the default).
    First,
    /// Every layer (lights NPC faces more).
    All,
}

impl SkinLayers {
    fn parse(setting: Option<&str>) -> Self {
        match setting.map(str::trim) {
            Some("off") => Self::Off,
            Some("all") => Self::All,
            _ => Self::First,
        }
    }
}

/// Whether `container` is a skin lighting material's: the `_SSS` sheen
/// materials, and with `wide` (`VICTORY_SKIN_WIDE=1`) the player's `SKIN`
/// ones too (which went see-through when filled at their draws).
pub(crate) fn is_skin_material(container: &[u8], wide: bool) -> bool {
    has_name(container, b"MATERIAL_SHEEN_ANISOTROPY_SSS") || (wide && has_name(container, b"SKIN"))
}

/// Whether a stage's tables give it both of skin's probe inputs, so the
/// screen-space skin passes (which read neither) are left alone.
pub(crate) fn reads_skin_inputs(used: &[victory_shader::UsedResource]) -> bool {
    use victory_shader::{ResourceType, RootType};
    let reads = |at: (u8, u32)| {
        used.iter().any(|u| {
            u.kind == ResourceType::Srv && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == at
        })
    };
    reads(SKIN_ATLAS) && reads(SKIN_LAYERS)
}

/// The atlases filled in the frame being recorded: each gets the light
/// once a frame, before its first skin draw.
#[derive(Debug, Default)]
pub(crate) struct SkinFrames {
    frame: Option<u64>,
    atlases: Vec<usize>,
}

impl SkinFrames {
    /// Whether `atlas` is not filled yet in `frame` (it is from now on).
    pub(crate) fn first(&mut self, frame: u64, atlas: usize) -> bool {
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.atlases.clear();
        }
        if self.atlases.contains(&atlas) {
            return false;
        }
        self.atlases.push(atlas);
        true
    }
}

// D3D12_TEXTURE2D_SRV puts PlaneSlice at word 6; array SRVs put it
// at word 8. The format must independently describe a depth plane.
fn depth_plane(format: u32, plane: u32) -> bool {
    plane == 0 && matches!(format, 0 | 19..=21 | 39..=41 | 44..=46)
}

/// Whether the SRV words `depth` show the depth plane of the subresources
/// the stencil SRV words `stencil` show, both views of one texture (the
/// caller compares the resources): X32_TYPELESS_G8X24 goes with
/// R32_FLOAT_X8X24, X24_TYPELESS_G8 with R24_UNORM_X8, both whole 2D views
/// of the same mips, the depth one unswizzled. Some variants of the diffuse
/// resolve bind the stencil plane where the scene depth usually is, and
/// read the depth plane through another slot besides other depth-format
/// views (history, a reduced copy), so only this view is the scene depth
/// (port of TaynanGT/Vice-Tay #206, 292adb5a; cblvictoryvi d5608c8).
fn is_depth_companion(stencil: &[u32; 10], depth: &[u32; 10]) -> bool {
    use crate::resource::pc_format;
    const TEXTURE2D: u32 = 4;
    const DEFAULT_MAPPING: u32 = 0x1688;
    let expected = match pc_format(stencil[0]) {
        22 => 21, // X32_TYPELESS_G8X24_UINT → R32_FLOAT_X8X24_TYPELESS
        47 => 46, // X24_TYPELESS_G8_UINT → R24_UNORM_X8_TYPELESS
        _ => return false,
    };
    // D3D12_TEX2D_SRV: MostDetailedMip 4, MipLevels 5, PlaneSlice 6,
    // ResourceMinLODClamp 7.
    stencil[1] == TEXTURE2D
        && depth[1] == TEXTURE2D
        && stencil[6] == 1
        && depth[6] == 0
        && pc_format(depth[0]) == expected
        && depth[2] == DEFAULT_MAPPING
        && stencil[4..6] == depth[4..6]
        && stencil[7] == depth[7]
}

/// The kept light's cells and the points' harmonics (VIctory-NVIDIA's CX, CY,
/// PX, PY): textures of the helper, laid out as the kernels read them.
const CELLS: [u32; 2] = [64, 36];
const POINTS: [u32; 2] = [160, 90];
/// Rows 0..36 the cells' light, 36..72 where they are, row 72 the slow mean
/// (texel 0, alpha: kept once) and the points' state (texel 1, x: gathered).
const CELLS_TEXTURE: [u32; 2] = [CELLS[0], 2 * CELLS[1] + 1];
/// Three texels a point: red, green and blue, each a direction and a mean.
const POINTS_TEXTURE: [u32; 2] = [3 * POINTS[0], POINTS[1]];

/// Cells a tile of `gather_points_tg` holds in threadgroup memory (`GATHER_TILE`).
const GATHER_TILE: u32 = 256;

/// `VICTORY_METAL_AMBIENT_GATHER_V2` (G4): how the points are gathered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum GatherV2 {
    /// Unset or `0`: `gather_points` in groups of `[8, 2, 1]`, as before.
    Off,
    /// `a`: the same kernel in groups of `[32, 2, 1]`.
    Shape,
    /// `1`: `gather_points_tg` (cells tiled through threadgroup memory) in groups of `[32, 2, 1]`.
    Tiled,
}

impl GatherV2 {
    /// The mode, and the value when it names none (read as off, with a warning).
    fn parse(set: Option<&str>) -> (Self, Option<&str>) {
        match set.map(str::trim) {
            None | Some("" | "0") => (Self::Off, None),
            Some("a") => (Self::Shape, None),
            Some("1") => (Self::Tiled, None),
            Some(other) => (Self::Off, Some(other)),
        }
    }

    /// For [`Tally`]'s atomic: `0`, `a`, `1` as 0, 1, 2.
    fn index(self) -> u8 {
        self as u8
    }

    fn from_index(index: u8) -> Self {
        match index {
            1 => Self::Shape,
            2 => Self::Tiled,
            _ => Self::Off,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Shape => "a",
            Self::Tiled => "1",
        }
    }

    fn threads_per_group(self) -> [u64; 3] {
        match self {
            Self::Off => [8, 2, 1],
            Self::Shape | Self::Tiled => [32, 2, 1],
        }
    }

    /// Groups over the [`POINTS`] (the shapes divide them).
    fn groups(self) -> [u64; 3] {
        let [x, y, _] = self.threads_per_group();
        [u64::from(POINTS[0]) / x, u64::from(POINTS[1]) / y, 1]
    }

    /// The kernel for a float (`false`) or native (`true`) depth.
    fn kernel(self, native: bool) -> &'static str {
        match (self, native) {
            (Self::Tiled, false) => "gather_tg_float",
            (Self::Tiled, true) => "gather_tg_depth",
            (_, false) => "gather_float",
            (_, true) => "gather_depth",
        }
    }
}

/// The cells `gather_points_tg` loads for tile `tile` of [`GATHER_TILE`]: thread `tid`
/// of `threads` takes `j = tid, tid + threads, ..` below the tile's count (the last tile
/// stops at `cells`). Each `(j, i = tile * GATHER_TILE + j)`, as the kernel loops.
fn tile_loads(tile: u32, tid: u32, threads: u32, cells: u32) -> impl Iterator<Item = (u32, u32)> {
    let base = tile * GATHER_TILE;
    let count = GATHER_TILE.min(cells - base);
    (tid..count).step_by(threads as usize).map(move |j| (j, base + j))
}

/// Tiles over `cells` (`GATHER_TILES`).
const fn gather_tiles(cells: u32) -> u32 {
    cells.div_ceil(GATHER_TILE)
}

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Set by `defines` ahead of this source (VICTORY_AMBIENT_FLOOR,
// VICTORY_AMBIENT_KEEP_MAGENTA, VICTORY_AMBIENT_DROP, VICTORY_AMBIENT_NEAR);
// these are the defaults.
#ifndef AMBIENT_FLOOR
#define AMBIENT_FLOOR 0.05
#endif
#ifndef PROBE_MAGENTA
#define PROBE_MAGENTA 1
#endif
#ifndef PROBE_BLUE
#define PROBE_BLUE 1
#endif
#ifndef PROBE_GREEN
#define PROBE_GREEN 0
#endif
#ifndef NEAR_FOUND
#define NEAR_FOUND 0
#endif
// VICTORY_AMBIENT_TRY (each off by default).
#ifndef SKY_UNDER_ESTIMATE
#define SKY_UNDER_ESTIMATE 1
#endif
#ifndef SHADE_TITLE
#define SHADE_TITLE 0
#endif
#ifndef TITLE_BOUND
#define TITLE_BOUND 4.0
#endif
#ifndef DIFFUSE_DITHER
#define DIFFUSE_DITHER 1
#endif

constant float3 luma = float3(0.2126, 0.7152, 0.0722);
constant float near_z = 0.1;
constant float tan_y = 0.45;

#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
// The slow mean of the kept light (alpha: kept once) and the points' state.
constant uint MEAN_ROW = 2 * CY;

struct Settings {
    float level;    // the estimate's share of the diffuse light (0: the sky's)
    float specular; // its share in the reflections that found nothing
    float air;      // the most the air scatters, a multiple of the light around
    float held;     // the most the title's reflections hold of the ambient light
    float least;    // and the least
    float alpha;    // the most transparent surfaces are lit, a multiple of the light around
    float fill;     // the least diffuse light, a warm fill
    float fresh;    // seconds after a jump of the light around in which the title's is bounded by it
};

// By the bits: fast math may fold isfinite() to true.
bool all_finite(float4 v) {
    return all((as_type<uint4>(v) & 0x7f800000u) != 0x7f800000u);
}

kernel void sky_mean(texture2d<float, access::read> sky [[texture(0)]],
                     texture2d<float, access::read_write> mean [[texture(1)]],
                     constant float &follow [[buffer(3)]]) {
    uint2 size = uint2(sky.get_width(), sky.get_height());
    float3 total = 0.0;
    uint counted = 0;
    for (uint y = 0; y < 8; ++y) {
        for (uint x = 0; x < 8; ++x) {
            float3 color = sky.read((uint2(x, y) * 2 + 1) * size / 16).rgb;
            // A NaN or Inf texel is skipped: the mean is kept from frame to
            // frame, so one bad frame would darken the ambient light for good.
            if (!all_finite(float4(color, 0.0))) continue;
            // Cap the sun's texels: it already lights the scene directly.
            total += clamp(color, 0.0, 8.0);
            ++counted;
        }
    }
    if (counted == 0) return;
    float3 color = total / float(counted);
    float4 measured = float4(color, dot(color, luma));
    float4 previous = mean.read(uint2(0));
    // Adapt immediately to a large change in either direction, and start
    // over from a mean that is not a number.
    bool jumped = !all_finite(previous)
        || max(measured.a, previous.a) > 3.0 * max(min(measured.a, previous.a), 1e-5);
    // Not mix(.., 1.0): that keeps a NaN of `previous`.
    mean.write(jumped ? measured : mix(previous, measured, follow), uint2(0));
}

float3 ambient_from_sky(float4 sky) {
    float3 night = float3(0.6, 0.75, 1.0);
    float3 tint = mix(float3(1.0), sky.rgb / max(sky.a, 1e-6), 0.5);
    return mix(night, tint, saturate(sky.a / 0.05)) * (0.36 * pow(sky.a, 0.4) + AMBIENT_FLOOR);
}

// Reject magenta, blue-heavy violet and neon green probe garbage. Sky has
// more green than the first two.
float3 without_probe_garbage(float3 was) {
#if PROBE_MAGENTA
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
#endif
#if PROBE_BLUE
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
#endif
#if PROBE_GREEN
    if (was.g > 1.8 * max(was.r, was.b) && was.g > 0.05) was = 0.0;
#endif
    return was;
}

float depth_at(texture2d<float, access::read> depth, uint2 p) {
    return depth.read(p).r;
}

float depth_at(depth2d<float> depth, uint2 p) {
    constexpr sampler nearest(coord::pixel, address::clamp_to_edge, filter::nearest);
    return depth.sample(nearest, float2(p) + 0.5);
}

float3 view_position(int2 p, uint2 size, float z) {
    float2 ndc = (float2(p) + 0.5) / float2(size) * 2.0 - 1.0;
    return float3(ndc.x * float(size.x) / float(size.y), -ndc.y, 1.0 / tan_y) * (tan_y * z);
}

template <typename Depth>
float3 seen(Depth depth, int2 p, uint2 size) {
    float z = near_z / max(depth_at(depth, uint2(clamp(p, int2(0), int2(size) - 1))), 1e-7);
    return view_position(p, size, z);
}

// The estimate's points no farther than 1000 m (the sky), as VIctory-NVIDIA has them.
template <typename Depth>
float3 seen_near(Depth depth, int2 p, uint2 size) {
    float3 c = seen(depth, p, size);
    return c * (min(c.z, 1000.0) / max(c.z, 1e-9));
}

template <typename Depth>
float3 surface_normal(Depth depth, int2 p, uint2 size, float3 c) {
    float3 left = seen(depth, p + int2(-1, 0), size);
    float3 right = seen(depth, p + int2(1, 0), size);
    float3 up = seen(depth, p + int2(0, -1), size);
    float3 down = seen(depth, p + int2(0, 1), size);
    float3 dx = abs(left.z - c.z) < abs(right.z - c.z) ? c - left : right - c;
    float3 dy = abs(up.z - c.z) < abs(down.z - c.z) ? c - up : down - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    return dot(n, c) > 0.0 ? -n : n;
}

float dither(int2 p) {
    return fract(52.9829189 * fract(dot(float2(p), float2(0.06711056, 0.00583715))));
}

template <typename Depth>
float open_to_light(Depth depth, int2 p, uint2 size, float3 c, float3 n, float pixels) {
    constexpr float radius = 0.6;
    float noise = DIFFUSE_DITHER ? dither(p) : 0.0;
    float sum = 0.0;
    for (uint i = 0; i < 16; ++i) {
        float angle = i * 2.399963 + noise * 6.2831853;
        float2 offset = float2(cos(angle), sin(angle)) * (sqrt((i + 0.5) / 16.0) * pixels);
        float3 v = seen(depth, p + int2(round(offset)), size) - c;
        float dist2 = dot(v, v);
        float above = dot(v, n) - 0.004 * c.z - 0.005;
        sum += max(above, 0.0) * rsqrt(dist2 + 1e-6) * saturate(1.0 - dist2 / (radius * radius));
    }
    return saturate(1.0 - 0.125 * sum);
}

float3 unpack_rgb9e5(uint packed) {
    return float3(packed & 511u, (packed >> 9) & 511u, (packed >> 18) & 511u)
        * exp2(float(packed >> 27) - 24.0);
}

uint pack_rgb9e5(float3 color) {
    color = clamp(color, 0.0, 65408.0);
    float largest = max(color.r, max(color.g, color.b));
    int e = clamp(int(floor(log2(max(largest, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (largest * scale >= 511.5 && e < 31) {
        ++e;
        scale *= 0.5;
    }
    uint3 m = min(uint3(color * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

// R11G11B10_FLOAT seen as 32-bit integers: each channel is a half without
// its sign and lowest mantissa bits.
float3 unpack_r11g11b10(uint v) {
    return float3(float(as_type<half>(ushort((v & 0x7ffu) << 4))),
                  float(as_type<half>(ushort(((v >> 11) & 0x7ffu) << 4))),
                  float(as_type<half>(ushort(((v >> 22) & 0x3ffu) << 5))));
}

uint pack_r11g11b10(float3 c) {
    c = clamp(c, 0.0, 65000.0);
    uint r = (uint(as_type<ushort>(half(c.r))) >> 4) & 0x7ffu;
    uint g = (uint(as_type<ushort>(half(c.g))) >> 4) & 0x7ffu;
    uint b = (uint(as_type<ushort>(half(c.b))) >> 5) & 0x3ffu;
    return r | (g << 11) | (b << 22);
}

// Whether a cache was kept and the points were gathered from it since.
bool estimate_ready(texture2d<float, access::read> cells) {
    return cells.read(uint2(0, MEAN_ROW)).a > 0.0 && cells.read(uint2(1, MEAN_ROW)).x > 0.0;
}

// The light the points around `p` send along `dir` (VIctory-NVIDIA's raise
// and reflect_light): between the four points around, those at its own
// depth first; `spread` the direction's share, `bounds` how far from the
// mean it goes; then a fifth of the slow mean (what is not on screen), times
// `level`.
template <typename Depth>
float3 estimate(Depth depth, texture2d<float, access::read> points, texture2d<float, access::read> cells,
                int2 p, uint2 size, float jitter, float3 dir, float spread, float2 bounds, float level) {
    float cz = seen_near(depth, p, size).z;
    float2 g = (float2(p) + 0.5) / float2(size) * float2(PX, PY) - 0.5 + jitter;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0.0, sg = 0.0, sb = 0.0;
    float sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0), int2(PX - 1, PY - 1));
        float z = seen_near(depth, int2((float2(q) + 0.5) * float2(size) / float2(PX, PY)), size).z;
        float2 b = float2((k & 1) != 0 ? f.x : 1.0 - f.x, (k >> 1) != 0 ? f.y : 1.0 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - cz) / cz);
        sr += w * points.read(uint2(q.x * 3, q.y));
        sg += w * points.read(uint2(q.x * 3 + 1, q.y));
        sb += w * points.read(uint2(q.x * 3 + 2, q.y));
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    float3 found = all + spread * float3(dot(sr.xyz, dir), dot(sg.xyz, dir), dot(sb.xyz, dir)) / sum;
    found = clamp(found, bounds.x * all, bounds.y * all);
    found = mix(found, cells.read(uint2(0, MEAN_ROW)).rgb, 0.2) * level;
    return all_finite(float4(found, 0.0)) ? max(found, 0.0) : float3(0.0);
}

// The cache the title keeps of what visible surfaces send out, averaged in
// CX x CY cells of 25 samples each. Lamps and glints count, but not for
// everything.
kernel void keep(texture2d<float, access::read> radiance [[texture(0)]],
                 texture2d<float, access::write> cells [[texture(3)]],
                 uint2 at [[thread_position_in_grid]]) {
    if (any(at >= uint2(CX, CY))) return;
    uint2 size = uint2(radiance.get_width(), radiance.get_height());
    float3 sum = 0.0;
    for (uint y = 0; y < 5; ++y) {
        for (uint x = 0; x < 5; ++x) {
            uint2 p = uint2((float2(at) + (float2(x, y) + 0.5) / 5.0) * float2(size) / float2(CX, CY));
            float3 c = radiance.read(min(p, size - 1)).rgb;
            c = all_finite(float4(c, 0.0)) ? max(c, 0.0) : float3(0.0);
            sum += c / max(1.0, dot(c, luma) / 20.0);
        }
    }
    cells.write(float4(sum / 25.0, 1.0), at);
}

// The slow mean of the cells, for what is not on screen. `keep`: the share
// of the way it goes, the jump factor (0: none) and the seconds since the
// last keep.
kernel void keep_mean(texture2d<float, access::read_write> cells [[texture(3)]],
                      constant float4 &keep [[buffer(3)]]) {
    float3 sum = 0.0;
    for (uint y = 0; y < CY; ++y) {
        for (uint x = 0; x < CX; ++x) {
            sum += cells.read(uint2(x, y)).rgb;
        }
    }
    float3 now = sum / float(CELLS);
    float4 was = cells.read(uint2(0, MEAN_ROW));
    bool seeded = was.a > 0.0 && all_finite(was);
    // A change by more than the jump factor either way is a new room: taken at once.
    float a = max(dot(now, luma), 1e-5), b = max(dot(was.rgb, luma), 1e-5);
    bool jumped = seeded && keep.y > 0.0 && max(a / b, b / a) > keep.y;
    // Alpha: the seconds since the light around last jumped, from 0.001 (0: nothing kept).
    float age = seeded && !jumped ? was.a + keep.z : 0.001;
    cells.write(float4(seeded && !jumped ? mix(was.rgb, now, keep.x) : now, age), uint2(0, MEAN_ROW));
}

// Where the cells are, from this dispatch's depth.
template <typename Depth>
void place_cells(Depth depth, texture2d<float, access::write> cells, uint2 at) {
    if (any(at >= uint2(CX, CY))) return;
    uint2 size = uint2(depth.get_width(), depth.get_height());
    int2 pixel = int2((float2(at) + 0.5) * float2(size) / float2(CX, CY));
    float d = depth_at(depth, uint2(pixel));
    float z = min(near_z / max(d, 1e-7), 1000.0);
    // Reversed-Z clear depth is sky. Its projected area must not dilute
    // bounce from the nearby surfaces, particularly under a dark sky.
    float area = d > 0.0 ? z * z : 0.0;
    cells.write(float4(view_position(pixel, size, z), area), uint2(at.x, CY + at.y));
}

// Each point: the cells' light weighted by the share of its surroundings
// they cover, a mean and a direction for each of red, green and blue.
template <typename Depth>
void gather_points(Depth depth, texture2d<float, access::read_write> cells,
                   texture2d<float, access::write> points, uint2 at) {
    if (any(at >= uint2(PX, PY))) return;
    uint2 size = uint2(depth.get_width(), depth.get_height());
    float3 p = seen_near(depth, int2((float2(at) + 0.5) * float2(size) / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0.0;
    float3 toward = 0.0, light = 0.0, red = 0.0, green = 0.0, blue = 0.0;
    for (uint i = 0; i < CELLS; ++i) {
        uint2 cell = uint2(i % CX, i / CX);
        float4 c = cells.read(uint2(cell.x, CY + cell.y));
        float3 l = cells.read(cell).rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * l;
        red += w * l.r * dir;
        green += w * l.g * dir;
        blue += w * l.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    points.write(float4(red / whole - light.r * toward, light.r), uint2(at.x * 3, at.y));
    points.write(float4(green / whole - light.g * toward, light.g), uint2(at.x * 3 + 1, at.y));
    points.write(float4(blue / whole - light.b * toward, light.b), uint2(at.x * 3 + 2, at.y));
    if (all(at == uint2(0))) cells.write(float4(1.0), uint2(1, MEAN_ROW));
}

template <typename Depth>
void diffuse(texture2d<uint, access::read_write> image, Depth depth,
             texture2d<float, access::read> mean, texture2d<float, access::read> cells,
             texture2d<float, access::read> points, constant Settings &s, uint2 at) {
    uint2 size = uint2(image.get_width(), image.get_height());
    if (any(at >= size)) return;
    float3 c = seen(depth, int2(at), size);
    float pixels = 0.6 * float(size.y) / (2.0 * tan_y * c.z);
    float3 n = surface_normal(depth, int2(at), size, c);
    float shade = 1.0;
    if (pixels >= 1.5) {
        shade = open_to_light(depth, int2(at), size, c, n, min(pixels, 128.0));
    }
    float3 found = ambient_from_sky(mean.read(uint2(0)));
    if (s.level > 0.0 && estimate_ready(cells)) {
        // Which four points is dithered a little.
        float jitter = DIFFUSE_DITHER ? (dither(int2(at)) - 0.5) * 0.5 : 0.0;
        float3 bounce = estimate(depth, points, cells, int2(at), size, jitter, n, 1.2, float2(0.2, 2.5), s.level);
#if SKY_UNDER_ESTIMATE
        found = max(found, bounce);
#else
        found = bounce;
#endif
    }
    // VICTORY_AMBIENT_FILL: at least a warm fill, shaded in creases with the rest.
    if (s.fill > 0.0) found = max(found, float3(1.0, 0.98, 0.94) * s.fill);
    found *= shade;
    float3 was = without_probe_garbage(unpack_rgb9e5(image.read(at).x));
#if SHADE_TITLE
    was *= shade;
#endif
    // The title's light may be TITLE_BOUND (4) times the estimate; for
    // `fresh` seconds after the light around jumped (a new room) no more than
    // the estimate, as its history still holds the place before.
    float4 kept = cells.read(uint2(0, MEAN_ROW));
    float bound = s.fresh > 0.0 && kept.a > 0.0 ? mix(1.0, TITLE_BOUND, saturate(kept.a / s.fresh)) : TITLE_BOUND;
    float top = max(dot(found, luma) * bound, 1e-6);
    was *= min(1.0, top / max(dot(was, luma), 1e-6));
#if NEAR_FOUND
    // Near surfaces take the estimate: the ray-less resolve leaves stale
    // 16x16 tiles where its probes found nothing. From 100 m to 250 m the
    // title's light comes back, for the sky's.
    float far_off = saturate((c.z - 100.0) / 150.0);
    image.write(uint4(pack_rgb9e5(mix(found, max(was, found), far_off))), at);
#else
    image.write(uint4(pack_rgb9e5(max(was, found))), at);
#endif
}

template <typename Depth>
void opaque_reflection(texture2d<float, access::write> image, Depth depth,
                       texture2d<float, access::read> mean, texture2d<float, access::read> cells,
                       texture2d<float, access::read> points, constant Settings &s, uint2 at) {
    uint2 size = uint2(image.get_width(), image.get_height());
    if (any(at >= size)) return;
    uint2 full = uint2(depth.get_width(), depth.get_height());
    int2 p = int2((float2(at) + 0.5) * float2(full) / float2(size));
    float3 c = seen(depth, p, full);
    if (c.z >= 999.0) return; // Preserve sky pixels.
    float3 ray = reflect(normalize(c), surface_normal(depth, p, full, c));
    float sky_share = mix(0.08, 0.28, saturate(0.5 + 0.5 * ray.y));
    float3 found = ambient_from_sky(mean.read(uint2(0))) * sky_share;
    if (s.specular > 0.0 && estimate_ready(cells)) {
        found = estimate(depth, points, cells, p, full, 0.0, ray, 2.0, float2(0.1, 3.0), s.specular);
    }
    image.write(float4(found, 1.0), at);
}

using ColorDepth = texture2d<float, access::read>;
using NativeDepth = depth2d<float>;

#define PASS(name, pixel, access_mode, depth_type, apply) \
kernel void name(texture2d<pixel, access::access_mode> image [[texture(0)]], \
                 depth_type depth [[texture(1)]], \
                 texture2d<float, access::read> mean [[texture(2)]], \
                 texture2d<float, access::read> cells [[texture(3)]], \
                 texture2d<float, access::read> points [[texture(4)]], \
                 constant Settings &s [[buffer(4)]], \
                 uint2 at [[thread_position_in_grid]]) { apply(image, depth, mean, cells, points, s, at); }

PASS(diffuse_float, uint, read_write, ColorDepth, diffuse)
PASS(diffuse_depth, uint, read_write, NativeDepth, diffuse)
PASS(reflect_float, float, write, ColorDepth, opaque_reflection)
PASS(reflect_depth, float, write, NativeDepth, opaque_reflection)

#define ESTIMATE(suffix, depth_type) \
kernel void place_##suffix(depth_type depth [[texture(1)]], \
                           texture2d<float, access::write> cells [[texture(3)]], \
                           uint2 at [[thread_position_in_grid]]) { place_cells(depth, cells, at); } \
kernel void gather_##suffix(depth_type depth [[texture(1)]], \
                            texture2d<float, access::read_write> cells [[texture(3)]], \
                            texture2d<float, access::write> points [[texture(4)]], \
                            uint2 at [[thread_position_in_grid]]) { gather_points(depth, cells, points, at); }

ESTIMATE(float, ColorDepth)
ESTIMATE(depth, NativeDepth)

// No more than `multiple` times the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is). The volume is
// R11G11B10_FLOAT seen as 32-bit integers (read and write in one kernel).
void cap_volume(texture3d<uint, access::read_write> scattered, texture2d<float, access::read> cells,
                texture2d<float, access::read> points, float multiple, uint3 at) {
    uint3 size = uint3(scattered.get_width(), scattered.get_height(), scattered.get_depth());
    if (any(at >= size) || multiple <= 0.0 || !estimate_ready(cells)) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(size.xy) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    float3 seen_there = float3(points.read(uint2(q.x * 3, q.y)).w,
                               points.read(uint2(q.x * 3 + 1, q.y)).w,
                               points.read(uint2(q.x * 3 + 2, q.y)).w);
    float far = float(at.z) / float(size.z);
    float cap = multiple * mix(dot(cells.read(uint2(0, MEAN_ROW)).rgb, luma), dot(seen_there, luma), far);
    float3 c = unpack_r11g11b10(scattered.read(at).x);
    if (!all_finite(float4(c, 0.0))) return;
    float has = dot(c, luma);
    if (has > cap) scattered.write(uint4(pack_r11g11b10(c * (cap / has))), at);
}

// What the air scatters (VICTORY_AMBIENT_AIR).
kernel void clear_air(texture3d<uint, access::read_write> scattered [[texture(0)]],
                      texture2d<float, access::read> cells [[texture(3)]],
                      texture2d<float, access::read> points [[texture(4)]],
                      constant Settings &s [[buffer(4)]],
                      uint3 at [[thread_position_in_grid]]) {
    cap_volume(scattered, cells, points, s.air, at);
}

// The light of transparent surfaces and particles (VICTORY_AMBIENT_ALPHA).
kernel void clear_alpha(texture3d<uint, access::read_write> scattered [[texture(0)]],
                        texture2d<float, access::read> cells [[texture(3)]],
                        texture2d<float, access::read> points [[texture(4)]],
                        constant Settings &s [[buffer(4)]],
                        uint3 at [[thread_position_in_grid]]) {
    cap_volume(scattered, cells, points, s.alpha, at);
}

// The title's reflections held to a part of the ambient light (Belobug's
// hold): no brighter than `held` of it, no darker than `least`.
kernel void hold_history(texture2d<uint, access::read_write> image [[texture(0)]],
                         texture2d<float, access::read> mean [[texture(2)]],
                         texture2d<float, access::read> cells [[texture(3)]],
                         constant Settings &s [[buffer(4)]],
                         uint2 at [[thread_position_in_grid]]) {
    if (any(at >= uint2(image.get_width(), image.get_height()))) return;
    float4 kept = cells.read(uint2(0, MEAN_ROW));
    float3 around = s.level > 0.0 && kept.a > 0.0 ? kept.rgb * s.level : ambient_from_sky(mean.read(uint2(0)));
    float3 seen_there = unpack_rgb9e5(image.read(at).x);
    float most = dot(around, luma) * s.held;
    float has = dot(seen_there, luma);
    float3 floor_light = around * s.least;
    if (s.held > 0.0 && has > most) {
        image.write(uint4(pack_rgb9e5(seen_there * (most / max(has, 1e-9)))), at);
    } else if (has < dot(floor_light, luma)) {
        image.write(uint4(pack_rgb9e5(floor_light)), at);
    }
}

// Skin's probe inputs: the ambient floor, never darker than the title's.
kernel void skin_atlas(texture2d<uint, access::read_write> atlas [[texture(0)]],
                       texture2d<float, access::read> mean [[texture(2)]],
                       uint2 at [[thread_position_in_grid]]) {
    if (any(at >= uint2(atlas.get_width(), atlas.get_height()))) return;
    float3 found = ambient_from_sky(mean.read(uint2(0)));
    float3 was = without_probe_garbage(unpack_rgb9e5(atlas.read(at).x));
    atlas.write(uint4(pack_rgb9e5(max(was, found))), at);
}

uint skin_layer(texture2d<float, access::read> mean, uint layer, uint first_only) {
    return (first_only == 0 || layer == 0) ? pack_rgb9e5(ambient_from_sky(mean.read(uint2(0)))) : 0u;
}

kernel void skin_layers_array(texture2d_array<uint, access::write> layers [[texture(0)]],
                              texture2d<float, access::read> mean [[texture(2)]],
                              constant uint &first_only [[buffer(3)]],
                              uint3 at [[thread_position_in_grid]]) {
    if (any(at >= uint3(layers.get_width(), layers.get_height(), layers.get_array_size()))) return;
    layers.write(uint4(skin_layer(mean, at.z, first_only)), at.xy, at.z);
}

kernel void skin_layers_volume(texture3d<uint, access::write> layers [[texture(0)]],
                               texture2d<float, access::read> mean [[texture(2)]],
                               constant uint &first_only [[buffer(3)]],
                               uint3 at [[thread_position_in_grid]]) {
    if (any(at >= uint3(layers.get_width(), layers.get_height(), layers.get_depth()))) return;
    layers.write(uint4(skin_layer(mean, at.z, first_only)), at);
}
"#;

/// `VICTORY_METAL_AMBIENT_GATHER_V2=1`'s kernels, put after [`SOURCE`] (whose constants,
/// `seen_near` and depth types they use) in a library of their own: built only under `1`,
/// so `0` and `a` build [`SOURCE`] alone, and its failure leaves the base kernels.
const GATHER_TG_SOURCE: &str = r#"
// gather_points_tg: cells a tile of threadgroup memory holds, and the tiles.
#define GATHER_TILE 256
#define GATHER_TILES ((CELLS + GATHER_TILE - 1) / GATHER_TILE)

// gather_points with the cells read a tile at a time into threadgroup memory
// (VICTORY_METAL_AMBIENT_GATHER_V2=1): the same sums in the same order. Every
// thread of the group loads its share and meets every barrier; one outside
// the points neither sums nor writes.
template <typename Depth>
void gather_points_tg(Depth depth, texture2d<float, access::read_write> cells,
                      texture2d<float, access::write> points, uint2 at, uint tid, uint threads,
                      threadgroup float4 *pos, threadgroup float4 *lit) {
    bool inside = all(at < uint2(PX, PY));
    uint2 size = uint2(depth.get_width(), depth.get_height());
    uint2 q = min(at, uint2(PX - 1, PY - 1));
    float3 p = seen_near(depth, int2((float2(q) + 0.5) * float2(size) / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0.0;
    float3 toward = 0.0, light = 0.0, red = 0.0, green = 0.0, blue = 0.0;
    for (uint t = 0; t < GATHER_TILES; ++t) {
        uint base = t * GATHER_TILE;
        uint count = min(uint(GATHER_TILE), uint(CELLS) - base);
        for (uint j = tid; j < count; j += threads) {
            uint i = base + j;
            uint2 cell = uint2(i % CX, i / CX);
            pos[j] = cells.read(uint2(cell.x, CY + cell.y));
            lit[j] = float4(cells.read(cell).rgb, 0.0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (inside) {
            for (uint j = 0; j < count; ++j) {
                float4 c = pos[j];
                float3 l = lit[j].rgb;
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w / (dd + r2);
                float3 dir = d / sqrt(dd + 0.25 * r2);
                whole += w;
                toward += w * dir;
                light += w * l;
                red += w * l.r * dir;
                green += w * l.g * dir;
                blue += w * l.b * dir;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!inside) return;
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    points.write(float4(red / whole - light.r * toward, light.r), uint2(at.x * 3, at.y));
    points.write(float4(green / whole - light.g * toward, light.g), uint2(at.x * 3 + 1, at.y));
    points.write(float4(blue / whole - light.b * toward, light.b), uint2(at.x * 3 + 2, at.y));
    if (all(at == uint2(0))) cells.write(float4(1.0), uint2(1, MEAN_ROW));
}

#define GATHER_TG(suffix, depth_type) \
kernel void gather_tg_##suffix(depth_type depth [[texture(1)]], \
                               texture2d<float, access::read_write> cells [[texture(3)]], \
                               texture2d<float, access::write> points [[texture(4)]], \
                               uint2 at [[thread_position_in_grid]], \
                               uint tid [[thread_index_in_threadgroup]], \
                               uint2 group [[threads_per_threadgroup]]) { \
    threadgroup float4 pos[GATHER_TILE]; \
    threadgroup float4 lit[GATHER_TILE]; \
    gather_points_tg(depth, cells, points, at, tid, group.x * group.y, pos, lit); \
}

GATHER_TG(float, ColorDepth)
GATHER_TG(depth, NativeDepth)
"#;

#[cfg(windows)]
#[allow(unused_imports)]
pub(crate) use native::{Ambient, AmbientDispatch, SkinFill, skin_wide};

#[cfg(windows)]
mod native {
    use std::cell::{Cell, OnceCell};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use victory_metal::sys::{self, WMTPixelFormat as Format, WMTTextureType as TextureType};
    use victory_metal::texture::TextureDescriptor;
    use victory_metal::{Compute, ComputePipeline, Device, Object, Pool, Result};
    use victory_shader::{ResourceType, RootType, UsedResource};

    use super::{
        CELLS_TEXTURE, GATHER_TG_SOURCE, GatherV2, Outcome, POINTS_TEXTURE, Pass, SOURCE, SKIN_ATLAS, SKIN_LAYERS, Settings, Shading, SkinFrames,
        SkinLayers, TALLY, depth_plane, is_depth_companion, note, pick_image, preferred_depth, reads_skin_inputs,
        reflection_depth, reflection_layer, skin_enabled, sky_follow, switched_on,
    };
    use crate::backend::metal::MetalBackend;
    use crate::backend::metal_texture::MetalTexture;
    use crate::descriptor::{self, View};
    use crate::pipeline::{Shader, metal_rays_enabled};
    use crate::resource::pc_format;

    fn settings() -> Settings {
        static SET: OnceLock<Settings> = OnceLock::new();
        *SET.get_or_init(|| {
            let var = |name| std::env::var(name).ok();
            Settings::parse(
                metal_rays_enabled(),
                var("VICTORY_AMBIENT").as_deref(),
                var("VICTORY_AMBIENT_SPECULAR").as_deref(),
                var("VICTORY_AMBIENT_AIR").as_deref(),
                var("VICTORY_AMBIENT_REFLECT").as_deref(),
            )
            .tune(
                var("VICTORY_AMBIENT_ALPHA").as_deref(),
                var("VICTORY_AMBIENT_FILL").as_deref(),
                var("VICTORY_AMBIENT_SETTLE").as_deref(),
            )
        })
    }

    /// `VICTORY_AMBIENT_TRUE_DEPTH=1`.
    fn true_depth() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switched_on(std::env::var("VICTORY_AMBIENT_TRUE_DEPTH").ok().as_deref()))
    }

    fn ambient_enabled() -> bool {
        settings().on()
    }

    fn shading() -> Shading {
        static SET: OnceLock<Shading> = OnceLock::new();
        *SET.get_or_init(|| {
            let var = |name| std::env::var(name).ok();
            Shading::parse(
                var("VICTORY_AMBIENT_FLOOR").as_deref(),
                var("VICTORY_AMBIENT_KEEP_MAGENTA").as_deref(),
                var("VICTORY_AMBIENT_DROP").as_deref(),
                var("VICTORY_AMBIENT_NEAR").as_deref(),
            )
            .tried(var("VICTORY_AMBIENT_TRY").as_deref())
        })
    }

    /// [`super::skin_enabled`] on the ray-off ambient path.
    fn skin_fill_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| skin_enabled(ambient_enabled(), std::env::var("VICTORY_SKIN_FILL").ok().as_deref()))
    }

    fn skin_layers() -> SkinLayers {
        static MODE: OnceLock<SkinLayers> = OnceLock::new();
        *MODE.get_or_init(|| SkinLayers::parse(std::env::var("VICTORY_SKIN_LAYERS").ok().as_deref()))
    }

    /// `VICTORY_SKIN_WIDE=1`: the player's `SKIN` materials too.
    pub(crate) fn skin_wide() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_SKIN_WIDE").is_some_and(|v| v == "1"))
    }

    fn reflections_enabled() -> bool {
        settings().specular.is_some()
    }

    /// `VICTORY_METAL_AMBIENT_GATHER_V2` (G4), read once: `0`/unset off, `a`, `1`;
    /// any other value is off, with a warning.
    fn gather_v2() -> GatherV2 {
        static MODE: OnceLock<GatherV2> = OnceLock::new();
        *MODE.get_or_init(|| {
            let set = victory_flags::flag_var!("VICTORY_METAL_AMBIENT_GATHER_V2");
            let (mode, unknown) = GatherV2::parse(set.as_deref());
            if let Some(value) = unknown {
                tracing::warn!(value, "[vm-ambient-gather] VICTORY_METAL_AMBIENT_GATHER_V2 is 0, a or 1: read as 0");
            }
            mode
        })
    }

    /// The texture object and SRV words of the shader view at `address`
    /// (a placed view as a view of the texture made for its memory, so two
    /// views of one placed texture name the same object).
    fn shader_words(address: u64) -> Option<(usize, [u32; 10])> {
        let view = descriptor::view(address)?;
        match descriptor::host::placed_texture(&view).unwrap_or(view) {
            View::Shader(texture, Some(words)) if texture != 0 => Some((texture, words)),
            _ => None,
        }
    }

    /// What the tables of a dispatch hold, for the once-logs: each declared
    /// table view, its place, and the texture's size, kind and format.
    fn describe_tables(backend: &MetalBackend, used: &[UsedResource], address: &dyn Fn((u8, u32)) -> Option<u64>) -> String {
        used.iter()
            .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
            .take(48)
            .map(|u| {
                let at = (u.slot, u.table_offset_dwords);
                let kind = if u.kind == ResourceType::Uav { "uav" } else { "srv" };
                let view = address(at)
                    .and_then(descriptor::view)
                    .map(|v| descriptor::host::placed_texture(&v).unwrap_or(v));
                let what = match view {
                    Some(View::Shader(r, words) | View::Unordered(r, _, words)) if r != 0 => {
                        let r = r as crate::object::This;
                        let desc = backend
                            .cached_texture(r)
                            .map(|t| t.desc)
                            .or_else(|| crate::resource::texture_memory(r).map(|(_, d)| d));
                        match desc {
                            Some(d) => format!(
                                "{}x{}x{} dim{} f{} view_f{}{}",
                                d.width,
                                d.height,
                                d.depth_or_array_size,
                                d.dimension,
                                pc_format(d.format),
                                words.map_or(0, |w| pc_format(w[0])),
                                if d.flags & 4 != 0 { " uav" } else { "" },
                            ),
                            None => "no texture".into(),
                        }
                    }
                    Some(_) => "other view".into(),
                    None => "-".into(),
                };
                format!("{kind}({},{}) {what}", at.0, at.1)
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    struct TextureView {
        resource: Arc<MetalTexture>,
        mip: u16,
        slice: u16,
        format: Format,
    }

    impl TextureView {
        fn from_binding(
            backend: &MetalBackend,
            address: u64,
            kind: ResourceType,
            wanted: u32,
        ) -> Option<Self> {
            let view = descriptor::view(address)?;
            let view = descriptor::host::placed_texture(&view).unwrap_or(view);
            let (resource, words) = match (kind, view) {
                (ResourceType::Srv, View::Shader(r, words))
                | (ResourceType::Uav, View::Unordered(r, 0, words))
                    if r != 0 =>
                {
                    (r, words)
                }
                _ => return None,
            };
            let (format, mip, slice, plane) = match (kind, words) {
                (_, None) => (0, 0, 0, 0),
                (ResourceType::Srv, Some(w)) if w[1] == 4 => (w[0], w[4], 0, w[6]),
                (ResourceType::Srv, Some(w)) if w[1] == 5 && w[7] == 1 => (w[0], w[4], w[6], w[8]),
                (ResourceType::Uav, Some(w)) if w[1] == 4 => (w[0], w[2], 0, w[3]),
                (ResourceType::Uav, Some(w)) if w[1] == 5 && w[4] == 1 => (w[0], w[2], w[3], w[5]),
                _ => return None,
            };
            let format = pc_format(format);
            if kind == ResourceType::Srv {
                if !depth_plane(format, plane) {
                    return None;
                }
            } else if plane != 0 || (format != 0 && format != wanted) {
                return None;
            }

            let r = resource as crate::object::This;
            let (_, pre_desc) = crate::resource::texture_memory(r)?;
            if pre_desc.dimension != 3
                || pre_desc.sample_count > 1
                || (kind == ResourceType::Uav && pre_desc.flags & 4 == 0)
                || !matches!(pc_format(pre_desc.format), 19 | 20 | 26 | 39..=42 | 44 | 45)
            {
                return None;
            }
            let resource = backend.texture_without_regrow(r)?;
            let desc = &resource.desc;
            if desc.dimension != 3
                || desc.sample_count > 1
                || mip >= resource.mips
                || resource.metal_mip(mip).is_none()
                || slice >= resource.slices
                || (words.is_none() && resource.slices != 1)
            {
                return None;
            }
            let pixel = match (kind, wanted, resource.pixel) {
                (ResourceType::Srv, _, Format::WMTPixelFormatDepth32Float)
                    if matches!(format, 0 | 39..=41) =>
                {
                    resource.pixel
                }
                (ResourceType::Srv, _, Format::WMTPixelFormatDepth32Float_Stencil8) if matches!(format, 0 | 19..=21 | 44..=46) => {
                    resource.pixel
                }
                (ResourceType::Srv, _, Format::WMTPixelFormatR32Float)
                    if matches!(format, 0 | 39 | 41)
                        && matches!(pc_format(desc.format), 39 | 41) =>
                {
                    resource.pixel
                }
                // R32_TYPELESS UAV storage is R32Uint (atomic-capable); read as float.
                (ResourceType::Srv, _, Format::WMTPixelFormatR32Uint)
                    if matches!(format, 0 | 39 | 41) && pc_format(desc.format) == 39 =>
                {
                    Format::WMTPixelFormatR32Float
                }
                (ResourceType::Uav, 42, Format::WMTPixelFormatR32Uint) => resource.pixel,
                (ResourceType::Uav, 26, Format::WMTPixelFormatRG11B10Float) => resource.pixel,
                _ => return None,
            };
            if kind == ResourceType::Uav && desc.flags & 4 == 0 {
                return None; // D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.
            }
            if !resource.view_allowed(pixel, "ambient view") {
                return None;
            }
            Some(Self {
                resource,
                mip: mip.try_into().ok()?,
                slice: slice.try_into().ok()?,
                format: pixel,
            })
        }

        fn size(&self) -> [u64; 2] {
            [
                (self.resource.desc.width >> self.mip).max(1),
                (u64::from(self.resource.desc.height) >> self.mip).max(1),
            ]
        }

        fn same(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.resource, &other.resource) && self.mip == other.mip && self.slice == other.slice
        }

        fn handle(&self) -> Option<Object> {
            self.handle_and_token().map(|(view, _)| view)
        }

        /// The view, and a token new to this call when it is a new view (0:
        /// the parent texture itself, retained). Before VIEW_CACHE_V2 each
        /// new view was a fresh Metal handle; a cached one is one handle for
        /// every dispatch, so what told views apart by handle (the gather
        /// memo) keys by this token too.
        fn handle_and_token(&self) -> Option<(Object, u64)> {
            static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
            let texture = self.resource.texture.handle();
            let metal_mip: u16 = self.resource.metal_mip(u32::from(self.mip))?.try_into().ok()?;
            if self.mip == 0
                && self.resource.alloc_first_mip == 0
                && self.slice == 0
                && self.resource.slices == 1
                && self.format == self.resource.pixel
            {
                // SAFETY: this view holds the parent texture.
                return Object::retain(texture).map(|view| (view, 0));
            }
            let view = new_view(&self.resource, self.format, TextureType::WMTTextureType2D, metal_mip, self.slice)?;
            Some((view, NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)))
        }
    }

    /// One mip and slice of `t` in `format` (`VICTORY_METAL_VIEW_CACHE_V2`:
    /// from the backend's view cache of the allocation).
    fn new_view(t: &MetalTexture, format: Format, kind: TextureType, mip: u16, slice: u16) -> Option<Object> {
        if let Some(view) = crate::backend::metal_texture::view_cache_v2::plain_view(t, format, kind, (mip, 1), (slice, 1)) {
            return view;
        }
        use sys::WMTTextureSwizzle as S;
        let identity = sys::WMTTextureSwizzleChannels {
            r: S::WMTTextureSwizzleRed,
            g: S::WMTTextureSwizzleGreen,
            b: S::WMTTextureSwizzleBlue,
            a: S::WMTTextureSwizzleAlpha,
        };
        let _pool = Pool::new();
        let mut id = 0;
        // SAFETY: a live texture and one validated mip and slice of it.
        let handle = unsafe { sys::MTLTexture_newTextureView(t.texture.handle(), format, kind, mip, 1, slice, 1, identity, &mut id) };
        Object::adopt(handle)
    }

    /// The air's volume: the UAV at `address` if it is a whole R11G11B10
    /// volume at its first mip, seen as 32-bit integers.
    fn volume_from_binding(backend: &MetalBackend, address: u64) -> Option<(Arc<MetalTexture>, [u64; 3])> {
        const TEXTURE3D: u32 = 8; // D3D12_UAV_DIMENSION_TEXTURE3D
        let view = descriptor::view(address)?;
        let View::Unordered(r, 0, words) = descriptor::host::placed_texture(&view).unwrap_or(view) else {
            return None;
        };
        // D3D12_TEX3D_UAV: MipSlice 2, FirstWSlice 3, WSize 4.
        if r == 0 || words.is_some_and(|w| w[1] != TEXTURE3D || w[2] != 0 || w[3] != 0 || !matches!(pc_format(w[0]), 0 | 26)) {
            return None;
        }
        let r = r as crate::object::This;
        let (_, pre_desc) = crate::resource::texture_memory(r)?;
        if pre_desc.dimension != 4 || pre_desc.flags & 4 == 0 {
            return None;
        }
        let t = backend.texture_without_regrow(r)?;
        let desc = &t.desc;
        if desc.dimension != 4 || t.pixel != Format::WMTPixelFormatRG11B10Float || desc.flags & 4 == 0 {
            return None;
        }
        let size = [desc.width, u64::from(desc.height.max(1)), u64::from(desc.depth_or_array_size.max(1))];
        Some((t, size))
    }

    /// Snapshot of the views the title bound to a matching dispatch.
    #[derive(Clone)]
    pub(crate) struct AmbientDispatch {
        pass: Pass,
        image: Object,
        /// The image's size (and depth, for the air's volume).
        size: [u64; 3],
        /// The scene depth, for the passes that read one.
        depth: Option<Object>,
        /// `depth`'s token ([`TextureView::handle_and_token`]).
        depth_token: u64,
        depth_texture: Option<(Arc<MetalTexture>, u16, u16)>,
        native_depth: bool,
    }

    impl AmbientDispatch {
        pub(crate) fn add_native_depth<'a>(
            &'a self,
            targets: &mut crate::backend::metal_texture::DepthTargets<'a>,
        ) {
            if let Some((texture, level, slice)) = &self.depth_texture {
                texture.add_native_depth(targets, *level, *slice, [true, false]);
            }
        }

        pub(crate) fn work_groups(&self) -> [u64; 3] {
            match self.pass {
                Pass::Air | Pass::Alpha => [self.size[0].div_ceil(8), self.size[1].div_ceil(8), self.size[2].div_ceil(2)],
                _ => [self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1],
            }
        }

        /// `table` returns a bound table's console address; `heap` is the
        /// bound view heap, where a ray-miss shader that binds a placeholder
        /// depth finds the scene's. `layer` is the first reflected root
        /// constant of the ray-miss shader.
        /// `indirect`: the dispatch's grid comes from ExecuteIndirect (the
        /// stand-in covers its image whatever the grid).
        pub(crate) fn resolve(
            backend: &MetalBackend,
            shader: &Shader,
            used: &[UsedResource],
            heap: Option<&descriptor::Heap>,
            table: impl Fn(u8) -> Option<u64>,
            layer: Option<u32>,
            indirect: bool,
        ) -> Option<Self> {
            if !ambient_enabled() || shader.stage != "compute" {
                return None;
            }
            let pass = shader.ambient_pass()?;
            note(pass, Outcome::Seen);
            if indirect {
                note(pass, Outcome::Indirect);
            }
            let address = |(slot, dwords): (u8, u32)| table(slot)?.checked_add(u64::from(dwords) * 4);
            let mut fallback = false;
            let found = Self::find(backend, used, heap, &address, layer, pass, &mut fallback);
            let outcome = match &found {
                Ok(_) => Outcome::Resolved,
                Err(why) => *why,
            };
            note(pass, outcome);
            if fallback {
                note(pass, Outcome::Fallback);
            }
            for outcome in [Some(outcome), fallback.then_some(Outcome::Fallback)].into_iter().flatten() {
                if TALLY.first(pass, outcome) {
                    let tables = outcome.names_tables().then(|| describe_tables(backend, used, &address));
                    tracing::info!(
                        pass = pass.label(),
                        outcome = outcome.label(pass),
                        shader = %shader.hash,
                        indirect,
                        ?layer,
                        tables = tables.as_deref().unwrap_or(""),
                        "Metal ambient: first dispatch with this outcome"
                    );
                }
            }
            found.ok()
        }

        fn find(
            backend: &MetalBackend,
            used: &[UsedResource],
            heap: Option<&descriptor::Heap>,
            address: &dyn Fn((u8, u32)) -> Option<u64>,
            layer: Option<u32>,
            pass: Pass,
            fallback: &mut bool,
        ) -> std::result::Result<Self, Outcome> {
            let set = settings();
            match pass {
                Pass::Reflection if !reflection_layer(layer) => {
                    return Err(Outcome::Layer);
                }
                Pass::Reflection if !reflections_enabled() => return Err(Outcome::Off),
                Pass::Radiance if !set.keeps() => return Err(Outcome::Off),
                Pass::Air if set.air <= 0.0 => return Err(Outcome::Off),
                Pass::Alpha if set.alpha <= 0.0 => return Err(Outcome::Off),
                Pass::History if !set.holds() => return Err(Outcome::Off),
                _ => {}
            }
            let (output_at, depth_at, format) = pass.places();
            let declared = |kind, at| {
                used.iter().any(|u| u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == at)
            };
            let table_views = |kind| {
                used.iter()
                    .filter(move |u| u.kind == kind && u.root == RootType::Table)
                    .map(|u| (u.slot, u.table_offset_dwords))
            };
            let usual_declared = declared(ResourceType::Uav, output_at);

            if matches!(pass, Pass::Air | Pass::Alpha) {
                // Only a volume of that format is the air's: unambiguous
                // elsewhere too. Not so for the alpha layer (`scans`).
                let (volume, size) = pick_image(
                    usual_declared,
                    || volume_from_binding(backend, address(output_at)?),
                    pass.scans(),
                    || {
                        let mut others: Vec<(Arc<MetalTexture>, [u64; 3])> = Vec::new();
                        for found in table_views(ResourceType::Uav)
                            .filter(|&at| at != output_at)
                            .filter_map(|at| volume_from_binding(backend, address(at)?))
                        {
                            if !others.iter().any(|other| Arc::ptr_eq(&other.0, &found.0)) {
                                others.push(found);
                            }
                        }
                        others
                    },
                    fallback,
                )?;
                let image = volume.view_allowed(Format::WMTPixelFormatR32Uint, "ambient volume")
                    .then(|| new_view(&volume, Format::WMTPixelFormatR32Uint, TextureType::WMTTextureType3D, 0, 0))
                    .flatten()
                    .ok_or(Outcome::NoHandle)?;
                return Ok(Self { pass, image, size, depth: None, depth_token: 0, depth_texture: None, native_depth: false });
            }

            let binding = |kind, at| TextureView::from_binding(backend, address(at)?, kind, format);
            let depth_at_binding = |at, size: [u64; 2]| {
                binding(ResourceType::Srv, at).filter(|depth: &TextureView| pass.depth_size_matches(size, depth.size()))
            };
            // Only write the named UAV, or else, when it is not declared, the
            // one view of that format and shape. Guessing between multiple
            // same-format UAVs could corrupt an unrelated title pass.
            let image = pick_image(
                usual_declared,
                || binding(ResourceType::Uav, output_at),
                pass.scans(),
                || {
                    let mut others: Vec<TextureView> = Vec::new();
                    for view in table_views(ResourceType::Uav)
                        .filter(|&at| at != output_at)
                        .filter_map(|at| binding(ResourceType::Uav, at))
                    {
                        if !others.iter().any(|other| other.same(&view)) {
                            others.push(view);
                        }
                    }
                    if others.len() > 1 && depth_at.is_some() {
                        // The diffuse light is of the scene depth's size: only
                        // those beside a depth that fits.
                        others.retain(|image| {
                            table_views(ResourceType::Srv).any(|at| depth_at_binding(at, image.size()).is_some())
                        });
                    }
                    others
                },
                fallback,
            )?;
            let size = image.size();
            let Some(depth_at) = depth_at else {
                return Ok(Self {
                    pass,
                    image: image.handle().ok_or(Outcome::NoHandle)?,
                    size: [size[0], size[1], 1],
                    depth: None,
                    depth_token: 0,
                    depth_texture: None,
                    native_depth: false,
                });
            };
            let declared_depth = declared(ResourceType::Srv, depth_at);
            // `VICTORY_AMBIENT_TRUE_DEPTH`: a depth plane of the image's size
            // at the variant's place first.
            let preferred = preferred_depth(pass, true_depth())
                .filter(|&at| declared(ResourceType::Srv, at))
                .and_then(|at| depth_at_binding(at, size));
            if preferred.is_some() {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::info!("Metal ambient: the diffuse resolve's depth read at table 0 dword 688"));
            }
            let depth = preferred
                .or_else(|| declared_depth.then(|| depth_at_binding(depth_at, size)).flatten())
                .or_else(|| {
                    // Some variants put a stencil view at the usual place
                    // and read the matching depth plane through another
                    // slot of the same dispatch: that one is the scene
                    // depth, even beside other depth-format views.
                    let (stencil_texture, stencil) = declared_depth.then(|| shader_words(address(depth_at)?)).flatten()?;
                    table_views(ResourceType::Srv).filter(|&at| at != depth_at).find_map(|at| {
                        let (texture, words) = shader_words(address(at)?)?;
                        (texture == stencil_texture && is_depth_companion(&stencil, &words))
                            .then(|| depth_at_binding(at, size))
                            .flatten()
                    })
                })
                .or_else(|| {
                    // Else accept another matching scene-depth view only
                    // when it is unambiguous.
                    let mut matches = table_views(ResourceType::Srv).filter_map(|at| depth_at_binding(at, size));
                    let first = matches.next()?;
                    matches.all(|other| first.same(&other)).then_some(first)
                })
                .or_else(|| {
                    // A ray-miss variant may bind a placeholder: the scene
                    // depth is then elsewhere in table 0 of the view heap.
                    if pass != Pass::Reflection {
                        return None;
                    }
                    let heap = heap?;
                    let base = address((0, 0))?;
                    let index = heap.index(base)?;
                    if heap.handle(index) != Some(base) {
                        return None;
                    }
                    reflection_depth(size, |offset| {
                        let view = TextureView::from_binding(
                            backend,
                            heap.handle(index.checked_add(offset / 8)?)?,
                            ResourceType::Srv,
                            format,
                        )?;
                        let (size, format) = (view.size(), pc_format(view.resource.desc.format));
                        Some((view, size, format))
                    })
                });
            let Some(depth) = depth else {
                let other_size = declared_depth && binding(ResourceType::Srv, depth_at).is_some();
                return Err(if other_size { Outcome::DepthSize } else { Outcome::DepthMissing });
            };
            if Arc::ptr_eq(&image.resource, &depth.resource) {
                return Err(Outcome::SameTexture);
            }
            let (depth_handle, depth_token) = depth.handle_and_token().ok_or(Outcome::NoHandle)?;
            Ok(Self {
                pass,
                image: image.handle().ok_or(Outcome::NoHandle)?,
                size: [size[0], size[1], 1],
                depth: Some(depth_handle),
                depth_token,
                native_depth: depth.format != Format::WMTPixelFormatR32Float,
                depth_texture: Some((depth.resource, depth.mip, depth.slice)),
            })
        }
    }

    /// A texture of skin's probe inputs as the fill writes it: R32_UINT,
    /// whole, of the kind its kernel takes.
    struct SkinTexture {
        texture: Object,
        /// The title's texture `texture` views, whose memory the fill writes.
        source: Arc<MetalTexture>,
        size: [u64; 3],
        /// 2D (the atlas), 2D array or 3D (the layers).
        kind: TextureType,
    }

    impl SkinTexture {
        /// The texture of the SRV at `address`, if it is an R32 texture the
        /// title lets shaders write (its storage has ShaderWrite), of one
        /// of `kinds`.
        fn from_binding(backend: &MetalBackend, address: u64, kinds: &[TextureType]) -> Option<(usize, Self)> {
            let view = descriptor::view(address)?;
            let view = descriptor::host::placed_texture(&view).unwrap_or(view);
            let View::Shader(r, _) = view else {
                return None;
            };
            if r == 0 {
                return None;
            }
            let r_this = r as crate::object::This;
            let (_, pre_desc) = crate::resource::texture_memory(r_this)?;
            if pre_desc.flags & 4 == 0
                || pre_desc.sample_count > 1
                || !matches!(pre_desc.dimension, 3 | 4)
            {
                return None;
            }
            let t = backend.texture_without_regrow(r_this)?;
            if t.alloc_first_mip != 0 {
                return None;
            }
            let desc = &t.desc;
            // An R32_UINT texture, or an R32_TYPELESS UAV one (R32Uint storage).
            let pixel = match t.pixel {
                Format::WMTPixelFormatR32Uint => Format::WMTPixelFormatR32Uint,
                _ => return None,
            };
            if desc.flags & 4 == 0 || desc.sample_count > 1 {
                return None; // D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, single-sampled.
            }
            let (kind, depth) = match desc.dimension {
                4 => (TextureType::WMTTextureType3D, u64::from(desc.depth_or_array_size.max(1))),
                3 if t.slices > 1 => (TextureType::WMTTextureType2DArray, u64::from(t.slices)),
                3 => (TextureType::WMTTextureType2D, 1),
                _ => return None,
            };
            if !kinds.contains(&kind) || !t.view_allowed(pixel, "ambient fill view") {
                return None;
            }
            let texture = if pixel == t.pixel {
                // SAFETY: the fill holds the title's texture.
                Object::retain(t.texture.handle())?
            } else {
                use sys::WMTTextureSwizzle as S;
                let identity = sys::WMTTextureSwizzleChannels {
                    r: S::WMTTextureSwizzleRed,
                    g: S::WMTTextureSwizzleGreen,
                    b: S::WMTTextureSwizzleBlue,
                    a: S::WMTTextureSwizzleAlpha,
                };
                let _pool = Pool::new();
                let mut id = 0;
                let slices = if kind == TextureType::WMTTextureType2DArray { t.slices } else { 1 };
                // SAFETY: a live texture made with pixel format views
                // (`view_allowed` above), seen whole in a format of the same size.
                let handle = unsafe {
                    sys::MTLTexture_newTextureView(
                        t.texture.handle(),
                        pixel,
                        kind,
                        0,
                        t.mips.try_into().ok()?,
                        0,
                        slices.try_into().ok()?,
                        identity,
                        &mut id,
                    )
                };
                Object::adopt(handle)?
            };
            let size = [desc.width, u64::from(desc.height.max(1)), depth];
            Some((r, Self { texture, source: t, size, kind }))
        }

        fn groups(&self) -> [u64; 3] {
            [self.size[0].div_ceil(8), self.size[1].div_ceil(8), self.size[2]]
        }
    }

    /// Skin's probe inputs a draw is about to read, to get the ambient
    /// light first (`MetalOp::SkinFill`, encoded before the draw).
    pub(crate) struct SkinFill {
        atlas: SkinTexture,
        layers: Option<SkinTexture>,
        first_only: [u8; 4],
    }

    impl SkinFill {
        /// For a draw whose pixel stage is `shader` (its tables' entries
        /// `used`; `table` gives a bound table's console address): the
        /// fill of its probe inputs, if it is a skin lighting draw whose
        /// atlas has not had the light yet in `frame`. `None` off the
        /// ray-off ambient path.
        pub(crate) fn resolve(
            backend: &MetalBackend,
            shader: &Shader,
            used: &[UsedResource],
            mut table: impl FnMut(u8) -> Option<u64>,
            frame: u64,
        ) -> Option<Self> {
            static FILLED: std::sync::Mutex<SkinFrames> = std::sync::Mutex::new(SkinFrames { frame: None, atlases: Vec::new() });
            if !skin_fill_enabled() || shader.stage != "pixel" || !shader.is_skin_material() || !reads_skin_inputs(used) {
                return None;
            }
            let mut at = |(slot, dwords): (u8, u32)| table(slot)?.checked_add(u64::from(dwords) * 4);
            let (atlas_resource, atlas) =
                SkinTexture::from_binding(backend, at(SKIN_ATLAS)?, &[TextureType::WMTTextureType2D])?;
            if !FILLED.lock().unwrap_or_else(|e| e.into_inner()).first(frame, atlas_resource) {
                return None;
            }
            let mode = skin_layers();
            let layers = (mode != SkinLayers::Off)
                .then(|| {
                    let kinds = [TextureType::WMTTextureType2DArray, TextureType::WMTTextureType3D];
                    SkinTexture::from_binding(backend, at(SKIN_LAYERS)?, &kinds)
                })
                .flatten()
                .filter(|(r, _)| *r != atlas_resource)
                .map(|(_, layers)| layers);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(layers = layers.is_some(), ?mode, "Metal ambient: skin's probe inputs get the ambient light (rays off)")
            });
            Some(Self { atlas, layers, first_only: u32::from(mode == SkinLayers::First).to_le_bytes() })
        }

        /// The title textures the fill writes.
        pub(crate) fn targets(&self) -> impl Iterator<Item = &MetalTexture> {
            std::iter::once(&*self.atlas.source).chain(self.layers.as_ref().map(|layers| &*layers.source))
        }
    }

    /// The screen-space estimate's kernels, by the depth's kind (float, native).
    struct Estimate {
        keep: ComputePipeline,
        keep_mean: ComputePipeline,
        place: [ComputePipeline; 2],
        gather: [ComputePipeline; 2],
        /// How `gather` runs ([`GatherV2`]): its shape and kernels.
        gather_mode: GatherV2,
    }

    /// Device-local helper. Store with the renderer's submission state.
    pub(crate) struct Ambient {
        sky: Option<Object>,
        mean: Object,
        /// The kept light's cells and the points' harmonics ([`super::CELLS_TEXTURE`]).
        cells: Object,
        points: Object,
        settings: [u8; 32],
        last_sky_update: Option<Instant>,
        last_keep: Option<Instant>,
        reduce: ComputePipeline,
        diffuse: [ComputePipeline; 2],
        reflection: Option<[ComputePipeline; 2]>,
        estimate: Option<Estimate>,
        air: Option<ComputePipeline>,
        alpha: Option<ComputePipeline>,
        history: Option<ComputePipeline>,
        /// The skin fill's kernels: the atlas, layers of a 2D array, of a
        /// 3D texture ([`SkinFill`]).
        skin: Option<[ComputePipeline; 3]>,
    }

    /// What the dispatches of one encoder share: the time, the means'
    /// follow, whether the sky was reduced and the light kept in it, and the
    /// depth view (handle and token) the points were last gathered from
    /// (since the last keep).
    pub(crate) struct SkyUpdate {
        at: Instant,
        follow: [u8; 4],
        /// `keep_mean`'s constants ([`super::Settle::keep_bytes`]).
        keep: [u8; 16],
        reduced: Cell<bool>,
        kept: Cell<bool>,
        gathered: Cell<Option<(sys::obj_handle_t, u64)>>,
    }

    /// The kernels of [`SOURCE`] with `extra` after them (`""` for the base library).
    fn library(device: &Device, shading: Shading, extra: &str) -> Result<Object> {
        let _pool = Pool::new();
        let source = shading.defines() + SOURCE + extra;
        let mut err = 0;
        // SAFETY: the source is valid for its length.
        let library = unsafe {
            sys::MTLDevice_newLibraryWithSource(device.handle(), source.as_ptr().cast(), source.len() as u64, &mut err)
        };
        Object::adopt(library).ok_or_else(|| {
            let why = if err == 0 { String::from("failed") } else { victory_metal::text(err) };
            victory_metal::Error(format!("newLibraryWithSource (ambient): {why}"))
        })
    }

    /// A shared RGBA32Float texture the kernels read and write, all zero.
    fn zeroed(device: &Device, [width, height]: [u32; 2]) -> Result<Object> {
        let texture = device.new_texture(&TextureDescriptor {
            pixel_format: Format::WMTPixelFormatRGBA32Float,
            width,
            height,
            usage: sys::WMTTextureUsage(3), // ShaderRead | ShaderWrite.
            ..TextureDescriptor::default()
        })?;
        let zero = vec![0.0f32; 4 * width as usize * height as usize];
        // SAFETY: a live shared texture of that size and as many texels.
        unsafe {
            sys::MTLTexture_replaceRegion(
                texture.handle(),
                sys::WMTOrigin { x: 0, y: 0, z: 0 },
                size3([u64::from(width), u64::from(height), 1]),
                0,
                0,
                ptr(zero.as_ptr()),
                16 * u64::from(width),
                16 * u64::from(width) * u64::from(height),
            );
        }
        Ok(texture.into_object())
    }

    impl Ambient {
        pub(crate) fn new(device: &Device) -> Result<Option<Self>> {
            let set = settings();
            if !set.on() {
                return Ok(None);
            }
            let shading = shading();
            let library = library(device, shading, "")?;
            let compile = |name| device.compute_pipeline_from_library(&library, name);
            fn optional<T>(what: &str, made: Result<T>) -> Option<T> {
                made.inspect_err(|error| tracing::warn!(%error, "Metal ambient {what} unavailable")).ok()
            }
            let mean = zeroed(device, [1, 1])?;
            let diffuse = [compile("diffuse_float")?, compile("diffuse_depth")?];
            let reflection = reflections_enabled()
                .then(|| optional("reflections", (|| -> Result<_> { Ok([compile("reflect_float")?, compile("reflect_depth")?]) })()))
                .flatten();
            let estimate = set
                .keeps()
                .then(|| {
                    optional(
                        "screen-space estimate",
                        (|| -> Result<_> {
                            let wanted = gather_v2();
                            let base = |mode: GatherV2| -> Result<_> { Ok([compile(mode.kernel(false))?, compile(mode.kernel(true))?]) };
                            // `1`'s kernels come from a library of their own, built only
                            // under `1`: its failure leaves the base kernels.
                            let tiled = || -> Result<_> {
                                let tiled = self::library(device, shading, GATHER_TG_SOURCE)?;
                                let compile = |name| device.compute_pipeline_from_library(&tiled, name);
                                Ok([compile(GatherV2::Tiled.kernel(false))?, compile(GatherV2::Tiled.kernel(true))?])
                            };
                            let (gather_mode, gather) = match wanted {
                                GatherV2::Tiled => match tiled() {
                                    Ok(gather) => (wanted, gather),
                                    Err(error) => {
                                        tracing::warn!(%error, "[vm-ambient-gather] gather_tg unavailable: VICTORY_METAL_AMBIENT_GATHER_V2=1 runs as 0");
                                        (GatherV2::Off, base(GatherV2::Off)?)
                                    }
                                },
                                mode => (mode, base(mode)?),
                            };
                            super::TALLY.set_gather(gather_mode, gather_mode != wanted);
                            if gather_mode != GatherV2::Off {
                                tracing::info!(
                                    mode = gather_mode.label(),
                                    threads = ?gather_mode.threads_per_group(),
                                    groups = ?gather_mode.groups(),
                                    kernel = gather_mode.kernel(false),
                                    "[vm-ambient-gather] points gathered (VICTORY_METAL_AMBIENT_GATHER_V2)"
                                );
                            }
                            Ok(Estimate {
                                keep: compile("keep")?,
                                keep_mean: compile("keep_mean")?,
                                place: [compile("place_float")?, compile("place_depth")?],
                                gather,
                                gather_mode,
                            })
                        })(),
                    )
                })
                .flatten();
            let air = (set.air > 0.0).then(|| optional("air cap", compile("clear_air"))).flatten();
            let alpha = (set.alpha > 0.0).then(|| optional("alpha cap", compile("clear_alpha"))).flatten();
            let history = set.holds().then(|| optional("reflection hold", compile("hold_history"))).flatten();
            let skin = skin_fill_enabled()
                .then(|| {
                    optional(
                        "skin fill",
                        (|| -> Result<_> { Ok([compile("skin_atlas")?, compile("skin_layers_array")?, compile("skin_layers_volume")?]) })(),
                    )
                })
                .flatten();
            tracing::info!(
                ?set,
                ?shading,
                estimate = estimate.is_some(),
                reflections = reflection.is_some(),
                air = air.is_some(),
                alpha = alpha.is_some(),
                history = history.is_some(),
                "Metal ambient stand-in (rays off)"
            );
            Ok(Some(Self {
                sky: None,
                mean,
                cells: zeroed(device, CELLS_TEXTURE)?,
                points: zeroed(device, POINTS_TEXTURE)?,
                settings: set.bytes(),
                last_sky_update: None,
                last_keep: None,
                reduce: compile("sky_mean")?,
                diffuse,
                reflection,
                estimate,
                air,
                alpha,
                history,
                skin,
            }))
        }

        /// Call after encoding the sky draw in submission order.
        pub(crate) fn retain_sky(&mut self, texture: &Arc<MetalTexture>, mip: u16, slice: u16) {
            if texture.pixel != Format::WMTPixelFormatRGBA16Float
                || texture.desc.dimension != 3
                || texture.desc.sample_count > 1
                || u32::from(mip) >= texture.mips
                || u32::from(slice) >= texture.slices
            {
                return;
            }
            let view = TextureView {
                resource: texture.clone(),
                mip,
                slice,
                format: texture.pixel,
            };
            if view.size() == [128, 128]
                && let Some(handle) = view.handle()
            {
                self.sky = Some(handle);
            }
        }

        fn encoder_update(&self) -> SkyUpdate {
            let at = Instant::now();
            let since = |last: Option<Instant>| last.map(|last| at.duration_since(last));
            SkyUpdate {
                at,
                follow: sky_follow(since(self.last_sky_update)).to_le_bytes(),
                keep: settings().settle.keep_bytes(since(self.last_keep)),
                reduced: Cell::new(false),
                kept: Cell::new(false),
                gathered: Cell::new(None),
            }
        }

        /// The sky's mean, once an encoder: its dispatches share it.
        fn reduce_sky<'a>(&'a self, steps: &mut Vec<Compute<'a>>, update: &'a SkyUpdate) {
            if let Some(sky) = &self.sky
                && !update.reduced.replace(true)
            {
                steps.extend([
                    Compute::Pipeline { pipeline: &self.reduce, threads_per_group: [1; 3] },
                    Compute::Texture { texture: sky, index: 0 },
                    Compute::Texture { texture: &self.mean, index: 1 },
                    Compute::Bytes { bytes: &update.follow, index: 3 },
                    Compute::Dispatch { groups: [1; 3] },
                    Compute::Barrier,
                ]);
            }
        }

        /// The points afresh from the dispatch's depth, unless this encoder
        /// gathered them from that depth view since the light was last kept.
        /// `token` tells apart views that share a cached handle: one view
        /// read by two dispatches with a title write between them is two.
        fn gather<'a>(&'a self, steps: &mut Vec<Compute<'a>>, update: &SkyUpdate, estimate: &'a Estimate, depth: &'a Object, token: u64, native: bool) {
            let view = Some((depth.handle(), token));
            if update.gathered.replace(view) == view {
                return;
            }
            let native = usize::from(native);
            let mode = estimate.gather_mode;
            super::TALLY.note_gather();
            steps.extend([
                Compute::Pipeline { pipeline: &estimate.place[native], threads_per_group: [8, 4, 1] },
                Compute::Texture { texture: depth, index: 1 },
                Compute::Texture { texture: &self.cells, index: 3 },
                Compute::Dispatch { groups: [u64::from(super::CELLS[0] / 8), u64::from(super::CELLS[1] / 4), 1] },
                Compute::Barrier,
                Compute::Pipeline { pipeline: &estimate.gather[native], threads_per_group: mode.threads_per_group() },
                Compute::Texture { texture: depth, index: 1 },
                Compute::Texture { texture: &self.cells, index: 3 },
                Compute::Texture { texture: &self.points, index: 4 },
                Compute::Dispatch { groups: mode.groups() },
                Compute::Barrier,
            ]);
        }

        /// The image pass: its kernel with the image, the depth, the means
        /// and the settings bound where the kernels take them.
        fn image_pass<'a>(&'a self, steps: &mut Vec<Compute<'a>>, pipeline: &'a ComputePipeline, dispatch: &'a AmbientDispatch, threads: [u64; 3]) {
            steps.extend([
                Compute::Pipeline { pipeline, threads_per_group: threads },
                Compute::Texture { texture: &dispatch.image, index: 0 },
                Compute::Texture { texture: &self.mean, index: 2 },
                Compute::Texture { texture: &self.cells, index: 3 },
                Compute::Texture { texture: &self.points, index: 4 },
                Compute::Bytes { bytes: &self.settings, index: 4 },
            ]);
            if let Some(depth) = &dispatch.depth {
                steps.push(Compute::Texture { texture: depth, index: 1 });
            }
            steps.push(Compute::Dispatch { groups: dispatch.work_groups() });
        }

        /// Append to the title's encoder so the barrier covers its bindless
        /// UAV writes. Whether anything was appended.
        pub(crate) fn append_after_dispatch<'a>(
            &'a self,
            steps: &mut Vec<Compute<'a>>,
            dispatch: &'a AmbientDispatch,
            sky_update: &'a OnceCell<SkyUpdate>,
        ) -> bool {
            let appended = self.append(steps, dispatch, sky_update);
            let outcome = if appended { Outcome::Applied } else { Outcome::NoKernel };
            note(dispatch.pass, outcome);
            if super::TALLY.first(dispatch.pass, outcome) {
                tracing::info!(
                    pass = dispatch.pass.label(),
                    outcome = outcome.label(dispatch.pass),
                    size = ?dispatch.size,
                    native_depth = dispatch.native_depth,
                    "Metal ambient: first stand-in encoded for this pass"
                );
            }
            appended
        }

        fn append<'a>(&'a self, steps: &mut Vec<Compute<'a>>, dispatch: &'a AmbientDispatch, sky_update: &'a OnceCell<SkyUpdate>) -> bool {
            let update = sky_update.get_or_init(|| self.encoder_update());
            let set = settings();
            let native = usize::from(dispatch.native_depth);
            match dispatch.pass {
                Pass::Diffuse => {
                    let Some(depth) = &dispatch.depth else { return false };
                    steps.push(Compute::Barrier);
                    self.reduce_sky(steps, update);
                    if set.level() > 0.0
                        && let Some(estimate) = &self.estimate
                    {
                        self.gather(steps, update, estimate, depth, dispatch.depth_token, dispatch.native_depth);
                    }
                    self.image_pass(steps, &self.diffuse[native], dispatch, [8, 8, 1]);
                }
                Pass::Reflection => {
                    let (Some(pipelines), Some(depth)) = (&self.reflection, &dispatch.depth) else { return false };
                    steps.push(Compute::Barrier);
                    self.reduce_sky(steps, update);
                    if set.specular_level() > 0.0
                        && let Some(estimate) = &self.estimate
                    {
                        // The diffuse stand-in gathers later in the frame.
                        self.gather(steps, update, estimate, depth, dispatch.depth_token, dispatch.native_depth);
                    }
                    self.image_pass(steps, &pipelines[native], dispatch, [8, 8, 1]);
                }
                Pass::Radiance => {
                    let Some(estimate) = &self.estimate else { return false };
                    steps.extend([
                        Compute::Barrier,
                        Compute::Pipeline { pipeline: &estimate.keep, threads_per_group: [8, 4, 1] },
                        Compute::Texture { texture: &dispatch.image, index: 0 },
                        Compute::Texture { texture: &self.cells, index: 3 },
                        Compute::Dispatch { groups: [u64::from(super::CELLS[0] / 8), u64::from(super::CELLS[1] / 4), 1] },
                        Compute::Barrier,
                        Compute::Pipeline { pipeline: &estimate.keep_mean, threads_per_group: [1; 3] },
                        Compute::Texture { texture: &self.cells, index: 3 },
                        Compute::Bytes { bytes: &update.keep, index: 3 },
                        Compute::Dispatch { groups: [1; 3] },
                    ]);
                    update.kept.set(true);
                    update.gathered.set(None);
                }
                Pass::Air | Pass::Alpha => {
                    let pipeline = if dispatch.pass == Pass::Air { &self.air } else { &self.alpha };
                    let Some(pipeline) = pipeline else { return false };
                    steps.push(Compute::Barrier);
                    self.image_pass(steps, pipeline, dispatch, [8, 8, 2]);
                }
                Pass::History => {
                    let Some(history) = &self.history else { return false };
                    steps.push(Compute::Barrier);
                    self.reduce_sky(steps, update);
                    self.image_pass(steps, history, dispatch, [8, 8, 1]);
                }
            }
            true
        }

        /// The steps that give `fill`'s textures the ambient light (from the
        /// adapted sky mean, as the diffuse floor): a pass of its own,
        /// before the skin draw that reads them. Whether there are any.
        pub(crate) fn append_skin_fill<'a>(&'a self, steps: &mut Vec<Compute<'a>>, fill: &'a SkinFill) -> bool {
            let Some([atlas, array, volume]) = &self.skin else {
                return false;
            };
            let mut one = |pipeline: &'a ComputePipeline, target: &'a SkinTexture, constants: Option<&'a [u8; 4]>| {
                if !steps.is_empty() {
                    steps.push(Compute::Barrier);
                }
                steps.extend([
                    Compute::Pipeline { pipeline, threads_per_group: [8, 8, 1] },
                    Compute::Texture { texture: &target.texture, index: 0 },
                    Compute::Texture { texture: &self.mean, index: 2 },
                ]);
                if let Some(bytes) = constants {
                    steps.push(Compute::Bytes { bytes, index: 3 });
                }
                steps.push(Compute::Dispatch { groups: target.groups() });
            };
            one(atlas, &fill.atlas, None);
            if let Some(layers) = &fill.layers {
                let kernel = if layers.kind == TextureType::WMTTextureType3D { volume } else { array };
                one(kernel, layers, Some(&fill.first_only));
            }
            true
        }

        pub(crate) fn finish_sky_update(&mut self, update: SkyUpdate) {
            if update.reduced.get() {
                self.last_sky_update = Some(update.at);
            }
            if update.kept.get() {
                self.last_keep = Some(update.at);
            }
        }
    }

    fn ptr<T>(p: *const T) -> sys::WMTMemoryPointer {
        sys::WMTMemoryPointer {
            ptr: p.cast_mut().cast(),
        }
    }

    fn size3([width, height, depth]: [u64; 3]) -> sys::WMTSize {
        sys::WMTSize {
            width,
            height,
            depth,
        }
    }

    #[cfg(test)]
    #[test]
    #[ignore = "requires Apple Silicon Metal via the Wine bridge with rays disabled"]
    fn native_bridge_encodes_ray_off_diffuse() {
        let _pool = Pool::new();
        let device = Device::first().unwrap();
        let queue = device.new_queue(1).unwrap();
        let ambient = Ambient::new(&device)
            .unwrap()
            .expect("ambient lighting is enabled");
        let shared = |pixel_format, usage| {
            device
                .new_texture(&TextureDescriptor {
                    pixel_format,
                    usage: sys::WMTTextureUsage(usage),
                    ..TextureDescriptor::default()
                })
                .unwrap()
        };
        let image = shared(Format::WMTPixelFormatR32Uint, 3);
        let depth = shared(Format::WMTPixelFormatR32Float, 1);
        let origin = sys::WMTOrigin { x: 0, y: 0, z: 0 };
        let size = size3([1; 3]);
        let zero = 0u32;
        // SAFETY: both shared textures have one 32-bit texel.
        unsafe {
            sys::MTLTexture_replaceRegion(image.handle(), origin, size, 0, 0, ptr(&zero), 4, 4);
            sys::MTLTexture_replaceRegion(depth.handle(), origin, size, 0, 0, ptr(&zero), 4, 4);
        }
        let dispatch = AmbientDispatch {
            pass: Pass::Diffuse,
            image: image.clone().into_object(),
            size: [1, 1, 1],
            depth: Some(depth.into_object()),
            depth_token: 0,
            depth_texture: None,
            native_depth: false,
        };
        let cb = queue.command_buffer().unwrap();
        let seed = device
            .compute_pipeline_msl(
                r#"
#include <metal_stdlib>
using namespace metal;
kernel void seed(texture2d<uint, access::write> image [[texture(0)]]) {
    image.write(uint4(0xffffffffu), uint2(0));
}
"#,
                "seed",
            )
            .unwrap();
        let mut steps = vec![
            Compute::Pipeline {
                pipeline: &seed,
                threads_per_group: [1; 3],
            },
            Compute::Texture {
                texture: &dispatch.image,
                index: 0,
            },
            Compute::Dispatch { groups: [1; 3] },
        ];
        let sky_update = OnceCell::new();
        assert!(ambient.append_after_dispatch(&mut steps, &dispatch, &sky_update));
        cb.compute(&steps).unwrap();
        cb.commit();
        cb.wait().unwrap();
        let mut packed = 0u32;
        // SAFETY: the submission completed and the destination holds one texel.
        unsafe {
            sys::MTLTexture_getBytes(
                image.handle(),
                origin,
                size,
                0,
                0,
                sys::WMTMemoryPointer {
                    ptr: (&raw mut packed).cast(),
                },
                4,
                4,
            );
        }
        assert_ne!(packed, 0, "the ray-off pass should write its ambient floor");
        assert_ne!(
            packed,
            u32::MAX,
            "ambient must run after the title UAV write"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_usual_place_with_rejected_view_never_falls_back() {
        // Every pass, air included, and with or without a scan: the other
        // matching UAV of the dispatch is the title's, so neither picked nor
        // even looked up.
        for pass in PASSES {
            let searched = std::cell::Cell::new(false);
            let mut fallback = false;
            let picked = pick_image(
                true,
                || None::<&str>,
                pass.scans() || pass == Pass::Air,
                || {
                    searched.set(true);
                    vec!["unrelated R32_UINT / R11G11B10 UAV"]
                },
                &mut fallback,
            );
            assert_eq!(picked, Err(Outcome::ImageView), "{pass:?}");
            assert!(!searched.get(), "{pass:?} searched the other UAVs");
            assert!(!fallback, "{pass:?}");
        }
    }

    #[test]
    fn pick_image_prefers_usual_and_scans_only_when_undeclared() {
        let mut fallback = false;
        assert_eq!(pick_image(true, || Some(1), true, || vec![2], &mut fallback), Ok(1));
        assert!(!fallback);

        assert_eq!(pick_image(false, || Some(1), true, || vec![2], &mut fallback), Ok(2));
        assert!(fallback);

        let mut fallback = false;
        assert_eq!(pick_image(false, || Some(1), false, || vec![2], &mut fallback), Err(Outcome::ImageMissing));
        assert_eq!(pick_image::<u8>(false, || None, true, Vec::new, &mut fallback), Err(Outcome::ImageMissing));
        assert_eq!(pick_image(false, || None, true, || vec![2, 3], &mut fallback), Err(Outcome::ImageAmbiguous));
        assert!(!fallback);
    }

    #[test]
    fn sky_settling_follows_elapsed_time_across_dispatch_rates() {
        for (count, interval_ms) in [(5, 100), (20, 25), (50, 10)] {
            let mut mean = 0.4;
            for _ in 0..count {
                mean += (1.0 - mean) * sky_follow(Some(Duration::from_millis(interval_ms)));
            }
            assert!(
                (mean - 0.918_798_8).abs() < 1e-6,
                "{mean} at {interval_ms} ms"
            );
        }
    }

    #[test]
    fn sky_settling_seeds_first_sample_and_handles_dispatch_gaps() {
        assert_eq!(sky_follow(None), 1.0);
        assert_eq!(sky_follow(Some(Duration::ZERO)), 0.0);
        assert!((sky_follow(Some(Duration::from_millis(250))) - 0.632_120_55).abs() < 1e-6);
        assert!(sky_follow(Some(Duration::from_secs(2))) > 0.999);
    }

    /// The kept light's slow mean takes VIctory-NVIDIA's 0.04 a frame at 60
    /// frames a second, and all of a frame several seconds after the last
    /// (the host renders a frame in seconds at times).
    #[test]
    fn kept_light_follows_like_upstream_at_sixty_frames_a_second() {
        assert_eq!(kept_follow(None), 1.0);
        assert!((kept_follow(Some(Duration::from_micros(16_667))) - 0.04).abs() < 0.002);
        assert!(kept_follow(Some(Duration::from_millis(3460))) > 0.99);
    }

    #[test]
    fn lighting_defaults_on_without_rays_and_can_be_disabled() {
        assert!(enabled(false, None));
        assert!(!enabled(false, Some(" off ")));
        assert!(!enabled(false, Some("0")));
        assert!(!enabled(false, Some("0.0")));
        assert!(!enabled(true, Some("1")));
        assert!(!enabled(true, None));
    }

    /// `VICTORY_AMBIENT`: the estimate at VIctory-NVIDIA's share by default,
    /// a share, the sky alone, or nothing at all.
    #[test]
    fn ambient_setting_picks_the_estimate_the_sky_or_nothing() {
        assert_eq!(parse_light(false, None), Light::Estimate(0.8));
        assert_eq!(parse_light(false, Some("")), Light::Estimate(0.8));
        assert_eq!(parse_light(false, Some(" 0.5 ")), Light::Estimate(0.5));
        assert_eq!(parse_light(false, Some("1")), Light::Estimate(1.0));
        assert_eq!(parse_light(false, Some("on")), Light::Estimate(0.8));
        assert_eq!(parse_light(false, Some("-1")), Light::Estimate(0.8));
        assert_eq!(parse_light(false, Some("nan")), Light::Estimate(0.8));
        assert_eq!(parse_light(false, Some(" sky")), Light::Sky);
        assert_eq!(parse_light(false, Some("off")), Light::Off);
        assert_eq!(parse_light(false, Some("0")), Light::Off);
        assert_eq!(parse_light(true, Some("sky")), Light::Off);
    }

    /// `VICTORY_AMBIENT=off` turns every part off; the defaults are
    /// upstream's (the estimate at 0.8, reflections at 1, the air and the
    /// reflection hold off).
    #[test]
    fn settings_default_to_upstream_and_off_turns_everything_off() {
        let defaults = Settings::parse(false, None, None, None, None);
        assert_eq!(
            defaults,
            Settings {
                light: Light::Estimate(0.8),
                specular: Some(1.0),
                air: 0.0,
                held: 0.0,
                least: 0.0,
                alpha: 4.0,
                fill: 0.0,
                settle: Settle::DEFAULT,
            }
        );
        assert_eq!(defaults.tune(None, None, None), defaults, "unset switches change nothing");
        assert!(defaults.on() && defaults.keeps() && !defaults.holds());

        let off = Settings::parse(false, Some("off"), Some("0.5"), Some("1.5"), Some("0.5,0.1"));
        assert!(!off.on());
        assert_eq!(Settings::parse(true, None, None, None, None).light, Light::Off);

        let sky = Settings::parse(false, Some("sky"), None, Some("1.5"), None);
        assert_eq!((sky.level(), sky.specular, sky.air), (0.0, Some(0.0), 0.0), "the sky alone keeps nothing");
        assert!(!sky.keeps());

        let all = Settings::parse(false, Some("0.6"), Some("0.7"), Some("1.5"), Some("0.5, 0.25"));
        assert_eq!((all.level(), all.specular, all.air, all.held, all.least), (0.6, Some(0.7), 1.5, 0.5, 0.25));
        assert!(all.holds());
        assert_eq!(Settings::parse(false, None, Some("off"), None, None).specular, None);
        assert_eq!(Settings::parse(false, None, Some("x"), Some("nan"), Some(",0.2")).specular, Some(1.0));
        let floor_only = Settings::parse(false, None, None, None, Some(",0.2"));
        assert_eq!((floor_only.held, floor_only.least, floor_only.holds()), (0.0, 0.2, true));

        let bytes = all.tune(Some("2"), Some("0.4"), Some("250,3,1.5")).bytes();
        let float = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(
            [float(0), float(1), float(2), float(3), float(4), float(5), float(6), float(7)],
            [0.6, 0.7, 1.5, 0.5, 0.25, 2.0, 0.4, 1.5]
        );
    }

    /// `VICTORY_AMBIENT_ALPHA`: 4 times the light around unless set, only
    /// beside the estimate (it bounds by the kept light); `0`/`off` leaves
    /// the title's.
    #[test]
    fn alpha_bound_defaults_to_four_beside_the_estimate() {
        let estimate = Settings::parse(false, None, None, None, None);
        for (set, expected) in [(None, 4.0), (Some(" 2.5 "), 2.5), (Some("x"), 4.0), (Some("-1"), 4.0), (Some("0"), 0.0), (Some("off"), 0.0)] {
            assert_eq!(estimate.tune(set, None, None).alpha, expected, "{set:?}");
        }
        assert!(estimate.tune(Some("0"), None, None).keeps(), "the diffuse estimate still keeps");
        let sky = Settings::parse(false, Some("sky"), None, None, None);
        assert_eq!((sky.alpha, sky.tune(Some("4"), None, None).alpha), (0.0, 0.0));
        assert!(!sky.tune(None, None, None).keeps());
        let off = Settings::parse(false, Some("off"), None, None, None).tune(Some("4"), Some("0.4"), None);
        assert_eq!((off.alpha, off.fill), (0.0, 0.0));
    }

    /// `VICTORY_AMBIENT_FILL`: a positive level, else none.
    #[test]
    fn fill_is_off_unless_a_positive_level_is_set() {
        let set = Settings::parse(false, None, None, None, None);
        for (fill, expected) in [(None, 0.0), (Some("0"), 0.0), (Some("-0.4"), 0.0), (Some("nan"), 0.0), (Some(" 0.4"), 0.4)] {
            assert_eq!(set.tune(None, fill, None).fill, expected, "{fill:?}");
        }
        assert_eq!(Settings::parse(false, Some("sky"), None, None, None).tune(None, Some("0.4"), None).fill, 0.4);
    }

    /// `VICTORY_AMBIENT_SETTLE`: today's 0.4 s without a jump unless set; `1`
    /// is mandy's 250 ms with a jump at 3 times.
    #[test]
    fn settle_parses_time_constant_jump_and_fresh_seconds() {
        assert_eq!(Settle::parse(None), Settle::DEFAULT);
        for unset in ["", " ", "0", "-5", "x", "nan"] {
            assert_eq!(Settle::parse(Some(unset)), Settle::DEFAULT, "{unset:?}");
        }
        assert_eq!(Settle::parse(Some(" 1 ")), Settle { tau: 0.25, jump: 3.0, fresh: 0.0 });
        assert_eq!(Settle::parse(Some("500")), Settle { tau: 0.5, jump: 3.0, fresh: 0.0 });
        assert_eq!(Settle::parse(Some("250, 0")), Settle { tau: 0.25, jump: 0.0, fresh: 0.0 });
        assert_eq!(Settle::parse(Some("250,1")), Settle { tau: 0.25, jump: 3.0, fresh: 0.0 }, "a factor of 1 is no jump");
        assert_eq!(Settle::parse(Some("250,4,1.5")), Settle { tau: 0.25, jump: 4.0, fresh: 1.5 });
        assert_eq!(Settle::parse(Some("250,4,-1")), Settle { tau: 0.25, jump: 4.0, fresh: 0.0 });
        // The share follows the clock at the asked time constant.
        let fast = Settle::parse(Some("1"));
        assert!((fast.follow(Some(Duration::from_millis(250))) - 0.632_120_55).abs() < 1e-6);
        assert_eq!(Settle::DEFAULT.follow(Some(Duration::from_millis(400))), kept_follow(Some(Duration::from_millis(400))));
        let bytes = fast.keep_bytes(Some(Duration::from_millis(500)));
        let float = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert!((float(0) - fast.follow(Some(Duration::from_millis(500)))).abs() < 1e-7);
        assert_eq!([float(1), float(2), float(3)], [3.0, 0.5, 0.0]);
        let first = Settle::DEFAULT.keep_bytes(None);
        assert_eq!(first[..4], 1.0f32.to_le_bytes(), "the first keep seeds the mean");
        assert_eq!(first[4..], [0; 12]);
    }

    /// The mean takes a jump at once and keeps the seconds since it in its
    /// alpha; the diffuse light bounds the title's by the estimate for
    /// `fresh` seconds after.
    #[test]
    fn keep_mean_jumps_and_diffuse_bounds_the_title_light_while_fresh() {
        let (_, mean) = SOURCE.split_once("kernel void keep_mean(").unwrap();
        let (mean, _) = mean.split_once("// Where the cells are").unwrap();
        assert!(mean.contains("constant float4 &keep [[buffer(3)]]"));
        assert!(mean.contains("bool jumped = seeded && keep.y > 0.0 && max(a / b, b / a) > keep.y;"));
        assert!(mean.contains("float age = seeded && !jumped ? was.a + keep.z : 0.001;"));
        assert!(mean.contains("seeded && !jumped ? mix(was.rgb, now, keep.x) : now, age)"));
        let (_, diffuse) = SOURCE.split_once("void diffuse(").unwrap();
        let (diffuse, _) = diffuse.split_once("void opaque_reflection(").unwrap();
        assert!(diffuse.contains("float bound = s.fresh > 0.0 && kept.a > 0.0 ? mix(1.0, TITLE_BOUND, saturate(kept.a / s.fresh)) : TITLE_BOUND;"));
        assert!(diffuse.contains("float top = max(dot(found, luma) * bound, 1e-6);"));
        let (fill, shade) = diffuse.split_once("found *= shade;").unwrap();
        assert!(fill.contains("if (s.fill > 0.0) found = max(found, float3(1.0, 0.98, 0.94) * s.fill);"));
        assert!(!shade.contains("s.fill"), "the fill is shaded in creases");
    }

    /// `VICTORY_AMBIENT_NEAR`: off, the larger of the title's light and the
    /// estimate as before; on, the estimate near and the title's back by 250 m.
    #[test]
    fn near_surfaces_take_the_estimate_only_when_asked() {
        let (_, diffuse) = SOURCE.split_once("void diffuse(").unwrap();
        let (diffuse, _) = diffuse.split_once("void opaque_reflection(").unwrap();
        let (_, near) = diffuse.split_once("#if NEAR_FOUND").unwrap();
        let (near, far) = near.split_once("#else").unwrap();
        assert!(near.contains("float far_off = saturate((c.z - 100.0) / 150.0);"));
        assert!(near.contains("pack_rgb9e5(mix(found, max(was, found), far_off))"));
        let (far, _) = far.split_once("#endif").unwrap();
        assert_eq!(far.trim(), "image.write(uint4(pack_rgb9e5(max(was, found))), at);");
        assert!(SOURCE.contains("#ifndef NEAR_FOUND\n#define NEAR_FOUND 0\n#endif"));
        let far_off = |z: f32| ((z - 100.0) / 150.0).clamp(0.0, 1.0);
        assert_eq!((far_off(2.0), far_off(100.0), far_off(175.0), far_off(250.0), far_off(1e6)), (0.0, 0.0, 0.5, 1.0, 1.0));
    }

    /// `VICTORY_AMBIENT_TRY`: each probe sits behind its define in `diffuse`,
    /// and the defaults are today's kernel.
    #[test]
    fn diffuse_tries_sit_behind_their_defines() {
        let (_, diffuse) = SOURCE.split_once("void diffuse(").unwrap();
        let (diffuse, _) = diffuse.split_once("void opaque_reflection(").unwrap();
        assert!(diffuse.contains("float jitter = DIFFUSE_DITHER ? (dither(int2(at)) - 0.5) * 0.5 : 0.0;"));
        let (_, sky) = diffuse.split_once("#if SKY_UNDER_ESTIMATE\n").unwrap();
        let (under, alone) = sky.split_once("#else\n").unwrap();
        assert_eq!(under.trim(), "found = max(found, bounce);");
        let (alone, _) = alone.split_once("#endif").unwrap();
        assert_eq!(alone.trim(), "found = bounce;");
        let (_, shaded) = diffuse.split_once("#if SHADE_TITLE\n").unwrap();
        assert!(shaded.trim_start().starts_with("was *= shade;"));
        assert!(diffuse.contains("mix(1.0, TITLE_BOUND, saturate(kept.a / s.fresh)) : TITLE_BOUND;"));
        let (_, open) = SOURCE.split_once("float open_to_light(").unwrap();
        assert!(open.contains("float noise = DIFFUSE_DITHER ? dither(p) : 0.0;"));
    }

    /// `VICTORY_AMBIENT_TRUE_DEPTH`: only the diffuse resolve, only when asked.
    #[test]
    fn true_depth_is_looked_for_first_only_for_the_diffuse_resolve() {
        assert_eq!(preferred_depth(Pass::Diffuse, true), Some((0, 688)));
        assert_eq!(preferred_depth(Pass::Diffuse, false), None);
        for pass in PASSES.into_iter().filter(|&pass| pass != Pass::Diffuse) {
            assert_eq!(preferred_depth(pass, true), None, "{pass:?}");
        }
        for (set, on) in [(None, false), (Some("0"), false), (Some("yes"), false), (Some(" 1"), true), (Some("on"), true)] {
            assert_eq!(switched_on(set), on, "{set:?}");
        }
    }

    /// The kernels' `Settings` is the Rust side's, field for field.
    #[test]
    fn kernel_settings_match_the_bytes() {
        let (_, fields) = SOURCE.split_once("struct Settings {").unwrap();
        let (fields, _) = fields.split_once("};").unwrap();
        let names: Vec<&str> = fields
            .lines()
            .filter_map(|line| line.trim().strip_prefix("float "))
            .map(|line| line.split([';', ' ', ',']).next().unwrap())
            .collect();
        assert_eq!(names, ["level", "specular", "air", "held", "least", "alpha", "fill", "fresh"], "eight floats: 32 bytes");
    }

    /// The skin fill rides the ray-off ambient path: never with rays on,
    /// nor with the ambient light off, and only with `VICTORY_SKIN_FILL=1`.
    #[test]
    fn skin_fill_is_gated_behind_the_ray_off_ambient_path() {
        for (rays, ambient, skin, expected) in [
            (false, None, None, false),
            (false, None, Some("1"), true),
            (false, None, Some(" 0 "), false),
            (false, None, Some("off"), false),
            (false, Some("off"), None, false),
            (true, None, None, false),
            (true, None, Some("1"), false),
        ] {
            assert_eq!(
                skin_enabled(enabled(rays, ambient), skin),
                expected,
                "rays {rays}, VICTORY_AMBIENT {ambient:?}, VICTORY_SKIN_FILL {skin:?}"
            );
        }
        assert_eq!(SkinLayers::parse(None), SkinLayers::First);
        assert_eq!(SkinLayers::parse(Some("first")), SkinLayers::First);
        assert_eq!(SkinLayers::parse(Some(" all")), SkinLayers::All);
        assert_eq!(SkinLayers::parse(Some("off")), SkinLayers::Off);
    }

    /// Skin lighting draws are the `_SSS` sheen materials that read both
    /// probe inputs; the player's `SKIN` ones only when asked for, and
    /// screen-space skin passes (neither input) never.
    #[test]
    fn skin_draws_are_sss_materials_reading_both_probe_inputs() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let srv = |(slot, table_offset_dwords): (u8, u32)| UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let sss = b"..PS_MATERIAL_SHEEN_ANISOTROPY_SSS_variant..";
        let player = b"..PS_SKIN_player..";
        assert!(is_skin_material(sss, false));
        assert!(!is_skin_material(player, false));
        assert!(is_skin_material(player, true));
        assert!(!is_skin_material(b"PS_MATERIAL_SHEEN_ANISOTROPY", true));
        assert!(reads_skin_inputs(&[srv(SKIN_LAYERS), srv((0, 8)), srv(SKIN_ATLAS)]));
        assert!(!reads_skin_inputs(&[srv(SKIN_ATLAS)]));
        assert!(!reads_skin_inputs(&[srv(SKIN_LAYERS)]));
        let mut uav = srv(SKIN_ATLAS);
        uav.kind = ResourceType::Uav;
        assert!(!reads_skin_inputs(&[uav, srv(SKIN_LAYERS)]));
    }

    /// Each atlas gets the light once a frame, before its first skin draw;
    /// a new frame starts afresh.
    #[test]
    fn each_atlas_is_filled_once_a_frame() {
        let mut frames = SkinFrames::default();
        assert!(frames.first(7, 0x100));
        assert!(!frames.first(7, 0x100));
        assert!(frames.first(7, 0x200));
        assert!(frames.first(8, 0x100));
        assert!(frames.first(8, 0x200));
        assert!(!frames.first(8, 0x200));
    }

    /// The skin kernels take the textures and constants where the fill
    /// binds them (texture 0, the sky mean at 2, `first_only` at buffer 3).
    #[test]
    fn skin_kernels_bind_where_the_fill_puts_them() {
        for kernel in ["skin_atlas(", "skin_layers_array(", "skin_layers_volume("] {
            let (_, body) = SOURCE.split_once(&format!("kernel void {kernel}")).expect(kernel);
            let (signature, _) = body.split_once('{').unwrap();
            assert!(signature.contains("[[texture(0)]]"), "{kernel}");
            assert!(signature.contains("mean [[texture(2)]]"), "{kernel}");
            assert_eq!(signature.contains("first_only [[buffer(3)]]"), kernel != "skin_atlas(", "{kernel}");
        }
    }

    /// The helper binds the image at 0, the depth at 1, the sky's mean at 2,
    /// the cells at 3, the points at 4, the follow at buffer 3 and the
    /// settings at buffer 4: every kernel takes what it reads there.
    #[test]
    fn estimate_kernels_bind_where_the_helper_puts_them() {
        for (kernel, wanted) in [
            ("keep(", &["radiance [[texture(0)]]", "cells [[texture(3)]]"][..]),
            ("keep_mean(", &["cells [[texture(3)]]", "keep [[buffer(3)]]"]),
            ("clear_air(", &["scattered [[texture(0)]]", "cells [[texture(3)]]", "points [[texture(4)]]", "s [[buffer(4)]]"]),
            ("clear_alpha(", &["scattered [[texture(0)]]", "cells [[texture(3)]]", "points [[texture(4)]]", "s [[buffer(4)]]"]),
            ("hold_history(", &["image [[texture(0)]]", "mean [[texture(2)]]", "cells [[texture(3)]]", "s [[buffer(4)]]"]),
        ] {
            let (_, body) = SOURCE.split_once(&format!("kernel void {kernel}")).expect(kernel);
            let (signature, _) = body.split_once('{').unwrap();
            for binding in wanted {
                assert!(signature.contains(binding), "{kernel} {binding}");
            }
        }
        let (_, pass) = SOURCE.split_once("#define PASS(").unwrap();
        let (pass, _) = pass.split_once("PASS(diffuse_float").unwrap();
        for binding in ["image [[texture(0)]]", "depth [[texture(1)]]", "mean [[texture(2)]]", "cells [[texture(3)]]", "points [[texture(4)]]", "s [[buffer(4)]]"] {
            assert!(pass.contains(binding), "{binding}");
        }
        let (_, estimate) = SOURCE.split_once("#define ESTIMATE(").unwrap();
        let (estimate, _) = estimate.split_once("ESTIMATE(float").unwrap();
        for binding in ["depth [[texture(1)]]", "cells [[texture(3)]]", "points [[texture(4)]]"] {
            assert!(estimate.contains(binding), "{binding}");
        }
        assert_eq!(CELLS_TEXTURE, [64, 73]);
        assert_eq!(POINTS_TEXTURE, [480, 90]);
        assert!(SOURCE.contains("#define CX 64") && SOURCE.contains("#define CY 36"));
        assert!(SOURCE.contains("#define PX 160") && SOURCE.contains("#define PY 90"));
    }

    /// G4: `0`/unset off, `a` the shape, `1` the tiled kernel (trimmed); any other
    /// value is off and reported.
    #[test]
    fn gather_v2_values() {
        assert_eq!(GatherV2::parse(None), (GatherV2::Off, None));
        assert_eq!(GatherV2::parse(Some("0")), (GatherV2::Off, None));
        assert_eq!(GatherV2::parse(Some("")), (GatherV2::Off, None));
        assert_eq!(GatherV2::parse(Some("a")), (GatherV2::Shape, None));
        assert_eq!(GatherV2::parse(Some(" a ")), (GatherV2::Shape, None));
        assert_eq!(GatherV2::parse(Some("1")), (GatherV2::Tiled, None));
        assert_eq!(GatherV2::parse(Some("1\n")), (GatherV2::Tiled, None));
        for unknown in ["2", "on", "A", "tg", "shadow", "1a"] {
            assert_eq!(GatherV2::parse(Some(unknown)), (GatherV2::Off, Some(unknown)), "{unknown}");
        }
        assert_eq!([GatherV2::Off, GatherV2::Shape, GatherV2::Tiled].map(GatherV2::label), ["0", "a", "1"]);
    }

    /// Off is the base dispatch byte for byte: `gather_*` in `[8, 2, 1]` x `[20, 45]`.
    /// `a` and `1` run `[32, 2, 1]` x `[5, 45]`; only `1` takes `gather_tg_*`.
    #[test]
    fn gather_v2_shape_groups_and_kernel() {
        assert_eq!(GatherV2::Off.threads_per_group(), [8, 2, 1]);
        assert_eq!(GatherV2::Off.groups(), [20, 45, 1]);
        assert_eq!(GatherV2::Off.groups(), [u64::from(POINTS[0] / 8), u64::from(POINTS[1] / 2), 1], "the base dispatch");
        for mode in [GatherV2::Shape, GatherV2::Tiled] {
            assert_eq!(mode.threads_per_group(), [32, 2, 1], "{mode:?}");
            assert_eq!(mode.groups(), [5, 45, 1], "{mode:?}");
        }
        assert_eq!((GatherV2::Off.kernel(false), GatherV2::Off.kernel(true)), ("gather_float", "gather_depth"));
        assert_eq!((GatherV2::Shape.kernel(false), GatherV2::Shape.kernel(true)), ("gather_float", "gather_depth"));
        assert_eq!((GatherV2::Tiled.kernel(false), GatherV2::Tiled.kernel(true)), ("gather_tg_float", "gather_tg_depth"));
        for mode in [GatherV2::Off, GatherV2::Shape, GatherV2::Tiled] {
            for native in [false, true] {
                // `ESTIMATE(float, ..)`/`GATHER_TG(float, ..)` make `<stem>_float`, and
                // `(depth, ..)` `<stem>_depth`; `1`'s only in its own library.
                let (stem, suffix) = mode.kernel(native).rsplit_once('_').unwrap();
                assert_eq!(suffix, if native { "depth" } else { "float" });
                let (source, maker) = if mode == GatherV2::Tiled { (GATHER_TG_SOURCE, "GATHER_TG") } else { (SOURCE, "ESTIMATE") };
                assert!(source.contains(&format!("kernel void {stem}_##suffix(")), "{mode:?} {native}");
                assert!(source.contains(&format!("\n{maker}({suffix}, ")), "{mode:?} {native}");
            }
        }
        assert!(!SOURCE.contains("gather_tg") && !SOURCE.contains("GATHER_TILE"), "0 and a build the base source alone");
    }

    /// Every group's threads are each one point, each point exactly once: the shapes
    /// divide the points, so no thread falls outside.
    #[test]
    fn gather_v2_groups_cover_every_point_once() {
        for mode in [GatherV2::Off, GatherV2::Shape, GatherV2::Tiled] {
            let [tx, ty, _] = mode.threads_per_group();
            let [gx, gy, _] = mode.groups();
            let mut seen = vec![0u8; (POINTS[0] * POINTS[1]) as usize];
            for (x, y) in (0..gx * tx).flat_map(|x| (0..gy * ty).map(move |y| (x, y))) {
                assert!(x < u64::from(POINTS[0]) && y < u64::from(POINTS[1]), "{mode:?}: thread outside at {x},{y}");
                seen[(y * u64::from(POINTS[0]) + x) as usize] += 1;
            }
            assert!(seen.iter().all(|&n| n == 1), "{mode:?}");
        }
    }

    /// The tiles of 256: the 64 threads of a `[32, 2, 1]` group load every cell of
    /// a tile exactly once, 4 each, into the tile's slot `j`; the 9 tiles are the
    /// 2304 cells in order. A tail tile stops at the last cell.
    #[test]
    fn gather_tiles_load_every_cell_once() {
        let cells = CELLS[0] * CELLS[1];
        assert_eq!((cells, GATHER_TILE, gather_tiles(cells)), (2304, 256, 9));
        let check = |cells: u32, threads: u32| {
            let mut seen = vec![0u8; cells as usize];
            for tile in 0..gather_tiles(cells) {
                let mut slots = vec![0u8; GATHER_TILE as usize];
                for tid in 0..threads {
                    for (j, i) in tile_loads(tile, tid, threads, cells) {
                        assert_eq!(i, tile * GATHER_TILE + j);
                        slots[j as usize] += 1;
                        seen[i as usize] += 1;
                    }
                }
                let count = GATHER_TILE.min(cells - tile * GATHER_TILE);
                assert!(slots[..count as usize].iter().all(|&n| n == 1), "tile {tile} of {cells}");
                assert!(slots[count as usize..].iter().all(|&n| n == 0), "tile {tile} of {cells}: past the tail");
            }
            assert!(seen.iter().all(|&n| n == 1), "{cells} cells, {threads} threads");
        };
        let [x, y, _] = GatherV2::Tiled.threads_per_group();
        let threads = (x * y) as u32;
        assert_eq!(threads, 64);
        for tid in 0..threads {
            assert_eq!(tile_loads(0, tid, threads, cells).count(), 4, "thread {tid}");
        }
        check(cells, threads);
        check(cells, 16); // `[8, 2, 1]`: the kernel takes any group.
        // A tail: 2 tiles and 44 cells.
        assert_eq!(gather_tiles(2 * 256 + 44), 3);
        assert_eq!(tile_loads(2, 0, threads, 2 * 256 + 44).map(|(j, _)| j).collect::<Vec<_>>(), [0]);
        assert_eq!(tile_loads(2, 43, threads, 2 * 256 + 44).map(|(j, _)| j).collect::<Vec<_>>(), [43]);
        assert_eq!(tile_loads(2, 44, threads, 2 * 256 + 44).count(), 0);
        check(2 * 256 + 44, threads);
        check(1, threads);
    }

    /// `gather_points_tg` is `gather_points` with the cells from threadgroup memory:
    /// the same prologue (but `at` clamped into the points for the threads outside),
    /// the tile sizes and loads as [`tile_loads`] models them, cell `i = base + j` at
    /// `i % CX, i / CX` as the old loop has it, no return before the last barrier,
    /// and the same sum and writes. Host-only text pins: the Metal compiler runs only
    /// in the Mac harness.
    #[test]
    fn gather_points_tg_keeps_the_barriers_uniform_and_the_sums() {
        let tg = GATHER_TG_SOURCE;
        assert!(tg.contains("#define GATHER_TILE 256\n"));
        assert!(tg.contains("#define GATHER_TILES ((CELLS + GATHER_TILE - 1) / GATHER_TILE)\n"));
        let lines = |text: &str| -> Vec<String> { text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect() };
        let (_, old) = SOURCE.split_once("void gather_points(").unwrap();
        let (old, _) = old.split_once("\n}\n").unwrap();
        let (_, tiled) = tg.split_once("void gather_points_tg(").unwrap();
        let (tiled, _) = tiled.split_once("\n}\n").unwrap();
        let (before, after) = tiled.split_once("for (uint t = 0; t < GATHER_TILES; ++t) {").expect("the tile loop");
        assert!(!before.contains("return"), "no return before the barriers");
        // The prologue: the old one line for line, `at` for the points inside, `q` (at
        // clamped to the last point) for the depth read.
        let (_, old_prologue) = old.split_once("if (any(at >= uint2(PX, PY))) return;").unwrap();
        let (old_prologue, _) = old_prologue.split_once("for (uint i = 0; i < CELLS; ++i) {").unwrap();
        let (_, prologue) = before.split_once("{\n").unwrap();
        let mut want = vec![String::from("bool inside = all(at < uint2(PX, PY));")];
        for line in lines(old_prologue) {
            if line.starts_with("float3 p = ") {
                want.push(String::from("uint2 q = min(at, uint2(PX - 1, PY - 1));"));
                want.push(line.replace("float2(at)", "float2(q)"));
            } else {
                want.push(line);
            }
        }
        assert_eq!(lines(prologue), want);
        let (looped, tail) = after.rsplit_once("threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        assert!(!looped.contains("return") && !looped.contains("break"), "every thread meets every barrier");
        assert_eq!(after.matches("threadgroup_barrier(mem_flags::mem_threadgroup);").count(), 2);
        assert!(tail.trim_start().starts_with("}\n    if (!inside) return;"), "the return after the last barrier");
        let (load, sum) = looped.split_once("threadgroup_barrier(mem_flags::mem_threadgroup);").unwrap();
        assert_eq!(
            lines(load),
            [
                "uint base = t * GATHER_TILE;",
                "uint count = min(uint(GATHER_TILE), uint(CELLS) - base);",
                "for (uint j = tid; j < count; j += threads) {",
                "uint i = base + j;",
                "uint2 cell = uint2(i % CX, i / CX);",
                "pos[j] = cells.read(uint2(cell.x, CY + cell.y));",
                "lit[j] = float4(cells.read(cell).rgb, 0.0);",
                "}",
            ],
            "every thread loads, cell i = t * 256 + j where the old loop reads it"
        );
        assert!(old.contains("uint2 cell = uint2(i % CX, i / CX);\n        float4 c = cells.read(uint2(cell.x, CY + cell.y));\n        float3 l = cells.read(cell).rgb;"));
        // The sum: the old loop's body line for line, with slot j for cell i.
        let (_, old_body) = old.split_once("float3 l = cells.read(cell).rgb;").unwrap();
        let (old_body, _) = old_body.split_once("whole = max(whole, 1e-6);").unwrap();
        let mut want = vec![
            String::from("if (inside) {"),
            String::from("for (uint j = 0; j < count; ++j) {"),
            String::from("float4 c = pos[j];"),
            String::from("float3 l = lit[j].rgb;"),
        ];
        want.extend(lines(old_body));
        want.push(String::from("}"));
        assert_eq!(lines(sum), want);
        let writes = |text: &str| text.split_once("whole = max(whole, 1e-6);").unwrap().1.to_owned();
        assert_eq!(writes(tail), writes(old));
        let (_, kernel) = tg.split_once("kernel void gather_tg_##suffix(").unwrap();
        let (kernel, _) = kernel.split_once("\n}\n").unwrap();
        for wanted in [
            "depth_type depth [[texture(1)]]",
            "cells [[texture(3)]]",
            "points [[texture(4)]]",
            "uint tid [[thread_index_in_threadgroup]]",
            "uint2 group [[threads_per_threadgroup]]",
            "threadgroup float4 pos[GATHER_TILE];",
            "threadgroup float4 lit[GATHER_TILE];",
            "gather_points_tg(depth, cells, points, at, tid, group.x * group.y, pos, lit);",
        ] {
            assert!(kernel.contains(wanted), "{wanted}");
        }
    }

    /// The report line counts the gather kernels in the mode built, not the one asked
    /// for: nothing while `0`, `gather_v2_a`/`gather_v2_1` while on, and `gather_v2_0`
    /// with the fallbacks when `1` fell back to the base kernels.
    #[test]
    fn the_report_counts_gathers_in_the_built_mode() {
        let tally = Tally::new();
        tally.set_gather(GatherV2::Off, false);
        tally.note(Pass::Diffuse, Outcome::Seen);
        tally.note_gather();
        assert_eq!(tally.finish_frame(1, 0).as_deref(), Some("frames=1 resolve_frames=1 diffuse_frames=0 diffuse_seen=1/1"));
        let tally = Tally::new();
        tally.set_gather(GatherV2::Tiled, false);
        tally.note(Pass::Diffuse, Outcome::Seen);
        tally.note_gather();
        tally.note_gather();
        assert_eq!(
            tally.finish_frame(1, 0).as_deref(),
            Some("frames=1 resolve_frames=1 diffuse_frames=0 diffuse_seen=1/1 gather_v2_1=2/2")
        );
        for frame in 2..120 {
            assert_eq!(tally.finish_frame(frame, 0), None, "frame {frame}");
        }
        tally.note_gather();
        assert_eq!(
            tally.finish_frame(120, 0).as_deref(),
            Some("frames=119 resolve_frames=0 diffuse_frames=0 diffuse_seen=0/1 gather_v2_1=1/3")
        );
        let tally = Tally::new();
        tally.set_gather(GatherV2::Shape, false);
        tally.note_gather();
        assert_eq!(tally.finish_frame(1, 0).as_deref(), Some("frames=1 resolve_frames=0 diffuse_frames=0 gather_v2_a=1/1"));
        let tally = Tally::new();
        tally.set_gather(GatherV2::Off, true);
        tally.note_gather();
        assert_eq!(
            tally.finish_frame(1, 0).as_deref(),
            Some("frames=1 resolve_frames=0 diffuse_frames=0 gather_v2_0=1/1 gather_v2_fallbacks=1")
        );
        for mode in [GatherV2::Off, GatherV2::Shape, GatherV2::Tiled] {
            assert_eq!(GatherV2::from_index(mode.index()), mode);
        }
    }

    #[test]
    fn passes_by_name_and_the_miss_layer() {
        for (name, layer, expected) in [
            (
                "CS_ScreenProbes_TemporalResolve_variant",
                None,
                Some(Pass::Diffuse),
            ),
            (
                "CS_RayMiss_01234567_opaque",
                Some(0),
                Some(Pass::Reflection),
            ),
            (
                "CS_RayMiss_01234567_alpha",
                Some(1),
                Some(Pass::Reflection),
            ),
            ("CS_RayMiss_01234567_other", Some(2), None),
            ("CS_RayMiss_01234567_no_layer", None, None),
            ("CS_RayMiss_Volumetrics", Some(0), None),
            ("CS_ScreenProbes_ActivateRays", Some(0), None),
            ("..CS_CacheScreenSpaceRadiance_eed2fc35..", Some(0), Some(Pass::Radiance)),
            ("CS_AccumulateLocalLightInscatteringVolume_7e2f5eef", Some(0), Some(Pass::Air)),
            ("..CS_UpdateHistory_0badf00d..", Some(0), Some(Pass::History)),
            ("..indirect_light_probes:CS_SpatialFilterAlpha_08e7839f_Wrapped..", Some(0), Some(Pass::Alpha)),
            ("..CS_VarianceFilterAlpha_b92710bc_Wrapped..", Some(0), None),
            ("CS_TemporalResolve", Some(0), None),
            ("..CS_ScreenProbe_RayMiss_80a88544_Wrapped..", Some(0), None),
        ] {
            assert_eq!(
                Pass::for_container(name.as_bytes(), layer),
                expected,
                "{name}"
            );
        }
    }

    /// The places are VIctory-NVIDIA's (LIGHT, DEPTH, MISS_*, RADIANCE, AIR)
    /// and Belobug's (REFLECTIONS); only the history pass is never looked
    /// for elsewhere.
    #[test]
    fn each_pass_reads_its_upstream_places() {
        assert_eq!(Pass::Diffuse.places(), ((1, 176), Some((0, 464)), 42));
        assert_eq!(Pass::Reflection.places(), ((1, 104), Some((0, 1000)), 26));
        assert_eq!(Pass::Radiance.places(), ((1, 16), None, 26));
        assert_eq!(Pass::Air.places(), ((1, 32), None, 26));
        assert_eq!(Pass::History.places(), ((1, 40), None, 42));
        assert_eq!(Pass::Alpha.places(), ((1, 24), None, 26));
        assert!(PASSES.iter().all(|&pass| pass.scans() == !matches!(pass, Pass::History | Pass::Alpha)));
        assert_eq!(Outcome::Applied.label(Pass::Alpha), "capped");
        assert_eq!(Pass::Alpha.label(), "alpha");
        for (i, pass) in PASSES.into_iter().enumerate() {
            assert_eq!(pass as usize, i);
        }
        for (i, outcome) in OUTCOMES.into_iter().enumerate() {
            assert_eq!(outcome as usize, i);
        }
        assert!(PASSES.len() * OUTCOMES.len() <= 128, "the once-logs' bits");
    }

    /// The report line counts every outcome per pass (window/total), the
    /// frames with a diffuse dispatch and with the stand-in after one, and
    /// is not given when nothing was counted since the last.
    #[test]
    fn the_report_counts_outcomes_per_window_and_frame() {
        let tally = Tally::new();
        assert_eq!(tally.finish_frame(1, 0), None);
        tally.note(Pass::Diffuse, Outcome::Seen);
        tally.note(Pass::Diffuse, Outcome::Indirect);
        tally.note(Pass::Diffuse, Outcome::DepthMissing);
        assert_eq!(
            tally.finish_frame(2, 0).as_deref(),
            Some("frames=1 resolve_frames=1 diffuse_frames=0 diffuse_seen=1/1 diffuse_indirect=1/1 diffuse_none_depth_missing=1/1")
        );
        for frame in 3..120 {
            tally.note(Pass::Diffuse, Outcome::Seen);
            tally.note(Pass::Diffuse, Outcome::Resolved);
            tally.note(Pass::Diffuse, Outcome::Applied);
            tally.note(Pass::Radiance, Outcome::Applied);
            assert_eq!(tally.finish_frame(frame, 0), None, "frame {frame}");
        }
        tally.note(Pass::Air, Outcome::Off);
        assert_eq!(
            tally.finish_frame(120, 0).as_deref(),
            Some(concat!(
                "frames=118 resolve_frames=117 diffuse_frames=117 diffuse_seen=117/118 diffuse_indirect=0/1 ",
                "diffuse_resolved=117/117 diffuse_applied=117/117 diffuse_none_depth_missing=0/1 ",
                "radiance_captured=117/117 air_none_off=1/1"
            ))
        );
        assert_eq!(tally.finish_frame(240, 0), None, "nothing new");
        assert!(tally.first(Pass::Diffuse, Outcome::DepthMissing));
        assert!(!tally.first(Pass::Diffuse, Outcome::DepthMissing));
        assert!(tally.first(Pass::History, Outcome::NoKernel));
    }

    /// While the first 120 3D frames run, the line comes on the first 3D
    /// frame and every 15 frames, as `Metal dropped work` does.
    #[test]
    fn the_report_follows_the_early_3d_cadence() {
        let tally = Tally::new();
        tally.note(Pass::Diffuse, Outcome::Seen);
        assert!(tally.finish_frame(1, 0).is_some());
        tally.note(Pass::Diffuse, Outcome::Seen);
        assert_eq!(tally.finish_frame(12_859, 0), None);
        tally.note(Pass::Diffuse, Outcome::Seen);
        assert!(tally.finish_frame(12_861, 1).is_some(), "the first 3D frame");
        tally.note(Pass::Diffuse, Outcome::Seen);
        assert_eq!(tally.finish_frame(12_862, 2), None);
        assert!(tally.finish_frame(12_870, 10).is_some(), "a multiple of 15");
    }

    #[test]
    fn depth_view_rejects_stencil_and_other_formats() {
        for (format, plane) in [(21, 0), (41, 0), (46, 0)] {
            assert!(depth_plane(format, plane));
        }
        for (format, plane) in [
            (22, 0),
            (47, 0),
            (62, 0),
            (41, 1),
            (21, 1),
            (42, 0),
            (26, 0),
        ] {
            assert!(!depth_plane(format, plane));
        }
    }

    /// The stencil view of Vice-Tay issue #197 (X32_TYPELESS_G8X24, 2D,
    /// default mapping, mip 0 of 1, plane 1) takes only the depth plane of
    /// the same subresources.
    #[test]
    fn the_reported_stencil_view_requires_its_matching_depth_plane() {
        let stencil = [22, 4, 0x1688, 0, 0, 1, 1, 0, 0, 0];
        let mut depth = stencil;
        depth[0] = 21;
        depth[6] = 0;
        assert!(is_depth_companion(&stencil, &depth));
        assert!(!is_depth_companion(&stencil, &stencil), "the stencil plane itself");
        assert!(depth_plane(depth[0], depth[6]) && !depth_plane(stencil[0], stencil[6]));
        for (word, value, why) in [
            (0, 41, "another depth format"),
            (0, 46, "the other family's depth plane"),
            (1, 5, "an array view"),
            (2, 0x1689, "a swizzled depth view"),
            (4, 1, "another first mip"),
            (5, u32::MAX, "another mip count"),
            (6, 1, "the stencil plane"),
            (7, 1.0f32.to_bits(), "another LOD clamp"),
        ] {
            let mut other = depth;
            other[word] = value;
            assert!(!is_depth_companion(&stencil, &other), "{why}");
        }
        // Padding (word 3) and the unused tail do not count.
        let mut padded = depth;
        (padded[3], padded[8], padded[9]) = (7, 8, 9);
        assert!(is_depth_companion(&stencil, &padded));
    }

    /// X24_TYPELESS_G8 pairs with R24_UNORM_X8, the console's 16-bit
    /// depth-stencil (stencil 120, depth 119) by its PC stand-ins; a
    /// non-stencil view at the usual place pairs with nothing.
    #[test]
    fn each_stencil_family_pairs_with_its_own_depth_format() {
        let view = |format, plane| [format, 4, 0x1688, 0, 0, 1, plane, 0, 0, 0];
        assert!(is_depth_companion(&view(47, 1), &view(46, 0)));
        assert!(is_depth_companion(&view(120, 1), &view(119, 0)));
        assert!(!is_depth_companion(&view(47, 1), &view(21, 0)));
        assert!(!is_depth_companion(&view(22, 1), &view(46, 0)));
        assert!(!is_depth_companion(&view(47, 0), &view(46, 0)), "the stencil view must show plane 1");
        for not_stencil in [21, 41, 46, 61, 62] {
            assert!(!is_depth_companion(&view(not_stencil, 1), &view(21, 0)));
            assert!(!is_depth_companion(&view(not_stencil, 1), &view(46, 0)));
        }
    }

    #[test]
    fn reflection_includes_layers_zero_and_one() {
        for (layer, expected) in [(None, false), (Some(0), true), (Some(1), true), (Some(2), false)] {
            assert_eq!(reflection_layer(layer), expected);
        }
    }

    #[test]
    fn reflection_fallback_prefers_depth_stencil_and_checks_size_and_table_range() {
        let pick = |preferred| {
            reflection_depth([960, 540], |offset| match offset {
                0 => Some((offset, [1, 1], 20)),
                8 => Some((offset, [1920, 1080], 40)),
                16 => Some((offset, [1920, 1080], 22)), // stencil view
                752 if preferred => Some((offset, [1919, 1081], 19)),
                1600 => Some((offset, [1920, 1080], 20)),
                _ => None,
            })
        };
        assert_eq!(pick(true), Some(752));
        assert_eq!(pick(false), Some(8));
        assert_eq!(reflection_depth([960, 540], |_| None::<(u32, _, _)>), None);
    }

    #[test]
    fn each_pass_requires_scene_depth_at_its_expected_scale() {
        assert!(Pass::Diffuse.depth_size_matches([1920, 1080], [1920, 1080]));
        assert!(!Pass::Diffuse.depth_size_matches([1920, 1080], [1919, 1080]));
        assert!(Pass::Reflection.depth_size_matches([960, 540], [1920, 1080]));
        assert!(Pass::Reflection.depth_size_matches([960, 540], [1919, 1081]));
        assert!(!Pass::Reflection.depth_size_matches([960, 540], [1920, 1083]));
        assert!(!Pass::Reflection.depth_size_matches([960, 540], [960, 540]));
    }

    #[test]
    fn diffuse_filters_probe_garbage_before_capping_title_light() {
        let (_, filter) = SOURCE.split_once("float3 without_probe_garbage(float3 was) {").unwrap();
        let (filter, _) = filter.split_once("return was;").unwrap();
        assert!(filter.contains(
            "if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;"
        ));
        assert!(filter.contains("if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;"));
        assert!(filter.contains("if (was.g > 1.8 * max(was.r, was.b) && was.g > 0.05) was = 0.0;"));
        // Each test under its own switch.
        for (define, test) in [("PROBE_MAGENTA", "if (was.g < 0.5"), ("PROBE_BLUE", "if (was.b > 2.5"), ("PROBE_GREEN", "if (was.g > 1.8")] {
            let (_, guarded) = filter.split_once(&format!("#if {define}\n")).expect(define);
            assert!(guarded.trim_start().starts_with(test), "{define}");
        }
        for (kernel, end) in [("void diffuse(", "void opaque_reflection("), ("kernel void skin_atlas(", "uint skin_layer(")] {
            let (_, body) = SOURCE.split_once(kernel).unwrap();
            let (body, _) = body.split_once(end).unwrap();
            let (before_cap, _) = body.split_once("pack_rgb9e5(max(was, found))").unwrap();
            assert!(before_cap.contains("float3 was = without_probe_garbage(unpack_rgb9e5("), "{kernel}");
        }
    }

    /// `VICTORY_AMBIENT_FLOOR`, `VICTORY_AMBIENT_KEEP_MAGENTA`,
    /// `VICTORY_AMBIENT_DROP` and `VICTORY_AMBIENT_NEAR`: today's kernels
    /// unless set, and the defines the source reads.
    #[test]
    fn shading_defaults_to_the_old_constants_and_defines_the_switches() {
        const TRIES_OFF: &str =
            "#define SKY_UNDER_ESTIMATE 1\n#define SHADE_TITLE 0\n#define TITLE_BOUND 4.0\n#define DIFFUSE_DITHER 1\n";
        let default = Shading::parse(None, None, None, None);
        assert_eq!(
            default,
            Shading { floor: 0.05, drops: Drops { magenta: true, blue: true, green: false }, near: false, tries: Tries::default() }
        );
        // Unset `VICTORY_AMBIENT_TRY` is `estimate_only`; `0` keeps the old kernel.
        assert_eq!(default.tried(Some("0")), default);
        assert_eq!(default.tried(None), Shading { tries: Tries { estimate_only: true, ..Tries::default() }, ..default });
        assert!(default.tried(None).defines().ends_with(&TRIES_OFF.replace("SKY_UNDER_ESTIMATE 1", "SKY_UNDER_ESTIMATE 0")));
        assert_eq!(
            default.defines(),
            format!("#define AMBIENT_FLOOR 0.05\n#define PROBE_MAGENTA 1\n#define PROBE_BLUE 1\n#define PROBE_GREEN 0\n#define NEAR_FOUND 0\n{TRIES_OFF}")
        );
        for bad in ["", "x", "-0.1", "nan", "inf"] {
            assert_eq!(Shading::parse(Some(bad), Some("0"), None, None), default, "{bad:?}");
        }
        let night = Shading::parse(Some(" 0.01 "), Some(" 1 "), None, None);
        assert_eq!(night, Shading { floor: 0.01, drops: Drops::default(), near: false, tries: Tries::default() });
        assert_eq!(
            night.defines(),
            format!("#define AMBIENT_FLOOR 0.01\n#define PROBE_MAGENTA 0\n#define PROBE_BLUE 0\n#define PROBE_GREEN 0\n#define NEAR_FOUND 0\n{TRIES_OFF}")
        );
        // `VICTORY_AMBIENT_TRY`: unset is `estimate_only`; set, each by
        // name, unknown names ignored.
        for (set, expected) in [
            (None, Tries { estimate_only: true, ..Tries::default() }),
            (Some("0"), Tries::default()),
            (Some(""), Tries::default()),
            (Some("purple,"), Tries::default()),
            (Some("estimate_only"), Tries { estimate_only: true, ..Tries::default() }),
            (Some(" shade_title , still "), Tries { shade_title: true, still: true, ..Tries::default() }),
            (Some("title_bound1"), Tries { title_bound1: true, ..Tries::default() }),
        ] {
            assert_eq!(default.tried(set).tries, expected, "{set:?}");
        }
        assert!(default.tried(Some("estimate_only,shade_title,title_bound1,still")).defines().ends_with(
            "#define SKY_UNDER_ESTIMATE 0\n#define SHADE_TITLE 1\n#define TITLE_BOUND 1.0\n#define DIFFUSE_DITHER 0\n"
        ));
        assert!(Shading::parse(Some("0"), None, None, None).defines().starts_with("#define AMBIENT_FLOOR 0.0\n"));
        // Drops by name; magenta and blue are dropped unless `KEEP_MAGENTA=1`.
        for (keep, drop, expected) in [
            (None, None, (true, true, false)),
            (None, Some("green"), (true, true, true)),
            (Some("1"), Some("magenta"), (true, false, false)),
            (Some(" 1 "), Some(" green , blue "), (false, true, true)),
            (Some("1"), Some("purple,"), (false, false, false)),
            (Some("0"), Some("green"), (true, true, true)),
        ] {
            let Drops { magenta, blue, green } = Shading::parse(None, keep, drop, None).drops;
            assert_eq!((magenta, blue, green), expected, "{keep:?} {drop:?}");
        }
        for (near, on) in [(None, false), (Some("0"), false), (Some("1"), true), (Some(" on "), true)] {
            assert_eq!(Shading::parse(None, None, None, near).near, on, "{near:?}");
        }
        assert!(Shading::parse(None, None, None, Some("1")).defines().contains("#define NEAR_FOUND 1\n"));
        assert!(SOURCE.contains("#ifndef AMBIENT_FLOOR\n#define AMBIENT_FLOOR 0.05\n#endif"));
        for define in [
            "PROBE_MAGENTA 1",
            "PROBE_BLUE 1",
            "PROBE_GREEN 0",
            "NEAR_FOUND 0",
            "SKY_UNDER_ESTIMATE 1",
            "SHADE_TITLE 0",
            "TITLE_BOUND 4.0",
            "DIFFUSE_DITHER 1",
        ] {
            let name = define.split(' ').next().unwrap();
            assert!(SOURCE.contains(&format!("#ifndef {name}\n#define {define}\n#endif")), "{define}");
        }
        assert!(SOURCE.contains("(0.36 * pow(sky.a, 0.4) + AMBIENT_FLOOR)"));
    }

    /// The magenta and blue probe garbage tests of `diffuse` (asserted in the
    /// source by `diffuse_filters_probe_garbage_before_capping_title_light`).
    fn probe_garbage([r, g, b]: [f32; 3]) -> bool {
        (g < 0.5 * r.min(b) && r.max(b) > 0.02) || (b > 2.5 * g && b > r && b > 0.02)
    }

    /// The neon green test (`VICTORY_AMBIENT_DROP=green`).
    fn green_garbage([r, g, b]: [f32; 3]) -> bool {
        g > 1.8 * r.max(b) && g > 0.05
    }

    #[test]
    fn neon_green_garbage_is_dropped_but_foliage_sky_and_dim_green_kept() {
        for neon in [[0.05, 0.9, 0.1], [0.2, 0.5, 0.25], [0.0, 0.06, 0.0]] {
            assert!(green_garbage(neon), "{neon:?}");
        }
        for kept in [
            [0.3, 0.45, 0.8],   // daylight sky
            [0.25, 0.4, 0.15],  // foliage: green under 1.8x red
            [0.5, 0.5, 0.5],    // grey
            [0.01, 0.04, 0.01], // too dark to matter
            [0.0, 0.0, 0.0],
        ] {
            assert!(!green_garbage(kept), "{kept:?}");
        }
    }

    #[test]
    fn violet_probe_garbage_is_dropped_but_sky_and_sunset_light_is_kept() {
        for violet in [[0.6, 0.1, 0.7], [0.3, 0.05, 0.3], [0.2, 0.2, 0.6], [0.05, 0.01, 0.4]] {
            assert!(probe_garbage(violet), "{violet:?}");
        }
        for kept in [
            [0.3, 0.45, 0.8],     // daylight sky: green over 0.4x blue
            [0.9, 0.45, 0.15],    // sunset: blue low
            [0.5, 0.5, 0.5],      // grey
            [0.01, 0.002, 0.015], // too dark to matter
            [0.0, 0.0, 0.0],
        ] {
            assert!(!probe_garbage(kept), "{kept:?}");
        }
    }

    /// The shader's `all_finite`, on one channel's bits.
    fn finite_by_bits(value: f32) -> bool {
        value.to_bits() & 0x7f80_0000 != 0x7f80_0000
    }

    #[test]
    fn sky_finite_test_by_bits_rejects_nan_and_inf_only() {
        for value in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!finite_by_bits(value), "{value}");
        }
        for value in [0.0, -0.0, 1e-40, 1.0, 8.0, 65_504.0, f32::MAX, f32::MIN] {
            assert!(finite_by_bits(value), "{value}");
        }
        // Half-float NaN and Inf read through a float texture stay special.
        for half in [0x7c00u16, 0xfc00, 0x7e00] {
            let bits = (u32::from(half & 0x8000) << 16) | 0x7f80_0000 | (u32::from(half & 0x3ff) << 13);
            assert!(!finite_by_bits(f32::from_bits(bits)), "{half:#x}");
        }
        assert!(SOURCE.contains("return all((as_type<uint4>(v) & 0x7f800000u) != 0x7f800000u);"));
    }

    #[test]
    fn sky_mean_skips_non_finite_samples_and_recovers_a_poisoned_mean() {
        let (_, sky) = SOURCE.split_once("kernel void sky_mean(").unwrap();
        let (sky, _) = sky.split_once("float3 ambient_from_sky(").unwrap();
        let (sampling, rest) = sky
            .split_once("total += clamp(color, 0.0, 8.0);")
            .unwrap();
        assert!(
            sampling.contains("if (!all_finite(float4(color, 0.0))) continue;"),
            "non-finite texels are dropped before they reach the total"
        );
        assert!(rest.contains("++counted;"));
        assert!(rest.contains("if (counted == 0) return;"), "no finite texel: the mean is kept");
        assert!(rest.contains("float3 color = total / float(counted);"));
        assert!(rest.contains("bool jumped = !all_finite(previous)"), "a NaN mean starts over");
        assert!(
            rest.contains("mean.write(jumped ? measured : mix(previous, measured, follow), uint2(0));"),
            "a jump replaces the mean instead of mixing a NaN back in"
        );
    }

    /// Mac only, in a 0-GPU window (`.gpu-worker.lock`):
    /// `cargo test -p victory-gpu --lib -- --ignored --exact backend::metal_ambient::tests::metal_compiles_and_dispatches_sky_diffuse_and_reflections --nocapture`.
    /// Green ends with "...; gather_tg and [32, 2, 1] byte-identical to gather in 5 scenes".
    /// It builds [`SOURCE`] alone (`0`, `a`) and with [`GATHER_TG_SOURCE`] after it (`1`)
    /// in MSL 3.2 on macOS 15+ (3.1 before), as the bridge does, with the default (fast) math.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "dispatches live Metal shaders via xcrun swift; run explicitly with --ignored when GPU is healthy"]
    fn metal_compiles_and_dispatches_sky_diffuse_and_reflections() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut swift = Command::new("xcrun")
            .args(["swift", "-e", METAL_TEST])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start Swift with the macOS SDK");
        swift
            .stdin
            .take()
            .unwrap()
            .write_all(format!("{SOURCE}{GATHER_TG_MARK}{GATHER_TG_SOURCE}").as_bytes())
            .unwrap();
        let output = swift.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        println!("{}", String::from_utf8_lossy(&output.stdout).trim());
    }

    /// Between [`SOURCE`] and [`GATHER_TG_SOURCE`] on the harness's input.
    #[cfg(target_os = "macos")]
    const GATHER_TG_MARK: &str = "\n// @@GATHER_TG_SOURCE@@\n";

    #[cfg(target_os = "macos")]
    const METAL_TEST: &str = r#"
import Foundation
import Metal

func require(_ condition: Bool, _ message: String) {
    if !condition {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }
}

let device = MTLCreateSystemDefaultDevice()!
// The input: SOURCE, the mark, GATHER_TG_SOURCE. As at run time, SOURCE alone is the
// base library and SOURCE + GATHER_TG_SOURCE the library of `1`'s kernels.
let input = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
let parts = input.components(separatedBy: "\n// @@GATHER_TG_SOURCE@@\n")
require(parts.count == 2, "Expected SOURCE and GATHER_TG_SOURCE on the input")
let options = MTLCompileOptions()
// As the bridge (winemetal_unix.c `_MTLDevice_newLibraryWithSource`).
if #available(macOS 15.0, *) {
    options.languageVersion = .version3_2
} else {
    options.languageVersion = .version3_1
}
let library = try device.makeLibrary(source: parts[0], options: options)
let tiledLibrary = try device.makeLibrary(source: parts[0] + parts[1], options: options)
let names = ["sky_mean", "diffuse_float", "diffuse_depth", "reflect_float", "reflect_depth",
             "keep", "keep_mean", "place_float", "place_depth", "gather_float", "gather_depth",
             "clear_air", "clear_alpha", "hold_history", "skin_atlas", "skin_layers_array", "skin_layers_volume"]
let tiledNames = ["gather_tg_float", "gather_tg_depth"]
require(library.makeFunction(name: "gather_tg_float") == nil, "The base library must not hold gather_tg")
var pipelines: [String: MTLComputePipelineState] = [:]
for name in names {
    pipelines[name] = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
for name in tiledNames {
    pipelines[name] = try device.makeComputePipelineState(function: tiledLibrary.makeFunction(name: name)!)
}
let queue = device.makeCommandQueue()!
var dispatches = 0

func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int = 1, _ usage: MTLTextureUsage) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
    d.storageMode = usage.contains(.renderTarget) ? .private : .shared
    d.usage = usage
    return device.makeTexture(descriptor: d)!
}

func upload<T>(_ image: MTLTexture, _ values: [T], _ row: Int) {
    values.withUnsafeBytes {
        if image.textureType == .type3D {
            image.replace(region: MTLRegionMake3D(0, 0, 0, image.width, image.height, image.depth),
                          mipmapLevel: 0, slice: 0, withBytes: $0.baseAddress!, bytesPerRow: row,
                          bytesPerImage: row * image.height)
        } else {
            image.replace(region: MTLRegionMake2D(0, 0, image.width, image.height),
                          mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: row)
        }
    }
}

// Settings: level, specular, air, held, least, alpha, fill, fresh.
var settings: [Float] = [0.8, 1.0, 1.5, 0.0, 0.0, 4.0, 0, 0]

func run(_ name: String, _ textures: [Int: MTLTexture], _ grid: MTLSize, _ tg: MTLSize, follow: Float = 1) {
    let cb = queue.makeCommandBuffer()!
    let encoder = cb.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipelines[name]!)
    for (i, t) in textures { encoder.setTexture(t, index: i) }
    // The follow (sky_mean), or keep_mean's follow, jump and seconds.
    let f: [Float] = [follow, 0, 0, 0]
    f.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: 16, index: 3) }
    settings.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: 32, index: 4) }
    encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
    encoder.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    dispatches += 1
    require(cb.status == .completed, "Metal dispatch failed for \(name): \(String(describing: cb.error))")
}

func over(_ t: MTLTexture, _ tg: Int = 8) -> MTLSize { MTLSizeMake((t.width + tg - 1) / tg, (t.height + tg - 1) / tg, 1) }
let eight = MTLSizeMake(8, 8, 1)

func pixel(_ image: MTLTexture, _ x: Int, _ y: Int, _ z: Int = 0) -> UInt32 {
    var value: UInt32 = 0
    if image.textureType == .type3D {
        image.getBytes(&value, bytesPerRow: 4, bytesPerImage: 4,
                       from: MTLRegionMake3D(x, y, z, 1, 1, 1), mipmapLevel: 0, slice: 0)
    } else {
        image.getBytes(&value, bytesPerRow: 4, from: MTLRegionMake2D(x, y, 1, 1), mipmapLevel: 0)
    }
    return value
}

func unpack(_ value: UInt32) -> SIMD3<Float> {
    let unit = powf(2, Float(value >> 27) - 24)
    return SIMD3(Float(value & 511), Float((value >> 9) & 511), Float((value >> 18) & 511)) * unit
}

func pack9e5(_ c: Float) -> UInt32 {
    // One value in all three channels.
    var e = Int(floor(log2(c))) + 16
    var scale = powf(2, Float(24 - e))
    if c * scale >= 511.5 { e += 1; scale *= 0.5 }
    let m = UInt32(c * scale + 0.5)
    return m | (m << 9) | (m << 18) | (UInt32(e) << 27)
}

func unpack11(_ value: UInt32) -> SIMD3<Float> {
    let half = { (bits: UInt32) in Float(Float16(bitPattern: UInt16(bits))) }
    return SIMD3(half((value & 0x7ff) << 4), half(((value >> 11) & 0x7ff) << 4), half(((value >> 22) & 0x3ff) << 5))
}

func pack11(_ c: Float) -> UInt32 {
    let bits = UInt32(Float16(c).bitPattern)
    return ((bits >> 4) & 0x7ff) | (((bits >> 4) & 0x7ff) << 11) | (((bits >> 5) & 0x3ff) << 22)
}

func near(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ share: Float) -> Bool {
    return abs(a.x - b.x) <= share * b.x && abs(a.y - b.y) <= share * b.y && abs(a.z - b.z) <= share * b.z
}

func luma(_ c: SIMD3<Float>) -> Float { 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z }

let sky = texture(.rgba16Float, 128, 128, .shaderRead)
let mean = texture(.rgba32Float, 1, 1, [.shaderRead, .shaderWrite])
let cells = texture(.rgba32Float, 64, 73, [.shaderRead, .shaderWrite])
let points = texture(.rgba32Float, 480, 90, [.shaderRead, .shaderWrite])
upload(cells, Array(repeating: Float(0), count: 64 * 73 * 4), 64 * 16)
upload(points, Array(repeating: Float(0), count: 480 * 90 * 4), 480 * 16)
let width = 33
let depth = texture(.r32Float, width, width, .shaderRead)
let diffuse = texture(.r32Uint, width, width, [.shaderRead, .shaderWrite])
let reflections = texture(.rg11b10Float, 17, 17, .shaderWrite)
let emptyDiffuse = Array(repeating: UInt32(0), count: width * width)
func image(_ t: MTLTexture, _ d: MTLTexture) -> [Int: MTLTexture] { [0: t, 1: d, 2: mean, 3: cells, 4: points] }

func bytes(_ t: MTLTexture) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: t.width * t.height * 16)
    out.withUnsafeMutableBytes {
        t.getBytes($0.baseAddress!, bytesPerRow: t.width * 16, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0)
    }
    return out
}

// G4 (VICTORY_METAL_AMBIENT_GATHER_V2): from the same cells, the points and the
// cells (row 72 included) of gather_<suffix> in [8, 2, 1], of it in [32, 2, 1]
// (`a`) and of gather_tg_<suffix> in [32, 2, 1] (`1`), byte for byte, under the
// default (fast) math. The base dispatch runs last, so the scene goes on as before.
var gatherCompared = 0
func gather(_ scene: String, _ suffix: String, _ d: MTLTexture) {
    let before = bytes(cells)
    var results: [(String, [UInt8], [UInt8])] = []
    for (kernel, grid, tg) in [("gather_tg_\(suffix)", MTLSizeMake(5, 45, 1), MTLSizeMake(32, 2, 1)),
                               ("gather_\(suffix)", MTLSizeMake(5, 45, 1), MTLSizeMake(32, 2, 1)),
                               ("gather_\(suffix)", MTLSizeMake(20, 45, 1), MTLSizeMake(8, 2, 1))] {
        upload(cells, before, 64 * 16)
        upload(points, Array(repeating: Float(0), count: 480 * 90 * 4), 480 * 16)
        run(kernel, [1: d, 3: cells, 4: points], grid, tg)
        results.append(("\(kernel) \(tg.width)x\(tg.height)", bytes(points), bytes(cells)))
    }
    let base = results[2]
    require(base.1.contains { $0 != 0 }, "\(scene): the base gather wrote no points")
    for (name, p, c) in results[..<2] {
        let at = p.indices.first { p[$0] != base.1[$0] }
        require(at == nil, "\(scene): \(name) points differ from \(base.0) from byte \(at ?? -1)")
        require(c == base.2, "\(scene): \(name) cells (row 72) differ from \(base.0)")
    }
    gatherCompared += 1
}

// Before a cache is kept the sky's mean lights the scene.
upload(sky, Array(repeating: Float16(0), count: 128 * 128 * 4), 128 * 8)
let flat = Array(repeating: Float(0.1), count: width * width)
upload(depth, flat, width * 4)
upload(diffuse, emptyDiffuse, width * 4)
run("sky_mean", [0: sky, 1: mean], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
let night = unpack(pixel(diffuse, 16, 16))
require(night.z > night.x && abs(night.z - 0.05) < 0.001, "Expected a blue minimum at night: \(night)")

let dayTexel = [Float16(2), Float16(0.75), Float16(0.4), Float16(1)]
upload(sky, Array(repeating: dayTexel, count: 128 * 128).flatMap { $0 }, 128 * 8)
upload(diffuse, emptyDiffuse, width * 4)
run("sky_mean", [0: sky, 1: mean], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
let day = unpack(pixel(diffuse, 16, 16))
require(day.x > 8 * night.x && day.x > day.z, "Expected brighter, warmer daytime lighting: \(day)")
require(pixel(diffuse, 32, 32) != 0, "Expected rounded-up threadgroups to cover the last pixel")

var crease = flat
for y in 0..<width {
    for x in 0..<16 { crease[y * width + x] = 0.15 }
}
upload(depth, crease, width * 4)
upload(diffuse, emptyDiffuse, width * 4)
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
let shade = unpack(pixel(diffuse, 16, 16))
require(shade.x < day.x * 0.95 && shade.x > 0, "Expected the nearby depth crease to darken \(day) to \(shade)")

var mixed = flat
mixed[32 * width + 32] = 0
upload(depth, mixed, width * 4)
upload(reflections, Array(repeating: UInt32(0), count: 17 * 17), 17 * 4)
run("reflect_float", image(reflections, depth), over(reflections), eight)
require(pixel(reflections, 8, 8) != 0 && pixel(reflections, 16, 16) == 0,
        "Expected opaque reflections while preserving a sky pixel")

let nativeDepth = texture(.depth32Float_stencil8, width, width, [.renderTarget, .shaderRead])
let clear = MTLRenderPassDescriptor()
clear.depthAttachment.texture = nativeDepth
clear.depthAttachment.loadAction = .clear
clear.depthAttachment.storeAction = .store
clear.depthAttachment.clearDepth = 0.1
clear.stencilAttachment.texture = nativeDepth
clear.stencilAttachment.loadAction = .clear
clear.stencilAttachment.storeAction = .store
clear.stencilAttachment.clearStencil = 255
let cb = queue.makeCommandBuffer()!
cb.makeRenderCommandEncoder(descriptor: clear)!.endEncoding()
cb.commit()
cb.waitUntilCompleted()
require(cb.status == .completed, "Could not initialize native depth-stencil")
upload(diffuse, emptyDiffuse, width * 4)
run("diffuse_depth", image(diffuse, nativeDepth), over(diffuse), eight)
require(unpack(pixel(diffuse, 16, 16)) == day, "Native depth-stencil should read its depth plane")
upload(reflections, Array(repeating: UInt32(0), count: 17 * 17), 17 * 4)
run("reflect_depth", image(reflections, nativeDepth), over(reflections), eight)
require(pixel(reflections, 8, 8) != 0, "Expected reflection with native depth-stencil")

// At night, with a lamp-lit scene on screen: the kept light, not the sky.
upload(sky, Array(repeating: Float16(0), count: 128 * 128 * 4), 128 * 8)
run("sky_mean", [0: sky, 1: mean], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
let lamp = SIMD3<Float>(2.0, 1.5, 1.0)
let radiance = texture(.rgba16Float, 96, 54, .shaderRead)
upload(radiance, Array(repeating: [Float16(lamp.x), Float16(lamp.y), Float16(lamp.z), Float16(1)], count: 96 * 54).flatMap { $0 }, 96 * 8)
run("keep", [0: radiance, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
run("keep_mean", [3: cells], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), follow: 0.04)
upload(depth, flat, width * 4)
run("place_float", [1: depth, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
gather("flat", "float", depth)
upload(diffuse, emptyDiffuse, width * 4)
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
let lit = unpack(pixel(diffuse, 16, 16))
require(near(lit, lamp * 0.8, 0.03), "Expected the kept lamp light at the share 0.8 at night: \(lit)")
require(lit.x > 20 * night.x, "Expected far more than the sky's night minimum: \(lit) against \(night)")

// Off: the share 0 is the sky's alone.
settings[0] = 0
upload(diffuse, emptyDiffuse, width * 4)
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
require(near(unpack(pixel(diffuse, 16, 16)), night, 0.02), "Expected the sky's minimum without the estimate")
settings[0] = 0.8

// Reflections that found nothing take the estimate along the reflected direction.
upload(depth, mixed, width * 4)
upload(reflections, Array(repeating: UInt32(0), count: 17 * 17), 17 * 4)
run("reflect_float", image(reflections, depth), over(reflections), eight)
let mirrored = unpack11(pixel(reflections, 8, 8))
require(near(mirrored, lamp, 0.06), "Expected the kept lamp light in the reflections: \(mirrored)")
require(pixel(reflections, 16, 16) == 0, "Expected the sky pixel left alone")

// The air: no more than 1.5 times the light around.
let airDesc = MTLTextureDescriptor()
airDesc.textureType = .type3D
airDesc.pixelFormat = .r32Uint
airDesc.width = 8; airDesc.height = 8; airDesc.depth = 2
airDesc.usage = [.shaderRead, .shaderWrite]
airDesc.storageMode = .shared
let air = device.makeTexture(descriptor: airDesc)!
upload(air, Array(repeating: pack11(10.0), count: 8 * 8 * 2), 8 * 4)
run("clear_air", [0: air, 3: cells, 4: points], MTLSizeMake(1, 1, 1), MTLSizeMake(8, 8, 2))
let capped = unpack11(pixel(air, 3, 3, 1))
require(abs(luma(capped) - 1.5 * luma(lamp)) < 0.05 * luma(lamp), "Expected the air capped at 1.5x the light around: \(capped)")
upload(air, Array(repeating: pack11(0.5), count: 8 * 8 * 2), 8 * 4)
run("clear_air", [0: air, 3: cells, 4: points], MTLSizeMake(1, 1, 1), MTLSizeMake(8, 8, 2))
require(pixel(air, 3, 3, 1) == pack11(0.5), "Expected dim air left as it was")

// The title's reflections held to half the ambient light, and at least a quarter.
settings[3] = 0.5
settings[4] = 0.25
let held = texture(.r32Uint, 16, 16, [.shaderRead, .shaderWrite])
upload(held, Array(repeating: pack9e5(10.0), count: 16 * 16), 16 * 4)
run("hold_history", [0: held, 2: mean, 3: cells], over(held), eight)
let around = lamp * 0.8
require(abs(luma(unpack(pixel(held, 5, 5))) - 0.5 * luma(around)) < 0.03 * luma(around), "Expected a glaze held to half the light around")
upload(held, Array(repeating: UInt32(0), count: 16 * 16), 16 * 4)
run("hold_history", [0: held, 2: mean, 3: cells], over(held), eight)
require(near(unpack(pixel(held, 5, 5)), around * 0.25, 0.03), "Expected black reflections raised to the floor")

// Bright ground against a black, clear-depth sky. Sky must not compete
// with the ground in the spatial estimate.
let groundDepth = (0..<width * width).map { Float($0 / width < 28 ? 0 : 0.1) }
let groundRadiance = (0..<96 * 54).flatMap { index -> [Float16] in
    if index / 96 < 46 { return [0, 0, 0, 1] }
    return [Float16(lamp.x), Float16(lamp.y), Float16(lamp.z), 1]
}
upload(depth, groundDepth, width * 4)
upload(radiance, groundRadiance, 96 * 8)
run("keep", [0: radiance, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
run("keep_mean", [3: cells], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
run("place_float", [1: depth, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
gather("ground", "float", depth)
upload(diffuse, emptyDiffuse, width * 4)
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
let ground = unpack(pixel(diffuse, 16, 30))
require(ground.x > lit.x * 0.7, "Expected the sky to leave the ground's local bounce visible: \(ground)")

// A cache can exist without enough local light to replace the sky floor.
upload(radiance, Array(repeating: Float16(0), count: 96 * 54 * 4), 96 * 8)
run("keep", [0: radiance, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
run("keep_mean", [3: cells], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
run("gather_float", [1: depth, 3: cells, 4: points], MTLSizeMake(20, 45, 1), MTLSizeMake(8, 2, 1))
upload(diffuse, emptyDiffuse, width * 4)
run("diffuse_float", image(diffuse, depth), over(diffuse), eight)
require(near(unpack(pixel(diffuse, 16, 30)), night, 0.02), "Expected a valid black cache to preserve the sky floor")

// G4 on a lit scene of mixed depth, and on the native depth-stencil.
upload(radiance, groundRadiance, 96 * 8)
run("keep", [0: radiance, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
run("keep_mean", [3: cells], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
upload(depth, mixed, width * 4)
run("place_float", [1: depth, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
gather("mixed", "float", depth)
// Uneven depth and light, cell by cell: the sums' terms differ, so a contracted or
// reordered FMA in one kernel shows in the bytes (flat scenes hide it).
let variedDepth = (0..<width * width).map { i -> Float in i % 13 == 5 ? 0 : 0.02 + 0.18 * Float((i * 7919) % 97) / 97 }
let variedRadiance = (0..<96 * 54).flatMap { i -> [Float16] in
    let h = (i &* 2654435761) & 0xffff
    return [Float16(Float(h % 251) / 50), Float16(Float((h / 7) % 241) / 60), Float16(Float((h / 13) % 239) / 80), 1]
}
upload(radiance, variedRadiance, 96 * 8)
run("keep", [0: radiance, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
run("keep_mean", [3: cells], MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1))
upload(depth, variedDepth, width * 4)
run("place_float", [1: depth, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
gather("varied", "float", depth)
run("place_depth", [1: nativeDepth, 3: cells], MTLSizeMake(8, 9, 1), MTLSizeMake(8, 4, 1))
gather("native depth, varied light", "depth", nativeDepth)
require(gatherCompared == 5, "Expected five gather comparisons, ran \(gatherCompared)")

print("\(device.name): \(names.count + tiledNames.count) Metal kernels compiled and \(dispatches) synthetic compute dispatches completed; gather_tg and [32, 2, 1] byte-identical to gather in \(gatherCompared) scenes")
"#;
}
