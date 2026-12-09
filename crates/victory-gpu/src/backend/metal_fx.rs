//! Encoder entry points for the native renderer. Encode scaling at the guest
//! dispatch's position in the list, and interpolate before compositing or
//! presenting. Submit all of a stream's command buffers in order on one queue.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use victory_metal::metalfx::{
    ColorMode, FrameGeometry, FrameInterpolator, Images, InterpolatorConfig, InterpolatorFrame,
    SpatialConfig, SpatialScaler, TemporalConfig, TemporalFrame, TemporalScaler,
};
use victory_metal::sys::{self, WMTPixelFormat as Pixel, WMTResourceOptions, WMTTextureUsage};
use victory_metal::texture::{Texture, TextureDescriptor};
use victory_metal::{CommandBuffer, Device, Error, Result};

use super::metal::MetalBackend;
use super::metal_render::{MetalDrawCmd, MetalTargetRef};
use super::metal_texture::MetalTexture;
use crate::ffx::UpscaleDispatch;

mod finish;
pub(in crate::backend) mod sky_probe;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Temporal,
    Spatial,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScaleMethod {
    Temporal,
    Spatial,
}

#[derive(Clone)]
pub(crate) struct UpscaleTextures {
    pub color: Texture,
    pub output: Texture,
    /// The title texture behind `output`, which the upscale writes.
    pub(super) output_texture: Arc<MetalTexture>,
    pub depth: Option<Texture>,
    pub(super) depth_texture: Option<Arc<MetalTexture>>,
    pub motion: Option<Texture>,
    pub exposure: Option<Texture>,
    pub reactive: Option<Texture>,
}

impl UpscaleTextures {
    pub(crate) fn resolve(
        dispatch: &UpscaleDispatch,
        mut texture: impl FnMut(usize) -> Option<Arc<MetalTexture>>,
    ) -> Option<Self> {
        let mut get = |role, id| {
            let texture = (id != 0).then(|| texture(id)).flatten();
            if id != 0 && texture.is_none() {
                tracing::debug!(role, id, "FidelityFX resource has no Metal texture");
            }
            texture
        };
        let color = get("color", dispatch.color.id)?.texture.clone();
        let output_texture = get("output", dispatch.output.id)?;
        let output = output_texture.texture.clone();
        let depth_texture = get("depth", dispatch.depth.id);
        let mut get_view = |role, id| get(role, id).map(|texture| texture.texture.clone());
        Some(Self {
            color,
            output,
            output_texture,
            depth: depth_texture.as_ref().map(|texture| texture.texture.clone()),
            depth_texture,
            motion: get_view("motion", dispatch.motion.id),
            exposure: get_view("exposure", dispatch.exposure.id),
            reactive: get_view("reactive", dispatch.reactive.id),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TemporalKey {
    context: Option<u64>,
    config: TemporalConfig,
}

pub(crate) struct MetalFxUpscaler {
    mode: Mode,
    temporal: Option<(TemporalKey, Result<TemporalScaler>)>,
    spatial: Option<(SpatialConfig, Result<SpatialScaler>)>,
    temporal_valid: bool,
    finish: finish::Finish,
}

impl MetalFxUpscaler {
    pub(crate) fn new() -> Self {
        let mode = match std::env::var("VICTORY_METALFX").as_deref() {
            Ok("off") => Mode::Off,
            Ok("spatial") => Mode::Spatial,
            _ => Mode::Temporal,
        };
        Self {
            mode,
            temporal: None,
            spatial: None,
            temporal_valid: false,
            finish: finish::Finish::default(),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.mode != Mode::Off
    }

    /// The scaler that last wrote the scene color. Pair it with frame
    /// interpolation from the same dispatch to share its motion data.
    pub(crate) fn temporal_scaler(&self) -> Option<&TemporalScaler> {
        self.temporal_valid
            .then(|| self.temporal.as_ref()?.1.as_ref().ok())
            .flatten()
    }

    pub(crate) fn invalidate_history(&mut self) {
        self.temporal_valid = false;
    }

    /// With no command buffer, check the exact native descriptor and textures
    /// so a rejected dispatch can still run through the title's FidelityFX.
    /// `barrier` orders our own passes against MetalFX's encoders, which are
    /// outside the command buffer's fence chain.
    pub(crate) fn process(
        &mut self,
        device: &Device,
        cb: Option<&CommandBuffer>,
        dispatch: &UpscaleDispatch,
        textures: &UpscaleTextures,
        barrier: &dyn Fn(&CommandBuffer),
    ) -> Result<Option<ScaleMethod>> {
        if !self.enabled() {
            return Ok(None);
        }
        let images = Images {
            input: size(&textures.color)?,
            output: size(&textures.output)?,
            color_format: textures.color.pixel_format(),
            output_format: textures.output.pixel_format(),
        };
        if dispatch.upscale_size != [0; 2] && dispatch.upscale_size != images.output {
            if cb.is_some() {
                self.invalidate_history();
            }
            return Err(Error(
                "FidelityFX output size differs from the Metal texture".into(),
            ));
        }
        let context = dispatch.context;
        let geometry = geometry(dispatch, images.input);
        let history_valid = self.temporal_valid;
        if cb.is_some() {
            self.invalidate_history();
        }
        if self.mode == Mode::Temporal
            && let (Some(depth), Some(motion)) = (&textures.depth, &textures.motion)
        {
            // MetalFX reads a 1x1 R16Float exposure; another format is converted.
            let title_exposure = textures
                .exposure
                .as_ref()
                .filter(|_| !context.is_some_and(|c| c.auto_exposure));
            let converted_exposure = match title_exposure {
                Some(exposure) if exposure.pixel_format() != Pixel::WMTPixelFormatR16Float => {
                    Some((exposure, self.finish.exposure(device)?))
                }
                _ => None,
            };
            let exposure = converted_exposure.as_ref().map(|(_, converted)| converted).or(title_exposure);
            let finish = self.finish.plan(device, dispatch.sharpening, &textures.output_texture);
            let scene = finish.and_then(|_| self.finish.scene(device, images.output).ok());
            let finish = finish.filter(|_| scene.is_some());
            let output = scene.unwrap_or_else(|| textures.output.clone());
            let reactive = textures.reactive.as_ref();
            let config = TemporalConfig {
                images: Images { output_format: output.pixel_format(), ..images },
                depth_format: depth.pixel_format(),
                motion_format: motion.pixel_format(),
                reactive_format: reactive.map(Texture::pixel_format),
                exposure_format: exposure.map(Texture::pixel_format),
                output_resolution_motion: context.is_some_and(|c| c.output_resolution_motion),
                jittered_motion: context.is_some_and(|c| c.jittered_motion),
                // A fixed-scale scaler unless the title renders less than its color texture.
                dynamic_content: context.is_some_and(|c| c.dynamic_resolution)
                    || geometry.content != images.input,
            };
            let key = TemporalKey {
                context: context.map(|c| c.id),
                config,
            };
            let changed = self
                .temporal
                .as_ref()
                .is_none_or(|(previous, _)| *previous != key);
            if changed {
                self.invalidate_history();
                let scaler = TemporalScaler::new(device, config);
                match &scaler {
                    Ok(_) => tracing::info!(?config, ?finish, "MetalFX temporal scaler made"),
                    Err(error) => tracing::debug!(%error, ?config, "MetalFX temporal scaler unavailable"),
                }
                self.temporal = Some((key, scaler));
            }
            if let Some((_, Ok(scaler))) = self.temporal.as_mut() {
                let frame = TemporalFrame {
                    color: &textures.color,
                    output: &output,
                    depth,
                    motion,
                    exposure,
                    reactive,
                    geometry: FrameGeometry {
                        reset: geometry.reset || changed || !history_valid,
                        ..geometry
                    },
                    pre_exposure: dispatch.pre_exposure,
                };
                let result = match cb {
                    Some(cb) => (|| -> Result<()> {
                        if let Some((title, converted)) = &converted_exposure {
                            self.finish.encode_exposure(device, cb, title, converted)?;
                            barrier(cb);
                        }
                        scaler.encode(cb, frame)?;
                        if let Some(plan) = finish {
                            barrier(cb);
                            self.finish.encode(device, cb, plan, &output, &textures.output)?;
                        }
                        Ok(())
                    })(),
                    None => scaler.validate(frame),
                };
                match result {
                    Ok(()) => {
                        self.temporal_valid |= cb.is_some();
                        return Ok(Some(ScaleMethod::Temporal));
                    }
                    Err(error) => {
                        tracing::debug!(%error, "MetalFX temporal dispatch fell back to spatial");
                    }
                }
            }
        }

        let color_mode =
            if context.is_some_and(|c| c.perceptual_color) || dispatch.flags & (1 << 1) != 0 {
                ColorMode::Perceptual
            } else if context.is_some_and(|c| c.hdr) {
                ColorMode::Hdr
            } else {
                ColorMode::Linear
            };
        let config = SpatialConfig { images, color_mode };
        if self
            .spatial
            .as_ref()
            .is_none_or(|(previous, _)| *previous != config)
        {
            self.spatial = Some((config, SpatialScaler::new(device, config)));
        }
        let (_, scaler) = self.spatial.as_mut().unwrap();
        let scaler = scaler.as_mut().map_err(|error| {
            tracing::debug!(%error, ?config, "MetalFX spatial scaler unavailable");
            error.clone()
        })?;
        let result = match cb {
            Some(cb) => scaler.encode(cb, &textures.color, &textures.output, geometry.content),
            None => scaler.validate(&textures.color, &textures.output, geometry.content),
        };
        if let Err(ref error) = result {
            tracing::debug!(%error, ?config, "MetalFX spatial dispatch failed");
        }
        result?;
        Ok(Some(ScaleMethod::Spatial))
    }
}

pub(crate) struct MetalFxState {
    pub(crate) upscaler: MetalFxUpscaler,
    pub(crate) frame_input: Option<(u64, FrameGenInput)>,
}

impl MetalFxState {
    pub(crate) fn new() -> Self {
        Self { upscaler: MetalFxUpscaler::new(), frame_input: None }
    }
}

/// The latest executed upscale's motion data for one present. The renderer
/// supplies the scene color as it looked at present time.
pub(crate) struct FrameGenInput {
    dispatch: UpscaleDispatch,
    depth: Texture,
    pub(super) depth_texture: Option<Arc<MetalTexture>>,
    motion: Texture,
}

impl FrameGenInput {
    pub(crate) fn from_upscale(
        dispatch: UpscaleDispatch,
        textures: &UpscaleTextures,
    ) -> Option<Self> {
        Some(Self {
            dispatch,
            depth: textures.depth.clone()?,
            depth_texture: textures.depth_texture.clone(),
            motion: textures.motion.clone()?,
        })
    }

    pub(crate) fn matches_output_size(&self, color: &Texture) -> bool {
        self.dispatch.upscale_size.map(u64::from) == [color.width(), color.height()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FrameGenKey {
    context: Option<u64>,
    config: InterpolatorConfig,
    scaler: Option<u64>,
}

/// Per swap chain. Uses a private snapshot because the guest may reuse the
/// same color texture every frame; retaining its handle would alias frame N.
pub(crate) struct MetalFrameGen {
    enabled: bool,
    effect: Option<(FrameGenKey, Result<FrameGenEffect>)>,
}

struct FrameGenEffect {
    interpolator: FrameInterpolator,
    previous: Texture,
    output: Texture,
    history_valid: bool,
}

impl MetalFrameGen {
    pub(crate) fn new() -> Self {
        Self {
            enabled: std::env::var_os("VICTORY_METALFX_FG").is_some_and(|value| value == "1"),
            effect: None,
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn invalidate_history(&mut self) {
        if let Some((_, Ok(effect))) = &mut self.effect {
            effect.history_valid = false;
        }
    }

    /// Call once for each real present. Consume the generated scene on the
    /// same ordered queue before the next call overwrites it.
    pub(crate) fn encode_present(
        &mut self,
        device: &Device,
        cb: &CommandBuffer,
        color: &Texture,
        input: FrameGenInput,
        scaler: Option<&TemporalScaler>,
    ) -> Result<Option<Texture>> {
        if !self.enabled {
            return Ok(None);
        }
        let _stage = super::metal_frame_profile::nested(super::metal_frame_profile::Stage::MetalFx);
        let result = self.interpolate(device, cb, color, &input, scaler);
        if result.is_err() {
            self.invalidate_history();
        }
        result
    }

    fn interpolate(
        &mut self,
        device: &Device,
        cb: &CommandBuffer,
        color: &Texture,
        input: &FrameGenInput,
        scaler: Option<&TemporalScaler>,
    ) -> Result<Option<Texture>> {
        let dispatch = &input.dispatch;
        let input_size = size(&input.depth)?;
        let output_size = size(color)?;
        let format = color.pixel_format();
        let config = InterpolatorConfig {
            images: Images {
                input: input_size,
                output: output_size,
                color_format: format,
                output_format: format,
            },
            depth_format: input.depth.pixel_format(),
            motion_format: input.motion.pixel_format(),
            ui_format: None,
        };
        let key = FrameGenKey {
            context: dispatch.context.map(|c| c.id),
            config,
            scaler: scaler.map(TemporalScaler::handle),
        };
        if self
            .effect
            .as_ref()
            .is_none_or(|(previous, _)| *previous != key)
        {
            self.effect = Some((key, FrameGenEffect::new(device, config, scaler)));
        }
        let (_, effect) = self.effect.as_mut().unwrap();
        let effect = effect.as_mut().map_err(|e| e.clone())?;
        let mut geometry = geometry(dispatch, input_size);
        geometry.reset |= !effect.history_valid;
        let previous_color = if geometry.reset {
            color
        } else {
            &effect.previous
        };
        let near_plane = dispatch.camera_near.min(dispatch.camera_far);
        let far_plane = dispatch.camera_near.max(dispatch.camera_far);
        effect.interpolator.encode(
            cb,
            InterpolatorFrame {
                color,
                previous_color,
                depth: &input.depth,
                motion: &input.motion,
                ui: None,
                output: &effect.output,
                geometry,
                ui_composited: false,
                delta_seconds: dispatch.frame_time_ms * 0.001,
                near_plane,
                far_plane,
                vertical_fov_degrees: dispatch.vertical_fov_radians.to_degrees(),
                aspect_ratio: output_size[0] as f32 / output_size[1] as f32,
            },
        )?;

        let pool = victory_metal::Pool::new();
        let mut blit = cb.blit_encoder()?;
        blit.copy_texture_2d(color, &effect.previous, output_size);
        blit.finish();
        drop(pool);
        effect.history_valid = true;
        Ok((!geometry.reset).then(|| effect.output.clone()))
    }
}

impl FrameGenEffect {
    fn new(
        device: &Device,
        config: InterpolatorConfig,
        scaler: Option<&TemporalScaler>,
    ) -> Result<Self> {
        let interpolator = FrameInterpolator::new(device, config, scaler)?;
        let [width, height] = config.images.output;
        let desc = TextureDescriptor {
            pixel_format: config.images.output_format,
            width,
            height,
            usage: WMTTextureUsage(1 | 2 | 4), // shader read/write and render target
            options: WMTResourceOptions(0x20), // private storage
            ..TextureDescriptor::default()
        };
        Ok(Self {
            interpolator,
            previous: device.new_texture(&desc)?,
            output: device.new_texture(&desc)?,
            history_valid: false,
        })
    }
}

fn size(texture: &Texture) -> Result<[u32; 2]> {
    Ok([
        u32::try_from(texture.width())
            .map_err(|_| Error("MetalFX texture width overflow".into()))?,
        u32::try_from(texture.height())
            .map_err(|_| Error("MetalFX texture height overflow".into()))?,
    ])
}

fn geometry(dispatch: &UpscaleDispatch, texture_size: [u32; 2]) -> FrameGeometry {
    FrameGeometry {
        content: if dispatch.render_size == [0; 2] {
            texture_size
        } else {
            dispatch.render_size
        },
        depth_reversed: dispatch
            .context
            .map_or(dispatch.camera_near > dispatch.camera_far, |context| {
                context.reversed_depth
            }),
        reset: dispatch.reset,
        jitter: dispatch.jitter,
        motion_scale: dispatch.motion_scale,
    }
}

struct Xray {
    dir: PathBuf,
    world_frame: u32,
    capture_frame: u32,
    last_dispatch_frame: Option<u64>,
    geometry_frame: u64,
    geometry: Vec<GeometryPass>,
    capture: Option<XrayCapture>,
}

struct GeometryPass {
    depth: u64,
    targets: [MetalTargetRef; 4],
    draws: usize,
    pipeline: String,
}

struct XrayCapture {
    frame: u64,
    readbacks: Vec<XrayReadback>,
    fallback: Option<UpscaleTextures>,
}

fn xray() -> Option<std::sync::MutexGuard<'static, Xray>> {
    static XRAY: OnceLock<Option<Mutex<Xray>>> = OnceLock::new();
    Some(XRAY.get_or_init(|| {
        let dir = std::env::var_os("VICTORY_METAL_XRAY_DIR").filter(|dir| !dir.is_empty())?;
        Some(Mutex::new(Xray {
            dir: PathBuf::from(dir),
            world_frame: 0,
            capture_frame: if std::env::var_os("VICTORY_METAL_XRAY_FRAME").is_some_and(|frame| frame == "2") { 2 } else { 3 },
            last_dispatch_frame: None,
            geometry_frame: 0,
            geometry: Vec::new(),
            capture: None,
        }))
    }).as_ref()?.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(super) fn xray_draw(frame: u64, draw: &MetalDrawCmd, draws: usize) {
    let Some(depth) = draw.depth.as_ref() else { return };
    let Some([Some(rt0), Some(rt1), Some(rt2), Some(rt3)]) = draw.targets.get(..4) else { return };
    let Some(mut xray) = xray() else { return };
    let observing_fallback = xray.capture.as_ref().is_some_and(|capture| {
        capture.frame == frame && capture.fallback.is_some()
    });
    if xray.world_frame >= xray.capture_frame && !observing_fallback {
        return;
    }
    if xray.geometry_frame != frame {
        xray.geometry_frame = frame;
        xray.geometry.clear();
    }
    let targets = [rt0, rt1, rt2, rt3];
    let depth = depth.texture.texture.handle();
    if let Some(pass) = xray.geometry.iter_mut().find(|pass| {
        pass.depth == depth && pass.targets.iter().zip(targets).all(|(a, b)| {
            a.texture.texture.handle() == b.texture.texture.handle() && a.level == b.level && a.slice == b.slice
        })
    }) {
        pass.draws += draws;
    } else {
        xray.geometry.push(GeometryPass {
            depth,
            targets: targets.map(Clone::clone),
            draws,
            pipeline: draw.pso.name.clone(),
        });
    }
}

impl Xray {
    fn start(&mut self, frame: u64) -> Option<XrayCapture> {
        if self.world_frame >= self.capture_frame || self.last_dispatch_frame == Some(frame) {
            return None;
        }
        self.last_dispatch_frame = Some(frame);
        self.world_frame += 1;
        tracing::info!(frame, world_frame = self.world_frame, "Metal X-Ray saw upscale");
        (self.world_frame == self.capture_frame).then(|| XrayCapture {
            frame,
            readbacks: Vec::new(),
            fallback: None,
        })
    }

    fn geometry(&self, frame: u64, textures: &UpscaleTextures) -> Option<&GeometryPass> {
        if self.geometry_frame != frame {
            return None;
        }
        let color_size = [textures.color.width(), textures.color.height()];
        self.geometry.iter().max_by_key(|pass| {
            let first = &pass.targets[0];
            let texture = &first.texture.texture;
            let size = [texture.width() >> first.level, texture.height() >> first.level];
            (
                textures.depth.as_ref().is_some_and(|depth| depth.handle() == pass.depth),
                size == color_size,
                pass.draws,
            )
        })
    }
}

impl MetalFxState {
    pub(super) fn process_upscale(
        &mut self,
        device: &Device,
        cb: &CommandBuffer,
        frame: u64,
        dispatch: &UpscaleDispatch,
        textures: &UpscaleTextures,
        barrier: &dyn Fn(&CommandBuffer),
    ) -> Result<Option<ScaleMethod>> {
        let _stage = super::metal_frame_profile::nested(super::metal_frame_profile::Stage::MetalFx);
        let mut xray = xray();
        let mut capture = xray.as_mut().and_then(|xray| xray.start(frame));
        if let (Some(xray), Some(capture)) = (xray.as_ref(), capture.as_mut()) {
            capture.inputs(device, cb, textures);
            capture.geometry(device, cb, xray.geometry(frame, textures));
        }
        let result = self.upscaler.process(device, Some(cb), dispatch, textures, barrier);
        if let (Some(xray), Some(mut capture)) = (xray.as_mut(), capture) {
            if matches!(result, Ok(Some(_))) {
                capture.texture(device, cb, "xray_ffx_output", &textures.output, 0, 0);
            }
            xray.geometry.clear();
            xray.capture = Some(capture);
        }
        result
    }
}

pub(super) fn xray_fallback(backend: &MetalBackend, frame: u64, dispatch: &UpscaleDispatch) {
    let Some(mut xray) = xray() else { return };
    let Some(mut capture) = xray.start(frame) else { return };
    capture.fallback = UpscaleTextures::resolve(dispatch, |id| {
        if !crate::resource::is_live_texture(id) {
            return None;
        }
        backend.texture_for(id as crate::object::This)
    });
    xray.capture = Some(capture);
}

pub(super) fn xray_wants_present(frame: u64) -> bool {
    xray().is_some_and(|xray| xray.capture.as_ref().is_some_and(|capture| capture.frame == frame))
}

pub(super) fn xray_depth(frame: u64) -> Option<Arc<MetalTexture>> {
    let xray = xray()?;
    let capture = xray.capture.as_ref().filter(|capture| capture.frame == frame)?;
    capture.fallback.as_ref()?.depth_texture.clone()
}

pub(super) fn xray_present(
    backend: &MetalBackend,
    frame: u64,
    planes: &[Arc<MetalTexture>],
    snapshot: impl FnOnce(&Path),
) {
    let Some(mut xray) = xray() else { return };
    if xray.capture.as_ref().map(|capture| capture.frame) != Some(frame) {
        return;
    }
    let _pool = victory_metal::Pool::new();
    let mut capture = xray.capture.take().unwrap();
    let Ok(cb) = backend.queue.command_buffer() else { return };
    // A raw primary-queue buffer begins no lane order: the compute work the
    // present buffer still owes a wait for (a wait passed on a compute
    // flight) runs first, as do the planes it wrote.
    super::metal_render::wait_async_lane(&cb);
    let device = &backend.device;
    if let Some(textures) = capture.fallback.take() {
        // With MetalFX off the original dispatch runs on the title's command
        // list. These textures are observed at present, after that list.
        capture.inputs(device, &cb, &textures);
        capture.texture(device, &cb, "xray_ffx_output", &textures.output, 0, 0);
        tracing::info!(frame, "Metal X-Ray reading guest FidelityFX textures at present");
        capture.geometry(device, &cb, xray.geometry(frame, &textures));
    }
    for (name, plane) in ["xray_plane0", "xray_plane1"].into_iter().zip(planes) {
        capture.texture(device, &cb, name, &plane.texture, 0, 0);
    }
    backend.note_commit_residency();
    let Some(cb) = super::metal_shutdown::commit(cb) else { return };
    if let Err(error) = backend.wait_for_gpu(&cb, "X-Ray readback") {
        if !super::metal_shutdown::device_lost() {
            tracing::warn!(frame, %error, "Metal X-Ray readback failed");
        }
        return;
    }
    if let Err(error) = create_capture_dir(&xray.dir) {
        tracing::warn!(%error, dir = %xray.dir.display(), "Metal X-Ray folder unavailable");
        return;
    }
    snapshot(&xray.dir);
    for readback in capture.readbacks {
        readback.save(&xray.dir);
    }
    xray.geometry.clear();
    tracing::info!(frame, dir = %xray.dir.display(), "Metal X-Ray capture finished");
}

// The workspace marker also identifies other worktrees on the Wine host.
pub(super) fn create_capture_dir(dir: &Path) -> std::io::Result<()> {
    let absolute = std::path::absolute(dir)?;
    let existing = absolute.ancestors().find(|path| path.exists())
        .ok_or_else(|| std::io::Error::other("capture path has no accessible parent"))?;
    let resolved = existing.canonicalize()?.join(absolute.strip_prefix(existing).unwrap());
    if resolved.ancestors().any(|path| path.join(".victory-root").is_file()) {
        return Err(std::io::Error::other("capture path is inside a Victory source tree"));
    }
    std::fs::create_dir_all(absolute)
}

impl XrayCapture {
    fn inputs(&mut self, device: &Device, cb: &CommandBuffer, textures: &UpscaleTextures) {
        self.texture(device, cb, "xray_ffx_color", &textures.color, 0, 0);
        if let Some(depth) = &textures.depth {
            self.texture(device, cb, "xray_ffx_depth", depth, 0, 0);
        }
        if let Some(motion) = &textures.motion {
            self.texture(device, cb, "xray_ffx_motion", motion, 0, 0);
        }
    }

    fn geometry(&mut self, device: &Device, cb: &CommandBuffer, pass: Option<&GeometryPass>) {
        let Some(pass) = pass else {
            tracing::warn!(frame = self.frame, "Metal X-Ray saw no pass with four color attachments");
            return;
        };
        tracing::info!(
            frame = self.frame, draws = pass.draws, depth = pass.depth,
            pipeline = %pass.pipeline, "Metal X-Ray selected G-buffer pass"
        );
        for (name, rt) in ["xray_gbuf_rt0", "xray_gbuf_rt1", "xray_gbuf_rt2", "xray_gbuf_rt3"]
            .into_iter().zip(&pass.targets)
        {
            self.texture(device, cb, name, &rt.texture.texture, rt.level, rt.slice);
        }
    }

    fn texture(
        &mut self,
        device: &Device,
        cb: &CommandBuffer,
        name: &'static str,
        texture: &Texture,
        level: u16,
        slice: u16,
    ) {
        match XrayReadback::encode(device, cb, name, texture, level, slice) {
            Ok(readback) => self.readbacks.push(readback),
            Err(error) => tracing::warn!(name, %error, "Metal X-Ray could not encode readback"),
        }
    }
}

pub(super) struct XrayReadback {
    name: &'static str,
    format: Pixel,
    pub(super) width: u32,
    height: u32,
    pitch: u32,
    pixel_bytes: usize,
    address: usize,
    pub(super) submission: Option<victory_metal::Object>,
    buffer: Option<victory_metal::Buffer>,
}

impl Drop for XrayReadback {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        if let Some(submission) = self.submission.take() {
            // SAFETY: the retained command buffer stays live through the wait.
            unsafe {
                let handle = submission.handle();
                let status = sys::MTLCommandBuffer_status(handle);
                if matches!(status,
                    sys::WMTCommandBufferStatus::WMTCommandBufferStatusCommitted |
                    sys::WMTCommandBufferStatus::WMTCommandBufferStatusScheduled
                ) {
                    sys::MTLCommandBuffer_waitUntilCompleted(handle);
                }
            }
        }
        drop(self.buffer.take());
        // SAFETY: this is the base of the VirtualAlloc allocation owned here.
        unsafe { VirtualFree(self.address as *mut _, 0, MEM_RELEASE) };
    }
}

impl XrayReadback {
    pub(super) fn buffer(&self) -> &victory_metal::Buffer {
        self.buffer.as_ref().unwrap()
    }

    fn encode(
        device: &Device,
        cb: &CommandBuffer,
        name: &'static str,
        texture: &Texture,
        level: u16,
        slice: u16,
    ) -> Result<Self> {
        let [width, height] = size(texture)?.map(|v| (v >> level).max(1));
        let format = texture.pixel_format();
        let mut readback = Self::allocate(device, name, format, width, height)?;
        let command = readback.copy(texture.handle(), level, slice, 0, height, 0);
        // SAFETY: handles are live and the command is valid for this encoder call.
        unsafe {
            let encoder = sys::MTLCommandBuffer_blitCommandEncoder(cb.handle());
            if encoder == 0 {
                return Err(Error("readback blit encoder unavailable".into()));
            }
            let kind = victory_metal::events::EncoderKind::Blit;
            let update = cb.begin_fenced_encoder(encoder, kind);
            sys::MTLBlitCommandEncoder_encodeCommands(encoder, (&raw const command).cast());
            cb.end_fenced_encoder(encoder, kind, update);
        }
        readback.submission = victory_metal::Object::retain(cb.handle());
        tracing::info!(name, handle = texture.handle(), format = format.0, width, height, level, slice, "Metal X-Ray queued readback");
        Ok(readback)
    }

    fn allocate(device: &Device, name: &'static str, format: Pixel, width: u32, height: u32) -> Result<Self> {
        let pixel_bytes = pixel_bytes(format)
            .ok_or_else(|| Error(format!("unsupported pixel format {}", format.0)))?;
        let pitch = (width * pixel_bytes as u32).next_multiple_of(256);
        Self::allocate_rows(device, name, format, width, height, pitch, pixel_bytes)
    }

    pub(super) fn allocate_rows(
        device: &Device, name: &'static str, format: Pixel, width: u32, height: u32,
        pitch: u32, pixel_bytes: usize,
    ) -> Result<Self> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let bytes = (pitch as usize * height as usize).next_multiple_of(64 << 10);
        // SAFETY: allocation is owned by the readback until after the GPU completes.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if mem.is_null() {
            return Err(Error("readback allocation failed".into()));
        }
        let mut readback = Self {
            name, format, width, height, pitch, pixel_bytes, address: mem as usize,
            submission: None, buffer: None,
        };
        // SAFETY: mem is aligned and retained for the lifetime of the wrapped buffer.
        let buffer = unsafe { device.wrap(mem, bytes as u64) }?;
        readback.buffer = Some(buffer);
        Ok(readback)
    }

    pub(super) fn copy(&self, handle: u64, level: u16, slice: u16, y: u32, rows: u32, dest_row: u32) -> sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption {
        sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToBufferWithBlitOption,
            reserved: [0; 3],
            next: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
            src: handle,
            slice: slice.into(),
            level,
            options: if self.format == Pixel::WMTPixelFormatDepth32Float_Stencil8 {
                sys::WMTBlitOption::WMTBlitOptionDepthFromDepthStencil.0
            } else { 0 },
            origin: sys::WMTOrigin { x: 0, y: y.into(), z: 0 },
            size: sys::WMTSize { width: self.width.into(), height: rows.into(), depth: 1 },
            dst: self.buffer().handle(),
            offset: u64::from(dest_row) * u64::from(self.pitch),
            bytes_per_row: self.pitch,
            bytes_per_image: 0,
        }
    }

    fn save(&self, dir: &Path) {
        let Some(submission) = &self.submission else { return };
        // SAFETY: the readback retains the command buffer.
        let status = unsafe { sys::MTLCommandBuffer_status(submission.handle()) };
        if status != sys::WMTCommandBufferStatus::WMTCommandBufferStatusCompleted {
            tracing::warn!(name = self.name, status = status.0, "Metal X-Ray source submission did not complete");
            return;
        }
        let path = dir.join(format!("{}.png", self.name));
        self.save_image(&path, self.width, self.format);
    }

    pub(super) fn save_image(&self, path: &Path, width: u32, format: Pixel) {
        // SAFETY: the command buffer completed and owns the copy to this allocation.
        let rows = unsafe {
            std::slice::from_raw_parts(self.address as *const u8, self.pitch as usize * self.height as usize)
        };
        let mut raw = Vec::with_capacity((width as usize * 4 + 1) * self.height as usize);
        let mut min = [f32::INFINITY; 4];
        let mut max = [f32::NEG_INFINITY; 4];
        let mut zero_depth = 0;
        for row in rows.chunks_exact(self.pitch as usize) {
            raw.push(0); // PNG scanline filter: none.
            for x in 0..width {
                let x = sky_probe::sample_coordinate(x, width, self.width) as usize * self.pixel_bytes;
                let rgba = decode_pixel(format, &row[x..x + self.pixel_bytes]);
                if self.name == "sky_depth" {
                    zero_depth += u32::from(rgba[0] == 0.0);
                }
                for (channel, value) in rgba.into_iter().enumerate() {
                    if value.is_finite() {
                        min[channel] = min[channel].min(value);
                        max[channel] = max[channel].max(value);
                    }
                }
                raw.extend(self.visualize(rgba));
            }
        }
        if self.name == "sky_depth" {
            tracing::info!(path = %path.display(), zero_depth, pixels = width * self.height, "Metal sky probe depth coverage");
        }
        match save_png(path, width, self.height, &raw) {
            Ok(()) => tracing::info!(path = %path.display(), ?min, ?max, "Metal X-Ray saved texture"),
            Err(error) => tracing::warn!(path = %path.display(), %error, "Metal X-Ray PNG failed"),
        }
    }

    fn visualize(&self, [r, g, b, a]: [f32; 4]) -> [u8; 4] {
        use Pixel as P;
        let rgb = match self.name {
            "xray_ffx_depth" | "sky_depth" => [r.max(0.0).powf(0.20); 3],
            "xray_ffx_motion" => [0.5 + 0.5 * r, 0.5 + 0.5 * g, 0.5],
            "xray_ffx_color" | "xray_ffx_output" | "sky_before" | "sky_after"
            | "composite_before" | "composite_after" | "composite_srv_040" | "composite_srv_060" | "composite_srv_080"
            | "taa_current" | "taa_history" | "taa_resolved" | "taa_history_packed" | "taa_history_out" => [r, g, b].map(|v| {
                if v.is_infinite() && v.is_sign_positive() { 1.0 } else {
                    let v = v.max(0.0);
                    linear_to_srgb(v / (1.0 + v))
                }
            }),
            "xray_plane0" | "xray_plane1" => [r, g, b],
            _ if matches!(self.format, P::WMTPixelFormatRGBA8Snorm | P::WMTPixelFormatRG8Snorm | P::WMTPixelFormatRG16Snorm) => {
                [r, g, b].map(|v| 0.5 + 0.5 * v)
            }
            _ => [r, g, b],
        };
        // Only the overlay's alpha controls visibility. Preserve its values in the PNG.
        let alpha = if self.name == "xray_plane1" { a } else { 1.0 };
        [rgb[0], rgb[1], rgb[2], alpha].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

pub(super) fn pixel_bytes(format: Pixel) -> Option<usize> {
    use Pixel as P;
    Some(match format {
        P::WMTPixelFormatR8Unorm | P::WMTPixelFormatR8Uint => 1,
        P::WMTPixelFormatR16Unorm | P::WMTPixelFormatDepth16Unorm | P::WMTPixelFormatR16Float
        | P::WMTPixelFormatRG8Unorm | P::WMTPixelFormatRG8Snorm | P::WMTPixelFormatRG8Uint => 2,
        P::WMTPixelFormatRGBA8Unorm | P::WMTPixelFormatRGBA8Unorm_sRGB | P::WMTPixelFormatRGBA8Snorm
        | P::WMTPixelFormatRGBA8Uint | P::WMTPixelFormatBGRA8Unorm | P::WMTPixelFormatBGRA8Unorm_sRGB
        | P::WMTPixelFormatRG16Float | P::WMTPixelFormatRG16Snorm | P::WMTPixelFormatRG16Unorm
        | P::WMTPixelFormatRGB10A2Unorm | P::WMTPixelFormatRG11B10Float | P::WMTPixelFormatRGB9E5Float
        | P::WMTPixelFormatR32Float | P::WMTPixelFormatR32Uint | P::WMTPixelFormatDepth32Float
        | P::WMTPixelFormatDepth32Float_Stencil8 => 4,
        P::WMTPixelFormatRGBA16Float | P::WMTPixelFormatRGBA16Unorm | P::WMTPixelFormatRG32Float => 8,
        P::WMTPixelFormatRGBA32Float => 16,
        _ => return None,
    })
}

pub(super) fn decode_pixel(format: Pixel, p: &[u8]) -> [f32; 4] {
    use Pixel as P;
    let u16_at = |i| u16::from_le_bytes([p[i], p[i + 1]]);
    let u32_at = |i| u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
    let u8n = |i: usize| p[i] as f32 / 255.0;
    let i8n = |i: usize| (p[i] as i8 as f32 / 127.0).max(-1.0);
    let u16n = |i| u16_at(i) as f32 / 65535.0;
    let i16n = |i| (u16_at(i) as i16 as f32 / 32767.0).max(-1.0);
    let f32_at = |i| f32::from_bits(u32_at(i));
    let f16_at = |i| {
        let bits = u16_at(i);
        let value = mini_float(u32::from(bits & 0x7fff), 10);
        if bits & 0x8000 != 0 { -value } else { value }
    };
    let gray = |v| [v, v, v, 1.0];
    match format {
        P::WMTPixelFormatR8Unorm | P::WMTPixelFormatR8Uint => gray(u8n(0)),
        P::WMTPixelFormatR16Unorm | P::WMTPixelFormatDepth16Unorm => gray(u16n(0)),
        P::WMTPixelFormatR16Float => gray(f16_at(0)),
        P::WMTPixelFormatR32Float | P::WMTPixelFormatDepth32Float | P::WMTPixelFormatDepth32Float_Stencil8 => gray(f32_at(0)),
        P::WMTPixelFormatR32Uint => u32_at(0).to_le_bytes().map(|v| v as f32 / 255.0),
        P::WMTPixelFormatRG8Unorm | P::WMTPixelFormatRG8Uint => [u8n(0), u8n(1), 0.0, 1.0],
        P::WMTPixelFormatRG8Snorm => [i8n(0), i8n(1), 0.0, 1.0],
        P::WMTPixelFormatRG16Unorm => [u16n(0), u16n(2), 0.0, 1.0],
        P::WMTPixelFormatRG16Snorm => [i16n(0), i16n(2), 0.0, 1.0],
        P::WMTPixelFormatRG16Float => [f16_at(0), f16_at(2), 0.0, 1.0],
        P::WMTPixelFormatRG32Float => [f32_at(0), f32_at(4), 0.0, 1.0],
        P::WMTPixelFormatRGBA8Unorm | P::WMTPixelFormatRGBA8Unorm_sRGB | P::WMTPixelFormatRGBA8Uint => [0, 1, 2, 3].map(u8n),
        P::WMTPixelFormatRGBA8Snorm => [0, 1, 2, 3].map(i8n),
        P::WMTPixelFormatBGRA8Unorm | P::WMTPixelFormatBGRA8Unorm_sRGB => [2, 1, 0, 3].map(u8n),
        P::WMTPixelFormatRGBA16Float => [0, 2, 4, 6].map(f16_at),
        P::WMTPixelFormatRGBA16Unorm => [0, 2, 4, 6].map(u16n),
        P::WMTPixelFormatRGBA32Float => [0, 4, 8, 12].map(f32_at),
        P::WMTPixelFormatRGB10A2Unorm => {
            let word = u32_at(0);
            let channel = |shift| ((word >> shift) & 1023u32) as f32 / 1023.0;
            [channel(0), channel(10), channel(20), (word >> 30) as f32 / 3.0]
        }
        P::WMTPixelFormatRG11B10Float => {
            let word = u32_at(0);
            [mini_float(word & 0x7ff, 6), mini_float((word >> 11) & 0x7ff, 6), mini_float(word >> 22, 5), 1.0]
        }
        P::WMTPixelFormatRGB9E5Float => {
            let word = u32_at(0);
            let scale = 2.0f32.powi((word >> 27) as i32 - 24);
            let channel = |shift| ((word >> shift) & 511u32) as f32 * scale;
            [channel(0), channel(9), channel(18), 1.0]
        }
        _ => unreachable!("X-Ray decoded an unsupported format"),
    }
}

fn mini_float(bits: u32, fraction_bits: u32) -> f32 {
    let exponent = bits >> fraction_bits;
    let fraction = bits & ((1 << fraction_bits) - 1);
    match exponent {
        0 => fraction as f32 * 2.0f32.powi(-14 - fraction_bits as i32),
        31 if fraction == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits(((exponent + 112) << 23) | (fraction << (23 - fraction_bits))),
    }
}

fn save_png(path: &Path, width: u32, height: u32, raw: &[u8]) -> std::io::Result<()> {
    fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        png.extend((data.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend(kind);
        png.extend(data);
        let crc = zlib_rs::crc32::crc32(0, &png[start..]);
        png.extend(crc.to_be_bytes());
    }

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 6, 0, 0, 0]); // 8-bit RGBA.
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"sRGB", &[0]);
    let mut compressed = vec![0; zlib_rs::compress_bound(raw.len())];
    let (idat, code) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(3));
    if code != zlib_rs::ReturnCode::Ok {
        return Err(std::io::Error::other(format!("PNG compression failed: {code:?}")));
    }
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png)
}

#[cfg(test)]
#[test]
fn xray_decodes_packed_hdr_channels() {
    let rgb9e5 = (16u32 << 27) | (64 << 18) | (128 << 9) | 256;
    assert_eq!(
        decode_pixel(Pixel::WMTPixelFormatRGB9E5Float, &rgb9e5.to_le_bytes()),
        [1.0, 0.5, 0.25, 1.0]
    );
    let rg11b10 = (13u32 << 27) | (14 << 17) | (15 << 6);
    assert_eq!(
        decode_pixel(Pixel::WMTPixelFormatRG11B10Float, &rg11b10.to_le_bytes()),
        [1.0, 0.5, 0.25, 1.0]
    );
    assert_eq!(
        decode_pixel(Pixel::WMTPixelFormatRGBA16Float, &[0, 0x3c, 0, 0xb8, 1, 0, 0, 0x7c]),
        [1.0, -0.5, 2.0f32.powi(-24), f32::INFINITY]
    );
}

#[cfg(test)]
#[test]
fn xray_reads_back_a_private_hdr_render_target() {
    use victory_metal::render::{RenderPassColor, RenderPassDesc};
    if !sys::available() {
        return;
    }
    let _pool = victory_metal::Pool::new();
    let device = Device::first().unwrap();
    let queue = device.new_queue(1).unwrap();
    let texture = device.new_texture(&TextureDescriptor {
        pixel_format: Pixel::WMTPixelFormatRGBA16Float,
        width: 4,
        height: 4,
        usage: WMTTextureUsage::WMTTextureUsageRenderTarget,
        options: WMTResourceOptions::WMTResourceStorageModePrivate,
        ..Default::default()
    }).unwrap();
    let cb = queue.command_buffer().unwrap();
    cb.render_pass_desc(&RenderPassDesc {
        colors: vec![Some(RenderPassColor {
            texture: texture.handle(),
            level: 0,
            slice: 0,
            load_action: sys::WMTLoadAction::WMTLoadActionClear,
            store_action: sys::WMTStoreAction::WMTStoreActionStore,
            clear: [1.0, 0.5, 0.25, 0.0],
        })],
        depth: None,
        stencil: None,
        width: 4,
        height: 4,
        sample_count: 1,
    }, &[]).unwrap();
    let readback = XrayReadback::encode(&device, &cb, "xray_test", &texture, 0, 0).unwrap();
    cb.commit();
    cb.wait().unwrap();
    // SAFETY: the readback owns this memory and the GPU has finished writing.
    let pixel = unsafe { std::slice::from_raw_parts(readback.address as *const u8, 8) };
    assert_eq!(decode_pixel(readback.format, pixel), [1.0, 0.5, 0.25, 0.0]);
}
