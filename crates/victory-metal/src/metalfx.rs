//! MetalFX effects on the Wine backend's Metal command buffers. An effect
//! is mutable per encode and belongs to a single ordered submission stream.

use std::ffi::CStr;
use std::sync::OnceLock;

use crate::sys::{self, WMTPixelFormat, obj_handle_t};
use crate::texture::Texture;
use crate::{CommandBuffer, Device, Error, Object, Result};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Images {
    pub input: [u32; 2],
    pub output: [u32; 2],
    pub color_format: WMTPixelFormat,
    pub output_format: WMTPixelFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalConfig {
    pub images: Images,
    pub depth_format: WMTPixelFormat,
    pub motion_format: WMTPixelFormat,
    pub reactive_format: Option<WMTPixelFormat>,
    /// External exposure, when supplied by the title. MetalFX expects 1x1 R16Float.
    pub exposure_format: Option<WMTPixelFormat>,
    pub output_resolution_motion: bool,
    pub jittered_motion: bool,
    /// Accept a content size below the input texture size (dynamic
    /// resolution). Without it the scaler upscales the whole input at one
    /// fixed scale; a bridge older than `VM_FX_CreateTemporal2` always
    /// makes a dynamic one.
    pub dynamic_content: bool,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    Perceptual = 0,
    Linear = 1,
    Hdr = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialConfig {
    pub images: Images,
    pub color_mode: ColorMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterpolatorConfig {
    /// Input size describes depth and motion; output size describes color and UI.
    pub images: Images,
    pub depth_format: WMTPixelFormat,
    pub motion_format: WMTPixelFormat,
    pub ui_format: Option<WMTPixelFormat>,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameGeometry {
    pub content: [u32; 2],
    pub depth_reversed: bool,
    pub reset: bool,
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
}

pub struct TemporalFrame<'a> {
    pub color: &'a Texture,
    pub depth: &'a Texture,
    pub motion: &'a Texture,
    pub exposure: Option<&'a Texture>,
    pub reactive: Option<&'a Texture>,
    pub output: &'a Texture,
    pub geometry: FrameGeometry,
    pub pre_exposure: f32,
}

pub struct InterpolatorFrame<'a> {
    pub color: &'a Texture,
    pub previous_color: &'a Texture,
    pub depth: &'a Texture,
    pub motion: &'a Texture,
    pub ui: Option<&'a Texture>,
    pub output: &'a Texture,
    pub geometry: FrameGeometry,
    pub ui_composited: bool,
    pub delta_seconds: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub vertical_fov_degrees: f32,
    pub aspect_ratio: f32,
}

pub struct TemporalScaler {
    object: Object,
    config: TemporalConfig,
}

pub struct SpatialScaler(Object);

pub struct FrameInterpolator {
    object: Object,
    _scaler: Option<Object>,
}

#[repr(C)]
struct TemporalDesc {
    images: Images,
    depth_format: WMTPixelFormat,
    motion_format: WMTPixelFormat,
    reactive_format: u32,
    exposure_format: u32,
    output_resolution_motion: u32,
    jittered_motion: u32,
}

/// `vm_fx_temporal_desc2`: the first descriptor and how the content size may vary.
#[repr(C)]
struct TemporalDesc2 {
    base: TemporalDesc,
    dynamic_content: u32,
    reserved: u32,
}

#[repr(C)]
struct InterpolatorDesc {
    images: Images,
    depth_format: WMTPixelFormat,
    motion_format: WMTPixelFormat,
    ui_format: u32,
    reserved: u32,
    scaler: obj_handle_t,
    compiler: obj_handle_t,
}

#[repr(C)]
struct Geometry {
    content: [u32; 2],
    depth_reversed: u32,
    reset: u32,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
}

impl From<FrameGeometry> for Geometry {
    fn from(frame: FrameGeometry) -> Self {
        Self {
            content: frame.content,
            depth_reversed: frame.depth_reversed.into(),
            reset: frame.reset.into(),
            jitter: frame.jitter,
            motion_scale: frame.motion_scale,
        }
    }
}

#[repr(C)]
struct TemporalParams {
    color: obj_handle_t,
    depth: obj_handle_t,
    motion: obj_handle_t,
    exposure: obj_handle_t,
    reactive: obj_handle_t,
    output: obj_handle_t,
    geometry: Geometry,
    pre_exposure: f32,
    reserved: u32,
}

#[repr(C)]
struct SpatialParams {
    color: obj_handle_t,
    output: obj_handle_t,
    content: [u32; 2],
}

#[repr(C)]
struct InterpolatorParams {
    color: obj_handle_t,
    previous_color: obj_handle_t,
    depth: obj_handle_t,
    motion: obj_handle_t,
    ui: obj_handle_t,
    output: obj_handle_t,
    geometry: Geometry,
    delta_seconds: f32,
    near_plane: f32,
    far_plane: f32,
    vertical_fov_degrees: f32,
    aspect_ratio: f32,
    ui_composited: u32,
}

const _: () = {
    assert!(size_of::<TemporalDesc>() == 48);
    assert!(size_of::<TemporalDesc2>() == 56);
    assert!(size_of::<SpatialConfig>() == 28);
    assert!(size_of::<InterpolatorDesc>() == 56);
    assert!(size_of::<TemporalParams>() == 88);
    assert!(size_of::<SpatialParams>() == 24);
    assert!(size_of::<InterpolatorParams>() == 104);
};

struct Export(&'static CStr, OnceLock<usize>);

impl Export {
    const fn new(name: &'static CStr) -> Self {
        Self(name, OnceLock::new())
    }

    fn address(&self) -> Result<usize> {
        match *self
            .1
            .get_or_init(|| sys::symbol(self.0.to_bytes_with_nul()) as usize)
        {
            0 => Err(self.error("missing from victorymetal.dll")),
            address => Ok(address),
        }
    }

    fn error(&self, detail: &str) -> Error {
        Error(format!("{}: {detail}", self.0.to_string_lossy()))
    }

    // SAFETY: T must match this export's descriptor in metalfx.h.
    unsafe fn create<T>(&self, device: &Device, desc: &T) -> Result<Object> {
        let addr = self.address()?;
        let call = unsafe {
            std::mem::transmute::<usize, unsafe extern "C" fn(obj_handle_t, *const T) -> obj_handle_t>(
                addr,
            )
        };
        Object::adopt(unsafe { call(device.handle(), desc) })
            .ok_or_else(|| self.error("effect or format unavailable"))
    }

    // SAFETY: T and effect must match this export in metalfx.h.
    unsafe fn encode<T>(&self, effect: &Object, cb: Option<&CommandBuffer>, frame: &T) -> Result<()> {
        let addr = self.address()?;
        let call = unsafe {
            std::mem::transmute::<
                usize,
                unsafe extern "C" fn(obj_handle_t, obj_handle_t, *const T) -> u32,
            >(addr)
        };
        if unsafe { call(effect.handle(), cb.map_or(0, CommandBuffer::handle), frame) } == 0 {
            return Err(self.error("frame textures or properties rejected"));
        }
        Ok(())
    }
}

static CREATE_TEMPORAL: Export = Export::new(c"VM_FX_CreateTemporal");
static CREATE_TEMPORAL2: Export = Export::new(c"VM_FX_CreateTemporal2");
static CREATE_SPATIAL: Export = Export::new(c"VM_FX_CreateSpatial");
static CREATE_INTERPOLATOR: Export = Export::new(c"VM_FX_CreateInterpolator");
static ENCODE_TEMPORAL: Export = Export::new(c"VM_FX_EncodeTemporal");
static ENCODE_SPATIAL: Export = Export::new(c"VM_FX_EncodeSpatial");
static ENCODE_INTERPOLATOR: Export = Export::new(c"VM_FX_EncodeInterpolator");

fn handle(texture: Option<&Texture>) -> obj_handle_t {
    texture.map_or(0, Texture::handle)
}

impl TemporalScaler {
    pub fn handle(&self) -> obj_handle_t {
        self.object.handle()
    }

    pub fn new(device: &Device, config: TemporalConfig) -> Result<Self> {
        let desc = TemporalDesc {
            images: config.images,
            depth_format: config.depth_format,
            motion_format: config.motion_format,
            reactive_format: config.reactive_format.map_or(0, |format| format.0),
            exposure_format: config.exposure_format.map_or(0, |format| format.0),
            output_resolution_motion: config.output_resolution_motion.into(),
            jittered_motion: config.jittered_motion.into(),
        };
        let object = if CREATE_TEMPORAL2.address().is_ok() {
            let desc = TemporalDesc2 {
                base: desc,
                dynamic_content: config.dynamic_content.into(),
                reserved: 0,
            };
            // SAFETY: desc matches vm_fx_temporal_desc2.
            unsafe { CREATE_TEMPORAL2.create(device, &desc) }?
        } else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!("victorymetal.dll has no VM_FX_CreateTemporal2: MetalFX temporal scalers accept dynamic content")
            });
            // SAFETY: desc matches vm_fx_temporal_desc.
            unsafe { CREATE_TEMPORAL.create(device, &desc) }?
        };
        Ok(Self { object, config })
    }

    pub fn encode(&mut self, cb: &CommandBuffer, frame: TemporalFrame<'_>) -> Result<()> {
        self.process(Some(cb), frame)
    }

    pub fn validate(&self, frame: TemporalFrame<'_>) -> Result<()> {
        self.process(None, frame)
    }

    fn process(&self, cb: Option<&CommandBuffer>, frame: TemporalFrame<'_>) -> Result<()> {
        let motion_size = if self.config.output_resolution_motion {
            self.config.images.output
        } else {
            self.config.images.input
        };
        if [frame.motion.width(), frame.motion.height()] != motion_size.map(u64::from)
            || frame.exposure.map(Texture::pixel_format) != self.config.exposure_format
        {
            return Err(ENCODE_TEMPORAL.error("motion dimensions or exposure format do not match"));
        }
        let frame = TemporalParams {
            color: frame.color.handle(),
            depth: frame.depth.handle(),
            motion: frame.motion.handle(),
            exposure: handle(frame.exposure),
            reactive: handle(frame.reactive),
            output: frame.output.handle(),
            geometry: frame.geometry.into(),
            pre_exposure: frame.pre_exposure,
            reserved: 0,
        };
        // SAFETY: frame matches vm_fx_temporal_frame and all objects are kept alive.
        unsafe { ENCODE_TEMPORAL.encode(&self.object, cb, &frame) }
    }
}

impl SpatialScaler {
    pub fn new(device: &Device, config: SpatialConfig) -> Result<Self> {
        // SAFETY: config matches vm_fx_spatial_desc.
        unsafe { CREATE_SPATIAL.create(device, &config) }.map(Self)
    }

    pub fn encode(
        &mut self,
        cb: &CommandBuffer,
        color: &Texture,
        output: &Texture,
        content: [u32; 2],
    ) -> Result<()> {
        self.process(Some(cb), color, output, content)
    }

    pub fn validate(&self, color: &Texture, output: &Texture, content: [u32; 2]) -> Result<()> {
        self.process(None, color, output, content)
    }

    fn process(
        &self,
        cb: Option<&CommandBuffer>,
        color: &Texture,
        output: &Texture,
        content: [u32; 2],
    ) -> Result<()> {
        let frame = SpatialParams {
            color: color.handle(),
            output: output.handle(),
            content,
        };
        // SAFETY: frame matches vm_fx_spatial_frame and the textures are kept alive.
        unsafe { ENCODE_SPATIAL.encode(&self.0, cb, &frame) }
    }
}

impl FrameInterpolator {
    pub fn new(
        device: &Device,
        config: InterpolatorConfig,
        scaler: Option<&TemporalScaler>,
    ) -> Result<Self> {
        let scaler = scaler.map(|scaler| scaler.object.clone());
        let desc = InterpolatorDesc {
            images: config.images,
            depth_format: config.depth_format,
            motion_format: config.motion_format,
            ui_format: config.ui_format.map_or(0, |format| format.0),
            reserved: 0,
            scaler: scaler.as_ref().map_or(0, Object::handle),
            // The Wine backend submits MTLCommandBuffer. The C ABI also accepts
            // a Metal 4 compiler for users of MTL4CommandBuffer.
            compiler: 0,
        };
        // SAFETY: desc matches vm_fx_interpolator_desc and scaler is live.
        let object = unsafe { CREATE_INTERPOLATOR.create(device, &desc) }?;
        Ok(Self {
            object,
            _scaler: scaler,
        })
    }

    pub fn encode(&mut self, cb: &CommandBuffer, frame: InterpolatorFrame<'_>) -> Result<()> {
        let frame = InterpolatorParams {
            color: frame.color.handle(),
            previous_color: frame.previous_color.handle(),
            depth: frame.depth.handle(),
            motion: frame.motion.handle(),
            ui: handle(frame.ui),
            output: frame.output.handle(),
            geometry: frame.geometry.into(),
            delta_seconds: frame.delta_seconds,
            near_plane: frame.near_plane,
            far_plane: frame.far_plane,
            vertical_fov_degrees: frame.vertical_fov_degrees,
            aspect_ratio: frame.aspect_ratio,
            ui_composited: frame.ui_composited.into(),
        };
        // SAFETY: frame matches vm_fx_interpolator_frame and all objects are kept alive.
        unsafe { ENCODE_INTERPOLATOR.encode(&self.object, Some(cb), &frame) }
    }
}
