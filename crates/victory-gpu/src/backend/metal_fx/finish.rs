//! Passes around the MetalFX temporal scaler for what the scaler does not do
//! itself: a title exposure in another format than the 1x1 R16Float MetalFX
//! reads, and, when asked, a scale into a private RGBA16Float result that a
//! finishing pass sharpens and writes into the title's output (RGB9E5 packed
//! by hand, through a 32-bit integer view).
//!
//! The finishing pass runs for the title's own sharpening request or for
//! `VICTORY_METALFX_SHARPEN=<0..1>` (contrast-adaptive, on tone-mapped
//! color), and for `VICTORY_METALFX_OUTPUT=rgba16` without sharpening.

use std::sync::{Arc, OnceLock};

use victory_metal::sys::{self, WMTPixelFormat as Pixel, WMTResourceOptions, WMTTextureUsage};
use victory_metal::texture::{Texture, TextureDescriptor};
use victory_metal::{CommandBuffer, Compute, ComputePipeline, Device, Error, Object, Pool, Result};

use super::super::metal_texture::MetalTexture;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Finish {
    uint2 size;
    float sharpness;
    uint pad;
};

// By the bits: fast math may fold isfinite. NaN and infinities read as 0.
static float3 finite_or_zero(float3 c) {
    bool3 special = (as_type<uint3>(c) & 0x7f800000u) == 0x7f800000u;
    return select(c, float3(0.0), special);
}

static float luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// c / (1 + luma): HDR highlights do not dominate the sharpening weights.
static float3 tonemap(float3 c) {
    c = max(finite_or_zero(c), 0.0);
    return c / (1.0 + luma(c));
}

static float3 untonemap(float3 c) {
    return c / max(1.0 - luma(c), 1e-4);
}

// Contrast-adaptive sharpening over the 4 neighbours, clamped to their range.
static float3 finished(texture2d<float, access::read> scene, uint2 at, constant Finish &f) {
    float3 c = finite_or_zero(scene.read(at).rgb);
    if (!(f.sharpness > 0.0)) {
        return c;
    }
    uint2 last = f.size - 1;
    float3 m = tonemap(c);
    float3 n = tonemap(scene.read(uint2(at.x, at.y > 0 ? at.y - 1 : 0)).rgb);
    float3 s = tonemap(scene.read(uint2(at.x, min(at.y + 1, last.y))).rgb);
    float3 w = tonemap(scene.read(uint2(at.x > 0 ? at.x - 1 : 0, at.y)).rgb);
    float3 e = tonemap(scene.read(uint2(min(at.x + 1, last.x), at.y)).rgb);
    float3 lo = min(m, min(min(n, s), min(w, e)));
    float3 hi = max(m, max(max(n, s), max(w, e)));
    float3 amplitude = sqrt(saturate(min(lo, 1.0 - hi) / max(hi, 1e-5)));
    float3 weight = amplitude * (-0.125 * saturate(f.sharpness));
    float3 sharp = clamp((m + (n + s + w + e) * weight) / (1.0 + 4.0 * weight), lo, hi);
    return max(untonemap(sharp), 0.0);
}

static uint pack_rgb9e5(float3 color) {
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

kernel void finish_float(texture2d<float, access::read> scene [[texture(0)]],
                         texture2d<float, access::write> output [[texture(1)]],
                         constant Finish &f [[buffer(0)]],
                         uint2 at [[thread_position_in_grid]]) {
    if (any(at >= f.size)) {
        return;
    }
    output.write(float4(finished(scene, at, f), scene.read(at).a), at);
}

kernel void finish_rgb9e5(texture2d<float, access::read> scene [[texture(0)]],
                          texture2d<uint, access::write> output [[texture(1)]],
                          constant Finish &f [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    if (any(at >= f.size)) {
        return;
    }
    output.write(uint4(pack_rgb9e5(finished(scene, at, f))), at);
}

// MetalFX multiplies by a 1x1 R16Float exposure; a missing or invalid one is 1.
kernel void exposure_r16(texture2d<float, access::read> exposure [[texture(0)]],
                         texture2d<half, access::write> output [[texture(1)]]) {
    float e = exposure.read(uint2(0)).r;
    bool valid = (as_type<uint>(e) & 0x7f800000u) != 0x7f800000u && e > 0.0;
    output.write(half4(half(valid ? clamp(e, 1e-4, 65504.0) : 1.0)), uint2(0));
}
"#;

struct Pipelines {
    float: ComputePipeline,
    packed: ComputePipeline,
    exposure: ComputePipeline,
}

/// How the scaler's result reaches the title's output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Plan {
    pub sharpness: f32,
    /// The output is RGB9E5: written through its 32-bit integer view.
    packed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    sharpness: Option<f32>,
    through_rgba16: bool,
}

fn settings() -> Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let settings = Settings {
            sharpness: std::env::var("VICTORY_METALFX_SHARPEN")
                .ok()
                .and_then(|value| value.trim().parse::<f32>().ok())
                .filter(|value| value.is_finite())
                .map(|value| value.clamp(0.0, 1.0)),
            through_rgba16: std::env::var("VICTORY_METALFX_OUTPUT").is_ok_and(|v| v.trim() == "rgba16"),
        };
        tracing::info!(?settings, "MetalFX finishing pass settings");
        settings
    })
}

/// The sharpness to apply: the switch, else the title's request.
fn sharpness(settings: Settings, title: Option<f32>) -> f32 {
    settings
        .sharpness
        .or(title.filter(|value| value.is_finite()).map(|value| value.clamp(0.0, 1.0)))
        .unwrap_or(0.0)
}

#[derive(Default)]
pub(super) struct Finish {
    pipelines: Option<Result<Arc<Pipelines>>>,
    scene: Option<Texture>,
    exposure: Option<Texture>,
    /// The title output it was made for and its 32-bit integer view.
    packed_view: Option<(sys::obj_handle_t, Object)>,
}

impl Finish {
    fn pipelines(&mut self, device: &Device) -> Result<Arc<Pipelines>> {
        self.pipelines
            .get_or_insert_with(|| {
                let library = device.library_msl(SOURCE)?;
                let pipeline = |name| device.compute_pipeline_from_library(&library, name);
                let pipelines = Pipelines {
                    float: pipeline("finish_float")?,
                    packed: pipeline("finish_rgb9e5")?,
                    exposure: pipeline("exposure_r16")?,
                };
                Ok(Arc::new(pipelines))
            })
            .clone()
            .inspect_err(|error| {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(%error, "MetalFX finishing kernels unavailable"));
            })
    }

    /// Whether this dispatch's scale goes through the finishing pass.
    pub(super) fn plan(
        &mut self,
        device: &Device,
        title_sharpness: Option<f32>,
        output: &MetalTexture,
    ) -> Option<Plan> {
        let settings = settings();
        let sharpness = sharpness(settings, title_sharpness);
        if !(sharpness > 0.0 || settings.through_rgba16) {
            return None;
        }
        let packed = match output.texture.pixel_format() {
            Pixel::WMTPixelFormatRGB9E5Float => true,
            Pixel::WMTPixelFormatRGBA16Float | Pixel::WMTPixelFormatRGBA32Float => false,
            format => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(format = format.0, "MetalFX finishing pass skipped: output format"));
                return None;
            }
        };
        if packed && !output.view_allowed(Pixel::WMTPixelFormatR32Uint, "MetalFX finishing pass") {
            return None;
        }
        self.pipelines(device).ok()?;
        Some(Plan { sharpness, packed })
    }

    /// The private RGBA16Float result of the scaler, the output's size.
    pub(super) fn scene(&mut self, device: &Device, size: [u32; 2]) -> Result<Texture> {
        if let Some(scene) = &self.scene
            && [scene.width(), scene.height()] == size.map(u64::from)
        {
            return Ok(scene.clone());
        }
        let scene = private_texture(device, Pixel::WMTPixelFormatRGBA16Float, size, WMTTextureUsage(1 | 2 | 4))?;
        self.scene = Some(scene.clone());
        Ok(scene)
    }

    /// The 1x1 R16Float the title's exposure is converted into.
    pub(super) fn exposure(&mut self, device: &Device) -> Result<Texture> {
        if self.exposure.is_none() {
            self.exposure = Some(private_texture(device, Pixel::WMTPixelFormatR16Float, [1, 1], WMTTextureUsage(1 | 2))?);
        }
        Ok(self.exposure.clone().unwrap())
    }

    pub(super) fn encode_exposure(
        &mut self,
        device: &Device,
        cb: &CommandBuffer,
        source: &Texture,
        target: &Texture,
    ) -> Result<()> {
        let pipelines = self.pipelines(device)?;
        let (source, target) = (source.clone().into_object(), target.clone().into_object());
        cb.compute_labeled(
            &[
                Compute::Pipeline { pipeline: &pipelines.exposure, threads_per_group: [1; 3] },
                Compute::Texture { texture: &source, index: 0 },
                Compute::Texture { texture: &target, index: 1 },
                Compute::Dispatch { groups: [1; 3] },
            ],
            Some("MetalFX exposure"),
        )
    }

    pub(super) fn encode(
        &mut self,
        device: &Device,
        cb: &CommandBuffer,
        plan: Plan,
        scene: &Texture,
        output: &Texture,
    ) -> Result<()> {
        let pipelines = self.pipelines(device)?;
        let target = if plan.packed {
            self.packed_view(output)?
        } else {
            output.clone().into_object()
        };
        let size = [scene.width(), scene.height()].map(|v| v as u32);
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&size[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&size[1].to_le_bytes());
        bytes[8..12].copy_from_slice(&plan.sharpness.to_le_bytes());
        let scene = scene.clone().into_object();
        let pipeline = if plan.packed { &pipelines.packed } else { &pipelines.float };
        cb.compute_labeled(
            &[
                Compute::Pipeline { pipeline, threads_per_group: [8, 8, 1] },
                Compute::Texture { texture: &scene, index: 0 },
                Compute::Texture { texture: &target, index: 1 },
                Compute::Bytes { bytes: &bytes, index: 0 },
                Compute::Dispatch { groups: [size[0].div_ceil(8).into(), size[1].div_ceil(8).into(), 1] },
            ],
            Some("MetalFX finish"),
        )
    }

    fn packed_view(&mut self, output: &Texture) -> Result<Object> {
        let handle = output.handle();
        if let Some((parent, view)) = &self.packed_view
            && *parent == handle
        {
            return Ok(view.clone());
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
        // SAFETY: a live 2D texture with PixelFormatView; level 0 and slice 0 exist.
        let view = Object::adopt(unsafe {
            sys::MTLTexture_newTextureView(
                handle,
                Pixel::WMTPixelFormatR32Uint,
                sys::WMTTextureType::WMTTextureType2D,
                0,
                1,
                0,
                1,
                identity,
                &mut id,
            )
        })
        .ok_or_else(|| Error("MetalFX output has no 32-bit integer view".into()))?;
        self.packed_view = Some((handle, view.clone()));
        Ok(view)
    }
}

fn private_texture(device: &Device, pixel_format: Pixel, [width, height]: [u32; 2], usage: WMTTextureUsage) -> Result<Texture> {
    device.new_texture(&TextureDescriptor {
        pixel_format,
        width,
        height,
        usage,
        options: WMTResourceOptions(0x20), // private storage
        ..TextureDescriptor::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metalfx_sharpness_prefers_the_switch_then_the_title() {
        let off = Settings { sharpness: None, through_rgba16: false };
        assert_eq!(sharpness(off, None), 0.0);
        assert_eq!(sharpness(off, Some(0.4)), 0.4);
        assert_eq!(sharpness(off, Some(f32::NAN)), 0.0);
        assert_eq!(sharpness(off, Some(3.0)), 1.0);
        let on = Settings { sharpness: Some(0.25), ..off };
        assert_eq!(sharpness(on, None), 0.25);
        assert_eq!(sharpness(on, Some(0.8)), 0.25);
        let zero = Settings { sharpness: Some(0.0), ..off };
        assert_eq!(sharpness(zero, Some(0.8)), 0.0);
    }

    #[test]
    fn metalfx_finishing_kernels_pack_rgb9e5_and_convert_exposure() {
        if !sys::available() {
            return;
        }
        let _pool = Pool::new();
        let device = Device::first().unwrap();
        let queue = device.new_queue(1).unwrap();
        let shared = |format, usage| device.new_texture(&TextureDescriptor {
            pixel_format: format,
            width: 2,
            height: 1,
            usage: WMTTextureUsage(usage),
            options: WMTResourceOptions(0),
            ..TextureDescriptor::default()
        }).unwrap();
        let origin = sys::WMTOrigin { x: 0, y: 0, z: 0 };
        let region = |width| sys::WMTSize { width, height: 1, depth: 1 };
        // two pixels: (1, 0.5, 0.25) and NaN red, as RGBA16Float
        let scene = shared(Pixel::WMTPixelFormatRGBA16Float, 1);
        let texels: [u16; 8] = [0x3c00, 0x3800, 0x3400, 0x3c00, 0x7e00, 0, 0, 0x3c00];
        // SAFETY: a shared 2x1 texture of 8-byte texels.
        unsafe {
            sys::MTLTexture_replaceRegion(scene.handle(), origin, region(2), 0, 0, sys::WMTMemoryPointer { ptr: texels.as_ptr().cast_mut().cast() }, 16, 16);
        }
        let output = shared(Pixel::WMTPixelFormatR32Uint, 2);
        let exposure_in = shared(Pixel::WMTPixelFormatR32Float, 1);
        let exposure_value = 2.5f32;
        // SAFETY: a shared texture of 4-byte texels.
        unsafe {
            sys::MTLTexture_replaceRegion(exposure_in.handle(), origin, region(1), 0, 0, sys::WMTMemoryPointer { ptr: (&raw const exposure_value).cast_mut().cast() }, 8, 8);
        }
        let exposure_out = shared(Pixel::WMTPixelFormatR16Float, 2);
        let mut finish = Finish::default();
        let cb = queue.command_buffer().unwrap();
        finish.encode_exposure(&device, &cb, &exposure_in, &exposure_out).unwrap();
        let pipelines = finish.pipelines(&device).unwrap();
        let (scene_object, output_object) = (scene.clone().into_object(), output.clone().into_object());
        let bytes = [2u32.to_le_bytes(), 1u32.to_le_bytes(), 0f32.to_le_bytes(), [0; 4]].concat();
        cb.compute(&[
            Compute::Pipeline { pipeline: &pipelines.packed, threads_per_group: [8, 8, 1] },
            Compute::Texture { texture: &scene_object, index: 0 },
            Compute::Texture { texture: &output_object, index: 1 },
            Compute::Bytes { bytes: &bytes, index: 0 },
            Compute::Dispatch { groups: [1; 3] },
        ]).unwrap();
        cb.commit();
        cb.wait().unwrap();
        let mut packed = [0u32; 2];
        let mut half = 0u16;
        // SAFETY: the submission completed; shared textures of the sizes read.
        unsafe {
            sys::MTLTexture_getBytes(output.handle(), origin, region(2), 0, 0, sys::WMTMemoryPointer { ptr: packed.as_mut_ptr().cast() }, 8, 8);
            sys::MTLTexture_getBytes(exposure_out.handle(), origin, region(1), 0, 0, sys::WMTMemoryPointer { ptr: (&raw mut half).cast() }, 4, 4);
        }
        // 1.0 = 256 * 2^(16 - 24) with exponent field 16.
        assert_eq!(packed[0], (16 << 27) | (64 << 18) | (128 << 9) | 256);
        assert_eq!(packed[1], 0, "NaN finishes as black");
        assert_eq!(half, 0x4100, "exposure 2.5 as a half");
    }
}
