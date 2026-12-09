//! FidelityFX work handed from the title's HLE thread to the GPU backend.
//! Resource and command-list IDs are opaque title pointers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resource {
    pub id: usize,
    pub description: [u32; 8],
    pub state: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpscaleContext {
    /// Unique for a successful create/destroy lifetime, even if FFX reuses a pointer.
    pub id: u64,
    pub reversed_depth: bool,
    pub output_resolution_motion: bool,
    pub jittered_motion: bool,
    pub hdr: bool,
    pub perceptual_color: bool,
    pub auto_exposure: bool,
    /// The title may render less than the color texture
    /// (`FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION`).
    pub dynamic_resolution: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UpscaleDispatch {
    pub context: Option<UpscaleContext>,
    pub command_list: usize,
    pub color: Resource,
    pub depth: Resource,
    pub motion: Resource,
    pub exposure: Resource,
    pub reactive: Resource,
    pub composition: Resource,
    pub output: Resource,
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub render_size: [u32; 2],
    pub upscale_size: [u32; 2],
    pub reset: bool,
    pub pre_exposure: f32,
    pub frame_time_ms: f32,
    pub camera_near: f32,
    pub camera_far: f32,
    pub vertical_fov_radians: f32,
    pub view_space_to_meters: f32,
    pub sharpening: Option<f32>,
    pub flags: u32,
}

pub type UpscaleCallback = fn(&UpscaleDispatch) -> bool;

static UPSCALER: OnceLock<UpscaleCallback> = OnceLock::new();

/// Installs the GPU backend's handler before title entry. The handler must
/// return true only if it recorded replacement work on the given list.
pub fn register_upscaler(callback: UpscaleCallback) -> Result<(), UpscaleCallback> {
    UPSCALER.set(callback)
}

/// Connects the native renderer before the title can call into FidelityFX.
#[cfg(windows)]
pub fn register_native_upscaler() {
    let _ = register_upscaler(crate::backend::metal_render::record_upscale);
}

pub fn dispatch_upscale(dispatch: &UpscaleDispatch) -> bool {
    UPSCALER.get().is_some_and(|callback| callback(dispatch))
}

/// The last upscale the backend encoded: the title's render size, the color
/// texture's size, the output's and the method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpscaleSeen {
    pub render_size: [u32; 2],
    pub color_size: [u32; 2],
    pub output_size: [u32; 2],
    pub method: &'static str,
}

static LAST_UPSCALE: Mutex<Option<UpscaleSeen>> = Mutex::new(None);
static SCENE_SAID: AtomicBool = AtomicBool::new(false);

/// Keeps the upscale just encoded for [`scene_line_once`].
pub fn note_upscale(seen: UpscaleSeen) {
    *LAST_UPSCALE.lock().unwrap_or_else(|e| e.into_inner()) = Some(seen);
}

/// The first 3D frame's line (once per process): profile, scene and output
/// size, the upscaler that ran. `present` is the presented plane's size.
pub fn scene_line_once(present: [u32; 2]) -> Option<String> {
    if SCENE_SAID.swap(true, Ordering::Relaxed) {
        return None;
    }
    let last = *LAST_UPSCALE.lock().unwrap_or_else(|e| e.into_inner());
    Some(scene_line(crate::console::current(), crate::console::scene_scale(), last, present))
}

fn size(s: [u32; 2]) -> String {
    format!("{}x{}", s[0], s[1])
}

/// [`scene_line_once`]'s text. With an upscale seen, its sizes are measured
/// (the title's FidelityFX descriptor and the Metal textures). Without one,
/// the title upscaled by itself: the scene size is the presented size times
/// the scale, inferred.
pub fn scene_line(
    console: crate::console::Console,
    scale: crate::console::SceneScale,
    last: Option<UpscaleSeen>,
    present: [u32; 2],
) -> String {
    let head = format!("profile={} scene_scale={}", console.name(), scale.note);
    match last {
        Some(seen) => format!(
            "{head} scene={} (FidelityFX render size; color texture {}) output={} present={} upscaler=MetalFX {} (title's FidelityFX call)",
            size(seen.render_size),
            size(seen.color_size),
            size(seen.output_size),
            size(present),
            seen.method,
        ),
        None => {
            let scene = present.map(|v| (v as f32 * scale.value) as u32);
            format!(
                "{head} scene~{} (inferred: present x scale) output={} present={} upscaler=title's own temporal pass (no FidelityFX call)",
                size(scene),
                size(present),
                size(present),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console::{Console, SceneScale};

    #[test]
    fn scene_line_names_the_upscaler_and_sizes() {
        let stock = SceneScale { note: "unset", value: 2.0 / 3.0 };
        let seen = UpscaleSeen {
            render_size: [960, 540],
            color_size: [1280, 720],
            output_size: [1920, 1080],
            method: "temporal",
        };
        assert_eq!(
            scene_line(Console::SeriesS, SceneScale { note: "0.5 (patched)", value: 0.5 }, Some(seen), [1920, 1080]),
            "profile=Xbox Series S scene_scale=0.5 (patched) scene=960x540 (FidelityFX render size; color texture 1280x720) output=1920x1080 present=1920x1080 upscaler=MetalFX temporal (title's FidelityFX call)"
        );
        assert_eq!(
            scene_line(Console::SeriesX, stock, None, [3840, 2160]),
            "profile=Xbox Series X scene_scale=unset scene~2560x1440 (inferred: present x scale) output=3840x2160 present=3840x2160 upscaler=title's own temporal pass (no FidelityFX call)"
        );
    }
}
