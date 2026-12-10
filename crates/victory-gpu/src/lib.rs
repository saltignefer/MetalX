//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

pub use backend::metal_detile_parallel;
pub use backend::metal_e5_parallel_bench;
pub use backend::metal_hazard_wave_v3_bench;
pub use backend::metal_parallel_sync_heap;
pub use backend::metal_plan_pso_depth_fast;
pub use backend::metal_slotranges_resolve_fast;
pub use backend::metal_submit_bench;
pub use backend::metal_submit_replay;
pub use backend::metal_submit_trace;
pub use backend::metal_submit_trace_series;

pub mod ab;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
pub(crate) mod backend;
pub mod clock_diet;
#[cfg(windows)]
mod bink_trace;
#[cfg(windows)]
pub use bink_trace::wrap_import as wrap_bink_trace_import;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
pub mod descriptor;
pub mod device;
#[cfg(any(windows, test))]
mod dispatch_dims;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
pub mod ffx;
pub mod frame;
pub mod free_run;
mod held_sync;
#[cfg_attr(not(windows), allow(dead_code))]
mod fx;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(any(windows, test))]
mod primitive;
pub mod query;
pub mod queue;
pub mod resource;
pub mod root;
pub mod rt;
#[cfg(any(windows, test))]
pub(crate) mod rt_as_view_addr;
#[cfg(any(windows, test))]
pub(crate) mod rt_gpu_probe;
#[cfg(any(windows, test))]
pub(crate) mod rt_gpu_sanitize;
#[cfg(any(windows, test))]
pub(crate) mod rt_ray_flags;
#[cfg(any(windows, test))]
pub(crate) mod rt_use_heaps;
pub mod rt_xbox_decode;
pub mod thread_precedence;
pub mod up_census;
// mod rt_contract_tests; // M4
#[cfg(any(windows, test))]
mod sampler;
#[cfg_attr(not(windows), allow(dead_code))]
mod rectangle_cache;
// On every host: offline DXIL warming (`pipeline::dxil_warm`) writes the runtime's entries.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
#[path = "shader_cache.rs"]
mod legacy_shader_cache;
#[cfg(test)]
mod shader_cache_switch_tests;
#[cfg_attr(not(windows), allow(dead_code))]
mod paired_shader_cache;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod shader_cache {
    pub(crate) use crate::legacy_shader_cache::{PixelVariant, untranslated_key};
    #[cfg(windows)]
    pub(crate) use crate::legacy_shader_cache::{counts, host_shader, host_shader_container, thread_hits};
    #[cfg(windows)]
    pub(crate) use crate::paired_shader_cache::{mesh_pair, mesh_without_pixel, triangle_attribute_shaders};

    #[cfg(windows)]
    pub fn use_shader_cache(dir: std::path::PathBuf) {
        crate::pipeline::rectangle_pixel::configure(dir.clone());
        crate::paired_shader_cache::configure(dir.clone());
        crate::legacy_shader_cache::use_shader_cache(dir);
    }
}
#[cfg(windows)]
mod memory;
#[cfg(any(windows, test))]
mod map_shards;
#[cfg(any(windows, test))]
mod msc_bounds;
mod remap_epoch;
#[cfg(windows)]
mod shadow;
pub mod signature;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod watch;
pub mod zero_census;

#[cfg(windows)]
pub use host::on_failure;

#[cfg(windows)]
pub use backend::metal::{MetalWarmer, configure_cache as configure_metal_cache, warm_metal};

/// Persist pending Metal pipeline captures before a normal title shutdown.
#[cfg(windows)]
pub fn flush_metal_archive() {
    backend::metal::flush_archive_for_shutdown();
}

/// Stops new Metal submissions, waits briefly for in-flight GPU work, and
/// saves the pipeline archive before the process exits.
#[cfg(windows)]
pub fn request_graceful_shutdown() {
    backend::metal_shutdown::request();
}

/// Counts successful Metal presents with an upscale or a 3D draw workload.
/// Returns zero without the Metal renderer.
pub fn metal_3d_frames() -> u64 {
    #[cfg(windows)]
    {
        backend::metal_render::three_d_frame_count()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[cfg(any(windows, test))]
#[derive(Default)]
struct PresentWork {
    draws: u64,
    meshes: u64,
    upscales: u64,
    // Lighter scene frames still need a present after the first qualifying frame.
    scene_started: bool,
}

#[cfg(any(windows, test))]
impl PresentWork {
    fn record(&mut self, draws: u64, meshes: u64, upscales: u64) -> bool {
        const MIN_3D_WORK: (u64, u64) = (500, 100);
        let (min_draws, min_meshes) = MIN_3D_WORK;
        let is_3d = upscales > self.upscales
            || draws.saturating_sub(self.draws) >= min_draws
            || meshes.saturating_sub(self.meshes) >= min_meshes;
        *self = Self { draws, meshes, upscales, scene_started: self.scene_started || is_3d };
        is_3d
    }

    fn skip_boot_present(&self, frame: u64, stride: u64, has_frame_input: bool) -> bool {
        !self.scene_started && !has_frame_input && frame != 1 && !frame.is_multiple_of(stride)
    }
}

#[cfg(test)]
#[test]
fn present_work_qualifies_3d_using_only_current_frame_work() {
    let mut work = PresentWork::default();
    assert!(!work.record(499, 99, 0));
    assert!(!work.record(998, 198, 0)); // Cumulative work still belongs to separate frames.
    assert!(work.record(999, 198, 1)); // MetalFX only.
    assert!(work.record(1499, 198, 1)); // Native draws.
    assert!(work.record(1499, 298, 1)); // Native mesh draws.
    assert!(!work.record(1500, 299, 1)); // No carryover from the previous frame.
}

#[cfg(test)]
#[test]
fn present_work_disables_boot_stride_on_first_3d_frame() {
    let mut work = PresentWork::default();
    assert!(!work.record(10, 0, 0));
    assert!(!work.skip_boot_present(1, 8, false));
    assert!(work.skip_boot_present(5159, 8, false));
    assert!(!work.skip_boot_present(5159, 8, true));
    assert!(!work.skip_boot_present(5160, 8, false));
    assert!(!work.skip_boot_present(5161, 1, false));

    assert!(work.record(510, 0, 0));
    assert!(!work.skip_boot_present(5162, 8, false));
    assert!(!work.record(511, 0, 0));
    assert!(!work.skip_boot_present(5163, 8, false));
    assert!(work.record(511, 100, 0));
    assert!(!work.skip_boot_present(5164, 8, false));
    assert!(!work.record(512, 100, 0));
    assert!(!work.skip_boot_present(5165, 8, false));
}

/// Positions the initial title window when the native Metal run specifies a
/// secondary display. The presenter uses the same display when it attaches.
#[cfg(windows)]
pub fn metal_title_window(width: i32, height: i32) -> Option<(i32, i32, i32, i32)> {
    if !backend::metal::mode().renders() || std::env::var_os("VICTORY_WINDOW_MONITOR").is_none() {
        return None;
    }
    backend::metal_render::secondary_window_bounds(width, height)
}

/// Configures the title's top-level window from its own message thread.
#[cfg(windows)]
pub fn configure_metal_title_window(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;

    if !backend::metal::mode().renders()
        || (std::env::var_os("VICTORY_WINDOW_TITLE").is_none()
            && std::env::var_os("VICTORY_WINDOW_SIZE").is_none())
    {
        return;
    }
    let hwnd = HWND(hwnd);
    let mut client = RECT::default();
    // SAFETY: called on the owner thread immediately after window creation.
    if unsafe { GetClientRect(hwnd, &mut client) }.is_ok() {
        let (w, h) = backend::metal_window::drawable_size(client.right as u32, client.bottom as u32);
        backend::metal_window::initialize_title_window(hwnd, w, h);
    }
}

/// Set by the runtime: notes our own writes into title memory (address,
/// bytes, kind: 1 a bottom-of-pipe write) for its crash reports
/// (`victory_loader::writelog`).
pub static WRITE_NOTE: std::sync::OnceLock<fn(usize, usize, u8)> = std::sync::OnceLock::new();

pub(crate) fn note_write(at: usize, len: usize, kind: u8) {
    if let Some(note) = WRITE_NOTE.get() {
        note(at, len, kind);
    }
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use backend::title_memory::{title_memory_alias_release, title_memory_alias_view, title_memory_decommit_with, title_memory_release, title_memory_release_with, title_memory_reservation, title_memory_resolve};
#[cfg(windows)]
pub use victory_metal::chunks::TitleRange as TitleMemoryRange;
#[cfg(windows)]
pub use victory_metal::host_remap;
#[cfg(windows)]
pub use backend::metal_pool;
#[cfg(windows)]
pub use backend::metal_mem_census::{note_alias_pool as mem_census_alias_pool, register_xmem_reader as mem_census_xmem_reader};
#[cfg(windows)]
pub use backend::metal_direct_census::{ReservedCall, note_reserved_call};
#[cfg(windows)]
pub use backend::metal_direct_pin::title_memory_direct_change;
#[cfg(windows)]
pub use victory_metal::thread_qos;
#[cfg(windows)]
pub use watch::{
    Remapping, fault_tracking, note_memory_changed, note_memory_changed_range, title_memory_reading,
    title_memory_reading_range, title_memory_remapped, title_memory_remapping, title_memory_remapping_batch,
    title_memory_remapping_batch_range, title_memory_remapping_range, title_memory_remapping_within,
    writing as kernel_will_write,
};

/// A whole file, read without asking for its size or other metadata.
/// `std::fs::read` and `read_to_end` call `File::metadata()`, which Wine
/// answers with `NtQueryVolumeInformationFile`: an ioctl to its mount
/// manager whose completion runs as a system APC inside Wine's virtual
/// memory lock. Under Rosetta a thread was paused there by SIGUSR1 with the
/// lock held, and every other thread then waited on it for good: the game
/// froze right after a pipeline worker looked up a cached shader. From
/// VIctory for macOS (pragyaangaur/VIctory-macOS #72, GPL-3.0).
pub fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Makes a folder without asking for an existing one's metadata (which
/// `create_dir_all` does, see [`read_file`]). VIctory for macOS #75.
pub fn make_dir(dir: &std::path::Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir_all(dir),
        made => made,
    }
}

#[cfg(test)]
mod read_file_tests {
    #[test]
    fn whole_files_come_back_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        for len in [0usize, 1, 65_535, 65_536, 65_537, 300_000] {
            let path = dir.path().join(format!("f{len}"));
            let data: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            assert_eq!(super::read_file(&path).unwrap(), data, "{len} bytes");
        }
        assert!(super::read_file(&dir.path().join("missing")).is_err());
        // A small file's buffer is its size, not a read chunk's: cache
        // entries (DXIL) keep it for the run.
        let small = dir.path().join("small");
        std::fs::write(&small, vec![7u8; 4096]).unwrap();
        let bytes = super::read_file(&small).unwrap();
        assert_eq!(bytes.len(), 4096);
        assert!(bytes.capacity() <= 8192, "capacity {}", bytes.capacity());
        let sub = dir.path().join("a").join("b");
        super::make_dir(&sub).unwrap();
        super::make_dir(&sub).unwrap();
        assert!(sub.is_dir());
    }
}

#[cfg(all(test, not(windows)))]
#[path = "backend/metal_render/triangle_attribute_tests.rs"]
mod triangle_attribute_tests;
