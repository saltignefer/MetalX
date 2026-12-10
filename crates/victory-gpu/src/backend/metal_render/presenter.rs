//! The native presenter: `CAMetalLayer` composition of the title's
//! `PresentX` planes, frame generation at present, snapshots, and the
//! Win32 window it presents into. Split from `metal_render` to hold it
//! under the asset-policy size cap.

use super::*;
use super::super::metal_snap_plan::{Snap, SnapPlan};

impl MetalBackend {
    /// Presents one or more title `PresentX` planes (e.g., Plane 0 = game scene,
    /// Plane 1 = 4K UI overlay) composited directly onto our native `CAMetalLayer`.
    pub(crate) fn present_planes(&self, planes: &[(usize, This)], frame: u64) -> bool {
        if super::super::metal_shutdown::requested() {
            return false;
        }
        if crate::free_run::null_sink() {
            return null_present(frame);
        }
        if frame.is_multiple_of(120) {
            self.request_archive_save();
        }
        if frame_profile::enabled() {
            let mode = super::super::metal_depth_sync::dirty_plan().name();
            tracing::info!("{}", super::super::metal_depth_sync::plan_counts::take_line(frame, mode));
            tracing::info!("{}", super::super::metal_depth_sync::sync_opt::take_line(frame));
        }
        if let Some(line) = part_cache::take_line(frame) {
            tracing::info!("{line}");
        }
        if let Some(line) = super::super::metal_depth_access::lean_merge_line(frame) {
            tracing::info!("{line}");
        }
        if let Some(line) = super::super::metal_depth_access::pass_vec_line(frame) {
            tracing::info!("{line}");
        }
        if let Some(line) = super::super::metal_depth_access::cheap_join_line(frame) {
            tracing::info!("{line}");
        }
        if let Some(line) = super::super::metal_depth_access::join_fast::line(frame) {
            tracing::info!("{line}");
        }
        {
            use super::super::metal_depth_sync::{DepthSparse, depth_sparse, depth_sparse_env, dirty_textures, sparse_counts};
            if dirty_textures::tracking() && (frame_profile::enabled() || depth_sparse_env() == DepthSparse::Compare) {
                tracing::info!("{}", sparse_counts::take_line(frame, depth_sparse().name()));
            }
            use super::super::metal_depth_sync::{NativeFlag, native_flag, native_flag_counts};
            if native_flag() != NativeFlag::Off && frame_profile::enabled() {
                tracing::info!("{}", native_flag_counts::take_line(frame, native_flag().name()));
            }
        }
        if let Some(line) = encode_phases::take_line(frame) {
            tracing::info!("{line}");
        }
        if frame_profile::enabled() {
            tracing::info!("{}", super::super::metal_guest_args::take_null_line(frame));
        }
        if let Some(line) = super::super::metal_invalid_writes::take_line(frame) {
            tracing::warn!("{line}");
        }
        {
            let _stage = frame_profile::scope(FrameStage::PresentGpuProfile);
            gpu_profile::frame(frame);
        }
        // VICTORY_METAL_DUAL_NAME_PROBE: the pin and a chunk wrapper read the same bytes.
        self.dual_name_probe(three_d_frame_count());
        let mut state = {
            let _stage = frame_profile::scope(FrameStage::NativeLockWait);
            NATIVE.take()
        };
        let native = &mut *state;
        // The present follows all native work: no buffer stays open behind it.
        let forced = forced_by(ForcedBy::Present);
        native.flush_open(self);
        drop(forced);
        if super::super::metal_depth_sync::force_exits() {
            native.depth.force_exits();
        }
        native.sky_probe.collect(frame);
        if let Some(selection) = pass_trace() && frame <= LAST_TRACE_FRAME.load(Ordering::Relaxed) {
            native.trace.get_or_insert_with(|| FrameTrace::new(selection.clone())).present(frame, planes);
        }
        let three_d_before = three_d_frame_count();
        let result = self.encode_present_planes(native, planes, frame);
        let three_d_after = three_d_frame_count();
        if super::super::metal_submit_trace::active() {
            let completed_3d = (result && three_d_after != three_d_before).then_some(three_d_after);
            super::super::metal_submit_trace::on_present_end(frame, completed_3d);
        }
        dispatch_census::finish_frame(frame, three_d_after != three_d_before);
        super::super::metal_deps_census::on_present_end(frame, three_d_after != three_d_before, three_d_after);
        // After the present's own `present_read` syncs, so they count in this frame.
        if frame_profile::enabled() && let Some(line) = super::super::metal_depth_elide::take_line(frame) {
            tracing::info!("{line}");
        }
        if frame_profile::enabled() && let Some(line) = super::super::metal_depth_blit_diet::take_line(frame) {
            tracing::info!("{line}");
        }
        if frame_profile::enabled() && let Some(line) = super::super::metal_cb_coalesce::take_line(frame) {
            tracing::info!("{line}");
        }
        if frame_profile::enabled() && let Some(line) = super::super::metal_cb_coalesce_v3::take_line(frame) {
            tracing::info!("{line}");
        }
        if frame_profile::enabled() && let Some(line) = super::super::metal_cb_overlap::take_bubble_cut_line(frame) {
            tracing::info!("{line}");
        }
        let async_mode = async_queue::mode();
        if async_mode == async_queue::AsyncQueueMode::Shadow {
            let line = super::super::metal_cb_overlap::finish_live_frame(
                frame,
                async_mode.name(),
                super::super::metal_cb_overlap::bubble_cut_active(),
            );
            tracing::info!("{line}");
        }
        if super::super::metal_splash_gate::holding() {
            // VICTORY_METAL_COMPILE_SPLASH_GATE: the splash shows while
            // compilation drains, with the native state free meanwhile.
            drop(state);
            super::super::metal_splash_gate::hold(self);
            state = NATIVE.take();
        }
        let native = &mut *state;
        if super::super::metal_shutdown::device_lost() { return false; }
        let start = profile_clock();
        native.next_frame(latest_submission());
        if start.is_some() {
            tracing::info!(frame, throttle_us = elapsed_us(start), "Metal frame throttle");
        }
        CURRENT_FRAME.store(frame, Ordering::Relaxed);
        async_queue::frame_done(frame);
        super::super::metal_fgraph_probe::frame_done(frame);
        super::super::metal_fence_sites::frame_done(frame);
        result
    }

    /// Starts the presenter, sized like the first present plane, when none
    /// runs yet. `false` when there is none and it could not start.
    fn start_presenter_for(&self, planes: &[(usize, This)]) -> bool {
        let mut guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return true;
        }
        let Some(first) = planes.iter().find_map(|&(_, resource)| self.texture_for(resource)) else { return false };
        MetalPresenter::get_or_start(&mut guard, &self.device, first.desc.width as u32, first.desc.height).is_some()
    }

    fn encode_present_planes(&self, native: &mut NativeEncoding, planes: &[(usize, This)], frame: u64) -> bool {
        let is_3d = native.present_work.record(
            DRAW_OK.load(Ordering::Relaxed),
            MESH_OK.load(Ordering::Relaxed),
            metalfx_upscale_count(),
        );
        let bink_enabled = bink_probe::enabled();
        let bink_capture = if bink_enabled {
            native.bink_probe.present(frame, is_3d)
        } else {
            None
        };
        let stride = crate::frame::fast_boot_present_stride();
        let mut fx = self.fx.lock().unwrap_or_else(|e| e.into_inner());
        let frame_input = fx.frame_input.take();
        // VICTORY_METAL_COMPILE_SPLASH_GATE: the first 3D frame is held
        // behind the splash while startup compilation drains. The presenter
        // starts first, so a first drawable-bearing present that is 3D
        // still has a window to show the splash in.
        if is_3d
            && super::super::metal_splash_gate::gate_3d_present(
                super::super::metal_splash_gate::armed(),
                || self.start_presenter_for(planes) && super::super::metal_splash_gate::hold_scene(self),
                || self.pso_compiler.mark_post_splash(),
            )
        {
            native.scene_writers.finish(frame, None, false);
            let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(presenter) = presenter.as_mut() {
                presenter.frame_gen.invalidate_history();
            }
            return true;
        }
        if native.present_work.skip_boot_present(frame, stride, frame_input.is_some())
            && !super::super::metal_fx::xray_wants_present(frame)
        {
            native.scene_writers.finish(frame, None, false);
            let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(presenter) = presenter.as_mut() {
                presenter.frame_gen.invalidate_history();
            }
            return true;
        }
        let texs: Vec<Arc<MetalTexture>> = planes.iter().filter_map(|&(_, resource)| self.texture_for(resource)).collect();
        if scene_writers::dir().is_some() {
            let plane0 = planes.iter().find(|(slot, _)| *slot == 0)
                .and_then(|&(_, resource)| texs.iter().find(|texture| texture.resource_key == resource as usize));
            native.scene_writers.finish(frame, plane0, is_3d);
        }
        if texs.is_empty() {
            return false;
        }
        let color = &texs[0].texture;
        if is_3d && let Some(line) = crate::ffx::scene_line_once([texs[0].desc.width as u32, texs[0].desc.height]) {
            tracing::info!("first 3D frame: {line}");
        }
        // Post-processing may write the upscaled scene into the swap chain's
        // color texture before this present. Use the motion from that dispatch
        // when the scene is still at the same resolution.
        let frame_input = frame_input.filter(|(output, input)| {
            *output == color.handle() || input.matches_output_size(color)
        });
        let mut reads = DepthPassTargets::default();
        for texture in &texs {
            texture.add_native_depth(&mut reads, 0, 0, [true, false]);
        }
        if let Some(texture) = frame_input.as_ref().and_then(|(_, input)| input.depth_texture.as_ref()) {
            texture.add_native_depth(&mut reads, 0, 0, [true, false]);
        }
        let xray_depth = super::super::metal_fx::xray_depth(frame);
        if let Some(texture) = &xray_depth {
            texture.add_native_depth(&mut reads, 0, 0, [true, false]);
        }
        if !reads.is_empty() {
            let Ok(cb) = self.render_command_buffer() else { return false };
            let depth = &mut native.depth;
            let barriers = depth.barrier_count();
            let result = {
                let _stage = frame_profile::nested(FrameStage::DepthSync);
                let reason = &|_| "present_read";
                let trace = depth_trace_frame(frame).map(|frame| DepthCopyTrace { frame, reason, log: true })
                    .or_else(|| super::super::metal_depth_elide::census(frame_profile::enabled())
                        .then_some(DepthCopyTrace { frame, reason, log: false }));
                depth.copy(&self.device, &cb, &[(&reads, DepthFreshness::Native)], trace)
            };
            if depth.barrier_count() != barriers {
                note_commit(CommitReason::Other, cb.encoder_count());
                if self.commit_native(cb, None, None, Vec::new(), None, WritebackTargets::default(), Vec::new()).is_none() {
                    return false;
                }
            }
            if let Err(error) = result {
                tracing::warn!(%error, "Metal present depth UAV synchronization failed");
                return false;
            }
        }
        if trace_planes() {
            for (plane, tex) in texs.iter().enumerate() {
                tracing::info!(target: "victory_gpu::metal_planes", frame, plane, texture = tex.texture.handle(), "Metal present plane");
            }
        }
        if frame == 1 || frame == 140 || frame == 150 {
            let desc: Vec<String> = planes
                .iter()
                .zip(&texs)
                .map(|(&(_, r), t)| format!("{:#x} fmt={} {}x{}", r as usize, t.pixel.0, t.desc.width, t.desc.height))
                .collect();
            tracing::info!(frame, planes = ?desc, "Metal present source planes");
        }
        let mut guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let Some(presenter) = MetalPresenter::get_or_start(&mut guard, &self.device, texs[0].desc.width as u32, texs[0].desc.height) else {
            return false;
        };
        super::super::metal_fx::xray_present(self, frame, &texs, |dir| { presenter.snap_planes(&self.device, &self.queue, &texs, dir, "xray_composite.ppm", frame); });
        let scaler = frame_input.as_ref()
            .filter(|(output, _)| *output == color.handle())
            .and_then(|_| fx.upscaler.temporal_scaler());
        let presented = presenter.present(
            self, &texs, frame, is_3d, frame_input.map(|(_, input)| input), scaler, bink_capture,
        );
        let ok = presented.is_some();
        // The compile HUD card returns once the first title drawable after
        // the splash gate has completed on the GPU.
        if let Some(serial) = presented { super::super::metal_compile_hud::guest_presented(serial); }
        if ok && is_3d {
            let frames_3d = THREE_D_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            crate::free_run::presented_3d(frames_3d);
            crate::ab::presented_3d(frames_3d, crate::ab::FrameWork {
                draws: native.present_work.draws,
                meshes: native.present_work.meshes,
                dispatches: crate::draw::dispatched(),
                indirect_dispatches: INDIRECT_DISPATCHES.load(Ordering::Relaxed),
            });
            super::super::metal_texture_classes::presented_3d(frames_3d);
            super::super::metal_texture::remap_keep_presented();
            if let Some(spares) = &self.spare_heaps { spares.presented_3d(); }
            crate::up_census::presented_3d(frames_3d);
            if bink_enabled {
                native.bink_probe.presented_heavy(frame);
            }
        }
        let work = &native.present_work;
        if frame.is_power_of_two() || frame % 120 == 0 || crate::queue::live_stats() {
            let allocated_mib = {
                // SAFETY: the device is live.
                (unsafe { sys::MTLDevice_currentAllocatedSize(self.device.handle()) }) >> 20
            };
            let (
                indirect_same_pass_overlap,
                indirect_arg_only_barriers,
                indirect_sync_cuts_saved,
                indirect_hoist_cuts_saved,
                indirect_guard_ns,
            ) = indirect_writer_exact_counts();
            let indirect_guard_us = indirect_guard_ns / 1000;
            let (
                pure_fast_safe,
                pure_fast_mismatch,
                pure_was_pool,
                pool_page_pushes,
                pure_map_probes,
                pure_live_fences,
            ) = super::super::metal_pure_slots::pure_write_fast_counts();
            let vs = super::super::metal_view_same::totals_snapshot();
            let ppc = super::super::metal_pure_page_cache::totals_snapshot();
            let (stage_dedup_index, stage_dedup_tops, stage_dedup_bytes) = metal_stage_dedup::counts();
            tracing::info!(
                frame,
                planes = texs.len(),
                frames_3d = THREE_D_FRAMES.load(Ordering::Relaxed),
                draws = work.draws,
                attachmentless_draws = ATTACHMENTLESS_DRAWS.load(Ordering::Relaxed),
                indexed_indirect_draws = INDEXED_INDIRECT_DRAWS.load(Ordering::Relaxed),
                meshes = work.meshes,
                dispatches = crate::draw::dispatched(),
                indirect_dispatches = INDIRECT_DISPATCHES.load(Ordering::Relaxed),
                indirect_same_pass_overlap,
                indirect_arg_only_barriers,
                indirect_sync_cuts_saved,
                indirect_hoist_cuts_saved,
                indirect_guard_us,
                pure_fast_safe,
                pure_fast_mismatch,
                pure_was_pool,
                pool_page_pushes,
                pure_map_probes,
                pure_live_fences,
                view_same_hits = vs.hits,
                view_same_key_hits = vs.key_hits,
                view_same_misses = vs.misses,
                view_same_mismatch = vs.mismatch,
                vs_pages = vs.pages,
                pure_pc_hits = ppc.hits,
                pure_pc_neg_hits = ppc.neg_hits,
                pure_pc_fills = ppc.fills,
                pure_pc_mismatch = ppc.mismatch,
                pure_reg_reads = ppc.reg_reads,
                pure_epoch_scans = ppc.epoch_scans,
                stage_dedup_index = stage_dedup_index,
                stage_dedup_tops = stage_dedup_tops,
                stage_dedup_kib = stage_dedup_bytes >> 10,
                skipped = DRAW_SKIP.load(Ordering::Relaxed),
                passes = PASS_COUNT.load(Ordering::Relaxed),
                rtv_srgb_view = ?super::super::metal_rtv_format::counts(),
                graphics_psos = GRAPHICS_PSOS.load(Ordering::Relaxed),
                pso_hints = ?crate::pipeline::pso_hints::COUNTS.get(),
                // [capped, uncapped_fallback, skipped_unknown, disabled_by_bridge]
                mesh_tg_cap = ?crate::pipeline::mesh_tg_cap::report(
                    victory_metal::msc::MESH_TG_CAP_COUNTS.get(),
                    crate::pipeline::mesh_tg_cap::SKIPPED.get(),
                ),
                graphics_pso_us = GRAPHICS_PSO_US.load(Ordering::Relaxed),
                metalfx_upscales = work.upscales,
                framegen_presents = FRAMEGEN_PRESENTS.load(Ordering::Relaxed),
                ok,
                "Metal native present"
            );
            {
                use super::super::metal_retire::{BACKSTOP_WAITS, BACKSTOP_WAIT_US, PRESENT_RECLAIMS};
                let (stats, retired_wrapped) = {
                    let chunks = self.chunks();
                    (chunks.stats, chunks.retired_span_bytes())
                };
                let (_, retired_pending, retired_pending_bytes) = super::super::metal_retire::stats();
                let texture_heap_mib = self.texture_heaps.lock().unwrap_or_else(|e| e.into_inner()).held_bytes() >> 20;
                tracing::info!(
                    frame,
                    allocated_mib,
                    spans = stats.spans,
                    wrapped_mib = stats.span_bytes >> 20,
                    nonwrapped_mib = allocated_mib.saturating_sub(stats.span_bytes >> 20),
                    wrapped_evictions = stats.wrapped_evictions,
                    retired_pending,
                    retired_pending_mib = retired_pending_bytes >> 20,
                    live_texture_mib = super::super::metal_texture::live_texture_bytes() >> 20,
                    texture_heap_mib,
                    retired_wrapped_mib = retired_wrapped >> 20,
                    reclaims_on_present = PRESENT_RECLAIMS.load(Ordering::Relaxed),
                    backstop_waits = BACKSTOP_WAITS.load(Ordering::Relaxed),
                    backstop_wait_ms = BACKSTOP_WAIT_US.load(Ordering::Relaxed) / 1000,
                    guest_wraps = stats.guest.count,
                    guest_wrap_mib = stats.guest.bytes >> 20,
                    guest_wrap_max_kib = stats.guest.max >> 10,
                    guest_wraps_host = stats.guest.host_count,
                    guest_wrap_host_mib = stats.guest.host_bytes >> 20,
                    guest_rewraps = stats.guest_rewraps,
                    textures = self.textures.lock().unwrap_or_else(|e| e.into_inner()).len(),
                    views = self.views.lock().unwrap_or_else(|e| e.into_inner()).len(),
                    "Metal native allocation totals"
                );
                if self.spare_heaps.is_some() {
                    let spare = super::super::metal_spare_heaps::totals();
                    tracing::info!(
                        frame,
                        spare_heap_hits = spare.hits,
                        spare_heap_misses = spare.misses,
                        spare_heap_refused = spare.refused,
                        spare_commits = spare.commits,
                        spare_commit_ms_total = spare.commit_ms_total,
                        spare_commit_ms_max = spare.commit_ms_max,
                        spare_ready_mib = spare.ready_mib,
                        "Metal spare texture heaps"
                    );
                }
                if victory_metal::commit_stats_on() {
                    // Cumulative, except window_*: since the previous line.
                    let commits = victory_metal::commit_totals();
                    tracing::info!(
                        frame,
                        flush_commits = commits.flushes,
                        flush_changes = commits.flush_changes,
                        flush_ms_total = commits.flush_us / 1000,
                        flush_mib_total = commits.flush_bytes >> 20,
                        other_commits = commits.others,
                        other_ms_total = commits.other_us / 1000,
                        slow_commits = commits.slow,
                        window_commits = commits.window_commits,
                        window_max_us = commits.window_max_us,
                        window_max_flush_mib = commits.window_max_bytes >> 20,
                        "Metal residency commits"
                    );
                }
            }
        }
        ok
    }
}

pub(super) fn snapshot_dir() -> Option<&'static std::path::Path> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("VICTORY_METAL_SNAP_DIR").map(std::path::PathBuf::from))
        .as_deref()
}

pub(crate) struct MetalPresenter {
    _hud: Option<super::super::metal_compile_hud::LayerRegistration>,
    layer: MetalLayer,
    startup_window: Option<windows::Win32::Foundation::HWND>,
    blit_pso: RenderPipeline,
    blit_blend_pso: RenderPipeline,
    frame_gen: MetalFrameGen,
    observed_framegen_failure: u64,
    pub(super) width: u32,
    pub(super) height: u32,
}
// Accessed only under MetalBackend::presenter lock.
unsafe impl Send for MetalPresenter {}

/// `VICTORY_SHARPEN=<0..1>`: contrast-adaptive sharpening of the scene
/// plane at present, under the interface planes. Off by default: a look
/// choice, since the title asks its upscale for no sharpening.
fn scene_sharpen() -> f32 {
    static SHARPEN: OnceLock<f32> = OnceLock::new();
    *SHARPEN.get_or_init(|| {
        let strength = victory_metal::present::sharpen_strength(std::env::var("VICTORY_SHARPEN").ok().as_deref());
        if strength > 0.0 {
            tracing::info!(strength, "VICTORY_SHARPEN: the scene plane is sharpened at present");
        }
        strength
    })
}

impl MetalPresenter {
    /// The running presenter, or a new one for a `src_w` x `src_h` scene.
    fn get_or_start<'g>(slot: &'g mut Option<Self>, device: &Device, src_w: u32, src_h: u32) -> Option<&'g mut Self> {
        if slot.is_none() {
            match Self::new(device, src_w, src_h) {
                Ok(presenter) => *slot = Some(presenter),
                Err(e) => {
                    tracing::error!(error = %e, "Metal presenter could not start");
                    return None;
                }
            }
        }
        slot.as_mut()
    }

    fn new(device: &Device, src_w: u32, src_h: u32) -> Result<Self, String> {
        let (w, h) = if src_w > 1920 || src_h > 1080 {
            (1280, (1280u64 * u64::from(src_h.max(1)) / u64::from(src_w.max(1))).max(360) as u32)
        } else {
            (src_w.max(640), src_h.max(360))
        };
        let (w, h) = super::super::metal_window::drawable_size(w, h);
        let hwnd = find_title_window(w, h).unwrap_or_else(|| spawn_metal_window(w, h).unwrap_or(0));
        if hwnd == 0 {
            return Err("no window available for Metal presenter".into());
        }
        let layer = MetalLayer::for_window(device, hwnd).map_err(|e| e.to_string())?;
        let mut props = layer.properties().map_err(|e| e.to_string())?;
        props.pixel_format = sys::WMTPixelFormat::WMTPixelFormatBGRA8Unorm;
        props.drawable_width = f64::from(w);
        props.drawable_height = f64::from(h);
        props.framebuffer_only = true;
        layer.set_props(&props);
        let _ = layer.set_color_space(sys::WMTColorSpace::WMTColorSpaceSRGB);

        let hud = super::super::metal_compile_hud::register(layer.handle());
        let lib = device.library_msl(PRESENT_MSL).map_err(|e| e.to_string())?;
        let blit_pso = device
            .render_pipeline(&lib, "vs_present", &lib, "ps_present", sys::WMTPixelFormat::WMTPixelFormatBGRA8Unorm, 1)
            .map_err(|e| e.to_string())?;
        // Alpha-blended overlay PSO for PresentX Plane 1+ (4K UI overlay over 3D scene).
        let mut blend_desc = RenderPipelineDesc::default();
        blend_desc.colors[0] = victory_metal::render::ColorDesc {
            pixel_format: sys::WMTPixelFormat::WMTPixelFormatBGRA8Unorm.0,
            blending: true,
            src_rgb: 4,   // MTLBlendFactorSourceAlpha
            dst_rgb: 5,   // MTLBlendFactorOneMinusSourceAlpha
            op_rgb: 0,    // MTLBlendOperationAdd
            src_alpha: 1, // MTLBlendFactorOne
            dst_alpha: 5, // MTLBlendFactorOneMinusSourceAlpha
            op_alpha: 0,
            write_mask: 0xf,
        };
        blend_desc.sample_count = 1;
        blend_desc.topology_class = sys::WMTPrimitiveTopologyClass::WMTPrimitiveTopologyClassTriangle.0;
        let blit_blend_pso = device
            .render_pipeline_desc((&lib, "vs_present"), Some((&lib, "ps_present")), &blend_desc)
            .map_err(|e| e.to_string())?;
        tracing::info!(width = w, height = h, "Metal native presenter window ready");
        Ok(Self {
            _hud: hud, layer, blit_pso, blit_blend_pso,
            startup_window: Some(windows::Win32::Foundation::HWND(hwnd as *mut _)),
            frame_gen: MetalFrameGen::new(), observed_framegen_failure: 0, width: w, height: h,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn present(
        &mut self,
        backend: &MetalBackend,
        planes: &[Arc<MetalTexture>],
        frame: u64,
        is_3d: bool,
        frame_input: Option<FrameGenInput>,
        scaler: Option<&victory_metal::metalfx::TemporalScaler>,
        bink_capture: Option<bink_probe::PresentCapture>,
    ) -> Option<u64> {
        let _pool = victory_metal::Pool::new();
        let device = &backend.device;
        let queue = &backend.queue;
        let start = profile_clock();
        let failed = FRAMEGEN_FAILED.load(Ordering::Acquire);
        if failed > self.observed_framegen_failure {
            self.frame_gen.invalidate_history();
            self.observed_framegen_failure = failed;
        }
        if self.frame_gen.enabled() {
            self.present_generated(backend, planes, frame_input, scaler);
        }
        let scene_dxgi = crate::resource::pc_format(planes[0].desc.format);
        let framegen_encode_us = elapsed_us(start);
        let real_start = start.map(|_| Instant::now());
        let serial = backend.present_command_buffer().ok().and_then(|cb| {
            let drawable = self.encode_drawable(&cb, scene_dxgi, planes.iter().map(|p| &p.texture))?;
            let readbacks = bink_capture.as_ref().and_then(|capture| capture.encode(backend, &cb, planes))
                .map_or_else(Vec::new, |readback| vec![CaptureReadback::Bink(readback)]);
            note_commit(CommitReason::Other, cb.encoder_count());
            backend.commit_native(cb, Some(drawable), None, Vec::new(), None, WritebackTargets::default(), readbacks)
        });
        let ok = serial.is_some();
        let real_encode_us = elapsed_us(real_start);
        let snap_start = start.map(|_| Instant::now());
        if ok {
            if let Some(hwnd) = self.startup_window.take() {
                super::super::metal_window::finish_startup_background(hwnd);
            }
            // `frames_3d` counts this present once it is shown (`encode_present_planes`)
            let frames_3d = is_3d.then(|| THREE_D_FRAMES.load(Ordering::Relaxed) + 1);
            self.maybe_snapshot(device, queue, planes, frame, frames_3d);
        }
        if start.is_some() {
            tracing::info!(
                frame, framegen_encode_us, real_encode_us,
                snapshot_us = elapsed_us(snap_start), ok, "Metal present timing"
            );
        }
        serial
    }

    fn present_generated(
        &mut self,
        backend: &MetalBackend,
        planes: &[Arc<MetalTexture>],
        frame_input: Option<FrameGenInput>,
        scaler: Option<&victory_metal::metalfx::TemporalScaler>,
    ) {
        let Some(input) = frame_input else {
            self.frame_gen.invalidate_history();
            return;
        };
        let Ok(cb) = backend.present_command_buffer() else {
            self.frame_gen.invalidate_history();
            return;
        };
        let generated = {
            let _class = gpu_profile::scope(&cb, EncoderClass::MetalFx);
            self.frame_gen.encode_present(&backend.device, &cb, &planes[0].texture, input, scaler)
        };
        match generated {
            Ok(generated) => {
                let drawable = generated.as_ref().and_then(|texture| {
                    let scene_dxgi = crate::resource::pc_format(planes[0].desc.format);
                    self.encode_drawable(&cb, scene_dxgi, std::iter::once(texture).chain(planes[1..].iter().map(|p| &p.texture)))
                });
                let shown = drawable.is_some();
                if generated.is_some() && !shown {
                    self.frame_gen.invalidate_history();
                }
                note_commit(CommitReason::Other, cb.encoder_count());
                if backend.commit_native(
                    cb, drawable, Some(GeneratedPresent { shown }), Vec::new(), None, WritebackTargets::default(), Vec::new(),
                ).is_none() {
                    self.frame_gen.invalidate_history();
                }
            }
            Err(error) => {
                static WARNED: OnceLock<()> = OnceLock::new();
                WARNED.get_or_init(|| tracing::warn!(%error, "MetalFX frame generation unavailable"));
            }
        }
    }

    fn encode_drawable<'a>(
        &self,
        cb: &victory_metal::CommandBuffer,
        scene_dxgi: u32,
        textures: impl IntoIterator<Item = &'a victory_metal::texture::Texture>,
    ) -> Option<victory_metal::present::Drawable> {
        let drawable = self.next_drawable()?;
        self.encode_onto(cb, drawable, scene_dxgi, textures)
    }

    /// The layer's next drawable; may wait for one to free up.
    pub(super) fn next_drawable(&self) -> Option<victory_metal::present::Drawable> {
        let _stage = frame_profile::scope(FrameStage::DrawableWait);
        self.layer.next_drawable().ok()
    }

    /// Composites `textures` onto `drawable` and schedules its present.
    pub(super) fn encode_onto<'a>(
        &self,
        cb: &victory_metal::CommandBuffer,
        drawable: victory_metal::present::Drawable,
        scene_dxgi: u32,
        textures: impl IntoIterator<Item = &'a victory_metal::texture::Texture>,
    ) -> Option<victory_metal::present::Drawable> {
        let dst_tex = drawable.texture().ok()?;
        {
            let _class = gpu_profile::scope(cb, EncoderClass::Present);
            self.composite(cb, dst_tex.handle(), scene_dxgi, textures).ok()?;
        }
        cb.present(&drawable);
        Some(drawable)
    }

    fn composite<'a>(
        &self,
        cb: &CommandBuffer,
        destination: sys::obj_handle_t,
        scene_dxgi: u32,
        textures: impl IntoIterator<Item = &'a victory_metal::texture::Texture>,
    ) -> victory_metal::Result<()> {
        let pass = RenderPassDesc {
            colors: vec![Some(RenderPassColor {
                texture: destination,
                level: 0,
                slice: 0,
                load_action: sys::WMTLoadAction::WMTLoadActionClear,
                store_action: sys::WMTStoreAction::WMTStoreActionStore,
                clear: [0.0, 0.0, 0.0, 1.0],
            })],
            depth: None,
            stencil: None,
            width: self.width,
            height: self.height,
            sample_count: 1,
        };
        let vp = sys::WMTViewport {
            originX: 0.0,
            originY: 0.0,
            width: f64::from(self.width),
            height: f64::from(self.height),
            znear: 0.0,
            zfar: 1.0,
        };
        let textures: Vec<_> = textures.into_iter().collect();
        // Only the scene plane is sharpened: the interface planes go over it as drawn.
        let transfers: Vec<[u8; 12]> = textures.iter().enumerate().map(|(idx, texture)| if idx == 0 {
            PresentTransfer::for_format(scene_dxgi, texture.pixel_format().0).shader_bytes(scene_sharpen())
        } else {
            PresentTransfer::Passthrough.shader_bytes(0.0)
        }).collect();
        let mut steps = Vec::new();
        for (idx, (texture, transfer)) in textures.into_iter().zip(&transfers).enumerate() {
            steps.push(Render::Pipeline { pipeline: if idx == 0 { &self.blit_pso } else { &self.blit_blend_pso } });
            steps.push(Render::Viewport(vp));
            steps.push(Render::FragmentTexture { texture, index: 0 });
            steps.push(Render::FragmentBytes { bytes: transfer, index: 0 });
            steps.push(Render::Draw {
                primitive_type: sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
                vertex_start: 0,
                vertex_count: 3,
                instance_count: 1,
                base_instance: 0,
            });
        }
        cb.render_pass_desc(&pass, &steps).inspect(|_| encoder_break(EncoderBreak::Reason(Split::Present), 1))
    }

    /// Optional readback snapshot when `VICTORY_METAL_SNAP_DIR` is set, on the
    /// presents [`SnapPlan`] picks; `frames_3d` is this present's 3D frame count.
    fn maybe_snapshot(&self, device: &Device, queue: &Queue, planes: &[Arc<MetalTexture>], frame: u64, frames_3d: Option<u64>) {
        let Some(dir) = snapshot_dir() else {
            return;
        };
        static PLAN: OnceLock<SnapPlan> = OnceLock::new();
        let plan = PLAN.get_or_init(|| {
            let (plan, issue) = SnapPlan::from_env(|name| std::env::var(name).ok());
            if let Some(issue) = issue {
                tracing::warn!(issue, "VICTORY_METAL_SNAP_3D_BURSTS ignored");
            }
            plan
        });
        let Some(snap) = plan.snap(frame, frames_3d, light_trace::wants(frame)) else {
            return;
        };
        if let Snap::Frame3d { frames_3d, present } = snap {
            let t_wall = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            tracing::info!(frames_3d, present, t_wall = format_args!("{:.3}", t_wall.as_secs_f64()), "snap");
        }
        let non_black = self.snap_planes(device, queue, planes, dir, &snap.name(), frame);
        {
            static SNAP_PLANE0: OnceLock<bool> = OnceLock::new();
            if planes.len() > 1
                && *SNAP_PLANE0.get_or_init(|| std::env::var_os("VICTORY_METAL_SNAP_PLANE0").is_some_and(|v| v == "1"))
            {
                self.snap_planes(device, queue, &planes[..1], dir, &snap.plane0_name(), frame);
            }
        }
        if non_black == 0
            && let Some(rt) = LAST_DRAW_TARGET.lock().unwrap_or_else(|e| e.into_inner()).clone()
            && !planes.iter().any(|p| p.texture.handle() == rt.texture.handle())
        {
            self.snap_planes(device, queue, &[rt], dir, &snap.rt_name(), frame);
        }
    }

    fn snap_planes(
        &self,
        device: &Device,
        queue: &Queue,
        planes: &[Arc<MetalTexture>],
        dir: &std::path::Path,
        filename: &str,
        frame: u64,
    ) -> u64 {
        use victory_metal::texture::TextureDescriptor;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let (w, h) = (self.width, self.height);
        let td = TextureDescriptor {
            pixel_format: sys::WMTPixelFormat::WMTPixelFormatBGRA8Unorm,
            width: w,
            height: h,
            depth: 1,
            array_length: 1,
            type_: sys::WMTTextureType::WMTTextureType2D,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: sys::WMTTextureUsage(4 | 1), // RenderTarget | ShaderRead
            options: sys::WMTResourceOptions(0x20),
        };
        let Ok(off) = device.new_texture(&td) else { return 0 };
        let bpr = (w * 4).next_multiple_of(256);
        let bytes = (bpr as usize * h as usize).next_multiple_of(64 << 10);
        // SAFETY: fresh allocation freed after wait.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if mem.is_null() {
            return 0;
        }
        let Ok(buf) = (unsafe { device.wrap(mem, bytes as u64) }) else {
            unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
            return 0;
        };
        let Ok(cb) = queue.command_buffer() else {
            drop(buf);
            unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
            return 0;
        };
        let scene_dxgi = crate::resource::pc_format(planes[0].desc.format);
        let mut non_black = 0u64;
        if self.composite(&cb, off.handle(), scene_dxgi, planes.iter().map(|p| &p.texture)).is_ok()
            && let Ok(mut blit) = cb.blit_encoder()
        {
            blit.copy_from_texture_to_buffer(&off, 0, 0, [0, 0, 0], [u64::from(w), u64::from(h), 1], &buf, 0, bpr, bpr * h);
            if blit.try_finish().is_ok()
                && let Some(cb) = super::super::metal_shutdown::commit(cb)
                && super::super::metal::backend().map_or_else(|| cb.wait(), |backend| backend.wait_for_gpu(&cb, "present readback")).is_ok()
            {
                // SAFETY: GPU finished writing into mem.
                let slice = unsafe { std::slice::from_raw_parts(mem.cast::<u8>(), bpr as usize * h as usize) };
                let mut luma_sum = 0u64;
                let mut max_c = 0u8;
                let mut rgb = Vec::with_capacity((w * h * 3) as usize);
                for y in 0..h as usize {
                    let row = &slice[y * bpr as usize..y * bpr as usize + (w as usize) * 4];
                    for px in row.chunks_exact(4) {
                        let (b, g, r) = (px[0], px[1], px[2]);
                        rgb.push(r);
                        rgb.push(g);
                        rgb.push(b);
                        let m = r.max(g).max(b);
                        if m > 0 {
                            non_black += 1;
                            luma_sum += u64::from(r) + u64::from(g) + u64::from(b);
                            if m > max_c {
                                max_c = m;
                            }
                        }
                    }
                }
                let _ = std::fs::create_dir_all(dir);
                let path = dir.join(filename);
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                ppm.extend_from_slice(&rgb);
                let _ = std::fs::write(&path, &ppm);
                tracing::info!(
                    frame,
                    name = filename,
                    planes = planes.len(),
                    non_black,
                    max_c,
                    avg_luma = luma_sum / (u64::from(w) * u64::from(h) * 3).max(1),
                    path = %path.display(),
                    "Metal snapshot saved"
                );
            }
        }
        drop(buf);
        // SAFETY: GPU finished and Metal buffer dropped.
        unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
        non_black
    }
}

/// Finds the title's own visible top-level window (e.g. "Americas") and moves it
/// onto a secondary display so there is only ONE window and it doesn't cover the main screen.
fn find_title_window(width: u32, height: u32) -> Option<isize> {
    use windows::Win32::Foundation::{HWND, LPARAM};
    use windows::Win32::System::Threading::GetCurrentProcessId;
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowThreadProcessId, IsWindowVisible,
    };
    use windows::core::BOOL;

    unsafe extern "system" fn visit(hwnd: HWND, found: LPARAM) -> BOOL {
        let mut pid = 0u32;
        // SAFETY: window handle from EnumWindows; `found` points to our Option<HWND>.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == GetCurrentProcessId() && IsWindowVisible(hwnd).as_bool() {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return BOOL(0);
            }
        }
        BOOL(1)
    }

    let mut found: Option<HWND> = None;
    // SAFETY: `found` outlives EnumWindows.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let hwnd = found?;
    super::super::metal_window::position_and_title_window(hwnd, width, height);
    tracing::info!(hwnd = format_args!("{:#x}", hwnd.0 as usize), "Metal presenter attached to title window");
    Some(hwnd.0 as isize)
}

pub(crate) fn secondary_window_bounds(width: i32, height: i32) -> Option<(i32, i32, i32, i32)> {
    let mon = super::super::metal_window::secondary_monitor_rect()?;
    let (mw, mh) = (mon.right - mon.left, mon.bottom - mon.top);
    if mw <= 0 || mh <= 0 {
        return None;
    }
    let (width, height) = if width > 0 && height > 0 { (width, height) } else { (640, 360) };
    let scale = (f64::from(mw) / f64::from(width)).min(f64::from(mh) / f64::from(height)).min(1.0);
    let width = (f64::from(width) * scale) as i32;
    let height = (f64::from(height) * scale) as i32;
    Some((mon.left + (mw - width) / 2, mon.top + (mh - height) / 2, width, height))
}

/// Creates a Win32 window on a dedicated message-pump thread and returns its HWND.
fn spawn_metal_window(width: u32, height: u32) -> Result<isize, String> {
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::*;
    use windows::core::{PCWSTR, w};

    extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        // SAFETY: default window procedure.
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    let (tx, rx) = std::sync::mpsc::channel::<Result<isize, String>>();
    std::thread::Builder::new()
        .name("metal-window".into())
        .spawn(move || {
            victory_metal::thread_qos::own_thread_start();
            const CLASS: PCWSTR = w!("MetalVIWindow");
            let created = unsafe {
                let inst = GetModuleHandleW(None).map_err(|e| e.to_string());
                inst.and_then(|inst| {
                    let cls = WNDCLASSEXW {
                        cbSize: size_of::<WNDCLASSEXW>() as u32,
                        lpfnWndProc: Some(wnd_proc),
                        hInstance: inst.into(),
                        lpszClassName: CLASS,
                        hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
                        ..Default::default()
                    };
                    RegisterClassExW(&cls);
                    let mut rect = RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 };
                    let _ = AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false);
                    let (win_w, win_h) = (rect.right - rect.left, rect.bottom - rect.top);
                    let hwnd = CreateWindowExW(
                        WINDOW_EX_STYLE(0),
                        CLASS,
                        w!("MetalVI (Native Metal)"),
                        WS_OVERLAPPEDWINDOW,
                        CW_USEDEFAULT,
                        CW_USEDEFAULT,
                        win_w,
                        win_h,
                        None,
                        None,
                        Some(inst.into()),
                        None,
                    )
                    .map_err(|e| e.to_string())?;
                    super::super::metal_window::position_and_title_window(hwnd, width, height);
                    Ok(hwnd.0 as isize)
                })
            };
            let ok = created.is_ok();
            let _ = tx.send(created);
            if ok {
                let mut msg = MSG::default();
                // SAFETY: standard Win32 message pump.
                unsafe {
                    while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    rx.recv().map_err(|e| e.to_string())?
}
