//! The native Metal backend (metal-backend/DESIGN.md), built beside the
//! D3D12 one. Pure translation tables and view parsing are portable; the
//! parts that touch Metal go through victory-metal (Windows/Wine only).

// Not wired into the frame path yet (P1-4): kept compiled and tested.
#[allow(dead_code)]
pub mod metal_map;
#[allow(dead_code)]
pub mod metal_views;
#[cfg(any(windows, test))]
mod metal_graphics_recipes;
#[cfg(any(windows, test))]
mod metal_pso_manifest;
#[cfg(any(windows, test))]
pub(crate) mod metal_graphics_variant;
#[cfg(any(windows, test))]
mod metal_warm_report;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_heap;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal;
#[cfg(windows)]
mod metal_direct_msl;
#[cfg(any(windows, test))]
#[cfg_attr(
    all(windows, not(test)),
    expect(
        dead_code,
        reason = "`load` stays: the file is hashed into the `.vmsl` printer version, its bytes pinned by `metal_direct_msl_entry`'s `CACHE_RS_PINNED`; reads go through `metal_direct_msl_entry::read`"
    )
)]
mod metal_direct_msl_cache;
#[cfg(any(windows, test))]
mod metal_direct_msl_entry;
#[cfg(any(windows, test))]
mod metal_direct_msl_fragment_cache;
#[cfg(any(windows, test))]
mod metal_direct_msl_mode;
#[cfg(any(windows, test))]
mod metal_direct_msl_ps_forms;
#[cfg(any(windows, test))]
mod metal_direct_msl_lean;
#[cfg(any(windows, test))]
pub(crate) mod metal_direct_msl_agx_fp16_sat;
#[cfg(any(windows, test))]
pub(crate) mod metal_direct_msl_fast_bounds;
pub(crate) mod metal_direct_msl_tex_read;
#[cfg(any(windows, test))]
mod metal_direct_msl_bounds_v2;
#[cfg(any(windows, test))]
mod metal_direct_msl_bounds_v3;
#[cfg(any(windows, test))]
mod metal_direct_msl_remat_v3;
#[cfg(any(windows, test))]
mod metal_direct_msl_typed_buf_cse;
#[cfg(any(windows, test))]
pub(crate) mod metal_direct_msl_agx_uniform;
#[cfg(any(windows, test))]
pub(crate) mod metal_direct_msl_agx_vec_ballot;
#[cfg(any(windows, test))]
mod metal_direct_msl_ps_opt;
#[cfg(any(windows, test))]
mod metal_archive_files;
#[cfg(windows)]
mod metal_archive_prefix;
#[cfg(any(windows, test))]
mod metal_archive_saver;
#[cfg(any(windows, test))]
mod metal_build_cache;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod metal_plan_pso_depth_fast;
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_texture/depth_sync.rs"]
pub(crate) mod metal_depth_sync;
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_texture/depth_access.rs"]
pub(crate) mod metal_depth_access;
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_render/part_cache_delta.rs"]
pub(crate) mod metal_part_cache_delta;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_invalid_writes;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_stage_dedup;
#[cfg(test)]
#[path = "metal_texture/image_bindings_census.rs"]
mod metal_image_bindings_census;
#[cfg(test)]
mod metal_ccs_census;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_depth_bounds;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_depth_elide;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_depth_blit_diet;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_depth_uav_scope;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_tbdr_exact_slots;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_cb_coalesce;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_cb_coalesce_v3;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_cb_overlap;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_static_samplers;
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_texture/alias_slots.rs"]
mod metal_alias_slots;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_texture;
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_texture_heap;
#[cfg(any(windows, test))]
#[path = "metal_texture/offlock.rs"]
pub(crate) mod metal_texture_offlock;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pending_offlock_v2;
#[cfg(any(windows, test))]
pub(crate) mod metal_texture_classes;
#[cfg(any(windows, test))]
mod metal_spare_heaps;
#[cfg(any(windows, test))]
mod metal_refresh_prune;
#[cfg(any(windows, test))]
#[path = "metal_texture/content.rs"]
mod metal_texture_content;
#[cfg(any(windows, test))]
#[path = "metal_texture/remap_keep.rs"]
mod metal_remap_keep;
#[cfg(any(windows, test))]
#[path = "metal_texture/view.rs"]
pub(crate) mod metal_texture_view;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_texture/view_cache_v2_policy.rs"]
pub(crate) mod metal_view_cache_v2;
#[cfg(any(windows, test))]
#[path = "metal_texture/trim.rs"]
pub(crate) mod metal_texture_trim;
#[cfg(any(windows, test))]
#[path = "metal_texture/format_view.rs"]
mod metal_texture_format_view;
#[cfg(any(windows, test))]
pub(crate) mod metal_writeback;
#[cfg(any(windows, test))]
#[path = "metal_texture/upload_budget.rs"]
mod metal_texture_upload_budget;
#[cfg(any(windows, test))]
#[path = "metal_texture/parallel.rs"]
mod metal_parallel;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod metal_detile_parallel;
#[cfg(any(windows, test))]
#[path = "metal_texture/detile_route.rs"]
mod metal_detile_route;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_detile;
// P2: graphics pipeline state → Metal descriptions (F7) and direct Metal render/present backend.
#[allow(dead_code)]
pub mod metal_render_map;
#[cfg(windows)]
#[allow(dead_code)]
pub mod metal_render;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_shader_capture;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_async_queue;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_async_cb_keep;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_fgraph_probe;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_fence_sites;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_rt_ordered_settle;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_rt_producer_track;
#[cfg(any(windows, test))]
#[path = "metal_render/null_present.rs"]
pub(crate) mod metal_null_present;
#[cfg(any(windows, test))]
#[path = "metal_render/snap_plan.rs"]
pub(crate) mod metal_snap_plan;
#[cfg(all(test, not(windows)))]
#[path = "metal_render/bink_probe.rs"]
mod bink_probe;
#[cfg(any(windows, test))]
#[path = "metal_render/rtv_format.rs"]
pub(crate) mod metal_rtv_format;
#[cfg(windows)]
pub(crate) mod metal_guest;
#[cfg(any(windows, test))]
pub(crate) mod metal_guest_args;
#[cfg(any(windows, test))]
pub(crate) mod metal_guest_fallback;
#[cfg(any(windows, test))]
mod rectangle_gs;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_submit_plan;
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_render/indirect_batch_v2.rs"]
pub(crate) mod metal_indirect_batch_v2;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_heap_access;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_plan_scratch;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_render_merge;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_merge_plan_fast;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_tbdr_defer;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_clear_batch;
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_clear_forward;
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_tbdr_store_elide;
// `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE` (W12-210): single-record indirect dispatches untranslated.
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_render/direct_indirect.rs"]
pub(crate) mod metal_direct_indirect;
// `VICTORY_METAL_TBDR_PASS_DIET` (W12-182): depth stores look past blind draws.
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_render/pass_diet.rs"]
mod metal_tbdr_pass_diet;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_write_in_cs;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_copy_in_cs;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_compute_fold;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_ccs_summary;
// `VICTORY_METAL_CCS_SLOT_ACCESS_FAST`: `SlotAccess::of_in` and the locked `reached` by a sorted index.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_ccs_slot_access_fast;
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_ccs_hazards;
// `VICTORY_METAL_RT_RESOLVE_SCOPE` (R1): the ray-resolve hazard scope by encoder content.
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_rt_resolve_scope;
// `VICTORY_METAL_FAST_COMPUTE_PLAN` (W12-92): the compute planner's exact fast paths.
#[cfg_attr(not(windows), allow(dead_code))]
#[path = "metal_render/fast_plan_core.rs"]
pub(crate) mod metal_fast_plan;
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_indirect_classes;
#[cfg(any(windows, test))]
pub(crate) mod metal_encode_phases;
// `VICTORY_METAL_ENCODE_REST_FAST` (W12-143): final depthless twin requests stop.
#[cfg(any(windows, test))]
#[path = "metal_render/depthless_gate.rs"]
pub(crate) mod metal_depthless_gate;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_refresh_ahead;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_dual_name;
#[cfg(any(windows, test))]
pub(crate) mod metal_native_slot;
#[cfg(any(windows, test))]
mod metal_flight_queue;
pub(crate) mod metal_window;

#[cfg(windows)]
#[allow(dead_code)]
pub(crate) mod metal_fx;

#[cfg(any(windows, test))]
pub(crate) mod metal_ambient;
#[cfg(any(windows, test))]
pub(crate) mod metal_pso_worker;
#[cfg(any(windows, test))]
pub(crate) mod metal_render_trace;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_memory;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_provisional;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_fast_slots;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_va_radix;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_lean_slots;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod metal_slotranges_resolve_fast;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pending_fast;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_view_same;
#[cfg(test)]
mod metal_view_same_ordinary_tests;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_same_entry;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_prepare_ordinary;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_hs_unlocked;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_hole_epoch;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_evicted_fast;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_heaps_lock_diet;
// `VICTORY_METAL_LOCKFREE_FACTS` (W12-236): lock-free slot facts for the compute hazard probes.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_lockfree_facts;
// `VICTORY_METAL_LOCKFREE_HEAP_WT` (W12-238): title threads carry pool slot writes without the heaps lock.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_lockfree_heap_wt;
// `VICTORY_METAL_COMPUTE_ENCODE_V2` (W12-244): one collect per dispatch and cached sole names per compute encoder.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_compute_encode_v2;
// `VICTORY_METAL_RT_WRITES_MEMO`: one ray-resolve write set collect per distinct key in a batch plan.
mod metal_rt_writes_memo;
// `VICTORY_METAL_HAZARD_XLATE_BATCH` (G2): a hazard-ordered compute encoder's translations by hazard wave.
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_hazard_xlate_batch;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_compute_encode_v3;
pub(crate) mod metal_e5_parallel_compute;
// W12-311 (`VICTORY_METAL_E5_PARALLEL_DRAW`): Fork-Join parallel draw pre-encode.
pub(crate) mod metal_e5_parallel_draw;
// W12-311 standalone benchmark + 100% byte-exact verification harness.
pub mod metal_e5_parallel_bench;
// `VICTORY_METAL_HAZARD_WAVE_V3` (W12-279): lazy single-dispatch wave, reusable HotRows::v2(), fused collect+uav_ind scratch.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_hazard_wave_v3;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod metal_hazard_wave_v3_bench;
#[cfg(test)]
mod metal_hazard_wave_v3_tests;
// V3 (#5900): random op streams against a RAW/WAW/WAR oracle and live RT scratch.
#[cfg(all(test, not(loom)))]
mod metal_hazard_proptests;
// `VICTORY_METAL_ORDINARY_FAST_V4` (W12-259, P4-A): persistent FAST_WINDOWS/FAST_RADIX, TypedMirror, fast direct/typed writer, off-lock pre-resolution.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_ordinary_fast_v4;
// `VICTORY_METAL_ORDINARY_FLAT_V5` (W12-276): 1B slot_meta, 0-LOCK submit_rev stamps, lazy PROBED SlotFactsTable.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_ordinary_flat_v5;
// `VICTORY_METAL_PARALLEL_SYNC_HEAP` (W12-310): multi-threaded parallel deferred_ordinary + hs_pending in metal-submit.
#[cfg_attr(not(windows), allow(dead_code))]
pub mod metal_parallel_sync_heap;
#[cfg(test)]
mod metal_wave12_9_seam_tests;
#[cfg(test)]
mod metal_contract_tests;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_boundary_dirty;
#[cfg(any(windows, test))]
pub(crate) mod metal_rt;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_retire;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_remap_queue;
// Native ray tracing (M1): Track 2's state, its heaps, and the Metal bridge (step 2c).
#[cfg(any(windows, test))]
pub(crate) mod metal_rt_exec;
#[cfg(any(windows, test))]
pub(crate) mod metal_rt_heap;
#[cfg(any(windows, test))]
pub(crate) mod metal_rt_bridge;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_tex_evict;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_tex_index;
#[cfg(any(windows, test))]
pub(crate) mod metal_tex_observation;
#[cfg(any(windows, test))]
pub(crate) mod metal_telemetry;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_lever_telemetry;
// M1b `VICTORY_METAL_HOST_PRESSURE_RELIEF`: reuse cache and REMAP_KEEP let go under host pressure.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_host_relief;
// `VICTORY_MEM_CENSUS`: the process's memory by owner, one line every 5 s (observation only).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_mem_census;
// `VICTORY_METAL_STATE_CONTRACT`: the title's resource-state contract where accesses are exact
// (`[vm-state-contract]`, observation only).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_state_contract;
// `VICTORY_METAL_DEPS_CENSUS`: E13 pass dependency freedom window, attachment undefined load/store,
// and compute unexact / read-only hop census (observation only).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_deps_census;
// `VICTORY_METAL_BARRIER_ACCESS_CENSUS`: E12 Part A census of enhanced barrier accesses and
// indirect-dispatch write-protection intervals (`[vm-barrier-access]`, observation only).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_barrier_access;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_picture;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_const_window;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_frame_profile;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_stage_fence;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_as_async;
#[cfg(any(windows, test))]
pub(crate) mod metal_gpu_profile;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_particle_probe;
#[cfg(any(windows, test))]
pub(crate) mod metal_shutdown;
#[cfg(any(windows, test))]
pub(crate) mod metal_present_pace;
#[cfg(windows)]
pub mod metal_pool;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pure_slots;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pure_fixed_laps;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pure_write_fast;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pure_page_cache;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_direct_census;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_direct_pin;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_decommit;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_record_prep2;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_cbv_wt;
pub(crate) mod metal_pool_write_resolve;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_hs_pending_fast;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_hs_pending_v2;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_stale_slots;
#[cfg(test)]
mod metal_stale_slots_tests;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_par_submit;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_ordinary_memo;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_deferred_ordinary_v3;
pub(crate) mod metal_switch;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pure_typed;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_tbdr_plane_census;
// #5969 L7-A `VICTORY_METAL_TBDR_TRIM_COLOR`: draw passes drop color attachments no draw writes.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_tbdr_trim_color;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_ui_draw_dump;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_prompt_replace;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_pure_texture;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_view_ids;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod metal_submit_threads;
pub(crate) mod out_policy;
pub mod metal_submit_trace;
pub mod metal_submit_trace_series;
pub mod metal_submit_bench;
pub mod metal_submit_replay;

#[cfg(any(windows, test))]
mod metal_compile_hud;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_splash_canvas;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_splash_gate;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod metal_splash_png;
#[cfg(any(windows, test))]
pub(crate) mod metal_compile_stats;
#[cfg(any(windows, test))]
mod metal_manifest;
#[cfg(any(windows, test))]
mod metal_shader_worker;
#[cfg(windows)]
mod metal_bind_warm;

/// A separate registry from xmem's page bookkeeping: GPU wrapping can look
/// up a guest address without taking the lock held by the remapping thread.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod title_memory {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    #[cfg(windows)]
    use std::sync::atomic::AtomicUsize;
    use std::sync::{OnceLock, RwLock};
    #[cfg(windows)]
    use std::sync::LazyLock;

    use super::metal_memory::{TITLE_FLOOR, TitleRange};

    #[derive(Clone, Copy)]
    struct View {
        end: u64,
        alias: u64,
        section_start: u64,
        section_end: u64,
    }

    /// The wrapper cache's canonical grid (`victory_metal::chunks::CHUNK`).
    const GUEST_CHUNK: u64 = 2 << 20;
    /// A guest wrapper covering more than this is refused: the range binds
    /// nothing. Large enough for the title's 163-182 MiB low-VA scatter
    /// pool (mapped once, never remapped): one wrap for every view of it.
    pub(crate) const GUEST_WRAP_MAX_BYTES: u64 = 256 << 20;
    const GUEST_WRAP_MAX_LIMIT: u64 = 512 << 20;

    /// `VICTORY_METAL_GUEST_WRAP_MAX_MIB` overrides [`GUEST_WRAP_MAX_BYTES`].
    pub(crate) fn guest_wrap_max_bytes() -> u64 {
        static MAX: OnceLock<u64> = OnceLock::new();
        *MAX.get_or_init(|| guest_wrap_max_setting(std::env::var_os("VICTORY_METAL_GUEST_WRAP_MAX_MIB").as_deref()))
    }

    /// Unparsable values keep the default; others are clamped to one grid
    /// chunk and at most 512 MiB.
    fn guest_wrap_max_setting(value: Option<&std::ffi::OsStr>) -> u64 {
        value.and_then(|v| v.to_str()).and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(GUEST_WRAP_MAX_BYTES, |mib| mib.saturating_mul(1 << 20).clamp(GUEST_CHUNK, GUEST_WRAP_MAX_LIMIT))
    }

    /// The wrapper of a guest request `[va, end)` inside the mapped run
    /// `[lo, hi)`. A request of at most one grid chunk gets its covering
    /// whole chunks, clamped to the run, so requests in the same chunks
    /// share one wrapper. A longer one gets the page-aligned request
    /// itself, never more of a long run; but a whole run within `max` (a
    /// scatter pool mapped once, viewed from many offsets to its end) is
    /// wrapped whole, once, for all of them. Past `max`, none: the range
    /// binds nothing.
    fn guest_window(va: u64, end: u64, (lo, hi): (u64, u64), max: u64) -> Option<(u64, u64)> {
        let page = super::metal_memory::PAGE;
        let first = va & !(page - 1);
        let last = end.checked_next_multiple_of(page)?;
        if va < lo || first >= last || last > hi { return None; }
        if last - first <= GUEST_CHUNK {
            let start = (first & !(GUEST_CHUNK - 1)).max(lo);
            let stop = last.checked_next_multiple_of(GUEST_CHUNK).unwrap_or(hi).min(hi);
            if stop - start <= max {
                return Some((start, stop));
            }
        } else if hi - lo <= max {
            return Some((lo, hi));
        }
        (last - first <= max).then(|| (first.max(lo), last))
    }

    #[derive(Default)]
    struct Registry {
        views: BTreeMap<u64, View>,
        // xmem registers PAGE_READWRITE views. Keep their union indexed so
        // resolving a long shuffled range need not walk thousands of pages.
        // Chunks verifies the actual VM protection before wrapping.
        runs: BTreeMap<u64, u64>,
        reservations: BTreeMap<u64, (u64, bool)>,
        releasing: BTreeMap<u64, (u64, usize)>,
    }

    #[cfg(windows)]
    static REGISTRY: LazyLock<RwLock<Registry>> = LazyLock::new(|| RwLock::new(Registry::default()));

    #[cfg(windows)]
    static ALIAS_VIEW_COUNT: AtomicUsize = AtomicUsize::new(0);

    #[derive(Clone, Copy)]
    struct Resolution {
        va: u64,
        len: u64,
        generation: u64,
        range: TitleRange,
    }

    #[derive(Default)]
    struct RecentResolution(Cell<Option<Resolution>>);

    impl RecentResolution {
        fn resolve(&self, registry: &RwLock<Registry>, generation: &AtomicU64, va: u64, len: u64) -> TitleRange {
            // Descriptor scope, indexing and binding ask about the same range.
            // Read the generation under the registry lock, so a writer cannot
            // change provenance before publishing the new generation.
            let registry = registry.read().unwrap_or_else(|e| e.into_inner());
            let generation = generation.load(Ordering::Acquire);
            if let Some(cached) = self.0.get()
                && cached.va == va && cached.len == len && cached.generation == generation
            {
                return cached.range;
            }
            let range = registry.resolve(va, len);
            self.0.set(Some(Resolution { va, len, generation, range }));
            range
        }
    }

    const FAST_TLS_SETS: usize = 32;
    const FAST_TLS_WAYS: usize = 2;
    /// Odd sentinel: never equals any even `TITLE_MEMORY_SEQ` value.
    const FAST_TLS_EMPTY_SEQ: u64 = u64::MAX;

    struct FastResolutionEntry {
        seq: Cell<u64>,
        va: Cell<u64>,
        len: Cell<u64>,
        range: Cell<TitleRange>,
    }

    impl FastResolutionEntry {
        const fn empty() -> Self {
            Self {
                seq: Cell::new(FAST_TLS_EMPTY_SEQ),
                va: Cell::new(0),
                len: Cell::new(0),
                range: Cell::new(TitleRange::Host),
            }
        }
    }

    #[inline]
    fn fast_set_index(va: u64, len: u64) -> usize {
        let mut x = va ^ (va >> 16) ^ len.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((x ^ (x >> 27)) >> 59) as usize
    }

    /// 64-entry (32-set x 2-way) TLS cache paired with the wait-free seqlock
    /// `TITLE_MEMORY_SEQ` (`VICTORY_METAL_SLOTRANGES_RESOLVE_FAST`).
    struct FastRecentResolution {
        sets: [[FastResolutionEntry; FAST_TLS_WAYS]; FAST_TLS_SETS],
        baseline: RecentResolution,
    }

    impl Default for FastRecentResolution {
        fn default() -> Self {
            Self::new()
        }
    }

    impl FastRecentResolution {
        const fn new() -> Self {
            Self {
                sets: [const { [FastResolutionEntry::empty(), FastResolutionEntry::empty()] }; FAST_TLS_SETS],
                baseline: RecentResolution(Cell::new(None)),
            }
        }

        #[inline]
        fn resolve_fast(&self, registry: &RwLock<Registry>, seq_counter: &AtomicU64, va: u64, len: u64) -> TitleRange {
            let seq = seq_counter.load(Ordering::Acquire);
            let set_idx = fast_set_index(va, len);
            if (seq & 1) == 0 {
                let set = &self.sets[set_idx];
                let w0 = &set[0];
                if w0.seq.get() == seq && w0.va.get() == va && w0.len.get() == len {
                    return w0.range.get();
                }
                let w1 = &set[1];
                if w1.seq.get() == seq && w1.va.get() == va && w1.len.get() == len {
                    return w1.range.get();
                }
            } else {
                super::metal_slotranges_resolve_fast::note_resolve_writer_inflight();
            }
            let r = registry.read().unwrap_or_else(|e| e.into_inner());
            let seq_under_lock = seq_counter.load(Ordering::Acquire);
            debug_assert_eq!(seq_under_lock & 1, 0, "TITLE_MEMORY_SEQ must be even under REGISTRY.read()");
            let range = r.resolve(va, len);
            drop(r);
            if (seq_under_lock & 1) == 0 {
                let set = &self.sets[set_idx];
                set[1].seq.set(set[0].seq.get());
                set[1].va.set(set[0].va.get());
                set[1].len.set(set[0].len.get());
                set[1].range.set(set[0].range.get());
                set[0].seq.set(seq_under_lock);
                set[0].va.set(va);
                set[0].len.set(len);
                set[0].range.set(range);
            }
            range
        }

        #[inline]
        fn resolve(
            &self,
            registry: &RwLock<Registry>,
            generation: &AtomicU64,
            seq_counter: &AtomicU64,
            va: u64,
            len: u64,
            mode: super::metal_slotranges_resolve_fast::Mode,
        ) -> TitleRange {
            use super::metal_slotranges_resolve_fast::Mode;
            match mode {
                Mode::Off => self.baseline.resolve(registry, generation, va, len),
                Mode::Resolve | Mode::All => self.resolve_fast(registry, seq_counter, va, len),
                Mode::Shadow => {
                    let seq_before = seq_counter.load(Ordering::Acquire);
                    let fast = self.resolve_fast(registry, seq_counter, va, len);
                    let r = registry.read().unwrap_or_else(|e| e.into_inner());
                    let seq_after = seq_counter.load(Ordering::Acquire);
                    let base = r.resolve(va, len);
                    drop(r);
                    if (seq_before & 1) == 0 && seq_before == seq_after && fast != base {
                        let count = super::metal_slotranges_resolve_fast::note_resolve_shadow_mismatch();
                        if super::metal_slotranges_resolve_fast::should_log_shadow_mismatch(count) {
                            tracing::error!(va, len, count, ?fast, ?base, "title_memory_resolve shadow mismatch");
                        }
                        debug_assert_eq!(fast, base, "title_memory_resolve shadow mismatch");
                    }
                    base
                }
            }
        }
    }

    /// RAII write guard for `Registry` that maintains the even/odd seqlock
    /// invariant on `TITLE_MEMORY_SEQ`:
    /// - On lock acquisition: transitions `seq` from even `2k` to odd `2k+1`
    ///   (`AcqRel`) BEFORE any mutation of `Registry`.
    /// - On drop (before releasing the underlying `RwLockWriteGuard`):
    ///   transitions `seq` from odd `2k+1` to even `2k+2` (`Release`).
    struct RegistryWriteGuard<'a> {
        guard: std::sync::RwLockWriteGuard<'a, Registry>,
        seq: &'a AtomicU64,
    }

    impl<'a> RegistryWriteGuard<'a> {
        fn lock(registry: &'a RwLock<Registry>, seq: &'a AtomicU64) -> Self {
            let guard = registry.write().unwrap_or_else(|e| e.into_inner());
            let prev = seq.fetch_add(1, Ordering::AcqRel);
            debug_assert_eq!(prev & 1, 0, "TITLE_MEMORY_SEQ must be even on write lock entry");
            Self { guard, seq }
        }
    }

    impl std::ops::Deref for RegistryWriteGuard<'_> {
        type Target = Registry;
        fn deref(&self) -> &Registry {
            &self.guard
        }
    }

    impl std::ops::DerefMut for RegistryWriteGuard<'_> {
        fn deref_mut(&mut self) -> &mut Registry {
            &mut self.guard
        }
    }

    impl Drop for RegistryWriteGuard<'_> {
        fn drop(&mut self) {
            // Runs strictly before `self.guard` drops (Rust drops fields after Drop::drop).
            self.seq.fetch_add(1, Ordering::Release);
        }
    }

    #[cfg(windows)]
    thread_local! {
        static FAST_RECENT_RESOLUTION: FastRecentResolution = const { FastRecentResolution::new() };
    }
    /// Wait-free seqlock sequence counter for `REGISTRY` (even = quiescent,
    /// odd = writer in flight). Kept separate from `TITLE_MEMORY_GEN` so
    /// `title_memory_generation()` semantics are 100% unchanged.
    #[cfg(windows)]
    static TITLE_MEMORY_SEQ: AtomicU64 = AtomicU64::new(0);

    #[cfg(windows)]
    fn write_registry() -> RegistryWriteGuard<'static> {
        RegistryWriteGuard::lock(&REGISTRY, &TITLE_MEMORY_SEQ)
    }

    /// `VICTORY_MEM_CENSUS`: bytes of the title's live reservations of
    /// 64 KiB pages, of its other graphics reservations, and of the one at
    /// `alias_pool` if it is still reserved; `None` while a writer holds the
    /// registry (never waits). A walk over the reservations only (a few
    /// dozen), not the views.
    #[cfg(windows)]
    pub(crate) fn census_reservations(alias_pool: Option<u64>) -> Option<[u64; 3]> {
        super::metal_mem_census::try_read_with(&REGISTRY, |r| {
            let mut bytes = [0u64; 3];
            for (&at, &(end, remappable)) in &r.reservations {
                bytes[usize::from(!remappable)] += end - at;
                if alias_pool == Some(at) {
                    bytes[2] = end - at;
                }
            }
            bytes
        })
    }

    /// Public mirror of `TitleRange` for external benchmark / stress harnesses.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BenchTitleRange {
        Host,
        Remappable,
        Direct { start: u64, end: u64 },
        Guest { start: u64, end: u64 },
        Alias { address: u64, start: u64, end: u64 },
    }

    impl From<TitleRange> for BenchTitleRange {
        #[inline]
        fn from(r: TitleRange) -> Self {
            match r {
                TitleRange::Host => Self::Host,
                TitleRange::Remappable => Self::Remappable,
                TitleRange::Direct { start, end } => Self::Direct { start, end },
                TitleRange::Guest { start, end } => Self::Guest { start, end },
                TitleRange::Alias { address, start, end } => Self::Alias { address, start, end },
            }
        }
    }

    /// Public benchmark & concurrency-stress wrapper over the real `Registry`,
    /// `RegistryWriteGuard`, and `FastRecentResolution` types.
    pub struct BenchTitleMemory {
        registry: RwLock<Registry>,
        generation: AtomicU64,
        seq: AtomicU64,
    }

    /// Thread-local resolution cache handle for [`BenchTitleMemory`].
    pub struct BenchRecentResolution(FastRecentResolution);

    impl Default for BenchRecentResolution {
        fn default() -> Self {
            Self::new()
        }
    }

    impl BenchRecentResolution {
        pub const fn new() -> Self {
            Self(FastRecentResolution::new())
        }
    }

    impl Default for BenchTitleMemory {
        fn default() -> Self {
            Self::new()
        }
    }

    impl BenchTitleMemory {
        pub fn new() -> Self {
            Self {
                registry: RwLock::new(Registry::default()),
                generation: AtomicU64::new(0),
                seq: AtomicU64::new(0),
            }
        }

        pub fn insert_reservation(&self, at: u64, len: u64, remappable: bool) {
            let mut r = RegistryWriteGuard::lock(&self.registry, &self.seq);
            r.reservations.insert(at, (at + len, remappable));
            self.generation.fetch_add(1, Ordering::Release);
        }

        pub fn remove_reservation(&self, at: u64) {
            let mut r = RegistryWriteGuard::lock(&self.registry, &self.seq);
            r.reservations.remove(&at);
            self.generation.fetch_add(1, Ordering::Release);
        }

        pub fn insert_alias_view(&self, at: u64, len: u64, alias_base: u64, section_len: u64, offset: u64) {
            let mut r = RegistryWriteGuard::lock(&self.registry, &self.seq);
            r.insert_view(at, View {
                end: at + len,
                alias: alias_base + offset,
                section_start: alias_base,
                section_end: alias_base + section_len,
            });
            self.generation.fetch_add(1, Ordering::Release);
        }

        pub fn remove_alias_view(&self, at: u64) {
            let mut r = RegistryWriteGuard::lock(&self.registry, &self.seq);
            r.remove_view(at);
            self.generation.fetch_add(1, Ordering::Release);
        }

        #[inline]
        pub fn resolve(
            &self,
            recent: &BenchRecentResolution,
            va: u64,
            len: u64,
            mode: super::metal_slotranges_resolve_fast::Mode,
        ) -> BenchTitleRange {
            recent.0.resolve(&self.registry, &self.generation, &self.seq, va, len, mode).into()
        }

        #[inline]
        pub fn resolve_uncached(&self, va: u64, len: u64) -> BenchTitleRange {
            self.registry.read().unwrap_or_else(|e| e.into_inner()).resolve(va, len).into()
        }

        #[inline]
        pub fn seq(&self) -> u64 {
            self.seq.load(Ordering::Acquire)
        }
    }
    /// Bumped by every change of title memory provenance (a reservation or
    /// view registered or released), before releasing the registry write
    /// lock. The resident guest wrapper lookup also checks this version.
    static TITLE_MEMORY_GEN: AtomicU64 = AtomicU64::new(0);
    static PROVENANCE_GENS: crate::remap_epoch::Epochs = crate::remap_epoch::Epochs::new();

    pub(crate) fn provenance_epoch(at: u64, len: u64) -> u64 {
        PROVENANCE_GENS.overlap_epoch(at as usize, len as usize)
    }

    pub(crate) fn provenance_changed(at: usize, len: usize) {
        PROVENANCE_GENS.note_range(at, len);
    }

    /// Every provenance change so far, if none is under way
    /// ([`crate::remap_epoch::Epochs::changes`]).
    pub(crate) fn provenance_changes() -> Option<u64> {
        PROVENANCE_GENS.changes()
    }

    pub fn title_memory_generation() -> u64 {
        TITLE_MEMORY_GEN.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn bump_for_test(at: usize, len: usize) {
        provenance_changed(at, len);
        TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
    }

    #[cfg(windows)]
    pub fn title_memory_reservation(at: usize, len: usize, remappable: bool) {
        let mut r = write_registry();
        let end = at as u64 + len as u64;
        let previous = r.reservations.insert(at as u64, (end, remappable));
        provenance_changed(at, (previous.map_or(end, |(old, _)| old.max(end)) - at as u64) as usize);
        TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
    }

    #[cfg(windows)]
    pub fn title_memory_release(at: usize) {
        title_memory_release_with(at, || 1);
    }

    /// Unpublish provenance before releasing the reservation. Keep a marker
    /// during the OS call so the opportunistic high-VA resolver cannot wrap
    /// the old mapping while the GPU is retiring its buffers.
    #[cfg(windows)]
    pub fn title_memory_release_with(at: usize, free: impl FnOnce() -> i32) -> i32 {
        // VICTORY_METAL_DIRECT_PIN: no pin is published while this runs.
        super::metal_direct_pin::guarded(|| release_with(at, free))
    }

    #[cfg(windows)]
    fn release_with(at: usize, free: impl FnOnce() -> i32) -> i32 {
        let base = at as u64;
        let removed = {
            let mut r = write_registry();
            let removed = r.reservations.remove(&base);
            match removed {
                Some((end, _)) => publish_releasing(&mut r, base, end),
                None => {
                    TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
                }
            }
            removed
        };
        let mut can_free = true;
        if let Some((end, remappable)) = removed {
            if !remappable {
                can_free = super::metal::release_direct_title_memory(base, end - base);
            }
            super::metal::title_memory_changed(base, end - base);
        }
        let result = if can_free { free() } else { 0 };
        if let Some(reservation) = removed {
            let mut r = write_registry();
            if let Some(marker) = r.releasing.get_mut(&base) {
                marker.1 -= 1;
                if marker.1 == 0 {
                    r.releasing.remove(&base);
                }
            }
            if result == 0 {
                r.reservations.insert(base, reservation);
            }
            provenance_changed(at, (reservation.0 - base) as usize);
            TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// The title decommits `[at, at+len)` by `free` (`VirtualFree` with
    /// `MEM_DECOMMIT`; `len` 0: the allocation from `at`). With
    /// `VICTORY_METAL_DECOMMIT_RETIRE` on (the default), as a release: the
    /// range is marked releasing (nothing wraps it meanwhile), the wrappers
    /// over it are retired behind a drain of the GPU, `free` runs, the mark
    /// goes. 0 if the drain could not complete (the call is refused).
    #[cfg(windows)]
    pub fn title_memory_decommit_with(at: usize, len: usize, free: impl FnOnce() -> i32) -> i32 {
        use super::metal_decommit::{self as decommit, Count};
        if decommit::setting() == decommit::Decommit::Off { return free(); }
        let base = at as u64;
        let len = if len == 0 {
            decommit::count(Count::SizeZero, 1);
            allocation_extent(base)
        } else {
            len as u64
        };
        if len == 0 { return free(); }
        let end = base.saturating_add(len);
        decommit::count(Count::Decommits, 1);
        decommit::count(Count::Kib, len >> 10);
        {
            let mut r = write_registry();
            publish_releasing(&mut r, base, end);
        }
        let ready = super::metal::decommit_title_memory(base, len);
        let result = if ready {
            super::metal::title_memory_changed(base, len);
            free()
        } else {
            decommit::count(Count::Refused, 1);
            0
        };
        {
            let mut r = write_registry();
            if let Some(marker) = r.releasing.get_mut(&base) {
                marker.1 -= 1;
                if marker.1 == 0 { r.releasing.remove(&base); }
            }
            provenance_changed(at, len as usize);
            TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
        }
        result
    }

    /// Marks `[base, end)` releasing (a release or a decommit, before the
    /// backend drains the GPU), under the registry write lock `r` is: the
    /// range is no longer private (`Registry::private`), and the generation
    /// moves before the lock drops, so a sole-name answer or access list
    /// cached across the marker
    /// (`metal_compute_encode_v2::provenance_epoch`) no longer counts
    /// (W12-244b Astra Max P1).
    #[cfg_attr(not(windows), allow(dead_code))]
    fn publish_releasing(r: &mut Registry, base: u64, end: u64) {
        let marker = r.releasing.entry(base).or_insert((end, 0));
        marker.0 = marker.0.max(end);
        marker.1 += 1;
        provenance_changed(base as usize, (end - base) as usize);
        TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
    }

    /// The bytes of the allocation from `at` on (a decommit of size 0):
    /// the registered reservation starting there, else the OS's regions of
    /// the allocation `at` is in, from `at`.
    #[cfg(windows)]
    fn allocation_extent(at: u64) -> u64 {
        use windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION;
        use super::metal_decommit::{self as decommit, Count};
        if let Some(&(end, _)) = REGISTRY.read().unwrap_or_else(|e| e.into_inner()).reservations.get(&at) {
            return end - at;
        }
        let mut next = at;
        let mut base = None;
        for _ in 0..4096 {
            decommit::count(Count::Regions, 1);
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { victory_core::host_pages::virtual_query(next as *const _, &mut m, size_of_val(&m)) } == 0 { break; }
            let allocation = m.AllocationBase as u64;
            if *base.get_or_insert(allocation) != allocation || m.RegionSize == 0 { break; }
            next = m.BaseAddress as u64 + m.RegionSize as u64;
        }
        next.saturating_sub(at)
    }

    #[cfg(windows)]
    pub fn title_memory_alias_release(at: usize, len: usize, cleanup: impl FnOnce() + Send + 'static) {
        super::metal::release_alias_title_memory(at as u64, len as u64, Box::new(cleanup));
    }

    #[cfg(windows)]
    pub fn title_memory_alias_view(at: usize, len: usize, alias_base: usize, section_len: usize, offset: usize) {
        let mut r = write_registry();
        r.insert_view(at as u64, View {
            end: at as u64 + len as u64,
            alias: (alias_base + offset) as u64,
            section_start: alias_base as u64,
            section_end: (alias_base + section_len) as u64,
        });
        ALIAS_VIEW_COUNT.store(r.views.len(), Ordering::Release);
        provenance_changed(at, len);
        TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
        drop(r);
        super::metal::title_memory_changed(at as u64, len as u64);
    }

    #[cfg(windows)]
    pub(crate) fn unmap(at: u64, len: u64) {
        if len == 0 { return; }
        let mut r = write_registry();
        let end = at.saturating_add(len);
        // xmem reports whole removed views before rebuilding their ends.
        let first = r.views.range(..=at).next_back().filter(|(_, v)| at < v.end).map(|(&start, _)| start);
        let keys: Vec<_> = r.views.range(first.unwrap_or(at)..end).map(|(&start, _)| start).collect();
        for key in keys {
            if let Some(view) = r.views.get(&key) {
                provenance_changed(key as usize, (view.end - key) as usize);
            }
            r.remove_view(key);
        }
        ALIAS_VIEW_COUNT.store(r.views.len(), Ordering::Release);
        TITLE_MEMORY_GEN.fetch_add(1, Ordering::Release);
    }

    #[cfg(windows)]
    pub fn title_memory_resolve(va: u64, len: u64) -> TitleRange {
        FAST_RECENT_RESOLUTION.with(|recent| {
            recent.resolve(
                &REGISTRY,
                &TITLE_MEMORY_GEN,
                &TITLE_MEMORY_SEQ,
                va,
                len,
                super::metal_slotranges_resolve_fast::mode(),
            )
        })
    }

    /// Emits every canonical physical section span `(alias_lo, span_len)` backing
    /// `XMemMapPhysicalPages` views that overlap `[va, va + len)`.
    /// Returns `false` on arithmetic overflow or span-cap overflow (caller must fail closed).
    #[cfg(windows)]
    pub(crate) fn title_memory_alias_spans(va: u64, len: u64, mut emit: impl FnMut(u64, u64)) -> bool {
        if len == 0 {
            return true;
        }
        if va.checked_add(len).is_none() {
            return false;
        }
        if ALIAS_VIEW_COUNT.load(Ordering::Relaxed) == 0 {
            return true;
        }
        REGISTRY
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .alias_spans(va, len, &mut emit)
    }

    /// Emits canonical physical section spans for `[va, va + len)` AND reports
    /// whether `[va, va + len)` is alias/remappable (`true`) vs `TitleRange::Direct` (`false`).
    /// Returns `None` on arithmetic overflow or `MAX_ALIAS_SPANS` overflow (caller must fail closed).
    #[cfg(windows)]
    pub(crate) fn title_memory_alias_query(va: u64, len: u64, mut emit: impl FnMut(u64, u64)) -> Option<bool> {
        if len == 0 {
            return Some(false);
        }
        va.checked_add(len)?;
        REGISTRY
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .alias_spans_with_class(va, len, &mut emit)
    }

    /// Why `[va, va+len)` resolves as `TitleRange::Remappable` (unbound
    /// until a remap), for the `Metal picture` counters.
    #[cfg(windows)]
    pub(crate) fn title_memory_hole_why(va: u64, len: u64) -> HoleWhy {
        REGISTRY.read().unwrap_or_else(|e| e.into_inner()).hole_why(va, len)
    }

    /// Why a range is left unbound until a remap ([`title_memory_hole_why`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) enum HoleWhy {
        /// It starts on a mapped page and runs on past the mapped run into
        /// a hole: partly mapped, and the mapped part is lost too.
        MappedThenHole,
        /// It is mapped throughout, but scattered over more than the guest
        /// wrap cap allows one snapshot.
        ScatterTooWide,
        /// It starts on an unmapped page; `partly`: a later page of it is
        /// mapped.
        HoleAtStart { partly: bool },
        /// It runs from one kind of memory into another: past a
        /// reservation's end, or from committed memory into mapped views.
        CrossesBoundary,
        /// None of these: it resolves to something else now.
        Bound,
    }

    /// The title range around `va`, inside `[lo, hi)`, that the view
    /// holding it and its neighbours map linearly onto one section: where a
    /// wrapper of the section serves every request as it serves one at `va`.
    #[cfg(windows)]
    pub(crate) fn linear_alias_extent(va: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
        REGISTRY.read().unwrap_or_else(|e| e.into_inner()).linear_extent(va, lo, hi)
    }

    /// Whether `va` lies in a registered reservation that is not
    /// remappable: a `TitleRange::Direct` there is the reservation's, any
    /// other `Direct` is an opportunistic range (`metal_direct_census`).
    #[cfg(windows)]
    pub(crate) fn title_memory_reserved(va: u64) -> bool {
        REGISTRY.read().unwrap_or_else(|e| e.into_inner()).reserved(va)
    }

    /// Whether `[va, va+len)` is private title memory: inside one
    /// registered reservation that is not remappable, with no view and no
    /// release over it (`Registry::private`). No section view can map those
    /// bytes at another title address, so a wrapper over them is their sole
    /// GPU name. An opportunistic high-address `TitleRange::Direct` (no
    /// reservation registered) is not: the title can map one writable
    /// section twice there, unseen by the registry.
    #[cfg(windows)]
    pub(crate) fn title_memory_private(va: u64, len: u64) -> bool {
        REGISTRY.read().unwrap_or_else(|e| e.into_inner()).private(va, len)
    }

    /// One registered view of a section, which no release in progress
    /// touches: every range `[va, va+len)` inside `[start, end)` resolves to
    /// `TitleRange::Alias { address: alias + va - start, start:
    /// section_start, end: section_end }` while the registry is unchanged
    /// (`Registry::alias_page`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct AliasPage {
        pub(crate) start: u64,
        pub(crate) end: u64,
        pub(crate) alias: u64,
        pub(crate) section_start: u64,
        pub(crate) section_end: u64,
    }

    impl AliasPage {
        /// The alias address of `[va, va+len)` if the range lies in this page.
        pub(crate) fn alias_of(&self, va: u64, len: u64) -> Option<u64> {
            let end = va.checked_add(len)?;
            (self.start <= va && end <= self.end).then(|| self.alias + (va - self.start))
        }
    }

    /// The registry generation and the page holding `va` (the lean pure
    /// pass, `metal_pure_slots`), read under one hold of the registry lock
    /// as [`title_memory_resolve`] reads them: a cached page answers as
    /// that function would for as long as the generation is unchanged.
    #[cfg(windows)]
    pub(crate) fn title_memory_alias_page(va: u64) -> (u64, Option<AliasPage>) {
        let registry = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        (TITLE_MEMORY_GEN.load(Ordering::Acquire), registry.alias_page(va))
    }

    /// The page holding `va` and the provenance epoch of its view's range,
    /// read under one hold of the registry lock. Every change of the
    /// registry that could change the page's answer (a view inserted or
    /// removed over it, a release marker over it) moves that epoch
    /// (`provenance_changed` over the range it changes, under the write
    /// lock): while [`provenance_epoch`] of the page's range is the same,
    /// the page answers as `title_memory_resolve` would, whatever changed
    /// elsewhere (`VICTORY_METAL_PURE_INDEX`'s page cache).
    #[cfg(windows)]
    pub(crate) fn title_memory_alias_page_epoch(va: u64) -> Option<(AliasPage, u64)> {
        let registry = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        registry.alias_page(va).map(|page| (page, provenance_epoch(page.start, page.end - page.start)))
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[allow(dead_code)]
    pub(crate) enum PurePageFill {
        Alias(AliasPage, u64),
        Direct(u64, u64, u64),
        Other,
    }

    #[cfg(windows)]
    pub(crate) fn title_memory_pure_page(va: u64) -> PurePageFill {
        let registry = REGISTRY.read().unwrap_or_else(|e| e.into_inner());
        if let Some(page) = registry.alias_page(va) {
            return PurePageFill::Alias(page, provenance_epoch(page.start, page.end - page.start));
        }
        if let Some((lo, hi)) = registry.direct_window(va) {
            return PurePageFill::Direct(lo, hi, provenance_epoch(lo, hi - lo));
        }
        PurePageFill::Other
    }

    #[cfg(windows)]
    pub(crate) fn mapped_view_extent(va: u64) -> Option<u64> {
        REGISTRY.read().unwrap_or_else(|e| e.into_inner()).mapped_run(va).map(|(_, end)| end - va)
    }

    impl Registry {
        fn insert_view(&mut self, start: u64, view: View) {
            if start >= view.end { return; }
            self.remove_view(start);
            let mut lo = start;
            let mut hi = view.end;
            if let Some((&prev, _)) = self.runs.range(..=start).next_back().filter(|(_, end)| **end == start) {
                lo = prev;
                self.runs.remove(&prev);
            }
            if let Some(end) = self.runs.remove(&hi) {
                hi = end;
            }
            self.runs.insert(lo, hi);
            self.views.insert(start, view);
        }

        fn remove_view(&mut self, start: u64) {
            let Some(view) = self.views.remove(&start) else { return };
            let Some((&lo, &hi)) = self.runs.range(..=start).next_back() else { return };
            self.runs.remove(&lo);
            if lo < start { self.runs.insert(lo, start); }
            if view.end < hi { self.runs.insert(view.end, hi); }
        }

        /// The view holding `va` as an [`AliasPage`], unless a release in
        /// progress overlaps any of it. For every `[va, va+len)` inside the
        /// page, [`Self::resolve_with`] then answers `Alias` from this view
        /// alone: no marker reaches the range (the last marker starting
        /// before the page's end ends at or before its start, and an
        /// earlier one ends before that), and the range needs no next view.
        #[cfg_attr(not(windows), allow(dead_code))]
        fn alias_page(&self, va: u64) -> Option<AliasPage> {
            let (&start, view) = self.views.range(..=va).next_back().filter(|(_, v)| va < v.end)?;
            if self.releasing.range(..view.end).next_back().is_some_and(|(_, &(stop, _))| start < stop) {
                return None;
            }
            Some(AliasPage { start, end: view.end, alias: view.alias, section_start: view.section_start, section_end: view.section_end })
        }

        /// Bounded `[check_start, check_end)` (`<= 16 MiB`) around `va`'s 64 KiB
        /// page inside which every non-empty range resolves to `TitleRange::Direct`
        /// while `provenance_epoch(check_start, check_end - check_start)` holds.
        #[cfg_attr(not(windows), allow(dead_code))]
        fn direct_window(&self, va: u64) -> Option<(u64, u64)> {
            const PAGE: u64 = 1 << 16;
            const BUCKET: u64 = 1 << 22;
            const MAX_SPAN: u64 = 16 << 20;
            let page_lo = va & !(PAGE - 1);
            let page_hi = page_lo.checked_add(PAGE)?;
            if self.releasing.range(..page_hi).next_back().is_some_and(|(_, &(stop, _))| page_lo < stop) {
                return None;
            }
            if self.views.range(..page_hi).next_back().is_some_and(|(_, v)| page_lo < v.end) {
                return None;
            }
            let clamp = |lo: u64, hi: u64| -> Option<(u64, u64)> {
                if lo > page_lo || page_hi > hi {
                    return None;
                }
                let c_lo = lo.max(page_lo & !(BUCKET - 1));
                let c_hi = hi.min(c_lo.saturating_add(MAX_SPAN));
                (c_lo <= page_lo && page_hi <= c_hi).then_some((c_lo, c_hi))
            };
            if let Some((&res_start, &(res_stop, remappable))) =
                self.reservations.range(..=va).next_back().filter(|(_, (stop, _))| va < *stop)
            {
                if remappable {
                    return None;
                }
                let prev_end = self.views.range(..=page_lo).next_back().map_or(res_start, |(_, v)| v.end.max(res_start))
                    .max(self.releasing.range(..=page_lo).next_back().map_or(res_start, |(_, &(stop, _))| stop.max(res_start)));
                let next_start = self.views.range(page_hi..).next().map_or(res_stop, |(&s, _)| s.min(res_stop))
                    .min(self.releasing.range(page_hi..).next().map_or(res_stop, |(&s, _)| s.min(res_stop)));
                return clamp(prev_end, next_start);
            }
            if va < TITLE_FLOOR {
                return None;
            }
            let lo = self.views.range(..=page_lo).next_back().map_or(TITLE_FLOOR, |(_, v)| v.end)
                .max(self.reservations.range(..=page_lo).next_back().map_or(TITLE_FLOOR, |(_, (stop, _))| *stop))
                .max(self.releasing.range(..=page_lo).next_back().map_or(TITLE_FLOOR, |(_, &(stop, _))| stop))
                .max(TITLE_FLOOR);
            let hi = self.views.range(page_hi..).next().map_or(u64::MAX, |(&start, _)| start)
                .min(self.reservations.range(page_hi..).next().map_or(u64::MAX, |(&start, _)| start))
                .min(self.releasing.range(page_hi..).next().map_or(u64::MAX, |(&start, _)| start));
            clamp(lo, hi)
        }

        /// [`HoleWhy`] of `[va, va+len)`, by the same rules as
        /// [`Self::resolve`].
        #[cfg_attr(not(windows), allow(dead_code))]
        fn hole_why(&self, va: u64, len: u64) -> HoleWhy {
            let Some(end) = va.checked_add(len) else { return HoleWhy::CrossesBoundary };
            if self.resolve(va, len) != TitleRange::Remappable {
                return HoleWhy::Bound;
            }
            if self.views.range(..=va).next_back().is_some_and(|(_, v)| va < v.end) {
                return match self.mapped_run(va) {
                    Some((_, hi)) if end <= hi => HoleWhy::ScatterTooWide,
                    _ => HoleWhy::MappedThenHole,
                };
            }
            match self.reservations.range(..=va).next_back().filter(|(_, (stop, _))| va < *stop) {
                Some((_, &(_, true))) => HoleWhy::HoleAtStart { partly: self.views.range(va..end).next().is_some() },
                _ => HoleWhy::CrossesBoundary,
            }
        }

        #[cfg_attr(not(windows), allow(dead_code))]
        fn reserved(&self, va: u64) -> bool {
            self.reservations.range(..=va).next_back().is_some_and(|(_, &(stop, remappable))| va < stop && !remappable)
        }

        /// `[va, va+len)` resolves to the `TitleRange::Direct` of a
        /// registered, non-remappable reservation (`resolve` takes that
        /// branch only with no view or release over the range and the range
        /// inside the reservation), not the opportunistic high-address one.
        #[cfg_attr(not(windows), allow(dead_code))]
        fn private(&self, va: u64, len: u64) -> bool {
            len != 0 && self.reserved(va) && matches!(self.resolve(va, len), TitleRange::Direct { .. })
        }

        fn mapped_run(&self, va: u64) -> Option<(u64, u64)> {
            self.runs.range(..=va).next_back().filter(|(_, end)| va < **end).map(|(&lo, &hi)| (lo, hi))
        }

        #[cfg_attr(not(windows), allow(dead_code))]
        fn linear_extent(&self, va: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
            let (&start, view) = self.views.range(..=va).next_back().filter(|(_, v)| va < v.end)?;
            let delta = view.alias.wrapping_sub(start);
            let same = |at: u64, v: &View| v.section_start == view.section_start && v.alias.wrapping_sub(at) == delta;
            let (mut first, mut last) = (start, view.end);
            while first > lo {
                let Some((&at, prev)) = self.views.range(..first).next_back() else { break };
                if prev.end != first || !same(at, prev) { break; }
                first = at;
            }
            while last < hi {
                let Some(next) = self.views.get(&last) else { break };
                if !same(last, next) { break; }
                last = next.end;
            }
            Some((first.max(lo), last.min(hi)))
        }

        #[cfg(test)]
        fn within_mapped_run(&self, va: u64, len: u64) -> bool {
            va.checked_add(len).is_some_and(|end| self.mapped_run(va).is_some_and(|(_, hi)| end <= hi))
        }

        /// Emits every canonical physical section span `(alias_lo, span_len)` backing
        /// `XMemMapPhysicalPages` views that overlap `[va, va + len)`, coalescing
        /// adjacent linear physical spans BEFORE counting against `MAX_ALIAS_SPANS`.
        /// Returns `false` if `[va, va + len)` overflows or exceeds `MAX_ALIAS_SPANS`.
        #[cfg_attr(not(any(windows, test)), allow(dead_code))]
        pub(super) fn alias_spans(&self, va: u64, len: u64, emit: &mut impl FnMut(u64, u64)) -> bool {
            const MAX_ALIAS_SPANS: usize = 2048;
            if len == 0 {
                return true;
            }
            let Some(end) = va.checked_add(len) else {
                return false;
            };
            let first = self
                .views
                .range(..=va)
                .next_back()
                .filter(|(_, v)| va < v.end)
                .map(|(&s, _)| s);
            let mut emitted = 0usize;
            let mut pending: Option<(u64, u64)> = None;
            for (&start, v) in self.views.range(first.unwrap_or(va)..end) {
                let lo = va.max(start);
                let hi = end.min(v.end);
                if hi > lo {
                    let Some(alias_lo) = v.alias.checked_add(lo - start) else {
                        return false;
                    };
                    let span_len = hi - lo;
                    let Some(alias_end) = alias_lo.checked_add(span_len) else {
                        return false;
                    };
                    match pending {
                        Some((cur_lo, cur_end)) if cur_end == alias_lo => {
                            pending = Some((cur_lo, alias_end));
                        }
                        Some((cur_lo, cur_end)) => {
                            emitted += 1;
                            if emitted > MAX_ALIAS_SPANS {
                                return false;
                            }
                            emit(cur_lo, cur_end - cur_lo);
                            pending = Some((alias_lo, alias_end));
                        }
                        None => {
                            pending = Some((alias_lo, alias_end));
                        }
                    }
                }
            }
            if let Some((cur_lo, cur_end)) = pending {
                emitted += 1;
                if emitted > MAX_ALIAS_SPANS {
                    return false;
                }
                emit(cur_lo, cur_end - cur_lo);
            }
            true
        }

        /// Emits canonical physical section spans for `[va, va + len)` AND reports
        /// whether `[va, va + len)` is alias/remappable (`true`) vs `TitleRange::Direct` (`false`).
        /// Returns `None` on arithmetic overflow or `MAX_ALIAS_SPANS` overflow.
        #[cfg_attr(not(any(windows, test)), allow(dead_code))]
        pub(super) fn alias_spans_with_class(
            &self,
            va: u64,
            len: u64,
            emit: &mut impl FnMut(u64, u64),
        ) -> Option<bool> {
            let mut any_view = false;
            if !self.alias_spans(va, len, &mut |a, l| {
                any_view = true;
                emit(a, l);
            }) {
                return None;
            }
            if any_view {
                return Some(true);
            }
            Some(!matches!(self.resolve(va, len), TitleRange::Direct { .. }))
        }

        fn resolve(&self, va: u64, len: u64) -> TitleRange {
            let r = self;
            let Some(end) = va.checked_add(len) else { return TitleRange::Remappable };
            if !r.releasing.is_empty()
                && r.releasing.range(..end).next_back().is_some_and(|(_, &(stop, _))| va < stop)
            {
                return TitleRange::Host;
            }
            if !r.views.is_empty()
                && let Some((&start, v)) = r.views.range(..=va).next_back().filter(|(_, v)| va < v.end)
            {
                let address = v.alias + va - start;
                let mut through = v.end;
                // Scatter mappings may be adjacent views of consecutive pages.
                while through < end {
                    let Some(next) = r.views.get(&through) else { break };
                    if next.section_start != v.section_start || next.alias != address + through - va {
                        break;
                    }
                    through = next.end;
                }
                return if end <= through {
                    TitleRange::Alias { address, start: v.section_start, end: v.section_end }
                } else if let Some(run) = r.mapped_run(va) && end <= run.1 {
                    guest_window(va, end, run, guest_wrap_max_bytes())
                        .map_or(TitleRange::Remappable, |(start, end)| TitleRange::Guest { start, end })
                } else {
                    TitleRange::Remappable
                };
            }

            if !r.reservations.is_empty()
                && let Some((&start, &(stop, remappable))) = r.reservations.range(..=va).next_back().filter(|(_, (stop, _))| va < *stop)
            {
                if remappable || end > stop || (!r.views.is_empty() && r.views.range(va..end).next().is_some()) {
                    return TitleRange::Remappable;
                }
                return TitleRange::Direct { start, end: stop };
            }
            if va < TITLE_FLOOR {
                return TitleRange::Host;
            }

            // Keep opportunistic larger wrappers away from neighbouring xmem
            // ranges, even if the guest memory there happens to be committed.
            let mut lo = TITLE_FLOOR;
            if !r.views.is_empty() {
                lo = lo.max(r.views.range(..va).next_back().map_or(TITLE_FLOOR, |(_, v)| v.end));
            }
            if !r.reservations.is_empty() {
                lo = lo.max(r.reservations.range(..va).next_back().map_or(TITLE_FLOOR, |(_, (stop, _))| *stop));
            }
            if !r.releasing.is_empty() {
                lo = lo.max(r.releasing.range(..va).next_back().map_or(TITLE_FLOOR, |(_, &(stop, _))| stop));
            }
            let mut hi = u64::MAX;
            if !r.views.is_empty() {
                hi = hi.min(r.views.range(va..).next().map_or(u64::MAX, |(&start, _)| start));
            }
            if !r.reservations.is_empty() {
                hi = hi.min(r.reservations.range(va..).next().map_or(u64::MAX, |(&start, _)| start));
            }
            if !r.releasing.is_empty() {
                hi = hi.min(r.releasing.range(va..).next().map_or(u64::MAX, |(&start, _)| start));
            }
            if end > hi {
                TitleRange::Remappable
            } else {
                TitleRange::Direct { start: lo, end: hi }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const PAGE: u64 = 1 << 16;

        /// The decommit scenario and its mutant move the process's
        /// provenance epoch, or rely on it standing still.
        static EPOCH_MOVERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

        /// What one encoder plans for a store to private title memory
        /// before and after a decommit publishes its release marker
        /// (`publish`) mid-encoder: the same command, plan and wrapper (a
        /// stable wrapper naming the bytes is taken as given; the registry
        /// half of `MetalBackend::sole_gpu_name` is asked). Returns the wave
        /// decision before, the sole-name cache's answer after, the
        /// decision through the encoder's access memo after, the decision of
        /// a fresh list after, and the memo's collects.
        fn decommit_mid_encoder(publish: fn(&mut Registry, u64, u64)) -> (super::super::metal_ccs_hazards::WaveDecision, bool, super::super::metal_ccs_hazards::WaveDecision, super::super::metal_ccs_hazards::WaveDecision, u64) {
            use super::super::metal_ccs_hazards::{DispatchAccess, decision_after_unrelated_read, sole_store};
            use super::super::metal_compute_encode_v2::{self as v2, Mode};
            use super::super::metal_fast_plan::PtrMemo;
            let va = TITLE_FLOOR + 4 * PAGE;
            let gpu = 0x7_0000;
            let key = [gpu, gpu + PAGE, va, va + PAGE];
            let mut registry = Registry::default();
            registry.reservations.insert(va, (va + 4 * PAGE, false));
            // One title compute encoder under `VICTORY_METAL_COMPUTE_ENCODE_V2=1`.
            v2::begin_for_test();
            let mut memo = PtrMemo::<DispatchAccess>::sorted();
            let command = [0u8; 64];
            let sole = |registry: &Registry| v2::sole_name_under(Mode::On, key, || registry.private(va, PAGE));
            let list = |registry: &Registry| sole_store((gpu, PAGE), (va, PAGE), |_, _| sole(registry));
            let before = decision_after_unrelated_read(memo.get_or_insert_with(&command, || list(&registry)));
            // The decommit's marker; the submit thread is still encoding.
            publish(&mut registry, va, va + PAGE);
            assert!(!registry.private(va, PAGE), "a release marker ends privacy");
            let cached = sole(&registry);
            let memoized = decision_after_unrelated_read(memo.get_or_insert_with(&command, || list(&registry)));
            let fresh = decision_after_unrelated_read(&sole_store((gpu, PAGE), (va, PAGE), |_, _| registry.private(va, PAGE)));
            (before, cached, memoized, fresh, memo.computed)
        }

        /// W12-244b Astra Max P1: a decommit's release marker published in
        /// the middle of a compute encoder moves the provenance epoch, so
        /// the sole-name cache asks again and the access memo collects
        /// again: the store waits behind a barrier, as a fresh plan has it.
        #[test]
        fn decommit_marker_mid_encoder_invalidates_v2_caches() {
            use super::super::metal_ccs_hazards::WaveDecision;
            let _movers = EPOCH_MOVERS.lock().unwrap_or_else(|e| e.into_inner());
            let (before, cached, memoized, fresh, computed) = decommit_mid_encoder(publish_releasing);
            assert_eq!(before, WaveDecision::Concurrent, "proven sole: the store runs beside the read");
            assert_eq!(fresh, WaveDecision::Barrier);
            assert!(!cached, "the sole-name cache asked again");
            assert_eq!(memoized, fresh, "the access memo collected again");
            assert_eq!(computed, 2);
        }

        /// The mutant: the same marker without the generation bump. Both
        /// caches keep the proof the marker ended and plan the store
        /// concurrently, which the test above refuses.
        #[test]
        fn decommit_marker_without_the_epoch_bump_is_caught() {
            use super::super::metal_ccs_hazards::WaveDecision;
            let _movers = EPOCH_MOVERS.lock().unwrap_or_else(|e| e.into_inner());
            let unbumped = |r: &mut Registry, base: u64, end: u64| {
                let marker = r.releasing.entry(base).or_insert((end, 0));
                marker.0 = marker.0.max(end);
                marker.1 += 1;
            };
            let (before, cached, memoized, fresh, computed) = decommit_mid_encoder(unbumped);
            assert_eq!((before, fresh), (WaveDecision::Concurrent, WaveDecision::Barrier));
            assert!(cached, "the mutant's sole-name cache keeps the ended proof");
            assert_eq!(memoized, WaveDecision::Concurrent, "the mutant's memo plans the stale list");
            assert_eq!(computed, 1);
        }

        #[test]
        fn linear_alias_extent_follows_consecutive_section_pages_only() {
            let va = TITLE_FLOOR + 16 * PAGE;
            let section = 1 << 40;
            let mut registry = Registry::default();
            let view = |page: u64, alias_page: u64, section_start| View {
                end: va + (page + 1) * PAGE,
                alias: section_start + alias_page * PAGE,
                section_start,
                section_end: section_start + 64 * PAGE,
            };
            // Pages 0..4 map section pages 10..14, page 4 jumps to section
            // page 30, page 5 is another section, page 7 follows page 4's
            // run but leaves a hole at page 6.
            for page in 0..4 { registry.insert_view(va + page * PAGE, view(page, 10 + page, section)); }
            registry.insert_view(va + 4 * PAGE, view(4, 30, section));
            registry.insert_view(va + 5 * PAGE, view(5, 31, section + (1 << 30)));
            registry.insert_view(va + 7 * PAGE, view(7, 33, section));
            let all = (0, u64::MAX);
            assert_eq!(registry.linear_extent(va + 2 * PAGE + 7, all.0, all.1), Some((va, va + 4 * PAGE)));
            assert_eq!(registry.linear_extent(va + 4 * PAGE, all.0, all.1), Some((va + 4 * PAGE, va + 5 * PAGE)));
            assert_eq!(registry.linear_extent(va + 5 * PAGE, all.0, all.1), Some((va + 5 * PAGE, va + 6 * PAGE)));
            assert_eq!(registry.linear_extent(va + 7 * PAGE, all.0, all.1), Some((va + 7 * PAGE, va + 8 * PAGE)));
            assert_eq!(registry.linear_extent(va + 6 * PAGE, all.0, all.1), None);
            // Clamped to the bounds asked for.
            assert_eq!(registry.linear_extent(va + 2 * PAGE, va + PAGE + 5, va + 3 * PAGE), Some((va + PAGE + 5, va + 3 * PAGE)));
        }

        #[test]
        fn repeated_provenance_lookup_observes_remap_and_request_length() {
            let va = TITLE_FLOOR + 2 * PAGE;
            let alias = 1 << 40;
            let mut registry = Registry::default();
            registry.reservations.insert(va, (va + 2 * PAGE, true));
            let map = |registry: &mut Registry, alias| registry.insert_view(va, View {
                end: va + PAGE,
                alias,
                section_start: alias,
                section_end: alias + PAGE,
            });
            map(&mut registry, alias);
            let registry = RwLock::new(registry);
            let generation = AtomicU64::new(0);
            let recent = RecentResolution::default();
            let resolve = |len| recent.resolve(&registry, &generation, va, len);

            let first = TitleRange::Alias { address: alias, start: alias, end: alias + PAGE };
            assert_eq!(resolve(PAGE), first);
            assert_eq!(resolve(PAGE), first);
            assert_eq!(resolve(2 * PAGE), TitleRange::Remappable);
            assert_eq!(resolve(PAGE), first);
            {
                let mut registry = registry.write().unwrap();
                registry.remove_view(va);
                generation.fetch_add(1, Ordering::Release);
            }
            assert_eq!(resolve(PAGE), TitleRange::Remappable);
            {
                let mut registry = registry.write().unwrap();
                map(&mut registry, alias + PAGE);
                generation.fetch_add(1, Ordering::Release);
            }
            assert_eq!(resolve(PAGE), TitleRange::Alias {
                address: alias + PAGE, start: alias + PAGE, end: alias + 2 * PAGE,
            });
        }

        #[test]
        fn recorded_root_retries_a_valid_alias_remap_but_nulls_a_released_range() {
            use crate::backend::metal_guest_args::{RootRefresh, patch_root, resolve_root_after_change, root_refresh};

            let va = TITLE_FLOOR + 2 * PAGE;
            let alias = 1 << 40;
            let next_alias = alias + 4 * PAGE;
            let len = 2 * PAGE;
            let mut registry = Registry::default();
            registry.reservations.insert(va, (va + len, true));
            registry.insert_view(va, View { end: va + PAGE, alias, section_start: alias, section_end: alias + 3 * PAGE });
            registry.insert_view(va + PAGE, View { end: va + len, alias: alias + 2 * PAGE, section_start: alias, section_end: alias + 3 * PAGE });
            let registry = RwLock::new(registry);
            let generation = AtomicU64::new(0);
            let recent = RecentResolution::default();
            let resolve = || recent.resolve(&registry, &generation, va, len);
            let version = || generation.load(Ordering::Acquire);
            let recorded = resolve();
            assert!(matches!(recorded, TitleRange::Guest { .. }));

            let mut change_mapping = true;
            let rebound = resolve_root_after_change(version, || {
                let observed = resolve();
                if std::mem::take(&mut change_mapping) {
                    let mut state = registry.write().unwrap();
                    state.remove_view(va);
                    state.remove_view(va + PAGE);
                    state.insert_view(va, View { end: va + len, alias: next_alias, section_start: next_alias, section_end: next_alias + len });
                    generation.fetch_add(1, Ordering::Release);
                }
                (resolve() == observed).then_some(observed)
            });
            assert_eq!(rebound, Some(TitleRange::Alias { address: next_alias, start: next_alias, end: next_alias + len }));

            // The successfully re-resolved root keeps its recorded extent
            // and patches only its own table entry with the new GPU binding.
            let new_gpu = 0x2000_0000;
            let mut top = [0xaa; 16];
            let mut tables = [(0, (0x1000_0000, len)), (8, (0x3000_0000, PAGE))];
            assert!(patch_root(&mut top, &mut tables, 0, true, new_gpu, (new_gpu, len)));
            assert_eq!(tables, [(0, (new_gpu, len)), (8, (0x3000_0000, PAGE))]);
            assert_eq!(top, [0xaa; 16]);

            let mut release_mapping = true;
            let released = resolve_root_after_change(version, || {
                let observed = resolve();
                if std::mem::take(&mut release_mapping) {
                    registry.write().unwrap().remove_view(va);
                    generation.fetch_add(1, Ordering::Release);
                }
                (resolve() == observed && observed != TitleRange::Remappable).then_some(observed)
            });
            assert_eq!(released, None);
            assert_eq!(root_refresh(false, false, true, true), RootRefresh::Null);
            assert!(patch_root(&mut top, &mut tables, 0, true, 0, (0, 0)));
            assert_eq!(tables, [(0, (0, 0)), (8, (0x3000_0000, PAGE))]);
        }

        /// Astra P1: an unregistered high-address range resolves `Direct`
        /// (a wrapper over it may be cached and pass `stable_names`), yet the
        /// title may map one writable section at two such addresses. Only a
        /// registered non-remappable reservation, whole and free of views and
        /// releases, proves private bytes.
        #[test]
        fn only_registered_private_reservations_prove_unaliased_backing() {
            let mut r = Registry::default();
            let high = TITLE_FLOOR + 64 * PAGE;
            // Two unregistered views of one section: both Direct, neither private.
            for va in [high, high + 16 * PAGE] {
                assert!(matches!(r.resolve(va, PAGE), TitleRange::Direct { .. }));
                assert!(!r.private(va, PAGE));
            }
            // A registered non-remappable reservation is.
            let base = TITLE_FLOOR + 4 * PAGE;
            r.reservations.insert(base, (base + 4 * PAGE, false));
            assert!(r.private(base, PAGE));
            assert!(r.private(base + PAGE, 3 * PAGE));
            assert!(!r.private(base, 0));
            // Past its end, remappable, with a view inside, or releasing: not.
            assert!(!r.private(base + 3 * PAGE, 2 * PAGE));
            let remap = TITLE_FLOOR + 32 * PAGE;
            r.reservations.insert(remap, (remap + 2 * PAGE, true));
            assert!(!r.private(remap, PAGE));
            r.insert_view(base + 2 * PAGE, View {
                end: base + 3 * PAGE,
                alias: 1 << 40,
                section_start: 1 << 40,
                section_end: (1 << 40) + PAGE,
            });
            assert!(!r.private(base + 2 * PAGE, PAGE));
            assert!(!r.private(base + PAGE, 2 * PAGE));
            assert!(r.private(base, PAGE));
            r.releasing.insert(base, (base + PAGE, 1));
            assert!(!r.private(base, PAGE));
        }

        #[test]
        fn releasing_reservations_cannot_be_wrapped_by_high_address_fallback() {
            let mut r = Registry::default();
            let base = TITLE_FLOOR + 3 * PAGE;
            r.releasing.insert(base, (base + PAGE, 1));
            assert_eq!(r.resolve(base, PAGE), TitleRange::Host);
            assert_eq!(r.resolve(base - PAGE, PAGE), TitleRange::Direct { start: TITLE_FLOOR, end: base });
            r.reservations.insert(base, (base + PAGE, false));
            assert_eq!(r.resolve(base, PAGE), TitleRange::Host);
            r.releasing.remove(&base);
            assert_eq!(r.resolve(base, PAGE), TitleRange::Direct { start: base, end: base + PAGE });
        }

        #[test]
        fn an_alias_page_answers_as_resolve_inside_it() {
            let mut r = Registry::default();
            let va = TITLE_FLOOR + 32 * PAGE;
            let section = 1 << 40;
            let view = |page: u64, alias_page: u64| View {
                end: va + (page + 1) * PAGE,
                alias: section + alias_page * PAGE,
                section_start: section,
                section_end: section + 64 * PAGE,
            };
            r.insert_view(va, view(0, 5));
            r.insert_view(va + PAGE, view(1, 9));
            let page = r.alias_page(va + 100).unwrap();
            assert_eq!((page.start, page.end), (va, va + PAGE));
            // Every range inside the page: the same answer as resolve.
            for (at, len) in [(va, 1), (va + 100, 256), (va + PAGE - 16, 16), (va, PAGE)] {
                let TitleRange::Alias { address, start, end } = r.resolve(at, len) else { panic!("{at:#x}") };
                assert_eq!(page.alias_of(at, len), Some(address));
                assert_eq!((start, end), (page.section_start, page.section_end));
            }
            // Past the page: not its answer (resolve may still join views).
            assert_eq!(page.alias_of(va + PAGE - 16, 32), None);
            assert_eq!(page.alias_of(va - 1, 2), None);
            // A release in progress anywhere over the page refuses it, before or inside.
            r.releasing.insert(va + PAGE + 512, (va + 2 * PAGE, 1));
            assert!(r.alias_page(va + PAGE).is_none());
            assert_eq!(r.resolve(va + PAGE + 1024, 16), TitleRange::Host);
            assert!(r.alias_page(va).is_some());
            r.releasing.insert(va - PAGE, (va + 1, 1));
            assert!(r.alias_page(va + 200).is_none());
            assert_eq!(r.resolve(va, 1), TitleRange::Host);
            // A marker ending at the page's start leaves it.
            r.releasing.remove(&(va - PAGE));
            r.releasing.insert(va - PAGE, (va, 1));
            assert!(r.alias_page(va + 200).is_some());
            // No view: no page.
            assert!(r.alias_page(va + 4 * PAGE).is_none());
        }

        #[test]
        fn reserved_tells_a_reservations_direct_from_an_open_one() {
            let mut r = Registry::default();
            let base = TITLE_FLOOR + 8 * PAGE;
            r.reservations.insert(base, (base + 2 * PAGE, false));
            r.reservations.insert(base + 4 * PAGE, (base + 5 * PAGE, true));
            assert_eq!(r.resolve(base, PAGE), TitleRange::Direct { start: base, end: base + 2 * PAGE });
            assert!(r.reserved(base) && r.reserved(base + 2 * PAGE - 1));
            // Open: Direct between registered ranges, no reservation of its own.
            assert_eq!(r.resolve(base + 2 * PAGE, PAGE), TitleRange::Direct { start: base + 2 * PAGE, end: base + 4 * PAGE });
            assert!(!r.reserved(base + 2 * PAGE) && !r.reserved(base - 1));
            // A remappable reservation is never the reserved kind.
            assert!(!r.reserved(base + 4 * PAGE));
        }

        #[test]
        fn resolver_checks_whole_ranges_and_scatter_contiguity() {
            let mut r = Registry::default();
            let low = 0x10000;
            let guest = TITLE_FLOOR;
            let alias = 1 << 40;
            r.reservations.insert(low + PAGE, (low + 3 * PAGE, false));
            r.reservations.insert(guest, (guest + 4 * PAGE, true));
            assert_eq!(r.resolve(low, PAGE), TitleRange::Host);
            assert_eq!(r.resolve(low + PAGE, 2 * PAGE), TitleRange::Direct { start: low + PAGE, end: low + 3 * PAGE });
            assert_eq!(r.resolve(low + 2 * PAGE, 2 * PAGE), TitleRange::Remappable);
            assert_eq!(r.resolve(guest, PAGE), TitleRange::Remappable);
            for i in 0..2 {
                r.insert_view(guest + i * PAGE, View {
                    end: guest + (i + 1) * PAGE,
                    alias: alias + i * PAGE,
                    section_start: alias,
                    section_end: alias + 4 * PAGE,
                });
            }
            assert_eq!(r.resolve(guest, 2 * PAGE), TitleRange::Alias { address: alias, start: alias, end: alias + 4 * PAGE });
            r.views.get_mut(&(guest + PAGE)).unwrap().alias += PAGE;
            let wrapped = TitleRange::Guest { start: guest, end: guest + 2 * PAGE };
            assert_eq!(r.resolve(guest, 2 * PAGE), wrapped);
            assert_eq!(r.resolve(guest + PAGE + 4, PAGE - 4), TitleRange::Alias { address: alias + 2 * PAGE + 4, start: alias, end: alias + 4 * PAGE });
            r.remove_view(guest);
            assert_eq!(r.resolve(guest, PAGE), TitleRange::Remappable);
        }

        /// L4-AQ `skip_overlap`: a deferred CPU write through one view of a
        /// physical page and a TLAS table read through another view of it
        /// meet, through the registry's canonical spans; by guest address
        /// alone they would not.
        #[test]
        fn skip_overlap_sees_a_dual_va_write() {
            use super::super::metal_rt_ordered_settle::{Bytes, Overlap, PendingWrites, ReadSet};
            let mut r = Registry::default();
            let (va1, va2, section) = (TITLE_FLOOR, TITLE_FLOOR + 16 * PAGE, 1u64 << 40);
            for va in [va1, va2] {
                r.insert_view(va, View { end: va + PAGE, alias: section + 2 * PAGE, section_start: section, section_end: section + 4 * PAGE });
            }
            let mut canon = |va: u64, len: u64, emit: &mut dyn FnMut(u64, u64)| r.alias_spans(va, len, &mut |lo, n| emit(lo, n));
            // A deferred copy of two descriptors to va1 rides on running buffer 5;
            // the run reads its instance table (2 descriptors) at va2.
            let pending = PendingWrites::new();
            pending.attached(5, Bytes { start: va1 + 0x40, end: va1 + 0xc0 }, 0);
            let reads = ReadSet { reads: vec![Bytes { start: va2 + 0x40, end: va2 + 0xc0 }], tables: Vec::new() };
            assert_eq!(pending.overlap(&mut || Some(reads.clone()), 0, &mut canon), Overlap::Known(5));
            let mut plain = |_: u64, _: u64, _: &mut dyn FnMut(u64, u64)| true;
            assert_eq!(pending.overlap(&mut || Some(reads.clone()), 0, &mut plain), Overlap::Known(0));
        }

        #[test]
        fn alias_spans_canonicalizes_dual_va_and_scattered_views() {
            let mut r = Registry::default();
            let va1 = TITLE_FLOOR;
            let va2 = TITLE_FLOOR + 16 * PAGE;
            let section = 1u64 << 40;
            // Map scattered physical pages (page 0 and page 2) at va1, and page 2 again at va2.
            r.insert_view(va1, View {
                end: va1 + PAGE,
                alias: section,
                section_start: section,
                section_end: section + 4 * PAGE,
            });
            r.insert_view(va1 + PAGE, View {
                end: va1 + 2 * PAGE,
                alias: section + 2 * PAGE,
                section_start: section,
                section_end: section + 4 * PAGE,
            });
            r.insert_view(va2, View {
                end: va2 + PAGE,
                alias: section + 2 * PAGE,
                section_start: section,
                section_end: section + 4 * PAGE,
            });

            // A 2-page scattered range at va1 emits both physical section spans.
            let mut w_spans = Vec::new();
            assert!(r.alias_spans(va1 + 0x100, 2 * PAGE - 0x200, &mut |a, l| w_spans.push((a, l))));
            assert_eq!(
                w_spans,
                vec![
                    (section + 0x100, PAGE - 0x100),
                    (section + 2 * PAGE, PAGE - 0x100),
                ]
            );

            // A 4-byte read via dual-VA alias va2 emits the exact canonical physical span inside page 2.
            let mut r_spans = Vec::new();
            assert!(r.alias_spans(va2 + 0x40, 4, &mut |a, l| r_spans.push((a, l))));
            assert_eq!(r_spans, vec![(section + 2 * PAGE + 0x40, 4)]);

            // Wire directly into GpuWriteTracker: write via va1 MUST taint read via va2.
            let mut tracker = super::super::metal_depth_uav_scope::GpuWriteTracker::default();
            tracker.record_submission_range_with_aliases(va1 + 0x100, Some(2 * PAGE - 0x200), Some(&w_spans));
            assert!(tracker.overlaps_with_aliases(va2 + 0x40, 4, 0, Some(&r_spans)));
        }

        #[test]
        fn alias_spans_coalesces_3000_contiguous_pages_into_one_span() {
            let mut r = Registry::default();
            let va_base = TITLE_FLOOR;
            let section = 1u64 << 40;
            let pages = 3000u64;
            for i in 0..pages {
                r.insert_view(va_base + i * PAGE, View {
                    end: va_base + (i + 1) * PAGE,
                    alias: section + i * PAGE,
                    section_start: section,
                    section_end: section + pages * PAGE,
                });
            }
            let mut spans = Vec::new();
            assert!(
                r.alias_spans(va_base, pages * PAGE, &mut |a, l| spans.push((a, l))),
                "3,000 contiguous 64 KiB XMem pages MUST coalesce without hitting MAX_ALIAS_SPANS"
            );
            assert_eq!(spans, vec![(section, pages * PAGE)]);

            // Partial sub-range spanning all 3,000 pages also coalesces to 1 exact span.
            spans.clear();
            assert!(r.alias_spans(va_base + 0x200, pages * PAGE - 0x500, &mut |a, l| spans.push((a, l))));
            assert_eq!(spans, vec![(section + 0x200, pages * PAGE - 0x500)]);
        }

        #[test]
        fn scattered_alias_overflow_sets_alias_unbounded_without_poisoning_direct_cbv() {
            let mut r = Registry::default();
            let va_scatter = TITLE_FLOOR;
            let section = 1u64 << 40;
            let pages = 2100u64;
            // Disjoint physical pages (stride = 2 * PAGE) cannot coalesce -> > 2048 spans.
            for i in 0..pages {
                r.insert_view(va_scatter + i * PAGE, View {
                    end: va_scatter + (i + 1) * PAGE,
                    alias: section + (i * 2) * PAGE,
                    section_start: section,
                    section_end: section + (pages * 2) * PAGE,
                });
            }
            // Separate alias view (single page), private non-remappable Direct reservation,
            // and a remappable reservation.
            let va_other_alias = TITLE_FLOOR + 5000 * PAGE;
            r.insert_view(va_other_alias, View {
                end: va_other_alias + PAGE,
                alias: section + 9000 * PAGE,
                section_start: section,
                section_end: section + 9001 * PAGE,
            });
            let va_direct = TITLE_FLOOR + 6000 * PAGE;
            r.reservations.insert(va_direct, (va_direct + 4 * PAGE, false));
            let va_remappable = TITLE_FLOOR + 7000 * PAGE;
            r.reservations.insert(va_remappable, (va_remappable + 4 * PAGE, true));

            let mut w_spans = Vec::new();
            let ok = r.alias_spans(va_scatter, pages * PAGE, &mut |a, l| w_spans.push((a, l)));
            assert!(!ok, "2,100 disjoint scattered pages MUST exceed MAX_ALIAS_SPANS");

            let mut tracker = super::super::metal_depth_uav_scope::GpuWriteTracker::default();
            tracker.record_range_with_aliases(va_scatter, Some(pages * PAGE), None);
            assert!(
                !tracker.is_unbounded(),
                "scattered alias overflow MUST NOT poison global unbounded"
            );
            assert!(
                tracker.is_alias_unbounded(),
                "scattered alias overflow MUST set alias_unbounded"
            );

            // Private TitleRange::Direct CBV MUST NOT be poisoned by alias_unbounded!
            let mut direct_spans = Vec::new();
            let direct_is_alias = r
                .alias_spans_with_class(va_direct + 0x40, 4, &mut |a, l| direct_spans.push((a, l)))
                .expect("private Direct query succeeds");
            assert!(direct_spans.is_empty());
            assert!(!direct_is_alias);
            assert!(
                !tracker.overlaps_full(va_direct + 0x40, 4, 0, 0, Some(&direct_spans), direct_is_alias),
                "private TitleRange::Direct CBV MUST remain clean under alias_unbounded"
            );

            // Alias view query MUST fail closed under alias_unbounded.
            let mut alias_spans = Vec::new();
            let other_is_alias = r
                .alias_spans_with_class(va_other_alias + 0x40, 4, &mut |a, l| alias_spans.push((a, l)))
                .expect("single alias query succeeds");
            assert!(other_is_alias);
            assert!(
                tracker.overlaps_full(va_other_alias + 0x40, 4, 0, 0, Some(&alias_spans), other_is_alias),
                "TitleRange::Alias query MUST fail closed under alias_unbounded"
            );

            // Remappable reservation query MUST fail closed under alias_unbounded.
            let mut rem_spans = Vec::new();
            let rem_is_alias = r
                .alias_spans_with_class(va_remappable + 0x40, 4, &mut |a, l| rem_spans.push((a, l)))
                .expect("remappable query succeeds");
            assert!(rem_spans.is_empty());
            assert!(rem_is_alias);
            assert!(
                tracker.overlaps_full(va_remappable + 0x40, 4, 0, 0, Some(&rem_spans), rem_is_alias),
                "TitleRange::Remappable query MUST fail closed under alias_unbounded"
            );
        }

        #[test]
        fn holes_are_told_apart_by_why() {
            let mut r = Registry::default();
            let base = TITLE_FLOOR;
            let view = |page: u64| View { end: base + (page + 1) * PAGE, alias: (1 << 40) + page * PAGE, section_start: 1 << 40, section_end: (1 << 40) + 64 * PAGE };
            // A remappable reservation of 16 pages: pages 0..2 and 4 mapped.
            r.reservations.insert(base, (base + 16 * PAGE, true));
            for page in [0, 1, 4] { r.insert_view(base + page * PAGE, view(page)); }
            assert_eq!(r.hole_why(base, PAGE), HoleWhy::Bound, "one mapped page binds");
            assert_eq!(r.hole_why(base + PAGE, 2 * PAGE), HoleWhy::MappedThenHole);
            assert_eq!(r.hole_why(base + 2 * PAGE, PAGE), HoleWhy::HoleAtStart { partly: false });
            assert_eq!(r.hole_why(base + 3 * PAGE, 2 * PAGE), HoleWhy::HoleAtStart { partly: true });
            // Committed memory of a plain reservation, read past its end.
            r.reservations.insert(base + 32 * PAGE, (base + 34 * PAGE, false));
            assert_eq!(r.hole_why(base + 33 * PAGE, 2 * PAGE), HoleWhy::CrossesBoundary);
            assert_eq!(r.hole_why(u64::MAX - 1, 4), HoleWhy::CrossesBoundary);
        }

        #[test]
        fn guest_windows_cover_full_requests_and_split_at_holes() {
            let mut r = Registry::default();
            let guest = TITLE_FLOOR;
            let alias = 1 << 40;
            for i in 0..96 {
                r.insert_view(guest + i * PAGE, View {
                    end: guest + (i + 1) * PAGE,
                    alias: alias + (i % 2) * 2 * PAGE,
                    section_start: alias,
                    section_end: alias + 4 * PAGE,
                });
            }
            let full = TitleRange::Guest { start: guest, end: guest + 3 * GUEST_CHUNK };
            assert_eq!(r.resolve(guest + PAGE, 4 * PAGE), TitleRange::Guest { start: guest, end: guest + GUEST_CHUNK });
            assert_eq!(r.resolve(guest + 31 * PAGE, 3 * PAGE), TitleRange::Guest { start: guest, end: guest + 2 * GUEST_CHUNK });
            assert_eq!(r.resolve(guest, 3 * GUEST_CHUNK), full);
            // Past one chunk, in a run under the cap: the whole run, once.
            assert_eq!(r.resolve(guest + PAGE, 3 * GUEST_CHUNK - PAGE), full);
            assert_eq!(r.resolve(guest + 40 * PAGE, GUEST_CHUNK + PAGE), full);
            let hole = guest + 32 * PAGE;
            r.remove_view(hole);
            assert_eq!(r.resolve(guest + 31 * PAGE, 3 * PAGE), TitleRange::Remappable);
            assert_eq!(r.mapped_run(guest), Some((guest, hole)));
            assert_eq!(r.mapped_run(hole), None);
            let v = View { end: hole + PAGE, alias, section_start: alias, section_end: alias + 4 * PAGE };
            r.insert_view(hole, v);
            assert_eq!(r.mapped_run(guest), Some((guest, guest + 3 * GUEST_CHUNK)));
        }

        #[test]
        fn guest_window_is_bounded_inside_a_long_run() {
            let mib = 1 << 20;
            let run = (TITLE_FLOOR, TITLE_FLOOR + (1 << 30));
            let at = TITLE_FLOOR + 300 * mib;
            let max = GUEST_WRAP_MAX_BYTES;
            assert_eq!(max, 256 * mib);
            // Small requests: their covering grid chunks, never the whole run.
            assert_eq!(guest_window(at + PAGE, at + 2 * PAGE, run, max), Some((at, at + GUEST_CHUNK)));
            assert_eq!(guest_window(at + GUEST_CHUNK - PAGE, at + GUEST_CHUNK + PAGE, run, max), Some((at, at + 2 * GUEST_CHUNK)));
            assert_eq!(guest_window(at + 8, at + GUEST_CHUNK, run, max), Some((at, at + GUEST_CHUNK)));
            // Clamped to the run's ends.
            let tail = (TITLE_FLOOR + PAGE, TITLE_FLOOR + 3 * PAGE);
            assert_eq!(guest_window(tail.0, tail.1, tail, max), Some(tail));
            // Past one chunk: the page-aligned request, not its chunks.
            let (va, end) = (at + PAGE + 8, at + 16 * mib + PAGE);
            assert_eq!(guest_window(va, end, run, max), Some((at + PAGE, at + 16 * mib + PAGE)));
            assert_eq!(guest_window(at + PAGE, at + GUEST_CHUNK + 2 * PAGE, run, max), Some((at + PAGE, at + GUEST_CHUNK + 2 * PAGE)));
            // A long request in a run past the cap: its page-aligned extent.
            let pool = 182_190_208;
            assert_eq!(guest_window(at + 0xff80, at + 0xff80 + pool, run, max),
                Some((at, (at + 0xff80 + pool).next_multiple_of(PAGE))));
            // The 182 MiB scatter pool as its own run: one wrapper for every
            // view of it, whatever offset it starts at.
            let pool_run = (at, (at + pool).next_multiple_of(PAGE));
            for start in [at + 0xff80, at + 40 * mib + 8, pool_run.1 - 3 * mib] {
                assert_eq!(guest_window(start, at + pool, pool_run, max), Some(pool_run));
            }
            // Small views of it still get their chunks.
            assert_eq!(guest_window(at + PAGE, at + 2 * PAGE, pool_run, max), Some((at, at + GUEST_CHUNK)));
            // Exactly the cap, and past it: nothing is wrapped.
            assert_eq!(guest_window(at, at + max, run, max), Some((at, at + max)));
            assert_eq!(guest_window(at, at + max + 4, run, max), None);
            assert_eq!(guest_window(run.0, run.1, run, max), None, "never the whole 1 GiB run");
            // A one-chunk cap still wraps a small request crossing chunks.
            assert_eq!(guest_window(at + GUEST_CHUNK - PAGE, at + GUEST_CHUNK + PAGE, run, GUEST_CHUNK),
                Some((at + GUEST_CHUNK - PAGE, at + GUEST_CHUNK + PAGE)));
            // Outside the run.
            assert_eq!(guest_window(run.1 - PAGE, run.1 + 1, run, max), None);
        }

        #[test]
        fn long_guest_requests_wrap_up_to_the_cap() {
            let mut r = Registry::default();
            let guest = TITLE_FLOOR;
            let alias = 1 << 40;
            let pages = 64 << 20 >> 16;
            for i in 0..pages {
                r.insert_view(guest + i * PAGE, View {
                    end: guest + (i + 1) * PAGE,
                    alias: alias + (i % 2) * 2 * PAGE,
                    section_start: alias,
                    section_end: alias + 4 * PAGE,
                });
            }
            assert_eq!(r.mapped_run(guest), Some((guest, guest + pages * PAGE)));
            assert_eq!(r.resolve(guest + 40 * PAGE, 3 * PAGE),
                TitleRange::Guest { start: guest + GUEST_CHUNK, end: guest + 2 * GUEST_CHUNK });
            // The whole 64 MiB run is under the default cap: one wrapper,
            // for long views from any offset.
            let whole = TitleRange::Guest { start: guest, end: guest + pages * PAGE };
            assert_eq!(r.resolve(guest, pages * PAGE), whole);
            assert_eq!(r.resolve(guest + 300 * PAGE + 4, (pages - 300) * PAGE - 4), whole);
            assert!(r.within_mapped_run(guest, pages * PAGE));
            // Past the run's end: a hole, bound to nothing.
            assert_eq!(r.resolve(guest, pages * PAGE + PAGE), TitleRange::Remappable);
            assert!(!r.within_mapped_run(guest, pages * PAGE + PAGE));
            // Past a smaller cap, inside the run: nothing either.
            assert_eq!(guest_window(guest, guest + pages * PAGE, (guest, guest + pages * PAGE), 16 << 20), None);
        }

        #[test]
        fn scatter_pool_views_resolve_through_views_not_reservations() {
            // xmem registers every XMemMapPhysicalPagesScatter page as an
            // alias view (`map_slice` -> `title_memory_alias_view`). The
            // views branch resolves before the reservation branch, so a pool
            // inside a remappable reservation wraps as one guest range; only
            // a page without a view (a hole) falls through to Remappable.
            let mut r = Registry::default();
            let pool = 0x63a_0000;
            let alias = 1 << 40;
            let pages = 2_781;
            r.reservations.insert(pool & !(GUEST_CHUNK - 1), (pool + (pages + 16) * PAGE, true));
            for i in 0..pages {
                let page = (i * 7919) % pages;
                r.insert_view(pool + i * PAGE, View {
                    end: pool + (i + 1) * PAGE,
                    alias: alias + page * PAGE,
                    section_start: alias,
                    section_end: alias + pages * PAGE,
                });
            }
            let va = 0x639_ff80 + PAGE;
            let len = 182_190_208 - 2 * PAGE;
            assert_eq!(r.resolve(va, len), TitleRange::Guest { start: pool, end: pool + pages * PAGE });
            let hole = pool + pages * PAGE + PAGE;
            assert_eq!(r.resolve(hole, 1_200), TitleRange::Remappable);
            assert!(!r.within_mapped_run(hole, 1_200));
        }

        #[test]
        fn guest_wrap_max_setting_is_clamped() {
            use std::ffi::OsStr;
            assert_eq!(guest_wrap_max_setting(None), GUEST_WRAP_MAX_BYTES);
            assert_eq!(guest_wrap_max_setting(Some(OsStr::new("junk"))), GUEST_WRAP_MAX_BYTES);
            assert_eq!(guest_wrap_max_setting(None), 256 << 20);
            assert_eq!(guest_wrap_max_setting(Some(OsStr::new(" 32 "))), 32 << 20);
            assert_eq!(guest_wrap_max_setting(Some(OsStr::new("512"))), 512 << 20);
            assert_eq!(guest_wrap_max_setting(Some(OsStr::new("0"))), GUEST_CHUNK);
            assert_eq!(guest_wrap_max_setting(Some(OsStr::new("100000"))), GUEST_WRAP_MAX_LIMIT);
        }

        #[test]
        fn direct_window_matches_resolve_across_reservations_and_obstacles() {
            let mut r = Registry::default();
            // Host memory (< TITLE_FLOOR) without reservation is Host, not Direct.
            assert_eq!(r.direct_window(0x10_0000), None);
            // Low-VA non-remappable reservation IS Direct.
            r.reservations.insert(0x20_0000, (0x80_0000, false));
            let (lo, hi) = r.direct_window(0x25_1000).expect("direct reservation window");
            assert!(lo <= 0x25_1000 && hi >= 0x26_0000);
            assert!(matches!(r.resolve(0x25_1000, 4096), TitleRange::Direct { .. }));

            // Remappable reservation is NOT Direct.
            r.reservations.insert(0x90_0000, (0xd0_0000, true));
            assert_eq!(r.direct_window(0x95_0000), None);

            // Opportunistic high-VA Direct is clamped to <= 16 MiB and stops at views/releasing.
            let high = TITLE_FLOOR + 0x100_0000;
            r.insert_view(high + 0x30_0000, View {
                end: high + 0x40_0000,
                alias: 1 << 40,
                section_start: 1 << 40,
                section_end: (1 << 40) + 0x40_0000,
            });
            let (h_lo, h_hi) = r.direct_window(high + 0x10_0000).expect("opportunistic direct");
            assert!(h_hi - h_lo <= 16 << 20);
            assert!(h_hi <= high + 0x30_0000, "window stops before alias view");
            assert!(matches!(r.resolve(high + 0x10_0000, 8192), TitleRange::Direct { .. }));
            assert_eq!(r.direct_window(high + 0x30_0000), None, "alias view is not direct");

            // Releasing marker blocks direct_window on overlapping page.
            r.releasing.insert(high + 0x10_0000, (high + 0x11_0000, 1));
            assert_eq!(r.direct_window(high + 0x10_4000), None);
        }

        #[test]
        fn seqlock_fast_recent_resolution_observes_mutations_and_scales_concurrently() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering as AOrd};
            use super::super::metal_slotranges_resolve_fast::Mode;

            let mem = Arc::new(BenchTitleMemory::new());
            let base = TITLE_FLOOR + 16 * PAGE;
            let alias = 1u64 << 40;
            mem.insert_reservation(base, 32 * PAGE, true);
            for i in 0..16u64 {
                mem.insert_alias_view(base + i * PAGE, PAGE, alias, 32 * PAGE, i * PAGE);
            }
            assert_eq!(mem.seq() & 1, 0, "seq must be even when quiescent");

            let recent = BenchRecentResolution::new();
            for mode in [Mode::Off, Mode::Resolve, Mode::All, Mode::Shadow] {
                for i in 0..16u64 {
                    let va = base + i * PAGE;
                    let expected = BenchTitleRange::Alias {
                        address: alias + i * PAGE,
                        start: alias,
                        end: alias + 32 * PAGE,
                    };
                    assert_eq!(mem.resolve(&recent, va, PAGE, mode), expected);
                    assert_eq!(mem.resolve(&recent, va, PAGE, mode), expected);
                }
            }

            // Same `va`, different `len` colliding in the same TLS set: must distinguish by `len`.
            let va_len_test = base + 15 * PAGE;
            let set1 = fast_set_index(va_len_test, PAGE);
            let colliding_len = (2..=256u64)
                .map(|p| p * PAGE)
                .find(|&l| fast_set_index(va_len_test, l) == set1)
                .expect("pigeonhole guarantees a same-set length");
            assert_eq!(
                mem.resolve(&recent, va_len_test, PAGE, Mode::Resolve),
                BenchTitleRange::Alias {
                    address: alias + 15 * PAGE,
                    start: alias,
                    end: alias + 32 * PAGE,
                }
            );
            assert_eq!(
                mem.resolve(&recent, va_len_test, colliding_len, Mode::Resolve),
                BenchTitleRange::Remappable
            );

            // Mutation invalidates cached entries immediately.
            let va0 = base;
            mem.remove_alias_view(va0);
            assert_eq!(mem.seq() & 1, 0);
            assert_eq!(mem.resolve(&recent, va0, PAGE, Mode::Resolve), BenchTitleRange::Remappable);
            mem.insert_alias_view(va0, PAGE, alias + (1 << 30), 32 * PAGE, 0);
            assert_eq!(
                mem.resolve(&recent, va0, PAGE, Mode::Resolve),
                BenchTitleRange::Alias {
                    address: alias + (1 << 30),
                    start: alias + (1 << 30),
                    end: alias + (1 << 30) + 32 * PAGE,
                }
            );

            // Multi-threaded linearizability stress: 4 readers + 1 writer toggling views.
            let stop = Arc::new(AtomicBool::new(false));
            let start = Arc::new(std::sync::Barrier::new(5));
            let target_va = base + PAGE;
            let alt_alias = alias + (2 << 30);
            let mut readers = Vec::new();
            for _ in 0..4 {
                let mem_r = Arc::clone(&mem);
                let stop_r = Arc::clone(&stop);
                let start_r = Arc::clone(&start);
                readers.push(std::thread::spawn(move || {
                    let tls = BenchRecentResolution::new();
                    start_r.wait();
                    let mut reads = 0u64;
                    while !stop_r.load(AOrd::Relaxed) || reads == 0 {
                        let got = mem_r.resolve(&tls, target_va, PAGE, Mode::Resolve);
                        assert!(
                            got == BenchTitleRange::Remappable
                                || got == BenchTitleRange::Alias {
                                    address: alias + PAGE,
                                    start: alias,
                                    end: alias + 32 * PAGE,
                                }
                                || got == BenchTitleRange::Alias {
                                    address: alt_alias + PAGE,
                                    start: alt_alias,
                                    end: alt_alias + 32 * PAGE,
                                },
                            "unexpected torn TitleRange: {got:?}"
                        );
                        reads += 1;
                    }
                    reads
                }));
            }
            start.wait();
            for step in 0..2000u64 {
                match step % 3 {
                    0 => mem.remove_alias_view(target_va),
                    1 => mem.insert_alias_view(target_va, PAGE, alt_alias, 32 * PAGE, PAGE),
                    _ => mem.insert_alias_view(target_va, PAGE, alias, 32 * PAGE, PAGE),
                }
            }
            stop.store(true, AOrd::Relaxed);
            for h in readers {
                assert!(h.join().unwrap() > 0);
            }
            assert_eq!(mem.seq() & 1, 0, "seq must end even");
        }

        #[test]
        fn seqlock_fast_recent_resolution_second_way_copied_response() {
            use super::super::metal_slotranges_resolve_fast::Mode;

            let mem = BenchTitleMemory::new();
            let base = TITLE_FLOOR + 64 * PAGE;
            let alias = 1u64 << 40;
            mem.insert_reservation(base, 512 * PAGE, true);

            let va_a = base;
            let set_idx = fast_set_index(va_a, PAGE);
            let idx_b = (1..512u64)
                .find(|&i| fast_set_index(base + i * PAGE, PAGE) == set_idx)
                .expect("pigeonhole guarantees a same-set second VA");
            let va_b = base + idx_b * PAGE;

            mem.insert_alias_view(va_a, PAGE, alias, 512 * PAGE, 0);
            mem.insert_alias_view(va_b, PAGE, alias, 512 * PAGE, idx_b * PAGE);

            let expected_a = BenchTitleRange::Alias {
                address: alias,
                start: alias,
                end: alias + 512 * PAGE,
            };
            let expected_b = BenchTitleRange::Alias {
                address: alias + idx_b * PAGE,
                start: alias,
                end: alias + 512 * PAGE,
            };

            let recent = BenchRecentResolution::new();
            // Fill way 0 with va_a, then fill va_b (same set) which copies va_a into way 1.
            assert_eq!(mem.resolve(&recent, va_a, PAGE, Mode::Resolve), expected_a);
            assert_eq!(mem.resolve(&recent, va_b, PAGE, Mode::Resolve), expected_b);

            let set = &recent.0.sets[set_idx];
            assert_eq!(set[0].va.get(), va_b);
            assert_eq!(set[1].va.get(), va_a);
            assert_eq!(set[1].len.get(), PAGE);
            assert_eq!(BenchTitleRange::from(set[1].range.get()), expected_a);

            // Second-way hit must return the exact copied response for va_a.
            assert_eq!(mem.resolve(&recent, va_a, PAGE, Mode::Resolve), expected_a);
            // Mutation invalidates way 1 as well.
            mem.remove_alias_view(va_a);
            assert_eq!(mem.resolve(&recent, va_a, PAGE, Mode::Resolve), BenchTitleRange::Remappable);
        }

        #[test]
        fn seqlock_fast_recent_resolution_second_way_len_check() {
            use super::super::metal_slotranges_resolve_fast::Mode;

            let mem = BenchTitleMemory::new();
            let base = TITLE_FLOOR + 64 * PAGE;
            let alias = 1u64 << 40;
            mem.insert_reservation(base, 512 * PAGE, true);

            let va_a = base;
            let set_idx = fast_set_index(va_a, PAGE);
            let idx_b = (1..512u64)
                .find(|&i| fast_set_index(base + i * PAGE, PAGE) == set_idx)
                .expect("pigeonhole guarantees a same-set second VA");
            let va_b = base + idx_b * PAGE;
            let colliding_len = (2..=256u64)
                .map(|p| p * PAGE)
                .find(|&l| fast_set_index(va_a, l) == set_idx)
                .expect("pigeonhole guarantees a same-set colliding length");

            mem.insert_alias_view(va_a, PAGE, alias, 512 * PAGE, 0);
            mem.insert_alias_view(va_b, PAGE, alias, 512 * PAGE, idx_b * PAGE);

            let recent = BenchRecentResolution::new();
            // Put (va_a, PAGE) into way 1 by following it with (va_b, PAGE) in the same set.
            assert_eq!(
                mem.resolve(&recent, va_a, PAGE, Mode::Resolve),
                BenchTitleRange::Alias {
                    address: alias,
                    start: alias,
                    end: alias + 512 * PAGE,
                }
            );
            assert_eq!(
                mem.resolve(&recent, va_b, PAGE, Mode::Resolve),
                BenchTitleRange::Alias {
                    address: alias + idx_b * PAGE,
                    start: alias,
                    end: alias + 512 * PAGE,
                }
            );
            assert_eq!(recent.0.sets[set_idx][1].va.get(), va_a);
            assert_eq!(recent.0.sets[set_idx][1].len.get(), PAGE);

            // Probing (va_a, colliding_len) hits the same set and matches way 1's seq and va,
            // but MUST fail way 1's len check and return Remappable (not way 1's Alias).
            assert_eq!(
                mem.resolve(&recent, va_a, colliding_len, Mode::Resolve),
                BenchTitleRange::Remappable
            );
        }
    }
}
