# `metal.rs` Arena Clean-Slate Modularization Contract (Stage 1)

This contract locks in the behavioral invariants, external API surface, lock-ordering DAG, off-lock drop rules, formal verification anchors, and 6-criterion `arena` grading rubric for decomposing `crates/victory-gpu/src/backend/metal.rs` (`10,117` lines, `501,849` bytes / `490.1 KiB` at base `2f8976f049e2f71b5626ce0982665ef491bb3a74`) into a thin `< 100 KiB` coordinator plus cohesive, non-overlapping submodules under `crates/victory-gpu/src/backend/metal/`.

Stage 1 is strictly **test- and spec-first**: `metal.rs` is read-only here. Every Stage 2 arena candidate must satisfy this document, pass `crates/victory-gpu/src/backend/metal_contract_tests.rs`, and pass `scripts/formal/metal_rs_contract/check.py` plus all neighbor formal checks.

---

## 1. Subsystem Decomposition Map

`crates/victory-gpu/src/backend/metal/` already hosts 14 extracted submodules (`pure_slots.rs`, `buffer_pure_fast.rs`, `prepare_ordinary.rs`, `direct_pin.rs`, `tex_evict.rs`, `heaps_lock.rs`, `heap_wt.rs`, `warm.rs`, `pending_exact.rs`, `tex_offlock.rs`, `parallel_sync_heap.rs`, plus 3 test modules). Stage 2 decomposes the remaining `501.8 KiB` monolith into a coordinator plus **8 sibling modules**.

The spans below are lines of `metal.rs` at base `2f8976f0`. They are complete and non-overlapping: together they cover lines 1–10117 exactly once (501,849 bytes). Each span starts at its first item's leading doc comment or attribute. Sizes are bytes of those lines.

| Target Module | Current `metal.rs` Span(s) | Size | Owned Items & Responsibilities |
|---|---|---|---|
| **`metal.rs`** (thin coordinator) | L1–131, L797–842, L870–1173, L2553, L2655–2708, L2724–2938, L3819–3829, L4260–4300, L7852–7868 | 39.3 KiB | Module declarations & `pub`/`pub(crate)` re-exports; `Mode`, `mode()`, `RecordingScope`, `recording()`, `SUBMITTED`, `BACKEND`, `backend()` (with RT entrypoint `metal_rt_bridge::start`, L2758), `atexit`, `flush_archive_for_shutdown()`, `shutdown_step()`, `sampled_alias_address`; `Drop` counters (`MEMORY_DROPS`, `EMPTY`, `COUNTS`); `MetalCompute`, `MetalCmd`, `ComputeGrid`, `Ring`, `PendingResidency`; `MetalBackend` struct, `MetalBackend::new()`, `wait_for_gpu`, `note_gpu_error`, `chunks()`, `const_window_*`, `reclaim_on_submit_thread()`, `run()`, `record_heap()`, `classify_slots()`, `detiler()`. |
| **`metal/boundary.rs`** | L4301–5217 | 50.6 KiB | Submission-boundary orchestration: `lock_heaps_at_boundary`, `pending_before_lock`, `boundary_slots`. |
| **`metal/descriptor_sync.rs`** | L271–288, L2994–3109, L3463–3655, L3664–3695, L5218–5251, L5281–5858, L6638–6764 | 62.4 KiB | Slot refresh drivers: `refresh_ahead_job`, `refresh_ahead_on`, `process_guest_remaps`, `process_guest_remaps_locked`, `refresh_evicted_slots*`, `retry_denied_texture_slots`, `refresh_sampled_cpu_textures`, `refresh_slots*`, `publish_slots`, `refresh_ahead`, `write_rest_ahead`, `write_rest_slot`, `rest_window`, `refresh_slot`, `refresh_texture_aliases*`, `rebind_texture_views*`. |
| **`metal/slot_fast_paths.rs`** | L306–501, L868–869, L1624–2552, L3110–3165, L3656–3663, L5265–5276, L6008–6577, L7038–7131, L7520–7851 | 94.8 KiB | Per-slot write machinery and its types: `ProvisionalLevels`, `PendingStamps`, `StampSite` (+ `provisional_levels`, `pending_stamps`, `trace_slot_init`, `entry_now`), `CellCount`, `SlotRecord`, `SlotFacts`, `OfflockV2Pre`, `PreSlot`, `SlotRequest`, `SlotResult`, `SlotPublication`, `RestWrite`, `BoundaryScratch`, `SlotWrite`, `ResolvedSlot`, `PreGuard`, `ResolvedSummary`, `SameEntry*`, `TwinWrite`; `try_predict_view_same`, `try_pending_exact_skip`, `record_view_same_slot`, `same_entry_shortcut`, `count_null_view`, `write_twin`, `texture_retry_clock`, `fresh_slot*`, `classify_half_twin`, `classify_twin_locked`, `half_twin`, `refresh_record_cell`, `write_slot*`, `finish_pending_fast_mode`, `write_record*`, `resolve_slot`, `finish_write_record`, `encode_slot*`, `write_direct_or_typed_fast`, `pre_resolve_ordinary_offlock`, `commit_pre_resolved_ordinary`, `shadow_check_pre_resolved_ordinary`. Coordinates with `metal/pure_slots.rs`, `metal/buffer_pure_fast.rs`, `metal/prepare_ordinary.rs`, `metal/pending_exact.rs`, `metal/parallel_sync_heap.rs`. |
| **`metal/residency_and_retire.rs`** | L132–270, L289–305, L502–511, L784–796, L2554–2654, L2715–2723, L2939–2993, L3166–3462, L3696–3818, L3830–4197 | 60.4 KiB | Title-memory hooks (`title_memory_remapped`, `streamed_texture_bytes_written`, `title_memory_changed`, `catalogue_changed`, `take_title_memory_changes`, `defer_resource_free`, `reclaim_resource_frees`, `release_alias_title_memory`, `wake_title_retirement`, `decommit_title_memory`, `release_direct_title_memory`, `texture_released`); statics `REMAPPED`, `TITLE_RETIRE_WAKE`, `RELEASED_ALIASES`, `RESOURCE_FREES`, `HARD_VRAM_LIMIT`, `LAST_RECLAIM_SERIAL`, `FORCE_RETIREMENT`; `GuestRemaps`, `RetiredTitleBacking`; `wrapped_reclaim_floor`, `system_limit`, `wrapper_evictable`, `pool_slots_naming`, `compare_*_sets`; residency (`add_removable_residency`, `add_texture_residency`, `flush_*_residency`, `residency_headroom`, `note_commit_residency`); guest changes (`has_guest_changes`, `evict_guest_changes_locked`); wrapper reclaim (`retire_title_backing`, `reclaim_title_backing`, `*reclaim_wrapped_*`); VRAM admission & texture retirement (`seal_title_releases`, `reclaim_retired` (RT: `metal_rt_bridge::reclaim`), `reclaim_at_present`, `admit_allocation*`, `admit_spare_heap`, `relieve_allocation_pressure`, `invalidate_reused_textures`, `release_retired*`, `evict_texture_reuse`). Interfaces with `metal/tex_evict.rs` and `metal/tex_offlock.rs`. |
| **`metal/heaps_and_pins.rs`** | L843–867, L1174–1233, L1254–1623, L5252–5264, L5277–5280, L5859–6007, L6578–6637, L6765–7037, L8062–8151 | 50.7 KiB | `view_min_lod`, `table_entry`, `MetalHeaps`, `HeapViews`, `texture_id`, `SlotProbe`, `MetalHeap` (+ `facts_table`, `close_facts`, `refresh_slot_meta`, …), `MetalSlotCache`, `TwinStamp`; `heap_entry`, `slot_holds`, `memory_ready` (RT: `metal_rt::Sight`, L5874), `memory_run`, `view_tables`, `adopt_gained_views`, `gained_views`, `forget_heap_views`, `view_heaps`, `snapshot_views_locked`, `prebuild_view_snapshot`, capture/trace probes (`probe_*`, `scan_capture_*`, `slot_probe`, `*_locked` readers, `trace_descriptor`); `new_heap` (RT: `metal_rt_bridge::slot_entries`). Interfaces with `metal/heaps_lock.rs`, `metal/heap_wt.rs`, `metal/direct_pin.rs`. |
| **`metal/view_and_sampler_caches.rs`** | L512–783, L7132–7519, L7869–8061, L9670–9714 | 43.3 KiB | Window caches & scopes (`thread_local!` `CAPTURE_WINDOW_GUARD`, `WindowGuardScope`, `SlotGuest`, `FAST_WINDOWS`, `FAST_RADIX`, `TYPED_MIRROR`, `FastWindowScope`, `PersistentFastScope`, `LiveWindows`, `SummedWindows`, `descriptor_window*`, `fast_window*`, `fast_fill`, `fast_windows`, `current_window_epochs`, `persistent_windows_must_clear`, `clear_persistent_windows`); typed views (`typed_entry`, `typed_view`, `entry_words`, `words_entry`, `evict_typed_locked`, `typed_mirror_*`, `typed_existing_fast`); samplers (`sampler_entry`, `make_sampler_entry`, `bind_static_samplers` (method and free fn), `static_sampler_table`, `StaticSamplerTables`, `STATIC_SAMPLER_TABLES`, `backend_made`). |
| **`metal/pso_and_archives.rs`** | L2709–2714, L4198–4259, L8152–9669, L9715–9799, L9803–9825 | 74.4 KiB | `begin_pso_frame`, `compute_pipeline_shader`, `compute_pipeline`, `request_archive_save`, `record_used_shader`, `prewarm_pipeline`, `PsoKey`, `archive_shard`, `render_archive_slot`, `configure_cache` (RT: `metal_rt_bridge::configure_lift`), `PipelineCompiler`, `LockedArchive`, `FailedPsos`, `CACHED_PSO_FAILURE`, `PSO_BUILD_SOURCES` (see the `pso_tests.rs:25` anchor in §4), `PipelineBinaryArchive`, `PipelineArchive`, `wine_unix_path`; MSC conversion & census (`msc_cache_dir`, `msc_cache_key`, `root_params`, `static_samplers`, `census_graphics`, `Census`, `CONVERSIONS`, `convert_cached`, `convert_with_cache`, `load_or_convert`, `save_conversion`, `render_desc`). The `RootSlot`/`root_layout`/`root_layout_into` re-export (L9511) stays reachable at `crate::backend::metal::`. |
| **`metal/tests.rs`** (`#[cfg(test)]`) | L1234–1253, L9800–9802, L9826–10117 | 14.1 KiB | Inline Windows integration tests (`record_invalidation_*`, `batched_slot_refresh_*`, `placed_texture_uav_*`, `placed_srv_*`, `placed_hdr_srv_*`, `bindless_texture_*`, `remapped_placed_texture_*`) plus the `conversion_publication_tests`, `stream_tests`, `pso_tests` declarations. |

### 1.1 Module dependency rule (Hard Gate 3)

A **module dependency** `A -> B` exists when sibling module `A` (a file under `metal/`) names an item defined in sibling `B`: a function or method call, a type, a static or a const. Items of the coordinator `metal.rs` (the `MetalBackend` struct and fields, `recording()`, `chunks()`, `BACKEND`, …) are a shared base and are not counted; neither are the pre-existing `metal/*.rs` helpers nor `#[cfg(test)]` code. A **cycle** is a closed path of such dependencies between siblings. Hard Gate 3 requires the sibling graph to be a DAG.

The map above was checked with a call and type-reference scan of the base file that also counts fns passed by value, fn names defined more than once in one module, and statics at any indent (`thread_local!` included): it has no cycle. `CAPTURE_WINDOW_GUARD` (`thread_local!`, L513–515) sits in `view_and_sampler_caches` with all four of its uses (L521, 527, 549, 7199); `residency_and_retire` calls into that module (`clear_persistent_windows`, `evict_typed_locked`, L3170, L3193), so placing the static in `residency_and_retire` would close a cycle. Its tiers, each depending only on later ones:

```text
boundary ──> descriptor_sync ──> slot_fast_paths ──> heaps_and_pins ──> view_and_sampler_caches
                     └──────────> residency_and_retire ──┘
pso_and_archives ──> view_and_sampler_caches
```

`pso_and_archives` depends only on `view_and_sampler_caches`: `convert_cached` (L9715–9799) uses `backend_made` and calls the free fn `bind_static_samplers` (L9720, L9723), both in the L9670–9714 span; nothing in `view_and_sampler_caches` names a `pso_and_archives` item.

This placement is what breaks the cycles a naive map has: `process_guest_remaps*` (calls `write_record`, `evict_guest_changes_locked`, `evict_typed_locked`) sits in `descriptor_sync`, above both `slot_fast_paths` and `residency_and_retire`, and `reclaim_on_submit_thread` (calls `process_guest_remaps`) stays in the coordinator. `write_twin`, `count_null_view`, `classify_*_twin`, `half_twin` and `fresh_slot*` call `encode_slot_indexed` and so belong to `slot_fast_paths`, not `heaps_and_pins`. A candidate that moves an item across tiers must rerun the check: an edge from a later tier to an earlier one is a cycle.

**Command submission & RT acceleration-structure boundaries:**
- **Command submission (`command_submit`):** `MetalBackend::run()`, `MetalCmd`, `MetalCompute`, `ComputeGrid`, `Ring`, `SUBMITTED` stay in `metal.rs`; `flush_submission_residency()` in `metal/residency_and_retire.rs`. They delegate to `backend/metal_render.rs` (`submit_ops`, `wait_submission`, `latest_submission`, `completed_submission`) and `backend/metal_flight_queue.rs` (`FlightQueue`).
- **RT acceleration structures (`rt_accel_struct`):** BLAS/TLAS construction, heap allocation and retirement live in `backend/metal_rt_bridge.rs`, `metal_rt_exec.rs`, `metal_rt_heap.rs`, and `metal_rt.rs`. The 5 touchpoints in `metal.rs` Stage 2 must preserve are:
  1. `backend()` -> `metal_rt_bridge::start(&b.device, &b.queue)` (L2758);
  2. `configure_cache()` -> `metal_rt_bridge::configure_lift()` (L8226);
  3. `reclaim_retired()` -> `metal_rt_bridge::reclaim(completed_submission())` (L3850);
  4. `memory_ready(.., sight: metal_rt::Sight)` (L5874): what a dispatch may see of title memory;
  5. `new_heap()` (Contract C4) -> writes `metal_rt_bridge::slot_entries()` into `layout.rt()` slots once at heap creation (L8089).

> **Important PSO cache invariant:** `PSO_BUILD_SOURCES` (currently at `metal.rs:8861`) hashes `include_str!("metal.rs")` so any backend change invalidates `pso-failed.txt`. When Stage 2 splits `metal.rs` into new `metal/*.rs` files, every newly created non-test `metal/*.rs` file MUST be added to `PSO_BUILD_SOURCES` (mirroring `pso_build_sources_cover_every_metal_render_submodule`), and the textual anchor in `metal/pso_tests.rs:25` (§4) must keep finding the list.

---

## 2. Exact External API Surface (`pub` / `pub(crate)` / `pub(super)`)

Every symbol below is imported by external files in `crates/victory-gpu/src/` and MUST remain reachable at `crate::backend::metal::<symbol>` (via direct definition or `pub` / `pub(crate)` / `pub(super)` re-export in `metal.rs`):

### Public (`pub`)
- `configure_cache(dir: PathBuf)`
- `MetalWarmer`, `warm_metal` (re-exported from `metal::warm`)

### Crate-visible (`pub(crate)`)
- **Mode & lifecycle:** `Mode` (`Off`, `Compute`, `Render`, `is_on`, `renders`), `mode()`, `RecordingScope`, `recording_scope()`, `SUBMITTED`, `backend() -> Option<&'static MetalBackend>`, `flush_archive_for_shutdown()`, `begin_pso_frame(frame: u64)`, `texture_released(resource: usize)`.
- **Core types:** `MetalBackend` (fields: `device`, `queue`, `chunks`, `textures`, `title_refresh`, `texture_uploads`, `views`, `null_textures`, `ring`, `data_ring`, `fx`, `presenter`), `MetalHeap` (field: `buffer`), `MetalSlotCache`, `MetalCompute`, `MetalCmd`, `ComputeGrid` (`Direct`, `Indirect`), `Ring`, `RootSlot`, `SlotRequest`, `Drop` (`count`, `count_memory`).
- **Title memory & retirement hooks:** `title_memory_remapped`, `streamed_texture_bytes_written`, `title_memory_changed`, `catalogue_changed`, `take_title_memory_changes`, `defer_resource_free`, `release_alias_title_memory`, `release_direct_title_memory`, `decommit_title_memory`.
- **Root signature layout (re-exported from `metal_compute_encode_v3`, `metal.rs:9511`):** `RootSlot`, `root_layout` (used by `draw.rs`, `metal_render.rs`, `metal_direct_msl.rs`, `metal_ccs_hazards.rs`), `root_layout_into`.
- **RT entrypoints reached through `metal.rs`:** `metal_rt_bridge::start` (`backend()`, L2758), `metal_rt::Sight` (`memory_ready`, L5874); see §1.
- **Descriptor & refresh hooks:** `refresh_ahead_job`, `refresh_ahead_on`, `cbv_write_through`, `record_prep_close`, `write_ahead`, `ProvisionalLevels`, `provisional_levels`, `PendingStamps`, `pending_stamps`, `StampSite`.
- **Pipeline / shader hooks:** `record_used_shader`, `prewarm_pipeline`, `msc_cache_dir`, `root_params`, `static_samplers`, `census_graphics`, `bind_static_samplers`, `convert_cached`, `render_desc`.
- **`MetalBackend` `pub(crate)` methods:** `add_texture_residency`, `flush_texture_residency`, `release_direct_title_memory_on_submit`, `retirement_pending`, `reclaim_on_submit_thread`, `reclaim_at_present`, `reclaim_retired`, `compute_pipeline_shader`, `compute_pipeline`, `run`, `record_heap`, `classify_slots`, `refresh_slots`, `refresh_slot`, `memory_ready`, `view_tables`, `classify_half_twin`, `half_twin`, `detiler`, `bind_static_samplers`.

### Sibling-visible (`pub(super)` — used by `metal_render.rs`, `metal_texture.rs`, `metal_heap.rs`, `metal_direct_msl.rs`, `metal_ccs_hazards.rs`, `metal_shutdown.rs`, `metal_pool.rs`, `metal_plan_scratch.rs`, `metal_direct_census.rs`, `metal_texture_heap.rs`)
- `BACKEND`, `recording()`, `HeapViews`, `SlotProbe`, `BoundaryScratch`, `SlotGuest`, `PipelineCompiler` (incl. `direct_fragment_library`, `library`, `library_from_source`, `render_pso`, `direct_render_pso`, `render_pso_with_archive`), `FailedPsos`, `CACHED_PSO_FAILURE`, `render_archive_slot`.
- **`MetalBackend` `pub(super)` fields:** `allocation_gate`, `pso_compiler`, `compiler`, `graphics`, `used_shaders`, `used_graphics`, `pso_manifest`, `heap_epoch`, `typed_evict_gen`, `texture_heaps`, `spare_heaps`, `texture_denials`, `texture_remaps`, `texture_remap_seq`, `texture_remaps_taken`, `remap_retired`, `allocation_generation`, `recorded_uploads`, `changed_color_targets`, `pending_regrow_rebind`, `regrow_waiting`, `regrow_held`, `texture_writes`, `provisional_woken`, `depth_views`, `writeback_views`, `nulls_seen`, `clear_resolve`.
- **`MetalBackend` `pub(super)` methods:** `add_removable_residency`, `flush_submission_residency`, `has_guest_changes`, `evict_guest_changes_locked`, `process_guest_remaps`, `try_reclaim_wrapped_pressure`, `reclaim_wrapped_pressure`, `reclaim_wrapped_at_boundary`, `refresh_evicted_slots`, `residency_headroom`, `note_commit_residency`, `boundary_reclaim_wanted`, `admit_allocation`, `admit_allocation_with_heaps`, `admit_spare_heap`, `relieve_allocation_pressure`, `evict_texture_reuse`, `request_archive_save`, `boundary_slots`, `refresh_sampled_cpu_textures`, `adopt_gained_views`, `forget_heap_views`, `refresh_texture_aliases`, `rebind_texture_views`, `view_heaps`, `probe_descriptor`, `probe_heap_descriptor`, `probe_capture_descriptor`, `probe_capture_heap_slot`, `probe_capture_slots`, `scan_capture_heap_slots`, `scan_capture_sampler_heap`, `probe_view_tables_strides`, `slot_probe`, `trace_descriptor`, `typed_view`, `clear_persistent_windows`, `evict_typed_locked`, `typed_existing_fast`, `evict_idle_textures` (via `tex_evict.rs`).

---

## 3. Complete Lock Inventory & Global Lock-Ordering DAG

### 3.1 Complete Lock Inventory (37 locks declared in `metal.rs` + 6 external locks the rules name)

`metal.rs` declares exactly **37** `Mutex`/`RwLock` locks at base `2f8976f0` (`grep -nE '(Mutex|RwLock)<' metal.rs` gives 39 lines; L8516 and L8770 are return types, not declarations): 4 statics (`REMAPPED`, `TITLE_RETIRE_WAKE`, `RELEASED_ALIASES`, `RESOURCE_FREES`), 28 `MetalBackend` fields (L1058–1173), and 5 in the PSO/sampler code (`ArchiveSlot` = `Mutex<PipelineArchive>` per shard, `PipelineCompiler::depth_stencils`, `FailedPsos::failed`, `Census::TX`, `STATIC_SAMPLER_TABLES`). The external locks are `MetalMemory::directory`, `FLIGHTS.submit`, `FLIGHTS.state`, `metal_tex_evict::evictor()`, `descriptor::views`, `title_memory::REGISTRY`.

| Lock | Owner / Location | Role and order |
|---|---|---|
| `metal_render::FLIGHTS.submit` / `.state` (external) | `metal_flight_queue.rs` | Command-buffer publication order (`submit -> state`); refused `publish` payloads drop after both unlock. |
| `MetalBackend::ring` | `metal.rs:1154` | Submission boundaries & title-memory retirement. First in every chain. |
| `MetalBackend::heaps` (via `HeapsGuard`) | `metal.rs:1074` | Descriptor heaps, `HeapViews`, side tables, `SlotMetaTable`, `FactsSink` close on drop. Under `ring`. |
| `MetalBackend::texture_uploads` | `metal.rs:1125` | Upload batch serialization. Taken **blocking** under `heaps` by `texture_upload_batch()` (`metal_texture.rs:2539`) in the write paths; only the pressure reclaims (`reclaim_wrapped_pressure` L3338, `metal_texture.rs:4404`) use `try_lock`. Never take `heaps` under it. |
| `metal_tex_evict::evictor()` (external) | `metal_tex_evict.rs:428` | Idle-texture eviction policy (`heaps -> evictor -> textures`). |
| `MetalMemory::directory` (external) | `metal_memory.rs:1122` | Title memory directory. **Mandatory order `heaps -> directory -> chunks`** (`metal_memory.rs:1110`: "directory, then chunks; the heaps lock is never taken while the directory lock is held"; `retire_title_backing` takes it under `heaps`, one line before `chunks`, L3172–3173). `memory_ready` must not be called with `chunks` held. |
| `MetalBackend::retired_title` | `metal.rs:1083` | Retired title-backing batches. `retired_title -> chunks`; never held together with `heaps`. Held across the whole of `reclaim_title_backing` on purpose (§3.3). |
| `MetalBackend::textures` | `metal.rs:1105` | Title texture cache (`heaps -> evictor -> textures`, or alone). |
| `MetalBackend::views` | `metal.rs:1143` | Texture view cache (`heaps -> views`, or alone before `heaps`). |
| `MetalBackend::texture_heaps` | `metal.rs:1106` | Texture heap pool. **Real order: `heaps -> texture_heaps -> {allocation_gate, chunks, pending_residency}`**: the allocator callbacks under it (`metal_texture.rs:3611`) take `allocation_gate` and `chunks` (`admit_allocation`, `request_pressure`, L3909/3931/3945/3959) and `pending_residency` (`add_removable_residency`, L2942); `try_reclaim_wrapped_pressure` may run there but only `try_lock`s `ring`, `heaps` and `texture_uploads`. `release_retired_with_heaps` drops `done` under it and releases it before taking `chunks -> pending_residency` for empty heaps. |
| `STATIC_SAMPLER_TABLES` | `metal.rs:9688` | Static sampler slabs (`STATIC_SAMPLER_TABLES -> chunks`). |
| `MetalBackend::chunks` | `metal.rs:1065` | `Chunks` + residency set. |
| `MetalBackend::typed` | `metal.rs:1091` | Typed buffer view cache (`chunks -> typed`; also read under `heaps` by `reclaim_wrapped_pressure`); `typed_evict_gen` bumped with `Release` BEFORE unlock. |
| `MetalBackend::pending_residency` | `metal.rs:1152` | Queued residency (`chunks -> pending_residency`, `texture_heaps -> pending_residency`). |
| `MetalBackend::allocation_gate` | `metal.rs:1063` | VRAM ceiling admission (`chunks -> allocation_gate` on wrap; admission drops it before touching `chunks` or relieving pressure). |
| `descriptor::views` (external) | `descriptor.rs` | Title descriptor records (`heaps -> descriptor::views`). |
| `title_memory::REGISTRY` (`RwLock`, external) | `backend/mod.rs:525` | Guest VA reservations/views, `TITLE_MEMORY_SEQ` seqlock. |
| `MetalBackend::persistent_windows` | `metal.rs:1102` | Cross-boundary window cache; **leaf**; `clear_persistent_windows` drops the `Vec<Buffer>` after unlocking. |
| `guest_remaps`, `guest_backings`, `texture_denials`, `texture_remaps`, `remap_retired`, `title_refresh`, `recorded_uploads`, `regrow_waiting`, `regrow_held`, `texture_writes`, `null_textures`, `samplers`, `sampler_states` | `metal.rs:1084..1166` | Leaf / single-subsystem locks (never take `heaps`, `chunks`, `ring`, or `retired_title` under them; `make_sampler_entry` never nests `samplers` and `sampler_states`). |
| `data_ring` | `metal.rs:1156` | **Not a leaf.** `submit_ops_listed` takes `ring -> data_ring` (`metal_render.rs:4717–4718`) and holds both across `reclaim_retired` (`:4750`), `boundary_slots` (`:4767`, which takes `heaps`, `metal.rs:4530`) and `self.chunks()` (`:4939`): `ring -> data_ring -> {heaps, chunks, …}`. Never take `ring` under it. |
| `fx`, `presenter` | `metal.rs:1157`, `:1159` | **Not leaves.** `encode_present_planes` holds `fx` (`metal_render/presenter.rs:156`) then `presenter` (`:252`) across `chunks` (`:358`), `texture_heaps` (`:362`), `textures` and `views` (`:384–385`): `fx -> presenter -> {chunks, texture_heaps, textures, views}`. |
| `REMAPPED`, `TITLE_RETIRE_WAKE`, `RELEASED_ALIASES`, `RESOURCE_FREES` | `metal.rs:191..196` | Title-memory event & deferred-free queues (no backend lock under them). |
| `ArchiveSlot`, `PipelineCompiler::depth_stencils`, `FailedPsos::failed`, `Census::TX` | `metal.rs:8277..9565` | PSO and archive locks, independent of frame/heap locks; a shard mutex drops before its `ArchivePhase` slot. |

### 3.2 Global Lock-Ordering DAG

`A -> B`: `B` may be acquired while `A` is held, never the reverse.

```text
FLIGHTS.submit ──> FLIGHTS.state
ring
 ├──> heaps (HeapsGuard)
 │     ├──> texture_uploads   (blocking in write paths; try_lock in pressure reclaim)
 │     ├──> evictor ──> textures
 │     ├──> views
 │     ├──> descriptor::views
 │     ├──> guest_remaps
 │     ├──> typed
 │     ├──> directory ──> chunks
 │     ├──> texture_heaps ──> allocation_gate
 │     │                 ├──> chunks
 │     │                 └──> pending_residency
 │     └──> chunks ──> typed
 │                 ├──> pending_residency
 │                 └──> allocation_gate
 └──> retired_title ──> chunks          (never together with heaps)
ring ──> data_ring ──> heaps, chunks, …   (submit_ops_listed holds both across boundary_slots)
fx ──> presenter ──> chunks, texture_heaps, textures, views   (encode_present_planes)
texture_uploads ──> typed, chunks, retired_title   (reclaim_wrapped_pressure keeps the tried guard, L3338 -> L3343, L3347, L3381)
STATIC_SAMPLER_TABLES ──> chunks
```

**Forbidden inversions (deadlock hazards):**
1. **NEVER** acquire `heaps` while holding `chunks`, `typed`, `retired_title`, `views`, `textures`, `descriptor::views`, `directory`, `texture_heaps`, `texture_uploads` or `allocation_gate` (a `try_lock` that gives up is allowed: `try_reclaim_wrapped_pressure`).
2. **NEVER** acquire `texture_heaps` while holding `chunks`, `pending_residency` or `allocation_gate` (`texture_heaps -> chunks / pending_residency / allocation_gate` is the real order); **NEVER** acquire `chunks` while holding `typed` or `pending_residency`, nor `allocation_gate` except on the wrap path's documented order (admission drops `allocation_gate` before taking `chunks`).
3. **NEVER** acquire `directory` while holding `chunks`, and never `heaps` under `directory` (`heaps -> directory -> chunks`).
4. **NEVER** acquire `retired_title` while holding `heaps` or `chunks` (`retire_title_backing` and `reclaim_wrapped_pressure` `drop(heaps)` before locking `retired_title`).
5. **NEVER** acquire `ring` while holding `heaps`, `chunks`, `retired_title`, `texture_heaps` or `allocation_gate` (`relieve_pressure` only `try_lock`s it).
6. **NEVER** acquire any lock while holding a leaf lock (`persistent_windows`, `samplers`, `sampler_states`, `RELEASED_ALIASES`, `RESOURCE_FREES`, `REMAPPED`).
7. **GPU waits:** `wait_submission` runs under `ring` + `heaps` in `relieve_allocation_pressure` (L4026–4032, through `metal_retire::relieve_pressure` / `reclaim_pressure`); that is the base's design (the submit thread owns the ring, and no other thread can complete a submission by taking `heaps`). It is **forbidden** while holding `chunks`, `typed`, `retired_title`, `allocation_gate`, `texture_heaps` or `FLIGHTS.state`, and Stage 2 must not add new GPU waits under `heaps`.

**What is model-checked.** `scripts/formal/metal_rs_contract/check.py` models 6 of these locks (`ring`, `heaps`, `retired_title`, `chunks`, `typed`, `pending_residency`) with a strict rank order plus the `heaps`/`retired_title` exclusion. The other rules above (`directory`, `texture_heaps`, `texture_uploads`, `allocation_gate`, `evictor`, the leaf locks, rule 7) are review rules, checked by reading the code, not by TLC.

### 3.3 Mandatory Drop-Scope & Generation-Bump Invariants

1. **Off-lock heavy drops (`NoDropUnderLock` in TLA+, scoped to `heaps`).** A heavy Metal object (`Buffer`, `Texture`, last `Arc<MetalTexture>`) must not be dropped while holding these locks:
   - `persistent_windows`: `clear_persistent_windows()` (`metal.rs:7434`) collects `dropped: Vec<Buffer>`, releases the lock, then `drop(dropped)`, without calling `touch_spans`.
   - `heaps` in `tex_evict::apply_sweep()` (`metal/tex_evict.rs:333–337`): `drop(state)` (`HeapsGuard`) BEFORE `drop(gone)` (`Vec<Arc<MetalTexture>>`), because dropping the last `Arc<MetalTexture>` retires it.
   - `FlightQueue.submit` / `.state`: `FlightQueue::commit()` (`metal_flight_queue.rs`) drops both before dropping a refused `publish` closure (which may hold a `CAMetalDrawable`).
   - `reclaim_resource_frees()` (`metal.rs:208`) runs `TitleFree::release()` (which can `VirtualFree`) on the dedicated `"Metal resource frees"` worker thread, never on the submit thread or under a render/backend lock.
2. **Drops that MUST stay under their lock (the reverse rule).**
   - `reclaim_title_backing()` (`metal.rs:3278–3308`) holds `retired_title` for the whole function ("Serialize taking and destroying the batches"): it drops each batch's wrapped `views` and `buffers` under `retired_title` (+ `chunks`), and runs `cleanup()` under `retired_title`. A direct `VirtualFree` on another thread waits on `retired_title`, so it cannot return while this thread is still removing those wrappers from residency. Moving these drops or `cleanup()` off the lock is a contract violation (`ReclaimSerialized` in TLA+).
   - `release_retired_with_heaps()` (`metal.rs:4113–4197`) drops `done` under `texture_heaps` whenever any retired texture carries a heap ref (L4157–4159: `texture_heaps` is locked only if `heap_refs` is non-empty, before `drop(done)`; publishing reclaimed space only after the roots go, with no allocation racing in between), and under the caller's `heaps` when the caller lends them (`relieve_allocation_pressure`, L4040). It releases `views` before dropping `allocations`/`roots`, and releases `texture_heaps` before removing empty pooled heaps from residency. This scope is intentional; Stage 2 keeps it as is.
3. **Monotonic eviction generation under lock (`NoUseAfterEvictWithoutGenBump` in TLA+):**
   - `evict_typed_locked()` (`metal.rs:7447`) MUST remove overlapping `(gpu_va, bytes, format)` entries AND bump `typed_evict_gen.fetch_add(1, Ordering::Release)` **before** releasing `self.typed` whenever `!views.is_empty()`.
   - The worker's generation re-check before populating `TypedMirror` (`WorkerPopulateAndUnlock` in TLA+) is enforced by `metal_contract_tests.rs` (`contract_evict_gen_monotonic_visibility_and_recovery_across_threads`), not by TLC: in the 463-distinct-state `Base` model the re-check branch is never reached with a changed generation, so an unconditional mirror insert stays green there.
   - Any fast-path reader (`TypedMirror`, off-lock `pre_resolve_ordinary_offlock`) MUST snapshot `typed_evict_gen` (`Acquire`) before reading, re-check it after lock or at commit (`revalidate_pre_resolved`), and never cache/commit an entry across a generation change.
   - `heap_epoch` MUST advance (`Release`) whenever descriptor slots are nulled, remapped, retired, or evicted (except the proven no-op elision in `refresh_texture_aliases_locked` when zero records were invalidated and zero alias cells were rewritten).
4. **`HeapsGuard` close protocol:** every mutation to heap entries, `guest_slots`, `gpu_slots`, `pool_ranges`, or `texture_keys` MUST hold `self.heaps` via `heaps_lock::lock` / `try_lock_heaps` (producing `HeapsGuard`) so `Drop for HeapsGuard` drains `heap_wt` and calls `MetalHeap::close_facts()` before unlocking.

---

## 4. Anchors Targeting `metal.rs` (`scripts/formal/` and Windows tests)

Stage 2 arena candidates MUST keep every check below green. If code containing an anchor moves from `metal.rs` to a new submodule under `crates/victory-gpu/src/backend/metal/*.rs`, the candidate MUST update the corresponding path table or text anchor atomically in the same change and re-run every affected check.

| Check | Mode | Anchors Currently Searched in `crates/victory-gpu/src/backend/metal.rs` | Target Module After Split (§1) |
|---|---|---|---|
| `deferred_ordinary_v3/check.py` | Anchor + TLC | `"let demand = ahead::hold_cuts();"` (L281, `refresh_ahead_job`); also checks `metal/pure_slots.rs` & `metal/heaps_lock.rs` | `metal/descriptor_sync.rs` |
| `ordinary_fast_v4/check.py` | Source AST/regex + 14 mutants (6 in `metal.rs`) | `M03_pressure_clear_after_reclaim` (`retarget_pressure` -> `clear_persistent_windows`), `M04_blanket_touch_on_enter` (`drop(dropped);`), `M06_shadow_persists_windows` (`persist_windows`, L4511), `M09_evict_typed_drops_gen_bump` (`typed_evict_gen.fetch_add(1, Ordering::Release)`), `M13_commit_ignores_reval_verdict` (`verdict != RevalidateResult::Valid`), `M14_retire_drops_pw_clear` (`wait_pending_wraps` + `clear_persistent_windows`) | `metal/residency_and_retire.rs` (M03, M14), `metal/view_and_sampler_caches.rs` (M04, M09), `metal/boundary.rs` (M06), `metal/slot_fast_paths.rs` (M13) |
| `ordinary_flat_v5/check.py` | Source invariants + mutants | `boundary_slots` calling `table.rotate_probed_epoch()` on frame advance; `heap.slot_meta` updates on retire & decommit shadow repair; idle wrapper eviction setting `SIDE_EVICT_RETRY`; `finish_write_record` calling `heap.refresh_slot_meta`; `adopt_gained_views` setting `SIDE_DEPTH_WB` | `metal/boundary.rs`, `metal/residency_and_retire.rs`, `metal/slot_fast_paths.rs`, `metal/heaps_and_pins.rs` |
| `pending_offlock_v2/check.py` | Source invariants + mutants | `pending_before_lock` staging `OfflockV2Pre` (`texture_remap_seq`, `snapshot_texture_gen` captured AFTER `encode_slot_indexed`), `PreGuard::capture` tex-gen tracking, `refresh_texture_aliases_locked` no-op `heap_epoch` elision | `metal/boundary.rs`, `metal/slot_fast_paths.rs`, `metal/descriptor_sync.rs` |
| `plan_pso_depth_fast/check.py` | Source invariants + Z3 | `boundary_slots` / `MetalBackend` depth-fast & `BoundaryScratch` wiring | `metal/boundary.rs`, `metal/slot_fast_paths.rs` |
| `tbdr_depth_uav_scope/check.py` | Source invariants + Z3 | `commit_pre_resolved_ordinary` / `encode_slot` calling `metal_depth_uav_scope::note_gpu_write_range`; also checks `metal/buffer_pure_fast.rs`, `metal/pure_slots.rs`, `metal/prepare_ordinary.rs` | `metal/slot_fast_paths.rs` |
| `metal/pso_tests.rs:25` *(Windows-only test)* | `include_str!` text anchor | `include_str!("../metal.rs").split_once("const PSO_BUILD_SOURCES")`, then parses every `include_str!("metal_render/…")` item up to `];` and compares it with the `metal_render/` files on disk | Either keep `PSO_BUILD_SOURCES` in `metal.rs`, or move it and change `pso_tests.rs:25` to `include_str!` the new file in the same commit. The `include_str!` paths inside `PSO_BUILD_SOURCES` are relative to the file that holds it, so moving the list also rewrites them. This test is `#[cfg(windows)]`: only the MSVC test build sees a break (§5, gate 1). |
| `metal_rs_contract/check.py` *(NEW, Stage 1)* | TLC: base (5 safety invariants + 2 liveness properties) + 7 mutations, one per property; `--only <unknown>` exits 2 | Model of 6 locks, reads no source: `NoLockOrderInversion`, `NoUseAfterEvictWithoutGenBump`, `NoDropUnderLock` (heavy drop under `heaps`), `FenceSafety`, `ReclaimSerialized` (`reclaim_title_backing` drops under `retired_title`), `RetiredResourcesEventuallyReclaimed`, `CacheStaysEffectiveAfterChurn` | Applies to the whole split; keep `MAP.md` in sync |
| `heaps_lock_diet/check.py`, `lockfree_slot_facts/check.py`, `pso_tg_cap/check.py`, `hs_pending_fast/README.md` | Model / docs referencing `metal.rs` | Conceptual mapping in comments/`MAP.md` (`texture_released`, `MetalHeap::close_facts`, `prepare_compute` / `archived_compute_pso`, `boundary_slots`) — keep `MAP.md` paths synced when splitting | Update `MAP.md` references |

---

## 5. Six-Criterion `arena` Grading Rubric (Stage 2)

Every Stage 2 `pstack arena` candidate rewriting `metal.rs` is scored strictly against these 6 criteria. Criteria 1, 2, 3, and 4 are **hard gates** (any failure disqualifies the candidate from being picked as the base).

> **What the Stage 1 checks do not see.** `backend::metal` is `#[cfg(windows)]`. The host contract tests (`metal_contract_tests.rs`) reach only the host-buildable siblings (`metal_retire`, `metal_ordinary_fast_v4`, `metal_flight_queue`, `metal_lockfree_facts`, `title_memory` bench wrappers, archive helpers), and `metal_rs_contract/check.py` reads no source. Both pass for any rewrite of `metal.rs`, including one that does not compile. A Stage 2 winner MUST therefore also pass the Windows MSVC compile of `victory-gpu` with its tests (`mv-build-wait check HEAD -p victory-gpu --tests` on devbox, or `scripts/macos/check.sh --msvc-check -p victory-gpu`), link the Windows tests (`scripts/macos/check.sh --msvc-test-build`), and run the `backend::metal` Windows tests (`pso_tests`, `conversion_publication_tests`, the inline integration tests) under Wine on the Mac.

| # | Criterion | Gate Type | Pass Bar & Measurement |
|---|---|---|---|
| **1** | **100% Contract, Host & Windows Test Pass** | Hard gate | `mv-build-wait hosttest HEAD -p victory-gpu --lib -- metal_contract_tests` passes 100% in `< 2s`, also under `taskset -c 0`; full `victory-gpu` host tests pass; the Windows MSVC compile with `--tests` passes; the Windows `backend::metal` tests pass under Wine on the Mac, `pso_tests` included (§4). `0` failures or skipped tests. |
| **2** | **100% Formal / TLC Verification Pass** | Hard gate | `scripts/formal/metal_rs_contract/check.py` passes (base clean + all 7 mutations caught) AND every neighbor formal script in §4 (`deferred_ordinary_v3`, `ordinary_fast_v4`, `ordinary_flat_v5`, `pending_offlock_v2`, `plan_pso_depth_fast`, `tbdr_depth_uav_scope`) passes with updated anchor paths and `0` regressions. |
| **3** | **Modular Decomposition & Size Budget (`metal.rs < 100 KiB`)** | Hard gate | `crates/victory-gpu/src/backend/metal.rs` is strictly **`< 100 KiB`** (`< 102,400` bytes); every extracted submodule has a single clear responsibility; the sibling dependency graph has `0` cycles under the definition of §1.1; `PSO_BUILD_SOURCES` covers every new non-test `metal/*.rs` file and `pso_tests.rs:25` still finds it; `cargo xtask policy` passes with `0` errors. |
| **4** | **Zero New Clippy Warnings & `Mode::Off` Parity** | Hard gate | `mv-build-wait clippydiff HEAD <base>` reports **`0` new warnings**; every lever's `Mode::Off` path preserves byte-for-byte / bit-for-bit behavioral parity with baseline `2f8976f0` (zero behavior change when levers are off, zero extra `unsafe` blocks without `// SAFETY:` comments). |
| **5** | **Zero Hot-Path Overhead** | Scored (0–5) | Zero additional mutex acquisitions, zero extra `Arc` clones or heap allocations in `boundary_slots`, `write_direct_or_typed_fast`, `typed_existing_fast`, `descriptor_window`, or `HeapsGuard::drop`; no dynamic dispatch (`dyn Trait`) introduced on per-slot hot paths; preserves `#[inline]` boundaries across split files. |
| **6** | **Maintainer Clarity & Minimal Cross-Module Surface** | Scored (0–5) | Smallest `pub(super)` / `pub(crate)` surface between sibling `metal/*.rs` modules; lock-ordering comments preserved at every multi-lock boundary; zero dead re-exports, zero pass-through boilerplate wrappers, and clean idiomatic Rust readability. |
