# W12-171: where the depth sync copies come from, and `VICTORY_METAL_DEPTH_BLIT_DIET`

Input: base `ad222b8a` and the M3 Max run `wave12-4c-ss-verify-4arm` (every Wave 12 depth
lever on): 18 to-native copies (33.67 MB/f), 11 to-shadow copies (25.95 MB/f), of which
1.84 MB/f are stencil planes. 2.14 ms/f of depth sync on the CPU, 13 `DepthSyncBlit`,
2 `DepthSyncConvert`, 23 `RenderDepthConflict`, 2 `ComputeDepthConflict` and 7 exits per frame.
This is static analysis on the devbox, which has no Metal device. The run logged totals only,
not a per-reason census, so the split by reason below comes from the code paths. The
`MetalDepthSyncElide` line (`VICTORY_METAL_DEPTH_SYNC_ELIDE=count`) gives the measured split.

## Why a depth texture has two copies

Metal cannot bind a depth pixel format for shader writes. A D3D12 UAV of a depth texture
(`unordered && DEPTH`, `metal_texture.rs` `texture_entry`) therefore gets a shadow plane:
a color texture (`R32Float`, `R16Unorm` for D16 and DXGI 118–120, `R8Uint` for stencil;
`depth_uav_format`). Each `(texture, mip, slice, plane)` has a freshness: `Native`, `Shadow`
or `Both` (`DepthPlaneState`). A request toward a stale side runs a blit through scratch
(`DepthCopy`), or a compute conversion for packed D16.

**SRVs already sample the native texture.** An SRV of a depth texture is a
`newTextureView` of the native `Depth32Float` / `X32_Stencil8` (the `!depth_uav` branch).
`remember_depth_view(.., shadow_plane = None)` records it as a native read. No SRV, of
depth or stencil, ever asks for a to-shadow copy. Only UAV views (`RWTexture2D<float>` /
`<uint>` over the depth or stencil plane) are shadow views.

## The 18 to-native copies, by reason

A to-native request is made only for a native consumer of a subresource whose shadow is
fresher (written through a UAV since the last sync). The `reason` labels are the ones in
`metal_depth_elide::REASONS`.

| Reason | Where | Already cut by | What is left |
|---|---|---|---|
| `draw_attachment` | a pass loads a plane it does not clear | L2: planes not loaded (`DontCare`, omitted DS) | **planes the pass loads but no draw tests or writes**: the new lever |
| `draw_attachment_and_shader` | as above, and a draw samples it | — | needed: a draw reads it |
| `draw_shader` | a draw samples a native SRV of it | — | needed |
| `compute_read` | a dispatch samples a native SRV | — | needed |
| `clear_preserve` | a clear of one plane keeps the other | — | needed: the kept plane is stored |
| `rect_clear_preserve` | a rectangle clear | E2: covering clear of the plane | partial rectangles: needed |
| `copy_*`, `resolve_*` | a copy or resolve of the texture | E1: whole-subresource destinations | sources: needed |
| `upscale_read`, `present_read` | MetalFX input, present | — | needed |

Not a cause: a render pass that clears a plane. A cleared plane is never loaded
(`attachment_native_loads` skips `cleared`), so no copy precedes it. `DontCare` loads are
cut by L2 (`AttachmentSkip::Undefined`).

The pattern that produces most of them: a compute pass writes depth through a UAV (HiZ
build, depth reconstruction, upsampled depth) and the frame then uses it as a DSV or samples
it. Each such texture costs one to-shadow copy before the UAV pass (unless its shadow is
already fresh) and one to-native copy after it, per plane.

## The 11 to-shadow copies

A to-shadow request is made only for a shadow view: a dispatch or draw whose heap holds a
UAV view of the subresource (`view.pass.shadow`). The plan cannot tell a UAV read from a
UAV write. `DepthHeapView` has no read/write mask, and shader reflection lives in
`victory-shader`, which this task may not change. So a dispatch that only writes the
whole subresource still pays a copy into a shadow it then overwrites. Cutting that needs a
per-binding "writes every texel, reads none" fact from the translator.

The shadow copies are not of SRVs (see above) and not of raw or typed buffer reads. Depth
textures are not buffer-backed; a raw read of depth goes through a UAV or SRV view like any
other texture.

## `depth_uav_exits = 7`

An exit does not invalidate the native side. `uav_exit` only moves `DepthExits`. It turns
*deferred* writes due: shadow writes through a descriptor slot the CPU could not resolve
(`mark_fallback`, `heap_fallback`), which wait in sync until the texture leaves
UNORDERED_ACCESS. Writes through a resolved slot mark the shadow fresh at once and do not
depend on exits. So an exit costs a copy only for a subresource that an unresolved
heap slot *may* have written. A read-only dispatch that holds the heap pays for it the same
way. As with the shadow copies, the fix is UAV write reflection per slot, which is outside
this task's scope.

## `RenderDepthConflict = 23`, `ComputeDepthConflict = 2`

`DepthPass::try_extend` refuses a draw that reads natively (attachment or SRV) a subresource
an earlier draw of the same pass wrote through a UAV. The native side is stale until a
blit, and no blit can run inside a render encoder. These breaks mark real hazards. They go
away only if the UAV write goes away. The `ComputeDepthConflict` breaks are the same rule
across a title barrier (`join_compute_depth`).

## The lever: `VICTORY_METAL_DEPTH_BLIT_DIET`

Default `off`. Registered in `launcher/macos/src/runtime.rs` `CALLER_LEVERS`, which now
holds 102 unique entries.

A render pass loads every attachment plane it does not clear. When no draw of the pass
tests or writes that plane (depth: compare `Always` and no depth write; stencil: no face
compares or writes), and the pass holds no other op, the loaded bytes reach nothing. No
test reads them. The store writes back the stale native bytes it loaded, and the pass
leaves the plane's freshness as it was, because `native_depth_written` marks only the
cleared and written planes. The next native reader still sees the plane shadow-fresh and
copies, so a skip saves a copy or defers it and never adds one. A draw that samples the
plane natively keeps its own request (`depth_access.reads_natively`). Multisample
attachments are left alone. Plane 1 of a depth-only format (`D32`) is no candidate and is
not counted. While the local-light trace is armed for the frame, no plane is a candidate:
its pre-pass capture (`material-depth`, `material-stencil`, `mesh_before`) reads the native
attachment bytes, and no sync runs for them. The other frame probes need no guard. Scene
writers copy a pass's SRV inputs only after that pass's depth sync: a draw that samples a
plane natively keeps its request, and compute, copy and upscale ops sync before the probe. The
sky probe's `sky_depth` is a `CS_SkyMain` SRV, captured after the dispatch's `compute_read`
sync. The depth-index trace reads a CBV word.

Typical candidates: the stencil plane of a `D32S8` attachment in a depth-only pass (part of
the 1.84 MB/f of stencil copies), and post passes that keep the DSV bound with the depth
test off.

- `off`: no change. The only cost is one `OnceLock` read per submission.
- `shadow`: every copy still runs. Candidates, their bytes and the copies they would save
  are counted. Each candidate is checked against what the pass then wrote, and a written
  candidate counts as `mismatch` with a WARN.
- `1`: drops the candidates, with the same check.

Each frame logs `MetalDepthBlitDiet frame=.. mode=.. passes=.. depth_planes=.. stencil_planes=..
candidate_copies=.. candidate_bytes=.. elided_copies=.. elided_bytes=.. mismatch=..` while
`VICTORY_METAL_FRAME_PROFILE` is on. `candidate_bytes` counts per pass request. A plane
skipped in one pass and loaded by a later pass moves its copy there, so the net saving per
frame is the A/B difference in `depth_to_native_blit_bytes`.

**Expected effect:** the share of `draw_attachment` copies whose planes are unused. Without a
per-reason census from the M3 run this is not a measured number. The upper bound is the
`draw_attachment` row of `MetalDepthSyncElide`. Measure with
`VICTORY_METAL_DEPTH_BLIT_DIET=shadow` plus `VICTORY_METAL_DEPTH_SYNC_ELIDE=count` on the
same scene: `candidate_copies` / `candidate_bytes` give the saving, and `mismatch` must stay 0.

## Formal model

`scripts/formal/depth_blit_diet/check.py` (Z3, bounded). One texture with two mips (alias
case), two planes each. It covers render passes (clear, test, write and other ops per
plane, native shader reads of any key), native readers (SRV, CPU readback, copy/resolve
source, present), shadow readers (UAV/compute raw/typed), resolved UAV writes, unresolved
(fallback) writes that may or may not happen, clears, and UNORDERED_ACCESS enter and exit,
and a diagnostic capture armed for a pass that reads its loaded native planes before it runs
(the light trace). The plane-1-absent case of depth-only formats only changes the census and
is not modeled.
It runs the trace twice, once with `off` and once with `1`, and proves three properties:

- `Safe`: every reader observes the latest bytes.
- `NoExtra`: `1` copies no more than `off`.
- `NoMismatch`: no candidate is cleared or written.

Thirteen mutations (M13 drops the capture guard), covering both the diet's decision and each sync transition, are each
killed. Run `~/formal-venv/bin/python scripts/formal/depth_blit_diet/check.py` (n=4, about
4 minutes); `--n 5` deepens the trace.
