# W12-182: TBDR pass and command-buffer audit, and `VICTORY_METAL_TBDR_PASS_DIET`

Base `880369ca` (`t3/veha12-wave12-5`). Static audit only: the devbox has no Metal
device, and no Wave 12.4d run log is on it, so the per-frame counts in the brief
(`render_enc=138`, `compute_enc=98`, `cbs=42`) are not broken down here by measurement.
The section "Measuring the split" names the one Mac run that does.

## `VICTORY_METAL_TBDR_STORE_ELIDE`: complete, never run on a Mac

- Commit `7cd3ae30` (W12-151), merged into the wave line by `74089f11` on 2026-12-05,
  after the Wave 12.4d runs. `1` and `shadow`, off by default, in `CALLER_LEVERS`.
- What it does: the base store scan (`overwritten_after`) and load scan
  (`discarded_before`) stop at every `UavBarrier` and `DepthToNative`. Those ops are
  `TileOp::Order` and touch no texture contents. The lever looks past them.
- Safety: every skip is checked against an effect-based reference, and a
  disagreement keeps the action and counts `mismatch`. A TLC model
  (`scripts/formal/tbdr_store_elide`, N=4, 1,594,323 states) passes, and 15
  mutations are killed. No later commit fixes, reverts or reports a defect in it.
- Why it was not in 12.4d/12.5: it landed after those runs, and no Mac run has
  confirmed its shadow line (`[vm-tbdr-store-elide] … mismatch=0`). The record shows
  no bug.
- Its limit: any draw stops the scan (`Blocker::Draw`, "may sample any texture"), as
  does any dispatch or copy. That limit is where the lever below starts.

## `VICTORY_METAL_SAME_ATTACH_MERGE`: off because it was never promoted

- History: `0dc9fc59` (writer runs, `=1`); `9e4cfcf8` (Astra review: indirect and
  depth-write/read refusals made final, fault-store fences); `61bffa1b` (`=2` refines
  depth eligibility with exact heap slots); `82cd9820`/`09b879b1`/`e06213c6` (`=3`
  legal excuse); `b8beaf80` (image-writer head census); `a258126a` (`MERGE_PLAN_FAST`).
- Defaults: unset means off (`parse_switch` accepts only `1|2|3`). Wave 8 promoted
  `TBDR_MERGE_INDIRECT=3` to default-on (`ebec6ce4`) but left this lever off. No repo
  profile (`launcher/macos/src/profile.rs`) sets it. The `=0` in the Series S and
  Series X run configs is the run environment's, not the tree's, and it equals the
  default.
- Known issues: the bugs Astra found were fixed in `9e4cfcf8`. No later commit
  records a visual or hazard regression. Its writer-run soundness rests on in-pass
  render memory barriers after every storing draw (`fenced_store`). It refuses
  indirect members after a store and depth writer/sampler pairs. Every rule is in
  `metal_render_merge.rs`. The remaining ceiling is the image-writer heads
  (`same_att_v2_writer_head_*`), which W12-132c and W12-126 work on. A v2 would
  duplicate that line, so this task does not build one.
- Recommendation: one Mac A/B run of `=3` with `[vm-tbdr]`. Read
  `same_att_v2_merged`, `_saved_load_store_mb`, and `_blocked_*` before promoting it.

## Why a frame has 42 command buffers

Command buffers are open and coalesced (`OPEN_CB`, always on). One buffer spans
submissions until one of these commits it (`note_commit`, `[vm-frame-profile]
cb_commit_*` / `cb_forced_*`):

| Cause | Where | Rule |
|---|---|---|
| Age | `queue::open_due` | open for ≥ 2 ms (`VICTORY_METAL_OPEN_CB_AGE_US`, 100..50,000) |
| Full | `open_due`; encode loop `open_flush_encoders` | ≥ 448 encoders (`OPEN_FLUSH_ENCODERS`) |
| Budget split | `split_before_next_pass` | the next pass would cross the 512-encoder cap (`Split::BudgetSplit`, `cb_splits`) |
| Forced | `ForcedBy` | `MemoryWait`, `HeldWrite`, `HeldCopy`, `HeldSignal`, `Settle`, `Present`, `WaitSerial`, `Retire`, `TitleRelease`, `Reclaim`, `NameSwitch` |
| Lane change | `async_queue::must_close` / `must_split` | the open buffer belongs to the other lane, or compute-lane uploads are behind |
| Untracked wraps | `title_wraps_untracked` | a buffer without intra fences never joins |

A frame of ~240 encoders never reaches 448, so `Full` and `BudgetSplit` are rare.
At heavy-frame CPU encode times of 15 to 30 ms, the 2 ms age rule alone commits
about 8 to 15 buffers. The rest are forced commits at CPU waits, held writes and
copies, settles and present. Age commits exist to start the GPU early, and forced
commits are correctness points: a CPU wait needs its serial on the GPU. No commit
cause is redundant by construction, so cutting buffers trades GPU overlap for CPU
time, and no lossless lever exists here without timing data. Next step: read
`cb_commit_age/full/forced/other` and `cb_forced_*` from one profiled frame. If
`age` dominates, try `VICTORY_METAL_OPEN_CB_AGE_US=4000` as a measured A/B.

## Why a frame has 138 render encoders

Every render-pass break is counted by `encoder_break` (`[vm-frame-profile] breaks=`):

- `RenderAttachments`: the next draw binds other targets. This is inherent.
  `RenderTrailingNulls` is the share that differs only in trailing null RTV slots
  at plan level 0.
- `RenderNext.<op>`: a non-draw op follows: `Compute`, `ClearRtv`/`ClearDsv`/
  `ClearRects`, copies, `UavBarrier`, `Resolve`, `Upscale`, `Rt`, `WriteBuffer`.
  The merge planner (`TBDR_MERGE_INDIRECT=3`, default) folds barriers between
  read-only draws of the same targets. `SAME_ATTACH_MERGE` and `TBDR_HOIST_OTHER`
  are the opt-in levers for writers and value writes.
- `SameAttachments`: a pass reopened on the same targets right after a barrier.
  This is the merge levers' census.
- `RenderWriterTranslate`, `RenderDepthConflict`, `RenderSamplesClear`: indirect
  argument translation behind a writer, a depth state conflict, and a shader
  sampling a cleared DSV.
- `Present`, `DepthSyncBlit`/`DepthSyncConvert` (blit and compute encoders around
  passes), `Upload`, `Writeback`, `IndirectTranslate`.

## The lever: `VICTORY_METAL_TBDR_PASS_DIET=1|shadow`

Choice. Both merge lines (`SAME_ATTACH_MERGE` and the W12-126/132 image-writer
heads) already have owners. Cutting command buffers trades GPU overlap without
evidence. That leaves the store scan's `Blocker::Draw` as the largest gap with a
lossless fix. For depth and stencil planes, the backend already knows exactly which
depth views a draw can reach. It must, or depth synchronization would serve stale
samples.

Rule. A depth or stencil store that the base plan and `TBDR_STORE_ELIDE` keep is
skipped (`DontCare`) when the scan after the pass reaches a full clear or a
covering discard of the plane. The scan passes only `Order`/`Inert` ops, foreign
discards, and draws that meet all of these:

1. They bind no attachment that touches the plane (`Plane::touches`).
2. They write no memory or image.
3. They are proven blind (`slots_blind`): either no view heap or no image slot
   (`no_depth_views`), or the plane's texture tracks its depth views, the heap has
   a view map in the submission's snapshot, at least one complete slot list exists
   (exact heap slots, or both resolved image lists), and no slot of any list names
   the texture or its guest resource (`AttachmentDepth::named_by`).

Exclusions:
- Color planes: no view map exists for them.
- Readback targets (`writeback`): already excluded before any elision.
- Submissions with a light, depth-index or scene-writer trace.

Where the code lives:
- Core: `crates/victory-gpu/src/backend/metal_render/pass_diet.rs`, with 7 unit tests.
- Glue: `TilePlan::diet` and `draw_blind` in `metal_render.rs`, about 45 lines;
  the file is now 400,918 B.
- Launcher: `CALLER_LEVERS` entry 113, with no duplicates (the existing uniqueness
  test covers it).

`shadow` keeps every store. It logs `[vm-tbdr-pass-diet] mode=Shadow
store_elided_depth=… store_elided_stencil=… elided_via_draws=… draws_looked_past=…
bytes_saved=… saved_mb=… mismatch=0 kept_draw=…/…MB kept_draw_sampling=…
kept_other=… kept_clear=… kept_end=…` at powers of two of its skips. A skip that
the effect-based `reference_dead` disagrees with keeps its store and counts
`mismatch`.

Formal proof: `scripts/formal/tbdr_pass_diet/check.py` (TLC), see `MAP.md` there.
The base model passes at N=3 (472,392 distinct states) and N=4 (25,509,168). 17 of 17 mutations are
killed, including the two assumption checks.

Projected savings. These are ceilings, not measurements. One D32S8 store is
2560×1440×5 B = 18.4 MB at native 1440p (Series X RT) and 10.4 MB at 1080p. On M3
Max (~400 GB/s) that is about 26 to 46 µs of DRAM traffic per elided store. The
pattern it targets is a scratch depth buffer reused per view or cascade, with draws
into other targets between its passes and a `ClearDsv` before its next use. Ten such
stores a frame would save 100 to 185 MB, about 0.25 to 0.45 ms of bandwidth time,
much of it hidden behind ALU-bound passes. The real count is `saved_mb` divided by
the frame count from one `shadow` run. The sum of `kept_draw_sampling` and
`kept_other` shows what still blocks.

## Measuring the split (one Mac run)

`VICTORY_METAL_FRAME_PROFILE=1 VICTORY_METAL_TBDR_STORE_ELIDE=shadow
VICTORY_METAL_TBDR_PASS_DIET=shadow VICTORY_METAL_SAME_ATTACH_MERGE=3`, Series X, heavy
window ≥ 300 s. Read these lines:
- `breaks=`: the render and compute encoder causes.
- `cb_commit_*` and `cb_forced_*`: the 42 command buffers.
- `[vm-tbdr-store-elide]` and `[vm-tbdr-pass-diet]`: `mismatch` must be 0, and the
  lines give `bytes_saved` and the `kept_*` split.
- `[vm-tbdr] same_att_v2_*`: the merge lever's ceiling.
