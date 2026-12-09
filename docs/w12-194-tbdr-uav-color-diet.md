# W12-194: render passes ended by guest barriers, and `VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS`

Base `880369ca` (`t3/veha12-wave12-5`). The devbox has no Metal device. The counts
below come from Mac run logs already on the devbox
(`~/formal/tbdr-head-writes-merge/data/*.sel.log`, W12-121/126, Series X RT and Series S
3D windows with `VICTORY_METAL_FRAME_PROFILE=1`). They match the brief's split
(`RenderNext.UavBarrier` 84 to 87/f, `SameAttachments` 21 to 30/f,
`RenderDepthConflict` 11 to 17/f). The brief's own run (`a2_ss_w125_shadow`) is not on
the devbox.

## What `RenderNext.UavBarrier: 86` counts

`encoder_break(RenderNext(tag))` records the op that follows a render pass
(`metal_render.rs`, the draw loop). `UavBarrier` means a guest barrier came next. It does
not mean the next pass binds the same targets. The `[vm-tbdr]` census of the same runs
shows what came after the barrier (per frame, `reasons.py`):

| After the barrier | SX RT `sxw121_gp_rt` | SX `full_async1` | SS `cpu_tbdr2` |
|---|---|---|---|
| a draw of other targets (`diff_targets`) | 43.2 | 46.5 | 39.1 |
| a non-draw op: dispatch, copy, clear (`other_op`) | 47.8 | 47.3 | 51.5 |
| the end of the submission (`no_follower`) | 8.1 | 6.8 | 7.0 |
| a same-target draw that writes memory (`writes`) | 7.7 | 6.4 | 11.5 |
| a same-target barrier naming an attachment (`attachment_barrier`) | 1.1 | 1.4 | 0.7 |
| heads that write memory (`head.writes`, not run candidates) | 145 | 148 | 157 |

Most of the 86 breaks are passes that end anyway: the next work binds other targets or
is not a draw. Keeping the encoder open across the barrier would save nothing there.

`SameAttachments` (21/f on SX RT) counts passes that reopen on the targets of the
previous pass. `adj.py` and `gaps.py` on the GPU-profiled SX RT run split them like this:
- 8.6/f are adjacent, with no encoder between the passes (294 MB/f). Depth conflicts
  explain them (`RenderDepthConflict` 10.7/f, about 65 MB per split from the regression in
  `regress.py`).
- About 5/f have compute, copy, `WriteBuffer` or translate encoders between them. That is
  reordering work (`TBDR_HOIST_OTHER`), not barrier work.
- At most 1.2/f (48 MB/f) end at a barrier alone (`barrier_reopen_bound`).

## Can the render encoder keep the barrier in the pass?

Yes, and it already does. `Render::Barrier` encodes
`memoryBarrierWithScope:afterStages:beforeStages:` inside the render encoder
(`native/victorymetal/src/unix/winemetal_unix.c:1226`, `victory-metal` `pass.rs`). The
direct rule and `VICTORY_METAL_SAME_ATTACH_MERGE` writer runs use it (`fenced_store`).
No bridge work is missing. A same-target pass still ends at a barrier for these reasons:

1. **Its head writes memory** (`head.writes`, about 150/f of candidates). Those are
   writer runs. `SAME_ATTACH_MERGE=3` covers them, and it is off by default. Its owners
   are W12-126 and W12-132.
2. **Depth write and sample in one pass** (`depth_write_read`, `RenderDepthConflict`).
   Apple GPUs forbid sampling a depth texture in a pass that writes it, in either order.
   No barrier inside the pass makes that legal, so these splits are inherent.
3. **The barrier names an attachment** (`attachment_barrier`, 0.7 to 1.4/f). The base
   rule refused every such barrier. This lever lifts that refusal.

## The lever: `VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS=1|shadow`

Rule. A read-only run (`TBDR_MERGE_INDIRECT=2|3`, `3` the default) also crosses a guest
barrier that names one of its attachments, provided the barrier names resources. A
barrier with an aliasing, list-join or console-sync scope, or with a UAV barrier naming no resource (`BarrierScope::named_only`),
still ends the run. The lever is off while `SAME_ATTACH_MERGE` writer runs are on.

Why it is sound:
- Every draw of the run writes only its attachments.
- Color: every draw binds the same subresource as a render target. That subresource is
  in `RENDER_TARGET`, which no shader may read. A barrier naming the resource can only
  transition another subresource, which no draw of the run renders to.
- Depth: a transition between a writer of the attachment and a sampler of it, in either
  order, is already refused by the run's depth write/read rule.

`W12-113` (`~/formal/tbdr-attachment-barrier`, Z3) proved the same lift legal. It found the
same ceiling and did not ship it.

Check. Before the real plan, the planner plans a scratch copy with the lever. It checks
every run that crosses such a barrier against `reference_sound`, which is written apart
from the planner (draws of the head's targets only, read-only, named barriers only, no
depth writer with a sampler). With `1`, any mismatch keeps the submission's base order.
`shadow` never changes the order. Both modes log:

`[vm-tbdr-uav-in-pass] mode=… submissions=… runs=… encoders_saved=… barriers_crossed=…
saved_mb=… mismatch=0 kept_whole=…`

Where the code lives: `metal_render/uav_in_pass.rs` (core, 12 unit tests);
`merge_plan.rs` (the crossing rule factored into `named`/`base_crosses`, plus the
pre-pass); `BarrierScope::named_only`; `CALLER_LEVERS` entry 113, with no duplicates.
`metal_render.rs` is 397,949 B after W12-194b.

Formal model: `scripts/formal/tbdr_uav_color_diet/` (TLC, see `MAP.md`). Base and lifted
models pass at N=5 (395,661 distinct states). 13 of 13 mutations are killed, and a
witness shows that the lever does merge.

Projected savings. These are ceilings from the measured block rates, not a Mac
measurement. Expect 0.7 to 1.7 fewer render encoders per frame, and 16 to 70 MB/f less
load and store (`same_att_v2_blocked_load_store_mb`: SS 16 MB/f, SX 70 MB/f). At about
400 GB/s on M3 Max that is about 0.04 ms on SS and 0.17 ms on SX. W12-113's per-arm
ceilings were 0.06 to 0.26 ms. That does not bring 147 encoders down toward 60. No sound
lever can: that would need about 87 fewer passes, and the census above shows that most
barrier-ended passes are followed by other targets or non-draw work.

## W12-194b: review fixes (Astra Max on `34bd3879`)

1. **Dynamic state across command lists (P1).** Draws of two lists of one execute
   already shared a render encoder when nothing split them, lever or not. A draw records
   `stencil_ref` and `blend_factor` as `None` until its list sets them, and the encoder
   skipped `None`, so list 2 inherited list 1's stencil reference 7. The encoder now sets
   both on every draw (`pass_state::list_dynamic_state`): `None` is 0, the D3D12 list
   default and a new Metal encoder's. The redundant-state filter drops the repeats, so
   only a change emits a command. The other per-draw state (pipeline, depth-stencil
   state, rasterizer with depth bias, viewport, scissor) is already set on every draw.
   The lever also refuses a run whose lifted gap spans a list boundary (`list_starts` now
   reaches `plan_merge_order`; counted as `kept_list`). The `[vm-tbdr]` census has no list
   index, so how many of the 0.7 to 1.4/f `attachment_barrier` blocks are intra-list is
   still open: `kept_list` in a Mac run's log gives it.
2. **Mixed barrier batches (P2).** `BarrierScope` keeps `any_uav` for a UAV barrier
   naming no resource, joins included. The lever lifts only `named_only` scopes.
3. **Reference check (P2).** `reference_sound` reads each draw from the op itself
   (`MetalDrawCmd`, a fresh `samples_attachment` resolution) and each barrier from its
   scope. It does not read the planner's `draws`. `reference_placement` checks the
   scratch order: ops outside the runs stay in place, and each run becomes one of its
   barriers, its draws in order, then the same barrier.
4. **One run at a time (P2).** The scratch plan approves each run on its own
   (`approved[head]`). The real plan crosses named barriers only for approved heads,
   which reproduces those runs exactly. A run that diverges keeps the base order. The
   reference's depth rule is now the planner's: a writer and a sampler must be two
   different draws. So a stencil writer that samples read-only depth may head a run of
   plain draws.
5. **Folded clears (P2).** When a clear of the head's attachment comes right before the
   head, the hoisted barrier unfolds it. The run then saves one pass less (unless the base
   plan hoists one too). A run that nets zero is not lifted (`kept_clear`).

The log line gains `kept_list=` and `kept_clear=`. TLC results are in
`scripts/formal/tbdr_uav_color_diet/MAP.md`.

## W12-194c: review fixes (Astra Max on `d4e43386`)

1. **Fresh encoder state.** `RenderPassState` starts with blend color 0 and stencil
   reference 0, the values of a new Metal render encoder. A draw that sets neither adds
   no command. A draw with 7 and then one with none still encode 7, then 0.
2. **List boundary before the lifted gap.** `D0 | D1 B D2` passed `kept_list`, and `B`
   was hoisted ahead of `D0`, into the earlier list. A run with a lifted gap must now
   stay in one list from its head to its last draw (`scan_gaps`, and also
   `reference_sound`).
3. **Ops displaced between runs.** The scratch walk now checks every op outside the
   lifted runs. That covers ops before each run, lifted or base-only, the base-only
   runs' own segments and the suffix. Any displaced op drops all approvals and counts a
   mismatch.
4. **Approved heads that vanish.** The real plan must reproduce exactly the approved
   runs (`LiveRuns`). An approved head that is absorbed into another run, or never
   heads one, means the plan diverged. The submission then keeps its base order, counts
   a mismatch and reports no savings. The tally is noted after this check.
5. **Several unfolded clears.** The planner now counts the exact passes that the clears
   before the head take once the barrier parts them (`unfolded_clear_passes`). In the
   base plan some of those clears fold into the head's pass
   (`plan_clear_run` with and without the head). After the split they take one pass
   each with `FOLD_CLEAR_PASS=0`, or their batches with `1`. A run that saves no pass
   net of them is not lifted. For example, three RTV clears with two lifted gaps take 3
   passes and save 2, so the run is refused as `kept_clear`.

## W12-194d: review fixes (Astra Max on `768f0063`)

1. **A diverged plan is the lever-off plan.** A diverged plan used to keep the
   submission order, which dropped base-only runs that the lever-off plan still merges.
   `settle` now checks the approved runs before the real plan in both `1` and `shadow`.
   It plans the order crossing named barriers only for the approved heads and checks
   that order with `LiveRuns`. If the check fails, the approvals are dropped, the
   mismatch is counted and no savings are reported. The real plan then runs without
   approvals, which gives exactly the lever-off order. `shadow` always drops the
   approvals after the check, so it reports the same mismatch and savings as `1`.
2. **Clears behind disjoint markers.** With `VICTORY_METAL_CLEAR_FOLD_BARRIERS`, the
   base plan moves a disjoint marker ahead of the clears before the head, so those
   clears fold into the head's pass. The backward clear scan now collects clears and
   markers and keeps the clears that the encoder's own `barrier_order` leaves right
   before the head (`clear_batch::clears_next_to`). Three RTV clears behind a disjoint
   marker, with two lifted gaps, are now refused as `kept_clear` with
   `FOLD_CLEAR_PASS=0` and net one saved pass with `1`.

## Color-plane dead store elision

`VICTORY_METAL_TBDR_STORE_ELIDE` (W12-151) already elides color stores. `Plane` is
generic, and a color target is its plane 0. It skips the store when a full `ClearRtv`
or a covering discard comes first, looking past barriers and depth transitions. What it
cannot look past is a draw, because a draw may sample any texture.

W12-182 lifted that limit for depth planes only, using the depth view maps
(`DepthHeapViews`). Color textures have no view map, so a draw with a view heap may
sample any color target, and no draw can be proven blind to one. A color version would
need view-heap tracking of color SRVs first. That is new bookkeeping on the hot heap-write
path, and this task does not build it.

The measured ceiling also stays unknown until one Mac run reads the store elision line.
Run `VICTORY_METAL_TBDR_STORE_ELIDE=shadow` and read the `[vm-tbdr-store-elide]` color
counts and `kept_draw`. A 1440p RGBA16F store is 29.5 MB, and a draw blocks every such
store.

## Measuring (one Mac run)

`VICTORY_METAL_FRAME_PROFILE=1 VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS=shadow
VICTORY_METAL_TBDR_STORE_ELIDE=shadow`, heavy window ≥ 300 s. Read these:
- `[vm-tbdr-uav-in-pass]`: `mismatch=0`, plus `encoders_saved` and `saved_mb` per frame.
- `[vm-tbdr] tbdr_blocked_reason=attachment_barrier`: should be 0 with `=1`.
- `breaks=`: `SameAttachments` and `RenderNext.UavBarrier` should each drop by
  `encoders_saved` per frame.
