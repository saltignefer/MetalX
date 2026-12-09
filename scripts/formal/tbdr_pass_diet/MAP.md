# TBDR depth stores past blind draws (W12-182)

`VICTORY_METAL_TBDR_PASS_DIET=1|shadow`, in
`crates/victory-gpu/src/backend/metal_render/pass_diet.rs` (core) and
`TilePlan::diet` / `draw_blind` in `metal_render.rs` (glue).

Run `TMPDIR=/work/tmp python3 scripts/formal/tbdr_pass_diet/check.py`
(TLC; the script writes the TLA+ module, since the asset policy admits no
`.tla` file). `--n 4` runs the base model on four-op tails.

## Model

A state is a submission tail of `N` ops and a plane `p` (`x` depth, `xs`
stencil, `v` a view) whose store the pass before the tail would make.
Planes and aliasing as in `tbdr_store_elide`: memory regions are shared
exactly when `Plane::touches` holds (`OverlapIsTouch`). Ops: barrier
(`order`), any other op (dispatch, copy, resolve, upscale, RT build), draws
of unknown sight, draws of exact sight `s` (the one view their complete slot
lists reach, or `none`), each binding `x`/`v`/`z` and writing memory or
not, full/depth-only/stencil-only/partial clears and discards. Each op's
observed bytes are recorded; the submission end observes all memory
(present, readback, next submission).

- `StoreSafe`: if the planner skips `p`'s store, a run after a pass that
  stored `p` and one after a pass that left it as garbage observe the same
  bytes at every op and at the end. That rules out a read of a lost write
  (RAW, through samples, attachment loads, UAV/memory reads, copies,
  resolves, present and readback) and a changed final state (WAW). Dropping
  a store adds no write, so it cannot create a WAR hazard.
- `RefAgrees`: the scan's skip implies the effect-based `reference_dead`
  (the `mismatch` check of both modes).

## Verdicts

| Run | Invariant | N | Result |
| --- | --- | --- | --- |
| base | OverlapIsTouch, StoreSafe, RefAgrees | 3 | pass, 472,392 distinct states |
| base | OverlapIsTouch, StoreSafe, RefAgrees | 4 | pass, 25,509,168 distinct states |
| D1 memory-writing draw passes | StoreSafe, RefAgrees | 3 | killed |
| D2 draw binding the plane passes | StoreSafe | 3 | killed |
| D3 draw of unknown sight passes | StoreSafe, RefAgrees | 3 | killed |
| D4 `named_by` is plane equality | StoreSafe, RefAgrees | 3 | killed |
| D5 `named_by` ignores the resource (wrapper) | StoreSafe | 3 | killed |
| D6 `named_by` ignores the texture (view) | StoreSafe | 3 | killed |
| D7 dispatch/copy passes | StoreSafe | 3 | killed |
| D8 submission end counts as dead | StoreSafe | 3 | killed |
| D9 partial clear overwrites | StoreSafe | 3 | killed |
| D10 discard ignores mip | StoreSafe | 3 | killed |
| D11 depth clear also covers stencil | StoreSafe | 3 | killed |
| D12 attachment aliases ignored | StoreSafe | 3 | killed |
| A1 a barrier reads memory | StoreSafe | 3 | killed |
| A2 a draw with no reachable view samples | StoreSafe | 3 | killed |

17 of 17 mutations killed.

A1 and A2 name the assumptions the code rests on. A1 is the one
`tbdr_store_elide` documents. A2: a draw `slots_blind` proves blind reads no
view of the texture. That holds as far as depth synchronization holds:
it refreshes every depth texture a draw samples from the same heap
snapshot, image slots and exact heap slots, so a missed view would already
be a stale depth sample there. The glue asks for more than the merge
planner's `refine_sampled`: the plane's texture must track its depth views
(`tracks_depth_views`), the view heap must have a view map, and every slot
list that exists is checked.
