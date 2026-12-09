# TBDR store/load elision past barriers (W12-151)

`VICTORY_METAL_TBDR_STORE_ELIDE=1|shadow`, in
`crates/victory-gpu/src/backend/metal_tbdr_store_elide.rs`.

Run `TMPDIR=/work/tmp python3 scripts/formal/tbdr_store_elide/check.py`
(TLC; the script writes the TLA+ module, since the asset policy admits no
`.tla` file).

## Model

A state is a submission tail of `N` ops and a plane `p`. Planes `x`/`xs`
(depth and stencil of one subresource), `y` (another mip), `v` (another
texture of the resource), `w` (another resource of the texture), `z`.
Memory is a set of regions; two planes share one exactly when
`Plane::touches` holds (`OverlapIsTouch`). Ops: barrier/depth transition
(`order`), any other op, draws (into `x`/`v`/`z`, writing memory or not),
resourceless draws, full clears, depth-only and stencil-only clears,
partial clears, discards of the resource, one mip, a view and a wrapper.
Every op's observable bytes are recorded, and the submission end observes
all memory.

- `StoreSafe`: if the planner skips `p`'s store, a run after a pass that
  stored `p` and one after a pass that did not observe the same bytes.
- `LoadSafe`: if the planner skips `p`'s load, every byte of `p` is the
  discard's undefined value.

## Verdicts

| Run | Invariant | N | Result |
| --- | --- | --- | --- |
| base | OverlapIsTouch, StoreSafe, LoadSafe | 4 | pass, 1,594,323 states |
| M1 draws pass | StoreSafe | 3 | killed |
| M1b draws not binding the plane pass | StoreSafe | 3 | killed |
| M2 dispatch/copy passes | StoreSafe | 3 | killed |
| M3 partial clear overwrites | StoreSafe | 3 | killed |
| M4 aliases ignored | StoreSafe, LoadSafe | 3 | killed |
| M5 submission end counts as dead | StoreSafe | 3 | killed |
| M6 discard ignores mip | StoreSafe, LoadSafe | 3 | killed |
| M9 resourceless draw into the plane passes | StoreSafe | 3 | killed |
| M10 depth clear also covers stencil | StoreSafe | 3 | killed |
| A1 a barrier reads memory | StoreSafe | 3 | killed |
| L1 memory-writing draw passes | LoadSafe | 3 | killed |
| L2 other op passes | LoadSafe | 3 | killed |
| L3 clears pass | LoadSafe | 3 | killed |

A1 shows that the result depends on the assumption the code makes: a
`UavBarrier` or `DepthToNative` reads no texture contents. In the encoder a
barrier is a memory barrier or a hazard boundary, and `DepthToNative` only
calls `uav_exit`; a later native depth copy is made by the op that needs it,
and that op is a draw or other op, which stops the scan.

# Trimmed color attachments (#5969 L7-A, `TrimColor`)

`VICTORY_METAL_TBDR_TRIM_COLOR=1|shadow`, in
`crates/victory-gpu/src/backend/metal_tbdr_trim_color.rs` (`plan`, twins),
`metal_submit_plan.rs` (`trim_color_mask`, `TrimKey`, `trimmed_twin_fits`)
and the color loop of the draw pass in `metal_render.rs`. Loopy's model,
run by the same `check.py` (`trim_*` runs, design at C=3, K=2).

A state is one render pass: bound color slots and their formats, a depth
attachment (and a folded depth clear), folded color clears, 1..K draws
(written slots, depth use, trimmed twin: none, exact, or built for other
formats), depthless twins, and a resolve right after the pass.

- `TrimSafe`: the trimmed pass binds an attachment, every draw's pipeline
  formats equal the pass's, and every draw read, slot memory and resolve
  destination equals the whole pass's.

| Run | Code site | Host test |
| --- | --- | --- |
| design (BaseValid, TrimSafe) | `metal_tbdr_trim_color::plan` | `trimmed_passes_see_and_leave_what_whole_ones_do` (proptest) |
| FoldedClear | `trim_color_mask` `folded_clears`; the pass passes every `Clear` load | `unwritten_colors_trim_only_as_a_whole_...` |
| WrittenSlot | `trim_color_mask` `written` | same |
| LastAttachment | `trim_color_mask` `bound & !trim == 0 && !has_depth` | same |
| ForeignTwin | `TrimKey` (all formats), `TrimTwins::get`, `trimmed_twin_fits` | `twins_are_found_by_every_format_...`, `a_trimmed_twin_fits_only_...` |
| NoTwin | `plan` readiness | `a_pass_trims_with_the_twins_of_all_its_draws` |
| DepthBeforeOmit | `plan`: `has_depth = depth && !omit_depth`, after `check_omit()` | `unwritten_colors_...`, proptest |
| ReadyFirstDraw | `plan` readiness over all draws | `a_pass_trims_with_the_twins_of_all_its_draws` |
| WrittenFirstDraw | `plan` `written` over all ops | same |
| ResolveOnTrimmed | `resolve_store` in `inline_resolve` | `an_inline_resolve_never_lands_on_a_trimmed_slot` |
| A_Fetch (assumption) | MSL writes `[[color(n)]]`, no framebuffer fetch | none |
| A_A2C (assumption) | alpha-to-coverage reads slot 0's alpha: `trim_writes` counts slot 0 as written | `alpha_to_coverage_writes_slot_0` |
| witnesses (must fail) | trims are reachable | `the_model_reaches_trims_of_every_kind` |
