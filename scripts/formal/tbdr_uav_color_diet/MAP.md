# Read-only passes across barriers naming their attachments (W12-194)

`VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS=1|shadow`, in
`crates/victory-gpu/src/backend/metal_render/uav_in_pass.rs`, hooked into
`plan_merge_order` (`metal_render/merge_plan.rs`).

Run `TMPDIR=/work/tmp python3 scripts/formal/tbdr_uav_color_diet/check.py`
(TLC, `~/formal/tla2tools.jar`; about 15 minutes at N=5). The script writes
the TLA+ module, since the asset policy admits no `.tla` file.

## Model

A state is one submission of `N` ops that a D3D12 title may record: every
two conflicting accesses (RAW, WAR, WAW) have a barrier naming the resource
between them (`Legal`). The ops:

- Draws into color attachment `A` and depth attachment `Z`: plain, writing
  `Z`, sampling `Z` directly or through another view of its resource,
  storing to or loading buffer `U`, an image store to or a sample of mip 1
  of `A`'s resource (`M`), a sample of `T` (placed over `A`'s memory). A
  draw into other targets that samples `A`.
- Barriers naming `A`'s resource, `Z`'s resource, `U`; a UAV barrier naming
  none; an aliasing barrier or other whole scope (`BarrierScope::all`).
- A copy or readback of `A`; a dispatch or copy writing `U`.

`Same` compares two executions op by op and at the end: D3D12 order with
every write visible at once, and the planned order run as Metal runs it.
In Metal, consecutive draws of one target set share a pass with `A` and
`Z` in tile memory, a shader reads stored memory, a sample of `Z` in a pass
that writes `Z` is undefined in either order, and shader stores become
visible only past the next barrier. `Kept`: the plan drops only barriers.

## W12-194b additions

- `dWS`: a draw that writes Z's stencil plane (`S`, tiled and stored like
  `A`) through a view whose depth is read-only, and samples depth. The
  planner counts stencil as a write (`writes_depth`) and excludes a draw's
  own pair, as `barrier_merge_in_run` does. Metal leaves a depth sample
  undefined when another draw of the pass writes the depth plane.
- `bAU`: a batch naming A's resource plus a UAV barrier naming none
  (`BarrierScope::named_only` is false). Neither rule crosses it.
- Alphabet `lists` (d0, dR, dW, dS, bA, bZ, bAny, cA): a second command list
  from op `lb`, and `dR`, a draw after its list set stencil reference 7.
  Every draw observes its reference. The encoder sets 0 for a draw that
  records none (`list_dynamic_state`); M17 keeps the encoder's value.
- `Plan` lifts a run whole or not at all (`approved`). A run with a lifted
  gap that spans a list boundary anywhere from its head to its last draw is
  planned by the base rule (W12-194c). `NoListHoist` checks that no barrier
  naming an attachment moves past a draw of another list. M20 is the
  W12-194b rule, which checked only the lifted gaps: `D0 | D1 bA D2` hoists
  `bA` ahead of `D0`.

## Verdicts (base and lifted at N=5, M5 at N=5, W1, W2 and the other mutations at N=4)

| Run | Alphabet | Invariant | Result |
| --- | --- | --- | --- |
| base (lever off) | core | Same, Kept, NoNamedMerge | pass, 823,988 distinct states |
| lifted (lever on) | core | Same, Kept, NoMixedLift | pass, 823,988 distinct states |
| base_lists | lists | Same, Kept, NoNamedMerge, NoListHoist | pass, 90,156 distinct states |
| lifted_lists | lists | Same, Kept, NoListLift, NoListHoist | pass, 90,156 distinct states |
| W1 the lever merges across a named barrier | core | NoNamedMerge | reached |
| W2 a stencil writer sampling depth heads a lifted run | core | NoStencilRun | reached |
| M1 lift aliasing/whole barriers | core | Same | killed |
| M2 no depth write/sample rule | core | Same | killed |
| M3 depth rule one way only | core | Same | killed |
| M4 member storing to a buffer | core | Same | killed |
| M5 cross a copy in the gap (needs `d bA cA bA d`, so N=5) | core | Same | killed |
| M6 barrier only after the run | core | Same | killed |
| M9 barrier dropped | core | Same | killed |
| M10 wrapper view not a sample | core | Same | killed |
| M12 head storing to a buffer | core | Same | killed |
| M13 depth rule against the head only | core | Same | killed |
| M14 member with an image store | core | Same | killed |
| M15 head not in the run's depth summary | core | Same | killed |
| M16 lift a mixed named + unnamed batch | core | NoMixedLift | killed |
| M17 encoder keeps an earlier list's stencil reference | lists | Same | killed (also with the lever off) |
| M18 lifted gap across a list boundary | lists | NoListLift | killed |
| M19 excuse the depth sample of a stencil writer | core | Same | killed |
| M20 list rule on lifted gaps only (W12-194b) | lists | NoListHoist | killed |
| A1 title samples its bound color subresource | core | Same | violated (the contract the lever relies on) |

18 of 18 mutations are killed (17 planner or encoder mutations, 1 assumption check).

M16, M18 and M20 are killed only by their rule invariants. With them, `Same`
still holds at N=4, because the encoder resets the stencil reference. So in
this model those three rules are defence in depth, not soundness conditions.
M17 is the base bug Astra found: draws of two lists share a pass with no
barrier between them.

## Not modeled

- The direct rule's runs (non-read-only heads, `BarrierMerge::Direct`): the
  lever does not change their crossings.
- Writer runs (`VICTORY_METAL_SAME_ATTACH_MERGE`): the lever is off with them.
- Stencil reads (the stencil test reads the tile in both executions), and
  samples of the stencil plane.
- Blend color: it follows the stencil reference's path (`list_dynamic_state`).
- Folded clears and the encoder count (`kept_clear`, `unfolded_clear_passes`),
  the scratch walk (`count`) and the real plan's check (`LiveRuns`): unit
  tests only.
