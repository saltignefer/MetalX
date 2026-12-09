# Samples bounded by the view's min LOD (W12-160b, W12-160c, W12-160d)

`VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD=1`, in
`crates/victory-shader/src/emit/lower/sample.rs` (`view_clamp`,
`view_level`, `view_floor`). It is called from the image-sample lowering in
`crates/victory-shader/src/emit/lower.rs`.

Run `~/formal-venv/bin/python -I scripts/formal/sample_view_min_lod/check.py`.
It needs Z3: `uv venv` + `uv pip install z3-solver`.

## Why not a sliced view (W12-160, replaced)

Binding a view from `floor(min_lod)` fixes implicit `Sample`. Explicit levels
break on it, though: `SampleLevel(l)`, `Load(l)` and `GetDimensions(l)` read
resource level `first + floor(min_lod) + l`. Neither MSC nor direct MSL
subtracts the shift. The mutations `slice_view` and `slice_shift` record this.

## Model

- Levels are counted from the view's first level, which is unchanged.
- The descriptor `min_lod` is `m >= 0`. On `Shown::Coarser` it is the finest
  filled level `k`, for any view type.
- The view table holds `round(m * 256)`.
- MSC's own descriptor clamp (`honored`) is left free, so the properties hold
  whether MSC applies it or drops it.
- A `sampleLevel` standing in for an implicit sample passes
  `max(x, max(cl, v) - sb)`. The stand-ins are a cube with gradients, the
  offset fallback outside a fragment, and the no-quad fallback of a
  `[1, 1, 1]` compute group. Every host adds the sampler's bias `sb` to
  `sampleLevel`. The level read is `max(x + sb, floor)` whether or not the
  host also applies the descriptor floor.
- Implicit ops take the sampler bias the host adds, `implicit_bias`, as a free
  parameter. Under the MSC/D3D12 contract the host adds `sb` before the floor.
  Direct MSL leaves a descriptor sampler's bias out of `sample` and
  `sample_compare` (`msl/ops.rs`, `implicit`). That omission predates the
  switch. The model makes no claim that direct MSL matches D3D12's biased
  level. `BiasGap` proves only that the switch adds no error of its own there.
- A heap index at or past the table's 2^21 slots reads a floor of 0.
- `SampleLevel(l)` is modelled with sampler bias 0 only. With a positive bias
  and `l` under the floor it reads `floor + sb` (pre-existing `view_min_lod`,
  not changed by the switch).
- `Load` and `GetDimensions` model only the mip index the shader passes.
  D3D12's zero return for a `Load` past the view's levels is not modelled.

## Properties

- `NoUnder`: no implicit or stand-in sample reads a level finer than `floor(m)`.
- `NoUnfilled`: no implicit or stand-in sample reads a level finer than `k`.
- `Close`: a stand-in sample's level, and an implicit one's under the MSC/D3D12
  contract, is within 1/512 of D3D12's `max(x + sb, cl, m)`.
- `BiasGap`: where the host leaves `sb` out of implicit ops (direct MSL), the
  implicit level is within 1/512 of D3D12's at `sb = 0`.
- `NoAlias`: past the table, no sample reads coarser than D3D12 at the bias
  the host adds.
- `Level`: `SampleLevel` (sampler bias 0) stays within 1/512 of D3D12's level.
- `Load`: `Load(l)` passes mip index `l` (no view shift).
- `Dims`: `GetDimensions(l)` passes mip index `l` (no view shift).

## Mutations (each killed)

`off`, `only_with_cl`, `min_not_max`, `floor_quant`, `bias_after` (the
stand-in floor taken before the sampler's bias, W12-160c), `implicit_bias_after`,
`cmp_skipped`, `index_clamp` (past the table, the last slot's floor),
`slice_view`, `slice_shift`.
