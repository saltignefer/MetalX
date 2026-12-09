#!/usr/bin/env python3
"""Z3 model of VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD (W12-160b/c/d, emit/lower/sample.rs).

The view binds its D3D12 levels unchanged (first, count): no sliced view.
The SRV's ResourceMinLODClamp, rebased onto the view (`view_mips`) and raised
to the finest filled level on Shown::Coarser (COARSER_SLICE_VIEW=0, any view
type: 2D, 2D array, cube, 3D), is the descriptor's min_lod `m >= 0`. The view
table holds it as `w = round(m * 256)`; the shader reads `v = w / 256`.

Metal semantics modelled (levels relative to the view's first level; the
sampler clamps the level to [0, count - 1]). `x` is the computed level plus
the instruction's bias, `sb` the sampler's LOD bias (finite: the console's
signed 5.8 range), `honored` whether the host also applies the descriptor's
min_lod (unknown: proven both ways):
  implicit Sample / SampleBias / SampleGrad / SampleCmp:
      level = clamp(max(x + isb, operand[, m])), operand = the DXIL clamp
      operand (0 when undefined).
      Switch on:  operand = max(cl, v)   (`view_clamp`; cl the instruction's
      clamp, else 0).
      `isb` is the sampler bias the host adds to an implicit op, a free
      parameter (`implicit_bias`): sb under the MSC/D3D12 contract (bias
      added before the floor; SampleGrad's 2^sb gradient scale counts as
      that), 0 in direct MSL, whose sample / sample_compare leave the
      descriptor sampler's bias out (msl/ops.rs `implicit`, pre-existing and
      untouched by the switch). Close and NoAlias compare with D3D12 at the
      bias the host adds: they prove D3D12's bias-before-floor level under
      the MSC/D3D12 contract and, under direct MSL's omission, only that the
      switch adds no error of its own (BiasGap); they claim nothing about
      direct MSL matching D3D12's biased level.
  stand-in SampleLevel, switch on: the cube with gradients, the non-fragment
  offset fallback and the [1, 1, 1] compute group's no-quad fallback
  (`compute_sample`) all pass p = max(x, max(cl, v) - sb) (`view_level`).
  Every host adds sb to SampleLevel (MSC; direct MSL's
  `level(fmax(l + sb, vm_ml))`) and may then apply the descriptor's min_lod:
  it reads clamp(max(p + sb[, m])) = clamp(max(x + sb, cl, m)) exactly
  (within the table's 256ths) whether or not it does. The shader knows sb
  for an immediate sampler, and for a heap one where the host binds the
  sampler heap (Metal); the model takes it as known.
  SampleLevel(l), sampler bias 0: level = clamp(max(l, v)) (pre-existing
      view_min_lod; a positive sampler bias with l under v reads v + sb there,
      a pre-existing gap this model leaves out by fixing sb = 0).
  Load(l) / GetDimensions(l): the mip index the shader passes is l (no view
      shift). Only that index is modelled: D3D12's zero return for a Load past
      the view's levels is not.
  A heap index at or past the table's 2^21 slots (`beyond`) reads v = 0
  (`view_floor`'s guard): the sample falls back to the operand it had with
  the switch off, never another texture's floor.
D3D12: implicit level = clamp(max(x + sb, cl, m)); SampleLevel clamp(max(l + sb, m)).

Properties (each must be unsat as a counterexample query):
  NoUnder:     an implicit or stand-in sample's finest level touched,
               floor(level), is never under floor(m): no level under the
               view's clamp is read (#26). Heap index inside the table.
  NoUnfilled:  under Shown::Coarser (filled - first = k > descriptor clamp),
               floor(level) >= k: no unfilled level is read, any view type.
  Close:       the stand-in level, and under the MSC/D3D12 contract the
               implicit level, are within 1/512 of D3D12's
               max(x + sb, cl, m) (the table's 256ths are the only difference).
  BiasGap:     where the host leaves sb out of implicit ops (direct MSL),
               the implicit level is within 1/512 of D3D12's at sb = 0: the
               switch adds no error beyond that pre-existing omission.
  NoAlias:     past the table, no sample reads coarser than D3D12 would at
               the bias the host adds.
  Level:       SampleLevel(l), sampler bias 0, within 1/512 of D3D12's,
               never under floor(m).
  Load:        Load(l) passes mip index l (no view shift).
  Dims:        GetDimensions(l) passes mip index l (no view shift).

Mutations (each must make some property fail):
  off           switch off: operand is cl (0 when undefined), MSC ignores m.
  only_with_cl  view clamp only on `_cl` instructions.
  min_not_max   operand = min(cl, v).
  floor_quant   w = round(m * 256) - 1 (the table under the clamp).
  bias_after    the stand-in floor taken before the sampler's bias:
                p = max(x, max(cl, v)), read as max(p + sb) (W12-160b's P2).
  implicit_bias_after  the implicit operand applied before the bias.
  index_clamp   past the table the index clamps to the last slot, whose
                floor (another texture's) is read.
  cmp_skipped   SampleCmp keeps its own clamp only.
  slice_view    the W12-160 slice: binds from floor(m), shader levels unshifted.
  slice_shift   the slice with SampleLevel / Load shifted back by floor(m)
                in the shader but GetDimensions not.

Usage: check.py   (needs z3-solver; e.g. uv venv + uv pip install z3-solver)
"""
import sys

try:
    import z3
except ImportError:
    sys.exit("z3-solver not installed: uv pip install z3-solver")

STEPS = 256
EPS = z3.RealVal(1) / 512


def rmax(a, b):
    return z3.If(a > b, a, b)


def rmin(a, b):
    return z3.If(a < b, a, b)


def clamp_level(x, count):
    return rmin(rmax(x, z3.RealVal(0)), z3.ToReal(count - 1))


def floor_(x):
    return z3.ToInt(x)


def counterexample(prop, mut):
    first, count, mips, k = z3.Ints("first count mips k")
    m, x, bias, cl, l, other = z3.Reals("m x bias cl l other")
    has_cl, honored, is_cmp, coarser, beyond = z3.Bools("has_cl honored is_cmp coarser beyond")
    # Whether the host adds the sampler's bias to implicit ops (MSC/D3D12) or not (direct MSL).
    implicit_bias = z3.Bool("implicit_bias")
    li = z3.Int("li")
    s = z3.Solver()
    s.add(first >= 0, count >= 1, first + count <= mips, mips <= 16)
    s.add(x >= -40, x <= 40, bias >= -32, bias <= 32, cl >= -4, cl <= 20)
    # The title's clamp relative to the view (view_mips: max(0)), and the
    # descriptor's min_lod: the finest filled level k when Shown::Coarser.
    title_m = z3.Real("title_m")
    s.add(title_m >= 0, title_m <= 20)
    s.add(z3.Implies(coarser, z3.And(k >= 1, k < count, z3.ToReal(k) > title_m)))
    s.add(m == z3.If(coarser, z3.ToReal(k), title_m))

    # View table: w = round(m * 256), v = w / 256.
    w = z3.Int("w")
    s.add(w == floor_(m * STEPS + z3.RealVal(1) / 2))
    if mut == "floor_quant":
        w = w - 1
    # Past the table: the guard's 0, or (index_clamp) the last slot's floor.
    s.add(other >= 0, other <= 20)
    v = z3.If(beyond, other if mut == "index_clamp" else z3.RealVal(0), z3.ToReal(w) / STEPS)

    cl0 = z3.If(has_cl, cl, z3.RealVal(0))
    # Switch on: max(cl, v) on implicit samples.
    if mut == "off":
        operand = cl0
    elif mut == "only_with_cl":
        operand = z3.If(has_cl, rmax(cl, v), z3.RealVal(0))
    elif mut == "min_not_max":
        operand = z3.If(has_cl, rmin(cl, v), v)
    elif mut == "cmp_skipped":
        operand = z3.If(is_cmp, cl0, rmax(cl0, v))
    else:
        operand = rmax(cl0, v)
    # What MSC may add from the descriptor (unknown; both cases).
    floor_op = z3.If(honored, rmax(operand, m), operand)

    shift = 0
    bound_count = count
    if mut in ("slice_view", "slice_shift"):
        shift = rmin(floor_(m), count - 1)
        bound_count = count - shift

    isb = z3.If(implicit_bias, bias, z3.RealVal(0))
    if mut == "implicit_bias_after":
        metal_implicit = clamp_level(rmax(x, floor_op) + isb, count)
    elif mut in ("slice_view", "slice_shift"):
        # Implicit LOD falls by `shift` on the smaller view, which starts
        # `shift` levels in; the rebased clamp, in view levels, is unchanged.
        metal_implicit = clamp_level(rmax(x + isb, rmax(cl0, m)) - z3.ToReal(shift), bound_count) + z3.ToReal(shift)
    else:
        metal_implicit = clamp_level(rmax(x + isb, floor_op), count)

    def d3d_at(sb):
        return clamp_level(rmax(rmax(x + sb, cl0), m), count)
    d3d_implicit = d3d_at(bias)
    # D3D12's level at the bias the host adds to implicit ops.
    d3d_host = d3d_at(isb)

    # Stand-in SampleLevel (`view_level`, all three paths): `bias` is the sampler's,
    # added by every host.
    if mut == "off":
        passed = rmax(x, cl0)
    elif mut == "bias_after":
        passed = rmax(x, operand)
    else:
        passed = rmax(x, operand - bias)
    host_floor = z3.If(honored, m, z3.RealVal(-64))
    metal_standin = clamp_level(rmax(passed + bias, host_floor), count)

    if mut == "slice_view":
        metal_level = clamp_level(rmax(l, rmax(m - z3.ToReal(shift), z3.RealVal(0))), bound_count) + z3.ToReal(shift)
        metal_load = li + shift
        metal_dims = li + shift
    elif mut == "slice_shift":
        metal_level = clamp_level(rmax(l - z3.ToReal(shift), m - z3.ToReal(shift)), bound_count) + z3.ToReal(shift)
        metal_load = li
        metal_dims = li + shift
    else:
        metal_level = clamp_level(rmax(l, v), count)
        metal_load = li
        metal_dims = li
    d3d_level = clamp_level(rmax(l, m), count)

    def far(a, b):
        return z3.Or(a - b > EPS, b - a > EPS)

    if prop == "NoUnder":
        lo = floor_(rmin(m, z3.ToReal(count - 1)))
        s.add(z3.Not(beyond), z3.Or(floor_(metal_implicit) < lo, floor_(metal_standin) < lo))
    elif prop == "NoUnfilled":
        s.add(z3.Not(beyond), coarser, z3.Or(floor_(metal_implicit) < k, floor_(metal_standin) < k))
    elif prop == "Close":
        s.add(z3.Not(beyond), z3.Or(z3.And(implicit_bias, far(metal_implicit, d3d_implicit)),
                                    far(metal_standin, d3d_implicit)))
    elif prop == "BiasGap":
        s.add(z3.Not(beyond), z3.Not(implicit_bias), far(metal_implicit, d3d_at(z3.RealVal(0))))
    elif prop == "NoAlias":
        s.add(beyond, z3.Or(metal_implicit - d3d_host > EPS, metal_standin - d3d_implicit > EPS))
    elif prop == "Level":
        s.add(z3.Not(beyond))
        s.add(z3.Or(metal_level - d3d_level > EPS, d3d_level - metal_level > EPS,
                    floor_(metal_level) < floor_(rmin(m, z3.ToReal(count - 1)))))
    elif prop == "Load":
        s.add(li >= 0, li < count, metal_load != li)
    elif prop == "Dims":
        s.add(li >= 0, li < count, metal_dims != li)
    else:
        raise ValueError(prop)
    return s.check() == z3.sat


SAFETY = ["NoUnder", "NoUnfilled", "Close", "BiasGap", "NoAlias", "Level", "Load", "Dims"]
MUTATIONS = ["off", "only_with_cl", "min_not_max", "floor_quant", "bias_after", "implicit_bias_after",
             "cmp_skipped", "index_clamp", "slice_view", "slice_shift"]


def main():
    ok = True
    for prop in SAFETY:
        bad = counterexample(prop, None)
        print(f"base {prop:12s} {'VIOLATED' if bad else 'holds'}")
        ok &= not bad
    for mut in MUTATIONS:
        killed = [p for p in SAFETY if counterexample(p, mut)]
        print(f"mutation {mut:14s} {'killed by ' + ','.join(killed) if killed else 'SURVIVED'}")
        ok &= bool(killed)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
