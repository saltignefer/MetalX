# Mesh first-lane reads without the exchange (W12-199)

`VICTORY_SHADER_MESH_ALIKE=1`, in
`crates/victory-shader/src/emit/lower/mesh_alike.rs` (`reads`, `alike`). It is
read where `crates/victory-shader/src/emit/lower.rs` plans a wave64 mesh
program's first-lane exchange (`mesh_exchange`, `uniform`) and where it
lowers `v_readfirstlane_b32`.

Run `PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -I scripts/formal/mesh_alike/check.py`.
It needs Z3: `uv venv` + `uv pip install z3-solver`.

## Model

- Console lane `i` is host thread `i`. Console wave `w` is two host waves of
  32: lanes 0..31 and 32..63.
- Off, a run-once first-lane read of a VGPR has both halves publish their own
  first lane in EXEC to LDS, then take the lower half's unless it has none
  (`mesh_first_lane`: two group barriers).
- On, an unguarded read of a value `reads` names takes each half's own first
  lane.
- A scalar is a pair: the lower half's and the upper half's. `reads` keeps a
  `lane_uniform` value only when every scalar it is made of agrees.

## Properties

| name | claim | code |
|---|---|---|
| Read | every lane that wrote the value holds it alike, and the reading lanes all wrote it: each half's first lane holds the console's | `alike` (unguarded), `lane_uniform` (unguarded writes, phis only where all lanes run) |
| Any | "is a lane of EXEC in `m`" agrees when `m`'s bit is the same in every lane and the block runs all lanes | `even`, `all[b]` in `made` |
| Join | a join past a branch on an agreeing SCC joins the same argument | `split` |
| Load | with no memory store, a load from an agreeing address agrees | `writes_memory` |
| Chain | a pure instruction of agreeing operands agrees | `tainted` |
| LaneJoin | a scalar joined past a branch both halves take alike agrees; each host thread holds its own copy of a scalar | `lane_joins`, `lanes_split` |
| Select | `v_cndmask` by a mask whose bit tests only agreeing values agrees, whether the mask is VCC or a copy of the EXEC a compare narrowed | `tainted` over the mask's atoms |

## Mutations

| mutation | the code it stands for | killed by |
|---|---|---|
| guarded | `alike` without `!guarded` | Read |
| uneven_mask | `made` without `even` | Any |
| partial_block | `made` without `all[b]` | Any |
| split_join | no `split` | Join |
| stores | no `writes_memory` | Load |
| readlane | `v_readlane` out of `made` | Chain |
| bcnt | `s_bcnt` out of `HALF_MADE` | Chain |
| per_half_scc | a non-exchanged `v_readfirstlane` out of `made` | Chain |
| lane_join | no `lanes_split`: a scalar phi past a lane branch taken as agreeing | LaneJoin |
| exec_copy | `tainted` without the mask's atoms: `s_mov_b64 s[10:11], exec` after a compare with a half's own scalar | Select |

## Scope

The model proves the two halves agree. It does not prove the console's
value is what the base lowering gives. Base already reads per half wherever
it does not exchange: first-lane reads in loops, `v_readlane`, and SCC of
lane masks (`MaskData::None`). `reads` takes all of these as each half's own.
