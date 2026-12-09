# W12-153: the "Mystery 5" compute heads

Input: the W12-147 MSL at `/work/t3-wt/w147-data/out-on/<hash>.metal` (`EXEC_SSA_V3=1
SPILL_DIET_V2=1 NATIVE_FCMP=1`), its census `stat-on.tsv`, the schedule
`/work/gpu-next/data/scheduled-gpe2.json`, and the base `a28a747b`. Static analysis only: the
devbox has no Metal device, so no number below was measured here.

## The 13.73 ms/f is per encoder, not per shader

Apple GPUs take timestamps at encoder boundaries only (`metal_particle_probe.rs`), so
`[vm-gpuprof-enc]` and every per-shader ms/f derived from it are the GPU time of a whole compute
encoder, named by its first pipeline (`head=`). Each of the five hashes heads an encoder of
dozens to hundreds of dispatches, mostly other shaders' and mostly tiny or empty indirect ones.
Their own instructions hardly matter:

- A 16-op shader does not take 1.08 ms. Its encoder does.
- "Dispatches/f" in the W12-147 table counts encoders (or head dispatches), not the encoder's
  dispatches.
- `top_unknown=head:u/d[reasons]` in `[vm-ccs-hazards] heads` is the OR of the reasons of every
  dispatch in the head's encoders (`EncoderHazards::why`). `[backing]` on `4e65e428` and
  `[no_view_facts]` on `91b10a73` therefore name an unknown dispatch somewhere in those
  encoders, not necessarily the head. `VICTORY_METAL_CCS_UNKNOWN_SHADERS=1` (below) names it.

| head | what it is | the shader itself | the encoder and its existing lever |
|---|---|---|---|
| `11eeb27c` 4.14 ms | `tiled_lighting:CS_PrescalarizeLightLoop` | wave64 DXIL on 32-lane SIMD: 64-thread groups, 19 wave ops and 19 barriers. Each `WaveActiveAnyTrue` or `WaveReadFirstLane` of the scalarization loops goes through `vm_g0[65]` LDS with two `threadgroup_barrier`s (lines 76-82, 148-156, …). 1387 ops, `max_live=77`. | W12-60: 184 serial hops. Hazard-ordered by `VICTORY_METAL_CCS_EXTENDED=1` (E1, `EXTENDED_HEADS`), off by default. |
| `4e7bba07` 3.90 ms | `CS_InitFrameCompute`, head of `GpuParticleUpdate` (`PARTICLE_HEAD`) | Per-emitter reset, 64 threads, one item a thread, no loop, no atomic, no LDS. It tests a bit of a mask buffer, writes AABB sentinels (`0x7fffffff`×3, `0x80000001`×3) and a 0 over a 28-byte stride, rewrites a 12-byte record in place (its third word zeroed when the bit is set), writes `(n+63)/64, 1, 1` indirect args over a 32-byte stride (`n` read from a typed UAV), clears two typed UAVs and fills one. Each typed access reads the format table `VM_SRV_255` and takes a uniform 3-way branch (sint, uint or float `texture_buffer`). | ~270 tiny indirect dispatches a heavy frame, 68% of them empty (`[vm-particle-empty]`). Hazard-ordered by default (`PARTICLE_CONCURRENT` unset is `On(Cull)`, which includes the particle head). Further levers: `PARTICLE_BATCH_CONCURRENT`, `4E7B_SPLIT_READS`. |
| `4e65e428` 3.26 ms | `DownsampleFarDistanceTargetDepth` | 64 threads: 15 `gather`s of depth, min/max reduction, 3 single-channel `texture2d` read_write stores. 1262 ops, `max_live=100`, of which 291 bitcasts and 126 math calls. | `COPY_BUFFER_IN_CS` merges it with `b7953a05` (`SortRayTiles`) and `a1bf269d` (32 indirect `Gather_Classified`): 55 title dispatches, 38 helpers, ~93 hops. The merged encoder stays serial (`SerialCs::WriteParts`). The 32 classes write one texture, so R1 orders them even with every backing proven. W12-144 left it out for that WAW chain, not for backing. |
| `91b10a73` 1.35 ms | a `CULL_HEADS` encoder head (BatchCull / MeshletCull) | Typed-UAV clear: a thread under `count` writes 0 to `texture_buffer[i]` of the heap slot `rootconst.x >> 5`. 31 ops. | Hazard-ordered by default (cull scope). W12-144: "cull heads already". |
| `9146291b` 1.08 ms | a `CULL_HEADS` encoder head | Indirect-args init: one 16-byte store `uint4(0, 1, 1, 0)` at `stride * thread` into the raw heap buffer `rootconst.x >> 5`. 16 ops, no branch. | Hazard-ordered by default (cull scope). |

## Can the compiler win here?

- `9146291b`, `91b10a73`, `4e7bba07`: no material gain. They store about as little as their
  job allows. At one dispatch per encoder they are a small part of its time. The 3-way typed
  branch is uniform, and Metal needs the access type to match the format, so it stays.
  Fusing `vm_st2` and `vm_st` into one 12-byte `vm_fits` store, or dropping the `VM_SRV_255`
  reload per typed access, would save cycles that no encoder timestamp can show.
- `4e65e428`: register pressure (`max_live=100`) and 291 bitcasts are worth a look in the
  `SPILL_DIET` line of work, but the shader is one dispatch of a ~93-hop serial encoder. The
  encoder's cost is hops: 32 classes, most of them empty grids (`metal_indirect_classes.rs`).
  `VICTORY_METAL_SKIP_EMPTY_INDIRECT=1` already batches their translations.
- `11eeb27c`: the one real codegen lead. Wave64 emulation on 32-lane SIMD-groups spends two
  threadgroup barriers per wave op. If the scalarization loops are proven wave-size agnostic
  (each lane's result does not depend on whether its peers are 32 or 64 lanes wide), the shader
  could run as native wave32 with no LDS or barriers. That needs a per-shader proof in
  `victory-shader` and is follow-up F1.

## Follow-ups

- F0 (one Mac run): `VICTORY_METAL_CCS_UNKNOWN_SHADERS=1` with the frame profile, at the default
  cull scope plus `VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES=shadow`. Read
  `top_unknown=…{shader:n[reasons]|…}` for `91b10a73`, `9146291b`, `4e7bba07` and `4e65e428`. It
  names the shader behind each `no_view_facts` and `backing`. Fix that shader's slot keying or
  backing proof only when the culprit's count shows overlap to gain.
- F1: native wave32 for wave-agnostic scalarization loops (`11eeb27c`).
- F2: GPU-side skipping of empty indirect classes for the merged `4e65e428` encoder. The bridge
  refuses it today (SB_SEL 143, see `metal_indirect_classes.rs`).
- F3: per-dispatch GPU time is not measurable on Apple without splitting encoders. Treat any
  "this shader takes X ms" claim as the encoder's time.

## What changed (W12-153)

`VICTORY_METAL_CCS_UNKNOWN_SHADERS` (`1`, `on`, `true`; off by default; in `CALLER_LEVERS`) adds
`{shader:n[reasons]|…}+other:m` after each `top_unknown` head of `[vm-ccs-hazards] heads`
(`EncoderHazards::blame`). `shader` is the full 16-hex-digit digest; 8 shaders are named apart.
Without `+other`, every `n` is exact. With `+other:m`, `m` unknown dispatches went unnamed and
each `n` is a lower bound. It records only what the planner already decided. No decision reads
it. While off, the flag is read once per encoder and the per-head merge skips the slots.
Proof: `scripts/formal/ccs_unknown_blame.py` checks conservation, per-encoder exactness, the
merge bound and exactness without overflow in Z3 for every run of 5 dispatches over 4 shaders
and 3 slots, two encoders merged, and kills 6 of 6 mutants. The
unit test `blame_names_the_unknown_dispatches_by_shader` checks that the decisions with and
without blame are the same.
