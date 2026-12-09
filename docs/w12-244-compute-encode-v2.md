# W12-244: `VICTORY_METAL_COMPUTE_ENCODE_V2`

Base `c25d2d1a` (Wave 12.8). This note gives the code audit of `encode_compute` under
NO-CCS, describes the lever, and explains what blocks E5. The counts come from the code,
not from a Mac run. Measure `[vm-compute-encode-v2]` on the Mac to get the real numbers.

## The NO-CCS path, per title compute encoder

Flags: `CCS_PRECISE_HAZARDS=0 CCS_CONST_WINDOW=0 CCS_EXTENDED=0 CS_TOP15_CONCURRENT=0
ENCODE_LOOP_FAST=1 BRIDGE_ENCODE_FAST=1 DIRECT_INDIRECT_COMPUTE=1 RT_RESOLVE_EXACT=1
RT_RESOLVE_BATCH=1`. `FAST_COMPUTE_PLAN` is unset.

`metal_render.rs` `MetalOp::Compute` arm (`FrameStage::EncodeCompute`):

1. Run gathering. `join_compute_depth` runs once per dispatch, and `kept_in_cs` scans the ops.
   No collect happens here.
2. `cmds` and `grids` reuse `PassScratch`. `prepare_indirect` allocates a `Vec<Option<IndirectBatch>>`
   for each encoder that has indirect dispatches.
3. `concurrent_cs.choose`. `PARTICLE_CONCURRENT` is unset, which means `cull`, so
   `PARTICLE_HEAD` and the three `CULL_HEADS` are `Hazards`. With `RT_RESOLVE_BATCH=1`,
   `HazardScope::covers` also takes `EXTENDED_HEADS` (`extended = CCS_EXTENDED || RT_RESOLVE_BATCH==On`),
   and the ray-resolve batch head becomes hazard-ordered through `rt_batch_head`.
   `CONCURRENT_INDIRECT_CLASSES=1` adds the classified chains (`classes.takes`).
4. `mark_interval_early` (forced = `Hazards`, with an indirect grid). Each earlier dispatch of
   the interval gets **one** `collect_planned`. That call is `collect_rules` →
   `collect_in(Scope::All)`, which takes one `heaps` lock (`slot_probe`) per dispatch.
   It also calls `qualify_rt` (`sole_gpu_name` per store) on the rt wave, and
   `require_sole_backing` on hop heads. `collect_compute_buffer_uav_ranges` does
   **its own** probes too, through `record_slot_uavs`: with F3 off, that is one
   `heaps` lock per slot (`probe_heap_descriptor`) and one `trace_descriptor` per deferred slot.
5. `compute_batch_accesses`. This runs only in serial encoders with at least 2 indirect
   dispatches whose batch rule is set: the ray-resolve batch encoder under `RT_XLATE_BATCH`,
   or `classes`. Each dispatch gets `compute_indirect_writes` (one `heaps` lock per heap
   binding with F3 off) and `sole_gpu_name` per store (`unproven_backing`). A ray-resolve
   dispatch whose stores are unknown also gets `collect_writes` → `collect_in(Scope::Writes)`
   (a second kind of collect) and then `sole_gpu_name` per write.
6. The shadow dry plan runs only with `frame_profile` on and a shadow head. All four CCS
   shadows are off, so in practice it does not run.
7. The live hazard loop, in `Hazards` encoders only: `collect_planned` per dispatch
   **again**. Without the memo (`FAST_COMPUTE_PLAN` unset), every dispatch already
   collected in step 4 is collected a second time, along with its `qualify_rt` and
   `require_sole_backing`.
8. Steps: `StageDedup::top` (memcmp), `push_bytes`, `push_tables`, the `ComputePassState`
   filters, then `cb.compute_labeled` → bridge records. The steps, tops, plan and encoded
   vectors are `PassScratch`. Per encoder, `site_plans`, `write_plans`, `compute_batch_plans`
   and `groups` are fresh `Vec`s, each empty when unused (no allocation).

### `collect_in` call counts with all four CCS flags at 0

`collect_in` still runs. It is the hazard planner's collect, and every hazard-ordered encoder
needs it whatever the CCS flags are. Per dispatch `d` of an encoder:

| Encoder | `collect_in(All)` | `collect_in(Writes)` | Why |
|---|---|---|---|
| serial / `Markers` (not `Hazards`), no batch rule | 0 | 0 | no planner list is needed |
| `Hazards` (particle head, cull heads, classes, RT batch head, extended heads under `RT_RESOLVE_BATCH=1`), `d` before the interval's last indirect, no earlier unknown | **2** | 0 | step 4 plus step 7 |
| `Hazards`, every other dispatch | 1 | 0 | step 7 |
| serial ray-resolve batch encoder (`RT_XLATE_BATCH`, `RT_RESOLVE_EXACT=1`), resolve dispatch with unknown stores | 0 | 1 | step 5 |

This is the W12-237 model's 2.18 collects per collected dispatch (SX-RT) and 1.81 (SS).
Steps 4 and 7 list the same `(cmd, backed, rt, sole)`. F2's memo existed to merge them, but
only behind `FAST_COMPUTE_PLAN`. `NARROW_CS_BARRIER`, `PARTICLE_BATCH_CONCURRENT` and
`DIRECT_INDIRECT_COMPUTE` change the wave's decisions and the routes, not the number of collects.
A direct route is never `Hazards` (`direct_indirect::eligible`).

The step 4 UAV-range probes (`record_slot_uavs`) and the step 5 `compute_indirect_writes`
read the same slots a third time under a lock per slot. F3 (`FAST_COMPUTE_PLAN`) cuts this
to one lock per dispatch. This lever does not change it: F3 already exists, and the probe
gives another answer (`DescriptorEntry` facts, not an access list).

### Remaining hot costs per collect (unchanged by this lever)

- One `heaps` `Mutex` hold per collect. W12-236c `LOCKFREE_FACTS` removes it.
- One `VIEWS` read per slot (W12-236c's `RecordFacts`).
- `push_from` dedup: a linear scan per push with `HAZARD_WAVE_FAST` off.
- `sole_gpu_name`: one `REGISTRY` `RwLock` read plus one `chunks` `Mutex` (`stable_names`,
  an interval-map `all_covering` into a `Vec`) per store, per collect, per user.
- Allocations: the access `Vec` grows 0→4→8→16→32 (`Vec::push`) unless `HAZARD_WAVE_FAST=2`
  (one spare). F2's `HashMap` memo was allocated per encoder.

## The lever (`VICTORY_METAL_COMPUTE_ENCODE_V2`, runtime only, off by default)

- **Dedup.** With F2 off, the encoder keeps an F2 memo where a second user shares it: the
  forced hoist guard of an encoder with an indirect dispatch, or a dry plan. Otherwise one
  user lists each dispatch once anyway and no memo is kept. Steps 4, 6 and 7 share one
  collect per dispatch: `Hazards` dispatches drop from 2 to 1 `collect_in` each, and so do
  their `qualify_rt` and `require_sole_backing`. F2's index (F1) and its planned write lists
  for `HOIST_WRITES_ONLY` still follow `FAST_COMPUTE_PLAN` alone.
- **E3, zero-alloc scratch.** The lever's `PtrMemo` is a list sorted by command address,
  searched by bisection (no hashing). Its storage lives in `PassScratch::access_memo`, is
  drained between encoders and keeps room for at most 4,096 entries. Drained and `fresh`
  access lists go to a thread-local pool of up to 64 lists, and a new list's first push takes
  one from the pool, plain or through `HAZARD_WAVE_FAST`'s filter (`2` keeps its own spare), so
  a steady encoder allocates no access list. With the lever off, `FAST_COMPUTE_PLAN=1` keeps
  its hashed per-encoder memo and moves no lever counter.
- **E4, flat sole-name table.** `sole_gpu_name` is answered per encoder from a 256-entry
  direct-mapped table keyed by `(gpu, title)` and stamped with a generation. It does not
  allocate or hash. `begin` is one increment, and the table is cleared once per 2^32 encoders.
  A miss or a collision asks the registry, as the default does. The RT encoders ask the same
  few output buffers once per dispatch per user. With the lever, they ask once per encoder.
  This is how the lever applies E4. The registry lookups are the `rt_resolve_exact` and
  `rt_resolve_batch` costs that remain after the dedup.
- `shadow` asks the default every time and uses the default's answer. Every memo hit is
  collected again and compared, by every user (hoist guard, dry plan, live loop) and with or
  without `FAST_COMPUTE_PLAN`. Every table hit is asked again and compared with the entry `1`
  keeps (the first answer), so each answer `1` would get wrong counts. A difference counts as a
  mismatch (`[vm-compute-encode-v2] ... mismatches=`, which must stay 0).

Exactness follows F2's argument (`metal_fast_plan` docs) for the descriptor slots. Backing
provenance can change mid-encoder: a title decommit publishes its release marker and only then
waits for the submit thread (W12-244b, Astra Max P1). Every table entry and every memoized list
is therefore stamped with `provenance_epoch()`, read before it is made: the title-memory
registry generation (bumped under the registry write lock by every reservation, release or
decommit marker, view and unmap) plus `victory_metal::STABLE_SPANS_EPOCH` (bumped by every
insert or removal of a stable wrapper span, `stable_names`' only input). An entry of another
epoch is asked or collected again. F2's memo carries the same stamp.

## Verification (devbox)

- `fast_wave_tests::encode_v2_memo_emits_the_default_steps_randomized` runs 800 random
  hazard encoders. They include writes, reads, atomics over aliased Metal and title ranges,
  indirect arguments, unknown and texture dispatches, particle batches, title barriers and
  multi-record indirect dispatches. One memo is drained between encoders. The default and v2
  produce the same grids, shadow decisions and steps. v2 lists each command at most once, and
  less than half as often as the default.
- `encode_v2_memo_mutants_are_caught`: a memo keyed by pipeline and a memo kept across encoders
  are both caught.
- `metal_compute_encode_v2::tests`:
  - The table answers as the registry over random encoders, including runs across the
    generation wrap.
  - An exhaustive check covers every sequence of up to 7 steps over begin and three keys, two
    of them sharing a slot.
  - Three mutants are caught: no generation, no key check, and a wrap without clearing.
  - `shadow` and `1` behave as described; `shadow` counts every mismatch of the kept entry.
  - Both memos match a map, including `get` and `drain`; both collect again after the epoch
    moves; the kept room is capped.
- `title_memory::tests::decommit_marker_mid_encoder_invalidates_v2_caches`: a decommit marker
  published mid-encoder (same command, plan and wrapper) makes the sole table and the memo
  miss, and the encoder wave decides `Barrier`, as a fresh list does. Its mutant
  (`decommit_marker_without_the_epoch_bump_is_caught`) shows the marker without the
  generation bump planning `Concurrent`.
- `encode_v2_pooled_lists_list_as_fresh`.

The bridge byte stream is a function of the steps, which are compared above. Nothing after the
plan changes.

## E5: a second thread for compute pre-encode

Even after W12-236c lands, five pieces of state keep a compute encoder's planning on the
submit thread:

- **Staging rings.** `next_table`, `next_byte` and `compute_byte_budget` are `Cell`s that
  `push_bytes` and `push_tables` advance in encoder order, and `StageDedup` compares against
  the last top staged. Two threads would need disjoint ring slices plus a fixup pass, as the
  W12-237 E5 model does.
- **`indirect`.** The indirect arena (`native.indirect_arena`), `clamps` and `FLIGHTS` are
  touched by `prepare_indirect` and `order_indirect`. The latter also appends to `passes`,
  the memory-order batch.
- **The command buffer.** `cb` and `PassBatch` are single-owner. Fences, intra-fence groups,
  `gpu_profile::claim_dispatch` and budget splits all decide by encoder order.
- **Remaining locks.** `sole_gpu_name`'s `REGISTRY` and `chunks` locks, which this lever
  only caches per encoder, plus F3's slot probes and `compute_indirect_writes` under the
  `heaps` lock. W12-236c covers the `collect_in` reads only.
- **Thread-local state.** The `hazard_fast` spare, the pool from this lever and the sole
  table are per thread. That is safe, but a worker must open its own `encoder()` scope.

A feasible E5 splits only the pure part: steps 4 to 7 (grids, plan, waves and steps as
indices) for encoder N+1 on a worker, while the submit thread stages and emits encoder N.
That requires `collect_in` to be lock-free (W12-236c), F3's probes to read the same facts
table, and `sole_gpu_name` to read the cells' sole-name bits (W12-237 E4). Staging and `cb`
stay serial.
