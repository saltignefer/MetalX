# W12-172: the pure pass's pool rewrite (`VICTORY_METAL_PURE_WRITE_FAST`)

## What one pool slot rewrite does

A pool slot is one the pure pass wrote before. It has a range in `PoolRanges` and its bit in `pool_marked`. The slot samples no alias address, and `VICTORY_METAL_PURE_INDEX=1` is set. The pass rewrites such a slot on the fast branch of `MetalBackend::pure_write` (`crates/victory-gpu/src/backend/metal/pure_slots.rs`). Nearly all of a frame's ~19,000 pool slots take this branch (`pure_fast_safe`). It writes:

| part (lap) | what it touches | cost |
|---|---|---|
| head (0) | `SlotStamp::invalidate` of the stamp and the shadow stamp, if published (epoch store, revision `fetch_add`) | one RMW per stamp |
| guest (1) | `PoolRanges::set_pool_fast_memo`: one 24-byte cell store; on a page change, a push to that page's list (the batch memo skips the hash for a run on one page) | O(1) |
| gpu (2) | nothing (`pool_marked` is already set) | **empty** |
| side (3) | `ViewTables::set_if_changed`: two words, written only if changed | O(1) |
| entry (4) | the 24-byte entry: a plain store over a null entry, else `write_live_entry` (length 0, address, length) | O(1) |

The fast branch does not probe a single map. The six `pure_map_probes` checks count the `is_empty` tests on the general branch's side maps, and only for the ~18 slots that leave the fast branch per frame. `pool_page_pushes=18` belongs to those same slots. `pure_live_fences` counts `write_live_entry` calls. Its two `fence(Release)` emit no instruction on x86-64, where the MSVC build runs under Rosetta's TSO.

## Why the telemetry reads 1.3 to 2.7 us per slot

The lean pass times one slot in 16 (`LEAN_SAMPLE`). A sampled slot reads the clock 8 times: 2 for the write as a whole, plus 1 to start the laps and 5 for the laps themselves.

Under Wine and Rosetta one clock read costs some 0.2 to 0.4 us. The empty lap 2 (`write_gpu_us=0.40`) is a single clock read and nothing else. So most of `write_us_per_slot` is the cost of measuring. Multiplying it by 19,000 slots overstates the write by an order of magnitude.

What the write itself costs is the native figure below, times Rosetta's overhead.

## The lever

- `VICTORY_METAL_PURE_WRITE_FAST=1`:
  - The slot is read once (`plan`), and that read serves as both the kept check (`pure_kept` with `VICTORY_METAL_PURE_SLOT_FAST_GEN`) and the write.
  - The same writes follow in the same order (`apply`).
  - A title write may withdraw a stamp between `plan` and `apply`. `apply` asks `SlotStamp::keep_pool_publications` again. If it refuses, `apply` rewrites the slot and the caller publishes it, as the off path does when `pure_kept` refuses (`Step::Rewritten`, counted as `write_fast_withdrawn`).
  - A sampled slot takes 2 clock reads instead of 8. The whole write still goes into `run.totals.write_ns`, so `write_us_per_slot` stays valid for A/B. The `write_*_us` parts read 0.
- `shadow`:
  - The pass writes as it does when the lever is off. Before each write, the slot's plan is made, and `check` compares it with what the write did and what it left:
    - kept or not, written or not, live or not, pushed or not;
    - the range and its key, the bit, the table words (as stored: past `SLOT_STRIDES_COUNT` an address and no stride), the entry, and both stamps withdrawn;
    - `PoolRanges::affected` over the new range names the slot, on the kept branch too.
  - A plan that said kept, where the off path's kept check refused because the stamps no longer stand, is the withdrawal race above. It is counted as `write_fast_withdrawn`, not as a mismatch.
  - The first mismatch is logged as a WARN. Each present logs `MetalPureWriteFast frame=… write_fast_kept= write_fast_wrote= write_fast_general= write_fast_withdrawn= write_fast_checked= write_fast_mismatch=`.
- Off: the pass behaves as before. The fast branch now calls `metal_pure_write_fast::rewrite`, which runs the same statements in the same order.

## Microbenchmark (devbox, release, `bench-run`, CPUs 14,15,30,31)

`pure_write_fast_bench` in `metal_pure_write_fast_tests.rs`:

- Setup: a 65,536-slot heap with tables. Each frame writes 19,000 slots in 47 sorted batches, over 200 frames.
- Answer mix: 60% same-page ring advance, 25% another page or size, 10% the same answer, 3% long ranges, 2% another key.
- Every write is followed by the caller's publication.
- Arms ran interleaved, three rounds each:

| arm | ns/slot (runs) | median | ms / 19,000 | clock reads / slot |
|---|---|---|---|---|
| off | 47.08, 43.69, 42.95 | 43.69 | 0.830 | 0.500 |
| off + FAST_GEN | 51.86, 46.71, 45.55 | 46.71 | 0.888 | 0.461 |
| `1` (fused) | 38.06, 35.28, 40.60 | 38.06 | 0.723 | 0.125 |

- Natively, the work is 13% faster than off and 19% faster than off with FAST_GEN.
- Under Wine and Rosetta, each clock read adds ~0.40 us. Using the empty lap as the price of one read gives a projection:

| arm | projected ns/slot | projected per 19,000 slots |
|---|---|---|
| off | 43.7 + 0.500 × 400 = 244 | 4.6 ms |
| fused | 38.1 + 0.125 × 400 = 88 | 1.7 ms |

That is about 2.8× faster and ~2.9 ms/f less. It is a projection, not a measurement on the M3 Max. A live A/B of `MetalPureLean write_us_per_slot` and `deferred_ordinary_ms`, with the lever `0` against `1`, would settle it.

## Proofs

`~/formal-venv/bin/python scripts/formal/pure_write_fast/check.py` passes 25/25: three models hold and twenty-two mutations are killed.

- **A, Z3** (the entry as its three words, `texture_view_id` included):
  - The plan is none exactly when the off path takes the general write.
  - `kept` equals `pure_kept`. A stamp withdrawn between `plan` and `apply` is re-checked, and the slot is rewritten.
  - `push`, `written` and `live` predict what the off path's writes do.
- **B, Z3, inductive:**
  - These transitions keep each short range listed under its page, each long range in the long set with its own bounds (the set answers by the bounds it stores), and each pool entry marked with a range: texture→pool, direct→pool, pool(P1)→pool(P1), pool(P1)→pool(P2), long ranges, empty answers, other writers, pool→null and compaction.
  - So a remap's `affected` and a retirement's bit walk reach every slot that names the memory.
- **C, exhaustive interleavings:** the writer's withdrawal, entry and publication steps run against a reader's `holds_scoped`, its entry read and a second validation. A stamp that holds was read while the entry was that answer, whole. A stamp that holds for the old answer does not cover an entry read after it: the old address with the new length is reachable, and the model checks that it is reachable. The second validation at the same revision refuses every such torn read.
