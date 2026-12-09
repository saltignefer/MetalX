# W12-167 `VICTORY_METAL_HS_PENDING_FAST`

## What `hs_pending_us` times

`MetalBackend::boundary_slots` (`crates/victory-gpu/src/backend/metal.rs`):
the pending drain runs under the heaps lock, for every used heap.

1. `take_pending`: one mutex (`DirtyCells`) per heap, a set of slots.
2. Per slot: `plan.contains` (flat table or hash), `title.handle` and
   `record_key` (a 12-byte guest read), then `slot_holds` (stamp atomics).
   A held slot ends here (W12-130 fit: about 0.42 µs).
3. `cbv_wt_pending` (CBV_WRITE_THROUGH): a prepared answer for a
   **constant** record is taken (cell read, `judge`, `pure_write`, Pool
   stamp).
4. `write_slot_pending_fast`: `try_predict_view_same` (a key-matched hit
   costs about 0 in the fit), else the general path: `PreGuard::capture`
   (`record.resolve()`: views lock, `View` clone, facts),
   `encode_slot_indexed` (alias page, pool section, window or texture
   lookups, texture staging), `finish_write_record` bookkeeping and
   `record_view_same_slot` (another `View` clone).
5. With FRAME_PROFILE: `entry_now` twice, `miss_class`, and
   `pure_owns_record` for class-0 slots.

W12-130 census (`ss_base2`, 459 frames, p50 3 557 µs; NNLS fit, R² 0.83):
held 0.32 ms, view-same hits about 0, misses dominate: pool-excluded
(`vs_miss_pool_excl` ≈ 450/frame, 2.1–4.2 µs each: 0.9–1.9 ms),
buffer-memory (≈ 190, 7.6 µs: 1.5 ms), texture epoch (≈ 150–250, 2–10 µs),
and texture staging inside the encode (`tex_stage_us`, coefficient 1.67).

## What the lever changes

Pool-guarded slots are excluded from view-same (shadow #761 found mismatches
there). With `CBV_WRITE_THROUGH=1` (the production arms set it) title
threads already prepare answers for live **table** records of pool buffer
views (W12-58), which only the deferred pure pass takes. `=1` lets the
pending drain take them too, with the deferred pass's checks (`judge`: key,
section retires, `SlotMemory::for_pool_range`) plus `record_is_live`. Off:
the constant-only base. `shadow`: every answer `1` would take is compared
with a fresh `pure_resolve`, nothing taken.

## Bench (devbox model, `bench-run`, release, medians of 581 interleaved frames)

`VICTORY_HSPF_BENCH=1 <victory_gpu test bin> --exact backend::metal_hs_pending_fast::tests::bench_pending_table_answers --nocapture`

| slots/frame | base µs | fast µs | ratio |
|---|---|---|---|
| 453 | 506.5 / 498.4 | 188.5 / 178.4 | 2.69× / 2.79× |
| 900 | 884.9 | 312.9 | 2.83× |

Real side tables, stamps, cells, `judge`, `SlotMemory`; the views lock,
buffer facts, registry and sections are modelled. Projected on the M3 if all
≈ 450 pool-excluded slots are table records with ready answers: 0.6–1.2 ms
of the 3.57 ms p50 (17–34 %). The ready rate is unknown until a Mac run.

## Formal

`~/formal-venv/bin/python scripts/formal/hs_pending_fast/check.py`: Z3 on
the route + judge decision, BFS over every interleaving of title writes,
two-step prepares, remaps, retires, view releases, the refresh-ahead helper
and the drain (252 760 states per mode). 8/8 guard mutations killed.
