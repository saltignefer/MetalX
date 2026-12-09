# W12-188 `VICTORY_METAL_HS_PENDING_V2`

## Why `HS_PENDING_FAST` took 8 of 733,586

`HS_PENDING_FAST` (W12-167) only takes answers that title threads prepared
(`cbv_write_through` → `cbv_wt_slot`, `metal/pure_slots.rs`). On Series S
the write-through prepared nothing (`prepared=0`), so the drain had almost
nothing to take. Each counter is one exit of `cbv_wt_slot`:

- `offered=9216`: every descriptor the title wrote or copied.
- `not_constant=6916`: either the record kind is not offered (`cbv_wt::offer`
  offers constant and table records only, so every **placed** record, the
  layout most buffer SRVs and UAVs use, exits here), or a table record's view
  is not a buffer view (`takes_view`: textures, samplers, typed views).
- `table_offered=4168`: table records that got past `offer`. Of the
  `9216 - 6916 = 2300` slots that reached the resolve, most are counted here.
- `held=1204`: the slot's stamp already holds for that record. The boundary
  will not resolve it either, so there is nothing to prepare.
- `no_page=747`: `wt_pool_gpu` found no alias page for the range
  (`title_memory_alias_page` → `AliasPage::alias_of`). The write-through
  answers only from an alias page. It has no `pool_gpu` fallback, while the
  pass has one (pinned Direct ranges and the rest of `title_memory_resolve`).
  On Series S the pool buffer slots that reach this step lie outside an alias
  page.
- `prepared=0`: after `held`, `no_page` and the not-buffer views, no slot is
  left. The `[vm-hs-pending-fast]` line shows the result: `looked=733,586`
  (pending live table records), `ready=8`.

Answers to the brief's three hypotheses:

- (a) Correct, and the scope is wider than CBVs. Placed records are never
  offered, and texture table records are refused.
- (b) `STAMP_CARRY` acts only on answers the write-through prepared. With
  `prepared=0` it cannot help. `PROVISIONAL_INDEX` does not affect pool
  buffer slots.
- (c) Correct. Without write-through, every pending pool slot goes the
  general path. `PreGuard::capture`, `encode_slot_indexed`,
  `finish_write_record` and `record_view_same_slot` do the work (2 to 4 µs
  per slot, W12-130). View-same excludes these slots (`vs_miss_pool_excl`).
  The pending path also publishes no stamp for pure-owned slots
  (`pend_stamp_refused_pure`), so the same slots miss again at the next
  boundary.

## What V2 does

The drain stops waiting for title-thread answers. It resolves each pending
slot the way the boundary's pure pass resolves its plan slots, under the same
heaps lock:

- `SlotRecord` is the record the general path would read. A slot left to the
  general path reuses that read instead of resolving twice.
- The resolve is `lean_resolve`, with one `LeanRun` kept for the whole drain:
  the page is kept while its generation or epoch stands, and the section
  while its span is live. Anything else falls back to `pool_gpu`.
- The write is `pure_write`, and the drain publishes a Pool stamp. The slot
  stays held at later boundaries until its record or pool memory moves.

All record kinds are covered: constant, table and placed. Pinned Direct
answers are taken as the pass takes them at a boundary. Textures, samplers,
typed views, Guest, Host, Remappable and Retiring slots go the general path,
with a per-drain memo of the record keys refused for their view's shape.
Slots whose non-pool view-same entry would hit by key are not read at all.

## Formal

Run `~/formal-venv/bin/python scripts/formal/hs_pending_v2/check.py`. The
check has two parts:

- Z3 proves the decision table and a stamp lemma over arbitrary remap
  timelines.
- An explicit BFS walks every interleaving of title writes (four record
  kinds), range and elsewhere remaps, view release, section retirement and
  the drain in five steps. The state counts are off 2,097, on 304,281 and
  shadow 239,547. The invariants NoUAF, NoStaleHeld, NoLost, Quiescent and
  ShadowBase hold.

All 13 guard mutations are killed: `m0_first`, `regen_check`, `stamp_m0`,
`stamp_key_read`, `live_check`, `refuse_texture`, `pool_index`,
`run_per_drain`, `heaps_lock`, `take_first`, `shadow_no_write`, `off_no_v2`
and `pin_shadow`.
