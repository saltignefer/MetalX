# W12-180: `660814153af43185` and `VICTORY_METAL_CCS_HEAP_RESOLVE`

## Forensics of `660814153af43185`

`660814153af43185` is CS_UpdateParticles in the `4e7bba07` particle encoder. The offline census
(`VICTORY_CCS_CENSUS=<containers dir>`, `ccs_census`) reports `heap_resolved=false`,
`heap_why=resource_heap_load`, flags `unlisted_write,unnamed_image_read`,
`const_window_rule=bindings`, `heap_residue=1` and `heap_resolve_rule=admitted`.

- Every buffer access goes through a listed table binding at a fixed offset (`Table#1+0xe0`
  smin/smax, `+0x100`/`+0x120` loads and stores, `+0x140` atomic add, CBVs at `Table#0+0x380`,
  `+0x400`, `+0xa60` and `Table#1+0x20..0x160`). The summary has no `unnamed_buffer`,
  `unnamed_write`, `raw_write` or `writes_texture`.
- The program has one access the CPU cannot name. An `image_sample_l` loads its texture
  descriptor from the resource heap at `cb[k] << 5`. The index comes from an `s_buffer_load_dwordx4`
  of the CBV at `Table#0+0xa60`, at an offset the code computes (`s_mul_i32` then `s_add_i32`).
- `HeapAccess::resolve` (`crates/victory-gpu/src/backend/metal_heap_access.rs`, the
  `RootType::ResourceHeap => return Err(Unresolved::ResourceHeapLoad)` arm of `walk`) stops on
  that load. `metal_heap_access` in `draw.rs` then keeps `None`, recording makes no exact slot
  list, and `no_heap_slots_reason` marks every dispatch `Unknown::HeapUnresolved`.

Of the three cases the task asked about, this is case (c). The access is a read-only texture
sample. Its slot comes from title memory (case (b)), but resolving it would not be sound and
would not help. It is not sound because the CBV is title memory: a GPU store by its own name or
through an aliased section, or a late CPU write, can change it before the dispatch runs. It would
not help because R1 takes every texture as one location, so a named texture orders the same as
"any texture".

The live blocker under `VICTORY_METAL_CCS_CONST_WINDOW=1` is the W12-165b P1 alias guard, not
the listing. The `4e7bba07` encoder plans unbacked, so a rescued dispatch must prove every buffer
access (reads included) the sole GPU name of its bytes, else `Unknown::UnprovenBacking`.

## The lever

`VICTORY_METAL_CCS_HEAP_RESOLVE=1|shadow` (off by default, `launcher/macos` `CALLER_LEVERS`)
rescues a heap-unresolved dispatch only when all four hold:

- H1: `HeapAccess::residue` leaves out only resource-heap descriptors whose instruction only reads
  an image (no store, atomic or `image_bvh`).
- H2: the summary names every buffer access and store.
- H3: the dispatch is listed through its binding slots, with constant windows probed and agreed.
- H4: under `1` every hazard-ordered encoder plans `backed`, so all buffer bytes are compared by
  section and an unproven backing fails closed to unknown.

`shadow` leaves the live plan as `off`. It also plans each hazard-ordered encoder as `1` would, in
a dry wave, and logs `[vm-ccs-heap-resolve]`:
`heap_resolve_planned`, `rescued`, `rescued_660814`, `windows`, `refused`, `unknown`,
`backing_lost`, `encoders`, `barriers_live`, `barriers_rule`, `violations` (must stay 0).

H4 is a tradeoff. A dispatch that was known with an unproven backing becomes unknown under `1`.
`backing_lost` and `barriers_rule - barriers_live` in a `shadow` run measure it before `1` is
used.

## Corpus census (583 CS containers)

- 180 do not resolve, all at `resource_heap_load`.
- 75 are admitted (H1 and H2), including `660814153af43185`. 68 of them also write textures, so
  they stay ordered against texture readers by R1.
- 105 are refused: 104 have a buffer access the summary cannot name (`const_window_rule=unknown`),
  and 1 has a heap residue that is not image reads alone.

Barrier counts need a live `shadow` run on the M3 Max. The offline corpus has no dispatch counts.

## Verification

- `scripts/formal/ccs_heap_resolve/check.py` (Z3): SOUND, PARITY and FAIL_CLOSED proved over a
  3-dispatch wave with aliased mappings, stale or out-of-bounds CBV indices and heap targets.
  14/14 mutants killed.
- Unit tests in `metal_heap_access.rs`, `metal_ccs_heap_resolve.rs`, and the ignored
  `metal_ccs_census::update_particles_heap_residue` test on the real container.

## W12-193: `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`

`VICTORY_METAL_CCS_HEAP_RESOLVE_V2=1|shadow` (off by default, `launcher/macos` `CALLER_LEVERS` and
`RUNTIME_ONLY_LEVERS`, since it changes compute barrier planning and recorded binding slots, never a
shader or cache key) closes the two gaps above. Module docs: `metal_ccs_heap_resolve_v2.rs`.

- It admits every heap-unresolved program whose stores and atomics are all named (V1), which takes
  the 104 programs with an unnamed buffer read as well as the 75. The unnamed read becomes a read of
  any bytes and any texture (`DispatchAccess::read_any`), so it meets a write by any name.
- It plans no encoder `backed`. Only the rescued dispatch's stores (and, without the wildcard,
  its reads) must be the sole GPU name of their bytes, so `backing_lost` is 0 by construction.
  `backing_lost_avoided` counts the dispatches W12-180's forced backing would have made unknown.

`shadow` logs `[vm-ccs-heap-resolve-v2]` (`planned`, `rescued`, `rescued_ro_buf`, `rescued_660814`,
`refused`, `unknown`, `alias_refused`, `backing_lost`, `backing_lost_avoided`, `encoders`,
`barriers_live`, `barriers_rule`, `violations`; `backing_lost` and `violations` must stay 0).
`backing_lost_avoided` and `violations` are counted in `shadow` only, so `1` adds no backing or
sole-name checks to the encode path.

`scripts/formal/ccs_heap_resolve_v2/check.py` (TLC) checks NoMissedHazard, SeqConsistent, Parity,
NoBackingLost and FailClosed and kills 16 mutants.
