# Evicted fast and helper demand yield (W12-159)

`VICTORY_METAL_EVICTED_FAST=1|shadow` (`crates/victory-gpu/src/backend/metal_evicted_fast.rs`,
`metal_provisional.rs` `ProvisionalSlots::park_hole`/`wake_holes`, `metal_texture.rs`
`ProvisionalToken::park_key_or_hole`) and `VICTORY_METAL_AHEAD_DEMAND_YIELD=1`
(`metal_refresh_ahead.rs` `DemandCut`, `Holds::give_back`).

Run `TMPDIR=/work/tmp python3 scripts/formal/evicted_fast/check.py` (TLC; the
script writes the TLA+ modules, since the asset policy admits no `.tla` file).

## EvictedFast

One provisional slot on one texture whose staging stops at a hole page.
Concurrent actors: xmem `host_map` (page readable, then the Remapping drop's
note: in flight, range epoch, count, gate open), a reservation released or
registered (tables' generation), a `kernel.rs` commit of an untracked page
(no note), a watched texture change (store, then `TextureWake::changed`).
The submit thread's boundary: take woken textures, read tables and
`Epochs::changes` (`None` in flight), `HoleWatch::due`, compare the key, then
for a slot still due the full check (under the mapping gate) and the park
decision (arm, facts, tables, epoch, extent, tracked, tables).

`NoMiss`: at the end of a boundary's wake phase, a slot whose full-check
outcome changed before the phase began (the change completed: its gate
open, its `changed()` returned) is not parked.

| Run | Mutation | Result |
| --- | --- | --- |
| base | — | PASS (36,122 states) |
| NoTables | register/unregister move no generation | KILLED |
| NoEpochBump | `host_map` notes no epoch | KILLED |
| SeenLate | the watch takes reads made after the compare | KILLED |
| NeverLook | the key is never compared | KILLED |
| ArmLate | the wake armed after the facts were read | KILLED |
| NoWake | `changed()` queues nothing | KILLED |
| EpochAfterExtent | the epoch read after the extent | KILLED |
| ParkUntracked | parked outside a host-mapped reservation | KILLED |
| IgnoreInflight | `changes` read while a note is in flight | PASS: redundant |
| NoSecondTables | no generation re-read after the lookup | PASS: redundant |

The two redundant guards stay as defence in depth. A note's count moves
before its gate opens, so a change still in flight is not complete yet.
A table registered after the first read moves the generation past the key.

## DemandYield

The helper serves `S` slots in holds of `B`. It takes the lock only by
try_lock while the submit thread does not wait, and before each slot after
the first it reads `waiting`. The submit thread raises `waiting` and blocks.
TLC's deadlock check is on.

- `BoundedWait`: while the submit thread waits, at most one slot of the hold
  is served.
- `Exact`: no slot is served twice; when the helper is done, every slot was.
- `Progress`: `wait ~> held` (weak fairness).

| Run | Mutation | Result |
| --- | --- | --- |
| base | — | PASS (307 states, `Progress` holds, no deadlock) |
| NoCut | never cut | KILLED (`BoundedWait`) |
| GiveBackOne | gives back one slot too few | KILLED (`Exact`) |
| NoGiveBack | drops the unserved slots | KILLED (`Exact`) |
