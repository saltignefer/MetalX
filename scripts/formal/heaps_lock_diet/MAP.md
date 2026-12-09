# Heaps lock diet (W12-189)

`VICTORY_METAL_HEAPS_LOCK_DIET=1|shadow` (`crates/victory-gpu/src/backend/metal_heaps_lock_diet.rs`
`Prefetch`, `metal/pure_slots.rs` `diet_resolve`, `refresh_ahead_pool`, and the take in `pure_pass`).

Run `TMPDIR=/work/tmp python3 scripts/formal/heaps_lock_diet/check.py` (TLC; the
script writes the TLA+ module, since the asset policy admits no `.tla` file).

## Model to code

| Model | Code |
| --- | --- |
| `FE` (epoch read, answers dropped on a move) | `Prefetch::fill`, `epoch_now != self.epoch` |
| `F1` (`ret`, `mem` read first) | `diet_resolve`: `section_retires()` before `par_resolve`; `pure_resolve` reads the range's pool memory before it resolves |
| `F2`/`F3` (views lock tried, section map read, no answer for a retired section) | `par_resolve`: `try_table_view_with` (busy: `Fallback`), `pure_resolve` (no live section: `Fallback`) |
| `HTry` (try only, never while `waiting`) | `metal_refresh_ahead::lock_for_batch` (unchanged) |
| `HTake` `Accept` | `Prefetch::take` (`heap_epoch`) + `par::accept` (record key, `section_retires`, `SlotMemory::for_pool_range`) |
| `HTake` serial | the pass's own resolve under the lock, as before |
| `HWrite` stamp `ep = holdEpoch` | `PurePass::epoch` read at the pass start under the lock; publish only while unchanged |
| `SRemap`/`SRemap2` (map, then epoch) | remaps and texture changes under heaps: state changed, then `heap_epoch.fetch_add` |
| `TMem` | title writes moving the range's pool memory (`REMAP_GENS`, provenance) |
| `TRetire` (span gone and count moved, one step) | `pool::unregister`/`retire_within`: `invalidate_span()` then `note_section_retire()` |
| `TEpoch` | `texture_released`: `heap_epoch` moves with no lock |
| `views` | the descriptor views lock, taken heaps → views only |

`TRetire` is one step: the count is the retire's linearization point, as
`pool.rs` documents (`section_retires`) and W12-70 (`formal/metal-submit-parallel`)
models it. A section that retires after its slot was written is the existing
boundary's to handle; `StaleFree` covers live sections only and `Safe` covers
a retire before a take.

## Properties

- `Safe`: an answer taken under the lock is what the holder would resolve then.
- `StaleFree`: a live section's slot whose stamp holds holds the current entry.
- `Complete`: when the helper is done, every slot was written.
- `Progress`: the submit thread waiting gets the lock (WF).
- Deadlock check on.

## Results (S = 2, MaxEv = 3, SR = 2)

| Run | Mutation | Result |
| --- | --- | --- |
| base | — | PASS (222,746 distinct states, Progress, no deadlock) |
| NoEpochGuard | take ignores `heap_epoch` | KILLED (Safe) |
| NoMemGuard | take ignores pool memory | KILLED (Safe) |
| NoRetireGuard | take ignores `section_retires` | KILLED (Safe) |
| EpochReadLate | epoch read after the resolves | KILLED (Safe) |
| MemReadLate | pool memory read after the resolve | KILLED (Safe) |
| RetireReadLate | retires read after the resolve | KILLED (Safe) |
| KeepAcrossEpoch | answers kept and relabelled on an epoch move | KILLED (Safe) |
| GuardFirst | a remap moves the epoch before the map | KILLED (Safe) |
| ViewsHeld | views lock held into a blocking heaps lock | KILLED (deadlock) |
| DropRejected | a refused answer's slot is skipped, not resolved | KILLED (Complete) |
| EpochAba | epoch compared modulo 2 | KILLED (Safe) |
| MemAba | pool memory compared modulo 2 | KILLED (Safe) |

`GuardFirst` is an assumption on the code, not a branch of the lever: every
state a pool answer reads must change before the guard that covers it moves
(the same assumption `cbv_wt` and `record_prep2` answers, made by title
threads with no heaps lock, rest on).
