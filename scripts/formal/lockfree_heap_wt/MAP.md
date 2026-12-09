# Lock-free heap write-through (W12-238)

`VICTORY_METAL_LOCKFREE_HEAP_WT=off|shadow|1` (`crates/victory-gpu/src/backend/metal_lockfree_heap_wt.rs`,
`metal/heap_wt.rs`, the hold prologue and epilogue in `metal/heaps_lock.rs`, the hooks in
`metal/pure_slots.rs::cbv_write_through` and `cbv_wt_carry`).

Run `TMPDIR=/work/tmp ~/formal-venv/bin/python -I -B scripts/formal/lockfree_heap_wt/check.py --mutations`
(TLC; the script writes the TLA+ module, since the asset policy admits no `.tla` file).
The base runs explore about 30M and 9M distinct states (several minutes under `heavy-slot -c 4`).

## Model to code

| Model | Code |
| --- | --- |
| `heap[s]` (entry, pool key, table words) | `MetalHeap::entries[s]`, `pool_ranges` (range and key), `pool_marked`, `tables` (`heap_wt::held_locked`) |
| `st[s]` | the slot's `SlotStamp` (`MetalSlotCache::publish`, `invalidate_if_published`, `note_title_write`) |
| `cell[s]` (usable, entry, table, key, era) | `WtCell` (64 bytes; `FILLED`/`MARKED`, the words, the era in `state`'s high half) |
| `cown[s]` | `WtCell::take`/`give` (`seq` odd by compare-exchange) |
| `era` | `WtTable::era`, moved by `new_era` when `view_tables` makes a heap's tables |
| `gclosed`, `gcount` | `Gate` (bit 63 and the window count), `GATE` |
| `dirty` | `WtTable::bits` (two-level bitmap), `dirty`, `ANY_DIRTY` |
| `fk[s]` | the W12-236 `SlotFactCell` (`SlotFactsTable::withdraw_unlocked` from the title, `mark`/`close` from holds) |
| `lk`, `khist` | the slot's record key as a locked reader sees it (after the drain) |
| `rec[s]` | the record words at the slot's handle (`descriptor::record_key`) |
| `HAcq`…`HWait` | `heaps_lock::HeapsGuard::new` → `heap_wt::begin_hold` → `Gate::close` |
| `HDrain` | `begin_hold` → `WtTable::drain` → `heap_wt::drain_slot` (`PoolRanges::replace_key`, a mismatch withdraws the stamp) |
| `HOp` | any hold's writes; each marks through `FactsSink::mark` (the four key maps and the entry writers, as W12-236), `SlotBits::set`/`clear` and `ViewTables::set`/`set_if_changed` |
| `HRefill`, `HOpen` | `HeapsGuard::drop` → `MetalHeap::close_facts` → `heap_wt::close` → `WtTable::close`, then `heap_wt::end_hold` → `Gate::open` |
| `TPick` | the title's descriptor write and `note_title_write`, then `cbv_wt_slot`'s answer |
| `TEnter`…`TExit` | `heap_wt::carry_batch` → `Gate::enter`/`closing`/`exit` around `metal_lockfree_heap_wt::carry` |
| `Carries` | `verdict` (`cbv_wt::carry`'s test) on the cell, `usable` (era), the `still` closure (record, liveness, retires) |
| `CStart`, `CRead` | `metal_ccs_lockfree`'s lock-free facts probe |

## Mutations

`NoGateClose`, `NoGateCheck`, `NoWaitWindows`, `NoCellOwn`, `NoDirtyBit`, `NoDrain`,
`DrainAfterWork`, `NoMarkRemap`, `RefillBeforeWrite`, `NoVerdictEntry`, `NoEraCheck`,
`ExitBeforePublish`, `NoFactsWithdraw`: each must be killed.

Not modelled: the stamp's own revision protocol (as before: `holds_scoped` rechecks the
revision), the pool memory epochs (checked outside the window and again by every stamp check).
