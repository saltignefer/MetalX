# Lock-free slot facts (W12-236)

`VICTORY_METAL_LOCKFREE_FACTS=off|shadow|1` (`crates/victory-gpu/src/backend/metal_lockfree_facts.rs`,
`metal_ccs_lockfree.rs`, the marks in `metal.rs` and `metal/*.rs`, the refill in
`metal/heaps_lock.rs`).

Run `TMPDIR=/work/tmp ~/formal-venv/bin/python -I -B scripts/formal/lockfree_slot_facts/check.py --mutations`
(TLC; the script writes the TLA+ module, since the asset policy admits no `.tla` file).

## Model to code

| Model | Code |
| --- | --- |
| `heap[s]` (entry version, record key) | `MetalHeap::entries[s]` and the key maps `live_slot_key` reads (`texture_keys`, `gpu_slots`, `pool_ranges`, `guest_slots`) |
| `Fact` | `MetalBackend::slot_fact_locked` (`slot_view_locked` before the view) |
| `cseq`, `ca`, `cb`, `cst` (two-step writes) | `SlotFactCell`: `seq` odd, the words, `seq` even (`SlotFactCell::write`) |
| `moment` | `SlotFactsTable::moment` (`open`, `close`, `snapshot`, `still`) |
| `WMark` | `SlotFactsTable::mark`, from `FactsSink::mark` in `GuestSlots::update`/`replace_key`, `SlotKeys::record`/`replace_key`, `PoolRanges::set_counted`/`set_pool_fast_memo`/`replace_key`, and `MetalHeap::facts.mark` before every entry write (`write_twin`, `write_record_reporting`, retire, decommit verify, eviction, `pool_parts`, the pure pass, `prepare_ordinary`, `direct_pin`, `tex_evict`) |
| `WApply` | the heap writes after the marks, in the same hold |
| `WFill`/`WRelease` | `HeapsGuard::drop` → `MetalHeap::close_facts` → `SlotFactsTable::close`, before the mutex goes; every hold that marks takes a `HeapsGuard` (`heaps_lock::lock`, `try_lock`, `try_lock_heaps` — the pure pass's `cbv_wt_carry` and `write_ahead` —, `try_lock_ahead`) |
| `GpFlip` | `metal_pure_slots::decide_index` (set once, no lock); readers keep `gpu_pool` with each cell and take it only under the same one |
| `made` | `SlotFactsTable::pages` (`OnceLock`, made on first fill, never moved or freed) |
| `RSnap`…`RStill` | `Facts::touch`/`fact`/`still` in `Probes::lock_free` (`Miss::Retry`: read again, at most `RETRIES`) |
| `RLock` | `Probes::lock_free`'s fallback: `slot_probe()` and `Facts` held, filling each miss (`SlotFactsTable::fill`) |
| `live`, `gen`, `view` | `descriptor` `LIVE_GENERATIONS`, the views table's generation per index |
| `cache`, `Q1`…`Q4` | `RecordFacts` (`RecordCell`: generation-keyed), `record_facts` |

## Mutations

`NoMarkWrite`, `NoMarkRemap`, `NoMarkRetire` (a write site left unmarked),
`NoOpen`, `EvenBeforeRefill`, `NoStill`, `NoOddCheck`, `NoSeqNoMoment`, `GpuPoolIgnored`,
`RefillBeforeWrite`, `FillUnlocked`, `FreshPageFilled`, `RecordNoGenCheck`,
`RecordNoLiveCheck`, `RecordReuseGeneration`: each must be killed.

The cell seqlock alone is not needed for safety under the table's moment
(`NoSeqNoMoment` removes both); it keeps a single cell read from tearing for
any reader that does not check the moment.
