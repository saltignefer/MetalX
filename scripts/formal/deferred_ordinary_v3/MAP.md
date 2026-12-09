# deferred_ordinary_v3 model map

`check.py` searches every interleaving of the refresh-ahead helper and the submit thread, with `VICTORY_METAL_DEFERRED_ORDINARY_V3` off and on. Its `BINDINGS` list fails the run when a line below changes.

| Model step | Code |
| --- | --- |
| `s_intent`, `s_views` | `metal_render.rs`: `intent()` before the heap use and dropped after `view_heaps` |
| `s_trylock`, `s_wants`, `s_acquire` | `metal/heaps_lock.rs` `lock` / `blocking`: `try_lock`, then `submit_wants`, then `spin_lock(try_recovering)`, then `Mutex::lock` |
| `s_hit`, `s_write` | `metal/pure_slots.rs` `pure_pass` (boundary): `slot_holds`, `take_ahead`, the write and its stamp |
| `h_yield` | `metal_refresh_ahead.rs` `yield_to_submit`: waits while the submit thread waits or intends, at most `YIELD_LIMIT` |
| `h_skip`, `h_lock`, `h_retry` | `acquire_politely` through `lock_for_batch` (`try_lock_ahead` only) |
| `h_late`, `h_take` | the `ahead::taken(job)` check under the lock, then `Holds::take` |
| `h_cut`, `h_write` | `DemandCut::next` (V3: `first`), `submit_waiting_now` (waits or intent), one slot of `pure_pass` |
| `h_end`, `h_release` | `pass.epoch == heap_epoch` before publishing, `give_back_unserved`, `ahead::release` |
| `rewrite` | `MetalSlotCache::note_title_write` (only before the job is taken) |
| `evict` | `texture_released`-style `heap_epoch` move with stamps invalidated, no heaps lock |

The lined stamp pages (`StampPage::Lined`) change only where a stamp lies. `metal_deferred_ordinary_v3_tests.rs` checks them against packed pages operation by operation.
