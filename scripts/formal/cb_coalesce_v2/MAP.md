# Command buffer coalescing v2 (W12-204)

`VICTORY_METAL_CB_COALESCE_V2=1|shadow` (`crates/victory-gpu/src/backend/metal_cb_coalesce.rs`).
Run `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/work/tmp python3 scripts/formal/cb_coalesce_v2/check.py`
(TLC; the script writes the TLA+ module, since the asset policy admits no `.tla` file).

## Where each open-buffer commit comes from

Every native commit runs under the native state (`NATIVE`), so the open
buffer's reserved serial (`latest_submission() + 1`) is the next commit's.
`[MetalCbCoalesceV2] split_*` counts each commit by reason; `split_forced_<site>`
names the `ForcedBy` caller.

| Trigger | Site | Reason |
| --- | --- | --- |
| Age (`VICTORY_METAL_OPEN_CB_AGE_US`, 2 ms) | `submit_ops` prologue and end, submit worker turn (`flush_open_metal(false)`) | `split_age` |
| Encoder cap (`open_flush_encoders`, ≤ 512) | same | `split_full` |
| Held line head: memory wait, CPU write, CPU copy, fence signal | `queue::drain_lines` | `memory_wait`, `held_write`, `held_copy`, `held_signal` |
| Present (item and presenter) | `queue.rs` Present, `presenter.rs` | `present` |
| Settle before a present | `settle_metal_present` | `settle` |
| Reclaim item, post-present reclaim, idle retirement, boundary reclaim | `queue.rs`, `submit_ops` prologue | `reclaim` |
| Direct title release, title retirement | `DirectRelease`, `with_flushed_render`, `commit_open_metal` | `title_release` |
| Retirement boundary | `at_native_boundary` | `retire` |
| CPU wait for the reserved serial | `wait_submission` → `commit_reserved_serial` | `wait_serial` |
| Pinned range renamed | `close_name_switch` | `name_switch` |
| Late cross-format upgrades, in-place sampled CPU copies, staging ring growth or overflow, other lane / owed join / upload behind (`async_queue::close_reason`, through `metal_async_cb_keep::must_close`), untracked wrappers without intra fences | `submit_ops` | `other` |
| `VICTORY_METAL_ASYNC_CB_KEEP=1` (KeepC): the kept compute-lane buffer before the submission's first upload (other lane, owed join, upload behind or foreseen) | `submit_ops` prologue (`metal_async_cb_keep::close_at_start`) | `other` |
| A waiter on a parked signal (v2) | `drain_lines`, `queue.rs` Held::MetalSignal | `fence_waiter` |

v2 changes only the held-line heads. A head's commit is skipped when the
line's newest submission is already committed (the open buffer holds only
other lines' work): a signal attaches to that flight; a write or copy that
does not go to the completion worker waits for that flight alone. A signal
of the open buffer's own work parks on the reserved serial and its commit
adopts it. Memory waits, completion-worker writes and copies, and writes or
copies of the line's own open work commit as before.

A signal parked on the reserved serial registers its async-queue alias
(`metal_async_queue::attached`) before that serial is committed;
`Joins::committed` replaces the alias with the flight's own boundary.

Trade-off: a guest that polls the fence value straight from memory (the
`GetGPUVirtualAddress` word, no `GetCompletedValue`, event or queue wait)
is no waiter, so nothing commits early for it. A parked signal then fires at
the open buffer's own due commit: at most `VICTORY_METAL_OPEN_CB_AGE_US`
(2 ms) after its work was encoded, or sooner at the encoder cap or a present.

## Model

Actors: a sync-mode encoder holding `NATIVE` across an encode, the submit
thread on line 1 (work, then a signal head: decide unlocked, then
`signal_after` under the flights lock, then `fence::awaited`), line 2 (a
fence wait head), a guest `SetEventOnCompletion` waiter (register, then look
for a parked signal; a request tries `NATIVE` without blocking, else nudges),
the GPU and the completion worker (flights lock, then the fence lock), and a
shutdown request (refused commits, parked signals released under the flights
lock).

Invariants: `Ordering` (the fence never moves before line 1's work ran,
shutdown aside), `ShutClean` (nothing parked after the shutdown release),
`Q2Order`. Properties: `WaiterLive`, `Q2Live`, `ParkedLive`; TLC's deadlock
check (a stuck state that is not `Done`). With `Age` off no timer commits:
only the waiter-triggered flushes release a parked signal.

| Run | Mutation | Result |
| --- | --- | --- |
| base | — | PASS (2,897 states) |
| base-age | age timer on | PASS (10,668) |
| base-shut | shutdown | PASS (14,736) |
| base-waiter-only | no line 2 | PASS (411) |
| base-queue-only | no CPU waiter | PASS (186) |
| NoNudge | no nudge (the encode's end still commits) | PASS, redundant (381) |
| NoEndFlush | the encode's end ignores the request (the nudge still commits) | PASS, redundant (404) |
| NoPark | an unattached signal completes at once | KILLED: Ordering |
| ParkUnlocked | park on the unlocked decision | KILLED: deadlock |
| NoAdopt | a commit adopts nothing | KILLED: deadlock |
| AdoptStrict | a commit adopts only earlier serials | KILLED: deadlock |
| NoWaiterFlush | a waiter does not commit | KILLED: deadlock |
| CheckBeforeRegister | a waiter looks before it registers | KILLED: deadlock |
| NoAwaitedCheck | the parker does not look for a registered waiter | KILLED: deadlock |
| NoNudgeNoEndFlush | neither the nudge nor the encode's end | KILLED: deadlock |
| NoQueueWaiter | a line's fence wait does not commit | KILLED: deadlock |
| BlockUnderW | a waiter blocks on `NATIVE` under the fence lock | KILLED: deadlock (lock cycle) |
| EarlyComplete | signals complete before the GPU ran the flight | KILLED: Ordering |
| NewBesides | a fresh buffer is committed beside the open one | KILLED: Ordering |
| ParkAfterShutdown | park after a shutdown request | KILLED: ShutClean |
| NoOrphanRelease | shutdown and refused commits leave parked signals | KILLED: ShutClean |
| OrphanUnlocked | the shutdown release skips the flights lock | KILLED: ShutClean |
