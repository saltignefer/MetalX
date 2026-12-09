# `MetalRsContract` TLA+ Formal Model — Code Mapping

This directory specifies and verifies the concurrency, lock-ordering, eviction-generation,
off-lock drop, and residency/cache liveness contracts of `crates/victory-gpu/src/backend/metal.rs`
before and after its clean-slate modular rewrite (see `docs/metal_rs_arena_contract.md`).

Because `xtask/src/policy.rs` admits only `.rs`, `.py`, `.md`, etc. (no standalone `.tla` or
`.cfg` files), `check.py` embeds `MetalRsContract.tla` and its `.cfg` configs as text, writes
them into a temporary directory under `TMPDIR`, runs TLC (`~/formal/tla2tools.jar`) on the base
specification and every failing mutation, and removes the temporary `states/` directory on exit.

## Variables -> Implementation Mapping

| TLA+ Variable | Code Location (`crates/victory-gpu/src/backend/`) | Meaning |
|---|---|---|
| `owner`, `held` | `metal.rs` `MetalBackend` (`ring`, `heaps`, `retired_title`, `chunks`, `typed`, `pending_residency`) + `metal/heaps_lock.rs` | Active lock ownership and per-actor held-lock stack across ranks `1..6` (`ring < heaps < retired_title < chunks < typed < pending_residency`; `heaps` and `retired_title` are mutually exclusive). These 6 are the only modeled locks; the other order rules of `docs/metal_rs_arena_contract.md` §3.2 (`directory`, `texture_heaps`, `texture_uploads`, `allocation_gate`, leaf locks, GPU waits) are review rules, not model-checked. |
| `typedLive` | `metal.rs` `MetalBackend::typed` (`Mutex<HashMap<(u64, u64, u32), (Texture, DescriptorEntry)>>`) | Whether a cached typed buffer view is currently live in `self.typed`. |
| `evictGen` | `metal.rs` `MetalBackend::typed_evict_gen` (`AtomicU64`) | Monotonic generation bumped with `Ordering::Release` inside `evict_typed_locked()` BEFORE releasing `self.typed`. |
| `mirrorHas`, `mirrorGen`, `mirrorDisabled` | `metal_ordinary_fast_v4.rs` `TypedMirror`, `metal.rs` `typed_mirror_get` / `typed_mirror_insert` / `typed_existing_fast` | Submit-thread mirror caching typed views keyed by `(backend_id, evict_gen)`. |
| `gpuSubmitted`, `gpuCompleted` | `metal_render.rs` `latest_submission()` / `completed_submission()` | Monotonic GPU submission and completion fence serials. |
| `retiredFences` | `metal.rs` `MetalBackend::retired_title` (`victory_metal::retire::Retirement<RetiredTitleBacking>`) | FIFO queue of retired title backing batches parked until `gpuCompleted >= Head(retiredFences)`. |
| `dropUnderLock`, `NoDropLocks` | `metal/tex_evict.rs` `apply_sweep()` (`drop(state)` at L333 before `drop(gone)` at L337) | A heavy Metal object (`Arc<MetalTexture>`, `Buffer`, `Texture`) dropped while holding a lock in `NoDropLocks = {"heaps"}`. `persistent_windows` (`clear_persistent_windows`, `metal.rs:7434`) and `FlightQueue` (`commit`) are leaf locks outside the model; `ordinary_fast_v4/check.py` M04 and `metal_contract_tests::contract_flight_retirement_ordering_and_fence_parking` pin them. |
| `reclaimUnserialized` | `metal.rs` `reclaim_title_backing()` (L3278–3308) | Set if the reclaim actor drops a batch (views, buffers, `cleanup()`) without holding `retired_title`. The real function holds `retired_title` across those drops on purpose, so a direct `VirtualFree` on another thread cannot return while wrappers are still being removed from residency. `release_retired_with_heaps()` (L4113) likewise drops `done` under `texture_heaps` (and the caller's `heaps` when lent, L4040) on purpose; neither is a `NoDropUnderLock` site. |

## Verified Properties

### Safety Invariants
1. **`NoLockOrderInversion`** — No actor ever acquires a lock of rank `<=` any lock it already holds, nor holds `heaps` and `retired_title` simultaneously (`retire_title_backing` drops `heaps` before locking `retired_title`).
2. **`NoUseAfterEvictWithoutGenBump`** — A reader consulting `TypedMirror` at `evictGen` never hits an entry whose canonical `self.typed` entry was evicted (`evict_typed_locked` always bumps `typed_evict_gen` under `self.typed` before unlock).
3. **`NoDropUnderLock`** — No heavy Metal object is dropped while its actor holds `heaps` (`apply_sweep` drops `gone` after `drop(state)`).
4. **`FenceSafety`** — Retired resources are never reclaimed while `gpuCompleted < retiredFence`.
5. **`ReclaimSerialized`** — `reclaim_title_backing` drops every batch while holding `retired_title`.

### Liveness Properties (`<>` / `~>`)
6. **`RetiredResourcesEventuallyReclaimed`** — Every retired batch parked behind a GPU fence is eventually reclaimed (`[](Len(retiredFences) > 0 => <>(Len(retiredFences) = 0))`) once the GPU advances `gpuCompleted`.
7. **`CacheStaysEffectiveAfterChurn`** — Once eviction churn subsides (`churnDone`), the typed view cache and `TypedMirror` recover to a live, hit-capable state (`[](churnDone => <>(typedLive /\ mirrorHas /\ ~staleUse))`) with no sticky-disabled state.

## Failing Mutations (Must Be Caught by TLC)

Each mutation breaks exactly one property; `check.py` requires TLC to report that property by name (`Invariant <Name> is violated`; liveness runs check only their own property, so `Temporal properties were violated` names it).

| Config Name | Mutation (`Mut`) | Expected Violation |
|---|---|---|
| `mut_lock_inversion.cfg` | `LockInversion` — acquires `heaps` (rank 2) while holding `chunks` (rank 4) | `NoLockOrderInversion` |
| `mut_missed_gen_bump.cfg` | `MissedGenBump` — `evict_typed_locked` removes entry without bumping `typed_evict_gen` | `NoUseAfterEvictWithoutGenBump` |
| `mut_drop_under_lock.cfg` | `DropUnderLock` — `apply_sweep` drops `gone` before releasing `heaps` | `NoDropUnderLock` |
| `mut_early_reclaim.cfg` | `EarlyReclaim` — reclaim takes a batch without checking `gpuCompleted >= fence` | `FenceSafety` |
| `mut_unserialized_reclaim.cfg` | `UnserializedReclaim` — `reclaim_title_backing` releases `retired_title` before dropping the batch | `ReclaimSerialized` |
| `mut_off_by_one_fence.cfg` | `OffByOneFence` — reclaim waits for `gpuCompleted > fence`, which the newest batch never sees | `RetiredResourcesEventuallyReclaimed` |
| `mut_sticky_cache_disable.cfg` | `StickyCacheDisable` — latches `mirrorDisabled = TRUE` after eviction churn | `CacheStaysEffectiveAfterChurn` |

`check.py --only <Mut or cfg name>` runs one entry; an unknown name exits `2`.
