#!/usr/bin/env python3
"""TLC model of the MetalRS Arena Stage 1 contract (`MetalRsContract`).

Verifies the cross-module invariants of `crates/victory-gpu/src/backend/metal.rs`
before and after modular decomposition:
  Safety:
    - NoLockOrderInversion
    - NoUseAfterEvictWithoutGenBump
    - NoDropUnderLock (heavy drops never under `heaps`)
    - FenceSafety
    - ReclaimSerialized (`reclaim_title_backing` drops under `retired_title`)
  Liveness (<>):
    - RetiredResourcesEventuallyReclaimed
    - CacheStaysEffectiveAfterChurn (no sticky-disabled cache state)

Also runs 7 failing mutations, one per property, and asserts TLC reports the
named property for each. `--only NAME` with an unknown name exits 2.

The model covers 6 locks (`ring`, `heaps`, `retired_title`, `chunks`, `typed`,
`pending_residency`); the other lock-order rules of
`docs/metal_rs_arena_contract.md` §3 are documented, not model-checked.

Writes `MetalRsContract.tla` and `.cfg` files into a temporary directory under
TMPDIR and removes the directory (including TLC `states/`) on exit so the git
worktree stays 100% clean and passes `cargo xtask policy`.

Usage: check.py [--jar tla2tools.jar] [--only NAME]
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

MODULE = "MetalRsContract"

SPEC = r"""
---- MODULE MetalRsContract ----
EXTENDS Naturals, Sequences, TLC

CONSTANTS Mut, MaxGen, MaxFlight

Locks == {"ring", "heaps", "retired_title", "chunks", "typed", "pending_res"}
Actors == {"submit", "reclaim", "worker"}

Rank(l) ==
    CASE l = "ring"          -> 1
      [] l = "heaps"         -> 2
      [] l = "retired_title" -> 3
      [] l = "chunks"        -> 4
      [] l = "typed"         -> 5
      [] l = "pending_res"   -> 6

\* Global DAG rule: strict rank increase, AND `heaps` + `retired_title` are never
\* held simultaneously (`retire_title_backing` drops `heaps` before locking `retired_title`).
CanAcquireInOrder(stack, l) ==
    /\ \A i \in 1..Len(stack) : Rank(stack[i]) < Rank(l)
    /\ ~(l = "retired_title" /\ \E i \in 1..Len(stack) : stack[i] = "heaps")
    /\ ~(l = "heaps" /\ \E i \in 1..Len(stack) : stack[i] = "retired_title")

\* Locks under which a heavy Metal object (`Buffer`, `Texture`, `Arc<MetalTexture>`)
\* must never be dropped. Of the modeled locks only `heaps` (`tex_evict::apply_sweep`
\* drops `gone` after `drop(state)`); `persistent_windows` and `FlightQueue.submit`
\* are leaf locks outside this model, pinned by Rust tests (see `MAP.md`).
\* `retired_title` is deliberately NOT here: `reclaim_title_backing` MUST drop its
\* batches under it (see `ReclaimSerialized`).
NoDropLocks == {"heaps"}

VARIABLES
    owner,              \* [Locks -> Actors \cup {"none"}]
    held,               \* [Actors -> Seq(Locks)]
    lockOrderViolated,  \* BOOLEAN
    dropUnderLock,      \* BOOLEAN
    staleUse,           \* BOOLEAN
    fenceViolated,      \* BOOLEAN
    typedLive,          \* BOOLEAN: canonical entry present in `self.typed`
    evictGen,           \* 0..MaxGen: `self.typed_evict_gen`
    mirrorHas,          \* BOOLEAN: `TypedMirror` holds cached entry
    mirrorGen,          \* 0..MaxGen: generation tag of `TypedMirror`
    mirrorDisabled,     \* BOOLEAN: sticky-disable fault injection
    gpuSubmitted,       \* 0..MaxFlight
    gpuCompleted,       \* 0..MaxFlight
    retiredFences,      \* Seq(1..MaxFlight): FIFO parked retired batches
    submitPc,           \* submit actor control state
    reclaimPc,          \* reclaim actor control state
    workerPc,           \* worker actor control state
    workerGenBefore,    \* 0..MaxGen
    churnCount,         \* 0..MaxGen
    reclaimUnserialized \* BOOLEAN: a reclaim drop ran without `retired_title` held

vars == <<
    owner, held, lockOrderViolated, dropUnderLock, staleUse, fenceViolated,
    typedLive, evictGen, mirrorHas, mirrorGen, mirrorDisabled,
    gpuSubmitted, gpuCompleted, retiredFences,
    submitPc, reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized
>>

Init ==
    /\ owner = [l \in Locks |-> "none"]
    /\ held = [a \in Actors |-> <<>>]
    /\ lockOrderViolated = FALSE
    /\ dropUnderLock = FALSE
    /\ staleUse = FALSE
    /\ fenceViolated = FALSE
    /\ typedLive = TRUE
    /\ evictGen = 0
    /\ mirrorHas = TRUE
    /\ mirrorGen = 0
    /\ mirrorDisabled = FALSE
    /\ gpuSubmitted = 0
    /\ gpuCompleted = 0
    /\ retiredFences = <<>>
    /\ submitPc = "idle"
    /\ reclaimPc = "idle"
    /\ workerPc = "idle"
    /\ workerGenBefore = 0
    /\ churnCount = 0
    /\ reclaimUnserialized = FALSE

Acquire(a, l) ==
    /\ owner[l] = "none"
    /\ owner' = [owner EXCEPT ![l] = a]
    /\ held' = [held EXCEPT ![a] = Append(@, l)]
    /\ lockOrderViolated' = (lockOrderViolated \/ ~CanAcquireInOrder(held[a], l))

ReleaseTop(a, l) ==
    /\ Len(held[a]) > 0
    /\ held[a][Len(held[a])] = l
    /\ owner[l] = a
    /\ owner' = [owner EXCEPT ![l] = "none"]
    /\ held' = [held EXCEPT ![a] = SubSeq(@, 1, Len(@) - 1)]
    /\ UNCHANGED lockOrderViolated

\* ---------------------------------------------------------------------------
\* Actor 1: Submit thread (`retire_title_backing` + `evict_typed_locked` + seal)
\*   Strict lock sequence:
\*     ring -> heaps -> chunks -> typed (evict + gen bump) -> drop(typed)
\*     -> drop(chunks) -> drop(heaps) -> retired_title (retire + seal)
\*     -> drop(retired_title) -> drop(ring)
\*   Runs concurrently with Reclaim (which contends on `retired_title` & `chunks`)
\*   and Worker (which contends on `typed` and reads `evictGen` lock-free).
\* ---------------------------------------------------------------------------

SubmitStart ==
    /\ submitPc = "idle"
    /\ churnCount < MaxGen
    /\ gpuSubmitted < MaxFlight
    /\ typedLive = TRUE
    /\ Acquire("submit", "ring")
    /\ submitPc' = "ring"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

SubmitLockHeaps ==
    /\ submitPc = "ring"
    /\ Acquire("submit", "heaps")
    /\ submitPc' = "heaps"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

SubmitLockChunks ==
    /\ submitPc = "heaps"
    /\ Acquire("submit", "chunks")
    /\ submitPc' = "chunks"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

SubmitLockTyped ==
    /\ submitPc = "chunks"
    /\ Acquire("submit", "typed")
    /\ submitPc' = "typed"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* Evicts from `self.typed` and bumps `typed_evict_gen` BEFORE unlocking `self.typed`.
\* Mutation `MissedGenBump` skips the `evictGen` bump.
\* Mutation `StickyCacheDisable` latches `mirrorDisabled = TRUE`.
SubmitEvictTypedAndUnlock ==
    /\ submitPc = "typed"
    /\ ReleaseTop("submit", "typed")
    /\ typedLive' = FALSE
    /\ evictGen' = IF Mut = "MissedGenBump" THEN evictGen ELSE evictGen + 1
    /\ mirrorDisabled' = IF Mut = "StickyCacheDisable" THEN TRUE ELSE mirrorDisabled
    /\ churnCount' = churnCount + 1
    /\ submitPc' = "unlock_chunks"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, mirrorHas, mirrorGen,
                   gpuSubmitted, gpuCompleted, retiredFences, reclaimPc, workerPc,
                   workerGenBefore, reclaimUnserialized>>

SubmitUnlockChunks ==
    /\ submitPc = "unlock_chunks"
    /\ ReleaseTop("submit", "chunks")
    /\ submitPc' = "unlock_heaps"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* `tex_evict::apply_sweep`: the swept `gone` textures are collected under `heaps`
\* and dropped only after `drop(state)`. Mutation `DropUnderLock` drops them first.
SubmitUnlockHeaps ==
    /\ submitPc = "unlock_heaps"
    /\ IF Mut = "DropUnderLock"
       THEN dropUnderLock' = (dropUnderLock \/ \E l \in NoDropLocks : owner[l] = "submit")
       ELSE UNCHANGED dropUnderLock
    /\ ReleaseTop("submit", "heaps")
    /\ submitPc' = IF Mut = "DropUnderLock" THEN "lock_retired" ELSE "sweep_drop"
    /\ UNCHANGED <<staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

SubmitSweepDrop ==
    /\ submitPc = "sweep_drop"
    /\ dropUnderLock' = (dropUnderLock \/ \E l \in NoDropLocks : owner[l] = "submit")
    /\ submitPc' = "lock_retired"
    /\ UNCHANGED <<owner, held, lockOrderViolated, staleUse, fenceViolated, typedLive, evictGen,
                   mirrorHas, mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

SubmitLockRetired ==
    /\ submitPc = "lock_retired"
    /\ Acquire("submit", "retired_title")
    /\ submitPc' = "seal"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

SubmitSealAndUnlockRetired ==
    /\ submitPc = "seal"
    /\ ReleaseTop("submit", "retired_title")
    /\ gpuSubmitted' = gpuSubmitted + 1
    /\ retiredFences' = Append(retiredFences, gpuSubmitted + 1)
    /\ submitPc' = "unlock_ring"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuCompleted, reclaimPc, workerPc,
                   workerGenBefore, churnCount, reclaimUnserialized>>

SubmitUnlockRing ==
    /\ submitPc = "unlock_ring"
    /\ ReleaseTop("submit", "ring")
    /\ submitPc' = "idle"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* ---------------------------------------------------------------------------
\* Actor 2: Reclaim thread (`reclaim_title_backing`; residency removal as in
\*   `release_retired_with_heaps`). Once `gpuCompleted >= Head(retiredFences)` it takes
\*   `retired_title -> chunks -> pending_res`, removes residency, releases
\*   `pending_res` and `chunks`, and drops the batch (views, buffers, `cleanup()`)
\*   WHILE STILL HOLDING `retired_title`: a direct `VirtualFree` on another thread
\*   must not return while this thread is still unmapping its wrappers.
\* Mutations: `EarlyReclaim` skips the fence check (FenceSafety);
\*   `OffByOneFence` waits for `gpuCompleted > fence`, which the last batch never
\*   sees (RetiredResourcesEventuallyReclaimed); `LockInversion` takes `heaps`
\*   under `chunks`; `UnserializedReclaim` releases `retired_title` before the
\*   drop (ReclaimSerialized).
\* ---------------------------------------------------------------------------

GpuComplete ==
    /\ gpuCompleted < gpuSubmitted
    /\ gpuCompleted' = gpuCompleted + 1
    /\ UNCHANGED <<owner, held, lockOrderViolated, dropUnderLock, staleUse, fenceViolated,
                   typedLive, evictGen, mirrorHas, mirrorGen, mirrorDisabled,
                   gpuSubmitted, retiredFences,
                   submitPc, reclaimPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

FenceReached ==
    CASE Mut = "EarlyReclaim"  -> TRUE
      [] Mut = "OffByOneFence" -> gpuCompleted > Head(retiredFences)
      [] OTHER                 -> gpuCompleted >= Head(retiredFences)

ReclaimStart ==
    /\ reclaimPc = "idle"
    /\ Len(retiredFences) > 0
    /\ FenceReached
    /\ Acquire("reclaim", "retired_title")
    /\ reclaimPc' = "lock_chunks"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

ReclaimLockChunks ==
    /\ reclaimPc = "lock_chunks"
    /\ Acquire("reclaim", "chunks")
    /\ reclaimPc' = "lock_pending"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* Mutation `LockInversion`: acquires `heaps` (rank 2) while holding `chunks` (rank 4).
ReclaimLockPendingOrInvert ==
    /\ reclaimPc = "lock_pending"
    /\ IF Mut = "LockInversion"
       THEN /\ Acquire("reclaim", "heaps")
            /\ reclaimPc' = "unlock_inverted"
       ELSE /\ Acquire("reclaim", "pending_res")
            /\ reclaimPc' = "unlock_pending"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

ReclaimUnlockInverted ==
    /\ reclaimPc = "unlock_inverted"
    /\ ReleaseTop("reclaim", "heaps")
    /\ reclaimPc' = "unlock_chunks"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

ReclaimUnlockPending ==
    /\ reclaimPc = "unlock_pending"
    /\ ReleaseTop("reclaim", "pending_res")
    /\ reclaimPc' = "unlock_chunks"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

ReclaimUnlockChunks ==
    /\ reclaimPc = "unlock_chunks"
    /\ ReleaseTop("reclaim", "chunks")
    /\ reclaimPc' = IF Mut = "UnserializedReclaim" THEN "unlock_retired_early" ELSE "drop_batch"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

ReclaimUnlockRetiredEarly ==
    /\ reclaimPc = "unlock_retired_early"
    /\ ReleaseTop("reclaim", "retired_title")
    /\ reclaimPc' = "drop_batch"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* Drops the batch's views/buffers and runs `cleanup()` (which may `VirtualFree`).
ReclaimDropBatch ==
    /\ reclaimPc = "drop_batch"
    /\ dropUnderLock' = (dropUnderLock \/ \E l \in NoDropLocks : owner[l] = "reclaim")
    /\ reclaimUnserialized' = (reclaimUnserialized \/ owner["retired_title"] # "reclaim")
    /\ fenceViolated' = (fenceViolated \/ Head(retiredFences) > gpuCompleted)
    /\ retiredFences' = Tail(retiredFences)
    /\ reclaimPc' = IF owner["retired_title"] = "reclaim" THEN "unlock_retired" ELSE "idle"
    /\ UNCHANGED <<owner, held, lockOrderViolated, staleUse, typedLive, evictGen,
                   mirrorHas, mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted,
                   submitPc, workerPc, workerGenBefore, churnCount>>

ReclaimUnlockRetired ==
    /\ reclaimPc = "unlock_retired"
    /\ ReleaseTop("reclaim", "retired_title")
    /\ reclaimPc' = "idle"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, workerPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* ---------------------------------------------------------------------------
\* Actor 3: Worker / TypedMirror lookup & post-churn repopulation
\* ---------------------------------------------------------------------------

\* Fast lock-free mirror lookup: checks `mirrorHas /\ mirrorGen = evictGen`.
\* If it hits while `~typedLive`, records `staleUse = TRUE` (use-after-evict!).
WorkerMirrorLookup ==
    /\ workerPc = "idle"
    /\ IF ~mirrorDisabled /\ mirrorHas /\ mirrorGen = evictGen
       THEN /\ staleUse' = (staleUse \/ ~typedLive)
            /\ UNCHANGED <<workerPc, workerGenBefore, mirrorHas, mirrorGen, reclaimUnserialized>>
       ELSE /\ workerGenBefore' = evictGen
            /\ mirrorHas' = FALSE
            /\ mirrorGen' = evictGen
            /\ workerPc' = "lock_typed"
            /\ UNCHANGED staleUse
    /\ UNCHANGED <<owner, held, lockOrderViolated, dropUnderLock, fenceViolated, typedLive,
                   evictGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, reclaimPc, churnCount, reclaimUnserialized>>

WorkerLockTyped ==
    /\ workerPc = "lock_typed"
    /\ Acquire("worker", "typed")
    /\ workerPc' = "in_typed"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, typedLive, evictGen, mirrorHas,
                   mirrorGen, mirrorDisabled, gpuSubmitted, gpuCompleted, retiredFences,
                   submitPc, reclaimPc, workerGenBefore, churnCount, reclaimUnserialized>>

\* Under `self.typed`: if evicted (`~typedLive`), recreates the view (liveness after churn),
\* unlocks `self.typed`, and populates `TypedMirror` iff `evictGen` did not advance since
\* `workerGenBefore` and `~mirrorDisabled`.
WorkerPopulateAndUnlock ==
    /\ workerPc = "in_typed"
    /\ ReleaseTop("worker", "typed")
    /\ typedLive' = TRUE
    /\ IF ~mirrorDisabled /\ workerGenBefore = evictGen
       THEN /\ mirrorHas' = TRUE
            /\ mirrorGen' = evictGen
       ELSE /\ mirrorHas' = FALSE
            /\ mirrorGen' = evictGen
    /\ workerPc' = "idle"
    /\ UNCHANGED <<dropUnderLock, staleUse, fenceViolated, evictGen, mirrorDisabled,
                   gpuSubmitted, gpuCompleted, retiredFences, submitPc, reclaimPc,
                   workerGenBefore, churnCount, reclaimUnserialized>>

Next ==
    \/ SubmitStart
    \/ SubmitLockHeaps
    \/ SubmitLockChunks
    \/ SubmitLockTyped
    \/ SubmitEvictTypedAndUnlock
    \/ SubmitUnlockChunks
    \/ SubmitUnlockHeaps
    \/ SubmitSweepDrop
    \/ SubmitLockRetired
    \/ SubmitSealAndUnlockRetired
    \/ SubmitUnlockRing
    \/ GpuComplete
    \/ ReclaimStart
    \/ ReclaimLockChunks
    \/ ReclaimLockPendingOrInvert
    \/ ReclaimUnlockInverted
    \/ ReclaimUnlockPending
    \/ ReclaimUnlockChunks
    \/ ReclaimUnlockRetiredEarly
    \/ ReclaimDropBatch
    \/ ReclaimUnlockRetired
    \/ WorkerMirrorLookup
    \/ WorkerLockTyped
    \/ WorkerPopulateAndUnlock

Fairness ==
    /\ WF_vars(SubmitLockHeaps)
    /\ WF_vars(SubmitLockChunks)
    /\ WF_vars(SubmitLockTyped)
    /\ WF_vars(SubmitEvictTypedAndUnlock)
    /\ WF_vars(SubmitUnlockChunks)
    /\ WF_vars(SubmitUnlockHeaps)
    /\ WF_vars(SubmitSweepDrop)
    /\ WF_vars(SubmitLockRetired)
    /\ WF_vars(SubmitSealAndUnlockRetired)
    /\ WF_vars(SubmitUnlockRing)
    /\ WF_vars(GpuComplete)
    /\ WF_vars(ReclaimStart)
    /\ WF_vars(ReclaimLockChunks)
    /\ WF_vars(ReclaimLockPendingOrInvert)
    /\ WF_vars(ReclaimUnlockInverted)
    /\ WF_vars(ReclaimUnlockPending)
    /\ WF_vars(ReclaimUnlockChunks)
    /\ WF_vars(ReclaimUnlockRetiredEarly)
    /\ WF_vars(ReclaimDropBatch)
    /\ WF_vars(ReclaimUnlockRetired)
    /\ WF_vars(WorkerMirrorLookup)
    /\ WF_vars(WorkerLockTyped)
    /\ WF_vars(WorkerPopulateAndUnlock)

Spec == Init /\ [][Next]_vars /\ Fairness

\* ---- Safety Invariants ----
NoLockOrderInversion == ~lockOrderViolated
NoUseAfterEvictWithoutGenBump == ~staleUse
NoDropUnderLock == ~dropUnderLock
ReclaimSerialized == ~reclaimUnserialized
FenceSafety ==
    /\ ~fenceViolated
    /\ gpuCompleted <= gpuSubmitted
    /\ \A i \in 1..Len(retiredFences) : retiredFences[i] <= gpuSubmitted

\* ---- Liveness Properties (<>) ----
ChurnDone == churnCount = MaxGen /\ submitPc = "idle"
RetiredResourcesEventuallyReclaimed == [](Len(retiredFences) > 0 => <>(Len(retiredFences) = 0))
CacheStaysEffectiveAfterChurn == [](ChurnDone => <>(typedLive /\ mirrorHas /\ ~staleUse))

====
"""

BASE_CONSTS = {"MaxGen": 2, "MaxFlight": 2}
SAFETY_INVS = [
    "NoLockOrderInversion",
    "NoUseAfterEvictWithoutGenBump",
    "NoDropUnderLock",
    "FenceSafety",
    "ReclaimSerialized",
]
LIVENESS_PROPS = [
    "RetiredResourcesEventuallyReclaimed",
    "CacheStaysEffectiveAfterChurn",
]

# (cfg_filename, mut_name, invariants, properties, expect_violation, expected_marker)
# Every safety invariant and every liveness property has one mutation that breaks
# it alone. A liveness mutation is checked against its own property only, so the
# generic "Temporal properties were violated" marker names one property.
RUNS = [
    ("MetalRsContract.cfg", "Base", SAFETY_INVS, LIVENESS_PROPS, False, None),
    ("mut_lock_inversion.cfg", "LockInversion", SAFETY_INVS, [], True,
     "Invariant NoLockOrderInversion is violated"),
    ("mut_missed_gen_bump.cfg", "MissedGenBump", SAFETY_INVS, [], True,
     "Invariant NoUseAfterEvictWithoutGenBump is violated"),
    ("mut_drop_under_lock.cfg", "DropUnderLock", SAFETY_INVS, [], True,
     "Invariant NoDropUnderLock is violated"),
    ("mut_early_reclaim.cfg", "EarlyReclaim", SAFETY_INVS, [], True,
     "Invariant FenceSafety is violated"),
    ("mut_unserialized_reclaim.cfg", "UnserializedReclaim", SAFETY_INVS, [], True,
     "Invariant ReclaimSerialized is violated"),
    ("mut_off_by_one_fence.cfg", "OffByOneFence", SAFETY_INVS,
     ["RetiredResourcesEventuallyReclaimed"], True, "Temporal properties were violated"),
    ("mut_sticky_cache_disable.cfg", "StickyCacheDisable", SAFETY_INVS,
     ["CacheStaysEffectiveAfterChurn"], True, "Temporal properties were violated"),
]


def find_jar(arg: str | None) -> str:
    candidates = [
        arg,
        os.environ.get("TLA2TOOLS_JAR"),
        str(pathlib.Path.home() / "formal/tla2tools.jar"),
        "/home/debian/formal/tla2tools.jar",
    ]
    for path in candidates:
        if path and pathlib.Path(path).is_file():
            return path
    sys.exit("tla2tools.jar not found: pass --jar or set TLA2TOOLS_JAR")


def parse_states(text: str) -> str:
    m = re.findall(r"(\d+) states generated, (\d+) distinct states found", text)
    if m:
        gen, dist = m[-1]
        return f"{gen} generated, {dist} distinct"
    return "states=unknown"


def run_tlc(
    jar: str,
    work: pathlib.Path,
    cfg_name: str,
    mut: str,
    invariants: list[str],
    properties: list[str],
) -> tuple[bool, bool, str, str]:
    cfg = work / cfg_name
    lines = [
        f'CONSTANTS Mut = "{mut}"',
        *(f"{k} = {v}" for k, v in BASE_CONSTS.items()),
        "SPECIFICATION Spec",
        *(f"INVARIANT {inv}" for inv in invariants),
        *(f"PROPERTY {prop}" for prop in properties),
    ]
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    metadir = work / f"states_{mut}"
    cmd = [
        "java",
        "-XX:+UseParallelGC",
        "-cp",
        jar,
        "tlc2.TLC",
        "-workers",
        "4",
        "-metadir",
        str(metadir),
        "-config",
        str(cfg),
        f"{MODULE}.tla",
    ]
    out = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=False)
    text = out.stdout + out.stderr
    clean = "Model checking completed. No error has been found." in text
    violated = (
        "is violated" in text
        or "Temporal properties were violated" in text
        or "Deadlock reached" in text
    )
    return clean, violated, parse_states(text), text


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MetalRsContract TLC verification + mutations")
    parser.add_argument("--jar", default=None, help="Path to tla2tools.jar")
    parser.add_argument("--only", default=None, help="Run only one config/mutation by name")
    args = parser.parse_args()

    selected = [run for run in RUNS if not args.only or args.only in (run[1], run[0])]
    if not selected:
        names = ", ".join(run[1] for run in RUNS)
        print(f"check.py: --only {args.only!r} names no run (known: {names})", file=sys.stderr)
        return 2
    jar = find_jar(args.jar)
    failed = False
    with tempfile.TemporaryDirectory(prefix="metal-rs-contract-tlc-") as tmp:
        work = pathlib.Path(tmp)
        (work / f"{MODULE}.tla").write_text(SPEC, encoding="utf-8")

        for cfg_name, mut, invs, props, expect_violation, marker in selected:
            clean, violated, states, text = run_tlc(jar, work, cfg_name, mut, invs, props)
            if expect_violation:
                marker_ok = marker is None or marker in text
                ok = violated and not clean and marker_ok
                status = "CAUGHT" if ok else "MISSED"
                print(f"[{status}] {cfg_name} (Mut={mut}): {states}")
                if not ok:
                    failed = True
                    print(text)
            else:
                ok = clean and not violated
                status = "PASS" if ok else "FAIL"
                print(f"[{status}] {cfg_name} (Mut={mut}): {states}")
                if not ok:
                    failed = True
                    print(text)

    caught = sum(1 for run in selected if run[4])
    print(f"[SUMMARY] {len(selected)} run(s), {caught} mutation(s) expected caught, "
          f"{'FAILED' if failed else 'OK'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
