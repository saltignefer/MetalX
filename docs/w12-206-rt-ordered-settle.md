# W12-206: the `fence_wait` jump under async compute, and the ordered RT settle

## The measurement

On the M3 Max with Series X native RT (`081d2ccc`),
`VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1` with `VICTORY_METAL_RT_TARGETED_SETTLE=1`
cut GPU union time by 5.48 ms per frame. Wall time still rose by 6.8 to 14 ms
per frame, because `fence_wait_ms` went from 0.36 to 12.86. The run counted
`async_q_rt_settles=1`, `rt_settle_timeouts=0` and `upload_commit_waits=0`
per frame.

## Where `fence_wait` is charged

| Site | Code | Runs with the lanes off |
|---|---|---|
| `held_write` | `queue.rs` `Held::MetalWrite` | yes |
| `held_copy` | `queue.rs` `Held::MetalCopy` | yes |
| `gpu_wait` | `metal.rs` `wait_for_gpu` | yes |
| `reclaim` | `metal.rs` `reclaim_retired` backstop | yes |
| `submission` | `metal_render.rs` `wait_submission` | yes |
| `bounded` | `metal_render.rs` `wait_submission_bounded` | only through the RT settles below |
| `upload_budget` | `metal_render.rs` `commit_texture_uploads` | yes |
| `rt_settle` | `metal_async_queue::settle_lanes` | **no**: it returns at once unless the lanes are on |
| `rt_ring` | `metal_async_queue::settle_serial` | **no** |

The upload waits the lanes add (`async_q_upload_waits=9`) are GPU waits:
`encodeWaitForEvent` is encoded in the compute-lane buffer. The CPU-side
upload hold (`upload_commit_waits`) counted 0. So the only CPU wait that is
new with the lanes on and fired in that run is the single RT settle per
frame. It goes through `wait_submission_bounded`, the `metal_render.rs:2755`
site. W12-192 waits up to the newest producer, and every compute-lane buffer
counts as a producer. Completion is a prefix in commit order. So the settle
waits until the async compute flight committed just before the RT op
completes, and with it everything committed earlier. That flight is the
overlapped work the lanes exist to hide.

The `metal_fence_sites` module confirms this on the next run. With
`VICTORY_METAL_FRAME_PROFILE=1`, each present logs one `[vm-fence-wait]`
line with `<site>_us` and `<site>_n` for every site above. A site is
measured only where the profile charges `fence_wait`, and only the outermost
site on a thread counts, so the sites add up to the stage.

## Why the wait cannot become a GPU event

The RT bridge reads the TLAS instance table on the CPU while it encodes:
transforms, masks, BLAS addresses and pointer arrays (`read_instances`). It
uses them to resolve each BLAS to a native acceleration structure and to
write the Metal instance descriptors. An `MTLEvent` or `MTLSharedEvent` wait
in the RT command buffer orders later GPU work. It does not order that CPU
read. Two changes could remove the wait entirely, and both are larger than
this lever:

- translate instances on the GPU with a native kernel that maps BLAS
  addresses to resource IDs;
- move the TLAS encode to a worker that runs after its producers, gated by an
  event. This breaks the rule that a committed buffer never waits for an
  uncommitted one.

## `VICTORY_METAL_RT_ORDERED_SETTLE=1|shadow`

The lever is off by default. It is runtime-only, so it is in both
`CALLER_LEVERS` and `RUNTIME_ONLY_LEVERS`, and it touches no shader code.

The RT op is a direct-lane op. The title orders it after these producers:

- every direct-lane producer;
- every CPU write attached with `write_after`;
- the compute flights whose boundaries the direct lane waits for: a passed
  fence or memory wait, an unmet wait at a present, a name switch, or
  compute depth copies (`Joins::ordered_compute_serial`).

The settle waits for `min(W12-192 target, max(direct producer, ordered
compute serial))`. Every write the title ordered before the build has
landed when the CPU reads it.

The settle no longer waits for a compute flight the title runs alongside the
RT op. If such a flight writes the instance table, the title has a data race
(D3D12 leaves it undefined on async-compute hardware), and the read can be
torn.

`shadow` keeps the W12-192 wait. When the ordered settle would skip the whole
wait, the bridge reads the table before the wait and again after it, and
compares the two reads bit for bit. When it would only narrow the wait, the
wait runs in two stages: first to the ordered target, then the first read,
then on to the W12-192 target and the second read. Both classes are checked,
`avoidable_wait_us` times only the stage `1` would skip, and the total wait is
unchanged. Every 60 frames it logs `[vm-rt-ordered]`
with these fields: `settles`, `stalls_avoided`, `narrowed`,
`target_serial_delta`, `mismatch` (must be 0), `avoidable_wait_us`,
`parity_checks` and `parity_mismatch`, `bound_direct`, `bound_compute` and
`bound_cpu`.
Run `shadow` first. Use `1` only if `parity_mismatch` stays 0.

## W12-215: `shadow0` and `skip`

The live M3 Max run `wave12-6c-sx-rt-shadow` used
`ASYNC_COMPUTE_QUEUE=1`, `AGGRESSIVE=1` and `RT_TARGETED_SETTLE=1`. It
showed 42 to 51% async GPU overlap (6.61 ms per frame less `GPU union`).
It also showed `rt_settle_us` at 14.96 ms per frame, with `shadow`
reporting `stalls_avoided=0, narrowed=0`: the direct-lane producer always
reaches W12-192's target, so the ordered settle skips nothing. With the
lanes off the settle costs 0 ms: `RtState::settle` returns at
`!memory.overlap()` before any wait.

Two more opt-in values. The default stays off.

- `shadow0` keeps W12-192's wait, the same as `shadow` and off. At every
  settle it reads the instance table before any wait, as if the bound were
  0 (the `Saving::Avoided` path of `wait_stages`). It then times the whole
  wait into `avoidable_wait_us` and compares the read after it bit for bit
  (`parity_checks`, `parity_mismatch`). It checks what `skip` would read.
- `skip` waits for no GPU producer. That is what the lanes-off path does,
  and the GPU-side ordering stays as it is: `Joins` and the `MTLEvent`
  waits encoded into the command buffers. It still waits for the newest
  committed buffer that a CPU write or copy is attached to
  (`metal_render::write_after`, `Producers::cpu`) when that buffer has not
  completed. Use it only after `shadow0` showed `parity_mismatch=0`.

In both modes, as in `shadow`, `[vm-rt-ordered]` adds three counters:
`bound_direct` counts settles where `direct_write >= base`,
`bound_compute` counts settles where `ordered_compute_serial >= base`, and
`bound_cpu` counts settles where `skip` would still wait for `Producers::cpu`
(`min(base, cpu)` not yet completed). Under `shadow0` it shows whether
`write_after` keeps `skip` waiting.
Under `skip`, `stalls_avoided` counts settles with no CPU write pending, and
`narrowed` counts settles that waited for one.

### `write_after` and `skip`

The guest queue's drainer passes a held CPU write or copy (`Held::MetalWrite`,
`Held::MetalCopy`, a present's host value included) to the completion
worker with `write_after(serial, op)` when the queue's GPU work in flight
`serial` must run first. The worker runs the op once that buffer completes,
before the buffer counts as complete. The title ordered that write before
the RT op, so a read of the table before the buffer completes reads it
stale.

With the lanes off, `RtState::settle` returns at `!memory.overlap()`. It
waits for nothing, not even for such a buffer: lanes-off behaviour that
this change keeps as it is. `skip` does not copy that gap. `attached`
records the serial in `Producers::cpu`, and `skip` waits for
`min(base, cpu)` while it has not completed, through the same bounded wait
(a timeout still reads nothing). When no CPU write is pending, `skip`
waits for nothing. Before the bridge reuses an RT ring partition, it waits
for that partition separately (`settle_serial`, the `rt_ring` site).
`skip` leaves that wait unchanged.

What `skip` gives up: a GPU producer of the table still running when the
CPU reads it is read as it is, as with the lanes off. `shadow0`'s
`parity_mismatch` counts exactly those reads on the live run.

## Formal check

`scripts/formal/async_rt_gpu_sync/check.py` (TLC) models these cases:

- direct, compute and failed buffers;
- `write_after`;
- owed, encoded and `latest` direct-lane waits;
- stalls and shutdown with bounded waits;
- the shadow parity sample;
- `shadow0` (sample before any wait) and `skip`;
- `GpuTable`: whether a GPU buffer writes the table at all.

It checks these properties:

- `NoTornRead`, `NoMissingBottom` and `TargetWithinBase` in all modes,
  except that under `Skip/gpu` `NoTornRead` and `NoMissingBottom` are
  witnesses (TLC must find them broken);
- `ShadowWaitsBase`, `ParityExact` and `ParityWhenSkipped` in shadow;
- `NoTornAny` with the lever off, in shadow and in shadow0;
- `Shadow0WaitsBase` and `ParityDetectsGpuWrite` in shadow0: a settle that
  waited while a GPU writer of the table ran gives a mismatch;
- `SkipWaitsOnlyForCpu` in skip: no wait while no CPU write is pending;
- `NoTornRead`, `NoMissingBottom` and `NoTornAny` in skip when only CPU
  writes reach the table (`GpuTable = FALSE`);
- deadlock freedom in every mode.

Five witnesses show what `1` and `skip` change. Both wait less than
W12-192. `1` leaves the title's unordered race reachable. When a GPU
buffer writes the table, `skip` reads it torn or with a BLAS address not
yet written. 20 mutations must be killed: the 14 of W12-206 and 6 for
`shadow0` and `skip`.

## L4-AQ: `skip_overlap`

`skip` still waits for the newest buffer that any pending attached CPU
write rides on. Most of those writes do not touch what the RT run reads.
`VICTORY_METAL_RT_ORDERED_SETTLE=skip_overlap` (opt-in, off by default)
waits only for the newest pending write that shares a 4 KiB page with what
the run reads on the CPU after its settle (`metal_rt_ordered_settle`).

- **What a write is.** `write_after` records each write's bytes with its
  buffer serial (`PendingWrites`). It records them only under this mode.
  Entries drop once their buffer completed: `COMPLETED` moves only after
  the completion worker ran the buffer's CPU writes.
- **What the run reads.** The read set comes from the run itself, at its
  settle (`metal_rt_exec::read_set`). It covers every top level's instance
  table or pointer array, the descriptors each pointer array names (read
  during the settle), and the stub a compacting copy to another address
  reads from its source (`stub_kind`). `read_instances`, `instance_bytes`
  and the read set walk the same regions (`instance_regions`).
- **Physical views.** One physical page may be shown at several guest
  addresses (`XMemMapPhysicalPages`). Both sides add the pages of their
  canonical spans (`title_memory_alias_spans`), asked at the settle,
  because views move.
- **Unknown.** The mode waits as `skip` does (`Bounds::cpu`) when:
  - a pending write lands on a pointer array, so the descriptors it names
    are not known yet;
  - a pointer array cannot be read, or a size overflows;
  - the views of a range cannot be told.

  A wait that gives up reads nothing, as in every mode.

`[vm-rt-ordered]` adds these counters under this mode only:

| Counter | What it counts |
|---|---|
| `overlap_skipped` | settles where `skip` would wait and this mode does not |
| `overlap_narrowed` | settles where this mode waits for an earlier serial than `skip` |
| `overlap_waits` | waits for a write that meets the reads |
| `overlap_unknown` | waits as `skip` because the read set is unknown |
| `overlap_timeouts` | waits that gave up |
| `overlap_attached` | writes recorded since the last line |
| `overlap_pending_max` | the longest pending list since the last line |

When `overlap_attached` is above zero, `write_after` is wired. Then
`overlap_skipped == bound_cpu` means no settle met a pending write.

Model: Loopy's `formal/rt_skip_overlap.tla`. Seven bug configs each have a
host test that kills them: `DropOverlap`, `StartOnly`, `HalfOpen`, `Oldest`,
`StaleRS`, `WaitAnyCpu` and `TimeoutReads`. The model has no physical views
and no pointer-array → unknown rule yet. The proptest
`metal_rt_ordered_settle::tests::model` covers both.

### Remaps during the run (`overlap_regen`)

A pending write that `skip_overlap` skipped lands by guest address when its
buffer completes (`complete_cpu_writes`). If the title remaps that address
onto a page the run reads (`XMemMapPhysicalPages`, a scatter, an unmap, a
page-mapping copy) after the read set was taken, the write lands there after
the run read it. That is Loopy's `Move=any` trace.

The fix is a recheck of each read against a counter of remaps:

1. **Snapshot.** Before the read set, `metal_rt_exec::RtState::settle` takes
   `GuestMemory::views`. On the bridge that is `watch::mapping_activity`:
   the remap guards begun so far, or `None` while one is under way. Every
   xmem remap path holds a guard (`changing_views` or a remapping batch)
   from before the OS call until its records are updated.
   `TITLE_MEMORY_GEN` is not used here: it moves after the OS change.
2. **Recheck.** Each CPU read after the settle is followed by
   `RtState::recheck`: the instance tables in the plan, and a compacting
   copy's source stub in `run_copy`. The read comes first, then the check.
   Equal views mean the read set held while it was taken.
3. **Settle again.** Otherwise the run settles again as `skip`
   (`GuestMemory::settle_again`, read set unknown), so every write pending
   now lands, and the read is taken again. Nothing is rechecked after that.
   If that wait gives up, the top level is deferred, and a copy's stub is
   taken as none.
4. **Views changing at the snapshot.** No read set is handed over, so the
   wait is `skip`'s.

Other modes get constant views, so nothing changes for them.
`overlap_regen` counts the settles taken again.
