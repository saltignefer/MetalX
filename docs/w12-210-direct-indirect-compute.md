# W12-210: `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE`

## Safety audit

Before the lever, every indirect dispatch had its arguments translated in its compute encoder
by `translate_indirect` (`crates/victory-metal/src/indirect.metal`). On a concurrent encoder a
fence stood before the translation and another after it.

- The translation does not copy the record unchanged. It bounds each axis to 65,535, allows x
  up to `WIDE_X` (2^20), bounds the whole grid to 2^24 groups, and zeroes a grid that was bounded
  to an empty axis. It does not scale the grid. Indirect grids already count thread groups
  (`draw.rs`, `metal_record_dispatch`: `(indirect, 0)`, with no `dispatch_dims::plan`), and no
  group-base split runs on the Metal path. So a direct dispatch runs exactly what the
  translation runs if, and only if, the record is in the bounds the translation leaves alone:
  x <= 2^20, y, z <= 65,535, and x*y*z <= 2^24 or one axis is 0 (`IDENTITY` in the model).
- Garbage records are not limited to the counted or multi-record class. `crate::indirect`
  states the cause: "a pass we drop or translate wrongly leaves whatever the memory held, and a
  dispatch past the host's limits runs until the host resets the display driver". In run 93 the
  garbage records seen were all-ones tails of mesh windows (multi-record). Neither the code nor
  the history shows garbage in a single uncounted dispatch record. Nothing rules it out either,
  because a dropped producer leaves the same stale bytes whatever the record count.
  Legitimate wide single dispatches exist (the 67,440- and 115,200-group tile lists of
  VI-BR-PORT 84eae35). They lie inside `WIDE_X`, so a direct dispatch runs them whole.
- The signature is always a single dispatch argument. `list.rs` `execute_indirect` takes only
  single-argument signatures, and it drops signatures that change root arguments.
- The CPU cannot read a record that the GPU writes in the same submission. No CPU check can
  bound it, so `1` needs a guard (below). It is not provably safe against a producer we
  translate wrongly without dropping anything.

## The lever

`VICTORY_METAL_DIRECT_INDIRECT_COMPUTE=1|shadow` is off by default. It is a
`launcher/macos` `CALLER_LEVERS` and `RUNTIME_ONLY_LEVERS` entry, so it changes no DXIL or
cache key. The code is in `crates/victory-gpu/src/backend/metal_render/direct_indirect.rs`.

- Eligible (`eligible`): one record and no count buffer. The stride is at least 12 bytes and a
  multiple of 4. The record is 4-aligned and lies whole inside a buffer with a GPU address, one
  the submission's guest refresh resolved again (`MetalIndirectArgs::stale`: a failed or busy
  refresh keeps the recorded allocation, which may not be the one the producers wrote). The
  dispatch has its own `Translate` step (it is not batched or hoisted to an interval site), and
  the encoder is not hazard-ordered. No replacement kernels run after the dispatch, and
  nothing else reads its translation: no GPU workload counting (particle probe, ray-resolve
  records) and no light trace, which captures the translated record (`observed`). The frame
  profile (`VICTORY_METAL_FRAME_PROFILE=1`) holds nothing back, so timing runs measure `1` and
  `shadow` as they run. Under `1` a direct dispatch is counted in
  `direct_indirect_dispatches_saved`, not in the translation's GPU work counters.
- Gate (`GateState`, `1` only): the gate is shut for the first 240 frames. It is also shut for
  240 frames after any dropped work and after any sampled eligible record that the translation
  bounded. Drops come from `metal_telemetry::record` (every kind of telemetry drop), an
  `ExecuteIndirect` dropped in `list.rs`, an indirect argument, count or index window that
  `draw.rs` cannot resolve, a texture-to-buffer copy skipped as unverified or for a missing
  source level, any encode failure of the submission (`EncodeOk::fail`: a byte copy left to
  the CPU after the submission, a refused buffer blit, a staged write that exceeded its
  staging, ...), a pass the bridge refused even when a fence stand-in kept the buffer valid
  (`victory_metal::pass::on_refused`), a guest argument no mapping resolves at submission, a
  failed UAV writeback, a failed synchronous side upload, an unavailable or failed command
  buffer, and each submission of a title list whose recording dropped work (`ListDrops`, so
  a replayed list renews the 240 frames). An event arrives on any thread; the
  next encoder plan latches it, and the 240 frames count from that plan's frame (saturating:
  a window reaching `u64::MAX` never ends). A dispatch planned direct goes back to its
  translation when an event arrives between the plan and its step (`confirm`), or between
  then and the handoff of the encoder's steps to the bridge (`handoff`: `revert` puts back
  the translation, a fence and the dispatch from it, the dispatch's pipeline and bindings
  bound again; the direct step leaves the bind state unknown, so they are bound in full
  either way). An event after the handoff shuts the gate from the next plan on. The plan's
  frame saturates at `u64::MAX` and never wraps. Every 16th frame,
  and while the gate is shut, eligible records are still translated. They carry a tag
  (`IndirectBatch::tag_direct`, `count_work` bit 3). For a tagged record, the kernel counts in
  `clamps[13]` each one whose grid it bounded. 240 is a multiple of 16, so the first frame
  after the warm-up is a sample frame.
- Fences: the direct dispatch keeps the fence before it, which orders the producer's write of
  B before the indirect read. It also keeps the encoder ordering (`order_indirect`) and its
  arena allocation. On a concurrent encoder, the fence after the translation also ordered the
  read of B before any later write to B in the same interval. That fence moves behind the direct
  dispatch, unless a fence or the end of the encoder already follows. Serial encoders have no
  fences.
- `shadow` encodes exactly what off encodes. It keeps the same gate as `1` (W12-221) and tags
  exactly the translations `1` tags (W12-221b: none on an open unsampled frame, where `1` runs
  none), so the gate sees the same bounded records. A dispatch `1` routes direct is routed
  `Shadow`: translated untagged, through the same `confirm` and `handoff` checks, and counted
  saved only when the handoff's check passes. So it counts what `1` would. It counts, in the `Metal lever` line every
  10 s: `direct_indirect_dispatches`, `_eligible`, `_sampled`,
  `_skipped_{count,multi,sig,xform,hazard,wide_x,drop}`, `_wide_x_seen` (the tagged records a
  direct dispatch would have run differently), and `_dispatches_saved` and `_barriers_saved`
  (what `1` leaves out under the same gate; on an encoder fencing every dispatch the fence after
  the translation is always saved). With the switch off or unset the encoder builds no routes.
- Both `1` and `shadow` split `_skipped_hazard` into `_skipped_hazard_{ordered,batch_head,hoisted}`
  (the first of: a CCS-hazard-ordered encoder, a batch head, a translation hoisted or batched
  away from the dispatch). They count each gate event of dropped work by where it was noted in
  `direct_indirect_drop_{telemetry,recording,replay,encode,refused,guest,gpu}`. One dropped
  command may be noted at two sites. A draw the encoder drops is reported to telemetry and also
  fails the encode. A failed `ExecuteIndirect` argument or count lookup is noted once, by
  `list.rs` (W12-221b; it was noted twice as `recording`).

Gate `=1` on a `shadow` run that shows `direct_indirect_wide_x_seen=0` across the scenes
measured.

## Model

`scripts/formal/direct_indirect_compute/check.py` (Z3 plus exhaustive encoder plans) proves
`IDENTITY`, `PRODUCT_LEMMA`, `TAG_EXACT`, `TAG_PARITY`, `FAIL_CLOSED`, `EXACT`,
`METAL_VALID`, `ORDER` (RAW and WAR on B, and the consumer's own order), `PARITY`
(`shadow` matches off), `SAVED` (the barrier count matches the fences left out, every
dispatch fenced too), `REVERT` (steps put back before the handoff order as off does),
`GATE`, `FRAME_GAP` (plans at frame 10, a drop, the next plan at 501), `SATURATE`
(`u64::MAX`), `RECHECK` (plan, confirm and handoff epochs equal), `REPLAY` (each submission
of a list recorded with a drop renews the window), `FIRST_SAMPLE` and `PROFILE_LIVE` (the
frame profile leaves a dispatch direct), `STEADY` (drops at most 239 frames apart keep the gate shut until 240
frames past the last), `RESET` (a reset list that records clean stops renewing), `SHADOW_GATE`
(`shadow`'s saved count is exactly what `1` routes direct, for every event history), `SITES`
(the site counters add up to the events the gate saw), `HAZARD_CAUSE` (one cause per hazard
skip), `SHADOW_HANDOFF` (an event before the confirm or between the confirm and the handoff
counts the same under `shadow` as under `1`), `SHADOW_TAGS` (`shadow` tags what `1` tags) and
`NOTE_DROP_SRC` (the source of `note_drop_with` notes under `shadow` and `1`, pinned by a live
Rust test). It kills all 41 mutants.

## W12-221: `=1` saved 295 dispatches where `shadow` predicted 80,597

Wave 12.6d on an M3 Max, `=1`, three lever lines:

```
frame=6495: dispatches=53396  eligible=16582 direct=295(+295) skipped_hazard=36702  skipped_drop=16287(+16287) wide_x_seen=0
frame=6618: dispatches=182607 eligible=54114 direct=295(+0)   skipped_hazard=128135 skipped_drop=53819(+37532) wide_x_seen=0
frame=6731: dispatches=304744 eligible=89135 direct=295(+0)   skipped_hazard=215025 skipped_drop=88840(+35021) wide_x_seen=0
```

The skip reasons were checked against the code:

- In each line `eligible == direct + skipped_drop` (16,582 = 295 + 16,287), with no
  sampled and no `wide_x`. The gate was open on no sample frame. 295 is under one frame's
  eligible dispatches (about 305: 37,532 over 123 frames). So the gate opened for one frame,
  then every later plan found a drop window. The latch is not stuck. `ListDrops` is a field of
  `draw::State`, and `State::reset` replaces the state with `State::default()` inside
  `list::recording`, so a reset list starts clean. `ListDrops::since` compares the recording
  thread's own count around one recording call. `cur_frame` only grows. The window is renewed
  only by new events. The gate does what it specifies: any dropped work anywhere (about 30
  sites, `DropSite`), and every submission of a list recorded with a drop, shuts it for 240
  frames (20 s at about 12 fps). The three lines span 236 frames after frame 6495. They fit
  one drop noted right after the open frame as well as a steady stream of drops, and they do not
  name the site. A run longer than 240 frames, with the site counters below, tells the two
  apart.
- `shadow` reported 80,597 saved because W12-210d's shadow ignored the gate. It counted every
  eligible dispatch as saved and noted no events. That is how the gap stayed hidden until a
  live `=1` run.
- `skipped_hazard` (70.5% of all dispatches) is `eligible`'s `!plain || batch_head ||
  hazard_ordered`. Encoders that `VICTORY_METAL_PARTICLE_CONCURRENT` orders by CCS hazards
  (`ConcurrentCs::Hazards`) also hoist their interval translations
  (`ConcurrentCs::hoists`). Their dispatches therefore fail on two facts. First, the
  hazard planner's access sets list no read of the argument bytes. Second, the translation is
  not at the dispatch. A sound narrowing would have to add the argument read of B to the
  dispatch's hazard access set (`metal_ccs_hazards::HazardWave`) and keep its translation at the
  dispatch. That is a change to the hazard planner, outside this lever, so it is not made here.
  The new counters split the 215,025 among the three facts.

What changed:

- `shadow` keeps `1`'s gate (`note_drop`, `note_bounded`, `ListDrops::replay` and refused
  passes note it under both modes). It still encodes as off (`PARITY`). Its `_dispatches_saved`
  and `_skipped_drop` are now `1`'s numbers, so a safe `shadow` run shows whether `=1` would
  dispatch anything.
- `direct_indirect_drop_<site>` names each gate event's site, and
  `_skipped_hazard_<cause>` names the hazard fact. The next `shadow` run names the drop source.
  The gate's policy is not relaxed: no drop site is provably unable to leave argument bytes
  unwritten.
