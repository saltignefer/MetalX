# W12-157: the `4e7bba07` and `4e65e428` compute encoders

Input: base `a28a747b` and the W12-153 notes (`docs/w12-153-mystery5-encoders.md` on
`t3/veha12-…` W12-153). Static analysis on the devbox. It has no Metal device, so this
file has no measured GPU numbers.

## `4e7bba07` (`GpuParticleUpdate`, 3.90 ms/f)

- The planner orders this encoder by hazards by default: `PARTICLE_CONCURRENT` unset is
  `On(Cull)`, and `ConcurrentCs::hoists` forces interval hoisting with the exact guard
  (`mark_interval_early` with `exact`).
- Translation batching does not reach it. `compute_xlate_batch_rule` returns `None` for a
  concurrent encoder, so `INDIRECT_XLATE_BATCH`, `RT_XLATE_BATCH` and the `classes` rule
  (`SKIP_EMPTY_INDIRECT`) leave it alone. Its only translation lever is the interval site.
- The site rule loses most of the hoisting. A title barrier interval gets one site at its
  start. The first translation the guard keeps in place closes that site
  (`site_closed = site_open`). From then on, every later indirect dispatch of the interval
  pays `Barrier, Translate, Barrier`, even when the guard would clear it. The guard also
  stays unknown after the first dispatch it cannot list (`hoist.earlier_unknown()`), which
  keeps the rest of the interval in place. Each kept translation means:
  - two `memoryBarrierWithScope:` calls, which also clear the hazard wave, so the
    dispatches on either side lose their overlap;
  - one translator dispatch;
  - rebinding the heap and argument slots the translator overwrote.
- On a heavy frame the encoder runs about 270 indirect dispatches, 68% of them empty.
- Empty dispatches cannot be skipped on the CPU. The particle shaders write their grids on
  the GPU earlier in the same encoder. GPU-side skipping needs an indirect command buffer,
  and the split bridge refuses it (SB_SEL 143, `metal_indirect_classes.rs`).
- Pipeline and binding rebinds are already deduplicated (`ComputePassState::pipeline_changed`
  and `binding_changed`). The only forced rebinds left come from the translator's own
  dispatches.

## `4e65e428` (`DownsampleFarDistanceTargetDepth` + `SortRayTiles` + 32 `Gather_Classified`, 3.26 ms/f)

- This is a SERIAL encoder (`SerialCs::WriteParts` while `COPY_BUFFER_IN_CS` merges it).
  Metal ignores `memoryBarrierWithScope:` on a serial encoder. Its ~93 hops come from
  serial dispatch order (a `Translate, Dispatch` pair per class), not from barriers that
  MetalVI inserts.
- Guest barriers: `list.rs` records every guest UAV barrier, write transition, enhanced
  barrier group and console sync as `MetalOp::UavBarrier`. MetalVI adds none of its own
  between title dispatches on a serial encoder.
- A missing guest `UavBarrier` does not prove independence in this title. Ordering every
  encoder by the title's barriers alone (`CONCURRENT_CS_ONLY=all`) had the exposure chain
  read its reduction before it was written, and the picture went white (12-02, module docs
  of `metal_indirect_classes.rs`). Under the lossless policy no lever can trust a missing
  guest barrier.
- The 32 classes write one texture. R1 orders any two writes of one texture. Which tiles a
  class writes is GPU data (`SortRayTiles`' lists), so the CPU cannot prove the classes
  disjoint. Running the classes concurrently needs a GPU-side proof, which is out of scope.
- `SKIP_EMPTY_INDIRECT=1` already batches the class translations of this serial encoder.

## Chosen lever: `VICTORY_METAL_XLATE_ROLLING_SITES` (`1`, `shadow`; off by default)

- A translation the guard keeps in place opens a site of its own (`DispatchGrid::IndirectSite`).
  That translation stays right before its dispatch, fenced as before.
- The guard then starts over from that dispatch. A later translation joins the new site
  when no dispatch from the site onward writes, or may write, its argument or count bytes.
- The barrier before the site orders every earlier dispatch before the site's
  translations.
- Title dispatches, their order and their hazard barriers do not change. Only
  translations move, and none crosses a title barrier or a dispatch that may write what it
  reads.
- A site that no translation joins falls back to a plain `Indirect`, so plans without a
  joiner are byte-identical to the base.
- `shadow` keeps the live plan. With the frame profile on, it adds
  `xlate_rolling_saved_sites` and `xlate_rolling_saved_barriers`: how many fewer
  translation steps and fences `1`'s plan has than the live one (`rolling_savings`), so a
  translation the base already hoisted counts nothing. With `1`, `xlate_rolling_sites` and
  `xlate_rolling_joined` count what was done, never under `INDIRECT_INTERVAL=shadow`.
- Scope: hazard-ordered encoders (particle, cull, hop, extended, and
  `CONCURRENT_INDIRECT_CLASSES=1`) whose forced guard meets a store through another
  mapping of the arguments' section (`hoist_sees_aliases`): backed, ray-resolve, writes-only
  or hop head. A plain `INDIRECT_INTERVAL=1` encoder, whose guard compares Metal ranges
  only, opens no site.
- An encoder with a rolling site takes no translation batch rule, marker
  `INDIRECT_XLATE_BATCH=1` included, and a batch whose head is translated at a site is
  dropped (`translated_batches`): no `Indirect` member goes `Direct` behind a head with
  no `Translate` step.

### Proof

- `scripts/formal/xlate_rolling_sites.py` (Z3, `~/formal-venv/bin/python`) covers every
  encoder of 6 dispatches over 3 byte locations, with symbolic barriers, indirect flags,
  unknown writers, unlisted arguments, write sets and argument locations. It proves:
  - P1, fresh arguments: no dispatch between a translation and its own dispatch writes the
    arguments;
  - P2: no translation crosses a title barrier;
  - P3, no loss: every base site survives, and the base rule satisfies P1 and P2.
  - Section aliases (names mapping the same section bytes, any symmetric relation): with a
    safe guard P1 holds for the bytes too; P1a, a translation joining a rolling site never
    moves past a store through another mapping of its bytes; P5, on a guard that is not
    safe the switch moves no translation.
- Keeping the guard's start across a restart stays safe.
- 7 of 7 mutants are killed: the site's own dispatch skipped, joining at the interval
  start, unknown writers ignored, the guard ignored, a barrier keeping the site open,
  rolling on a name-only guard (P1a), the safe guard comparing names (P1).
- Rust tests:
  - `rolling_sites_keep_every_translation_after_its_writers` runs 4000 random encoders
    through the real `HoistGuard`, `IntervalSites` and `fill_compute_pass_plan`. It checks
    P1, P2 and P3, and that the concurrent plan never has more barriers than the base one.
  - `a_rolling_site_translates_in_place_and_takes_later_ones` and
    `xlate_rolling_sites_parse_and_place` cover the plan and the parser.
  - `rolling_sites_need_a_guard_that_sees_section_aliases`,
    `marker_xlate_batch_never_skips_translations_behind_a_rolling_site` and
    `rolling_savings_are_the_delta_against_the_base_plan` cover Astra Max's review of
    `577f50d2`.
  - Two code mutants are killed: no fence before the rolling site, and the rolling site
    never opened.

## Next (Mac)

1. Run once with `VICTORY_METAL_XLATE_ROLLING_SITES=shadow` and the frame profile, and
   read `xlate_rolling_saved_*`.
2. Run A/B with `=1` against unset, interleaved, and compare the `4e7bba07` encoder time
   (`[vm-gpuprof-enc]`). Check `[vm-ccs-hazards]` too: the hazard barriers should stay
   the same or drop as the waves widen.
