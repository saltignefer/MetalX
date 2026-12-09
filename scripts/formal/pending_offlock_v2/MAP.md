# W12-260 `VICTORY_METAL_PENDING_OFFLOCK_V2` Formal Verification Map

| Proof / Check | Code Coupled | Property Verified |
|---|---|---|
| `T1_OfflockRaceSoundness` | `metal_pending_offlock_v2::validate_offlock_pre`, `metal::pending_before_lock`, `metal::boundary_slots` | No race (`requeued`, key change, dead record, VA remap, texture gen change) can pass `Valid`; `remap_seq`/`tex_gen` captured before staging; real `is_requeued` passed; `Mode::Shadow` stays off `pending_before_lock` |
| `T2_NoopAliasEpochSoundness` | `metal_pending_offlock_v2::should_bump_alias_epoch`, `metal::refresh_texture_aliases_locked` | `Mode::On` elides `heap_epoch` bump iff `invalidated == 0 && rewritten == 0`; bumps strictly before first `refresh_record_cell`; `Mode::Off` bumps before `encoded.invalidate` |
| `T3_PerTexGenIsolationAndBulk` | `PerTextureGen::{snapshot,holds,bump,bulk_invalidate}`, `metal_retire::texture_changed`, `ChangedTextureAddresses::insert` | Exact key isolation, two-phase odd→clear→even `bulk_gen` under the `bulk_writer` mutex, shard-cap overflow bulk invalidation, double `SeqCst` read in `snapshot` & `holds`, `is_enabled_or_shadow()` gating |
| `T4_ViewGuardV2Soundness` | `metal::try_predict_view_same`, `ViewGuard::holds_detailed_v2` | `BufferPool` stays unconditionally excluded (`PoolExcluded`); direct buffers check `buffer_bytes`, `range_memory`, and `SeqCst`-fenced `mapping_version`; textures check exact `resource_gen` and `alias_exact` |
| `T5_DeferFormatUpgradeAndUploadOrder` | `metal::pending_before_lock`, `metal_texture::upgrade_texture_format_views`, `format_view::late_copy`, `pure_slots::pending_v2_slot` | Off-lock pre-pass threads `defer_format_upgrade = true` so `LateCopy::Now` never fires during boundary pre-pass; `uploads.finish()` precedes `lock_heaps_at_boundary()`; `v2.tally.looked(kind)` precedes `v2.refused.get(&key)` |
| `T6_OfflockStageCompletenessAndRecreateSkip` | `metal_pending_offlock_v2::texture_needs_offlock_stage`, `metal_texture::view_needs_format_recreate` | Skips `ViewPlan::Recreate` so PFV upgrades fall through to locked `LateCopy::Defer`; otherwise covers uncached, dirty, `has_regrow_src`, and `requested_first_mip < alloc_first_mip` |

Run:
```bash
PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -B scripts/formal/pending_offlock_v2/check.py --run-mutants /work/tmp/w12-260-mutants
```
