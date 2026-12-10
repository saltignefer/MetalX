//! Per-slot write machinery: resolve, record and encode one descriptor slot, the pending/view-same
//! fast paths, twin writes, and the off-lock ordinary pre-resolve.
use super::*;

pub(crate) fn provisional_levels() -> ProvisionalLevels {
    static MODE: OnceLock<ProvisionalLevels> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_METAL_PROVISIONAL_LEVELS").ok().as_deref().map(str::trim) {
            Some("shadow") => ProvisionalLevels::Shadow,
            _ => ProvisionalLevels::On,
        };
        if mode == ProvisionalLevels::Shadow {
            tracing::info!("Metal: provisional slots made again at every epoch move and compared (VICTORY_METAL_PROVISIONAL_LEVELS=shadow)");
        }
        mode
    })
}

pub(crate) fn pending_stamps() -> PendingStamps {
    static MODE: OnceLock<PendingStamps> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = pending_stamps_for(
            std::env::var("VICTORY_METAL_PENDING_STAMPS").ok().as_deref(),
            crate::console::current(),
            crate::rt::mode(),
        );
        if mode != PendingStamps::Off {
            tracing::info!(?mode, "Metal: stamps published after pending title slot writes (VICTORY_METAL_PENDING_STAMPS)");
        }
        if mode == PendingStamps::On {
            // Parked: request pending-stamps-2 (EXE submit-rest-7) psshadow found
            // 137 Range-scope stamps that would keep a slot whose buffer address
            // had changed (refresh 81, pure pass 56): a potential GPU fault.
            tracing::warn!(
                "Metal: VICTORY_METAL_PENDING_STAMPS=1 is parked and unsafe: its shadow found 137 Range-scope stamps holding a slot whose buffer address had changed (pending-stamps-2); use shadow, narrow, or leave it unset");
        }
        mode
    })
}

/// The entry title slot `slot` of `heap` holds now (`None` for twins). The
/// caller holds the heaps lock.
pub(super) fn trace_slot_init(heap: &MetalHeap, index: u32) -> super::metal_submit_trace::TraceSlotInit {
    use super::metal_submit_trace::{SlotKind, TraceSlotInit};
    let entry = entry_now(heap, index).unwrap_or(DescriptorEntry::NULL);
    let is_pool = heap.pool_marked.contains(index);
    let (title_va, bytes) = super::metal_submit_trace::slot_range_len(
        &heap.guest_slots,
        &heap.pool_ranges,
        is_pool,
        index,
    );
    let key = if is_pool {
        heap.pool_ranges.key(index)
    } else {
        heap.guest_slots.key(index)
    };
    let kind = if is_pool {
        SlotKind::PoolBuffer
    } else if entry.gpu_va == 0 && entry.texture_view_id != 0 {
        SlotKind::Texture
    } else if entry.gpu_va != 0 && entry.texture_view_id != 0 {
        SlotKind::TypedBuffer
    } else if entry.gpu_va != 0 {
        SlotKind::PlainBuffer
    } else {
        SlotKind::Null
    };
    TraceSlotInit {
        index,
        gpu_va: entry.gpu_va,
        metadata: entry.metadata,
        key,
        title_va,
        bytes,
        table_va: title_va,
        table_meta: bytes.min(u64::from(u32::MAX)) as u32,
        kind,
        format: 0,
        uav: false,
    }
}

impl SlotFacts {
    pub(super) fn read(view: &crate::descriptor::View) -> (Option<u64>, Self) {
        (sampled_alias_address(view), Self { buffer: super::metal_heap::view_buffer(view), table: table_entry(Some(view)) })
    }
}

/// Texture and sampler dependencies. Buffer scope comes from the bound window.
pub(super) fn resource_slot_scope(record: &SlotRecord) -> SlotScope {
    use crate::descriptor::View;
    let Some((view, address)) = record.resolve() else { return SlotScope::Global; };
    if let Some(address) = address {
        let bucket = super::metal_retire::texture_bucket(*address as usize);
        return SlotScope::Texture(bucket, super::metal_retire::texture_epoch(bucket));
    }
    match view {
        // The resource's address only: whether it is a buffer was read under the views lock.
        View::Shader(resource, _) | View::Unordered(resource, _, _) if record.facts().buffer.is_none() => {
                let bucket = super::metal_retire::texture_bucket(*resource);
                return SlotScope::Texture(bucket, super::metal_retire::texture_epoch(bucket));
            }
        View::Placed(_, resource, desc) if desc[1] != 1 => {
            if let Some(texture) = crate::resource::texture_at(super::metal_views::placed_address(desc), resource) {
                let bucket = super::metal_retire::texture_bucket(texture as usize);
                return SlotScope::Texture(bucket, super::metal_retire::texture_epoch(bucket));
            }
            return SlotScope::Global;
        }
        View::Sampler(_) | View::ConsoleSampler(_) => return SlotScope::Static,
        _ => {}
    }
    SlotScope::Global
}

/// Read-only scope kind for `hs_pend_inv_*` diagnostics when stamps are off:
/// avoids `texture_at(create=true)` and `PLACED_TEXTURES` locking.
pub(super) fn diagnostic_slot_scope(record: &SlotRecord) -> SlotScope {
    use crate::descriptor::View;
    let Some((view, address)) = record.resolve() else { return SlotScope::Global; };
    if address.is_some() {
        return SlotScope::Texture(0, 0);
    }
    match view {
        View::Shader(..) | View::Unordered(..) if record.facts().buffer.is_none() => {
            SlotScope::Texture(0, 0)
        }
        View::Placed(_, _, desc) if desc[1] != 1 && super::metal_views::placed_address(desc) != 0 => {
            SlotScope::Texture(0, 0)
        }
        View::Sampler(_) | View::ConsoleSampler(_) => SlotScope::Static,
        _ => SlotScope::Global,
    }
}

/// Class-0 (`hs_pend_invalidated`) breakdown by the stamp scope kind a pending
/// write would get (`resource_slot_scope`, buffer range, or pure-pass pool),
/// with the unchanged (`same`) sub-count.
pub(super) fn count_pending_inv_scope(
    scope: SlotScope,
    pure: bool,
    has_guest_range: bool,
    same: bool,
) {
    use super::metal_frame_profile::Counter as C;
    let pair = if pure || matches!(scope, SlotScope::Pool(..)) {
        Some((C::HsPendInvPool, C::HsPendInvPoolSame))
    } else {
        match scope {
            SlotScope::Texture(..) => Some((C::HsPendInvTex, C::HsPendInvTexSame)),
            SlotScope::Static => Some((C::HsPendInvStatic, C::HsPendInvStaticSame)),
            SlotScope::Range(..) => Some((C::HsPendInvRange, C::HsPendInvRangeSame)),
            SlotScope::Pool(..) => Some((C::HsPendInvPool, C::HsPendInvPoolSame)),
            SlotScope::Global if has_guest_range => Some((C::HsPendInvRange, C::HsPendInvRangeSame)),
            SlotScope::Global => None,
        }
    };
    if let Some((all, unchanged)) = pair {
        super::metal_frame_profile::count(all, 1);
        super::metal_frame_profile::count(unchanged, u64::from(same));
    }
}

fn same_binding_eligible(old: DescriptorEntry, resolved: &ResolvedSlot) -> Option<[u32; 2]> {
    if old != resolved.entry
        || old == DescriptorEntry::NULL
        || resolved.missing.is_some()
        || resolved.provisional.is_some()
        || resolved.denied
        || resolved.shown_nothing.is_some()
        || resolved.guest.miss.retries_next_submission(false, resolved.guest.range.is_some())
    {
        return None;
    }
    resolved.key
}

pub(super) fn classify_pending_fast_parts(
    heap: &MetalHeap,
    index: u32,
    old: DescriptorEntry,
    entry: DescriptorEntry,
    sampled_address: Option<u64>,
    guest_range: Option<(u64, u64)>,
) -> Option<super::metal_pending_fast::FastKind> {
    use super::metal_pending_fast::FastKind;
    if old != entry || old == DescriptorEntry::NULL {
        return None;
    }
    if entry.gpu_va != 0 && sampled_address.is_none() && !heap.provisional.contains(index) {
        let gpu_range = (entry.gpu_va, entry.gpu_va.saturating_add(1));
        match heap.pool_ranges.get(index) {
            None => (heap.guest_slots.bounds(index) == guest_range
                && heap.gpu_slots.bounds(index) == Some(gpu_range))
                .then_some(FastKind::GuestBuffer),
            Some(pr) => (super::metal_pure_slots::index() == super::metal_pure_slots::Index::Full
                && Some(pr) == guest_range
                && heap.pool_marked.contains(index)
                && heap.guest_slots.key(index).is_none()
                && heap.gpu_slots.key(index).is_none())
                .then_some(FastKind::PoolBuffer),
        }
    } else if entry.gpu_va == 0
        && entry.texture_view_id != 0
        && guest_range.is_none()
        && !heap.provisional.contains(index)
        && !heap.evicted_slots.contains(index)
        && heap.aliases.sampled_address(index) == sampled_address
        && heap.texture_keys.get(index).is_some()
    {
        Some(FastKind::Texture)
    } else {
        None
    }
}

fn classify_pending_fast(
    heap: &MetalHeap,
    index: u32,
    old: DescriptorEntry,
    resolved: &ResolvedSlot,
) -> Option<super::metal_pending_fast::FastKind> {
    let _key = same_binding_eligible(old, resolved)?;
    classify_pending_fast_parts(heap, index, old, resolved.entry, resolved.sampled_address, resolved.guest.range)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_pending_fast_parts(
    heap: &mut MetalHeap,
    index: u32,
    key: [u32; 2],
    entry: DescriptorEntry,
    sampled_address: Option<u64>,
    guest_range: Option<(u64, u64)>,
    guest_miss: super::metal_guest_fallback::GuestMiss,
    scope: SlotScope,
    table_vals: Option<(u64, u32)>,
    stats: &mut super::metal_pending_fast::BatchCounts,
) -> Option<SlotWrite> {
    let matched = if entry.gpu_va != 0 && sampled_address.is_none() && !heap.provisional.contains(index) {
        let gpu_range = (entry.gpu_va, entry.gpu_va.saturating_add(1));
        match heap.pool_ranges.get(index) {
            None => {
                if heap.guest_slots.bounds(index) == guest_range
                    && heap.gpu_slots.replace_key(index, gpu_range, key)
                {
                    if let Some(range) = guest_range {
                        let ok = heap.guest_slots.replace_key(index, range, key);
                        debug_assert!(ok);
                    }
                    true
                } else {
                    false
                }
            }
            Some(pr) => {
                super::metal_pure_slots::index() == super::metal_pure_slots::Index::Full
                    && Some(pr) == guest_range
                    && heap.pool_marked.contains(index)
                    && heap.guest_slots.key(index).is_none()
                    && heap.gpu_slots.key(index).is_none()
                    && heap.pool_ranges.replace_key(index, pr, key)
            }
        }
    } else if entry.gpu_va == 0
        && entry.texture_view_id != 0
        && guest_range.is_none()
        && !heap.provisional.contains(index)
        && !heap.evicted_slots.contains(index)
    {
        match sampled_address {
            Some(addr) => heap.aliases.sampled_address(index) == Some(addr)
                && heap.texture_keys.replace_key(index, key)
                && heap.aliases.replace_key(index, addr, key),
            None => heap.aliases.sampled_address(index).is_none()
                && heap.texture_keys.replace_key(index, key),
        }
    } else {
        false
    };
    if !matched {
        return None;
    }
    let _bookkeeping = super::metal_frame_profile::sub(super::metal_frame_profile::DeferredSub::Bookkeeping);
    heap.freshness.invalidate(index);
    if let (Some(tables), Some((address, stride))) = (&mut heap.tables, table_vals) {
        let wrote_as = tables.tables.set_if_changed(index, address, stride);
        let wrote_lod = tables.tables.set_min_lod_if_changed(index, view_min_lod(entry));
        if !wrote_as && !wrote_lod {
            stats.tables_skipped += 1;
        }
    }
    stats.safe += 1;
    Some(SlotWrite {
        entry,
        missing: None,
        guest_miss,
        scope,
        entry_written: false,
    })
}

fn try_apply_pending_fast(
    heap: &mut MetalHeap,
    index: u32,
    old: DescriptorEntry,
    resolved: &ResolvedSlot,
    table_vals: Option<(u64, u32)>,
    stats: &mut super::metal_pending_fast::BatchCounts,
) -> Option<SlotWrite> {
    let key = same_binding_eligible(old, resolved)?;
    apply_pending_fast_parts(
        heap,
        index,
        key,
        resolved.entry,
        resolved.sampled_address,
        resolved.guest.range,
        resolved.guest.miss,
        resolved.guest.scope.unwrap_or(SlotScope::Global),
        table_vals,
        stats,
    )
}

#[derive(Clone, Copy)]
enum PreGuard {
    Static,
    Buffer {
        resource_buf: Option<(usize, usize, u64)>,
    },
    Texture {
        resource_bucket: usize,
        resource_epoch: u64,
        alias: Option<(usize, u64)>,
        resource_key: usize,
        resource_gen: super::metal_pending_offlock_v2::TexGenStamp,
        alias_exact: Option<(usize, super::metal_pending_offlock_v2::TexGenStamp)>,
    },
    Uncacheable,
}

impl PreGuard {
    fn capture(record: &SlotRecord, env: &LiveGuardEnv) -> Self {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub};
        use super::metal_view_same::GuardEnv;
        use crate::descriptor::View;
        let view_and_address = match record.cached() {
            Some(resolved) => resolved,
            None => {
                let _record = frame_profile::sub(DeferredSub::Record);
                record.resolve()
            }
        };
        let Some((view, sampled_address)) = view_and_address else {
            return Self::Uncacheable;
        };
        let track_tex_gen = env.pending_offlock_v2 != super::metal_pending_offlock_v2::Mode::Off;
        match view {
            View::Sampler(_) | View::ConsoleSampler(_) => Self::Static,
            View::Shader(0, _) | View::Unordered(0, _, _) => Self::Static,
            View::Shader(r, _) | View::Unordered(r, _, _) => match env.buffer_bytes(*r) {
                Some((data, width)) => Self::Buffer { resource_buf: Some((*r, data, width)) },
                None => {
                    let resource_bucket = super::metal_retire::texture_bucket(*r);
                    let resource_epoch = super::metal_retire::texture_epoch(resource_bucket);
                    let resource_gen = if track_tex_gen {
                        super::metal_pending_offlock_v2::snapshot_texture_gen(*r)
                    } else {
                        super::metal_pending_offlock_v2::TexGenStamp::default()
                    };
                    let alias = sampled_address.map(|addr| {
                        let ab = super::metal_retire::texture_bucket(addr as usize);
                        (ab, super::metal_retire::texture_epoch(ab))
                    });
                    let alias_exact = if track_tex_gen {
                        sampled_address.map(|addr| {
                            (addr as usize, super::metal_pending_offlock_v2::snapshot_texture_gen(addr as usize))
                        })
                    } else {
                        None
                    };
                    Self::Texture {
                        resource_bucket,
                        resource_epoch,
                        alias,
                        resource_key: *r,
                        resource_gen,
                        alias_exact,
                    }
                }
            },
            View::Constant(_, _) => Self::Buffer { resource_buf: None },
            View::Placed(_, resource, desc) => {
                if desc[1] == 1 {
                    Self::Buffer { resource_buf: None }
                } else {
                    let address = super::metal_views::placed_address(desc);
                    match crate::resource::existing_placed_texture(address, resource) {
                        Some(t) => {
                            let resource_key = t as usize;
                            let resource_bucket = super::metal_retire::texture_bucket(resource_key);
                            let resource_epoch = super::metal_retire::texture_epoch(resource_bucket);
                            let resource_gen = if track_tex_gen {
                                super::metal_pending_offlock_v2::snapshot_texture_gen(resource_key)
                            } else {
                                super::metal_pending_offlock_v2::TexGenStamp::default()
                            };
                            let alias = sampled_address.map(|addr| {
                                let ab = super::metal_retire::texture_bucket(addr as usize);
                                (ab, super::metal_retire::texture_epoch(ab))
                            });
                            let alias_exact = if track_tex_gen {
                                sampled_address.map(|addr| {
                                    (addr as usize, super::metal_pending_offlock_v2::snapshot_texture_gen(addr as usize))
                                })
                            } else {
                                None
                            };
                            Self::Texture {
                                resource_bucket,
                                resource_epoch,
                                alias,
                                resource_key,
                                resource_gen,
                                alias_exact,
                            }
                        }
                        None => Self::Uncacheable,
                    }
                }
            }
        }
    }
}

fn try_predict_view_same(
    heap: &MetalHeap,
    index: u32,
    old: DescriptorEntry,
    record: &SlotRecord,
    env: &LiveGuardEnv,
    stamps_on: bool,
) -> Result<ViewSamePrediction, super::metal_view_same::MissReason> {
    use super::metal_frame_profile::{self as frame_profile, DeferredSub};
    use super::metal_view_same::{MissReason, SlotState, ViewGuard, ordinary_decision};
    let cached = heap.view_same.get(index);
    let state = || SlotState {
        provisional: heap.provisional.contains(index),
        evicted: heap.evicted_slots.contains(index),
        pool: heap.pool_ranges.get(index).is_some() || heap.pool_marked.contains(index),
    };
    let live = record.key.is_some_and(crate::descriptor::record_is_live);
    let key_matched = ordinary_decision([old.gpu_va, old.texture_view_id, old.metadata], record.key, live, cached, || {
        match record.cached() {
            Some(resolved) => resolved,
            None => {
                let _record = frame_profile::sub(DeferredSub::Record);
                record.resolve()
            }
        }
    }, state, env)?;
    // A hit has both.
    let (Some(key), Some(cached)) = (record.key, cached) else {
        return Err(MissReason::Uncached);
    };
    let guard_kind = effective_guard_kind(cached.guard, heap, index);
    let Some(kind) = classify_pending_fast_parts(heap, index, old, old, cached.sampled_address, cached.guest_range) else {
        return Err(MissReason::Classify);
    };
    let scope = if stamps_on {
        match (record.scope, cached.guard) {
            (Some(SlotScope::Global), ViewGuard::Buffer { check_at, check_len, memory, .. }) => {
                SlotScope::Range(check_at, check_len, memory)
            }
            (Some(s), _) => s,
            (None, _) => SlotScope::Global,
        }
    } else {
        SlotScope::Global
    };
    Ok(ViewSamePrediction {
        key,
        key_matched,
        entry: old,
        table_as: cached.table_as,
        sampled_address: cached.sampled_address,
        guest_range: cached.guest_range,
        kind,
        guard_kind,
        scope,
    })
}

/// `VICTORY_METAL_PENDING_EXACT_SKIP=1` (W12-27): a pending slot naming the
/// very record its cached view was made from, with that view's guard still
/// holding ([`pending_exact::check`]). Equivalent to a key-matched
/// [`try_predict_view_same`] hit followed by its apply: the classification
/// it skips tests the predicates [`apply_pending_fast_parts`] tests before
/// it changes anything, the cache key it skips updating is the same key,
/// and a key-matched hit inserts no encoded view. `None`: the existing path.
#[allow(clippy::too_many_arguments)]
fn try_pending_exact_skip(
    heap: &mut MetalHeap,
    index: u32,
    old: DescriptorEntry,
    record: &SlotRecord,
    env: &LiveGuardEnv,
    stamps_on: bool,
    stats: &mut super::metal_pending_fast::BatchCounts,
    view_same_stats: &mut super::metal_view_same::BatchCounts,
    exact: &mut pending_exact::BatchCounts,
) -> Option<SlotWrite> {
    use super::metal_view_same::ViewGuard;
    let key = record.key.filter(|&k| crate::descriptor::record_is_live(k));
    let state = pending_exact::SlotState {
        provisional: heap.provisional.contains(index),
        evicted: heap.evicted_slots.contains(index),
        pool: heap.pool_ranges.get(index).is_some() || heap.pool_marked.contains(index),
    };
    let cached = heap.view_same.get(index);
    let words = [old.gpu_va, old.texture_view_id, old.metadata];
    if let Err(miss) = pending_exact::check(old == DescriptorEntry::NULL, words, key, cached, state, env) {
        exact.miss(miss);
        return None;
    }
    // `check` passed: both are present.
    let (key, cached) = (key?, cached?);
    let (table_as, sampled_address, guest_range, guard) =
        (cached.table_as, cached.sampled_address, cached.guest_range, cached.guard);
    // As `try_predict_view_same`.
    let scope = if stamps_on {
        match (record.scope, guard) {
            (Some(SlotScope::Global), ViewGuard::Buffer { check_at, check_len, memory, .. }) => {
                SlotScope::Range(check_at, check_len, memory)
            }
            (Some(s), _) => s,
            (None, _) => SlotScope::Global,
        }
    } else {
        SlotScope::Global
    };
    let table_vals = heap.tables.is_some().then_some(table_as);
    let Some(write) = apply_pending_fast_parts(
        heap,
        index,
        key,
        old,
        sampled_address,
        guest_range,
        super::metal_guest_fallback::GuestMiss::default(),
        scope,
        table_vals,
        stats,
    ) else {
        exact.miss(pending_exact::Miss::Apply);
        return None;
    };
    exact.hit();
    view_same_stats.record_hit(effective_guard_kind(guard, heap, index), true);
    Some(write)
}

impl ResolvedSummary {
    fn from_slot(resolved: &ResolvedSlot) -> Self {
        Self {
            key: resolved.key,
            entry: resolved.entry,
            sampled_address: resolved.sampled_address,
            missing: resolved.missing,
            provisional: resolved.provisional,
            denied: resolved.denied,
            shown_nothing: resolved.shown_nothing,
            guest_range: resolved.guest.range,
            guest_miss: resolved.guest.miss,
            window_guard: resolved.guest.window_guard,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_view_same_slot(
    heap: &mut MetalHeap,
    index: u32,
    record: &SlotRecord,
    pre_guard: PreGuard,
    resolved: &ResolvedSummary,
    table_vals: Option<(u64, u32)>,
    env: &LiveGuardEnv,
    stats: &mut super::metal_view_same::BatchCounts,
) {
    use super::metal_view_same::{GuardEnv, SlotViewEntry, ViewGuard};
    let Some(key) = resolved.key else {
        heap.view_same.clear(index);
        return;
    };
    if resolved.entry == DescriptorEntry::NULL
        || resolved.missing.is_some()
        || resolved.provisional.is_some()
        || resolved.denied
        || resolved.shown_nothing.is_some()
        || resolved.guest_miss.contended
        || resolved.guest_miss.retries_next_submission(false, resolved.guest_range.is_some())
        || heap.provisional.contains(index)
        || heap.evicted_slots.contains(index)
    {
        heap.view_same.clear(index);
        return;
    };
    let Some((view, sampled_address)) = record.cached().flatten() else {
        heap.view_same.clear(index);
        return;
    };
    if *sampled_address != resolved.sampled_address {
        heap.view_same.clear(index);
        return;
    }
    let guard = match pre_guard {
        PreGuard::Static => Some(ViewGuard::Static),
        PreGuard::Texture {
            resource_bucket,
            resource_epoch,
            alias,
            resource_key,
            resource_gen,
            alias_exact,
        } => {
            let guard_ok = if env.pending_offlock_v2_on() {
                env.texture_gen_holds(resource_key, resource_gen)
                    && alias_exact.is_none_or(|(addr, stamp)| env.texture_gen_holds(addr, stamp))
            } else {
                (alias.is_none() || env.aliases_clean())
                    && env.texture_epoch(resource_bucket) == resource_epoch
                    && alias.is_none_or(|(b, e)| env.texture_epoch(b) == e)
            };
            (resolved.entry.gpu_va == 0
                && resolved.entry.texture_view_id != 0
                && resolved.guest_range.is_none()
                && guard_ok)
                .then_some(ViewGuard::Texture {
                    resource_bucket,
                    resource_epoch,
                    alias,
                    resource_key,
                    resource_gen,
                    alias_exact,
                })
        }
        PreGuard::Buffer { resource_buf } => {
            if resolved.entry.gpu_va != 0
                && resolved.sampled_address.is_none()
                && let Some((check_at, check_len, memory, in_pool)) = resolved.window_guard
                && resource_buf.is_none_or(|(r, data, width)| env.buffer_bytes(r) == Some((data, width)))
            {
                let is_pool = in_pool || heap.pool_ranges.get(index).is_some() || heap.pool_marked.contains(index);
                Some(ViewGuard::Buffer { check_at, check_len, memory, resource_buf, is_pool })
            } else {
                None
            }
        }
        PreGuard::Uncacheable => None,
    };
    let Some(guard) = guard else {
        heap.view_same.clear(index);
        return;
    };
    let table_as = table_vals.unwrap_or_else(|| table_entry(Some(view)));
    if heap.view_same.set(index, SlotViewEntry {
        key,
        view: view.clone(),
        entry: [resolved.entry.gpu_va, resolved.entry.texture_view_id, resolved.entry.metadata],
        table_as,
        sampled_address: resolved.sampled_address,
        guest_range: resolved.guest_range,
        guard,
    }) {
        stats.pages_alloc += 1;
    }
}

/// `VICTORY_METAL_SAME_ENTRY_SHORTCUT` for one slot write.
enum SameEntry {
    /// The full path (off, or not eligible).
    Full,
    /// Eligible under `shadow`: the full path runs, then its state is
    /// compared with this prediction's input.
    Shadow(Box<(super::metal_pending_fast::SlotSnapshot, super::metal_same_entry::Plan)>),
    /// Eligible under `1`: the keys were replaced in place.
    Taken,
}

fn same_entry_tables(heap: &mut MetalHeap) -> super::metal_same_entry::SideTables<'_, super::metal_texture::ProvisionalToken> {
    super::metal_same_entry::SideTables {
        guest_slots: &mut heap.guest_slots,
        gpu_slots: &mut heap.gpu_slots,
        pool_ranges: &heap.pool_ranges,
        provisional: &heap.provisional,
        provisional_tokens: &heap.provisional_tokens,
        evicted_slots: &heap.evicted_slots,
        texture_retries: &heap.texture_retries,
        aliases: &mut heap.aliases,
        texture_keys: &mut heap.texture_keys,
    }
}

impl MetalBackend {
    fn same_entry_shortcut(&self, heap: &mut MetalHeap, index: u32, facts: &SameEntryFacts) -> SameEntry {
        use super::metal_same_entry::{self as same_entry, Mode};
        let mode = same_entry::mode();
        if mode == Mode::Off {
            return SameEntry::Full;
        }
        let words = |e: DescriptorEntry| [e.gpu_va, e.texture_view_id, e.metadata];
        // SAFETY: `index` is a title slot in the shared allocation; CPU writes hold the heaps lock.
        let old = unsafe { heap.entries.add(index as usize).read() };
        let write = same_entry::Write {
            key: facts.key,
            old: words(old),
            entry: words(facts.entry),
            sampled_address: facts.sampled_address,
            guest_range: facts.guest_range,
            missing: facts.missing,
            provisional: facts.provisional,
            denied: facts.denied,
        };
        let plan = match same_entry::check(&same_entry_tables(heap), index, &write) {
            Ok(plan) => plan,
            Err(skip) => {
                same_entry::note_skip(skip);
                return SameEntry::Full;
            }
        };
        match mode {
            Mode::On => {
                same_entry::apply(&mut same_entry_tables(heap), index, &plan);
                same_entry::note_hit();
                SameEntry::Taken
            }
            _ => SameEntry::Shadow(Box::new((snapshot_slot(heap, index), plan))),
        }
    }
}

/// `shadow`: the state the full path left against the prediction.
fn shadow_same_entry(
    heap: &MetalHeap,
    index: u32,
    entry: DescriptorEntry,
    before: &super::metal_pending_fast::SlotSnapshot,
    plan: &super::metal_same_entry::Plan,
) {
    let min_lod_word = heap.tables.as_ref().map(|t| t.tables.expected(index, 0, 0, view_min_lod(entry)).2);
    let expected = super::metal_same_entry::predict(before, plan, min_lod_word);
    super::metal_same_entry::note_shadow(index, &expected, &snapshot_slot(heap, index));
}

pub(super) fn snapshot_slot(heap: &MetalHeap, index: u32) -> super::metal_pending_fast::SlotSnapshot {
    // SAFETY: `index` is a title slot in the shared allocation; CPU writes hold the heaps lock.
    let entry = unsafe { heap.entries.add(index as usize).read() };
    let (table_address, table_stride, table_min_lod_word) = heap.tables
        .as_ref()
        .map_or((0, 0, 0), |t| t.tables.snapshot(index));
    super::metal_pending_fast::SlotSnapshot {
        entry: [entry.gpu_va, entry.texture_view_id, entry.metadata],
        table_address,
        table_stride,
        table_min_lod_word,
        guest_range: heap.guest_slots.bounds(index),
        guest_key: heap.guest_slots.key(index),
        pool_range: heap.pool_ranges.get(index),
        pool_key: heap.pool_ranges.key(index),
        pool_marked: heap.pool_marked.contains(index),
        gpu_range: heap.gpu_slots.bounds(index),
        gpu_key: heap.gpu_slots.key(index),
        provisional: heap.provisional.get(index),
        has_provisional_token: heap.provisional_tokens.contains_key(&index),
        evicted: heap.evicted_slots.get(index),
        texture_retry: heap.texture_retries.get(index),
        alias: heap.aliases.entry(index),
        texture_key: heap.texture_keys.get(index),
        has_depth_view: heap.depth_views.contains_key(&index),
        has_writeback_view: heap.writeback_views.contains_key(&index),
    }
}

fn sampled_alias_address(view: &crate::descriptor::View) -> Option<u64> {
    use crate::descriptor::View;
    match view {
        View::Placed(false, _, desc) if desc[1] != 1 => Some(super::metal_views::placed_address(desc)),
        View::Shader(resource, _) if *resource != 0 => {
            let resource = *resource as crate::object::This;
            let (address, _) = crate::resource::texture_memory(resource)?;
            (!address.is_null()).then_some(address as u64)
        }
        _ => None,
    }
}

impl MetalBackend {
    /// A slot written with `entry`, a null texture for a view none of whose
    /// levels is filled, over `old` (`Metal picture` line).
    fn count_null_view(&self, kind: super::metal_picture::Count, old: DescriptorEntry, entry: DescriptorEntry) {
        let empty = old == DescriptorEntry::NULL;
        let null = !empty && (old == entry || self.is_null_texture(old));
        super::metal_picture::count_null_view(kind, super::metal_picture::null_over(empty, null));
    }

    /// Report the entry now in the twin slot, including a previous entry
    /// kept because its mapping lock was busy.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_twin(&self, heap: &mut MetalHeap, encoded: &mut HeapViews, slot: u32,
        key: Option<[u32; 2]>, view: Option<crate::descriptor::View>, uploads: &mut super::metal_texture::TextureUploads<'_>,
        keep_contended: bool) -> TwinWrite {
        heap.freshness.invalidate(slot);
        heap.twins.wrote(slot, None);
        let sampled_address = view.as_ref().and_then(sampled_alias_address);
        let mut guest = SlotGuest::default();
        super::metal_texture::take_shown_nothing();
        let encoded_entry = view.as_ref().map(|view| self.encode_slot_indexed(view, uploads, &mut guest, Some(encoded), true));
        let shown_nothing = super::metal_texture::take_shown_nothing().filter(|_| matches!(encoded_entry, Some(Ok(_))));
        let missing = matches!(encoded_entry, Some(Err(_)));
        if keep_contended && guest.miss.contended && missing && key.is_some() && heap.guest_slots.key(slot) == key {
            // SAFETY: the twin's slot lies in the allocation; the heaps lock serializes CPU writes.
            let entry = unsafe { heap.entries.add(slot as usize).read() };
            return TwinWrite { entry, kept: true, missing, guest_miss: guest.miss, entry_written: false };
        }
        let entry = encoded_entry.and_then(Result::ok).unwrap_or(DescriptorEntry::NULL);
        heap.aliases.record(slot, key, sampled_address);
        let SlotGuest { range: guest, miss, .. } = guest;
        heap.guest_slots.update(slot, guest.zip(key));
        heap.gpu_slots.update(slot, key.filter(|_| entry.gpu_va != 0).map(|key| ((entry.gpu_va, entry.gpu_va.saturating_add(1)), key)));
        // A hole waits in guest_slots for the remap that fills it.
        if let Some(key) = key.filter(|_| miss.retries_next_submission(entry == DescriptorEntry::NULL, guest.is_some())) {
            heap.evicted_slots.retry(slot, key, miss.denied);
        } else {
            heap.evicted_slots.remove(&slot);
        }
        // SAFETY: the twin's slot lies in the allocation; CPU writes
        // are serialized by the heaps lock.
        heap.facts.mark(slot);
        let entry_written = unsafe {
            let dst = heap.entries.add(slot as usize);
            let old = dst.read();
            if let Some(kind) = shown_nothing {
                self.count_null_view(kind, old, entry);
            }
            encoded.texture_cells.replace((heap.title, slot), texture_id(old), texture_id(entry));
            heap.texture_keys.record(slot, key, texture_id(entry).is_some());
            let changed = old != entry;
            if changed { write_live_entry(dst, entry); }
            changed
        };
        TwinWrite { entry, kept: false, missing, guest_miss: miss, entry_written }
    }

    pub(crate) fn classify_half_twin(&self, heap: usize, count: u32, index: u32, handle: u64,
        deferred: &mut Vec<super::metal_submit_plan::DeferredSlot>) -> u32 {
        use super::metal_frame_profile::{self as frame_profile, Counter};
        let title = crate::descriptor::heap(heap as crate::object::This);
        let Some(key) = crate::descriptor::record_key(handle) else { return 0; };
        let cache = title.metal_slots.get();
        let at = if let Some(at) = cache.and_then(|cache| cache.twin_choice(index, key)) {
            at
        } else {
            let Some(view) = crate::descriptor::view_at(key[0], key[1]) else { return 0; };
            let half = super::metal_views::half_view(&view).is_some();
            // The title slot's key changes with every record the title
            // writes there; its twin slot does not (`TwinSnapshot`), so the
            // published twin answers without the heaps lock. The lock only
            // for a slot's first twin and slots outside the published pages.
            let unlocked = cache.and_then(|cache| {
                super::metal_views::twin_without_lock(&cache.given_twins, cache.count, index, half)
            });
            if let Some(at) = unlocked {
                frame_profile::count(Counter::SnapshotHits, 1);
                at
            } else {
                frame_profile::count(Counter::SnapshotFallback, 1);
                let Some(at) = self.classify_twin_locked(heap, count, index, key, half) else { return 0; };
                at
            }
        };
        if at == 0 { return 0; }
        deferred.push(super::metal_submit_plan::DeferredSlot { heap, index, handle, twin: Some(at) });
        super::metal_views::HalfTwins::bias(index, at)
    }

    /// [`Self::classify_half_twin`] under the heaps lock: the twin slot of
    /// title slot `index` (0: none), remembered for record `key`; `None`
    /// where there is no Metal heap or the slot is past it.
    fn classify_twin_locked(&self, heap: usize, count: u32, index: u32, key: [u32; 2], half: bool) -> Option<u32> {
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::HalfTwin);
        let h = self.heap_entry(&mut state.heaps, heap, count)?;
        if index >= h.count { return None; }
        let at = if half { h.twins.slot(index).unwrap_or(0) } else { 0 };
        h.freshness.remember_twin(index, key, at);
        Some(at)
    }

    /// What a shader that moves halves through the view at `handle` (slot
    /// `index` of title heap `heap`, `count` slots) adds to the slot
    /// (`victory_shader::emit::USER_HALF_TWIN`): the distance to the slot
    /// past the title's where the view's unsigned twin
    /// ([`super::metal_views::half_view`]) is written now, a texture buffer
    /// of the same memory in the unsigned format. 0 where the title's own
    /// view serves (an unsigned one already, or no twin slot left).
    pub(crate) fn half_twin(&self, heap: usize, count: u32, index: u32, handle: u64) -> u32 {
        let Some(view) = crate::descriptor::view(handle) else {
            return 0;
        };
        let Some(twin) = super::metal_views::half_view(&view) else {
            if let Some(format) = super::metal_views::half_inexact(&view) {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        format,
                        "Metal: a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                    );
                });
            }
            return 0;
        };
        let mut state = heaps_lock::lock(&self.heaps, HeapsSite::HalfTwin);
        let MetalHeaps { heaps, encoded } = &mut *state;
        let Some(h) = self.heap_entry(heaps, heap, count) else {
            return 0;
        };
        if index >= h.count {
            return 0;
        }
        let Some(at) = h.twins.slot(index) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(heap = format_args!("{heap:#x}"), "Metal: no twin slot left for a view moved as halves: it reads the title's view"));
            return 0;
        };
        // Titles bind the same views every frame: a twin slot that holds
        // this record's twin is left as it is, without the upload lock.
        let key = crate::descriptor::record_key(handle);
        if let Some(key) = key
            && h.twins.holds(at, key)
            && crate::descriptor::record_is_live(key)
        {
            return super::metal_views::HalfTwins::bias(index, at);
        }
        let mut uploads = self.texture_upload_batch();
        let entry = self.write_twin(h, encoded, at, key, Some(twin), &mut uploads, false).entry;
        uploads.finish();
        // Buffer descriptors are resolved again because guest mappings can change.
        let kept = entry != DescriptorEntry::NULL && entry.gpu_va == 0;
        h.twins.wrote(at, key.filter(|_| kept));
        super::metal_views::HalfTwins::bias(index, at)
    }

    pub(super) fn write_slot(
        &self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        record: &SlotRecord,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
    ) -> SlotWrite {
        if let Some(tables) = &mut heap.tables {
            let _record = super::metal_frame_profile::sub(super::metal_frame_profile::DeferredSub::Record);
            let (address, stride) = table_entry(record.resolve().map(|(view, _)| view));
            tables.tables.set(index, address, stride);
        }
        self.write_record_reporting(heap, encoded, index, record, uploads, true)
    }

    /// Fast path for `hs_pending` (`On` by default; `VICTORY_METAL_PENDING_FAST=shadow`
    /// runs shadow equivalence checks): resolves `record` at most once via its
    /// `OnceCell`, skips unchanged `ViewTables` words, and takes the O(1)
    /// `same_binding` in-place `replace_key` path when `old == entry` with
    /// matching side-table ownership.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_slot_pending_fast(
        &self,
        heap_ptr: usize,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        record: &SlotRecord,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
        mode: super::metal_pending_fast::PendingFast,
        env: &LiveGuardEnv,
        stamps_on: bool,
        stats: &mut super::metal_pending_fast::BatchCounts,
        view_same_stats: &mut super::metal_view_same::BatchCounts,
        exact: Option<&mut pending_exact::BatchCounts>,
        po2_stats: &mut super::metal_pending_offlock_v2::BatchCounts,
    ) -> SlotWrite {
        use super::metal_pending_fast::PendingFast;
        use super::metal_pending_offlock_v2::Mode as Po2Mode;
        use super::metal_view_same::{GuardKind, MissReason};

        // SAFETY: `index` is a title slot in the shared allocation; CPU writes hold the heaps lock.
        let old = unsafe { heap.entries.add(index as usize).read() };
        if mode == PendingFast::On
            && let Some(exact) = exact
            && let Some(write) = try_pending_exact_skip(heap, index, old, record, env, stamps_on, stats, view_same_stats, exact)
        {
            self.adopt_gained_views(heap, index, write.entry);
            return write;
        }
        let mut po2_shadow_pred: Option<(GuardKind, DescriptorEntry)> = None;
        if mode == PendingFast::On {
            match self.take_view_same(heap, encoded, index, old, record, env, stamps_on, stats, view_same_stats, po2_stats) {
                Ok((write, _)) => return write,
                Err(reason) => {
                    if env.pending_offlock_v2 == Po2Mode::Shadow
                        && matches!(reason, MissReason::TexEpoch | MissReason::AliasesClean)
                    {
                        let shadow_env = LiveGuardEnv {
                            aliases_clean: env.aliases_clean,
                            pending_offlock_v2: Po2Mode::On,
                        };
                        if let Ok(hit) = try_predict_view_same(heap, index, old, record, &shadow_env, stamps_on) {
                            po2_shadow_pred = Some((hit.guard_kind, hit.entry));
                        }
                    }
                    view_same_stats.record_miss(reason);
                }
            }
        } else {
            view_same_stats.record_miss(MissReason::Classify);
        }
        self.write_slot_pending_fast_after(heap_ptr, heap, encoded, index, old, record, uploads, mode, env, stats,
            view_same_stats, po2_shadow_pred, po2_stats)
    }

    /// The view-same hit of [`Self::write_slot_pending_fast`]: the slot keeps
    /// its entry and its side tables move to `record`'s key
    /// (`apply_pending_fast_parts`), the cache key with them. `Ok` also
    /// names the hit's guard and whether the key was the cached one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_view_same(
        &self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        old: DescriptorEntry,
        record: &SlotRecord,
        env: &LiveGuardEnv,
        stamps_on: bool,
        stats: &mut super::metal_pending_fast::BatchCounts,
        view_same_stats: &mut super::metal_view_same::BatchCounts,
        po2_stats: &mut super::metal_pending_offlock_v2::BatchCounts,
    ) -> Result<(SlotWrite, ViewSamePrediction), super::metal_view_same::MissReason> {
        use super::metal_pending_fast::FastKind;
        use super::metal_pending_offlock_v2::Count as Po2Count;
        use super::metal_view_same::{GuardKind, MissReason};
        let hit = try_predict_view_same(heap, index, old, record, env, stamps_on)?;
        let table_vals = heap.tables.is_some().then_some(hit.table_as);
        let Some(write) = apply_pending_fast_parts(
            heap,
            index,
            hit.key,
            hit.entry,
            hit.sampled_address,
            hit.guest_range,
            super::metal_guest_fallback::GuestMiss::default(),
            hit.scope,
            table_vals,
            stats,
        ) else {
            return Err(MissReason::Classify);
        };
        if hit.kind == FastKind::Texture && !hit.key_matched && !encoded.records.contains_key(&hit.key) {
            encoded.insert(hit.key, EncodedView { entry: hit.entry, sampled_address: hit.sampled_address });
        }
        if env.pending_offlock_v2.is_active() && hit.guard_kind == GuardKind::Texture {
            po2_stats.add(Po2Count::TexGenHits, 1);
        }
        heap.view_same.take_hit(index, hit.key, hit.guard_kind, hit.key_matched, view_same_stats);
        self.adopt_gained_views(heap, index, write.entry);
        Ok((write, hit))
    }

    /// [`Self::write_slot_pending_fast`] after its view-same prediction
    /// missed: the full resolve, written as the pending path writes, and the
    /// slot's view recorded for the next prediction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_slot_pending_fast_after(
        &self,
        heap_ptr: usize,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        old: DescriptorEntry,
        record: &SlotRecord,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
        mode: super::metal_pending_fast::PendingFast,
        env: &LiveGuardEnv,
        stats: &mut super::metal_pending_fast::BatchCounts,
        view_same_stats: &mut super::metal_view_same::BatchCounts,
        po2_shadow_pred: Option<(super::metal_view_same::GuardKind, DescriptorEntry)>,
        po2_stats: &mut super::metal_pending_offlock_v2::BatchCounts,
    ) -> SlotWrite {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub};
        use super::metal_pending_offlock_v2::Count as Po2Count;
        use super::metal_view_same::GuardKind;
        let pre_guard = PreGuard::capture(record, env);
        let table_vals = heap.tables.is_some().then(|| {
            let view_and_address = match record.cached() {
                Some(resolved) => resolved,
                None => {
                    let _record = frame_profile::sub(DeferredSub::Record);
                    record.resolve()
                }
            };
            // What the view showed of its resource, read under the views lock.
            view_and_address.map_or((0, 0), |_| record.facts().table)
        });
        let has_tables = table_vals.is_some();
        let resolved = self.resolve_slot(encoded, record, uploads);
        let summary = ResolvedSummary::from_slot(&resolved);
        let write = self.finish_pending_fast_mode(heap, encoded, index, old, resolved, table_vals, has_tables, mode, stats);

        if let Some((kind, pred_entry)) = po2_shadow_pred {
            if write.entry != pred_entry {
                super::metal_pending_offlock_v2::shadow_mismatch(heap_ptr, index, "tex_gen_view_same", &pred_entry, &write.entry);
            } else if kind == GuardKind::Texture {
                po2_stats.add(Po2Count::TexGenHits, 1);
            }
        }

        record_view_same_slot(heap, index, record, pre_guard, &summary, table_vals, env, view_same_stats);
        write
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_pending_fast_mode(
        &self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        old: DescriptorEntry,
        resolved: ResolvedSlot,
        table_vals: Option<(u64, u32)>,
        has_tables: bool,
        mode: super::metal_pending_fast::PendingFast,
        stats: &mut super::metal_pending_fast::BatchCounts,
    ) -> SlotWrite {
        use super::metal_pending_fast::PendingFast;
        match mode {
            PendingFast::On => {
                if let Some(write) = try_apply_pending_fast(heap, index, old, &resolved, table_vals, stats) {
                    self.adopt_gained_views(heap, index, write.entry);
                    return write;
                }
                stats.fallback += 1;
                let mut wrote_as = false;
                if let (Some(tables), Some((address, stride))) = (&mut heap.tables, table_vals) {
                    wrote_as = tables.tables.set_if_changed(index, address, stride);
                }
                let (write, wrote_lod) = self.finish_write_record(heap, encoded, index, resolved, true, true);
                if has_tables && !wrote_as && !wrote_lod && !matches!(write.missing, Some(super::metal_heap::Missing::Contended)) {
                    stats.tables_skipped += 1;
                }
                write
            }
            PendingFast::Shadow => {
                let kind = classify_pending_fast(heap, index, old, &resolved);
                let expected_tables = match (&heap.tables, table_vals) {
                    (Some(tables), Some((address, stride))) => {
                        Some(tables.tables.expected(index, address, stride, view_min_lod(resolved.entry)))
                    }
                    _ => None,
                };
                if let Some(kind) = kind {
                    stats.safe += 1;
                    let before = snapshot_slot(heap, index);
                    if let Some(exp) = expected_tables
                        && (before.table_address, before.table_stride, before.table_min_lod_word) == exp
                    {
                        stats.tables_skipped += 1;
                    }
                    let key = resolved.key.expect("classified same_binding requires a key");
                    let (depth, writeback) = self.gained_views(heap, index, resolved.entry);
                    let expected = before
                        .predict_legacy_equivalent(kind, key, expected_tables)
                        .adopting(depth.is_some(), writeback.is_some());
                    if let (Some(tables), Some((address, stride))) = (&mut heap.tables, table_vals) {
                        tables.tables.set(index, address, stride);
                    }
                    let (write, _) = self.finish_write_record(heap, encoded, index, resolved, true, false);
                    let actual = snapshot_slot(heap, index);
                    if actual != expected {
                        stats.mismatch += 1;
                        super::metal_pending_fast::note_mismatch(index, kind, key, &expected, &actual);
                    }
                    write
                } else {
                    stats.fallback += 1;
                    let tables_unchanged = match (&heap.tables, expected_tables) {
                        (Some(tables), Some(exp)) => tables.tables.snapshot(index) == exp,
                        _ => false,
                    };
                    if let (Some(tables), Some((address, stride))) = (&mut heap.tables, table_vals) {
                        tables.tables.set(index, address, stride);
                    }
                    let (write, _) = self.finish_write_record(heap, encoded, index, resolved, true, false);
                    if tables_unchanged && !matches!(write.missing, Some(super::metal_heap::Missing::Contended)) {
                        stats.tables_skipped += 1;
                    }
                    write
                }
            }
        }
    }

    /// With `keep_contended`, a slot for the same record whose guest range
    /// could not be resolved because its mapping lock was busy keeps its previous
    /// entry instead of becoming null, and reports `Missing::Contended`:
    /// the caller retries it and keeps what that entry names alive.
    pub(super) fn write_record(
        &self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        key: Option<[u32; 2]>,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
        keep_contended: bool,
    ) -> Option<super::metal_heap::Missing> {
        self.write_record_reporting(heap, encoded, index, &SlotRecord::new(key), uploads, keep_contended).missing
    }

    /// As [`Self::write_record`], also saying whether a busy mapping lock
    /// refused a guest wrapper while resolving the slot (its entry, if any,
    /// is null).
    fn write_record_reporting(
        &self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        record: &SlotRecord,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
        keep_contended: bool,
    ) -> SlotWrite {
        let resolved = self.resolve_slot(encoded, record, uploads);
        self.finish_write_record(heap, encoded, index, resolved, keep_contended, false).0
    }

    fn resolve_slot(
        &self,
        encoded: &mut HeapViews,
        record: &SlotRecord,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
    ) -> ResolvedSlot {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub};
        let mut guest = SlotGuest { scope: record.scope, ..SlotGuest::default() };
        let key = record.key;
        super::metal_texture::take_transient_denial();
        super::metal_texture::take_shown_nothing();
        let mut provisional_token = None;
        let (entry, sampled_address, missing, provisional) = match key {
            Some(key) if crate::descriptor::record_is_live(key) => match encoded.records.get(&key) {
                Some(view) => (view.entry, view.sampled_address, None, None),
                None => {
                    let view_and_address = match record.cached() {
                        Some(resolved) => resolved,
                        None => {
                            let _record = frame_profile::sub(DeferredSub::Record);
                            record.resolve()
                        }
                    };
                    match view_and_address {
                        Some((view, address)) => {
                            let address = *address;
                            // Read before encoding: a bump during it makes the slot again.
                            let epoch = self.heap_epoch.load(Ordering::Acquire);
                            uploads.take_provisional();
                            uploads.take_provisional_token();
                            let encoding = frame_profile::sub(DeferredSub::Encode);
                            let encoded_entry = self.encode_slot_indexed(view, uploads, &mut guest, Some(&mut *encoded), true);
                            drop(encoding);
                            match encoded_entry {
                                Ok(entry) => {
                                    // Guest remaps can change which stable buffer a descriptor names.
                                    // A texture shown with fewer levels than its view
                                    // names is made again once they are in.
                                    let provisional = uploads.take_provisional();
                                    provisional_token = uploads.take_provisional_token().filter(|_| provisional);
                                    if entry.gpu_va == 0 && !provisional {
                                        encoded.insert(key, EncodedView { entry, sampled_address: address });
                                    }
                                    (entry, address, None, provisional.then_some(epoch))
                                }
                                Err(why) => (DescriptorEntry::NULL, address, Some(why), None),
                            }
                        }
                        None => (DescriptorEntry::NULL, None, None, None),
                    }
                }
            },
            _ => (DescriptorEntry::NULL, None, None, None),
        };
        let denied = super::metal_texture::take_transient_denial() && missing.is_some();
        let shown_nothing = super::metal_texture::take_shown_nothing().filter(|_| missing.is_none());
        ResolvedSlot {
            key,
            entry,
            sampled_address,
            missing,
            provisional,
            provisional_token,
            denied,
            shown_nothing,
            guest,
        }
    }

    pub(super) fn finish_write_record(
        &self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        resolved: ResolvedSlot,
        keep_contended: bool,
        skip_unchanged_min_lod: bool,
    ) -> (SlotWrite, bool) {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub};
        let ResolvedSlot {
            key,
            entry,
            sampled_address,
            missing,
            provisional,
            provisional_token,
            denied,
            shown_nothing,
            guest,
        } = resolved;
        let bookkeeping = frame_profile::sub(DeferredSub::Bookkeeping);
        // The slot's previous publication no longer describes it either way.
        heap.freshness.invalidate(index);
        let guest_miss = guest.miss;
        let scope = guest.scope.unwrap_or(SlotScope::Global);
        if keep_contended && guest_miss.contended && missing.is_some() && key.is_some() && heap.guest_slots.key(index) == key {
            // SAFETY: the slot is allocated and the heaps lock serializes CPU writes.
            let entry = unsafe { heap.entries.add(index as usize).read() };
            return (SlotWrite {
                entry,
                missing: Some(super::metal_heap::Missing::Contended),
                guest_miss, scope, entry_written: false,
            }, false);
        }
        let result = SlotWrite { entry, missing, guest_miss, scope, entry_written: false };
        let same_entry = self.same_entry_shortcut(heap, index, &SameEntryFacts {
            key, entry, sampled_address, guest_range: guest.range, missing: missing.is_some(),
            provisional: provisional.is_some(), denied,
        });
        if let SameEntry::Taken = same_entry {
            self.adopt_gained_views(heap, index, entry);
            let wrote_min_lod = finish_min_lod(heap, index, entry, skip_unchanged_min_lod);
            if let Some(kind) = shown_nothing {
                self.count_null_view(kind, entry, entry);
            }
            return (result, wrote_min_lod);
        }
        heap.provisional.update(index, key.zip(provisional));
        match provisional_token.filter(|_| key.is_some() && provisional.is_some()) {
            Some(token) => { heap.provisional_tokens.insert(index, token); }
            None if !heap.provisional_tokens.is_empty() => { heap.provisional_tokens.remove(&index); }
            None => {}
        }
        let SlotGuest { range: guest, miss, .. } = guest;
        heap.guest_slots.update(index, guest.zip(key));
        // The pure pass's range record no longer describes the slot (none kept: no work).
        heap.pool_ranges.set(index, None);
        heap.gpu_slots.update(index, key.filter(|_| entry.gpu_va != 0).map(|key| ((entry.gpu_va, entry.gpu_va.saturating_add(1)), key)));
        // A busy lock is retried even for a new slot, which has no entry to
        // keep; a hole waits in guest_slots for the remap that fills it.
        if let Some(key) = key.filter(|_| miss.retries_next_submission(missing.is_some(), guest.is_some())) {
            heap.evicted_slots.retry(index, key, miss.denied);
        } else if !heap.evicted_slots.is_empty() {
            heap.evicted_slots.remove(&index);
        }
        // Nothing else encodes a slot read by a computed index again until
        // the title rewrites it: retry its refused texture at a boundary.
        if let Some(key) = key.filter(|_| denied) {
            use super::metal_frame_profile::{Counter, count};
            use super::metal_texture_heap::Queued;
            match heap.texture_retries.queue(index, key, self.texture_retry_clock()) {
                Queued::New => count(Counter::TextureRetryQueued, 1),
                Queued::Full => count(Counter::TextureRetryDropped, 1),
                Queued::Again => {}
            }
        } else {
            heap.texture_retries.clear(index);
        }
        let wrote_min_lod = finish_min_lod(heap, index, entry, skip_unchanged_min_lod);
        heap.aliases.record(index, key, sampled_address);
        let _write;
        // VICTORY_METAL_BUFFER_PURE_FAST: neither entry a texture, so the
        // slot is in neither view map (`buffer_pure_fast::views_absent`).
        let views_absent;
        let (dst, old);
        heap.facts.mark(index);
        // SAFETY: this slot is in the shared allocation. All CPU writes
        // to it are serialized by the heaps lock.
        unsafe {
            dst = heap.entries.add(index as usize);
            old = dst.read();
            views_absent = buffer_pure_fast::views_absent(old, entry, buffer_pure_fast::on());
            if let Some(kind) = shown_nothing {
                self.count_null_view(kind, old, entry);
            }
            heap.texture_keys.rewrite(index, key, texture_id(old).is_some(), texture_id(entry).is_some());
            encoded.texture_cells.replace((heap.title, index), texture_id(old), texture_id(entry));
            drop(bookkeeping);
            _write = frame_profile::sub(DeferredSub::EntryWrite);
            if old == entry {
                drop(_write);
                if let SameEntry::Shadow(shadow) = same_entry {
                    let (before, plan) = &*shadow;
                    shadow_same_entry(heap, index, entry, before, plan);
                }
                self.adopt_gained_views(heap, index, entry);
                heap.refresh_slot_meta(index, entry);
                return (result, wrote_min_lod);
            }
        }
        let view_id = (entry.gpu_va == 0 && entry.texture_view_id != 0).then_some(entry.texture_view_id);
        let views = (!views_absent).then(|| (
            view_id.and_then(|id| self.depth_views.get_cloned(id)),
            view_id.and_then(|id| self.writeback_views.get_cloned(id)),
        ));
        let changes_views = views.as_ref().is_some_and(|(depth, writeback)| depth.is_some() || writeback.is_some()
            || heap.depth_views.contains_key(&index) || heap.writeback_views.contains_key(&index));
        // The view snapshot goes before the entry changes: a reader finds
        // none current until this heaps lock is released, never the old one.
        self.view_snapshots.rewrite(changes_views, || {
            // SAFETY: as above. A slot that held a view may be read by a
            // submission in flight (an alias refresh rewrites bound slots).
            unsafe {
                if old == DescriptorEntry::NULL {
                    dst.write(entry);
                } else {
                    write_live_entry(dst, entry);
                }
            }
        });
        let Some((depth_view, writeback_view)) = views else {
            heap.refresh_slot_meta(index, entry);
            return (SlotWrite { entry_written: true, ..result }, wrote_min_lod);
        };
        if let Some(view) = depth_view {
            super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, index, |v| v.insert(index, view));
        } else if heap.depth_views.contains_key(&index) {
            super::metal_render::part_cache::change_views(&heap.buffer, &mut heap.depth_views, index, |v| v.remove(&index));
        }
        if let Some(view) = writeback_view {
            Arc::make_mut(&mut heap.writeback_views).insert(index, view);
        } else if heap.writeback_views.contains_key(&index) {
            Arc::make_mut(&mut heap.writeback_views).remove(&index);
        }
        heap.refresh_slot_meta(index, entry);
        (SlotWrite { entry_written: true, ..result }, wrote_min_lod)
    }

    pub(super) fn encode_slot_indexed(
        &self,
        view: &crate::descriptor::View,
        uploads: &mut super::metal_texture::TextureUploads<'_>,
        guest: &mut SlotGuest,
        // The caller holds the descriptor heaps lock: their views, for
        // admitting a texture allocation under VRAM pressure.
        mut heap_views: Option<&mut HeapViews>,
        // Defer GPU-copy `PixelFormatView` recreations into `LATE_UPGRADES`
        // (true for both locked descriptor refreshes and off-lock boundary pre-passes).
        defer_format_upgrade: bool,
    ) -> Result<DescriptorEntry, super::metal_heap::Missing> {
        let kind = empty_kind(view);
        let entry = match view {
            crate::descriptor::View::Sampler(words) => self.sampler_entry(words).ok_or(super::metal_heap::Missing::NotYet),
            crate::descriptor::View::ConsoleSampler(console) => {
                // Metal supports anisotropy with nearest mip filtering.
                let d = crate::sampler::console(console, true);
                let words = [
                    d.Filter.0 as u32,
                    d.AddressU.0 as u32,
                    d.AddressV.0 as u32,
                    d.AddressW.0 as u32,
                    d.MipLODBias.to_bits(),
                    d.MaxAnisotropy,
                    d.ComparisonFunc.0 as u32,
                    d.BorderColor[0].to_bits(),
                    d.BorderColor[1].to_bits(),
                    d.BorderColor[2].to_bits(),
                    d.BorderColor[3].to_bits(),
                    d.MinLOD.to_bits(),
                    d.MaxLOD.to_bits(),
                ];
                self.sampler_entry(&words).ok_or(super::metal_heap::Missing::NotYet)
            }
            crate::descriptor::View::Shader(r, desc) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => self
                .texture_entry_with_heaps(*r as crate::object::This, desc.as_ref().map(|d| &d[..]), false, uploads, heap_views.take(), defer_format_upgrade)
                .ok_or(super::metal_heap::Missing::NotYet),
            crate::descriptor::View::Unordered(r, _, desc) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => self
                .texture_entry_with_heaps(*r as crate::object::This, desc.as_ref().map(|d| &d[..]), true, uploads, heap_views.take(), defer_format_upgrade)
                .ok_or(super::metal_heap::Missing::NotYet),
            crate::descriptor::View::Placed(unordered, resource, desc) if super::metal_views::placed_texture(desc) => {
                // a placed texture view: one resource per (address, description)
                let address = super::metal_views::placed_address(desc);
                match crate::resource::texture_at(address, resource) {
                    Some(t) => self.texture_entry_with_heaps(t, Some(&desc[..10]), *unordered, uploads, heap_views.take(), defer_format_upgrade)
                        .ok_or(super::metal_heap::Missing::NotYet),
                    None => {
                        EMPTY[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        super::metal_picture::count(super::metal_picture::Count::SlotNullPlacedUnknown, 1);
                        return Err(super::metal_heap::Missing::NotYet);
                    }
                }
            }
            view => {
                use super::metal_dual_name::{Site, at};
                let uav = matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..));
                let e = at(Site::Slot, uav, || super::metal_heap::entry(view, &mut |va, bytes| {
                    if uav {
                        super::metal_depth_uav_scope::note_gpu_write_range(va, Some(bytes));
                    }
                    self.descriptor_window(va, bytes, guest)
                        .map_or(0, |(buffer, offset)| buffer.gpu_address + offset)
                }));
                match e {
                    Err(super::metal_heap::Missing::Typed { va, bytes, format }) => {
                        if uav {
                            super::metal_depth_uav_scope::note_gpu_write_range(va, Some(bytes));
                        }
                        self.typed_entry(va, bytes, format, guest).ok_or(super::metal_heap::Missing::Typed { va, bytes, format })
                    }
                    e => e,
                }
            }
        };
        if let Err(why) = entry {
            EMPTY[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let sampler = matches!(view, crate::descriptor::View::Sampler(_) | crate::descriptor::View::ConsoleSampler(_));
            if let Some(what) = super::metal_picture::slot_null(why, sampler) {
                super::metal_picture::count(what, 1);
            }
        }
        entry
    }

    /// Cut 3 (`VICTORY_METAL_ORDINARY_FAST_V4=1`): fast Direct plain / Direct
    /// typed writer skipping 10-table `snapshot_slot` and `finish_write_record`
    /// when overwriting a non-texture slot with clean sparse side tables.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_direct_or_typed_fast(
        &self,
        heap: &mut MetalHeap,
        encoded: &HeapViews,
        index: u32,
        key: [u32; 2],
        entry: DescriptorEntry,
        guest_range: (u64, u64),
        table: (u64, u32),
        scope: SlotScope,
    ) -> Option<SlotWrite> {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub};
        // SAFETY: `index < heap.count` and `HeapsGuard` serializes CPU writes.
        let old = unsafe { heap.entries.add(index as usize).read() };
        let flat_mode = super::metal_ordinary_flat_v5::mode();
        let eligible = if flat_mode == super::metal_ordinary_flat_v5::Mode::On && heap.slot_meta.is_enabled() {
            if !heap.slot_meta.can_fast_direct(index) {
                false
            } else {
                let side = super::metal_ordinary_fast_v4::FastDirectSideTables {
                    in_encoded_records: encoded.records.contains_key(&key),
                    ..Default::default()
                };
                super::metal_ordinary_fast_v4::fast_direct_eligible(
                    Self::entry_words(old),
                    Self::entry_words(entry),
                    &side,
                )
            }
        } else {
            if flat_mode == super::metal_ordinary_flat_v5::Mode::Shadow {
                heap.shadow_verify_slot_meta("write_direct_fast", index);
            }
            let side = super::metal_ordinary_fast_v4::FastDirectSideTables {
                in_encoded_records: encoded.records.contains_key(&key),
                has_texture_key: heap.texture_keys.get(index).is_some(),
                has_depth_view: !heap.depth_views.is_empty() && heap.depth_views.contains_key(&index),
                has_writeback_view: !heap.writeback_views.is_empty() && heap.writeback_views.contains_key(&index),
                has_provisional: heap.provisional.get(index).is_some(),
                has_provisional_token: !heap.provisional_tokens.is_empty() && heap.provisional_tokens.contains_key(&index),
                has_evicted: !heap.evicted_slots.is_empty() && heap.evicted_slots.get(index).is_some(),
                has_texture_retry: heap.texture_retries.get(index).is_some(),
                has_alias: heap.aliases.entry(index).is_some(),
            };
            super::metal_ordinary_fast_v4::fast_direct_eligible(
                Self::entry_words(old),
                Self::entry_words(entry),
                &side,
            )
        };
        if !eligible {
            return None;
        }
        let was_direct = heap.slot_meta.is_enabled() && heap.slot_meta.is_clean_direct(index);
        let bookkeeping = frame_profile::sub(DeferredSub::Bookkeeping);
        heap.freshness.invalidate(index);
        heap.guest_slots.update(index, Some((guest_range, key)));
        heap.pool_ranges.set(index, None);
        heap.gpu_slots.update(index, Some(((entry.gpu_va, entry.gpu_va.saturating_add(1)), key)));
        if let Some(tables) = &mut heap.tables {
            tables.tables.set(index, table.0, table.1);
        }
        finish_min_lod(heap, index, entry, false);
        heap.facts.mark(index);
        if heap.slot_meta.is_enabled() {
            heap.slot_meta.set(
                index,
                super::metal_ordinary_flat_v5::SlotTag::from_entry_words(Self::entry_words(entry)),
                0,
            );
            super::metal_ordinary_flat_v5::count_fast(
                if was_direct {
                    super::metal_ordinary_flat_v5::Count::SameKindFast
                } else {
                    super::metal_ordinary_flat_v5::Count::CrossKindFast
                },
                1,
            );
        }
        drop(bookkeeping);
        let _write = frame_profile::sub(DeferredSub::EntryWrite);
        let entry_written = old != entry;
        if entry_written {
            // SAFETY: `index < heap.count`, `HeapsGuard` held, non-texture -> buffer transition.
            unsafe { write_live_entry(heap.entries.add(index as usize), entry) };
        }
        super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::FastWrites, 1);
        Some(SlotWrite {
            entry,
            missing: None,
            guest_miss: Default::default(),
            scope,
            entry_written,
        })
    }

    /// Cut 4 (`VICTORY_METAL_ORDINARY_FAST_V4`): pre-resolves Direct plain and
    /// mirrored Direct typed slots of `plan.ordinary()` BEFORE acquiring
    /// `HeapsGuard`, using persistent `FAST_WINDOWS` and `TypedMirror` with
    /// zero `heaps` or `typed` mutex locks.
    pub(super) fn pre_resolve_ordinary_offlock(
        &self,
        plan: &super::metal_submit_plan::BoundarySlots,
        out: &mut Vec<(usize, super::metal_ordinary_fast_v4::PreResolvedMeta)>,
    ) {
        if super::metal_direct_pin::setting() != super::metal_direct_pin::Pin::Off {
            return;
        }
        let const_fast = crate::descriptor::view_const_fast();
        let clamp = crate::descriptor::raw_view::clamp_enabled();
        let backend_id = std::ptr::from_ref(self) as usize;
        let window_epochs = self.current_window_epochs();
        let typed_gen = self.typed_evict_gen.load(Ordering::Acquire);
        let mut misses = 0u64;
        for (plan_idx, slot) in plan.ordinary().enumerate() {
            let heap = crate::descriptor::heap(slot.heap as crate::object::This);
            if slot.index >= heap.count() {
                continue;
            }
            let Some(key) = crate::descriptor::record_key(slot.handle) else { continue };
            if let Some(cache) = heap.metal_slots.get() {
                if self.slot_holds(cache, slot.index, key) {
                    continue;
                }
                if cache.stamp(slot.index).is_some_and(crate::descriptor::SlotStampRef::is_pool) {
                    misses += 1;
                    continue;
                }
            }
            let record = SlotRecord::with_mode(Some(key), const_fast);
            let Some(((view, sampled), facts)) = record.resolved() else {
                misses += 1;
                continue;
            };
            let Ok(recipe) = super::metal_prepare_ordinary::project_for(
                view, facts.buffer, *sampled, facts.table, clamp, true,
            ) else {
                misses += 1;
                continue;
            };
            let mut guest = SlotGuest { scope: Some(SlotScope::Global), ..SlotGuest::default() };
            let Ok((buffer, offset)) = Self::descriptor_window_hit(recipe.va, recipe.bytes, &mut guest) else {
                misses += 1;
                continue;
            };
            let gpu = buffer.gpu_address + offset;
            drop(buffer);
            if gpu == 0 {
                misses += 1;
                continue;
            }
            let Some(SlotScope::Range(start, len, window_memory)) = guest.scope else {
                misses += 1;
                continue;
            };
            let (entry, is_typed, meta_typed_gen) = if let Some(format) = recipe.format {
                let super::metal_ordinary_fast_v4::MirrorLookup::Hit(entry) =
                    self.typed_mirror_get(backend_id, typed_gen, (gpu, recipe.bytes, format))
                else {
                    misses += 1;
                    continue;
                };
                super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorHits, 1);
                (entry, true, Some(typed_gen))
            } else {
                (Self::entry_words(DescriptorEntry::buffer(gpu, recipe.bytes)), false, None)
            };
            out.push((
                plan_idx,
                super::metal_ordinary_fast_v4::PreResolvedMeta {
                    heap_ptr: slot.heap,
                    index: slot.index,
                    handle: slot.handle,
                    key,
                    entry,
                    va: recipe.va,
                    bytes: recipe.bytes,
                    table: recipe.table,
                    uav: recipe.uav,
                    cut: recipe.cut,
                    is_typed,
                    check: (start, start.saturating_add(len)),
                    window_memory,
                    window_epochs,
                    typed_gen: meta_typed_gen,
                },
            ));
        }
        if misses != 0 {
            super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::OfflockMisses, misses);
        }
    }

    /// Revalidates and commits off-lock pre-resolved slots under `HeapsGuard`.
    pub(super) fn commit_pre_resolved_ordinary(
        &self,
        pre_list: &[(usize, super::metal_ordinary_fast_v4::PreResolvedMeta)],
        handled: &mut [bool],
        state: &mut MetalHeaps,
        mut profile: Option<&mut super::metal_frame_profile::DeferredRefreshBatch>,
        publish: &mut Vec<(usize, u32, SlotPublication)>,
    ) {
        use super::metal_frame_profile::{DeferredKind, DeferredMiss};
        use super::metal_ordinary_fast_v4::{Count, RevalidateResult, count, revalidate_pre_resolved};
        let MetalHeaps { heaps, encoded } = state;
        let cur_epochs = self.current_window_epochs();
        let cur_typed_gen = self.typed_evict_gen.load(Ordering::Acquire);
        let memory = crate::descriptor::SlotMemory::now();
        for &(plan_idx, pre) in pre_list {
            let title = crate::descriptor::heap(pre.heap_ptr as crate::object::This);
            if pre.index >= title.count() {
                continue;
            }
            let cur_key = crate::descriptor::record_key(pre.handle);
            let record_live = cur_key.is_some_and(crate::descriptor::record_is_live);
            let cur_slot_memory = SlotMemory::for_range(pre.check.0, pre.check.1.saturating_sub(pre.check.0));
            let is_pool_stamp = title.metal_slots.get()
                .and_then(|c| c.stamp(pre.index))
                .is_some_and(crate::descriptor::SlotStampRef::is_pool);
            let verdict = revalidate_pre_resolved(
                &pre,
                cur_key,
                record_live,
                cur_epochs,
                cur_slot_memory,
                cur_typed_gen,
                encoded.records.contains_key(&pre.key),
                is_pool_stamp,
            );
            if verdict != RevalidateResult::Valid {
                count(Count::OfflockRaced, 1);
                continue;
            }
            if let Some(cache) = title.metal_slots.get()
                && self.slot_holds(cache, pre.index, pre.key)
            {
                if let Some(profile) = &mut profile {
                    profile.hit(DeferredKind::Ordinary);
                }
                handled[plan_idx] = true;
                continue;
            }
            let Some(h) = self.heap_entry(heaps, pre.heap_ptr, title.count()) else {
                continue;
            };
            let entry = Self::words_entry(pre.entry);
            let scope = SlotScope::Range(pre.check.0, pre.check.1.saturating_sub(pre.check.0), pre.window_memory);
            let Some(write) = self.write_direct_or_typed_fast(
                h,
                encoded,
                pre.index,
                pre.key,
                entry,
                (pre.va, pre.va.saturating_add(pre.bytes)),
                pre.table,
                scope,
            ) else {
                continue;
            };
            if pre.uav {
                super::metal_depth_uav_scope::note_gpu_write_range(pre.va, Some(pre.bytes));
            }
            {
                use super::metal_dual_name::{Site, at, note_resolved};
                if pre.is_typed {
                    note_resolved(pre.va, pre.bytes, entry.gpu_va);
                } else {
                    at(Site::Slot, pre.uav, || note_resolved(pre.va, pre.bytes, entry.gpu_va));
                }
            }
            if pre.cut {
                super::metal_picture::count(super::metal_picture::Count::BufferViewCut, 1);
            }
            publish.push((pre.heap_ptr, pre.index, (pre.key, Some(memory), scope)));
            if let Some(profile) = &mut profile {
                profile.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, write.entry_written, true);
            }
            count(Count::OfflockHits, 1);
            handled[plan_idx] = true;
        }
    }

    /// Shadow mode (`VICTORY_METAL_ORDINARY_FAST_V4=shadow`): compares every
    /// still-valid off-lock pre-resolved entry against what the reference path
    /// actually wrote into the heap.
    pub(super) fn shadow_check_pre_resolved_ordinary(
        &self,
        pre_list: &[(usize, super::metal_ordinary_fast_v4::PreResolvedMeta)],
        state: &MetalHeaps,
    ) {
        use super::metal_ordinary_fast_v4::{Count, RevalidateResult, count, note_mismatch, revalidate_pre_resolved};
        let cur_epochs = self.current_window_epochs();
        let cur_typed_gen = self.typed_evict_gen.load(Ordering::Acquire);
        for &(_, pre) in pre_list {
            let title = crate::descriptor::heap(pre.heap_ptr as crate::object::This);
            if pre.index >= title.count() {
                continue;
            }
            let cur_key = crate::descriptor::record_key(pre.handle);
            let record_live = cur_key.is_some_and(crate::descriptor::record_is_live);
            let cur_slot_memory = SlotMemory::for_range(pre.check.0, pre.check.1.saturating_sub(pre.check.0));
            let is_pool_stamp = title.metal_slots.get()
                .and_then(|c| c.stamp(pre.index))
                .is_some_and(crate::descriptor::SlotStampRef::is_pool);
            let verdict = revalidate_pre_resolved(
                &pre,
                cur_key,
                record_live,
                cur_epochs,
                cur_slot_memory,
                cur_typed_gen,
                state.encoded.records.contains_key(&pre.key),
                is_pool_stamp,
            );
            if verdict != RevalidateResult::Valid {
                count(Count::OfflockRaced, 1);
                continue;
            }
            count(Count::OfflockHits, 1);
            if let Some(heap) = state.heaps.get(&pre.heap_ptr)
                && let Some(actual) = entry_now(heap, pre.index)
                && Self::entry_words(actual) != pre.entry
            {
                note_mismatch("offlock_pre_resolve", pre.heap_ptr, pre.index, Self::entry_words(actual), pre.entry);
            }
        }
    }
}

/// What the view-same step of a deferred ordinary miss decided.
pub(super) enum OrdinaryStep {
    /// `1`: the slot kept its entry under the record's key.
    Hit(SlotWrite),
    /// `shadow`: a predicted hit; the full write runs and is compared.
    Shadow(Box<OrdinaryShadow>),
    Miss,
}

/// `shadow`: the predicted hit and the slot as it would leave it.
pub(super) struct OrdinaryShadow {
    hit: ViewSamePrediction,
    expected: super::metal_pending_fast::SlotSnapshot,
}

/// The pending path's own counts for the deferred ordinary slots it writes:
/// kept apart so the pending census stays the pending phase's.
#[derive(Default)]
pub(super) struct OrdinaryScratch {
    pub(super) pending: super::metal_pending_fast::BatchCounts,
    pub(super) view_same: super::metal_view_same::BatchCounts,
    pub(super) po2: super::metal_pending_offlock_v2::BatchCounts,
}

impl MetalBackend {
    /// L1c: the guard environment of one deferred ordinary slot, read just
    /// before its prediction or write: a miss earlier in the same pass can
    /// queue a color target change or a regrow rebind.
    pub(super) fn ordinary_guard_env(&self, vs: &OrdinaryViewSame<'_>) -> LiveGuardEnv {
        LiveGuardEnv {
            aliases_clean: vs.setup.aliases_clean(self.changed_color_targets.pending(), self.pending_regrow_rebind.pending()),
            pending_offlock_v2: vs.pending_offlock_v2,
        }
    }

    /// L1c: the view-same prediction for a deferred ordinary slot whose
    /// stamp missed, under the boundary's guard environment.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ordinary_view_same(
        &self,
        heap_ptr: usize,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        record: &SlotRecord,
        vs: &OrdinaryViewSame<'_>,
        counts: &mut super::metal_view_same::OrdinaryCounts,
        scratch: &mut OrdinaryScratch,
    ) -> OrdinaryStep {
        // SAFETY: `index` is a title slot in the shared allocation; CPU writes hold the heaps lock.
        let old = unsafe { heap.entries.add(index as usize).read() };
        if vs.after_pending.is_some_and(|written| written.contains(&(heap_ptr, index))) {
            counts.after_pending += 1;
        }
        let env = self.ordinary_guard_env(vs);
        if vs.setup.mode.takes_hits() {
            return match self.take_view_same(heap, encoded, index, old, record, &env, true, &mut scratch.pending,
                &mut scratch.view_same, &mut scratch.po2) {
                Ok((write, hit)) => {
                    counts.hit(hit.guard_kind, hit.key_matched);
                    OrdinaryStep::Hit(write)
                }
                Err(reason) => {
                    counts.miss(reason);
                    OrdinaryStep::Miss
                }
            };
        }
        match try_predict_view_same(heap, index, old, record, &env, true) {
            Ok(hit) => {
                counts.hit(hit.guard_kind, hit.key_matched);
                let expected_tables = heap.tables.as_ref()
                    .map(|t| t.tables.expected(index, hit.table_as.0, hit.table_as.1, view_min_lod(hit.entry)));
                let (depth, writeback) = self.gained_views(heap, index, hit.entry);
                let expected = snapshot_slot(heap, index)
                    .predict_legacy_equivalent(hit.kind, hit.key, expected_tables)
                    .adopting(depth.is_some(), writeback.is_some());
                OrdinaryStep::Shadow(Box::new(OrdinaryShadow { hit, expected }))
            }
            Err(reason) => {
                counts.miss(reason);
                OrdinaryStep::Miss
            }
        }
    }
}

/// `shadow`: the full write of slot `index` against its predicted hit:
/// the entry word for word, the publication scope, the slot's side tables.
pub(super) fn ordinary_view_same_shadow(
    heap: &MetalHeap,
    heap_ptr: usize,
    index: u32,
    shadow: &OrdinaryShadow,
    write: &SlotWrite,
    counts: &mut super::metal_view_same::OrdinaryCounts,
) {
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);
    let words = |e: DescriptorEntry| [e.gpu_va, e.texture_view_id, e.metadata];
    let actual = snapshot_slot(heap, index);
    if super::metal_view_same::shadow_agrees((words(shadow.hit.entry), shadow.hit.scope, &shadow.expected),
        (words(write.entry), write.scope, &actual)) {
        return;
    }
    counts.mismatch += 1;
    let n = MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if super::metal_view_same::logs_mismatch(n) {
        tracing::warn!(heap = format_args!("{heap_ptr:#x}"), slot = index, mismatches = n, key = ?shadow.hit.key,
            key_matched = shadow.hit.key_matched, predicted = ?words(shadow.hit.entry), written = ?words(write.entry),
            predicted_scope = ?shadow.hit.scope, written_scope = ?write.scope, fields = ?shadow.expected.diff_fields(&actual),
            "Metal: VICTORY_METAL_ORDINARY_VIEW_SAME=shadow: a predicted view-same hit differs from the full write");
    }
}
