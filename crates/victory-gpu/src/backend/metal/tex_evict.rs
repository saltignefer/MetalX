//! Idle texture eviction at a submission boundary: applies the policy of
//! `backend::metal_tex_evict` to the texture cache and the heap slots.
//!
//! Heap slots and cached descriptor entries hold a texture's
//! `gpuResourceID`s by value, so a texture leaves the cache only with them:
//!
//! - A probe makes every slot naming the texture stale (its freshness
//!   stamp, `evicted_slots`) and drops the cached entries naming it; the
//!   slots keep their entries, which stay valid. Any later use re-resolves
//!   the slot through the texture cache, which stamps the texture.
//! - An eviction takes a matured probe (see the policy) out of the cache,
//!   nulls the slots naming it and marks them for refresh (the boundary
//!   refreshes the slots a submission names before encoding it, as for
//!   evicted wrappers), drops the cached entries naming it, and lets the
//!   texture go: it is retired behind the submissions committed so far and
//!   released or made available for reuse once the GPU completes them
//!   (`metal_retire`). The next use resolves the record and uploads the
//!   texture again from guest memory.
//!
//! Never evicted: a texture any of whose slots the submission being
//! encoded names, or a slot of which has no record to re-resolve it from.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};

use victory_metal::ir::DescriptorEntry;

use super::{HARD_VRAM_LIMIT, MetalBackend, MetalHeaps, system_limit, write_live_entry};
use crate::backend::metal_render::{completed_submission, latest_submission, try_committed_native_boundary};
use crate::backend::metal_retire::HeapUse;
use crate::backend::metal_tex_evict::{self as policy, Candidate, Measure, STATS, SweepPlan, run_sweep};
use crate::backend::metal_tex_observation as observation;

type TextureIds = smallvec::SmallVec<[u64; 2]>;
type NamedSlots = smallvec::SmallVec<[Named; 2]>;

/// A heap slot whose entry names a planned texture.
struct Named {
    /// The title heap (the key of `MetalHeaps::heaps`).
    heap: usize,
    slot: u32,
    /// The record the slot was written from (`None`: it cannot be refreshed).
    record: Option<[u32; 2]>,
}

/// Planned keys and the texture (`Arc` pointer) each named at the plan.
type Planned = HashMap<usize, usize>;

/// A non-empty plan, carried from the scan to the apply step.
struct PlannedSweep {
    plan: SweepPlan,
    planned: Planned,
    /// The observation IDs of `plan.evict`'s head, when observed.
    observed: Option<Vec<Option<observation::Identity>>>,
}


impl MetalBackend {
    /// Under the ring lock (no submission is being encoded), before the
    /// slots `current` names are refreshed: at most every
    /// [`policy::SWEEP_INTERVAL_MS`], and only under pressure, probes idle
    /// title textures and evicts matured ones.
    pub(in crate::backend) fn evict_idle_textures(&self, current: &HeapUse) {
        if crate::backend::metal_shutdown::requested() {
            observation::finish(true);
            return;
        }
        observation::finish(false);
        if observation::active() && !current.is_empty() {
            self.observe_texture_dependencies(current);
        }
        // `VICTORY_METAL_DIRTY_HEAP_BOUNDARY`: no sweep before its interval,
        // so no native boundary to take for `sweep_due` to refuse.
        if crate::backend::metal_boundary_dirty::enabled() && !policy::sweep_may_be_due(policy::now_ms()) {
            return;
        }
        let settings = policy::Settings::from_env();
        // The 3D scene has not drawn its first frames yet: what it made at
        // load is idle by the clock only.
        if policy::warming_up(crate::backend::metal_render::three_d_frame_count(), &settings) {
            STATS.warmup_skips.fetch_add(1, Relaxed);
            return;
        }
        // A latched slow commit breaker pauses residency changes, evictions
        // included; the sweep resumes after the cooldown.
        if victory_metal::retire::growth_blocked() {
            STATS.breaker_skips.fetch_add(1, Relaxed);
            return;
        }
        // An open buffer can read these cells even when `current` does not
        // name them. Its serial must be visible before we fence a probe.
        try_committed_native_boundary(|| {
            self.sweep_idle_textures(current, &settings);
            true
        });
    }

    fn sweep_idle_textures(&self, current: &HeapUse, settings: &policy::Settings) {
        let now = policy::now_ms();
        if !policy::sweep_due(now) {
            return;
        }
        let measures = self.eviction_measures();
        let need = {
            let mut evictor = policy::evictor();
            let need = evictor.pressure(settings, &measures);
            policy::publish_history(&evictor);
            need
        };
        if need == 0 {
            return;
        }
        let sweep = STATS.sweeps.fetch_add(1, Relaxed) + 1;
        let (completed, latest) = (completed_submission(), latest_submission());
        run_sweep(
            || self.plan_sweep(settings, now, completed, need, sweep),
            || super::heaps_lock::lock(&self.heaps, super::HeapsSite::Other),
            |state, planned| self.apply_sweep(state, planned, current, settings, now, need, latest, measures),
        );
    }

    /// The sweep's walk over every cached texture and its plan, under the
    /// evictor and texture locks only; `None`: nothing to probe or evict.
    fn plan_sweep(&self, settings: &policy::Settings, now: u64, completed: u64, need: u64, sweep: u64) -> Option<PlannedSweep> {
        let mut evictor = policy::evictor();
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let candidates = textures.iter().filter_map(|(&key, t)| {
            let t = t.as_ref()?;
            let holders = Arc::strong_count(t);
            if !policy::eligible_source(t.desc.flags, t.memory != 0, t.writeback.is_some(), holders)
                || !evictor.needs_facts(settings, now, key, t.usage.last_ms())
            {
                return None;
            }
            let facts = t.evict_facts(holders);
            policy::eligible(&facts).then_some(Candidate { key, last_used_ms: facts.last_used_ms, bytes: facts.bytes })
        }).collect();
        let plan = evictor.plan(settings, now, completed, need, candidates);
        // The texture each planned key named: the apply step leaves a key
        // whose texture the title released or replaced in between.
        let planned: Planned = plan.probe.iter().chain(&plan.evict)
            .filter_map(|c| Some((c.key, Arc::as_ptr(textures.get(&c.key)?.as_ref()?) as usize)))
            .collect();
        let observed_textures = observation::wants_sweep(sweep).then_some(textures);
        let observed = observed_textures.and_then(|textures| {
            observation::claim(sweep, plan.evict.len(), plan.evict_bytes, need).map(|mut sample| {
                let ids: Vec<_> = plan.evict.iter().take(observation::limit()).map(|c| {
                    let t = textures.get(&c.key).and_then(Option::as_ref)?;
                    let id = t.observation_id;
                    sample.rows.insert(id.resource, observation::Row::new(id, c.key, c.bytes));
                    Some(id)
                }).collect();
                sample.candidates_complete &= sample.rows.len() == sample.matured_count;
                observation::install(sample);
                for (c, id) in plan.evict.iter().zip(&ids) {
                    let Some(id) = id else { continue; };
                    let Some(Some(t)) = textures.get(&c.key) else { continue; };
                    t.observation_watch.store(true, std::sync::atomic::Ordering::Release);
                    let last = t.usage.last_ms();
                    if last != c.last_used_ms {
                        observation::update(|o| {
                            if o.in_window(last) {
                                o.lookup(*id, last, false);
                            } else if let Some(row) = o.rows.get_mut(&id.resource) {
                                row.uncertain = true;
                            }
                        });
                    }
                }
                ids
            })
        });
        if plan.is_empty() {
            policy::publish_history(&evictor);
            if observed.is_some() { observation::complete_sweep(0, 0); }
            return None;
        }
        Some(PlannedSweep { plan, planned, observed })
    }

    /// Applies a plan under `heaps`, then the evictor: the slot scans and
    /// writes for the planned textures only.
    #[allow(clippy::too_many_arguments)]
    fn apply_sweep(
        &self, mut state: super::heaps_lock::HeapsGuard<'_>, planned: PlannedSweep, current: &HeapUse,
        settings: &policy::Settings, now: u64, need: u64, latest: u64, measures: [Measure; 2],
    ) {
        let PlannedSweep { plan, planned, observed } = planned;
        let mut evictor = policy::evictor();
        let ids = self.texture_ids(plan.probe.iter().chain(&plan.evict).map(|c| (c.key, planned.get(&c.key).copied())));
        let named: Vec<_> = ids.iter().map(|mine| mine.as_ref().map(|mine| named_slots(&state, mine)).unwrap_or_default()).collect();
        let mut prepared = ids.iter().zip(&named);
        let mut stale = HashSet::new();
        let blocked = |slots: &[Named]| slots.iter().any(|n| n.record.is_none());
        if let Some(ids) = &observed {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            observation::update(|o| {
                for ((c, slots), id) in plan.evict.iter().zip(named.iter().skip(plan.probe.len())).zip(ids) {
                    let Some(id) = id else { continue; };
                    let Some(row) = o.rows.get_mut(&id.resource) else { continue; };
                    let explicit = slots.iter().any(|n| current.heap(state.heaps[&n.heap].buffer.handle())
                        .is_some_and(|slots| slots.is_some_and(|slots| slots.contains(&n.slot))));
                    let in_use = slots.iter().any(|n| current.names_any(state.heaps[&n.heap].buffer.handle(), &[n.slot]));
                    row.incoming_dependency = if explicit { Some(true) } else if in_use { None } else { Some(false) };
                    let unchanged = textures.get(&c.key).and_then(Option::as_ref).is_some_and(|t|
                        t.observation_id == *id && Arc::strong_count(t) == 1 && t.usage.last_ms() == c.last_used_ms);
                    row.eligible = if !unchanged {
                        row.uncertain = true;
                        None
                    } else {
                        Some(!blocked(slots) && !in_use)
                    };
                }
            });
        }

        let (mut probed, mut probed_bytes) = (0u64, 0u64);
        for (c, (mine, slots)) in plan.probe.iter().zip(&mut prepared) {
            // Released or made again since the plan: nothing of it to probe.
            let Some(mine) = mine else {
                evictor.unprobe(c.key);
                continue;
            };
            if blocked(slots) {
                evictor.defer(c.key, now, settings);
                STATS.blocked.fetch_add(1, Relaxed);
                continue;
            }
            for n in slots {
                let heap = state.heaps.get_mut(&n.heap).expect("indexed heap");
                heap.freshness.invalidate(n.slot);
                heap.evicted_slots.insert(n.slot, n.record.expect("checked record"));
                heap.slot_meta.set_sides(n.slot, super::super::metal_ordinary_flat_v5::SIDE_EVICT_RETRY);
            }
            stale.extend(mine);
            evictor.probed(c.key, now, latest);
            probed += 1;
            probed_bytes += c.bytes;
        }
        STATS.probes.fetch_add(probed, Relaxed);

        let mut gone = Vec::new();
        let mut bytes = 0u64;
        for (index, (c, (mine, slots))) in plan.evict.iter().zip(prepared).enumerate() {
            if bytes >= need {
                break;
            }
            let in_use = slots.iter().any(|n| current.names_any(state.heaps[&n.heap].buffer.handle(), &[n.slot]));
            if blocked(slots) || in_use {
                evictor.defer(c.key, now, settings);
                STATS.blocked.fetch_add(1, Relaxed);
                continue;
            }
            // Out of the cache only if nothing took a hold or looked it up
            // since the plan: a later lookup makes it again.
            let texture = mine.as_ref().and_then(|_| {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                match textures.get(&c.key) {
                    Some(Some(t)) if Arc::strong_count(t) == 1 && t.usage.last_ms() == c.last_used_ms
                        && planned.get(&c.key) == Some(&(Arc::as_ptr(t) as usize)) =>
                    {
                        textures.remove(&c.key).flatten()
                    }
                    _ => None,
                }
            });
            let (Some(texture), Some(mine)) = (texture, mine) else {
                if let Some(Some(id)) = observed.as_ref().and_then(|ids| ids.get(index)) {
                    observation::update(|o| {
                        if let Some(row) = o.rows.get_mut(&id.resource) {
                            row.eligible = None;
                            row.uncertain = true;
                        }
                    });
                }
                evictor.unprobe(c.key);
                continue;
            };
            let MetalHeaps { heaps, encoded } = &mut *state;
            for n in slots {
                let heap = heaps.get_mut(&n.heap).expect("indexed heap");
                heap.freshness.invalidate(n.slot);
                heap.evicted_slots.insert(n.slot, n.record.expect("checked record"));
                heap.slot_meta.set_sides(n.slot, super::super::metal_ordinary_flat_v5::SIDE_EVICT_RETRY);
                heap.facts.mark(n.slot);
                // SAFETY: the slot lies in the heap's allocation and CPU
                // writes hold the heaps lock. No submission in flight or
                // being encoded names it (the probe and `current`), and the
                // texture stays allocated until those made so far complete.
                unsafe {
                    let dst = heap.entries.add(n.slot as usize);
                    let entry = dst.read();
                    if entry.gpu_va == 0 && mine.contains(&entry.texture_view_id) {
                        encoded.texture_cells.replace((n.heap, n.slot), Some(entry.texture_view_id), None);
                        heap.texture_keys.record(n.slot, None, false);
                        heap.slot_meta.set_tag(n.slot, super::super::metal_ordinary_flat_v5::SlotTag::Empty);
                        heap.slot_meta.clear_sides(n.slot, super::super::metal_ordinary_flat_v5::SIDE_TEX_KEY);
                        if n.slot >= heap.count { heap.twins.wrote(n.slot, None); }
                        write_live_entry(dst, DescriptorEntry::NULL);
                    }
                }
            }
            stale.extend(mine);
            evictor.evicted(c.key, now);
            evictor.gone(c.key, c.bytes);
            if observed.is_some() {
                observation::update(|o| {
                    let id = texture.observation_id;
                    match o.rows.get_mut(&id.resource) {
                        Some(row) if row.id == id => {
                            row.evicted = true;
                            row.eligible = Some(true);
                        }
                        _ => o.candidates_complete = false,
                    }
                });
            }
            bytes += c.bytes;
            gone.push(texture);
        }

        if !stale.is_empty() {
            // A cached entry would hand the stale ID to the next slot
            // written with its record, without a lookup that stamps it.
            state.encoded.invalidate(&stale, &HashSet::new());
        }
        if !gone.is_empty() {
            self.heap_epoch.fetch_add(1, AcqRel);
        }
        policy::publish_history(&evictor);
        drop(evictor);
        drop(state);
        if observed.is_some() { observation::complete_sweep(gone.len(), bytes); }
        let count = gone.len() as u64;
        // The last holds: each texture retires (`MetalTexture::drop`).
        drop(gone);
        if count != 0 {
            let total = STATS.evicted_count.fetch_add(count, Relaxed) + count;
            let total_bytes = STATS.evicted_bytes.fetch_add(bytes, Relaxed) + bytes;
            let [budget, all] = measures;
            tracing::info!(
                evicted = count, evicted_mib = bytes >> 20, probed, probed_mib = probed_bytes >> 20, need_mib = need >> 20,
                nonwrapped_mib = budget.used >> 20, budget_mib = budget.budget >> 20,
                allocated_mib = all.used >> 20, total_limit_mib = all.budget >> 20,
                total_evicted = total, total_evicted_mib = total_bytes >> 20,
                protected_skips = STATS.protected_skips.load(Relaxed), fast_backs = STATS.fast_backs.load(Relaxed),
                blocked = STATS.blocked.load(Relaxed), sweeps = STATS.sweeps.load(Relaxed),
                warmup_skips = STATS.warmup_skips.load(Relaxed), breaker_skips = STATS.breaker_skips.load(Relaxed),
                "Metal: evicted idle title textures under memory pressure"
            );
        } else if probed != 0 {
            tracing::debug!(probed, probed_mib = probed_bytes >> 20, need_mib = need >> 20, "Metal: probed idle title textures");
        }
    }

    /// A published slot named by a later submission is possible demand even
    /// if the cache never gets a lookup (e.g. a deferred slot refresh).
    fn observe_texture_dependencies(&self, current: &HeapUse) {
        let state = super::heaps_lock::lock(&self.heaps, super::HeapsSite::Other);
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        observation::update(|o| {
            if !o.sweep_complete || !o.in_window(policy::now_ms()) { return; }
            for row in o.rows.values_mut().filter(|r| r.needs_dependency_check()) {
                let Some(t) = textures.get(&row.key).and_then(Option::as_ref) else {
                    // A later policy eviction can remove this copy. A subsequent
                    // lookup miss still supplies evidence for its resource.
                    continue;
                };
                if t.observation_id != row.id {
                    row.uncertain = true;
                    continue;
                }
                let ids = std::iter::once(t.known_gpu_id())
                    .chain(views.values(t.texture.handle()).map(|&(_, view)| view));
                let mut wildcard = false;
                let explicit = ids.filter(|&id| id != 0)
                    .flat_map(|id| state.encoded.texture_cells.cells(id))
                    .any(|(heap, slot)| match current.heap(state.heaps[&heap].buffer.handle()) {
                        Some(Some(slots)) => slots.contains(&slot),
                        Some(None) => { wildcard = true; false }
                        None => false,
                    });
                if explicit || wildcard {
                    row.note_dependency(explicit);
                }
            }
        });
    }

    /// Pressure as admission sees it, less what is retired and only waits
    /// for the GPU: the non-wrapped bytes against the VRAM budget, and
    /// everything against the total ceiling.
    fn eviction_measures(&self) -> [Measure; 2] {
        let allocated = victory_metal::pool::allocated_without_pool(&self.device);
        let wrapped = self.wrapped_snapshot.load(Acquire);
        let (_, _, retired) = crate::backend::metal_retire::stats();
        let hard = *HARD_VRAM_LIMIT.get_or_init(|| victory_metal::retire::Budget::from_env().hard_limit_bytes(self.recommended));
        [
            Measure { budget: hard, used: allocated.saturating_sub(wrapped).saturating_sub(retired) },
            Measure { budget: system_limit(self.recommended), used: allocated.saturating_sub(retired) },
        ]
    }

    /// The `gpuResourceID`s entries of `keys`' textures may carry: each
    /// texture's own and its cached views'.
    /// `None` for a key whose cached texture is no longer `planned`'s (the
    /// `Arc` pointer the plan saw).
    fn texture_ids(&self, keys: impl Iterator<Item = (usize, Option<usize>)>) -> Vec<Option<TextureIds>> {
        let parents: Vec<_> = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            keys.map(|(key, planned)| {
                let t = textures.get(&key)?.as_ref()?;
                (planned == Some(Arc::as_ptr(t) as usize)).then(|| (t.known_gpu_id(), t.texture.handle()))
            }).collect()
        };
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        parents.into_iter().map(|parent| {
            let (id, handle) = parent?;
            let mut mine: TextureIds = std::iter::once(id).chain(views.values(handle).map(|&(_, view)| view))
                .filter(|&id| id != 0).collect();
            mine.sort_unstable();
            mine.dedup();
            Some(mine)
        }).collect()
    }
}

/// Published cells only. Samplers and typed buffers carry a GPU VA and
/// never enter this texture-ID index, even when their numeric IDs coincide.
fn named_slots(state: &MetalHeaps, ids: &[u64]) -> NamedSlots {
    ids.iter().flat_map(|&id| state.encoded.texture_cells.cells(id)).map(|(heap, slot)| {
        let record = state.heaps[&heap].texture_keys.get(slot);
        Named { heap, slot, record }
    }).collect()
}
