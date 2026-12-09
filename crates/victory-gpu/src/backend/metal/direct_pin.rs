//! The backend side of `VICTORY_METAL_DIRECT_PIN` (`backend::metal_direct_pin`
//! has the design): pins made and ended at a submission boundary, under the
//! heaps lock. A title call inside a pin ends it through
//! `retire_title_backing` instead (`release_direct_title_memory`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_metal::chunks::TitleRange;
use victory_metal::ir::DescriptorEntry;

use super::super::metal_direct_pin::{self as pin, Count, Pin, Pinned, Reading, Refusal, Short, Step};
use super::{MetalBackend, MetalHeap, MetalHeaps};

impl MetalBackend {
    /// At a boundary, the heaps lock held (`boundary_slots`): the forced
    /// test when due, the pressure valve, then the pins the pass asked for.
    pub(super) fn direct_pin_boundary(&self, state: &mut MetalHeaps) {
        if pin::setting() == Pin::Off { return; }
        let frame = super::super::metal_render::three_d_frame_count();
        self.sole_shelf_boundary(state, frame);
        if let Some(first) = pin::force_frame() {
            static LAST: AtomicU64 = AtomicU64::new(0);
            static TURN: AtomicU64 = AtomicU64::new(0);
            if super::super::metal_pure_slots::force_retire_due(first, LAST.load(Ordering::Relaxed), frame) {
                let ended = pin::take_turn(TURN.load(Ordering::Relaxed) as usize);
                if !ended.is_empty() {
                    LAST.store(frame.max(1), Ordering::Relaxed);
                    TURN.fetch_add(1, Ordering::Relaxed);
                    pin::count(Count::EndedForced, ended.len() as u64);
                    self.end_pins_locked(state, ended, frame, true);
                }
            }
        }
        let headroom = self.residency_headroom();
        let snapshot = victory_metal::host::snapshot();
        if let Some((_, age)) = &snapshot {
            pin::note_host_age(*age);
        }
        let reading = foreign_reading(frame, snapshot.as_ref());
        let foreign = reading.bytes();
        pin::note_headroom(headroom, foreign);
        // With the guard off the pins see our memory only (as before it).
        let guard = pin::foreign_guard();
        let step = if guard { pin::step(reading) } else { Step::Decide };
        // Not fresh: the watch thread is woken (no host read on this
        // thread) and a later boundary decides on its reading.
        if step != Step::Decide && pin::live_or_wanted() {
            if step == Step::Wait {
                pin::count(Count::StaleWaits, 1);
            }
            if victory_metal::host::wake() {
                pin::count(Count::Wakes, 1);
            }
        }
        // While waiting no pin ends for foreign memory: our own pressure only.
        let counted = if guard && step == Step::Decide { foreign } else { 0 };
        let why = if pin::take_yield() {
            Some(("a texture allocation was refused", Count::EndedRefusal))
        } else if step == Step::Drop {
            Some(("no reading of other processes' GPU memory", Count::EndedStale))
        } else {
            pin::short(headroom, counted).map(|short| match short {
                Short::Pressure => ("Metal headroom low", Count::EndedPressure),
                Short::Foreign => ("headroom low with other processes' GPU memory", Count::EndedForeign),
            })
        };
        if let Some((reason, count)) = why {
            let ended = pin::take_all();
            if !ended.is_empty() {
                pin::count(count, ended.len() as u64);
                tracing::warn!(pins = ended.len(), reason, ?reading, ws_headroom_mib = headroom[2].saturating_sub(headroom[0]) >> 20,
                    foreign_mib = foreign >> 20, ws_left_mib = pin::ws_left(headroom, counted) >> 20,
                    hard_headroom_mib = headroom[3].saturating_sub(headroom[1]) >> 20, below_mib = pin::DROP_BELOW >> 20, frame,
                    "Metal: pinned Direct ranges end (VICTORY_METAL_DIRECT_PIN)");
                // The forced guard test scans every slot after the end.
                self.end_pins_locked(state, ended, frame, pin::foreign_force().is_some());
            }
        }
        // Waiting: the wanted ranges stay wanted (not cooled) for a later boundary.
        if step == Step::Wait {
            return;
        }
        for (start, end) in pin::take_wanted() {
            if pin::cooling((start, end), frame) { continue; }
            // Lost: no new pin, foreign memory is unknown, not 0.
            let made = if step == Step::Drop {
                Err(Refusal::Stale)
            } else {
                self.make_pin(start, end, counted)
            };
            if let Err(why) = made {
                pin::count(pin::refused(why), 1);
                pin::cool((start, end), frame);
                static SAID: AtomicU64 = AtomicU64::new(0);
                if (SAID.fetch_add(1, Ordering::Relaxed) + 1).is_power_of_two() {
                    tracing::info!(start = format_args!("{start:#x}"), mib = (end - start) >> 20, ?why, frame,
                        "Metal: a reserved Direct range is not pinned (VICTORY_METAL_DIRECT_PIN)");
                }
            }
        }
    }

    /// `sole`, once per 3D frame under the heaps lock: a chunk wrapper made
    /// inside a live pin after its make (a wrap under way across it) is
    /// shelved as the make's are, and shelved wrappers nothing names any
    /// more (no other holder, no heap slot by `gpu_slots` or the pool set,
    /// no typed view) are retired behind every submission so far.
    fn sole_shelf_boundary(&self, state: &MetalHeaps, frame: u64) {
        if pin::setting() != Pin::Sole { return; }
        static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
        if LAST.swap(frame, Ordering::Relaxed) == frame { return; }
        for (start, end, gpu) in pin::sole_pins() {
            let late = self.chunks().evict_sole(start, end - start, gpu);
            pin::shelve(late, frame);
        }
        let typed = self.typed.lock().unwrap_or_else(|e| e.into_inner());
        let released = pin::release_shelved(frame, |buffer| {
            let (lo, hi) = (buffer.gpu_address, buffer.gpu_address.saturating_add(buffer.len));
            let names = |entry: DescriptorEntry| entry.gpu_va >= lo && entry.gpu_va < hi;
            typed.keys().any(|&(gpu, bytes, _)| gpu < hi && lo < gpu.saturating_add(bytes))
                || state.heaps.values().any(|heap| {
                    let entry = |slot: u32| {
                        // SAFETY: a slot of this heap; CPU writes hold the heaps lock, as the caller does.
                        unsafe { heap.entries.add(slot as usize).read() }
                    };
                    let mut directory = std::collections::HashSet::new();
                    heap.memory_slots.overlapping(lo, hi, &mut directory);
                    heap.gpu_slots.overlapping(lo, hi).into_iter().any(|slot| names(entry(slot)))
                        || directory.into_iter().any(|slot| names(entry(slot as u32)))
                        || !super::pool_slots_naming(heap, &[(lo, buffer.len)]).is_empty()
                })
        });
        drop(typed);
        pin::park_ended(released);
    }

    /// One pin of reservation `[start, end)`, if every check passes; it
    /// is published only if the title changed no reservation's memory
    /// while it was made (`metal_direct_pin::publish`).
    /// `foreign`: other processes' GPU memory the headroom leaves out (0
    /// with the guard off).
    fn make_pin(&self, start: u64, end: u64, foreign: u64) -> Result<(), Refusal> {
        if !pin::aligned(start, end) { return Err(Refusal::Align); }
        if pin::busy() { return Err(Refusal::Changed); }
        let seen = pin::changes();
        let len = end - start;
        if super::super::title_memory::title_memory_resolve(start, len) != (TitleRange::Direct { start, end }) {
            return Err(Refusal::Changed);
        }
        if victory_metal::retire::growth_blocked() { return Err(Refusal::Breaker); }
        let headroom = self.residency_headroom();
        pin::admit(len, headroom, foreign)?;
        let envelope = victory_metal::host::pin_budget(super::system_limit(self.recommended));
        if headroom[0].saturating_add(len) > envelope.bytes { return Err(Refusal::Budget); }
        if victory_metal::chunks::committed_extent(start, len) < len { return Err(Refusal::Uncommitted); }
        let (buffer, old_name) = {
            let mut chunks = self.chunks();
            let buffer = chunks.wrap_pinned(start, len).ok_or(Refusal::Wrap)?;
            (buffer, chunks.last_named(start, len))
        };
        let gpu = buffer.gpu_address;
        if let Err(unused) = pin::publish(Pinned { start, end, buffer }, seen, old_name) {
            self.chunks().drop_pinned(unused.buffer);
            return Err(Refusal::Changed);
        }
        if pin::setting() == Pin::Sole {
            // The chunk wrappers over the pin go: recorded commands holding
            // one are stale and rebound to the pin at submission
            // (`name_switch_rebound`), so no submission after the make
            // names the bytes by both.
            let evicted = self.chunks().evict_sole(start, len, gpu);
            pin::shelve(evicted, super::super::metal_render::three_d_frame_count());
        }
        pin::count(Count::Made, 1);
        pin::count(Count::MadeMib, len >> 20);
        pin::note_made_with(headroom);
        tracing::info!(start = format_args!("{start:#x}"), end = format_args!("{end:#x}"), mib = len >> 20,
            gpu = format_args!("{gpu:#x}"), ws_headroom_mib = headroom[2].saturating_sub(headroom[0]) >> 20,
            foreign_mib = foreign >> 20,
            hard_headroom_mib = headroom[3].saturating_sub(headroom[1]) >> 20,
            "Metal: a reserved Direct range pinned (VICTORY_METAL_DIRECT_PIN)");
        Ok(())
    }

    /// Ends `pins` under the heaps lock: the slots naming them are nulled
    /// as a title call inside them would null them (`retire_title_backing`:
    /// the pool set's slots, and `gpu_slots`' with the index off), stamps
    /// fail (heap epoch), and the wrappers are retired at the next reclaim
    /// behind every submission so far. `scan` (the forced test): every
    /// title and twin slot still naming one is then counted
    /// (`forced_left`, which must stay 0) and nulled.
    fn end_pins_locked(&self, state: &mut MetalHeaps, pins: Vec<Pinned>, frame: u64, scan: bool) {
        let ranges: Vec<(u64, u64)> = pins.iter().map(|pin| (pin.buffer.gpu_address, pin.buffer.len)).collect();
        let names = |entry: DescriptorEntry| entry.gpu_va != 0
            && ranges.iter().any(|&(start, len)| entry.gpu_va >= start && entry.gpu_va - start < len);
        let null = |heap: &mut MetalHeap, slot: u32| {
            // SAFETY: a slot of this heap; CPU writes hold the heaps lock, as the caller does.
            // Submissions in flight may read it: bounds first (no drain here).
            heap.facts.mark(slot);
            unsafe { super::write_live_entry(heap.entries.add(slot as usize), DescriptorEntry::NULL); }
            heap.freshness.invalidate(slot);
            heap.gpu_slots.update(slot, None);
            heap.evicted_slots.remove(&slot);
            heap.pool_marked.clear(slot);
            heap.slot_meta.set_tag(slot, super::super::metal_ordinary_flat_v5::SlotTag::Empty);
        };
        let (mut nulled, mut left) = (0u64, 0u64);
        for heap in state.heaps.values_mut() {
            let mut slots = super::pool_slots_naming(heap, &ranges);
            slots.extend(heap.gpu_slots.affected(&ranges).into_iter().map(|(slot, _)| slot));
            slots.sort_unstable();
            slots.dedup();
            nulled += slots.len() as u64;
            for slot in slots { null(heap, slot); }
            if scan {
                let twins = heap.layout.twins();
                let leftover: Vec<u32> = (0..heap.count).chain(twins).filter(|&slot| {
                    // SAFETY: as above.
                    names(unsafe { heap.entries.add(slot as usize).read() })
                }).collect();
                left += leftover.len() as u64;
                for slot in leftover { null(heap, slot); }
            }
        }
        self.heap_epoch.fetch_add(1, Ordering::Release);
        if scan {
            pin::count(Count::ForcedNulled, nulled);
            pin::count(Count::ForcedLeft, left);
            for p in &pins {
                tracing::info!(frame, start = format_args!("{:#x}", p.start), mib = (p.end - p.start) >> 20, nulled, left,
                    "Metal: TEST: a pinned Direct range ends and every slot is scanned (VICTORY_METAL_DIRECT_PIN_FORCE or _FOREIGN_FORCE)");
            }
        }
        // Typed views over the pins go with them (VICTORY_METAL_PURE_TYPED).
        if super::super::metal_pure_typed::setting() != super::super::metal_pure_typed::Typed::Off {
            let views = self.evict_typed_locked(&ranges);
            super::super::metal_pure_typed::park(views.into_iter().map(|(view, _)| view));
        }
        for p in &pins { pin::cool((p.start, p.end), frame); }
        pin::note_retiring(&pins);
        pin::park_ended(pins.into_iter().map(|p| p.buffer));
    }

    /// `VICTORY_METAL_PURE_TYPED`: the typed view map grew past its cap
    /// (`metal_pure_typed::CAP`): at a boundary, under the heaps lock, the
    /// views no title or twin slot names go until it holds
    /// `metal_pure_typed::CAP_AFTER`, retired behind the submissions in
    /// flight; named ones stay (counted).
    pub(super) fn typed_cap_boundary(&self, state: &mut MetalHeaps) {
        use super::super::metal_pure_typed::{self as typed, CAP, CAP_AFTER, Count};
        if !typed::take_over_cap() { return; }
        let mut named = std::collections::HashSet::new();
        for heap in state.heaps.values() {
            for slot in (0..heap.count).chain(heap.layout.twins()) {
                // SAFETY: a slot of this heap; CPU writes hold the heaps lock, as the caller does.
                let entry = unsafe { heap.entries.add(slot as usize).read() };
                if entry.gpu_va != 0 && entry.texture_view_id != 0 { named.insert(entry.texture_view_id); }
            }
        }
        let mut map = self.typed.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() <= CAP { return; }
        let excess = map.len() - CAP_AFTER;
        let gone: Vec<_> = map.iter().filter(|(_, (_, entry))| !named.contains(&entry.texture_view_id))
            .map(|(&key, _)| key).take(excess).collect();
        let views: Vec<_> = gone.iter().filter_map(|key| map.remove(key)).map(|(view, _)| view).collect();
        if !views.is_empty() {
            self.typed_evict_gen.fetch_add(1, Ordering::Release);
        }
        typed::count(Count::Evicted, views.len() as u64);
        typed::count(Count::KeptNamed, named.len() as u64);
        tracing::info!(evicted = views.len(), named = named.len(), left = map.len(), cap = CAP,
            "Metal: typed view map past its cap; unnamed views retired (VICTORY_METAL_PURE_TYPED)");
        typed::park(views);
    }
}

/// What the guard knows of other processes' GPU memory at 3D frame
/// `frame` (`metal_direct_pin::reading`): the host watch's last snapshot
/// (its own thread reads the host every `victory_metal::host::POLL_MS`;
/// this is a lock-free load, no system call) and its age, `None` when the
/// host is not watched (`VICTORY_METAL_PIN_BUDGET=0`), with the forced
/// test's bytes or age while it is active.
fn foreign_reading(frame: u64, snapshot: Option<&(victory_metal::retire::HostMemory, u64)>) -> Reading {
    let snapshot = snapshot.map(|(host, age)| (foreign_of(host), *age));
    pin::reading(snapshot, pin::foreign_force().filter(|force| force.active(frame)))
}

/// Other processes' GPU memory in a host reading: the GPU-wide in-use
/// figure less all of ours. The reading's `gpu_allocated` is our
/// `currentAllocatedSize` less the page pool's heaps (`host::query`, for
/// the envelope), but the heaps are resident and in the in-use figure
/// (pin-foreign: `foreign_gpu` rose by the pool's 4,679 MiB as its four
/// sections were made, 2,175 -> 7,090 MiB, and stayed up), so they are
/// added back: the heaps live now, which change only when a section is
/// made or released. Pins and chunk wrappers are in both figures (making
/// the 2,439 MiB of pins moved the corrected foreign figure 2,038 -> 2,670
/// MiB, as the 3D start did without pins).
fn foreign_of(host: &victory_metal::retire::HostMemory) -> u64 {
    host.foreign_gpu().saturating_sub(victory_metal::pool::live_heap_bytes())
}
