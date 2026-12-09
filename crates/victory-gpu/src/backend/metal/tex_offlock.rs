//! `VICTORY_METAL_TEX_OFFLOCK_ALLOC` at the submit boundary
//! (`backend::metal_texture_offlock`): the read-only title textures named by
//! the planned slots and the pending slots of the heaps this submission uses
//! are made before the boundary's `heaps` lock. The pending slots are read,
//! not taken: the boundary drains and writes them under the lock as before.

use std::collections::HashSet;
use std::time::Instant;

use super::{HeapsSite, MetalBackend, SlotRecord, heaps_lock};
use crate::backend::metal_texture_offlock::{self as offlock, Count};

impl MetalBackend {
    pub(super) fn offlock_premake(&self, used: &crate::backend::metal_retire::HeapUse,
        plan: &crate::backend::metal_submit_plan::BoundarySlots) {
        let started = Instant::now();
        // Opened before any entry is checked: a release from here on is seen
        // by the vacancy check or by the publish.
        let window = offlock::Window::open();
        let ptrs: Vec<usize> = {
            let state = heaps_lock::lock(&self.heaps, HeapsSite::Other);
            state.heaps.iter().filter(|(_, heap)| used.heap(heap.buffer.handle()).is_some()).map(|(&ptr, _)| ptr).collect()
        };
        let mut keys: Vec<[u32; 2]> = plan.ordinary().filter_map(|slot| crate::descriptor::record_key(slot.handle)).collect();
        for ptr in ptrs {
            let title = crate::descriptor::heap(ptr as crate::object::This);
            if title.metal_clean() { continue; }
            keys.extend(title.peek_pending(offlock::SLOTS_PER_HEAP).into_iter()
                .filter_map(|index| title.handle(index).and_then(crate::descriptor::record_key)));
        }
        let mut seen = HashSet::new();
        let mut made = 0usize;
        for key in keys {
            if made >= offlock::PER_BOUNDARY { break; }
            if !crate::descriptor::record_is_live(key) { continue; }
            let record = SlotRecord::new(Some(key));
            let Some((crate::descriptor::View::Shader(r, desc), _)) = record.resolve() else { continue };
            if record.facts().buffer.is_some() || !seen.insert(*r) { continue; }
            if self.premake_offlock(*r as crate::object::This, desc.as_ref().map(|d| &d[..]), &window) {
                made += 1;
            }
        }
        drop(window);
        // As after the HS_STAGE_UNLOCKED pre-pass: this thread's lookup flags.
        crate::backend::metal_texture::take_transient_denial();
        crate::backend::metal_texture::take_shown_nothing();
        offlock::count(Count::PrepassUs, u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX));
        offlock::boundary_done();
    }
}
