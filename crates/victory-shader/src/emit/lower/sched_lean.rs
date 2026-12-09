//! The leaner scheduled-wave form (`VICTORY_WAVE64_SCHEDULED_LEAN`, [`super::super::ScheduledLean`]):
//! what the two host waves of a console wave can leave out of their exchanges and still
//! keep the console's semantics. A child module so it shares the emitter's state.

use super::{Fields, Lower, MEMORY, ResourceType, Site};

impl Lower<'_> {
    /// Whether a scalar load of the scheduled form needs no exchange (part `smem`): both
    /// halves of the console wave read the same value from memory that cannot change during
    /// the dispatch. That holds for a read-only view (an SRV: the title's program cannot write
    /// it, and D3D12 forbids another view of the same memory writing it in the same
    /// dispatch), and for any memory when the program writes no memory at all.
    ///
    /// The console wave reads one value; without the exchange each half reads its own, which
    /// differ only if the memory is written while the dispatch runs, a race the console's
    /// waves would see too.
    pub(super) fn lean_stable_scalar(&self, site: Site) -> bool {
        if self.scheduled.is_none() || !crate::emit::scheduled_lean().smem {
            return false;
        }
        let writes = self.writes_uavs
            || self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i.fields, Fields::Smem { .. })
                    && (i.name().contains("store") || i.name().contains("atomic"))
            });
        if !writes {
            return true;
        }
        self.scalar.get(&site).is_none_or(|a| a.param != MEMORY)
            && self
                .descriptors
                .get(&(site, false))
                .and_then(|src| self.used_kind(src))
                .is_some_and(|r| r.kind == ResourceType::Srv)
    }
}
