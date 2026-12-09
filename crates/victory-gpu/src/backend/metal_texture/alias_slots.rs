use std::collections::HashSet;

#[derive(Clone, Copy)]
pub(super) struct EncodedView<E> {
    pub(super) entry: E,
    pub(super) sampled_address: Option<u64>,
}

/// `VICTORY_METAL_TEX_INDEX_LEAN`: Fx-hashed ([`super::metal_tex_index`]).
pub(super) type EncodedViews<E> = super::metal_tex_index::TexMap<[u32; 2], EncodedView<E>>;

/// A heap slot retains the record that was encoded for it. The guest heap
/// itself may have been released before the recorded list is submitted.
/// The heap slots whose view samples title memory a color target may come
/// to own, by that memory's address: a new target re-encodes only the slots
/// at its address.
#[derive(Default)]
pub(super) struct AliasSlots {
    /// Fx-hashed: the general writer records every slot here (M6 C3).
    by_slot: crate::fx::Map<u32, (u64, [u32; 2])>,
    /// `VICTORY_METAL_TEX_INDEX_LEAN`: one-slot addresses inline, Fx-hashed.
    by_address: super::metal_tex_index::RefIndex<u32>,
}

impl AliasSlots {
    /// Whether no slot is recorded: [`Self::record`] of a slot with no
    /// sampled address then changes nothing.
    pub(crate) fn is_empty(&self) -> bool {
        self.by_slot.is_empty()
    }

    /// The sampled alias address recorded for `slot`, if any.
    pub(super) fn sampled_address(&self, slot: u32) -> Option<u64> {
        if self.by_slot.is_empty() { return None; }
        self.by_slot.get(&slot).map(|&(address, _)| address)
    }

    /// The `(sampled_address, key)` recorded for `slot`, if any.
    pub(super) fn entry(&self, slot: u32) -> Option<(u64, [u32; 2])> {
        if self.by_slot.is_empty() { return None; }
        self.by_slot.get(&slot).copied()
    }

    /// Replaces `slot`'s record key in place without touching `by_address` if
    /// `slot` already records `address`. Returns `true` if updated.
    pub(super) fn replace_key(&mut self, slot: u32, address: u64, key: [u32; 2]) -> bool {
        if let Some((old_address, old_key)) = self.by_slot.get_mut(&slot) && *old_address == address {
            *old_key = key;
            return true;
        }
        false
    }

    /// With `VICTORY_METAL_TEX_INDEX_LEAN` given (tests run both modes).
    #[cfg(test)]
    pub(super) fn with_lean(lean: bool) -> Self {
        Self { by_slot: Default::default(), by_address: super::metal_tex_index::RefIndex::with_mode(lean) }
    }

    #[cfg(test)]
    pub(super) fn contains_slot(&self, slot: u32) -> bool {
        self.by_slot.contains_key(&slot)
    }

    pub(super) fn record(&mut self, slot: u32, key: Option<[u32; 2]>, address: Option<u64>) {
        let new = key.zip(address).map(|(key, address)| (address, key));
        let old = match new {
            Some(entry) => self.by_slot.insert(slot, entry),
            None => self.by_slot.remove(&slot),
        };
        // A slot recorded at an address is in that address's cells, so the
        // same address before and after leaves them as they are.
        self.by_address.replace(slot, old.map(|(address, _)| address), new.map(|(address, _)| address));
    }

    pub(super) fn affected(&self, targets: &HashSet<u64>) -> Vec<(u32, [u32; 2])> {
        targets.iter()
            .flat_map(|&address| self.by_address.cells(address))
            .map(|slot| (slot, self.by_slot[&slot].1))
            .collect()
    }
}

#[cfg(test)]
pub(super) fn invalidate_aliases<E>(encoded: &mut EncodedViews<E>, targets: &HashSet<u64>) {
    encoded.retain(|_, view| view.sampled_address.is_none_or(|address| !targets.contains(&address)));
}

/// Drops the cached entries naming one of `ids` (a texture taken out of the
/// cache, or one of its views): the next slot written with such a record
/// encodes it again instead of naming an allocation about to be released.
/// `texture_id`: the `gpuResourceID` an entry names, if it is a texture's.
#[cfg(test)]
pub(super) fn invalidate_ids<E>(encoded: &mut EncodedViews<E>, ids: &HashSet<u64>, texture_id: impl Fn(&E) -> Option<u64>) {
    if !ids.is_empty() {
        encoded.retain(|_, view| texture_id(&view.entry).is_none_or(|id| !ids.contains(&id)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn a_later_gpu_target_rebinds_previously_encoded_samples_at_its_address() {
        let mut encoded = EncodedViews::default();
        let mut slots = AliasSlots::default();
        let cpu = 10;
        let gpu = 20;
        // Two formats of the same allocation and another texture nearby.
        for (slot, address) in [(1, 0x10000), (2, 0x10000), (3, 0x20000)] {
            let key = [slot, 1];
            encoded.insert(key, EncodedView { entry: cpu, sampled_address: Some(address) });
            slots.record(slot, Some(key), Some(address));
        }
        let targets = HashSet::from([0x10000]);
        invalidate_aliases(&mut encoded, &targets);
        for (slot, key) in slots.affected(&targets) {
            assert!(!encoded.contains_key(&key));
            encoded.insert(key, EncodedView { entry: gpu, sampled_address: Some(0x10000) });
            assert!(slot == 1 || slot == 2);
        }
        assert_eq!(encoded[&[1, 1]].entry, gpu);
        assert_eq!(encoded[&[2, 1]].entry, gpu);
        assert_eq!(encoded[&[3, 1]].entry, cpu);
        slots.record(1, None, None);
        assert_eq!(slots.affected(&targets), [(2, [2, 1])]);
    }

    #[test]
    fn a_slot_given_another_view_leaves_its_old_address() {
        let mut slots = AliasSlots::default();
        slots.record(7, Some([7, 1]), Some(0x10000));
        slots.record(8, Some([8, 1]), Some(0x10000));
        // The title writes another texture's view into slot 7.
        slots.record(7, Some([7, 2]), Some(0x30000));
        assert_eq!(slots.affected(&HashSet::from([0x10000])), [(8, [8, 1])]);
        assert_eq!(slots.affected(&HashSet::from([0x30000])), [(7, [7, 2])]);
        // The same view written again keeps one entry.
        slots.record(7, Some([7, 2]), Some(0x30000));
        assert_eq!(slots.affected(&HashSet::from([0x30000])), [(7, [7, 2])]);
        let mut both = slots.affected(&HashSet::from([0x10000, 0x30000]));
        both.sort_unstable();
        assert_eq!(both, [(7, [7, 2]), (8, [8, 1])]);
        slots.record(8, None, None);
        slots.record(7, Some([7, 3]), None);
        assert!(slots.affected(&HashSet::from([0x10000, 0x30000])).is_empty());
        assert!(slots.by_address.is_empty() && slots.by_slot.is_empty());
    }

    /// `by_slot` is fx-hashed (M6 C3): through random sampled writes,
    /// buffer writes (a key, no address), clears and in-place key
    /// replacements, every slot answers and every target finds the slots
    /// a plain map says it should.
    /// Both modes of `VICTORY_METAL_TEX_INDEX_LEAN` (`by_address`).
    #[test]
    fn answers_as_a_plain_map_through_random_rewrites() {
        answers_as_a_plain_map(false);
        answers_as_a_plain_map(true);
    }

    fn answers_as_a_plain_map(lean: bool) {
        let mut slots = AliasSlots::with_lean(lean);
        let mut model: HashMap<u32, (u64, [u32; 2])> = HashMap::new();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for step in 0..20_000u32 {
            let slot = (next() % 512) as u32;
            let address = 0x10000 * (1 + next() % 8);
            match next() % 6 {
                0 => {
                    slots.record(slot, None, None);
                    model.remove(&slot);
                }
                1 => {
                    slots.record(slot, Some([slot, step]), None);
                    model.remove(&slot);
                }
                2 => {
                    let expect = match model.get_mut(&slot) {
                        Some(entry) if entry.0 == address => {
                            entry.1 = [slot, step];
                            true
                        }
                        _ => false,
                    };
                    assert_eq!(slots.replace_key(slot, address, [slot, step]), expect, "step {step}");
                }
                _ => {
                    slots.record(slot, Some([slot, step]), Some(address));
                    model.insert(slot, (address, [slot, step]));
                }
            }
            assert_eq!(slots.entry(slot), model.get(&slot).copied(), "step {step}");
            assert_eq!(slots.sampled_address(slot), model.get(&slot).map(|&(at, _)| at), "step {step}");
            assert_eq!(slots.is_empty(), model.is_empty());
            if step % 64 == 0 {
                let targets: HashSet<u64> = (0..1 + next() % 3).map(|_| 0x10000 * (1 + next() % 8)).collect();
                let mut found = slots.affected(&targets);
                found.sort_unstable();
                let mut expect: Vec<(u32, [u32; 2])> = model.iter()
                    .filter(|(_, (at, _))| targets.contains(at))
                    .map(|(&slot, &(_, key))| (slot, key))
                    .collect();
                expect.sort_unstable();
                assert_eq!(found, expect, "step {step}");
            }
        }
        for slot in 0..512 { slots.record(slot, None, None); }
        assert!(slots.by_address.is_empty() && slots.by_slot.is_empty());
    }
}
