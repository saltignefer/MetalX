//! `VICTORY_METAL_CCS_SLOT_ACCESS_FAST` (`0`, `1` or `shadow`; on by
//! default, `0` turns it off): [`SlotAccess::of_in`] and the locked probes' `reached` without
//! a scan of the dispatch's slots per slot.
//!
//! Off, `of_in` filters every listed binding of the [`SlotAccess`] for the
//! slot and collects them into a `Vec`, and the locked probes
//! (`metal_ccs_lockfree::Locked`) count a slot's uses by a scan of the
//! exact list: both O(n²) in the dispatch's slots on `metal-submit`.
//!
//! `1` builds a [`SlotIndex`] where the [`SlotAccess`] is made (the
//! recording thread, `draw.rs`): the listed slots sorted, each with how many
//! bindings name it and those bindings combined by
//! [`BindingAccess::combine_in`] for both `same_atomics`. `combine_in` is a
//! left fold, so a slot's old answer, the fold of its bindings in list order
//! and then the unlisted access, is the fold of the slot's combined value
//! and the unlisted access: no associativity or commutativity needed. The
//! locked probes count a slot's uses by binary search in the sorted exact
//! list (`metal_lockfree_facts::Reached`, the lock-free probes' own count).
//! `shadow` computes both and keeps the old answer, counting `checked` and
//! `mismatches` in a `[vm-ccs-slot-access]` line every [`LINE_EVERY`]
//! checks.

use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_ccs_summary::BindingAccess;
use super::metal_lockfree_facts::Reached;
#[cfg(doc)]
use super::metal_ccs_summary::SlotAccess;

/// The lever's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `0`, `off` or any other value: as before the lever.
    Off,
    /// `shadow`: both answers, the old one kept, compared and counted.
    Shadow,
    /// Unset, empty or `1` (the default): the indexed answer.
    On,
}

impl Mode {
    /// The mode of `value`, and whether it is a value the lever does not
    /// know (read as off, with a warning).
    pub(crate) fn parse(value: Option<&str>) -> (Self, bool) {
        match value.map(str::trim) {
            Some("0" | "off") => (Self::Off, false),
            None | Some("" | "1") => (Self::On, false),
            Some("shadow") => (Self::Shadow, false),
            Some(_) => (Self::Off, true),
        }
    }

    /// The line [`Self::get`] logs once, under `1` and `shadow` (none off).
    /// `ccs_slot_access_fast_active=1` is the lever's own counter for an A/B
    /// run's `lever_counter`.
    pub(crate) fn start_line(self) -> Option<String> {
        let active: u32 = 1;
        (self != Self::Off).then(|| {
            format!(
                "[vm-ccs-slot-access] ccs_slot_access_fast_active={active} mode={self:?} slot access by sorted index (VICTORY_METAL_CCS_SLOT_ACCESS_FAST)"
            )
        })
    }

    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = victory_flags::flag_var!("VICTORY_METAL_CCS_SLOT_ACCESS_FAST");
            let (mode, unknown) = Self::parse(value.as_deref());
            if unknown {
                tracing::warn!(value = value.as_deref().unwrap_or(""),
                    "[vm-ccs-slot-access] VICTORY_METAL_CCS_SLOT_ACCESS_FAST takes `0`, `shadow` or `1`: this value is off");
            }
            if let Some(line) = mode.start_line() {
                tracing::info!("{line}");
            }
            mode
        })
    }
}

/// One listed slot of a [`SlotIndex`].
#[derive(Clone, Debug)]
struct Entry {
    slot: u32,
    /// How many listed bindings name the slot.
    count: usize,
    /// Those bindings by [`BindingAccess::combine_in`], in list order,
    /// `same_atomics` off and on.
    combined: [BindingAccess; 2],
}

/// A [`SlotAccess`]'s listed slots, sorted and combined, built with it
/// under `1` and `shadow` (`None` off and in a hand-made one). Made from
/// `slots` alone, so it takes no part in equality.
#[derive(Clone, Default)]
pub(crate) struct SlotIndex(Option<Index>);

#[derive(Clone)]
struct Index {
    shadow: bool,
    entries: Box<[Entry]>,
}

impl PartialEq for SlotIndex {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for SlotIndex {}

impl SlotIndex {
    /// The index of `slots` under `mode` (none off).
    pub(crate) fn build(slots: &[(u32, BindingAccess)], mode: Mode) -> Self {
        match mode {
            Mode::Off => Self(None),
            Mode::On | Mode::Shadow => Self(Some(Index { shadow: mode == Mode::Shadow, entries: entries(slots) })),
        }
    }

    /// `Some` with an index: [`SlotAccess::of_in`] by it (under `shadow`
    /// checked against `old`, whose answer is kept). `None`: no index, the
    /// caller answers as before.
    #[inline]
    pub(crate) fn of_in(
        &self,
        slot: u32,
        reached: Option<usize>,
        same_atomics: bool,
        unlisted: &BindingAccess,
        old: impl FnOnce() -> BindingAccess,
    ) -> Option<BindingAccess> {
        let index = self.0.as_ref()?;
        let fast = of_in(&index.entries, slot, reached, same_atomics, unlisted);
        if !index.shadow {
            return Some(fast);
        }
        let old = old();
        check(old == fast, || format!("of_in slot {slot} reached {reached:?} same_atomics {same_atomics}: fast {fast:?}, old {old:?}"));
        Some(old)
    }
}

/// The sorted, combined entries of `slots`.
fn entries(slots: &[(u32, BindingAccess)]) -> Box<[Entry]> {
    let mut order: Vec<usize> = (0..slots.len()).collect();
    // Stable: a slot's bindings stay in list order.
    order.sort_by_key(|&i| slots[i].0);
    let mut entries = Vec::new();
    for group in order.chunk_by(|&a, &b| slots[a].0 == slots[b].0) {
        let listed = || group.iter().map(|&i| &slots[i].1);
        entries.push(Entry {
            slot: slots[group[0]].0,
            count: group.len(),
            combined: [BindingAccess::combine_in(listed(), false), BindingAccess::combine_in(listed(), true)],
        });
    }
    entries.into_boxed_slice()
}

/// [`SlotAccess::of_in`] by `entries`: with `listed` the slot's bindings
/// and `u` the unlisted access, the old fold of `listed ++ [u]` is the fold
/// of `[fold(listed), u]` (a left fold), and of `[u]` alone `u`.
fn of_in(entries: &[Entry], slot: u32, reached: Option<usize>, same_atomics: bool, unlisted: &BindingAccess) -> BindingAccess {
    let Ok(at) = entries.binary_search_by_key(&slot, |entry| entry.slot) else {
        return unlisted.clone();
    };
    let entry = &entries[at];
    let combined = &entry.combined[usize::from(same_atomics)];
    if reached.is_none_or(|n| n > entry.count) {
        BindingAccess::combine_in([combined, unlisted], same_atomics)
    } else {
        combined.clone()
    }
}

/// The exact list the locked probes' `reached` first counted in, sorted
/// once, with where that list lives: one probe run's cache.
pub(crate) type ReachedCache = std::cell::OnceCell<(*const u32, usize, Reached)>;

/// How many times `index` is in `slots` (`Source::reached` of the locked
/// probes): off by a scan; `1` by `cache`, the sorted copy of the first
/// list asked about (a different list, by address or length, scans);
/// `shadow` both, the scan kept.
pub(crate) fn reached(cache: &ReachedCache, mode: Mode, slots: &[u32], index: u32) -> usize {
    let scan = || slots.iter().filter(|&&slot| slot == index).count();
    if mode == Mode::Off {
        return scan();
    }
    let (at, len, sorted) = cache.get_or_init(|| (slots.as_ptr(), slots.len(), Reached::new(slots)));
    if *at != slots.as_ptr() || *len != slots.len() {
        return scan();
    }
    let count = sorted.count(index);
    if mode == Mode::Shadow {
        let old = scan();
        check(old == count, || format!("reached slot {index}: fast {count}, old {old}"));
        return old;
    }
    count
}

/// `shadow`: comparisons and the ones that differed.
static CHECKED: AtomicU64 = AtomicU64::new(0);
static MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// `shadow` writes its counts once per this many checks.
pub(crate) const LINE_EVERY: u64 = 1 << 24;

/// The first mismatches logged in full.
const MISMATCH_LOGS: u64 = 8;

/// Counts one `shadow` comparison; `detail` for a mismatch.
pub(crate) fn check(same: bool, detail: impl FnOnce() -> String) {
    if !same {
        let n = MISMATCHES.fetch_add(1, Ordering::Relaxed);
        if n < MISMATCH_LOGS {
            tracing::warn!("[vm-ccs-slot-access] mismatch {}: {}", n + 1, detail());
        }
    }
    let checked = CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    if checked.is_multiple_of(LINE_EVERY) {
        tracing::info!("{}", counts_line(checked, MISMATCHES.load(Ordering::Relaxed)));
    }
}

/// The periodic `shadow` line.
pub(crate) fn counts_line(checked: u64, mismatches: u64) -> String {
    format!("[vm-ccs-slot-access] shadow checked={checked} mismatches={mismatches}")
}

#[cfg(test)]
#[path = "metal_ccs_slot_access_fast_tests.rs"]
mod tests;
