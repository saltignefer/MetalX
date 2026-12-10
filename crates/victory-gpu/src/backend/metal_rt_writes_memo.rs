//! `VICTORY_METAL_RT_WRITES_MEMO` (off by default; `1`, `shadow`): the
//! ray-resolve write sets of one compute encoder's batch plan
//! (`MetalBackend::compute_batch_accesses` under
//! `WriteList::Ray(RtResolveExact::On)`) are collected once per distinct
//! [`WritesKey`] instead of once per dispatch. A ray-resolve encoder runs
//! ~600 bins of one program. Their collects differ in root constants and
//! indirect arguments, which the write set does not read, and in the slot
//! indices of each bin's descriptor table, which it does (Resy,
//! `rt-writes-memo-0hits-rca.md`): the index key never hits across bins.
//!
//! The memo holds `metal_ccs_hazards::collect_writes` and its
//! `ResolveWrites::listed` answer. Its key is everything that collect and
//! that answer read (Loopy's TLC model, `loopy/formal/rt-writes-memo/SPEC.md`
//! §1, `MemoHitEquivalence` over 22.07M states), plus two inputs past it:
//! - [`WritesKey`]: the program, pipeline and slot summary (`Arc` addresses),
//!   the view heap `cmd.heap` the probes read (not in SPEC §1), the three
//!   shader `OnceLock`s, `heap_slots`, `binding_slots`, `deferred_slots`
//!   (with their handles: they pick the reason of a NULL entry), the guest
//!   roots and one-view tables by title and Metal range, the constant
//!   windows' slots and whether the indirect arguments are in bounds;
//! - [`Stamp`]: `provenance_epoch` (title memory, stable wrappers:
//!   `sole_gpu_name`) and the descriptor `heap_epoch` (a remap re-encodes
//!   heap slots in place; not in SPEC §1). A stamp that moves empties the memo.
//!
//! The memo lives for one `compute_batch_accesses` call ([`Memo::begin`]):
//! its ops are borrowed for the whole call, so no `Arc` address is reused
//! inside it. The view-heap contents are not keyed: a submission's slots
//! do not change while its encoder is planned, the assumption the default's
//! per-dispatch reads make too; `shadow` checks it.
//!
//! - unset, `0`, anything else: as before; nothing below runs.
//! - `shadow`: every dispatch collects as before and its answer is the one
//!   used; the memo keeps the first answer of each key and compares each
//!   later one with it (`mismatches`, must stay 0). A second dictionary
//!   does the same under the [`ContentKey`] (slot indices renamed by first
//!   appearance, slot contents read through the probes' source under a
//!   heaps hold of its own): `ckey_hits` say how many bins a content key
//!   would save, `ckey_mismatches` must stay 0. Nothing is answered from it.
//! - `1`: a key seen in the call answers from the memo. `note_listed` and
//!   `note_rt_resolve` still run once per dispatch, with the cached answer.
//!   A hit skips the collect's slot probes, so `[vm-lockfree-facts]`
//!   `dispatches=`/`probes=` count fewer (counters only, no decision).
//!
//! `[vm-rt-writes-memo] mode=.. calls=.. checked=.. hits=.. misses=..
//! mismatches=.. distinct=.. inval_epoch=.. inval_heap_epoch=..
//! miss_new=.. miss_stamp=.. miss_<input>=..` (one `miss_` per
//! [`Input`]), under `shadow` then `ckey_hits=.. ckey_mismatches=..
//! ckey_distinct=.. ckey_skipped=..`, is logged at the first calls and
//! every [`LOG_EVERY`] calls.
#![cfg_attr(not(windows), allow(dead_code))]

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_ccs_hazards::ViewFacts;
use super::metal_ccs_summary::{BindingAccess, SlotAccess};
use super::metal_submit_plan::DeferredSlot;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Off,
    Shadow,
    On,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// The switch, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(victory_flags::flag_var!("VICTORY_METAL_RT_WRITES_MEMO").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "[vm-rt-writes-memo] one ray-resolve write set collect per distinct key (VICTORY_METAL_RT_WRITES_MEMO)");
        }
        mode
    })
}

/// A guest root as the collect reads it (`GuestRoot::trace_binding`):
/// top-level offset, title address and extent, table flag, and the
/// buffer's Metal address, length and title window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct RootKey {
    pub(crate) at: u32,
    pub(crate) va: u64,
    pub(crate) extent: u64,
    pub(crate) table: bool,
    pub(crate) gpu_address: u64,
    pub(crate) len: u64,
    pub(crate) guest_window: Option<(u64, u64, u64)>,
}

/// A one-view table (`MetalCmd::tables`): offset, entry address, metadata.
pub(crate) type TableKey = (u32, u64, u64);

/// A deferred slot (`MetalCmd::deferred_slots`): heap, index, twin, handle.
pub(crate) type DeferredKey = (usize, u32, Option<u32>, u64);

/// What `collect_writes` and `listed` read of one dispatch, the
/// [`Stamp`] aside. Equality and hashing go field by field through
/// [`Input`], so a missing input is one arm.
#[derive(Clone, Debug, Default)]
pub(crate) struct WritesKey {
    /// `Arc` addresses (0: none), valid inside one memo call only.
    pub(crate) shader: usize,
    pub(crate) pso: usize,
    pub(crate) slot_access: usize,
    pub(crate) heap: usize,
    /// The shader's `access_summary`, `translated()`, `heap_access` are set.
    pub(crate) summary_set: bool,
    pub(crate) translated: bool,
    pub(crate) heap_access_set: bool,
    /// A direct grid, or indirect arguments whose read marks nothing
    /// (`DispatchAccess::indirect`: `IndirectBounds` checks `buffer.len`,
    /// which `dispatch_ranges` does not).
    pub(crate) args_in_bounds: bool,
    pub(crate) heap_slots: Option<Vec<u32>>,
    pub(crate) binding_slots: Option<Vec<u32>>,
    pub(crate) deferred: Vec<DeferredKey>,
    pub(crate) roots: Vec<RootKey>,
    pub(crate) tables: Vec<TableKey>,
    /// `MetalCmd::const_windows` `windows[*].slot` (`windows_at`).
    pub(crate) windows: Vec<Option<(usize, u32)>>,
}

/// One input of [`WritesKey`]: a miss reason too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Input {
    Shader,
    Pso,
    SlotAccess,
    Heap,
    Summary,
    Translated,
    HeapAccess,
    ArgsInBounds,
    HeapSlots,
    BindingSlots,
    Deferred,
    Roots,
    Tables,
    Windows,
}

impl Input {
    pub(crate) const ALL: [Input; 14] = [
        Input::Shader,
        Input::Pso,
        Input::SlotAccess,
        Input::Heap,
        Input::Summary,
        Input::Translated,
        Input::HeapAccess,
        Input::ArgsInBounds,
        Input::HeapSlots,
        Input::BindingSlots,
        Input::Deferred,
        Input::Roots,
        Input::Tables,
        Input::Windows,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Input::Shader => "shader",
            Input::Pso => "pso",
            Input::SlotAccess => "slot_access",
            Input::Heap => "heap",
            Input::Summary => "summary",
            Input::Translated => "translated",
            Input::HeapAccess => "heap_access",
            Input::ArgsInBounds => "args_in_bounds",
            Input::HeapSlots => "heap_slots",
            Input::BindingSlots => "binding_slots",
            Input::Deferred => "deferred",
            Input::Roots => "roots",
            Input::Tables => "tables",
            Input::Windows => "windows",
        }
    }
}

impl WritesKey {
    /// Whether `self` and `other` agree on `input`.
    pub(crate) fn same_in(&self, other: &Self, input: Input) -> bool {
        match input {
            Input::Shader => self.shader == other.shader,
            Input::Pso => self.pso == other.pso,
            Input::SlotAccess => self.slot_access == other.slot_access,
            Input::Heap => self.heap == other.heap,
            Input::Summary => self.summary_set == other.summary_set,
            Input::Translated => self.translated == other.translated,
            Input::HeapAccess => self.heap_access_set == other.heap_access_set,
            Input::ArgsInBounds => self.args_in_bounds == other.args_in_bounds,
            Input::HeapSlots => self.heap_slots == other.heap_slots,
            Input::BindingSlots => self.binding_slots == other.binding_slots,
            Input::Deferred => self.deferred == other.deferred,
            Input::Roots => self.roots == other.roots,
            Input::Tables => self.tables == other.tables,
            Input::Windows => self.windows == other.windows,
        }
    }

    fn hash_in<H: Hasher>(&self, input: Input, state: &mut H) {
        match input {
            Input::Shader => self.shader.hash(state),
            Input::Pso => self.pso.hash(state),
            Input::SlotAccess => self.slot_access.hash(state),
            Input::Heap => self.heap.hash(state),
            Input::Summary => self.summary_set.hash(state),
            Input::Translated => self.translated.hash(state),
            Input::HeapAccess => self.heap_access_set.hash(state),
            Input::ArgsInBounds => self.args_in_bounds.hash(state),
            Input::HeapSlots => self.heap_slots.hash(state),
            Input::BindingSlots => self.binding_slots.hash(state),
            Input::Deferred => self.deferred.hash(state),
            Input::Roots => self.roots.hash(state),
            Input::Tables => self.tables.hash(state),
            Input::Windows => self.windows.hash(state),
        }
    }

    /// Fills an `Option<Vec>` field from `from` keeping its allocation.
    pub(crate) fn copy_slots(field: &mut Option<Vec<u32>>, from: Option<&[u32]>) {
        match (field.as_mut(), from) {
            (Some(slots), Some(from)) => {
                slots.clear();
                slots.extend_from_slice(from);
            }
            (_, from) => *field = from.map(<[u32]>::to_vec),
        }
    }
}

impl PartialEq for WritesKey {
    fn eq(&self, other: &Self) -> bool {
        Input::ALL.iter().all(|&input| self.same_in(other, input))
    }
}

impl Eq for WritesKey {}

impl Hash for WritesKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for input in Input::ALL {
            self.hash_in(input, state);
        }
    }
}

/// A slot as the probes read it (`metal_ccs_lockfree::Slot`): the entry's
/// `gpu_va` and `metadata` and the facts of the view installed there.
pub(crate) type SlotContent = (u64, u64, Option<ViewFacts>);

/// Where [`ContentKey::fill`] reads slots: the probes' own source
/// (`metal_ccs_lockfree::Source`). `Err`: the source did not answer (a
/// lock-free miss, a torn cell); the dispatch then has no content key.
pub(crate) trait SlotRead {
    /// `Source::view_slot`: `None` past the heap's title slots or no heap.
    fn view_slot(&self, index: u32) -> Result<Option<SlotContent>, ()>;
    /// `Source::deferred`: the physical slot `twin.unwrap_or(index)`.
    fn deferred(&self, slot: DeferredSlot) -> Result<Option<SlotContent>, ()>;
    /// The facts of the record `handle` names (`record_key` → `record`),
    /// what the probes take for a deferred slot's own view.
    fn own(&self, handle: u64) -> Result<Option<ViewFacts>, ()>;
}

/// `SlotAccess` by value, its slots by template number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotAccessKey {
    /// The view heap (`Some(slot.heap) == view_heap` for deferred slots).
    pub(crate) heap: usize,
    pub(crate) unlisted: BindingAccess,
    pub(crate) raw_write: bool,
    pub(crate) slots: Vec<(u32, BindingAccess)>,
}

/// A deferred slot by template numbers, with what the probes read of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeferredContent {
    pub(crate) index: u32,
    pub(crate) twin: Option<u32>,
    /// [`SlotRead::deferred`].
    pub(crate) content: Option<SlotContent>,
    /// [`SlotRead::own`] of its handle (the handle itself is per bin).
    pub(crate) own: Option<ViewFacts>,
}

/// `shadow`'s content key (Loopy, `rt-writes-memo/SPEC.md` §4.4): the
/// [`WritesKey`] with every slot index replaced by its number in one
/// template per dispatch, `(heap, index)` pairs numbered by first
/// appearance (`heap_slots`, `binding_slots`, windows, `slot_access`
/// slots, deferred `index` and `twin`), plus what the probes read through
/// each slot. Two bins whose descriptor tables sit at other heap offsets
/// with the same contents get one key; the probes compare indices only
/// for equality (`reached`, `of_in`, `windows_at`, `unresolved_deferred`,
/// `own_at`) and against the heap's bounds (a slot past them reads `None`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ContentKey {
    /// The index-free inputs: `self.key` with `slot_access`, `heap_slots`,
    /// `binding_slots`, `deferred` and `windows` emptied.
    pub(crate) base: WritesKey,
    /// The heap of each number (`None`: no view heap, no slot summary).
    pub(crate) heaps: Vec<Option<usize>>,
    pub(crate) heap_slots: Option<Vec<u32>>,
    pub(crate) binding_slots: Option<Vec<u32>>,
    pub(crate) windows: Vec<Option<u32>>,
    pub(crate) slot_access: Option<SlotAccessKey>,
    pub(crate) deferred: Vec<DeferredContent>,
    /// [`SlotRead::view_slot`] of each number of the probed list
    /// (`heap_slots`, else `binding_slots`): numbers `0..view.len()`.
    pub(crate) view: Vec<Option<SlotContent>>,
}

impl ContentKey {
    /// The number of `pair` in `heaps`/`indices`, a new one at its first appearance.
    fn number(pairs: &mut Vec<(Option<usize>, u32)>, pair: (Option<usize>, u32)) -> u32 {
        let at = pairs.iter().position(|&p| p == pair).unwrap_or_else(|| {
            pairs.push(pair);
            pairs.len() - 1
        });
        // Called under the heaps hold (no panic there): a dispatch names far
        // fewer than 2^32 slots.
        at as u32
    }

    /// `self` := the content key of the dispatch whose index key is
    /// `writes` and whose slot summary is `slot_access`, its slots read
    /// through `read`. `false`: a read did not answer; no key (SPEC R1).
    pub(crate) fn fill(&mut self, writes: &WritesKey, slot_access: Option<&SlotAccess>, read: &impl SlotRead) -> bool {
        let WritesKey {
            shader,
            pso,
            // By value below.
            slot_access: _,
            heap,
            summary_set,
            translated,
            heap_access_set,
            args_in_bounds,
            heap_slots,
            binding_slots,
            deferred,
            roots,
            tables,
            windows,
        } = writes;
        let ContentKey {
            base,
            heaps,
            heap_slots: key_heap_slots,
            binding_slots: key_binding_slots,
            windows: key_windows,
            slot_access: key_slot_access,
            deferred: key_deferred,
            view,
        } = self;
        *base = WritesKey {
            shader: *shader,
            pso: *pso,
            slot_access: 0,
            heap: *heap,
            summary_set: *summary_set,
            translated: *translated,
            heap_access_set: *heap_access_set,
            args_in_bounds: *args_in_bounds,
            heap_slots: None,
            binding_slots: None,
            deferred: Vec::new(),
            roots: roots.clone(),
            tables: tables.clone(),
            windows: Vec::new(),
        };
        // The probes' view heap (`collect_in`: `slot_access.heap`).
        let view_heap = slot_access.map(|s| s.heap);
        let mut pairs: Vec<(Option<usize>, u32)> = Vec::new();
        let rename = |pairs: &mut Vec<_>, list: &Option<Vec<u32>>| {
            list.as_ref().map(|list| list.iter().map(|&index| Self::number(pairs, (view_heap, index))).collect::<Vec<u32>>())
        };
        // The list the probes read (`slot_list`): the exact one, else the
        // binding slots. Its pairs are the first numbers.
        *key_heap_slots = rename(&mut pairs, heap_slots);
        let exact = pairs.len();
        *key_binding_slots = rename(&mut pairs, binding_slots);
        let probed = if heap_slots.is_some() { exact } else { pairs.len() };
        view.clear();
        for &(_, index) in &pairs[..probed] {
            match read.view_slot(index) {
                Ok(content) => view.push(content),
                Err(()) => return false,
            }
        }
        *key_windows = windows.iter().map(|slot| slot.map(|(heap, index)| Self::number(&mut pairs, (Some(heap), index)))).collect();
        *key_slot_access = slot_access.map(|access| {
            let SlotAccess { heap, slots, unlisted, raw_write, index: _ } = access;
            SlotAccessKey {
                heap: *heap,
                unlisted: unlisted.clone(),
                raw_write: *raw_write,
                slots: slots.iter().map(|(index, used)| (Self::number(&mut pairs, (Some(*heap), *index)), used.clone())).collect(),
            }
        });
        key_deferred.clear();
        for &(heap, index, twin, handle) in deferred {
            let number_index = Self::number(&mut pairs, (Some(heap), index));
            let number_twin = twin.map(|twin| Self::number(&mut pairs, (Some(heap), twin)));
            let (Ok(content), Ok(own)) = (read.deferred(DeferredSlot { heap, index, handle, twin }), read.own(handle)) else {
                return false;
            };
            key_deferred.push(DeferredContent { index: number_index, twin: number_twin, content, own });
        }
        heaps.clear();
        heaps.extend(pairs.iter().map(|&(heap, _)| heap));
        true
    }
}

impl Hash for ContentKey {
    /// The numbers, the index-free inputs and each read slot's entry
    /// (`gpu_va`, `metadata`): bins of one template whose contents differ
    /// hash apart, so one call's dictionary is not one bucket. The view
    /// facts and accesses are compared, not hashed.
    fn hash<H: Hasher>(&self, state: &mut H) {
        let ContentKey { base, heaps, heap_slots, binding_slots, windows, slot_access, deferred, view } = self;
        base.hash(state);
        heaps.hash(state);
        heap_slots.hash(state);
        binding_slots.hash(state);
        windows.hash(state);
        if let Some(SlotAccessKey { heap, unlisted: _, raw_write, slots }) = slot_access {
            (heap, raw_write).hash(state);
            slots.iter().for_each(|&(n, _)| n.hash(state));
        }
        deferred.iter().for_each(|d| (d.index, d.twin, d.content.map(|c| (c.0, c.1))).hash(state));
        view.iter().for_each(|c| c.map(|c| (c.0, c.1)).hash(state));
    }
}

/// What empties the memo when it moves: `provenance_epoch` and the
/// descriptor heap epoch, read before the collect they stamp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stamp {
    pub(crate) epoch: u64,
    pub(crate) heap_epoch: u64,
}

/// A multiply-rotate fold (FxHash): the keys are addresses and small
/// integers, and `RandomState` costs a seed per map.
#[derive(Default)]
pub(crate) struct Fold(u64);

impl Fold {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for Fold {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.add(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

/// Counts of one call, added to [`COUNTERS`] at [`Memo::end`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    /// Dispatches that asked the memo.
    pub(crate) checked: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) mismatches: u64,
    /// Entries made.
    pub(crate) distinct: u64,
    /// Times the stamp moved, by part.
    pub(crate) inval_epoch: u64,
    pub(crate) inval_heap_epoch: u64,
    /// Misses with no earlier key of the same program and pipeline.
    pub(crate) miss_new: u64,
    /// Misses whose key matches that earlier one: the stamp moved.
    pub(crate) miss_stamp: u64,
    /// Misses by each [`Input`] that differs from that earlier key.
    pub(crate) miss_by: [u64; Input::ALL.len()],
    /// `shadow`'s [`ContentKey`] dictionary: answers asked under a key
    /// seen at this stamp, those that differ from the first answer of
    /// that key, keys made, and dispatches with no key (a read missed).
    pub(crate) ckey_hits: u64,
    pub(crate) ckey_mismatches: u64,
    pub(crate) ckey_distinct: u64,
    pub(crate) ckey_skipped: u64,
}

/// The memo of one call: the answer of each key seen at the current stamp.
pub(crate) struct Memo<V> {
    stamp: Option<Stamp>,
    entries: HashMap<WritesKey, V, BuildHasherDefault<Fold>>,
    /// The last key that missed, by (program, pipeline): miss reasons.
    last: HashMap<(usize, usize), WritesKey, BuildHasherDefault<Fold>>,
    /// The key being asked: filled in place, no allocation once warm.
    key: WritesKey,
    /// `shadow`: the first answer of each [`ContentKey`] at the current stamp.
    content: HashMap<ContentKey, V, BuildHasherDefault<Fold>>,
    /// The content key of the dispatch being asked, when [`Self::fill_content`] made one.
    ckey: ContentKey,
    ckey_made: bool,
    tally: Tally,
}

impl<V> Default for Memo<V> {
    fn default() -> Self {
        Self {
            stamp: None,
            entries: HashMap::default(),
            last: HashMap::default(),
            key: WritesKey::default(),
            content: HashMap::default(),
            ckey: ContentKey::default(),
            ckey_made: false,
            tally: Tally::default(),
        }
    }
}

impl<V: Clone> Memo<V> {
    /// A new call: no answer of an earlier one counts (its `Arc` addresses
    /// may name other objects now).
    pub(crate) fn begin(&mut self) {
        self.entries.clear();
        self.last.clear();
        self.content.clear();
        self.ckey_made = false;
        self.stamp = None;
        self.tally = Tally::default();
    }

    /// The key the next [`Self::get_or_collect`] asks for.
    pub(crate) fn key_mut(&mut self) -> &mut WritesKey {
        &mut self.key
    }

    /// `shadow`: the content key of the dispatch whose [`Self::key_mut`] is
    /// filled, its slots read through `read` (no key when a read misses).
    /// The next [`Self::get_or_collect`] checks its fresh answer under it.
    pub(crate) fn fill_content(&mut self, slot_access: Option<&SlotAccess>, read: &impl SlotRead) {
        self.ckey_made = self.ckey.fill(&self.key, slot_access, read);
    }

    /// `shadow`: `answer`, a fresh collect's, against the first answer of
    /// the dispatch's content key (none kept: `answer` is). Only counts.
    fn check_content(&mut self, answer: &V, same: impl FnOnce(&V, &V) -> bool) {
        if !std::mem::take(&mut self.ckey_made) {
            self.tally.ckey_skipped += 1;
            return;
        }
        match self.content.get(&self.ckey) {
            Some(first) => {
                self.tally.ckey_hits += 1;
                if !same(first, answer) {
                    self.tally.ckey_mismatches += 1;
                }
            }
            None => {
                self.tally.ckey_distinct += 1;
                self.content.insert(self.ckey.clone(), answer.clone());
            }
        }
    }

    /// Empties the memo when `stamp` is not the one its entries were made at.
    fn restamp(&mut self, stamp: Stamp) {
        let Some(old) = self.stamp.replace(stamp) else { return };
        if old.epoch != stamp.epoch {
            self.tally.inval_epoch += 1;
        }
        if old.heap_epoch != stamp.heap_epoch {
            self.tally.inval_heap_epoch += 1;
        }
        if old != stamp {
            self.entries.clear();
            self.content.clear();
        }
    }

    /// The answer for [`Self::key_mut`] at `stamp` (read before `fresh`
    /// could run). `1`: a cached one, else `fresh()` kept. `shadow`:
    /// `fresh()` always, compared by `same` with the cached one, kept when
    /// there is none, and checked under the content key
    /// ([`Self::fill_content`]).
    pub(crate) fn get_or_collect(
        &mut self, mode: Mode, stamp: Stamp, fresh: impl FnOnce() -> V, same: impl Fn(&V, &V) -> bool,
    ) -> Cow<'_, V> {
        self.restamp(stamp);
        self.tally.checked += 1;
        if self.entries.contains_key(&self.key) {
            self.tally.hits += 1;
            if mode == Mode::Shadow {
                let answer = fresh();
                if !same(&self.entries[&self.key], &answer) {
                    self.tally.mismatches += 1;
                }
                self.check_content(&answer, &same);
                return Cow::Owned(answer);
            }
            return Cow::Borrowed(&self.entries[&self.key]);
        }
        self.tally.misses += 1;
        self.note_miss();
        let answer = fresh();
        self.tally.distinct += 1;
        if mode == Mode::Shadow {
            self.check_content(&answer, &same);
        }
        Cow::Borrowed(self.entries.entry(self.key.clone()).or_insert(answer))
    }

    fn note_miss(&mut self) {
        let program = (self.key.shader, self.key.pso);
        match self.last.get_mut(&program) {
            None => {
                self.tally.miss_new += 1;
                self.last.insert(program, self.key.clone());
            }
            Some(last) => {
                let mut any = false;
                for (k, input) in Input::ALL.into_iter().enumerate() {
                    if !last.same_in(&self.key, input) {
                        self.tally.miss_by[k] += 1;
                        any = true;
                    }
                }
                if !any {
                    self.tally.miss_stamp += 1;
                }
                last.clone_from(&self.key);
            }
        }
    }

    /// This call's counts.
    #[cfg(test)]
    pub(crate) fn tally(&self) -> Tally {
        self.tally
    }

    /// The call is done: its counts go to [`COUNTERS`] under `mode`.
    pub(crate) fn end(&mut self, mode: Mode) {
        COUNTERS.add(&self.tally, mode);
    }
}

/// Lines of `[vm-rt-writes-memo]`: the first calls, then one per this many.
pub(crate) const LOG_EVERY: u64 = 256;

pub(crate) struct Counters {
    calls: AtomicU64,
    checked: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    mismatches: AtomicU64,
    distinct: AtomicU64,
    inval_epoch: AtomicU64,
    inval_heap_epoch: AtomicU64,
    miss_new: AtomicU64,
    miss_stamp: AtomicU64,
    miss_by: [AtomicU64; Input::ALL.len()],
    ckey_hits: AtomicU64,
    ckey_mismatches: AtomicU64,
    ckey_distinct: AtomicU64,
    ckey_skipped: AtomicU64,
}

pub(crate) static COUNTERS: Counters = Counters::new();

impl Counters {
    pub(crate) const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            checked: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            mismatches: AtomicU64::new(0),
            distinct: AtomicU64::new(0),
            inval_epoch: AtomicU64::new(0),
            inval_heap_epoch: AtomicU64::new(0),
            miss_new: AtomicU64::new(0),
            miss_stamp: AtomicU64::new(0),
            miss_by: [const { AtomicU64::new(0) }; Input::ALL.len()],
            ckey_hits: AtomicU64::new(0),
            ckey_mismatches: AtomicU64::new(0),
            ckey_distinct: AtomicU64::new(0),
            ckey_skipped: AtomicU64::new(0),
        }
    }

    pub(crate) fn add(&self, tally: &Tally, mode: Mode) {
        let add = |counter: &AtomicU64, value: u64| counter.fetch_add(value, Ordering::Relaxed) + value;
        let mismatches = add(&self.mismatches, tally.mismatches);
        if tally.mismatches != 0 && mismatches == tally.mismatches {
            tracing::warn!("[vm-rt-writes-memo] shadow mismatch: a cached ray-resolve write set differs from a fresh collect");
        }
        add(&self.checked, tally.checked);
        add(&self.hits, tally.hits);
        add(&self.misses, tally.misses);
        add(&self.distinct, tally.distinct);
        add(&self.inval_epoch, tally.inval_epoch);
        add(&self.inval_heap_epoch, tally.inval_heap_epoch);
        add(&self.miss_new, tally.miss_new);
        add(&self.miss_stamp, tally.miss_stamp);
        for (counter, &value) in self.miss_by.iter().zip(&tally.miss_by) {
            add(counter, value);
        }
        let ckey_mismatches = add(&self.ckey_mismatches, tally.ckey_mismatches);
        if tally.ckey_mismatches != 0 && ckey_mismatches == tally.ckey_mismatches {
            tracing::warn!("[vm-rt-writes-memo] shadow content key mismatch: two dispatches of one content key collect different write sets");
        }
        add(&self.ckey_hits, tally.ckey_hits);
        add(&self.ckey_distinct, tally.ckey_distinct);
        add(&self.ckey_skipped, tally.ckey_skipped);
        let calls = add(&self.calls, 1);
        if (calls.is_power_of_two() && calls <= LOG_EVERY) || calls % LOG_EVERY == 0 {
            tracing::info!("[vm-rt-writes-memo] {}", self.line(mode));
        }
    }

    /// The totals as one `[vm-rt-writes-memo]` line.
    pub(crate) fn line(&self, mode: Mode) -> String {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let mut line = format!(
            "mode={} calls={} checked={} hits={} misses={} mismatches={} distinct={} inval_epoch={} inval_heap_epoch={} miss_new={} miss_stamp={}",
            match mode {
                Mode::Off => "off",
                Mode::Shadow => "shadow",
                Mode::On => "1",
            },
            load(&self.calls),
            load(&self.checked),
            load(&self.hits),
            load(&self.misses),
            load(&self.mismatches),
            load(&self.distinct),
            load(&self.inval_epoch),
            load(&self.inval_heap_epoch),
            load(&self.miss_new),
            load(&self.miss_stamp),
        );
        for (input, counter) in Input::ALL.iter().zip(&self.miss_by) {
            let _ = write!(line, " miss_{}={}", input.name(), load(counter));
        }
        if mode == Mode::Shadow {
            let _ = write!(
                line,
                " ckey_hits={} ckey_mismatches={} ckey_distinct={} ckey_skipped={}",
                load(&self.ckey_hits),
                load(&self.ckey_mismatches),
                load(&self.ckey_distinct),
                load(&self.ckey_skipped),
            );
        }
        line
    }
}

/// `shadow`'s comparison of a cached answer with a fresh one: the write
/// list (`listed`) and what the collect says besides it
/// (`ResolveWrites::observed`). The collect itself is not compared: the
/// cached one keeps the first bin's indirect argument reads, which no
/// consumer of a write set reads.
pub(crate) fn same_answer<L: PartialEq, O: PartialEq>(memo: (&L, O), fresh: (&L, O)) -> bool {
    memo.0 == fresh.0 && memo.1 == fresh.1
}

#[cfg(windows)]
pub(super) use live::begin;

/// The wiring into `compute_batch_accesses`.
#[cfg(windows)]
mod live {
    use std::cell::Cell;
    use std::sync::Arc;

    use super::super::metal::{ComputeGrid, MetalBackend, MetalCmd};
    use super::super::metal_ccs_hazards::{self, Locked, Miss, ResolveWrites, Source, ViewFacts, WriteFence};
    use super::super::metal_const_window::{Entries, StageWindows, WindowBinding};
    use super::super::metal_submit_plan::{DeferredSlot, IndirectMemoryRange, RtResolveExact, WriteList};
    use super::{Memo, Mode, RootKey, SlotContent, SlotRead, Stamp, WritesKey, mode};

    /// A collect and its `listed` answer.
    type Collected = (ResolveWrites, Result<Vec<IndirectMemoryRange>, WriteFence>);

    thread_local! {
        /// The memo's storage, kept across calls on this thread.
        static MEMO: Cell<Option<Box<Memo<Collected>>>> = const { Cell::new(None) };
    }

    /// The memo of one `compute_batch_accesses` call.
    pub(in crate::backend) struct Scope {
        mode: Mode,
        memo: Option<Box<Memo<Collected>>>,
    }

    /// The memo for a call whose write list is `list`: `None` with the
    /// switch off (one flag check) or for any list but the ray-resolve one.
    pub(in crate::backend) fn begin(list: WriteList) -> Option<Scope> {
        let mode = mode();
        if mode == Mode::Off || list != WriteList::Ray(RtResolveExact::On) {
            return None;
        }
        let mut memo = MEMO.with(Cell::take).unwrap_or_default();
        memo.begin();
        Some(Scope { mode, memo: Some(memo) })
    }

    impl Drop for Scope {
        fn drop(&mut self) {
            if let Some(mut memo) = self.memo.take() {
                memo.end(self.mode);
                MEMO.with(|cell| cell.set(Some(memo)));
            }
        }
    }

    impl Scope {
        /// `cmd`'s write set as `collect_writes` + `listed` give it, handed
        /// to `then` with the collect it came from.
        pub(in crate::backend) fn listed<R>(
            &mut self, backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries,
            then: impl FnOnce(&ResolveWrites, Result<Vec<IndirectMemoryRange>, WriteFence>) -> R,
        ) -> R {
            let memo = self.memo.as_mut().expect("the memo is held until the scope drops");
            fill(memo.key_mut(), cmd);
            let stamp = Stamp {
                epoch: super::super::metal_compute_encode_v2::provenance_epoch(),
                heap_epoch: backend.heap_epoch.load(std::sync::atomic::Ordering::Acquire),
            };
            if self.mode == Mode::Shadow {
                // The slots the probes read, through their own source, one
                // heaps hold of its own (released before the collect).
                let probe = backend.slot_probe();
                memo.fill_content(cmd.slot_access.as_deref(), &Probes(&Locked::new(&probe, cmd)));
            }
            let fresh = || {
                let access = metal_ccs_hazards::collect_writes(backend, cmd, windows);
                let writes = access.listed(|gpu, title| backend.sole_gpu_name(gpu, title));
                (access, writes)
            };
            let got = memo.get_or_collect(self.mode, stamp, fresh, |memo, fresh| {
                super::same_answer((&memo.1, memo.0.observed()), (&fresh.1, fresh.0.observed()))
            });
            then(&got.0, got.1.clone())
        }
    }

    /// The probes' `Source` as [`SlotRead`]: a miss (none under the lock)
    /// is no answer.
    struct Probes<'s, S>(&'s S);

    impl<S: Source> Probes<'_, S> {
        fn answered<T>(&self, read: Result<T, Miss>) -> Result<T, ()> {
            match read {
                Ok(read) if !self.0.missed_lockfree() => Ok(read),
                Ok(_) | Err(Miss::Lock) => Err(()),
            }
        }
    }

    impl<S: Source> SlotRead for Probes<'_, S> {
        fn view_slot(&self, index: u32) -> Result<Option<SlotContent>, ()> {
            self.answered(self.0.view_slot(index))
        }

        fn deferred(&self, slot: DeferredSlot) -> Result<Option<SlotContent>, ()> {
            self.answered(self.0.deferred(slot))
        }

        fn own(&self, handle: u64) -> Result<Option<ViewFacts>, ()> {
            self.answered(Ok(crate::descriptor::record_key(handle).and_then(|key| self.0.record(key))))
        }
    }

    /// `key` := what `collect_writes` and `listed` read of `cmd`. Every
    /// field of `MetalCmd`, of the key and of the parts read is named, so a
    /// field added to either breaks this build until it is keyed here or
    /// said unread.
    fn fill(key: &mut WritesKey, cmd: &MetalCmd) {
        let MetalCmd {
            pso,
            heap,
            heap_slots,
            deferred_slots,
            grid,
            tables,
            shader,
            guest_roots,
            const_windows,
            slot_access,
            binding_slots,
            // Not read by `collect_writes` (`Scope::Writes`) nor by `listed`:
            // root constants live in `top`, the collect reads offsets of
            // `pso.top_level` alone.
            sampler_heap: _,
            top: _,
            ambient: _,
            depth_images: _,
            trace_uavs: _,
            indirect_writes: _,
            // Read in `Scope::All` alone.
            resolve_slots: _,
            // Writes only the probe's own records.
            rt_probe: _,
            // Only residency, never a write.
            rt_uses: _,
            barrier_access: _,
            census_info: _,
        } = cmd;
        let WritesKey {
            shader: key_shader,
            pso: key_pso,
            slot_access: key_slot_access,
            heap: key_heap,
            summary_set,
            translated,
            heap_access_set,
            args_in_bounds,
            heap_slots: key_heap_slots,
            binding_slots: key_binding_slots,
            deferred,
            roots,
            tables: key_tables,
            windows,
        } = key;
        *key_shader = Arc::as_ptr(shader) as usize;
        *key_pso = Arc::as_ptr(pso) as usize;
        *key_slot_access = slot_access.as_ref().map_or(0, |s| Arc::as_ptr(s) as usize);
        *key_heap = heap.as_ref().map_or(0, |h| Arc::as_ptr(h) as usize);
        *summary_set = shader.access_summary.get().is_some();
        *translated = shader.translated().is_some();
        *heap_access_set = shader.heap_access.get().is_some();
        *args_in_bounds = match grid {
            ComputeGrid::Direct(_) => true,
            ComputeGrid::Indirect(args) => metal_ccs_hazards::indirect_reads(args, false).write_fence().is_none(),
        };
        WritesKey::copy_slots(key_heap_slots, heap_slots.as_deref());
        WritesKey::copy_slots(key_binding_slots, binding_slots.as_deref());
        deferred.clear();
        deferred.extend(deferred_slots.iter().map(|&DeferredSlot { heap, index, handle, twin }| (heap, index, twin, handle)));
        roots.clear();
        roots.extend(guest_roots.iter().map(|root| {
            let (va, extent, at, table, buffer) = root.trace_binding();
            RootKey { at, va, extent, table, gpu_address: buffer.gpu_address, len: buffer.len, guest_window: buffer.guest_window }
        }));
        key_tables.clear();
        key_tables.extend(tables.iter().map(|(offset, entry)| (*offset, entry.gpu_va, entry.metadata)));
        // `word_at`, `rows_at`, a window's `at`, `bit`, `bytes`: `Scope::All` alone.
        let StageWindows { word_at: _, windows: bindings, rows_at: _ } = const_windows;
        windows.clear();
        windows.extend(bindings.iter().map(|&WindowBinding { at: _, bit: _, bytes: _, slot }| slot));
    }
}

#[cfg(test)]
#[path = "metal_rt_writes_memo_tests.rs"]
mod tests;
