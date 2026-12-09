//! Ordinary buffer slots prepared off the submit thread
//! (`VICTORY_METAL_PREPARE_ORDINARY=0|shadow|1`, `1` by default (unset or empty);
//! Option B of `ergo-wave/d-veha5-gpu/ASTRA-SYNC-HEAP-L2-DESIGN.md`).
//!
//! The `metal-refresh-ahead` helper already runs the pure pass over each
//! queued packet list's slots and leaves the rest (`PurePass::rest`) to the
//! submit thread. With this switch on, after it lets the heaps lock go it
//! describes those rest slots: for each (heap, slot, full source handle)
//! and the record key it captured, the title range the view reads
//! ([`Recipe`]: title address, checked and clamped byte length, view-table
//! words), read under the views lock only ([`project`]). The descriptions
//! go into one immutable [`PreparedBatch`], published once into the
//! [`Cell`] the packet list's Metal segments carry to `submit_ops`.
//!
//! At the boundary, the ordinary remainder looks a miss up by heap, slot,
//! full handle and its current key ([`PreparedBatch::lookup`]): never by
//! destination alone, so an earlier segment's or another offset's answer
//! cannot be taken. A description never carries a GPU address. The submit
//! thread binds it through the hit-only part of `descriptor_window` (hole
//! check, then this boundary's fast-window hit over a stable non-pool,
//! non-guest wrapper); any other outcome takes the full writer.
//!
//! The write itself: a changed plain buffer entry over a slot whose old
//! state is exactly an earlier ordinary plain buffer write ([`check`]) takes
//! the specialized transition ([`apply`] plus the entry and view-table
//! words); every other slot takes the full writer (`finish_write_record`,
//! with its same-entry logic).
//!
//! `VICTORY_METAL_PREPARE_ORDINARY_V2` (only with the mode not `off`;
//! [`V2`], both parts on by default, `0` for the 78a1edca behavior):
//! - `apply` (B-apply, M6 design §3.2): the admission is
//!   [`check_absolute`]: any old entry that is not a texture's (null, plain
//!   or typed buffer) whose side tables hold no state the full writer would
//!   change other than the three reverse indices, which [`apply`] writes
//!   absolutely. Pool ranges, guest/GPU memberships and the sticky
//!   `pool_marked` bit no longer refuse; `pool_marked` is left as the full
//!   writer leaves it (untouched).
//! - `thread` (B-thread, §3.1): the helper hands each batch's rest to one
//!   describe worker ([`DescribeWorker`]) through a bounded queue
//!   (`try_send`, a full queue drops the part, counted) instead of
//!   describing it between its pool batches. The worker takes only the
//!   views lock, never the heaps lock, and reads only the records handed
//!   over.
//!
//! - `0` or `off` (or anything unknown): nothing here runs; no cell is made.
//! - `shadow`: descriptions are made and looked up; the full writer runs
//!   once per miss and its result is compared with [`predict`] on the
//!   state copied before it ([`compare`]); nothing prepared is written.
//! - `1` or `on` (also unset or empty): matched descriptions are used as above.
//!
//! Counters are process atomics; with the mode not `off` a summary goes
//! to the log every [`SUMMARY_EVERY`] boundaries, and the first
//! [`WARN_FIRST`] shadow mismatches to `tracing::warn!`.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

use super::metal_views::{Clamp, NoRange, Request, buffer_request};
use super::metal_pending_fast::SlotSnapshot;
use super::metal_pure_slots::PoolRanges;
use super::metal_retire::GuestSlots;
use crate::descriptor::View;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

pub(crate) fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// The parts of `VICTORY_METAL_PREPARE_ORDINARY_V2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct V2 {
    /// B-apply: [`check_absolute`] admits (else [`check`]).
    pub(crate) apply: bool,
    /// B-thread: the rest is described on the describe worker.
    pub(crate) thread: bool,
}

/// A value of `VICTORY_METAL_PREPARE_ORDINARY_V2`: unset, `1` or `on`:
/// both parts; `0` or `off`: neither; `apply` or `thread`: that part
/// alone. `None` if not understood.
pub(crate) fn parse_v2(value: Option<&str>) -> Option<V2> {
    Some(match value.map(str::trim) {
        None | Some("1" | "on") => V2 { apply: true, thread: true },
        Some("0" | "off") => V2 { apply: false, thread: false },
        Some("apply") => V2 { apply: true, thread: false },
        Some("thread") => V2 { apply: false, thread: true },
        Some(_) => return None,
    })
}

/// `VICTORY_METAL_PREPARE_ORDINARY_V2`, read once (an unknown value: both parts).
pub(crate) fn v2() -> V2 {
    static V2_PARTS: OnceLock<V2> = OnceLock::new();
    *V2_PARTS.get_or_init(|| {
        let value = std::env::var("VICTORY_METAL_PREPARE_ORDINARY_V2").ok();
        let parts = parse_v2(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = value.as_deref().unwrap_or_default(),
                "VICTORY_METAL_PREPARE_ORDINARY_V2 not understood (0, 1, apply, thread): both parts on");
            V2 { apply: true, thread: true }
        });
        if mode() != Mode::Off {
            tracing::info!(apply = parts.apply, thread = parts.thread,
                "Metal: prepared ordinary slots, absolute apply and describe worker (VICTORY_METAL_PREPARE_ORDINARY_V2)");
        }
        parts
    })
}

/// `VICTORY_METAL_PREPARE_ORDINARY`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_METAL_PREPARE_ORDINARY").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, max_entries = MAX_ENTRIES,
                "Metal: ordinary buffer slots prepared by the refresh-ahead helper (VICTORY_METAL_PREPARE_ORDINARY)");
        }
        mode
    })
}

/// What a buffer view reads of title memory, as the helper found it
/// for one record key. Never a GPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Recipe {
    /// The title address of the view's first byte.
    pub(crate) va: u64,
    /// The bytes it reads (nonzero; `va + bytes` does not wrap).
    pub(crate) bytes: u64,
    /// The view-table words: title address, stride and kind (`table_entry`).
    pub(crate) table: (u64, u32),
    /// The window was cut to its buffer (`picture` counts it at use).
    pub(crate) cut: bool,
    /// An unordered view (`metal_dual_name` site of the bind).
    pub(crate) uav: bool,
    /// Typed views are bound only through the canonical typed-entry cache.
    pub(crate) format: Option<u32>,
}

impl Recipe {
    /// The remap index range the full writer records for a stable window.
    pub(crate) fn guest_range(&self) -> (u64, u64) {
        (self.va, self.va + self.bytes)
    }
}

/// Why a view gets no description: the full writer handles it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A texture, sampler, placed texture or a view with a sampled alias.
    Texture,
    /// A typed buffer view (texture buffer view of the range).
    Typed,
    /// The entry is null (empty or past its buffer).
    Null,
    /// An unordered view with a counter resource.
    Counter,
    /// An unreadable description, or a range that wraps.
    Unreadable,
}

/// The description of `view`. `named` is what `metal_heap::view_buffer`
/// answered, `sampled` its sampled alias address and `table` its
/// view-table words, all read with the view under the views lock: nothing
/// here reads a resource. `clamp`: `VICTORY_RAW_VIEW_CLAMP`.
pub(crate) fn project(view: &View, named: Option<(u64, u64)>, sampled: Option<u64>, table: (u64, u32), clamp: bool)
    -> Result<Recipe, Refusal> {
    project_for(view, named, sampled, table, clamp, false)
}

/// The same description, optionally retaining the typed request's format.
pub(crate) fn project_for(view: &View, named: Option<(u64, u64)>, sampled: Option<u64>, table: (u64, u32), clamp: bool,
    typed: bool) -> Result<Recipe, Refusal> {
    if sampled.is_some() {
        return Err(Refusal::Texture);
    }
    let uav = match view {
        View::Constant(..) | View::Shader(..) => false,
        View::Unordered(_, counter, _) if *counter != 0 => return Err(Refusal::Counter),
        View::Unordered(..) => true,
        View::Placed(_, _, desc) if desc[1] != 1 => return Err(Refusal::Texture),
        View::Placed(unordered, ..) => *unordered,
        View::Sampler(_) | View::ConsoleSampler(_) => return Err(Refusal::Texture),
    };
    let (request, clamped) = buffer_request(view, named, clamp);
    match request {
        Ok(Request::Range { va, bytes }) if va.checked_add(bytes).is_some() =>
            Ok(Recipe { va, bytes, table, cut: clamped == Clamp::Cut, uav, format: None }),
        Err(NoRange::Typed { va, bytes, format }) if typed && bytes != 0 && va.checked_add(bytes).is_some() =>
            Ok(Recipe { va, bytes, table, cut: clamped == Clamp::Cut, uav, format: Some(format) }),
        Ok(Request::Range { .. }) | Err(NoRange::Unreadable) => Err(Refusal::Unreadable),
        Ok(Request::Null) => Err(Refusal::Null),
        Err(NoRange::Typed { .. }) => Err(Refusal::Typed),
        Err(NoRange::NotYet) => Err(Refusal::Texture),
    }
}

/// A slot a queued command reads: title heap, slot index, full source
/// handle (with its offset).
pub(crate) type Source = (usize, u32, u64);

/// Most descriptions one batch holds; the rest of a list goes unprepared.
pub(crate) const MAX_ENTRIES: usize = 8192;

/// The helper's descriptions for one queued packet list, immutable once
/// published.
#[derive(Debug, Default)]
pub(crate) struct PreparedBatch {
    entries: crate::fx::Map<Source, ([u32; 2], Result<Recipe, Refusal>)>,
    /// Some slots were left out ([`MAX_ENTRIES`]).
    partial: bool,
}

/// What a batch has for one miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    Recipe(Recipe),
    Refused(Refusal),
    /// The slot and handle were described for another record key.
    KeyChanged,
    Absent,
}

impl PreparedBatch {
    /// The description for exactly this heap, slot, full handle and key.
    pub(crate) fn lookup(&self, source: Source, key: [u32; 2]) -> Found {
        match self.entries.get(&source) {
            None => Found::Absent,
            Some(&(captured, _)) if captured != key => Found::KeyChanged,
            Some(&(_, Ok(recipe))) => Found::Recipe(recipe),
            Some(&(_, Err(why))) => Found::Refused(why),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn partial(&self) -> bool {
        self.partial
    }
}

/// The batch being filled on the helper thread.
#[derive(Default)]
pub(crate) struct Builder(PreparedBatch);

impl Builder {
    /// Adds the description of `source` for record `key`; false once full.
    /// A repeated source keeps its last description.
    pub(crate) fn add(&mut self, source: Source, key: [u32; 2], described: Result<Recipe, Refusal>) -> bool {
        let batch = &mut self.0;
        if batch.entries.len() >= MAX_ENTRIES && !batch.entries.contains_key(&source) {
            batch.partial = true;
            return false;
        }
        count(match described {
            Ok(_) => Count::Offered,
            Err(Refusal::Typed) => Count::RefusedTyped,
            Err(Refusal::Texture) => Count::RefusedTexture,
            Err(Refusal::Null) => Count::RefusedNull,
            Err(Refusal::Counter) => Count::RefusedCounter,
            Err(Refusal::Unreadable) => Count::RefusedUnreadable,
        }, 1);
        batch.entries.insert(source, (key, described));
        true
    }

    /// Nothing described yet (an empty batch is not published).
    pub(crate) fn is_empty(&self) -> bool {
        self.0.entries.is_empty()
    }

    /// Publishes the batch, complete or partial, once: a second publication
    /// into the same cell is dropped.
    pub(crate) fn publish(self, cell: &OnceLock<PreparedBatch>) {
        if self.0.partial { count(Count::Truncated, 1); }
        if cell.set(self.0).is_err() { count(Count::Republished, 1); }
    }

    #[cfg(test)]
    pub(crate) fn finish(self) -> PreparedBatch {
        self.0
    }
}

/// One queued packet list's answers, carried with its Metal segments.
pub(crate) type Cell = Arc<OnceLock<PreparedBatch>>;

/// A new cell for a list queued now, unless the switch is off.
pub(crate) fn new_cell() -> Option<Cell> {
    (mode() != Mode::Off).then(|| Arc::new(OnceLock::new()))
}

/// At a boundary segment: its batch, without waiting (`None`: none was
/// offered, or the helper has not published it yet).
pub(crate) fn ready(cell: Option<&Cell>) -> Option<&PreparedBatch> {
    let cell = cell?;
    let batch = cell.get();
    count(if batch.is_some() { Count::Ready } else { Count::Late }, 1);
    batch
}

/// What the submit thread is about to write for a matched description:
/// the record key, the entry, the remap range and, with view tables, the
/// `(address, stride, min_lod_word)` they get.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Write {
    pub(crate) key: [u32; 2],
    pub(crate) entry: [u64; 3],
    pub(crate) guest_range: (u64, u64),
    pub(crate) tables: Option<(u64, u32, u32)>,
}

/// Why a matched slot takes the full writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// The old or new entry is not a plain buffer (null, texture, typed).
    NotPlain,
    /// The old state is not exactly an earlier ordinary plain buffer write:
    /// guest/GPU memberships, pool ownership, sampled alias, texture
    /// record, provisional/token, retry/eviction, depth or writeback.
    OldState,
}

/// The specialized transition for one slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub(crate) key: [u32; 2],
    pub(crate) entry: [u64; 3],
    pub(crate) guest_range: (u64, u64),
    pub(crate) gpu_range: (u64, u64),
    pub(crate) tables: Option<(u64, u32, u32)>,
    /// The entry changes (else the full writer's same-entry logic runs).
    pub(crate) changed: bool,
}

fn plain(entry: [u64; 3]) -> bool {
    entry[0] != 0 && entry[1] == 0
}

/// Every guard of the specialized plain buffer -> plain buffer write, on
/// the slot's state before any mutation.
///
/// The full writer (`finish_write_record`) for a clean plain buffer write
/// (key, no missing/provisional/denied resolution, no busy lock) does:
/// `provisional.update(None)`, `provisional_tokens.remove`,
/// `evicted_slots.remove`, `texture_retries.clear`,
/// `aliases.record(key, None)`, `texture_keys.rewrite(key, old_tex, false)`,
/// `texture_cells.replace(old_tex, None)`, depth/writeback view removal: all
/// no-ops when the old state is an ordinary plain buffer write, which this
/// checks; and `guest_slots.update((range, key))`, `pool_ranges.set(None)`,
/// `gpu_slots.update(((gpu, gpu + 1), key))`, the min-LOD word and the
/// entry, which [`apply`] and the caller do.
pub(crate) fn check(before: &SlotSnapshot, write: &Write) -> Result<Plan, Skip> {
    if !plain(write.entry) || !plain(before.entry) {
        return Err(Skip::NotPlain);
    }
    let old_gpu = (before.entry[0], before.entry[0].saturating_add(1));
    let memberships = before.gpu_range == Some(old_gpu)
        && before.gpu_key.is_some()
        && before.guest_range.is_some()
        && before.guest_key == before.gpu_key;
    if !memberships
        || before.pool_range.is_some()
        || before.pool_key.is_some()
        || before.pool_marked
        || before.alias.is_some()
        || before.texture_key.is_some()
        || before.provisional.is_some()
        || before.has_provisional_token
        || before.evicted.is_some()
        || before.texture_retry.is_some()
        || before.has_depth_view
        || before.has_writeback_view
    {
        return Err(Skip::OldState);
    }
    Ok(plan_of(before, write))
}

/// The transition `write` makes over `before`, unguarded (the checks'
/// common tail; tests build mutants from it).
pub(crate) fn plan_of(before: &SlotSnapshot, write: &Write) -> Plan {
    Plan {
        key: write.key,
        entry: write.entry,
        guest_range: write.guest_range,
        gpu_range: (write.entry[0], write.entry[0].saturating_add(1)),
        tables: write.tables,
        changed: before.entry != write.entry,
    }
}

/// B-apply (`VICTORY_METAL_PREPARE_ORDINARY_V2`): the admission when
/// [`apply`] writes the reverse indices absolutely. For a buffer-like new
/// entry with a key and a clean resolution the full writer
/// (`finish_write_record`) does `guest_slots.update((range, key))`,
/// `pool_ranges.set(None)`, `gpu_slots.update(((gpu, gpu + 1), key))`
/// whatever they held ([`apply`] does the same), never reads or writes
/// `pool_marked`, and otherwise: `provisional.update(None)`,
/// `provisional_tokens.remove`, `evicted_slots.remove`,
/// `texture_retries.clear`, `aliases.record(key, None)`,
/// `texture_keys.rewrite(key, texture_id(old), false)`,
/// `texture_cells.replace(texture_id(old), None)` and depth/writeback view
/// removal, all no-ops exactly when the old entry is not a texture's and
/// none of that state is there ([`real_state`]), which this checks. The
/// entry itself is written with `write_live_entry`, which leaves the bytes
/// a plain store over a null entry leaves. So the old entry may be null,
/// plain or typed, with any pool range, membership or mark.
pub(crate) fn check_absolute(before: &SlotSnapshot, write: &Write) -> Result<Plan, Skip> {
    if write.entry[0] == 0 || texture_entry(before.entry) {
        return Err(Skip::NotPlain);
    }
    if real_state(before) {
        return Err(Skip::OldState);
    }
    Ok(plan_of(before, write))
}

/// The admission in force: [`check_absolute`] with B-apply on, else [`check`].
pub(crate) fn admit(before: &SlotSnapshot, write: &Write) -> Result<Plan, Skip> {
    if v2().apply { check_absolute(before, write) } else { check(before, write) }
}

/// A texture view's entry (`texture_id(old).is_some()` in the full writer).
fn texture_entry(entry: [u64; 3]) -> bool {
    entry[0] == 0 && entry[1] != 0
}

/// Side-table state no ordinary plain buffer write leaves behind: a
/// provisional resolution or its token, a sampled alias, a texture record,
/// a depth or writeback view, a queued eviction or texture retry.
fn real_state(before: &SlotSnapshot) -> bool {
    before.provisional.is_some()
        || before.has_provisional_token
        || before.alias.is_some()
        || before.texture_key.is_some()
        || before.has_depth_view
        || before.has_writeback_view
        || before.evicted.is_some()
        || before.texture_retry.is_some()
}

/// The first reason [`check`] refused `write` over `before` (counted with
/// [`Count::DirtyOld`]), most structural first: an old texture entry, real
/// side-table state (or a new entry that is not a buffer), an old null or
/// typed entry, a pool range record, guest/GPU memberships that are not
/// exactly the old entry's, and last a sticky `pool_marked` bit alone.
pub(crate) fn dirty_reason(before: &SlotSnapshot, write: &Write) -> Count {
    let old = before.entry;
    if texture_entry(old) {
        return Count::DirtyTextureOld;
    }
    if write.entry[0] == 0 || real_state(before) {
        return Count::DirtyRealState;
    }
    if old[0] == 0 {
        return Count::DirtyNullOld;
    }
    if old[1] != 0 {
        return Count::DirtyTypedOld;
    }
    if before.pool_range.is_some() || before.pool_key.is_some() {
        return Count::DirtyPoolRange;
    }
    let old_gpu = (old[0], old[0].saturating_add(1));
    let memberships = before.gpu_range == Some(old_gpu)
        && before.gpu_key.is_some()
        && before.guest_range.is_some()
        && before.guest_key == before.gpu_key;
    if !memberships {
        return Count::DirtyMembership;
    }
    if before.pool_marked {
        return Count::DirtyMarkedOnly;
    }
    // Only a new entry that is buffer-like but typed is left.
    Count::DirtyRealState
}

/// The slot state the full writer leaves for a slot [`check`] or
/// [`check_absolute`] admitted: `pool_marked` and every guarded field as
/// before.
pub(crate) fn predict(before: &SlotSnapshot, plan: &Plan) -> SlotSnapshot {
    let mut expected = *before;
    expected.entry = plan.entry;
    if let Some((address, stride, min_lod_word)) = plan.tables {
        expected.table_address = address;
        expected.table_stride = stride;
        expected.table_min_lod_word = min_lod_word;
    }
    expected.guest_range = Some(plan.guest_range);
    expected.guest_key = Some(plan.key);
    expected.pool_range = None;
    expected.pool_key = None;
    expected.gpu_range = Some(plan.gpu_range);
    expected.gpu_key = Some(plan.key);
    expected
}

/// The reverse-indexed side tables the specialized write updates.
pub(super) struct Tables<'a> {
    pub(super) guest_slots: &'a mut GuestSlots,
    pub(super) gpu_slots: &'a mut GuestSlots,
    pub(super) pool_ranges: &'a mut PoolRanges,
}

/// The side-table part of the specialized write, as the full writer does
/// it: the guest and GPU reverse indices move to the new range and key.
/// The caller invalidates the stamp first, then writes the view-table
/// words and the entry.
pub(super) fn apply(tables: &mut Tables<'_>, index: u32, plan: &Plan) {
    tables.guest_slots.update(index, Some((plan.guest_range, plan.key)));
    tables.pool_ranges.set(index, None);
    tables.gpu_slots.update(index, Some((plan.gpu_range, plan.key)));
}

/// How the full writer's `descriptor_window` answered (shadow): only a
/// clean fast-window hit is what `1` would have used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Seen {
    /// It did not run (a cached or dead record).
    #[default]
    None,
    /// A hole awaiting a remap.
    Hole,
    /// A fast-window hit; `clean`: neither a pool nor a guest wrapper.
    Fast { clean: bool },
    /// The slow path (provenance, binding).
    Slow,
}

/// The counter for a full writer's window outcome other than a clean hit.
pub(crate) fn seen_miss(seen: Seen) -> Option<Count> {
    match seen {
        Seen::Fast { clean: true } => None,
        Seen::Hole | Seen::Slow => Some(Count::Nonresident),
        Seen::Fast { clean: false } | Seen::None => Some(Count::Unstable),
    }
}

/// Shadow: the full writer left `actual`; the prediction from the state
/// copied before it was `expected`; `scope_ok`: its stamp scope is the
/// window range that covers the description. False on a mismatch.
pub(crate) fn compare(heap: usize, index: u32, expected: &SlotSnapshot, actual: &SlotSnapshot, scope_ok: bool) -> bool {
    count(Count::Checked, 1);
    if expected == actual && scope_ok {
        return true;
    }
    count(Count::Mismatch, 1);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < WARN_FIRST {
        let diff = expected.diff_fields(actual);
        tracing::warn!(heap = format_args!("{heap:#x}"), slot = index, ?diff, scope_ok, ?expected, ?actual,
            "prepare-ordinary shadow: the full writer left other state than predicted (VICTORY_METAL_PREPARE_ORDINARY)");
    }
    false
}

/// B-thread: one helper batch's rest for list `job`, handed to the
/// describe worker with the list's cell.
pub(crate) struct Part<T> {
    pub(crate) job: u64,
    pub(crate) rest: T,
    pub(crate) cell: Cell,
    /// The helper's last part for `job`: the batch is published after it.
    pub(crate) last: bool,
}

/// Parts the describe worker's queue holds; more are dropped.
pub(crate) const PARTS: usize = 64;
/// With no part for this long, the worker publishes what it has.
pub(crate) const IDLE_PUBLISH: Duration = Duration::from_millis(8);

/// Describes one part's rest into the list's batch; false once nothing
/// more is worth describing for the list (taken, or the batch is full).
pub(crate) type Describe<T> = fn(u64, T, &mut Builder) -> bool;

/// B-thread: one thread that describes the helper's rest parts in order.
/// It never blocks a sender ([`Self::offer`] is `try_send`), takes no
/// lock but what `describe` takes (the views lock), and publishes a list's
/// batch after its last part, when the next list's first part comes (a
/// dropped last part), or after [`IDLE_PUBLISH`] without parts. Dropping
/// it closes the queue and joins the thread, which publishes what it has
/// first; `stop` ends it at an idle tick (shutdown).
pub(crate) struct DescribeWorker<T: Send + 'static> {
    tx: Option<SyncSender<Part<T>>>,
    thread: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> DescribeWorker<T> {
    pub(crate) fn start(name: &str, describe: Describe<T>, stop: fn() -> bool) -> std::io::Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Part<T>>(PARTS);
        let thread = std::thread::Builder::new().name(name.to_owned()).spawn(move || describe_parts(&rx, describe, stop))?;
        Ok(Self { tx: Some(tx), thread: Some(thread) })
    }

    /// Queues `part` without waiting; false if it was dropped (counted).
    pub(crate) fn offer(&self, part: Part<T>) -> bool {
        let queued = self.tx.as_ref().is_some_and(|tx| match tx.try_send(part) {
            Ok(()) => true,
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
        });
        count(if queued { Count::DescribeQueued } else { Count::DescribeDropped }, 1);
        queued
    }

    #[cfg(test)]
    pub(crate) fn finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }
}

impl<T: Send + 'static> Drop for DescribeWorker<T> {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The list the worker is describing.
struct Open {
    job: u64,
    cell: Cell,
    builder: Builder,
    describing: bool,
}

fn publish_open(open: Option<Open>) {
    if let Some(open) = open && !open.builder.is_empty() {
        open.builder.publish(&open.cell);
    }
}

/// The describe worker's body.
fn describe_parts<T>(rx: &Receiver<Part<T>>, describe: Describe<T>, stop: fn() -> bool) {
    let mut open: Option<Open> = None;
    let fast = super::metal_refresh_ahead::refresh_fast();
    loop {
        match rx.recv_timeout(IDLE_PUBLISH) {
            Ok(Part { job, rest, cell, last }) => {
                // The previous list's last part was dropped: it is done.
                if open.as_ref().is_some_and(|open| open.job != job) {
                    publish_open(open.take());
                }
                let current = open.get_or_insert_with(|| Open { job, cell, builder: Builder::default(), describing: true });
                // Published already (an idle tick took an early part): the
                // cell keeps that batch, so later parts are not described.
                if current.describing && current.cell.get().is_some() {
                    current.describing = false;
                }
                if current.describing {
                    current.describing = describe(job, rest, &mut current.builder);
                }
                // A full batch cannot gain another description. Publish
                // immediately so a busy helper need not reach its last part
                // before the submit thread can take the completed prefix.
                if last || (fast && !current.describing && !current.builder.is_empty()) {
                    publish_open(open.take());
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if open.as_ref().is_some_and(|open| !open.builder.is_empty()) {
                    count(Count::DescribeIdlePublished, 1);
                }
                publish_open(open.take());
                if stop() { return; }
            }
            Err(RecvTimeoutError::Disconnected) => {
                publish_open(open.take());
                return;
            }
        }
    }
}

/// What the counters count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Count {
    /// Helper: descriptions published.
    Offered,
    RefusedTyped,
    RefusedTexture,
    RefusedNull,
    RefusedCounter,
    RefusedUnreadable,
    /// Helper: batches cut at [`MAX_ENTRIES`].
    Truncated,
    /// A batch published twice (dropped).
    Republished,
    /// Segments whose batch was not published yet when looked at.
    Late,
    /// Segments whose batch was there.
    Ready,
    /// Misses with a description for their exact source and key.
    Matched,
    /// Misses the batch has nothing for.
    Unmatched,
    /// Misses described for another key (rewritten, freed or reused).
    KeyChanged,
    /// Misses whose slot the pure pass owns (pool stamp).
    PureOwned,
    /// Misses described as typed views.
    Typed,
    /// Misses described with another refusal.
    Refused,
    /// The window was not a fast hit (hole, slow path).
    Nonresident,
    /// A pool or guest hit, a stale window, a cached record or a dead key.
    Unstable,
    /// Pins are on: nothing prepared is used.
    Pinned,
    /// Matched and bound, but the old state is not a clean ordinary write.
    DirtyOld,
    EligibleSame,
    EligibleChanged,
    /// Shadow comparisons, and those that differed.
    Checked,
    Mismatch,
    /// `1`: specialized writes, and matched binds that took the full writer.
    Committed,
    FullWriter,
    /// [`DirtyOld`](Self::DirtyOld) by its first reason ([`dirty_reason`]).
    DirtyMarkedOnly,
    DirtyPoolRange,
    DirtyMembership,
    DirtyNullOld,
    DirtyTypedOld,
    DirtyTextureOld,
    DirtyRealState,
    /// B-thread: parts queued for the describe worker, parts dropped
    /// (queue full or worker gone), and batches it published because no
    /// last part came within [`IDLE_PUBLISH`].
    DescribeQueued,
    DescribeDropped,
    DescribeIdlePublished,
}

const COUNTS: usize = Count::DescribeIdlePublished as usize + 1;
const NAMES: [&str; COUNTS] = [
    "offered", "refused_typed", "refused_texture", "refused_null", "refused_counter", "refused_unreadable",
    "truncated", "republished", "late", "ready", "matched", "unmatched", "key_changed", "pure_owned", "typed",
    "refused", "nonresident", "unstable", "pinned", "dirty_old", "eligible_same", "eligible_changed", "checked",
    "mismatch", "committed", "full_writer", "dirty_marked_only", "dirty_pool_range", "dirty_membership",
    "dirty_null_old", "dirty_typed_old", "dirty_texture_old", "dirty_real_state", "describe_queued",
    "describe_dropped", "describe_idle_published",
];
static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);
/// Boundaries between summaries.
pub(crate) const SUMMARY_EVERY: u64 = 2048;
/// Shadow mismatches logged one by one.
pub(crate) const WARN_FIRST: u64 = 8;

pub(crate) fn count(what: Count, n: u64) {
    if n != 0 { TOTALS[what as usize].fetch_add(n, Ordering::Relaxed); }
}

#[cfg(test)]
pub(crate) fn total(what: Count) -> u64 {
    TOTALS[what as usize].load(Ordering::Relaxed)
}

/// The totals as `name=value` pairs.
pub(crate) fn summary() -> String {
    use std::fmt::Write as _;
    let mut line = String::new();
    for (name, total) in NAMES.iter().zip(&TOTALS) {
        let _ = write!(line, "{}{name}={}", if line.is_empty() { "" } else { " " }, total.load(Ordering::Relaxed));
    }
    line
}

/// After a boundary that looked at a batch: every [`SUMMARY_EVERY`]th
/// logs the totals (never with the mode `off`).
pub(crate) fn note_boundary() {
    if mode() == Mode::Off { return; }
    if (BOUNDARIES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(SUMMARY_EVERY) {
        tracing::info!(mode = ?mode(), "prepare-ordinary totals: {}", summary());
    }
}

#[cfg(test)]
mod tests;
