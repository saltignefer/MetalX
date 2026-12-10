//! `VICTORY_METAL_FGRAPH_PROBE=off|all|<head16>[,<head16>…]`,
//! `VICTORY_METAL_FGRAPH_PROBE_JOIN=free|cb`,
//! `VICTORY_METAL_FGRAPH_PROBE_SYNC=off|args` and
//! `VICTORY_METAL_FGRAPH_PROBE_KEEP=off|default|min`: a ceiling measurement of
//! compute in direct lists on a second Metal queue (Resy, frame graph
//! multi-queue, 11.12, section 3; E9 / E9б, 09.12). Only for measuring: the
//! picture is not guaranteed.
//!
//! - `off` (unset, or a value it does not understand, with a warning):
//!   nothing changes. No queue, no event, no allocation; every hook is one
//!   load of [`active`].
//! - `all`, or a list of first-dispatch shader heads (16 hex digits): a
//!   compute pass of the submission encodes into a side command buffer on
//!   the second queue (`metal_async_queue::init_queue` makes it, its
//!   residency sets mirror the primary queue's), unless [`decide`] keeps it.
//!   The side buffer begins after the direct lane's last committed boundary
//!   and has its own fence pool and order event, so no `MTLFence` or event
//!   value of the direct buffer is used on the other queue.
//! - Every commit of a direct buffer first signals the probe event in the
//!   pending side buffer and commits it, then (by [`needs_join`]) encodes a
//!   wait for that value in the direct buffer before its end signal. The
//!   direct flight completes only after its side buffer (the completion
//!   worker waits for both), so a serial covers the passes moved out of it.
//!   A side buffer that cannot be committed, or that fails on the GPU, has
//!   its value signaled from the recovery queue, so no direct buffer hangs.
//! - One `[vm-fgraph-probe]` line a frame ([`Counts::line`]).
//!
//! Side buffers are committed through the same `MTLCommandBuffer commit`
//! unix call as every other buffer, which records them in `clock.bin`
//! (`vm_gpu_clock_commit`, queue pointer included): the second number of
//! the clock's `cbs=a+b` counts them, and matches `side_cbs`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Which compute passes the probe moves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Probe {
    Off,
    All,
    /// First-dispatch shader heads, lower case, 16 hex digits each.
    Heads(Vec<String>),
}

impl Probe {
    /// `None` (unset), `off` or `0`: off; `all`; or a comma list of heads.
    /// Anything else is an error naming the value (the caller warns, off).
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        let Some(value) = value.map(str::trim) else { return Ok(Self::Off) };
        match value.to_ascii_lowercase().as_str() {
            "" | "off" | "0" => return Ok(Self::Off),
            "all" => return Ok(Self::All),
            _ => {}
        }
        let mut heads = Vec::new();
        for token in value.split(',').map(str::trim).filter(|token| !token.is_empty()) {
            if token.len() != 16 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(value.to_owned());
            }
            heads.push(token.to_ascii_lowercase());
        }
        if heads.is_empty() { Err(value.to_owned()) } else { Ok(Self::Heads(heads)) }
    }

    pub(crate) fn is_on(&self) -> bool {
        *self != Self::Off
    }

    fn takes(&self, head: &str) -> bool {
        match self {
            Self::Off => false,
            Self::All => true,
            Self::Heads(heads) => heads.iter().any(|h| h.eq_ignore_ascii_case(head)),
        }
    }
}

/// When a direct buffer waits for its side buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Join {
    /// Only at a commit the CPU sees, or with results the CPU reads.
    Free,
    /// Always.
    Cb,
}

impl Join {
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            None | Some("") | Some("free") => Ok(Self::Free),
            Some("cb") => Ok(Self::Cb),
            Some(_) => Err(value.unwrap_or_default().to_owned()),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Cb => "cb",
        }
    }
}

/// Extra synchronization for `VICTORY_METAL_FGRAPH_PROBE` (`VICTORY_METAL_FGRAPH_PROBE_SYNC`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Sync {
    /// Existing probe behavior: no extra indirect-argument synchronization.
    #[default]
    Off,
    /// `args`: order indirect argument/count consumers after their producers
    /// across the direct and side command buffers via GPU `MTLEvent` waits on
    /// the specific side CB (plus keeping indirect-dispatch passes on the
    /// direct CB when it already holds uncommitted encoders).
    Args,
}

impl Sync {
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            None | Some("") | Some("off") | Some("0") => Ok(Self::Off),
            Some("args") => Ok(Self::Args),
            Some(_) => Err(value.unwrap_or_default().to_owned()),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Args => "args",
        }
    }
}

/// Which compute passes stay on the direct CB (`VICTORY_METAL_FGRAPH_PROBE_KEEP`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum KeepMode {
    /// Default (`off`/`default`/unset): keep `private`, `readback`, `depth`,
    /// `special`, `fence`, and (in `Sync::Args`) `indirect_args_after_direct`.
    #[default]
    Default,
    /// `min` (E9б): keep only passes that would break the run (`private`,
    /// `special`, `fence`); offload `readback`, `depth`, and
    /// `indirect_args_after_direct` with explicit synchronization.
    Min,
}

impl KeepMode {
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            None | Some("") | Some("off") | Some("0") | Some("default") => Ok(Self::Default),
            Some("min") => Ok(Self::Min),
            Some(_) => Err(value.unwrap_or_default().to_owned()),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Min => "min",
        }
    }
}

/// Action returned by [`SyncState::wait_for_args`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ArgsSyncAction {
    /// If `Some(v)`, commit the parked side CB signaling `v` first.
    pub(crate) commit_side_value: Option<u64>,
    /// If `Some(v)`, encode `direct.encode_wait_for_event(event, v)` on the direct CB.
    pub(crate) direct_wait_value: Option<u64>,
}

/// Action returned by [`SyncState::join_at_commit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JoinAction {
    /// If `Some(v)`, commit the parked side CB signaling `v` first.
    pub(crate) commit_side_value: Option<u64>,
    /// If `Some(v)`, encode `direct.encode_wait_for_event(event, v)` on the direct CB.
    pub(crate) direct_wait_value: Option<u64>,
    /// True when a parked side CB was committed without a direct-CB wait.
    pub(crate) join_skipped: bool,
}

/// Monotonic probe event state tracking side CB signals and direct CB waits.
///
/// In `Sync::Args`, a direct CB that consumes indirect arguments/counts waits
/// only on the specific side CB event value that may have written them
/// (including an unjoined side CB from an earlier `Join::Free` commit), with
/// no whole-queue drain, no CPU stall, and no duplicate wait when no new side
/// CB was committed since the last wait. If a direct CB is discarded or fails
/// recording, [`Self::finish_direct_commit`] rolls back `open_direct_waited`
/// to `committed_direct_waited`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SyncState {
    next_value: u64,
    last_side_value: u64,
    committed_direct_waited: u64,
    open_direct_waited: u64,
}

impl SyncState {
    fn alloc_side_value(&mut self) -> u64 {
        self.next_value += 1;
        self.last_side_value = self.next_value;
        self.next_value
    }

    pub(crate) fn last_side_value(&self) -> u64 {
        self.last_side_value
    }

    pub(crate) fn needs_args_sync(&self, has_pending_side: bool) -> bool {
        has_pending_side || self.last_side_value > self.open_direct_waited
    }

    pub(crate) fn wait_for_args(&mut self, has_pending_side: bool) -> ArgsSyncAction {
        let commit_side_value = has_pending_side.then(|| self.alloc_side_value());
        let direct_wait_value = if self.last_side_value > self.open_direct_waited {
            self.open_direct_waited = self.last_side_value;
            Some(self.last_side_value)
        } else {
            None
        };
        ArgsSyncAction { commit_side_value, direct_wait_value }
    }

    pub(crate) fn join_at_commit(&mut self, sync: Sync, keep: KeepMode, has_pending_side: bool, join_needed: bool) -> JoinAction {
        if has_pending_side {
            let value = self.alloc_side_value();
            if join_needed {
                self.open_direct_waited = self.open_direct_waited.max(value);
                JoinAction { commit_side_value: Some(value), direct_wait_value: Some(value), join_skipped: false }
            } else {
                JoinAction { commit_side_value: Some(value), direct_wait_value: None, join_skipped: true }
            }
        } else if (sync == Sync::Args || keep == KeepMode::Min) && join_needed && self.last_side_value > self.open_direct_waited {
            let value = self.last_side_value;
            self.open_direct_waited = value;
            JoinAction { commit_side_value: None, direct_wait_value: Some(value), join_skipped: false }
        } else {
            JoinAction { commit_side_value: None, direct_wait_value: None, join_skipped: false }
        }
    }

    pub(crate) fn finish_direct_commit(&mut self, committed: bool) {
        if committed {
            self.committed_direct_waited = self.open_direct_waited;
        } else {
            self.open_direct_waited = self.committed_direct_waited;
        }
    }
}

/// Why a compute pass stays in the direct buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Keep {
    /// Renderer state the other queue must not use: the ambient stand-in
    /// helper (an ambient replacement, a skin fill).
    Private,
    /// Its image stores are read back at the end of the fragment
    /// (`writeback_heaps`).
    Readback,
    /// Depth copies were encoded for it, or it writes a depth UAV that later
    /// direct work copies.
    Depth,
    /// A probe or trace reads it: writer dispatch, shader capture, profile
    /// sample, sky capture, light trace; or no side buffer could be made.
    Special,
    /// The direct buffer's fence state reaches it: an independent fence
    /// group is open, or the side buffer's fence mode differs.
    Fence,
    /// `VICTORY_METAL_FGRAPH_PROBE_SYNC=args`: the pass reads indirect
    /// dispatch arguments/count while the open direct CB already holds
    /// uncommitted encoders that may have written them.
    IndirectArgs,
    /// Its first dispatch's head is not on the list.
    Head,
}

/// What [`decide`] looks at, for one compute pass.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PassFacts<'a> {
    pub(crate) private: bool,
    pub(crate) readback: bool,
    pub(crate) depth: bool,
    /// Depth copies for this pass were encoded into the open direct CB (part of `depth`).
    pub(crate) depth_copies: bool,
    pub(crate) special: bool,
    pub(crate) fence: bool,
    pub(crate) indirect_args_after_direct: bool,
    pub(crate) head: &'a str,
}

/// `None`: the pass moves to the side buffer.
pub(crate) fn decide(probe: &Probe, sync: Sync, keep: KeepMode, facts: &PassFacts<'_>) -> Option<Keep> {
    if !probe.is_on() { return Some(Keep::Head); }
    if facts.private { return Some(Keep::Private); }
    if keep != KeepMode::Min && facts.readback { return Some(Keep::Readback); }
    if keep != KeepMode::Min && facts.depth { return Some(Keep::Depth); }
    if facts.special { return Some(Keep::Special); }
    if facts.fence { return Some(Keep::Fence); }
    if sync == Sync::Args && keep != KeepMode::Min && facts.indirect_args_after_direct {
        return Some(Keep::IndirectArgs);
    }
    if !probe.takes(facts.head) { return Some(Keep::Head); }
    None
}

/// Whether an offloaded compute pass must commit the open direct CB first so
/// the new side CB waits on its committed boundary: the depth copies encoded
/// for it, or (`Sync::Args`) indirect-arg writers, sit in the open direct CB.
pub(crate) fn needs_direct_flush_for_indirect(sync: Sync, keep: KeepMode, facts: &PassFacts<'_>) -> bool {
    keep == KeepMode::Min && (facts.depth_copies || (sync == Sync::Args && facts.indirect_args_after_direct))
}

/// Duration in nanoseconds of a completed Metal command buffer from
/// `GPUStartTime` and `GPUEndTime` (both in nanoseconds), or `0` if invalid.
pub(crate) fn gpu_duration_ns(start_ns: u64, end_ns: u64) -> u64 {
    if start_ns == 0 || end_ns <= start_ns { 0 } else { end_ns - start_ns }
}

/// Why a direct buffer is committed, as far as the join cares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CommitKind {
    /// Its age (`OpenDue::Age`).
    Age,
    /// The encoder limit, or a split before the next pass (`OpenDue::Full`).
    Full,
    /// A reclaim forced it (`ForcedBy::Reclaim`).
    Reclaim,
    /// Anything the CPU sees: a serial wait, a held write or memory wait, a
    /// present, a settle, a fence signal, a retirement, any other commit.
    #[default]
    Visible,
}

/// Whether the direct buffer waits for the side buffer committed with it.
/// `cpu_results`: it carries writes, writeback targets, readbacks or clamp
/// counters the CPU reads once it completes.
pub(crate) fn needs_join(mode: Join, kind: CommitKind, cpu_results: bool) -> bool {
    match mode {
        Join::Cb => true,
        Join::Free => cpu_results || kind == CommitKind::Visible,
    }
}

const COUNTS: usize = 17;

/// The frame's counters ([`Counts::line`]).
#[derive(Default)]
pub(crate) struct Counts([AtomicU64; COUNTS]);

#[derive(Clone, Copy)]
pub(crate) enum Count {
    MovedEncoders,
    MovedDispatches,
    Kept(Keep),
    SideCbs,
    Joins,
    JoinsSkipped,
    ArgWaits,
    ReadbackWaits,
    DirectFlushes,
    SideRecovered,
    SideGpuNs,
}

impl Count {
    fn index(self) -> usize {
        match self {
            Self::MovedEncoders => 0,
            Self::MovedDispatches => 1,
            Self::Kept(Keep::Private) => 2,
            Self::Kept(Keep::Readback) => 3,
            Self::Kept(Keep::Depth) => 4,
            Self::Kept(Keep::Special) => 5,
            Self::Kept(Keep::Fence) => 6,
            Self::Kept(Keep::IndirectArgs) => 7,
            Self::Kept(Keep::Head) => 8,
            Self::SideCbs => 9,
            Self::Joins => 10,
            Self::JoinsSkipped => 11,
            Self::ArgWaits => 12,
            Self::ReadbackWaits => 13,
            Self::DirectFlushes => 14,
            Self::SideRecovered => 15,
            Self::SideGpuNs => 16,
        }
    }
}

impl Counts {
    pub(crate) fn add(&self, count: Count, n: u64) {
        self.0[count.index()].fetch_add(n, Ordering::Relaxed);
    }

    /// The frame's line, counts reset.
    pub(crate) fn line(&self, frame: u64, probe: &Probe, join: Join, sync: Sync, keep: KeepMode) -> String {
        let [moved_encoders, moved_dispatches, private, readback, depth, special, fence, indirect_args, head, side_cbs, joins, skipped, arg_waits, readback_waits, direct_flushes, recovered, side_gpu_ns] =
            std::array::from_fn::<u64, COUNTS, _>(|i| self.0[i].swap(0, Ordering::Relaxed));
        let side_gpu_us = side_gpu_ns / 1000;
        let mode = match probe {
            Probe::Off => "off",
            Probe::All => "all",
            Probe::Heads(_) => "heads",
        };
        format!(
            "[vm-fgraph-probe] frame={frame} mode={mode} join={} sync={} keep={} moved_encoders={moved_encoders} moved_dispatches={moved_dispatches} \
             kept_private={private} kept_readback={readback} kept_depth={depth} kept_special={special} kept_fence={fence} \
             kept_indirect_args={indirect_args} kept_head={head} side_cbs={side_cbs} joins={joins} joins_skipped={skipped} \
             arg_waits={arg_waits} readback_waits={readback_waits} direct_flushes={direct_flushes} side_recovered={recovered} side_gpu_us={side_gpu_us}",
            join.name(),
            sync.name(),
            keep.name(),
        )
    }
}

#[cfg(windows)]
pub(crate) use metal::*;

#[cfg(windows)]
mod metal {
    use super::{CommitKind, Count, Counts, Join, Keep, KeepMode, Probe, Sync, SyncState, gpu_duration_ns, needs_join};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use victory_metal::{CommandBuffer, events::Event};

    /// The probe is on: requested, and its queue, event and order exist.
    static ON: AtomicBool = AtomicBool::new(false);
    /// `ON && sync_mode() == Sync::Args`, cached for a single relaxed load on hot paths.
    static SYNC_ARGS_ON: AtomicBool = AtomicBool::new(false);
    /// `ON && keep_mode() == KeepMode::Min`, cached for a single relaxed load on hot paths.
    static KEEP_MIN_ON: AtomicBool = AtomicBool::new(false);
    static EVENT: OnceLock<Event> = OnceLock::new();
    /// Pending side buffer, already-committed mid-CB side buffers for the open
    /// direct CB, and monotonic event state. Accessed only under the native state.
    static STATE: Mutex<ProbeState> = Mutex::new(ProbeState::new());
    static COUNTS: OnceLock<Counts> = OnceLock::new();

    /// A committed side buffer and the value it signals, kept by the direct
    /// flight committed with it until the completion worker waited for it.
    pub(crate) type Side = (Arc<CommandBuffer>, u64);

    struct ProbeState {
        side: Option<CommandBuffer>,
        pending_sides: Vec<Side>,
        sync: SyncState,
    }

    impl ProbeState {
        const fn new() -> Self {
            Self {
                side: None,
                pending_sides: Vec::new(),
                sync: SyncState {
                    next_value: 0,
                    last_side_value: 0,
                    committed_direct_waited: 0,
                    open_direct_waited: 0,
                },
            }
        }
    }

    fn state() -> std::sync::MutexGuard<'static, ProbeState> {
        STATE.lock().unwrap_or_else(|e| e.into_inner())
    }

    thread_local! {
        /// This thread encodes into the side buffer ([`SideScope`]).
        static IN_SIDE: Cell<bool> = const { Cell::new(false) };
        /// Why the next `commit_native` of this thread commits its buffer.
        static REASON: Cell<CommitKind> = const { Cell::new(CommitKind::Visible) };
    }

    fn counts() -> &'static Counts {
        COUNTS.get_or_init(Counts::default)
    }

    pub(crate) fn add(count: Count, n: u64) {
        counts().add(count, n);
    }

    /// `VICTORY_METAL_FGRAPH_PROBE`, read once.
    pub(crate) fn probe() -> &'static Probe {
        static PROBE: OnceLock<Probe> = OnceLock::new();
        PROBE.get_or_init(|| {
            Probe::parse(victory_flags::flag_var!("VICTORY_METAL_FGRAPH_PROBE").as_deref()).unwrap_or_else(|value| {
                tracing::warn!(value, "VICTORY_METAL_FGRAPH_PROBE not understood (off, all, <head16>[,<head16>…]): off");
                Probe::Off
            })
        })
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_JOIN`, read once.
    pub(crate) fn join_mode() -> Join {
        static JOIN: OnceLock<Join> = OnceLock::new();
        *JOIN.get_or_init(|| {
            Join::parse(victory_flags::flag_var!("VICTORY_METAL_FGRAPH_PROBE_JOIN").as_deref()).unwrap_or_else(|value| {
                tracing::warn!(value, "VICTORY_METAL_FGRAPH_PROBE_JOIN not understood (free, cb): free");
                Join::Free
            })
        })
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_SYNC`, read once.
    pub(crate) fn sync_mode() -> Sync {
        static SYNC: OnceLock<Sync> = OnceLock::new();
        *SYNC.get_or_init(|| {
            Sync::parse(victory_flags::flag_var!("VICTORY_METAL_FGRAPH_PROBE_SYNC").as_deref()).unwrap_or_else(|value| {
                tracing::warn!(value, "VICTORY_METAL_FGRAPH_PROBE_SYNC not understood (off, args): off");
                Sync::Off
            })
        })
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_KEEP`, read once.
    pub(crate) fn keep_mode() -> KeepMode {
        static KEEP: OnceLock<KeepMode> = OnceLock::new();
        *KEEP.get_or_init(|| {
            KeepMode::parse(victory_flags::flag_var!("VICTORY_METAL_FGRAPH_PROBE_KEEP").as_deref()).unwrap_or_else(|value| {
                tracing::warn!(value, "VICTORY_METAL_FGRAPH_PROBE_KEEP not understood (off, default, min): default");
                KeepMode::Default
            })
        })
    }

    pub(crate) fn requested() -> bool {
        probe().is_on()
    }

    pub(crate) fn active() -> bool {
        ON.load(Ordering::Relaxed)
    }

    pub(crate) fn sync_args_active() -> bool {
        SYNC_ARGS_ON.load(Ordering::Relaxed)
    }

    pub(crate) fn keep_min_active() -> bool {
        KEEP_MIN_ON.load(Ordering::Relaxed)
    }

    /// Once the second queue exists (`metal_async_queue::init_queue`):
    /// makes the probe's event and turns it on.
    pub(crate) fn activate(event: Event) {
        if EVENT.set(event).is_err() { return; }
        let sync = sync_mode();
        let keep = keep_mode();
        SYNC_ARGS_ON.store(sync == Sync::Args, Ordering::Release);
        KEEP_MIN_ON.store(keep == KeepMode::Min, Ordering::Release);
        ON.store(true, Ordering::Release);
        tracing::info!(probe = ?probe(), join = join_mode().name(), sync = sync.name(), keep = keep.name(),
            "Metal frame graph probe on: direct-list compute passes encode on a second MTLCommandQueue (measurement only)");
        if keep == KeepMode::Min && sync != Sync::Args {
            tracing::warn!("VICTORY_METAL_FGRAPH_PROBE_KEEP=min without VICTORY_METAL_FGRAPH_PROBE_SYNC=args: \
                indirect-argument passes move with no wait for their writers (the E9 mismatch)");
        }
    }

    /// The side buffer's value, signaled from the recovery queue: the
    /// direct buffer waiting for it must not hang. At its commit when it
    /// cannot be committed, or from the completion worker when it failed.
    pub(crate) fn recover(value: u64) {
        let Some(event) = EVENT.get() else { return };
        add(Count::SideRecovered, 1);
        super::super::metal_render::recover_probe_signal(event, value);
    }

    /// Whether this thread encodes into the side buffer now.
    pub(crate) fn in_side() -> bool {
        active() && IN_SIDE.with(Cell::get)
    }

    /// While alive, this thread encodes into the side buffer.
    pub(crate) struct SideScope(());

    impl Drop for SideScope {
        fn drop(&mut self) {
            IN_SIDE.with(|cell| cell.set(false));
        }
    }

    pub(crate) fn enter_side() -> SideScope {
        IN_SIDE.with(|cell| cell.set(true));
        SideScope(())
    }

    /// The pending side buffer, made by `make` when there is none.
    pub(crate) fn take_side(make: impl FnOnce() -> Option<CommandBuffer>) -> Option<CommandBuffer> {
        let parked = state().side.take();
        parked.or_else(make)
    }

    /// Puts the side buffer back once a pass encoded into it.
    pub(crate) fn park_side(buffer: CommandBuffer) {
        state().side = Some(buffer);
    }

    /// At a shutdown request: the parked side buffer is released, as the
    /// open direct buffer is.
    pub(crate) fn discard_side() {
        if active() {
            let mut guard = state();
            drop(guard.side.take());
            guard.pending_sides.clear();
            guard.sync.finish_direct_commit(false);
        }
    }

    /// A side buffer with work waits for the next direct commit.
    pub(crate) fn side_pending() -> bool {
        if !active() { return false; }
        let guard = state();
        guard.side.as_ref().is_some_and(|side| side.encoder_count() != 0) || !guard.pending_sides.is_empty()
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_SYNC=args`: true when a direct-CB indirect
    /// consumer needs to flush and wait on a pending or unjoined side CB.
    pub(crate) fn needs_args_sync() -> bool {
        if !sync_args_active() { return false; }
        let guard = state();
        let has_pending = guard.side.as_ref().is_some_and(|side| side.encoder_count() != 0);
        guard.sync.needs_args_sync(has_pending)
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_SYNC=args` or `VICTORY_METAL_FGRAPH_PROBE_KEEP=min`:
    /// a new side buffer starts after every side buffer committed before it. Untracked
    /// writes give two buffers of one queue no order of their own, and a direct wait
    /// for the last value stands for all earlier ones only when each side buffer
    /// follows the one before. Every value up to the last is committed or recovered
    /// already (values are taken at commit), so this never hangs.
    pub(crate) fn chain_side(side: &CommandBuffer) {
        if !sync_args_active() && !keep_min_active() { return; }
        let Some(event) = EVENT.get() else { return };
        let last = state().sync.last_side_value();
        if last != 0 {
            side.encode_wait_for_event(event, last);
        }
    }

    fn commit_side_cb(event: &Event, side: CommandBuffer, value: u64) -> Option<Side> {
        side.encode_signal_event(event, value);
        let committed = if side.recording_failed() { None } else { super::super::metal_shutdown::commit(side) };
        match committed {
            Some(side) => {
                add(Count::SideCbs, 1);
                Some((side, value))
            }
            None => {
                recover(value);
                None
            }
        }
    }

    /// `VICTORY_METAL_FGRAPH_PROBE_SYNC=args`: commits the parked side CB (if
    /// non-empty) and encodes a GPU `MTLEvent` wait on `direct` for the
    /// specific side CB value that may have written indirect argument/count
    /// buffers. Caller must flush queued passes on `direct` first so no
    /// encoder is active.
    pub(crate) fn sync_direct_for_args(direct: &CommandBuffer) {
        if !sync_args_active() { return; }
        let Some(event) = EVENT.get() else { return };
        let (side, action) = {
            let mut guard = state();
            let has_pending = guard.side.as_ref().is_some_and(|side| side.encoder_count() != 0);
            let side = if has_pending { guard.side.take() } else { None };
            let action = guard.sync.wait_for_args(has_pending);
            (side, action)
        };
        if let (Some(side), Some(value)) = (side, action.commit_side_value)
            && let Some(committed) = commit_side_cb(event, side, value)
        {
            state().pending_sides.push(committed);
        }
        if let Some(wait_value) = action.direct_wait_value {
            direct.encode_wait_for_event(event, wait_value);
            add(Count::ArgWaits, 1);
        }
    }

    /// Before `commit_native` of this thread (`note_commit`).
    pub(crate) fn note_reason(kind: CommitKind) {
        REASON.with(|cell| cell.set(kind));
    }

    /// In `commit_native`, before the direct buffer's writeback and end
    /// signal: the pending side buffer signals the next value and is
    /// committed first (a direct buffer never waits for a buffer still
    /// open); the direct buffer waits for that value as [`needs_join`] says.
    /// Every committed side buffer goes with the direct flight.
    pub(crate) fn join(direct: &CommandBuffer, cpu_results: bool, has_readback: bool) -> Vec<Side> {
        let kind = REASON.with(|cell| cell.replace(CommitKind::Visible));
        let Some(event) = EVENT.get() else { return Vec::new() };
        let join_needed = needs_join(join_mode(), kind, cpu_results);
        let (mut sides, side, action) = {
            let mut guard = state();
            let sides = std::mem::take(&mut guard.pending_sides);
            let has_pending = guard.side.as_ref().is_some_and(|side| side.encoder_count() != 0);
            let side = guard.side.take().filter(|_| has_pending);
            let action = guard.sync.join_at_commit(sync_mode(), keep_mode(), has_pending, join_needed);
            (sides, side, action)
        };
        if let (Some(side), Some(value)) = (side, action.commit_side_value)
            && let Some(committed) = commit_side_cb(event, side, value)
        {
            sides.push(committed);
        }
        if let Some(wait_value) = action.direct_wait_value {
            direct.encode_wait_for_event(event, wait_value);
            add(Count::Joins, 1);
            if has_readback {
                add(Count::ReadbackWaits, 1);
            }
        } else if action.join_skipped {
            add(Count::JoinsSkipped, 1);
        }
        sides
    }

    /// Accumulates a completed side command buffer's GPU execution time
    /// (`GPUEndTime - GPUStartTime`, in nanoseconds) for `side_gpu_us`.
    pub(crate) fn note_side_gpu_ns(start_ns: u64, end_ns: u64) {
        let ns = gpu_duration_ns(start_ns, end_ns);
        if ns != 0 {
            add(Count::SideGpuNs, ns);
        }
    }

    /// After `commit_native` commits or drops the direct buffer: advances or
    /// rolls back the direct lane's waited event value.
    pub(crate) fn note_direct_commit(committed: bool) {
        if active() {
            state().sync.finish_direct_commit(committed);
        }
    }

    /// A compute pass kept in the direct buffer.
    pub(crate) fn kept(keep: Keep) {
        add(Count::Kept(keep), 1);
    }

    /// At a present: the frame's `[vm-fgraph-probe]` line.
    pub(crate) fn frame_done(frame: u64) {
        if !active() { return; }
        tracing::info!("{}", counts().line(frame, probe(), join_mode(), sync_mode(), keep_mode()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "11eeb27c2d15980d";
    const B: &str = "4e7bba07ffbe5625";

    #[test]
    fn probe_parses_off_all_heads_and_refuses_garbage() {
        assert_eq!(Probe::parse(None), Ok(Probe::Off));
        for off in ["", "off", "OFF", "0", "  off "] {
            assert_eq!(Probe::parse(Some(off)), Ok(Probe::Off), "{off:?}");
        }
        assert_eq!(Probe::parse(Some("all")), Ok(Probe::All));
        assert_eq!(Probe::parse(Some("ALL")), Ok(Probe::All));
        assert_eq!(Probe::parse(Some(A)), Ok(Probe::Heads(vec![A.into()])));
        assert_eq!(Probe::parse(Some(" 11EEB27C2D15980D , 4e7bba07ffbe5625,")),
            Ok(Probe::Heads(vec![A.into(), B.into()])));
        for garbage in ["1", "yes", "11eeb27c", "11eeb27c2d15980dX", "11eeb27c2d15980g", "all,11eeb27c2d15980d", ",", "11eeb27c2d15980d;4e7bba07ffbe5625"] {
            assert!(Probe::parse(Some(garbage)).is_err(), "{garbage:?}");
        }
    }

    #[test]
    fn join_parses_free_by_default_and_refuses_garbage() {
        assert_eq!(Join::parse(None), Ok(Join::Free));
        assert_eq!(Join::parse(Some("")), Ok(Join::Free));
        assert_eq!(Join::parse(Some("free")), Ok(Join::Free));
        assert_eq!(Join::parse(Some("CB")), Ok(Join::Cb));
        assert!(Join::parse(Some("1")).is_err());
        assert!(Join::parse(Some("always")).is_err());
    }

    #[test]
    fn sync_parses_off_by_default_args_and_refuses_garbage() {
        assert_eq!(Sync::parse(None), Ok(Sync::Off));
        for off in ["", "off", "OFF", "0", " off "] {
            assert_eq!(Sync::parse(Some(off)), Ok(Sync::Off), "{off:?}");
        }
        assert_eq!(Sync::parse(Some("args")), Ok(Sync::Args));
        assert_eq!(Sync::parse(Some(" ARGS ")), Ok(Sync::Args));
        for garbage in ["1", "all", "cb", "indirect", "true"] {
            assert!(Sync::parse(Some(garbage)).is_err(), "{garbage:?}");
        }
    }

    #[test]
    fn keep_mode_parses_default_min_and_refuses_garbage() {
        assert_eq!(KeepMode::parse(None), Ok(KeepMode::Default));
        for def in ["", "off", "OFF", "0", "default", " DEFAULT "] {
            assert_eq!(KeepMode::parse(Some(def)), Ok(KeepMode::Default), "{def:?}");
        }
        assert_eq!(KeepMode::parse(Some("min")), Ok(KeepMode::Min));
        assert_eq!(KeepMode::parse(Some(" MIN ")), Ok(KeepMode::Min));
        for garbage in ["1", "all", "none", "minimal", "true"] {
            assert!(KeepMode::parse(Some(garbage)).is_err(), "{garbage:?}");
        }
    }

    fn facts(head: &str) -> PassFacts<'_> {
        PassFacts { head, ..PassFacts::default() }
    }

    #[test]
    fn decide_keeps_each_pass_kind_and_moves_the_rest() {
        let all = Probe::All;
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &facts(A)), None);
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &PassFacts { private: true, ..facts(A) }), Some(Keep::Private));
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &PassFacts { readback: true, ..facts(A) }), Some(Keep::Readback));
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &PassFacts { depth: true, ..facts(A) }), Some(Keep::Depth));
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &PassFacts { special: true, ..facts(A) }), Some(Keep::Special));
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &PassFacts { fence: true, ..facts(A) }), Some(Keep::Fence));
        // Unset/off sync preserves old behavior: indirect_args_after_direct still offloads.
        assert_eq!(decide(&all, Sync::Off, KeepMode::Default, &PassFacts { indirect_args_after_direct: true, ..facts(A) }), None);
        // Sync::Args keeps indirect-dispatch passes when the open direct CB has uncommitted encoders,
        // while still offloading unrelated compute passes (and indirect passes when direct CB is empty).
        assert_eq!(decide(&all, Sync::Args, KeepMode::Default, &PassFacts { indirect_args_after_direct: true, ..facts(A) }), Some(Keep::IndirectArgs));
        assert_eq!(decide(&all, Sync::Args, KeepMode::Default, &facts(A)), None);
        // The first reason in the line's order names a pass with several.
        let every = PassFacts {
            private: true, readback: true, depth: true, depth_copies: true, special: true, fence: true, indirect_args_after_direct: true, head: A,
        };
        assert_eq!(decide(&all, Sync::Args, KeepMode::Default, &every), Some(Keep::Private));
        assert_eq!(decide(&all, Sync::Args, KeepMode::Default, &PassFacts { private: false, ..every }), Some(Keep::Readback));
    }

    #[test]
    fn decide_min_offloads_readback_depth_and_indirect_while_keeping_unsafe_passes() {
        let all = Probe::All;
        // Offloaded in KeepMode::Min (both Sync::Off and Sync::Args):
        for sync in [Sync::Off, Sync::Args] {
            assert_eq!(decide(&all, sync, KeepMode::Min, &PassFacts { readback: true, ..facts(A) }), None);
            assert_eq!(decide(&all, sync, KeepMode::Min, &PassFacts { depth: true, ..facts(A) }), None);
            assert_eq!(decide(&all, sync, KeepMode::Min, &PassFacts { indirect_args_after_direct: true, ..facts(A) }), None);
            assert_eq!(
                decide(&all, sync, KeepMode::Min, &PassFacts { readback: true, depth: true, indirect_args_after_direct: true, ..facts(A) }),
                None,
            );
            // Still kept in KeepMode::Min:
            assert_eq!(decide(&all, sync, KeepMode::Min, &PassFacts { private: true, ..facts(A) }), Some(Keep::Private));
            assert_eq!(decide(&all, sync, KeepMode::Min, &PassFacts { special: true, ..facts(A) }), Some(Keep::Special));
            assert_eq!(decide(&all, sync, KeepMode::Min, &PassFacts { fence: true, ..facts(A) }), Some(Keep::Fence));
        }
        // Direct CB flush before indirect compute offload is requested only in Sync::Args + KeepMode::Min.
        let ind = PassFacts { indirect_args_after_direct: true, ..facts(A) };
        assert!(needs_direct_flush_for_indirect(Sync::Args, KeepMode::Min, &ind));
        assert!(!needs_direct_flush_for_indirect(Sync::Off, KeepMode::Min, &ind));
        assert!(!needs_direct_flush_for_indirect(Sync::Args, KeepMode::Default, &ind));
        assert!(!needs_direct_flush_for_indirect(Sync::Args, KeepMode::Min, &facts(A)));
        // Depth copies encoded for the pass into the open direct CB flush it in `min`, any sync;
        // a depth UAV write alone does not.
        let copies = PassFacts { depth: true, depth_copies: true, ..facts(A) };
        assert!(needs_direct_flush_for_indirect(Sync::Off, KeepMode::Min, &copies));
        assert!(needs_direct_flush_for_indirect(Sync::Args, KeepMode::Min, &copies));
        assert!(!needs_direct_flush_for_indirect(Sync::Off, KeepMode::Default, &copies));
        assert!(!needs_direct_flush_for_indirect(Sync::Off, KeepMode::Min, &PassFacts { depth: true, ..facts(A) }));
    }

    #[test]
    fn decide_moves_only_listed_heads() {
        let heads = Probe::parse(Some(A)).unwrap();
        assert_eq!(decide(&heads, Sync::Off, KeepMode::Default, &facts(A)), None);
        assert_eq!(decide(&heads, Sync::Off, KeepMode::Default, &facts(&A.to_ascii_uppercase())), None);
        assert_eq!(decide(&heads, Sync::Off, KeepMode::Default, &facts(B)), Some(Keep::Head));
        // A kept kind wins over the list.
        assert_eq!(decide(&heads, Sync::Off, KeepMode::Default, &PassFacts { depth: true, ..facts(B) }), Some(Keep::Depth));
        assert_eq!(decide(&heads, Sync::Args, KeepMode::Default, &PassFacts { indirect_args_after_direct: true, ..facts(B) }), Some(Keep::IndirectArgs));
        assert_eq!(decide(&heads, Sync::Args, KeepMode::Min, &PassFacts { readback: true, ..facts(B) }), Some(Keep::Head));
        assert_eq!(decide(&Probe::Off, Sync::Args, KeepMode::Min, &facts(A)), Some(Keep::Head));
    }

    #[test]
    fn sync_state_orders_side_writer_before_direct_indirect_consumer_without_redundant_waits() {
        let mut s = SyncState::default();
        assert!(!s.needs_args_sync(false));
        assert!(s.needs_args_sync(true));

        // Side CB wrote indirect args/count; direct CB is about to consume them.
        // Commits that specific side CB signaling 1 and waits on 1.
        assert_eq!(
            s.wait_for_args(true),
            ArgsSyncAction { commit_side_value: Some(1), direct_wait_value: Some(1) }
        );
        assert_eq!(s.last_side_value(), 1);
        // Second indirect call with no new side CB in between: no extra commit or wait.
        assert!(!s.needs_args_sync(false));
        assert_eq!(
            s.wait_for_args(false),
            ArgsSyncAction { commit_side_value: None, direct_wait_value: None }
        );
        // Unrelated compute offloads into a new side CB; direct CB commits under Join::Free (Age).
        assert_eq!(
            s.join_at_commit(Sync::Args, KeepMode::Default, true, false),
            JoinAction { commit_side_value: Some(2), direct_wait_value: None, join_skipped: true }
        );
        s.finish_direct_commit(true);
        assert_eq!(s.last_side_value(), 2);

        // Next direct CB has no pending side CB yet, but side CB 2 is still unjoined:
        // an indirect consumer in the next direct CB waits on 2 specifically.
        assert!(s.needs_args_sync(false));
        assert_eq!(
            s.wait_for_args(false),
            ArgsSyncAction { commit_side_value: None, direct_wait_value: Some(2) }
        );
        // If that direct CB is discarded/fails to commit, the wait rolls back so the following CB waits.
        s.finish_direct_commit(false);
        assert!(s.needs_args_sync(false));
        assert_eq!(
            s.wait_for_args(false),
            ArgsSyncAction { commit_side_value: None, direct_wait_value: Some(2) }
        );
        s.finish_direct_commit(true);
        assert!(!s.needs_args_sync(false));
    }

    #[test]
    fn sync_state_min_mode_waits_for_earlier_unjoined_side_cb_at_readback_and_chains_monotonically() {
        let mut s = SyncState::default();
        // Side CB 1 writes a readback image and commits without join under Join::Free.
        let a1 = s.join_at_commit(Sync::Off, KeepMode::Min, true, false);
        assert_eq!(a1, JoinAction { commit_side_value: Some(1), direct_wait_value: None, join_skipped: true });
        s.finish_direct_commit(true);
        // A later side CB created now chains on last_side_value == 1 (already committed -> acyclic).
        assert_eq!(s.last_side_value(), 1);

        // Next direct CB carries writeback targets (`join_needed == true`) with no new side CB:
        // KeepMode::Min MUST still wait on 1 (even with Sync::Off!) before encoding WritebackBatch.
        let a2 = s.join_at_commit(Sync::Off, KeepMode::Min, false, true);
        assert_eq!(a2, JoinAction { commit_side_value: None, direct_wait_value: Some(1), join_skipped: false });
        assert!(a2.direct_wait_value.unwrap() <= s.last_side_value());
        s.finish_direct_commit(true);

        // Another commit with no new side CB does not emit a redundant wait.
        assert_eq!(
            s.join_at_commit(Sync::Off, KeepMode::Min, false, true),
            JoinAction { commit_side_value: None, direct_wait_value: None, join_skipped: false }
        );

        // Now side CB 2 runs indirect-arg compute; direct indirect draw waits on 2, then side CB 3
        // chains on 2 (strictly monotonic, zero cycles).
        let a3 = s.wait_for_args(true);
        assert_eq!(a3, ArgsSyncAction { commit_side_value: Some(2), direct_wait_value: Some(2) });
        assert_eq!(s.last_side_value(), 2);
        let a4 = s.join_at_commit(Sync::Args, KeepMode::Min, true, true);
        assert_eq!(a4, JoinAction { commit_side_value: Some(3), direct_wait_value: Some(3), join_skipped: false });
        assert_eq!(s.last_side_value(), 3);
        s.finish_direct_commit(true);
    }

    #[test]
    fn sync_state_off_preserves_legacy_join_behavior() {
        let mut s = SyncState::default();
        // Side CB 1 skipped under Join::Free.
        assert_eq!(
            s.join_at_commit(Sync::Off, KeepMode::Default, true, false),
            JoinAction { commit_side_value: Some(1), direct_wait_value: None, join_skipped: true }
        );
        s.finish_direct_commit(true);
        // Next commit with no pending side CB: Sync::Off + KeepMode::Default does not emit a join wait,
        // while Sync::Args (or KeepMode::Min) does.
        assert_eq!(
            s.join_at_commit(Sync::Off, KeepMode::Default, false, true),
            JoinAction { commit_side_value: None, direct_wait_value: None, join_skipped: false }
        );
        assert_eq!(
            s.join_at_commit(Sync::Args, KeepMode::Default, false, true),
            JoinAction { commit_side_value: None, direct_wait_value: Some(1), join_skipped: false }
        );
    }

    #[test]
    fn gpu_duration_ns_handles_valid_and_invalid_timestamps() {
        assert_eq!(gpu_duration_ns(0, 1_000_000), 0);
        assert_eq!(gpu_duration_ns(1_000_000, 0), 0);
        assert_eq!(gpu_duration_ns(1_000_000, 1_000_000), 0);
        assert_eq!(gpu_duration_ns(2_000_000, 1_000_000), 0);
        assert_eq!(gpu_duration_ns(1_000_000, 2_500_000), 1_500_000);
    }

    #[test]
    fn free_join_waits_only_where_the_cpu_sees_the_commit() {
        for kind in [CommitKind::Age, CommitKind::Full, CommitKind::Reclaim] {
            assert!(!needs_join(Join::Free, kind, false), "{kind:?}");
            assert!(needs_join(Join::Free, kind, true), "{kind:?} with CPU-read results");
        }
        assert!(needs_join(Join::Free, CommitKind::Visible, false));
        assert!(needs_join(Join::Free, CommitKind::default(), false), "an unnamed commit joins");
        for kind in [CommitKind::Age, CommitKind::Full, CommitKind::Reclaim, CommitKind::Visible] {
            for cpu in [false, true] {
                assert!(needs_join(Join::Cb, kind, cpu), "{kind:?} {cpu}");
            }
        }
    }

    #[test]
    fn line_counts_and_resets() {
        let counts = Counts::default();
        counts.add(Count::MovedEncoders, 3);
        counts.add(Count::MovedDispatches, 40);
        for keep in [Keep::Private, Keep::Readback, Keep::Readback, Keep::Depth, Keep::Special, Keep::Fence, Keep::IndirectArgs, Keep::Head, Keep::Head, Keep::Head] {
            counts.add(Count::Kept(keep), 1);
        }
        counts.add(Count::SideCbs, 2);
        counts.add(Count::Joins, 1);
        counts.add(Count::JoinsSkipped, 1);
        counts.add(Count::ArgWaits, 4);
        counts.add(Count::ReadbackWaits, 2);
        counts.add(Count::DirectFlushes, 3);
        counts.add(Count::SideGpuNs, 15_432_900);
        counts.add(Count::SideGpuNs, 500_200);
        assert_eq!(counts.line(7, &Probe::All, Join::Free, Sync::Args, KeepMode::Min),
            "[vm-fgraph-probe] frame=7 mode=all join=free sync=args keep=min moved_encoders=3 moved_dispatches=40 kept_private=1 kept_readback=2 \
             kept_depth=1 kept_special=1 kept_fence=1 kept_indirect_args=1 kept_head=3 side_cbs=2 joins=1 joins_skipped=1 arg_waits=4 \
             readback_waits=2 direct_flushes=3 side_recovered=0 side_gpu_us=15933");
        assert_eq!(counts.line(8, &Probe::Heads(vec![A.into()]), Join::Cb, Sync::Off, KeepMode::Default),
            "[vm-fgraph-probe] frame=8 mode=heads join=cb sync=off keep=default moved_encoders=0 moved_dispatches=0 kept_private=0 kept_readback=0 \
             kept_depth=0 kept_special=0 kept_fence=0 kept_indirect_args=0 kept_head=0 side_cbs=0 joins=0 joins_skipped=0 arg_waits=0 \
             readback_waits=0 direct_flushes=0 side_recovered=0 side_gpu_us=0");
    }
}
