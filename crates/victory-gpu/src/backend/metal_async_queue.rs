//! `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1`: the title's compute queues
//! (`D3D12_COMMAND_LIST_TYPE_COMPUTE`) encode onto a second `MTLCommandQueue`
//! (the compute lane), so their work can overlap the direct queue's on the
//! GPU. Off (the default) every command buffer goes to the primary queue as
//! before; each hook is one relaxed load of [`ACTIVE`].
//!
//! Order on the GPU, with the lanes on:
//! - Each lane chains its own command buffers on its own order event
//!   (`MemoryOrder` in `metal_render`, one per lane). Lanes never share an
//!   event they signal: a later value from the other queue would release a
//!   wait early.
//! - A compute-lane buffer waits for the newest committed direct-lane
//!   boundary ([`Joins::begin`]) and the newest committed texture upload
//!   ([`signal_upload`]). Work the direct lane did before it (depth
//!   conversions, writebacks, uploads, Tracked resources) is therefore done
//!   before it starts, as on one queue.
//! - A direct-lane buffer waits for a compute-lane boundary only where the
//!   title orders it: a fence or memory wait passed because a compute-lane
//!   flight produces it ([`depend_on_flight`]), a wait passed unmet at a
//!   present ([`depend_on_latest`]), a compute packet sent to the direct
//!   lane, a GPU name switch ([`full_join`]), or depth copies a compute-lane
//!   buffer made ([`depth_copies`]). Otherwise the direct lane runs ahead of
//!   earlier compute work: that is the overlap.
//! - A compute-lane buffer is committed at the end of its submission, never
//!   kept open: what the direct lane orders after "everything committed on
//!   the compute lane" then includes every compute packet encoded so far.
//!   `VICTORY_METAL_ASYNC_CB_KEEP=1` keeps it open across compute-lane
//!   submissions (`metal_async_cb_keep`): any direct-lane submission closes
//!   it first ([`close_reason`]), so the same holds for the direct lane.
//! - A wait counts as done once its buffer is committed ([`Joins::committed`]):
//!   a buffer discarded or never committed waited for nothing, and the next
//!   one encodes the same wait again.
//! - A compute-lane buffer whose recording failed has a serial but no
//!   boundary ([`Joins::failed`]): a direct-lane wait on that serial waits
//!   for the compute lane's newest committed boundary instead.
//! - A compute queue that passed a wait on a direct flight carries that
//!   flight's serial; a fence signal or CPU write it attaches there stands
//!   for its own earlier compute work too ([`Joins::attached`]), so a
//!   direct-lane wait on it waits for the compute flight before that serial.
//! - Primary-queue side buffers (texture uploads, regrow and upgrade copies)
//!   wait for the compute lane's newest committed boundary, read under
//!   [`order_side_buffer`] so no compute buffer commits between that read
//!   and their commit. Each signals the upload event; one committed after
//!   the compute-lane buffer being encoded began, and still running when
//!   that buffer commits, is waited for on the CPU first ([`UploadSeqs`]):
//!   a wait encoded at the commit would not hold the encoders before it.
//! - Packets that use renderer state the title cannot fence ([`Private`]:
//!   MetalFX, the RT bridge, the ambient stand-in helper) stay on the
//!   primary queue.
//! - The RT bridge reads TLAS instances from title memory on the CPU: before
//!   a run reads them it waits for the newest committed buffer of either
//!   lane not yet complete (`settle_lanes`, [`settle_target`]), so no
//!   producer is still writing them: a compute-lane flight, or a direct-lane
//!   buffer an encoder split committed ahead of the RT op. A producer
//!   encoded into the buffer the RT op is encoded into (same packet: the
//!   whole packet stays on the primary queue) has not run yet, with the
//!   lanes off or on alike. Every such wait is bounded (`RT_WAIT_BUDGET`,
//!   shutdown, device loss); one that gave up reads nothing and defers the
//!   top level, and a later wait at or past the buffer it stalled on fails
//!   at once until that buffer completes ([`known_stalled`]). Its scratch
//!   and staging rings move to the next partition when completion, in
//!   commit order across both lanes, lags behind a compute flight
//!   (`metal_rt_exec::rescue`).
//! - The lanes turn on only once the second queue and every event they use
//!   exist ([`init_queue`]).
//! - Retirement needs nothing new: one serial counts both lanes' buffers,
//!   and the completion worker waits for them in commit order, so
//!   `completed_submission()` is still a prefix of both queues' work.
//!
//! `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1` (with the lanes on) drops the
//! coarse join of a compute-lane buffer to every committed direct boundary.
//! The compute lane then waits on the direct lane exactly where the direct
//! lane waits on the compute lane: a passed fence or memory wait on a direct
//! flight ([`Joins::depend_on_flight`], with the same alias for a direct
//! queue's signal behind a waited compute flight and the same failed-buffer
//! stand-in), an unmet wait at a present or a name switch (`latest`), the
//! queue's own packet kept on the primary queue (`latest`, set in
//! [`enter_guest`]), direct-lane depth copies, and direct-lane RT builds
//! (`MetalOp::Rt`: a compute `rayQuery` must not read a BLAS/TLAS the bridge
//! is still building, refitting or replacing). Uploads and CPU writes keep
//! their own events. Off, the joins are as before; the direct-flight list
//! and the exact waits ([`Exact`]) are kept either way so `[vm-async-q]` can
//! count the compute buffers whose only direct wait is the coarse join.
//!
//! `VICTORY_METAL_WRAP_UNTRACKED=1` makes title-memory wrappers
//! (`Chunks`) untracked. Metal tracks hazards only within one queue, so this
//! does not serialize or unserialize the two lanes; it only drops Metal's
//! own order between this queue's encoders on those wrappers. It needs the
//! order event ([`init_wrap_mode`]), and a buffer without intra fences then
//! takes one guest submission only (the next buffer waits for its
//! boundary), with an event barrier between the passes of its ops.
//!
//! `VICTORY_METAL_QUEUE_LANES=1` (or the frame profile) logs a
//! `MetalQueueLanes` and a `[vm-async-q]` line per presented frame while the
//! lanes are on; with only `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1`, one
//! `[vm-async-q]` line every [`COVERAGE_PERIOD`] frames with the counts since
//! the previous line.

use std::collections::{BTreeSet, VecDeque};
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};

/// `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
pub(crate) const COMPUTE_KIND: u32 = 2;

/// Frames per `[vm-async-q]` line when only the aggressive switch asks for it.
pub(crate) const COVERAGE_PERIOD: u64 = 60;

/// Strictly `"1"` turns a switch on; anything else (unset, empty, `0`,
/// `true`, ` 1`) leaves it off.
pub(crate) fn strict_one(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=0|shadow|1` (default `Off`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AsyncQueueMode {
    Off,
    /// Keeps serial GPU execution while running the W12-312 dependency-DAG
    /// scheduler and hazard oracle on every frame (`overlap_hazard_violations == 0`).
    Shadow,
    /// Routes title compute queues onto the second `MTLCommandQueue`
    /// synchronized with the primary queue via `MTLEvent` joins (direct/copy
    /// queues stay on `Lane::Direct`).
    On,
}

/// Whether an unset (or empty) switch of the Series S async pair
/// (`VICTORY_METAL_ASYNC_COMPUTE_QUEUE`, `VICTORY_METAL_ASYNC_CB_KEEP`) is on
/// by default: on Series S (`VICTORY_CONSOLE=series-s`) without native ray
/// tracing (`VICTORY_RT=native`, armed), the pair measured there. Series X,
/// and Series S with native ray tracing, keep it off until measured. An
/// explicit value, `0` included, is taken as given.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn series_default(value: Option<&OsStr>, console: crate::console::Console, rt: crate::rt::Mode) -> bool {
    value.is_none_or(OsStr::is_empty) && console == crate::console::Console::SeriesS && rt != crate::rt::Mode::Native
}

impl AsyncQueueMode {
    /// Strict backward-compatible parser: only exact `"1"` enables `On`, exact
    /// `"shadow"` enables `Shadow`, and anything else stays `Off`.
    pub(crate) fn parse(value: Option<&OsStr>) -> Self {
        match value.and_then(OsStr::to_str) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

/// The Metal queue a command buffer goes to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Lane {
    /// The primary queue: direct and copy queues, presents, uploads.
    #[default]
    Direct,
    /// The second queue: the title's compute queues.
    Compute,
}

impl Lane {
    pub(crate) const fn index(self) -> usize {
        match self {
            Lane::Direct => 0,
            Lane::Compute => 1,
        }
    }

    pub(crate) const fn other(self) -> Lane {
        match self {
            Lane::Direct => Lane::Compute,
            Lane::Compute => Lane::Direct,
        }
    }
}

/// Where one guest packet goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Lane(Lane),
    /// A compute-queue packet that must stay on the primary queue (MetalFX
    /// upscaling, ray tracing); it is ordered after the compute lane's work.
    FallbackDirect,
}

/// Renderer state an op uses that the title cannot fence: a packet holding
/// one stays on the primary queue, so every use of it keeps one order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Private {
    /// MetalFX upscaling.
    Upscale,
    /// The RT bridge's one `MTLFence` and scratch ring.
    Rt,
    /// The ambient stand-in helper (its cells, sky state, skin fills).
    Ambient,
}

/// The first renderer state a packet's ops use, if any: a packet holding
/// one stays on the primary queue, and it is the reason `[vm-async-q]` counts.
pub(crate) fn first_private(private: impl IntoIterator<Item = Option<Private>>) -> Option<Private> {
    private.into_iter().flatten().next()
}

/// The route of a packet of a guest queue of `kind`; `direct_only`: it
/// holds work that must stay on the primary queue.
pub(crate) fn route(active: bool, kind: u32, direct_only: bool) -> Route {
    if !active || kind != COMPUTE_KIND {
        Route::Lane(Lane::Direct)
    } else if direct_only {
        Route::FallbackDirect
    } else {
        Route::Lane(Lane::Compute)
    }
}

/// Cross-lane order: which boundary of the other lane each lane's next
/// command buffer must wait for. Boundaries are values of the lane's own
/// order event; each lane's are increasing.
#[derive(Debug, Default)]
pub(crate) struct Joins {
    /// The boundary of each lane's newest committed command buffer.
    committed: [u64; 2],
    /// The other lane's boundary each lane's committed buffers waited for:
    /// every later buffer of the lane is chained behind that wait.
    waited: [u64; 2],
    /// The other lane's boundary the lane's buffer begun last waited for
    /// (it or an earlier committed one). It counts as waited for only once
    /// that buffer is committed: a discarded or failed one waited for nothing.
    encoded: [u64; 2],
    /// The other lane's boundary each lane's next buffer must wait for.
    owed: [u64; 2],
    /// The lane's next buffer waits for everything the other lane has
    /// committed when it begins ([`Self::depend_on_latest`]).
    latest: [bool; 2],
    /// The compute-lane buffer being encoded holds depth copies: the direct
    /// lane reads their results, so it waits for that buffer once committed.
    compute_depth_copies: bool,
    /// Compute-lane flights not known complete, and serials a compute queue
    /// attached a signal to ([`Self::attached`]): (serial, boundary), in
    /// serial order.
    compute_flights: VecDeque<(u64, u64)>,
    /// `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1`: a compute-lane buffer
    /// waits only for the direct boundaries something orders it after
    /// ([`Self::target`]), not for every committed one.
    aggressive: bool,
    /// The direct-lane buffer being encoded holds depth copies: compute-lane
    /// readers of their planes wait for that buffer once committed (the
    /// mirror of `compute_depth_copies`; only read when `aggressive`).
    direct_depth_copies: bool,
    /// The direct-lane buffer being encoded holds an RT build (`MetalOp::Rt`):
    /// compute-lane `rayQuery` readers of its BLAS/TLAS wait for that buffer
    /// once committed (only a wait when `aggressive`).
    direct_rt: bool,
    /// The mirror of `compute_flights` for the direct lane: direct flights
    /// not known complete, failed ones (the newest committed boundary) and
    /// serials a direct queue attached a signal to. Kept whenever the lanes
    /// are on, read for waits only when `aggressive`; the shadow count
    /// ([`Self::coarse_only`]) reads it either way.
    direct_flights: VecDeque<(u64, u64)>,
    /// The compute lane's direct waits without the coarse join, either way.
    exact: Exact,
}

/// What the compute lane would wait for on the direct lane with `aggressive`
/// (passed waits, `latest`, direct depth copies and RT builds), kept also
/// when it is off: `owed`, `encoded` and `waited` mirror [`Joins`]' fields
/// for [`Lane::Compute`] without the coarse join. Equal to them when
/// `aggressive`; off, it changes no wait and feeds only [`Joins::coarse_only`].
#[derive(Debug, Default)]
struct Exact {
    owed: u64,
    encoded: u64,
    waited: u64,
    latest: bool,
}

impl Exact {
    const fn new() -> Self {
        Self { owed: 0, encoded: 0, waited: 0, latest: false }
    }

    fn owe(&mut self, boundary: u64) {
        self.owed = self.owed.max(boundary);
    }

    /// `direct`: the direct lane's newest committed boundary.
    fn target(&self, direct: u64) -> u64 {
        let target = self.owed.max(self.waited);
        if self.latest { target.max(direct) } else { target }
    }
}

/// Mirror-lane bookkeeping shared by both lanes' flight lists.
fn alias_into(flights: &mut VecDeque<(u64, u64)>, serial: u64) {
    let at = flights.partition_point(|&(s, _)| s < serial);
    if flights.get(at).is_some_and(|&(s, _)| s == serial) {
        // The lane's own flight: it is chained behind the lane's earlier work.
        return;
    }
    if let Some(&(_, boundary)) = at.checked_sub(1).and_then(|i| flights.get(i)) {
        flights.insert(at, (serial, boundary));
    }
}

fn boundary_of(flights: &VecDeque<(u64, u64)>, serial: u64) -> Option<u64> {
    flights.iter().find(|&&(s, _)| s == serial).map(|&(_, boundary)| boundary)
}

impl Joins {
    const fn new() -> Self {
        Self {
            committed: [0; 2], waited: [0; 2], encoded: [0; 2], owed: [0; 2], latest: [false; 2],
            compute_depth_copies: false, compute_flights: VecDeque::new(),
            aggressive: false, direct_depth_copies: false, direct_rt: false, direct_flights: VecDeque::new(),
            exact: Exact::new(),
        }
    }

    #[cfg(test)]
    fn aggressive() -> Self {
        Self { aggressive: true, ..Self::new() }
    }

    fn flights(&mut self, lane: Lane) -> &mut VecDeque<(u64, u64)> {
        match lane {
            Lane::Direct => &mut self.direct_flights,
            Lane::Compute => &mut self.compute_flights,
        }
    }

    /// A command buffer of `lane` with this serial and boundary was
    /// committed; flights up to `completed` are done.
    pub(crate) fn committed(&mut self, lane: Lane, serial: u64, boundary: u64, completed: u64) {
        let i = lane.index();
        self.committed[i] = self.committed[i].max(boundary);
        self.waited[i] = self.waited[i].max(self.encoded[i]);
        self.retire(completed);
        let flights = self.flights(lane);
        // A signal parked on this buffer's reserved serial
        // (`VICTORY_METAL_CB_COALESCE_V2`) attached an alias to the lane's
        // earlier boundary before the commit: the flight itself replaces it.
        flights.retain(|&(s, _)| s != serial);
        flights.push_back((serial, boundary));
        match lane {
            Lane::Compute => {
                self.exact.waited = self.exact.waited.max(self.exact.encoded);
                if std::mem::take(&mut self.compute_depth_copies) {
                    self.owe(Lane::Direct, boundary);
                }
            }
            Lane::Direct => {
                let depth = std::mem::take(&mut self.direct_depth_copies);
                let rt = std::mem::take(&mut self.direct_rt);
                if depth || rt {
                    self.owe_compute(boundary);
                }
            }
        }
    }

    /// A command buffer of `lane` got `serial` but was never committed to
    /// Metal (its recording failed). A fence or memory value the title
    /// attaches to that serial still comes after the lane's earlier work:
    /// the serial stands for the lane's newest committed boundary, so a
    /// wait on it from the other lane waits for that.
    pub(crate) fn failed(&mut self, lane: Lane, serial: u64, completed: u64) {
        self.retire(completed);
        let boundary = self.committed[lane.index()];
        if boundary != 0 {
            self.flights(lane).push_back((serial, boundary));
        }
    }

    /// A guest queue of `lane` attached a fence signal or deferred CPU work
    /// to the flight `serial` (its `metal_submission`). That serial may be
    /// a flight of the other lane its queue waited for: the queue's own work
    /// then has older serials, so the signal also stands for the lane's
    /// newest flight before `serial`, and a wait on it from the other lane
    /// waits for that boundary. A serial no queue of the lane attached to
    /// keeps the other lane's own order.
    pub(crate) fn attached(&mut self, lane: Lane, serial: u64, completed: u64) {
        self.retire(completed);
        if serial <= completed {
            return;
        }
        alias_into(self.flights(lane), serial);
    }

    /// Flights up to `completed` are done (the completion FIFO's prefix).
    pub(crate) fn retire(&mut self, completed: u64) {
        for flights in [&mut self.compute_flights, &mut self.direct_flights] {
            while flights.front().is_some_and(|&(serial, _)| serial <= completed) {
                flights.pop_front();
            }
        }
    }

    /// The buffer of `lane` being encoded holds depth copies.
    pub(crate) fn depth_copies(&mut self, lane: Lane) {
        match lane {
            Lane::Compute => self.compute_depth_copies = true,
            Lane::Direct => self.direct_depth_copies = true,
        }
    }

    /// The direct-lane buffer being encoded holds an RT build (`MetalOp::Rt`
    /// stays on the primary queue, [`Private::Rt`]): with `aggressive`, the
    /// compute lane's next buffer waits for it once committed.
    pub(crate) fn rt_build(&mut self) {
        self.direct_rt = true;
    }

    /// The compute lane must wait for the direct `boundary`: a wait with
    /// `aggressive`; off, the coarse join covers it and only [`Exact`] keeps it.
    fn owe_compute(&mut self, boundary: u64) -> bool {
        if self.aggressive {
            self.owe(Lane::Compute, boundary)
        } else {
            self.exact.owe(boundary);
            false
        }
    }

    /// A packet of `lane` comes after the flight `serial` (a fence or memory
    /// wait it passed on the GPU). True when this adds a wait.
    pub(crate) fn depend_on_flight(&mut self, lane: Lane, serial: u64, completed: u64) -> bool {
        self.retire(completed);
        let other = lane.other();
        let Some(boundary) = boundary_of(self.flights(other), serial) else {
            // The lane's own chain, or a flight complete.
            return false;
        };
        match lane {
            // Without `aggressive` a compute-lane buffer waits for every
            // committed direct boundary anyway.
            Lane::Compute => self.owe_compute(boundary),
            Lane::Direct => self.owe(lane, boundary),
        }
    }

    /// Shadow of `aggressive` (`[vm-async-q]`): whether a compute-lane
    /// buffer begun now waits for a direct boundary only because of the
    /// coarse join to everything committed on the direct lane. Reads the
    /// exact waits ([`Exact`]), so it counts the same with `aggressive` off.
    pub(crate) fn coarse_only(&self) -> bool {
        let direct = self.committed[Lane::Direct.index()];
        direct > self.exact.target(direct)
    }

    /// A packet of `lane` comes after everything the other lane commits
    /// before the lane's next buffer begins. True when this adds a wait now.
    pub(crate) fn depend_on_latest(&mut self, lane: Lane) -> bool {
        let raised = self.committed[lane.other().index()] > self.target(lane);
        self.latest[lane.index()] = true;
        if lane == Lane::Compute {
            self.exact.latest = true;
        }
        raised
    }

    /// A compute-queue packet was kept on the primary queue: the queue's
    /// later compute-lane packets come after it. With `aggressive` a wait
    /// (`latest`; true then); off, the coarse join covers it.
    pub(crate) fn fallback_orders_compute(&mut self) -> bool {
        if self.aggressive {
            self.depend_on_latest(Lane::Compute);
        } else {
            self.exact.latest = true;
        }
        self.aggressive
    }

    fn owe(&mut self, lane: Lane, boundary: u64) -> bool {
        let raised = boundary > self.target(lane);
        let owed = &mut self.owed[lane.index()];
        *owed = (*owed).max(boundary);
        if lane == Lane::Compute {
            self.exact.owe(boundary);
        }
        raised
    }

    /// The other lane's boundary a buffer of `lane` begun now waits for, or
    /// one it is already chained behind.
    fn target(&self, lane: Lane) -> u64 {
        let i = lane.index();
        let mut target = self.owed[i].max(self.waited[i]);
        // A compute-lane buffer waits for every committed direct boundary,
        // unless `aggressive`: then only for what the title orders (passed
        // waits, `latest`) and direct depth copies, as the direct lane does.
        if (lane == Lane::Compute && !self.aggressive) || self.latest[i] {
            target = target.max(self.committed[lane.other().index()]);
        }
        target
    }

    /// Whether the open buffer of `lane` (the one begun last) must end: the
    /// lane owes a wait it did not encode, and a wait only goes at a start.
    pub(crate) fn owes(&mut self, lane: Lane) -> bool {
        let i = lane.index();
        let target = self.target(lane);
        let owes = target > self.encoded[i];
        if !owes {
            // The open buffer covers everything committed so far.
            self.latest[i] = false;
            if lane == Lane::Compute {
                // Off, it also covers the exact wait `aggressive` would split
                // it for (a no-op with `aggressive`: `Exact` is the target).
                let direct = self.committed[Lane::Direct.index()];
                self.exact.encoded = self.exact.encoded.max(self.exact.target(direct));
                self.exact.latest = false;
            }
        }
        owes
    }

    /// A command buffer of `lane` begins: the other lane's boundary it must
    /// wait for on the GPU, if any. Every value returned was committed. The
    /// wait counts once the buffer is committed ([`Self::committed`]).
    pub(crate) fn begin(&mut self, lane: Lane) -> Option<u64> {
        let i = lane.index();
        let target = self.target(lane);
        self.owed[i] = target;
        self.latest[i] = false;
        self.encoded[i] = target;
        if lane == Lane::Compute {
            let exact = self.exact.target(self.committed[Lane::Direct.index()]);
            self.exact.owed = exact;
            self.exact.encoded = exact;
            self.exact.latest = false;
        }
        (target > self.waited[i]).then_some(target)
    }

    /// `VICTORY_METAL_RT_ORDERED_SETTLE` (`metal_rt_ordered_settle`): the
    /// newest compute-lane flight not known complete that the direct lane
    /// (where the RT op is encoded) is ordered after, 0 if none. That is
    /// every compute boundary a direct buffer waited for, the open one began
    /// with, or the next one owes (a passed wait, `latest`, compute depth
    /// copies), mapped to the newest flight whose boundary it covers. A
    /// failed compute buffer stands at the boundary before it, and an alias
    /// a compute queue attached is a serial at or after the flight it
    /// stands for: either only moves the result later. Flights up to
    /// `completed` are dropped first.
    pub(crate) fn ordered_compute_serial(&mut self, completed: u64) -> u64 {
        self.retire(completed);
        let d = Lane::Direct.index();
        let mut boundary = self.owed[d].max(self.waited[d]).max(self.encoded[d]);
        if self.latest[d] {
            boundary = boundary.max(self.committed[Lane::Compute.index()]);
        }
        if boundary == 0 { return 0; }
        self.compute_flights.iter()
            .filter(|&&(_, b)| b != 0 && b <= boundary)
            .map(|&(serial, _)| serial)
            .max()
            .unwrap_or(0)
    }
}

/// Upload event values committed on the primary queue and not known
/// complete. A compute-lane buffer waits on the GPU only for the value
/// committed when it began; one committed later must be complete before
/// that buffer commits ([`Self::behind`]). The uploads wait only for
/// compute work committed before them, never for that buffer, so the CPU
/// wait always ends.
#[derive(Debug, Default)]
pub(crate) struct UploadSeqs {
    running: BTreeSet<u64>,
}

impl UploadSeqs {
    pub(crate) fn committed(&mut self, value: u64) {
        self.running.insert(value);
    }

    /// The upload signaling `value` ran (or failed): it writes nothing more.
    pub(crate) fn completed(&mut self, value: u64) {
        self.running.remove(&value);
    }

    /// For a compute-lane buffer that waited on the GPU for `waited`: the
    /// newest upload committed after it and still running, if any.
    pub(crate) fn behind(&self, waited: u64) -> Option<u64> {
        self.running.range(waited.saturating_add(1)..).next_back().copied()
    }

    /// Whether an upload after `waited`, up to `target`, still runs.
    pub(crate) fn running_through(&self, waited: u64, target: u64) -> bool {
        self.running.range(waited.saturating_add(1)..=target).next().is_some()
    }
}

/// Per-frame counters (`MetalQueueLanes`).
#[derive(Default)]
pub(crate) struct Counters {
    /// Command buffers begun on the compute lane.
    pub(crate) cbs: AtomicU64,
    /// Command buffers begun on the direct lane while the lanes are on.
    pub(crate) direct_cbs: AtomicU64,
    /// Cross-lane dependencies a passed wait added.
    pub(crate) cross_signals: AtomicU64,
    /// Cross-lane waits encoded at a buffer's start.
    pub(crate) cross_waits: AtomicU64,
    /// Compute-queue packets kept on the primary queue.
    pub(crate) fallback_direct: AtomicU64,
    /// Open buffers committed for a lane switch or a cross-lane wait.
    pub(crate) lane_commits: AtomicU64,
    /// Upload waits encoded in compute-lane buffers.
    pub(crate) upload_waits: AtomicU64,
    /// Compute-lane commits held on the CPU for an upload committed after
    /// the buffer began ([`UploadSeqs::behind`]).
    pub(crate) upload_commit_waits: AtomicU64,
    /// CPU waits before an RT read ([`settle_target`]): a run's first TLAS
    /// instance read, or a ring partition reused mid-frame.
    pub(crate) rt_settles: AtomicU64,
    /// Of those, waits cut short by their bound, a shutdown request or a
    /// lost device (`wait_bounded`).
    pub(crate) rt_settle_timeouts: AtomicU64,
    /// Of those, waits that failed at once: a buffer at or before theirs
    /// had already outlasted a bound and not completed ([`known_stalled`]).
    pub(crate) rt_settle_fast_fails: AtomicU64,
    /// Top levels deferred unread because the wait before their instance
    /// read gave up (`settle_lanes`).
    pub(crate) rt_settle_defers: AtomicU64,
}

/// Per-frame routing coverage (`[vm-async-q]`): where compute-queue packets
/// went, why one stayed on the primary queue, and what each compute-lane
/// buffer waited for on the direct lane.
#[derive(Default)]
pub(crate) struct Coverage {
    /// Compute-queue packets encoded on the compute lane.
    pub(crate) routed: AtomicU64,
    /// Compute-queue packets kept on the primary queue, by [`Private`].
    pub(crate) fallback_upscale: AtomicU64,
    pub(crate) fallback_rt: AtomicU64,
    pub(crate) fallback_ambient: AtomicU64,
    /// Compute-lane buffers begun.
    pub(crate) compute_cbs: AtomicU64,
    /// Of them, those whose direct-lane wait is only the coarse join to
    /// everything committed ([`Joins::coarse_only`]): waited for with
    /// aggressive off, skipped (true overlap) with it on.
    pub(crate) coarse_only: AtomicU64,
    /// Direct waits a compute-lane buffer owes, by cause (aggressive).
    pub(crate) join_flight: AtomicU64,
    pub(crate) join_latest: AtomicU64,
    pub(crate) join_depth: AtomicU64,
    pub(crate) join_rt: AtomicU64,
    /// Compute-lane buffers that began with no direct-lane wait.
    pub(crate) no_direct_wait: AtomicU64,
}

impl Coverage {
    fn take(&self) -> [u64; 11] {
        [&self.routed, &self.fallback_upscale, &self.fallback_rt, &self.fallback_ambient, &self.compute_cbs,
            &self.coarse_only, &self.join_flight, &self.join_latest, &self.join_depth, &self.join_rt, &self.no_direct_wait]
            .map(|c| c.swap(0, Ordering::Relaxed))
    }

    pub(crate) fn fallback(&self, private: Private) -> &AtomicU64 {
        match private {
            Private::Upscale => &self.fallback_upscale,
            Private::Rt => &self.fallback_rt,
            Private::Ambient => &self.fallback_ambient,
        }
    }

    /// The `[vm-async-q]` line for one frame's counts.
    fn line(frame: u64, aggressive: bool, c: [u64; 11]) -> String {
        let [routed, upscale, rt, ambient, cbs, coarse, flight, latest, depth, join_rt, none] = c;
        let fallback = upscale + rt + ambient;
        format!(
            "[vm-async-q] frame={frame} aggressive={} routed={routed} fallback={fallback} fallback_upscale={upscale} \
             fallback_rt={rt} fallback_ambient={ambient} compute_cbs={cbs} coarse_only={coarse} \
             join_flight={flight} join_latest={latest} join_depth={depth} join_rt={join_rt} no_direct_wait={none}",
            u8::from(aggressive)
        )
    }
}

impl Counters {
    pub(crate) fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    fn take(&self) -> [u64; 12] {
        [&self.cbs, &self.direct_cbs, &self.cross_signals, &self.cross_waits, &self.fallback_direct, &self.lane_commits, &self.upload_waits,
            &self.upload_commit_waits, &self.rt_settles, &self.rt_settle_timeouts, &self.rt_settle_fast_fails, &self.rt_settle_defers]
            .map(|c| c.swap(0, Ordering::Relaxed))
    }
}

/// Whether a frame logs its `[vm-async-q]` line: every frame with the lane
/// telemetry or the frame profile on, else every [`COVERAGE_PERIOD`] frames
/// with `aggressive` (the counts add up in between), else never.
fn coverage_due(verbose: bool, aggressive: bool, frame: u64) -> bool {
    verbose || (aggressive && frame.is_multiple_of(COVERAGE_PERIOD))
}

/// The command buffer an RT read's CPU wait goes to (`metal_rt_exec`'s
/// `GuestMemory`): `serial`, or every committed one (`latest`), if it has
/// not completed. Never one past `latest`: the buffer being encoded
/// is not committed, and its own encoding thread would wait for ever. Every
/// committed buffer completes without it: a lane's buffer waits on the GPU
/// only for committed boundaries of the other lane ([`Joins::begin`]).
pub(crate) fn settle_target(serial: Option<u64>, latest: u64, completed: u64) -> Option<u64> {
    let target = serial.unwrap_or(latest);
    (target <= latest && target > completed).then_some(target)
}

/// Whether a bounded RT wait for `target` fails at once: an earlier one gave
/// up with `stalled` the oldest buffer not complete (0: none), and that one
/// has still not completed. Completion follows commit order, so `target`
/// (at or past it) cannot complete first; each ring rescue or top level of
/// a stalled GPU then costs no further budget. Once `stalled` completes,
/// waits are bounded afresh.
pub(crate) fn known_stalled(stalled: u64, target: u64, completed: u64) -> bool {
    stalled != 0 && completed < stalled && target >= stalled
}

/// After a bounded wait for `target` timed out, `completed` reread: the
/// buffer to record as stalled, the oldest not complete (at most `target`),
/// or `None` when `target` completed in between (the wait succeeded). A mark
/// past `target` would fail a later wait for a healthy buffer at once.
pub(crate) fn stall_mark(target: u64, completed: u64) -> Option<u64> {
    (completed < target).then(|| completed.saturating_add(1))
}

#[cfg(windows)]
pub(crate) use metal::*;

#[cfg(windows)]
mod metal {
    use super::{Counters, Coverage, Joins, Lane, Private, Route, UploadSeqs, coverage_due, route, stall_mark, strict_one};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::Duration;
    use victory_metal::{CommandBuffer, Device, Queue, ResidencySet, events::Event};
    use super::super::metal_rt_exec::SettleOutcome;
    use super::super::metal_rt_ordered_settle::{self as ordered_settle, Saving};
    use super::super::metal_async_cb_keep::Close;

    /// The lanes are on: the switch is set, Metal renders, the queue exists.
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static QUEUE: OnceLock<Queue> = OnceLock::new();
    static JOINS: Mutex<Joins> = Mutex::new(Joins::new());
    static COUNTERS: OnceLock<Counters> = OnceLock::new();
    static COVERAGE: OnceLock<Coverage> = OnceLock::new();
    /// `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1` took effect (the lanes are on).
    static AGGRESSIVE: AtomicBool = AtomicBool::new(false);
    static UPLOADS: OnceLock<Uploads> = OnceLock::new();

    thread_local! {
        static LANE: Cell<Lane> = const { Cell::new(Lane::Direct) };
        static SHADOW_GUEST_LANE: Cell<Lane> = const { Cell::new(Lane::Direct) };
    }

    /// Original guest queue lane captured in `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow`.
    pub(crate) fn shadow_guest_lane() -> Lane {
        SHADOW_GUEST_LANE.with(Cell::get)
    }

    fn joins() -> std::sync::MutexGuard<'static, Joins> {
        JOINS.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn counters() -> &'static Counters {
        COUNTERS.get_or_init(Counters::default)
    }

    fn coverage() -> &'static Coverage {
        COVERAGE.get_or_init(Coverage::default)
    }

    fn switch(name: &str) -> bool {
        strict_one(std::env::var_os(name).as_deref())
    }

    /// `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=0|shadow|1`; unset is `1` on Series S
    /// without `VICTORY_RT=native` ([`super::series_default`]).
    pub(crate) fn mode() -> super::AsyncQueueMode {
        static MODE: OnceLock<super::AsyncQueueMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            let raw = std::env::var_os("VICTORY_METAL_ASYNC_COMPUTE_QUEUE");
            if super::series_default(raw.as_deref(), crate::console::current(), crate::rt::mode()) {
                tracing::info!("VICTORY_METAL_ASYNC_COMPUTE_QUEUE unset: on (the Series S default without VICTORY_RT=native)");
                super::AsyncQueueMode::On
            } else {
                super::AsyncQueueMode::parse(raw.as_deref())
            }
        })
    }

    /// `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1`: a compute-lane buffer
    /// waits only for the direct boundaries the title orders it after
    /// (passed fence and memory waits, unmet waits at a present, name
    /// switches, its queue's packets kept on the primary queue) and for
    /// direct-lane depth copies, not for everything committed on the direct
    /// lane ([`Joins::target`]). Needs `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1`.
    fn aggressive_requested() -> bool {
        switch("VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE")
    }

    /// `VICTORY_METAL_QUEUE_LANES=1`.
    fn telemetry() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_METAL_QUEUE_LANES"))
    }

    pub(crate) fn active() -> bool {
        ACTIVE.load(Ordering::Relaxed)
    }

    /// The bound on an RT read's CPU wait ([`wait_bounded`]), as the first
    /// stage of the shutdown drain (`metal_shutdown::request`): a stalled
    /// GPU never holds the submit thread, or a process exit, for ever.
    const RT_WAIT_BUDGET: std::time::Duration = std::time::Duration::from_secs(5);

    /// The oldest buffer not complete when a bounded RT wait last gave up
    /// (0: none): [`super::known_stalled`].
    static STALLED: AtomicU64 = AtomicU64::new(0);

    /// Waits for committed `target`, bounded ([`RT_WAIT_BUDGET`], a shutdown
    /// request, a lost device), or fails at once behind a buffer known
    /// stalled. True once it completed.
    fn wait_bounded(target: u64) -> bool {
        Counters::add(&counters().rt_settles, 1);
        wait_bounded_uncounted(target)
    }

    /// [`wait_bounded`] without counting a settle: the first stage of a
    /// two-stage shadow settle ([`ordered_settle::wait_stages`]), whose second
    /// stage counts it.
    fn wait_bounded_uncounted(target: u64) -> bool {
        use super::super::metal_render::{completed_submission, wait_submission_bounded};
        let stalled = STALLED.load(Ordering::Acquire);
        if super::known_stalled(stalled, target, completed_submission()) {
            Counters::add(&counters().rt_settle_timeouts, 1);
            Counters::add(&counters().rt_settle_fast_fails, 1);
            return false;
        }
        if wait_submission_bounded(target, std::time::Instant::now() + RT_WAIT_BUDGET) {
            // The stalled buffer, if any, completed: the next wait gets its budget.
            let _ = STALLED.compare_exchange(stalled, 0, Ordering::AcqRel, Ordering::Relaxed);
            return true;
        }
        let Some(mark) = stall_mark(target, completed_submission()) else {
            // It completed between the timeout and the reread.
            let _ = STALLED.compare_exchange(stalled, 0, Ordering::AcqRel, Ordering::Relaxed);
            return true;
        };
        STALLED.store(mark, Ordering::Release);
        Counters::add(&counters().rt_settle_timeouts, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(target, "Metal RT: a wait for committed GPU work timed out or was cut short by a shutdown"));
        false
    }

    /// With the lanes on, before an RT run reads TLAS instances on the CPU:
    /// if the newest committed buffer of either lane has not completed,
    /// waits for it (and, completion following commit order, for
    /// everything committed before it). Every producer of the table
    /// committed before the run, a compute-lane flight or a direct-lane
    /// buffer an encoder split committed ahead of the RT op, has landed then:
    /// torn transforms, masks, pointers, BLAS addresses or a zero BLAS about
    /// to be filled alike. Never the buffer being encoded ([`super::settle_target`]).
    ///
    /// `VICTORY_METAL_RT_ORDERED_SETTLE=shadow`, where the ordered settle would
    /// wait less: `at_ordered` runs once the ordered target completed, between
    /// the two stages of [`ordered_settle::wait_stages`], so the RT read takes
    /// its parity sample there ([`ordered_parity`]); `shadow0`: before any
    /// wait. Never otherwise. `skip`: waits only for a pending attached CPU
    /// write (`metal_rt_ordered_settle`).
    pub(crate) fn settle_lanes(at_ordered: &mut dyn FnMut()) -> SettleOutcome {
        settle_lanes_reading(&mut || None, at_ordered)
    }

    /// [`settle_lanes`]; `skip_overlap` asks `reads` for the pages the run
    /// reads (`None`: unknown) and waits only for a pending attached CPU
    /// write that meets them.
    pub(crate) fn settle_lanes_reading(
        reads: &mut dyn FnMut() -> Option<ordered_settle::ReadSet>,
        at_ordered: &mut dyn FnMut(),
    ) -> SettleOutcome {
        use super::super::metal_render::{completed_submission, latest_submission};
        if !active() { return SettleOutcome::Idle; }
        let latest = latest_submission();
        let completed = completed_submission();
        let full = super::settle_target(None, latest, completed);
        // `VICTORY_METAL_RT_TARGETED_SETTLE`: up to the newest producer only.
        let base = super::super::metal_rt_producer_track::settle_target(full, completed);
        // `VICTORY_METAL_RT_ORDERED_SETTLE`: up to the newest one the RT op is ordered after.
        let (target, saving) = ordered_target(base, completed, reads);
        let _site = super::super::metal_fence_sites::guard(super::super::metal_fence_sites::Site::RtSettle);
        let clock = std::time::Instant::now();
        let done = ordered_settle::wait_stages(
            ordered_settle::mode(),
            target,
            saving,
            // Shadow narrowed: the stage to the ordered target is not a settle of its own.
            &mut |serial| if Some(serial) == target { wait_bounded(serial) } else { wait_bounded_uncounted(serial) },
            at_ordered,
            &mut || clock.elapsed().as_micros() as u64,
            &ordered_settle::STATS,
        );
        let outcome = ordered_settle::settle_outcome(ordered_settle::mode(), done, &ordered_settle::STATS);
        if outcome == SettleOutcome::TimedOut {
            Counters::add(&counters().rt_settle_defers, 1);
        }
        outcome
    }

    /// `skip_overlap`, title memory's views moved after the run's settle:
    /// [`settle_lanes_reading`] again with no read set, so it waits as
    /// `skip` does. Counted (`overlap_regen`).
    pub(crate) fn settle_again() -> SettleOutcome {
        ordered_settle::STATS.regen();
        settle_lanes_reading(&mut || None, &mut || {})
    }

    /// `skip_overlap`: the mapping changes of title memory begun so far,
    /// `None` while one is under way (`watch::mapping_activity`, moved by
    /// every remap guard before the OS change); other modes, a constant.
    pub(crate) fn views() -> Option<u64> {
        if ordered_settle::mode() != ordered_settle::Mode::SkipOverlap { return Some(0); }
        crate::watch::mapping_activity()
    }

    /// The settle target under `VICTORY_METAL_RT_ORDERED_SETTLE`, from W12-192's `base`.
    fn ordered_target(
        base: Option<u64>,
        completed: u64,
        reads: &mut dyn FnMut() -> Option<ordered_settle::ReadSet>,
    ) -> (Option<u64>, Saving) {
        use super::super::metal_rt_producer_track::PRODUCERS;
        ordered_settle::choose_overlap(ordered_settle::mode(), base, || ordered_settle::Bounds {
            direct: PRODUCERS.direct_write.load(Ordering::Acquire),
            compute: joins().ordered_compute_serial(completed),
            cpu: PRODUCERS.cpu.load(Ordering::Acquire),
        }, || {
            // Every physical view of a range: a write through one view meets a read through another.
            let mut canon = |va, len, emit: &mut dyn FnMut(u64, u64)| {
                super::super::title_memory::title_memory_alias_spans(va, len, emit)
            };
            ordered_settle::PENDING.overlap(reads, completed, &mut canon)
        }, completed, &ordered_settle::STATS)
    }

    /// The parity sample's verdict: the instances read before the wait
    /// equal those read after it.
    pub(crate) fn ordered_parity(same: bool) {
        ordered_settle::STATS.parity(same);
    }

    /// With the lanes on, before an RT ring partition last used by
    /// `serial` is reused mid-frame: waits for it if committed (bounded,
    /// [`wait_bounded`]). True once it completed.
    pub(crate) fn settle_serial(serial: u64) -> bool {
        use super::super::metal_render::{completed_submission, latest_submission};
        if !active() { return false; }
        match super::settle_target(Some(serial), latest_submission(), completed_submission()) {
            Some(target) => {
                let _site = super::super::metal_fence_sites::guard(super::super::metal_fence_sites::Site::RtRing);
                wait_bounded(target)
            }
            None => serial <= completed_submission(),
        }
    }

    /// Before the first title-memory wrapper: `VICTORY_METAL_WRAP_UNTRACKED=1`.
    /// Untracked wrappers need the order event that chains command buffers
    /// and orders encoders without intra fences; without it they stay tracked.
    pub(crate) fn init_wrap_mode(device: &Device, renders: bool) {
        let mut untracked = switch("VICTORY_METAL_WRAP_UNTRACKED");
        if untracked && !(renders && super::super::metal_render::has_memory_order(device)) {
            tracing::warn!("VICTORY_METAL_WRAP_UNTRACKED=1 ignored: no native rendering or no Metal order event, title-memory wrappers stay tracked");
            untracked = false;
        }
        victory_metal::set_title_wraps_untracked(untracked);
        if untracked {
            tracing::info!("Metal title-memory wrappers untracked (VICTORY_METAL_WRAP_UNTRACKED=1)");
            super::super::metal_lever_telemetry::activate(super::super::metal_lever_telemetry::Lever::WrapUntracked);
        }
    }

    /// Right after the primary queue, before any residency set is added
    /// ([`add_residency_set`]). `renders`: native rendering with open buffers.
    /// The lanes turn on only once the queue and every event they use exist
    /// (both lanes' order events, the upload event); otherwise every queue
    /// stays on the primary queue.
    pub(crate) fn init_queue(device: &Device, renders: bool) {
        use super::super::metal_fgraph_probe as fgraph_probe;
        match mode() {
            super::AsyncQueueMode::Off => {
                if aggressive_requested() {
                    tracing::warn!("VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1 ignored: VICTORY_METAL_ASYNC_COMPUTE_QUEUE is not 1");
                }
                if fgraph_probe::requested() {
                    init_probe_queue(device, renders);
                }
                return;
            }
            super::AsyncQueueMode::Shadow => {
                tracing::info!("VICTORY_METAL_ASYNC_COMPUTE_QUEUE=shadow: serial GPU execution with W12-312 dependency-DAG hazard oracle active");
                if fgraph_probe::requested() {
                    tracing::warn!("VICTORY_METAL_FGRAPH_PROBE ignored: VICTORY_METAL_ASYNC_COMPUTE_QUEUE is set");
                }
                return;
            }
            super::AsyncQueueMode::On => {
                if fgraph_probe::requested() {
                    tracing::warn!("VICTORY_METAL_FGRAPH_PROBE ignored: VICTORY_METAL_ASYNC_COMPUTE_QUEUE is set");
                }
            }
        }
        if !renders {
            tracing::warn!("VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1 ignored: Metal does not render natively");
            return;
        }
        let queue = match device.new_queue(64) {
            Ok(queue) => queue,
            Err(error) => {
                tracing::error!(%error, "Metal async compute queue unavailable: every queue stays on the primary queue");
                return;
            }
        };
        let uploads = match Event::new(device) {
            Ok(event) => Uploads {
                event, next: AtomicU64::new(0), committed: AtomicU64::new(0), waited: AtomicU64::new(0),
                state: Mutex::default(), done: Condvar::new(),
            },
            Err(error) => {
                tracing::error!(%error, "Metal async compute upload event unavailable: every queue stays on the primary queue");
                return;
            }
        };
        if !super::super::metal_render::init_lane_orders(device) {
            tracing::error!("Metal async compute order events unavailable: every queue stays on the primary queue");
            return;
        }
        if UPLOADS.set(uploads).is_err() || QUEUE.set(queue).is_err() {
            return;
        }
        let aggressive = aggressive_requested();
        joins().aggressive = aggressive;
        AGGRESSIVE.store(aggressive, Ordering::Relaxed);
        ACTIVE.store(true, Ordering::Release);
        tracing::info!(telemetry = telemetry(), aggressive, "Metal async compute queue on: title compute queues encode on a second MTLCommandQueue");
    }

    /// `VICTORY_METAL_FGRAPH_PROBE` with the lanes off: the second queue
    /// exists (its residency sets mirror the primary queue's,
    /// [`add_residency_set`]) and the lanes stay off ([`active`] is false):
    /// only the probe's side buffers use it.
    fn init_probe_queue(device: &Device, renders: bool) {
        use super::super::metal_fgraph_probe as fgraph_probe;
        if !renders {
            tracing::warn!("VICTORY_METAL_FGRAPH_PROBE ignored: Metal does not render natively");
            return;
        }
        if !super::super::metal_render::init_probe_order(device) {
            tracing::error!("VICTORY_METAL_FGRAPH_PROBE ignored: no order event for its side buffers");
            return;
        }
        let event = match Event::new(device) {
            Ok(event) => event,
            Err(error) => {
                tracing::error!(%error, "VICTORY_METAL_FGRAPH_PROBE ignored: no join event");
                return;
            }
        };
        let queue = match device.new_queue(64) {
            Ok(queue) => queue,
            Err(error) => {
                tracing::error!(%error, "VICTORY_METAL_FGRAPH_PROBE ignored: no second queue");
                return;
            }
        };
        if QUEUE.set(queue).is_err() {
            return;
        }
        fgraph_probe::activate(event);
    }

    /// The second queue, when it exists (the lanes or the frame graph probe).
    pub(crate) fn second_queue() -> Option<&'static Queue> {
        QUEUE.get()
    }

    /// Every residency set the primary queue has, the compute lane has too.
    pub(crate) fn add_residency_set(primary: &Queue, set: &ResidencySet) {
        primary.add_residency_set(set);
        if let Some(queue) = QUEUE.get() {
            queue.add_residency_set(set);
        }
    }

    /// The lane of the command buffer this thread encodes or commits.
    pub(crate) fn current() -> Lane {
        if !active() { return Lane::Direct; }
        LANE.with(Cell::get)
    }

    /// The queue for a new command buffer of this thread's lane.
    pub(crate) fn queue_for(primary: &Queue) -> &Queue {
        match (current(), QUEUE.get()) {
            (Lane::Compute, Some(queue)) => queue,
            _ => primary,
        }
    }

    /// While alive, this thread encodes and commits for `lane`.
    pub(crate) struct LaneScope {
        prev_lane: Option<Lane>,
        prev_shadow_guest: Option<Lane>,
    }

    impl Drop for LaneScope {
        fn drop(&mut self) {
            if let Some(previous) = self.prev_lane {
                LANE.with(|lane| lane.set(previous));
            }
            if let Some(previous) = self.prev_shadow_guest {
                SHADOW_GUEST_LANE.with(|lane| lane.set(previous));
            }
        }
    }

    pub(crate) fn enter(lane: Lane) -> LaneScope {
        if !active() {
            return LaneScope { prev_lane: None, prev_shadow_guest: None };
        }
        LaneScope {
            prev_lane: Some(LANE.with(|cell| cell.replace(lane))),
            prev_shadow_guest: None,
        }
    }

    /// The lane of a packet of a guest queue of `kind`, for the time it is
    /// encoded. `private`: the first renderer state its ops use, which keeps it on the primary queue.
    pub(crate) fn enter_guest(kind: u32, private: impl FnOnce() -> Option<Private>) -> LaneScope {
        if !active() {
            if mode() == super::AsyncQueueMode::Shadow {
                let guest = if kind == super::COMPUTE_KIND { Lane::Compute } else { Lane::Direct };
                let prev = SHADOW_GUEST_LANE.with(|cell| cell.replace(guest));
                return LaneScope { prev_lane: None, prev_shadow_guest: Some(prev) };
            }
            return LaneScope { prev_lane: None, prev_shadow_guest: None };
        }
        let private = if kind == super::COMPUTE_KIND { private() } else { None };
        let lane = match route(true, kind, private.is_some()) {
            Route::Lane(lane) => {
                if lane == Lane::Compute {
                    Counters::add(&coverage().routed, 1);
                }
                lane
            }
            Route::FallbackDirect => {
                Counters::add(&counters().fallback_direct, 1);
                if let Some(private) = private {
                    Counters::add(coverage().fallback(private), 1);
                }
                let mut joins = joins();
                // After the work its queue already put on the compute lane.
                if joins.depend_on_latest(Lane::Direct) {
                    Counters::add(&counters().cross_signals, 1);
                }
                // Aggressive: the queue's later compute-lane packets come
                // after this one, which the coarse join no longer covers.
                if joins.fallback_orders_compute() {
                    Counters::add(&coverage().join_latest, 1);
                }
                Lane::Direct
            }
        };
        enter(lane)
    }

    fn guest_lane(kind: u32) -> Lane {
        match route(true, kind, false) {
            Route::Lane(lane) => lane,
            Route::FallbackDirect => Lane::Direct,
        }
    }

    /// A line of a guest queue of `kind` passed a fence or memory wait the
    /// flight `serial` satisfies on the GPU.
    pub(crate) fn depend_on_flight(kind: u32, serial: u64) {
        if !active() { return; }
        let completed = super::super::metal_render::completed_submission();
        let lane = guest_lane(kind);
        if joins().depend_on_flight(lane, serial, completed) {
            Counters::add(&counters().cross_signals, 1);
            if lane == Lane::Compute {
                Counters::add(&coverage().join_flight, 1);
            }
        }
    }

    /// A guest queue of `kind` attaches a fence signal or deferred CPU work
    /// to the flight `serial`, before it is attached ([`Joins::attached`]).
    pub(crate) fn attached(kind: u32, serial: u64) {
        if !active() { return; }
        let completed = super::super::metal_render::completed_submission();
        joins().attached(guest_lane(kind), serial, completed);
    }

    /// A line of a guest queue of `kind` passed a wait unmet (at a present):
    /// it comes after everything committed on the other lane (resolved when
    /// the lane's next buffer begins).
    pub(crate) fn depend_on_latest(kind: u32) {
        if !active() { return; }
        let lane = guest_lane(kind);
        if joins().depend_on_latest(lane) {
            Counters::add(&counters().cross_signals, 1);
            if lane == Lane::Compute {
                Counters::add(&coverage().join_latest, 1);
            }
        }
    }

    /// Both lanes' next buffers start after everything committed on the
    /// other (a GPU name switch: one page, one name, on either queue).
    pub(crate) fn full_join() {
        if !active() { return; }
        let mut joins = joins();
        joins.depend_on_latest(Lane::Direct);
        joins.depend_on_latest(Lane::Compute);
    }

    /// Whether the open buffer of `open` must be committed before this
    /// thread encodes: it is another lane's, or this lane now owes a wait
    /// it could only encode at a buffer's start, or an upload committed
    /// after it began (compute lane). `None`: it may stay open.
    pub(crate) fn close_reason(open: Lane) -> Option<Close> {
        if !active() { return None; }
        let lane = current();
        let close = if open != lane {
            Some(Close::LaneSwitch)
        } else if joins().owes(lane) {
            Some(Close::Owes)
        } else if uploads_behind(lane) {
            Some(Close::Uploads)
        } else {
            None
        };
        if close.is_some() {
            Counters::add(&counters().lane_commits, 1);
        }
        close
    }

    /// `VICTORY_METAL_ASYNC_CB_KEEP=1`: the open compute buffer closes for
    /// an upload foreseen at the submission's start.
    pub(crate) fn count_lane_commit() {
        Counters::add(&counters().lane_commits, 1);
    }

    /// `VICTORY_METAL_ASYNC_CB_KEEP=shadow`, read-only: the compute lane's
    /// join target and the newest committed upload.
    pub(crate) fn keep_probe() -> (u64, u64) {
        let target = joins().target(Lane::Compute);
        (target, UPLOADS.get().map_or(0, |uploads| uploads.committed.load(Ordering::Acquire)))
    }

    /// `VICTORY_METAL_ASYNC_CB_KEEP`: the waits the compute-lane buffer begun
    /// last began with (cross-lane join, upload).
    pub(crate) fn keep_began() -> (u64, u64) {
        let encoded = joins().encoded[Lane::Compute.index()];
        (encoded, UPLOADS.get().map_or(0, |uploads| uploads.waited.load(Ordering::Relaxed)))
    }

    /// Whether the compute-lane buffer being encoded must end before its
    /// next pass: an upload was committed after it began, and what follows
    /// may sample it.
    pub(crate) fn must_split(lane: Lane) -> bool {
        if !active() || !uploads_behind(lane) { return false; }
        Counters::add(&counters().lane_commits, 1);
        true
    }

    thread_local! {
        /// `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE`: the commit order a
        /// lent compute buffer's close took ([`hold_order_for_upload_close`]),
        /// for that buffer's commit on this thread ([`order_commit`]).
        static HELD_ORDER: std::cell::RefCell<CommitOrder> = const { std::cell::RefCell::new(None) };
    }

    /// `VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE`, before a lent compute
    /// buffer commits for an upload: takes the commit order and keeps it for
    /// that commit unless an upload committed after the buffer began still
    /// runs ([`order_commit`]'s own test). Uploads commit only under the
    /// order, so none can fall behind the buffer before its commit, and the
    /// commit never waits on the CPU (it runs under the heaps lock).
    /// `false`: the order is not held; the buffer stays open.
    pub(crate) fn hold_order_for_upload_close() -> bool {
        let Some(order) = order_side_buffer() else { return false };
        let behind = UPLOADS.get().is_some_and(|uploads| {
            let waited = uploads.waited.load(Ordering::Relaxed);
            uploads.state.lock().unwrap_or_else(|e| e.into_inner()).seqs.behind(waited).is_some()
        });
        if behind { return false; }
        HELD_ORDER.with_borrow_mut(|held| *held = Some(order));
        true
    }

    /// Drops an order [`hold_order_for_upload_close`] kept that no commit
    /// took (a commit refused before `order_commit`, at a shutdown).
    pub(crate) fn release_held_order() {
        drop(HELD_ORDER.with_borrow_mut(Option::take));
    }

    fn uploads_behind(lane: Lane) -> bool {
        lane == Lane::Compute && UPLOADS.get().is_some_and(|uploads| {
            uploads.committed.load(Ordering::Acquire) > uploads.waited.load(Ordering::Relaxed)
        })
    }

    /// A buffer of `lane` begins: the other lane's boundary to wait for.
    pub(crate) fn begin(lane: Lane) -> Option<u64> {
        if !active() { return None; }
        let c = counters();
        Counters::add(if lane == Lane::Compute { &c.cbs } else { &c.direct_cbs }, 1);
        let mut joins = joins();
        if lane == Lane::Compute {
            let v = coverage();
            Counters::add(&v.compute_cbs, 1);
            if joins.coarse_only() {
                Counters::add(&v.coarse_only, 1);
            }
        }
        let wait = joins.begin(lane);
        drop(joins);
        if wait.is_some() {
            Counters::add(&c.cross_waits, 1);
        } else if lane == Lane::Compute {
            Counters::add(&coverage().no_direct_wait, 1);
        }
        wait
    }

    /// A buffer of `lane` was committed with this serial and boundary.
    pub(crate) fn committed(lane: Lane, serial: u64, boundary: u64) {
        if !active() { return; }
        let completed = super::super::metal_render::completed_submission();
        joins().committed(lane, serial, boundary, completed);
    }

    /// A buffer of `lane` got this serial but was never committed to Metal.
    pub(crate) fn failed(lane: Lane, serial: u64) {
        if !active() { return; }
        let completed = super::super::metal_render::completed_submission();
        joins().failed(lane, serial, completed);
    }

    /// Held around each compute-lane commit, and by a primary-queue side
    /// buffer (texture uploads, regrow and upgrade copies) from the moment
    /// it reads the compute lane's committed boundary ([`compute_committed`])
    /// to its commit: no compute buffer commits in between, so the side
    /// buffer runs after every compute buffer committed before it.
    ///
    /// Lock order: taken before `FLIGHTS`, the residency and texture heap
    /// locks, never with one held. A holder never waits for the native
    /// state, and makes upload room before taking it (the completion worker
    /// frees room without it).
    static COMMIT_ORDER: Mutex<()> = Mutex::new(());

    pub(crate) type CommitOrder = Option<std::sync::MutexGuard<'static, ()>>;

    /// For a primary-queue side buffer, before it reads the compute lane's boundary.
    pub(crate) fn order_side_buffer() -> CommitOrder {
        active().then(|| COMMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// For the commit of a buffer of `lane`. A compute-lane buffer first
    /// waits, without the order, for every upload committed after it began
    /// that still runs: its GPU wait at the start does not cover them, and
    /// a wait encoded now would not hold the passes already encoded.
    pub(crate) fn order_commit(lane: Lane) -> CommitOrder {
        if lane != Lane::Compute { return None; }
        if let Some(order) = HELD_ORDER.with_borrow_mut(Option::take) {
            return Some(order);
        }
        loop {
            let order = order_side_buffer()?;
            let Some(uploads) = UPLOADS.get() else { return Some(order) };
            let waited = uploads.waited.load(Ordering::Relaxed);
            let mut state = uploads.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(target) = state.seqs.behind(waited) else { return Some(order) };
            // Those uploads wait only for compute work committed before
            // them, never for this buffer: their completion needs nothing
            // this thread holds once the order is released.
            drop(order);
            Counters::add(&counters().upload_commit_waits, 1);
            super::super::metal_async_cb_keep::upload_commit_wait();
            while state.seqs.running_through(waited, target) {
                if super::super::metal_shutdown::requested() || super::super::metal_shutdown::device_lost() {
                    // Nothing completes any more: commit (or refuse) as is.
                    drop(state);
                    return order_side_buffer();
                }
                state = uploads.done.wait_timeout(state, Duration::from_millis(100))
                    .unwrap_or_else(|e| e.into_inner()).0;
            }
        }
    }

    /// This thread encoded depth copies: on the compute lane, the direct
    /// lane's next buffer waits for this one, since direct work reads them;
    /// with `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1`, likewise the compute
    /// lane's next buffer for direct-lane depth copies.
    pub(crate) fn depth_copies() {
        if !active() { return; }
        let lane = current();
        joins().depth_copies(lane);
        if lane == Lane::Direct && AGGRESSIVE.load(Ordering::Relaxed) {
            Counters::add(&coverage().join_depth, 1);
        }
    }

    /// This thread encodes an RT build (`MetalOp::Rt`, always on the primary
    /// queue): with `VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE=1` the compute
    /// lane's next buffer waits for this one, so no async `rayQuery` reads a
    /// BLAS/TLAS it is building, refitting or replacing.
    pub(crate) fn rt_build() {
        if !active() || current() != Lane::Direct { return; }
        joins().rt_build();
        if AGGRESSIVE.load(Ordering::Relaxed) {
            Counters::add(&coverage().join_rt, 1);
        }
    }

    /// Texture uploads stay on the primary queue: each signals this event,
    /// and compute-lane buffers wait for the newest committed one.
    struct Uploads {
        event: Event,
        next: AtomicU64,
        committed: AtomicU64,
        /// The newest value a compute-lane buffer waited for.
        waited: AtomicU64,
        state: Mutex<UploadState>,
        /// Notified when an upload completes ([`UploadState::seqs`]).
        done: Condvar,
    }

    #[derive(Default)]
    struct UploadState {
        /// Batched uploads' values in completion (commit) order, for recovery.
        pending: std::collections::VecDeque<u64>,
        /// Every committed upload not known complete ([`order_commit`]).
        seqs: UploadSeqs,
    }

    /// Encodes the upload signal at the end of an upload buffer. The event
    /// exists whenever the lanes are on ([`init_queue`]).
    pub(crate) fn signal_upload(buffer: &CommandBuffer) -> Option<u64> {
        if !active() { return None; }
        let uploads = UPLOADS.get()?;
        let value = uploads.next.fetch_add(1, Ordering::Relaxed) + 1;
        buffer.encode_signal_event(&uploads.event, value);
        Some(value)
    }

    /// The batched upload buffer signaling `value` was committed (under the
    /// flight lock and the commit order); the completion worker retires it
    /// ([`upload_completed`]).
    pub(crate) fn upload_committed(value: Option<u64>) {
        note_upload_committed(value, true);
    }

    /// A synchronous primary-queue buffer (an oversized upload, an upgrade
    /// copy) signaling `value` was committed, under the commit order; its
    /// committing thread retires it ([`side_upload_completed`]).
    pub(crate) fn side_upload_committed(value: Option<u64>) {
        note_upload_committed(value, false);
    }

    fn note_upload_committed(value: Option<u64>, batched: bool) {
        let Some(value) = value else { return };
        let Some(uploads) = UPLOADS.get() else { return };
        let mut state = uploads.state.lock().unwrap_or_else(|e| e.into_inner());
        if batched {
            state.pending.push_back(value);
        }
        state.seqs.committed(value);
        uploads.committed.fetch_max(value, Ordering::Release);
    }

    /// The oldest committed batched upload completed (`ok`: without an
    /// error). A failed one may never signal: its value and the event to
    /// signal it on.
    pub(crate) fn upload_completed(ok: bool) -> Option<(&'static Event, u64)> {
        let uploads = UPLOADS.get()?;
        let value = uploads.state.lock().unwrap_or_else(|e| e.into_inner()).pending.pop_front()?;
        upload_done(uploads, value, ok)
    }

    /// The synchronous buffer that signals `value` completed, as for
    /// [`upload_completed`].
    pub(crate) fn side_upload_completed(value: Option<u64>, ok: bool) -> Option<(&'static Event, u64)> {
        upload_done(UPLOADS.get()?, value?, ok)
    }

    fn upload_done(uploads: &'static Uploads, value: u64, ok: bool) -> Option<(&'static Event, u64)> {
        uploads.state.lock().unwrap_or_else(|e| e.into_inner()).seqs.completed(value);
        uploads.done.notify_all();
        (!ok).then_some((&uploads.event, value))
    }

    /// At the start of a compute-lane buffer: after every committed upload.
    pub(crate) fn wait_uploads(buffer: &CommandBuffer) {
        let Some(uploads) = UPLOADS.get() else { return };
        let value = uploads.committed.load(Ordering::Acquire);
        if value != 0 {
            Counters::add(&counters().upload_waits, 1);
            buffer.encode_wait_for_event(&uploads.event, value);
        }
        uploads.waited.store(value, Ordering::Relaxed);
    }

    /// The compute lane's newest committed boundary (0: none), for primary
    /// queue side buffers that must run after it (regrow copies).
    pub(crate) fn compute_committed() -> u64 {
        if !active() { return 0; }
        joins().committed[Lane::Compute.index()]
    }

    /// At a present: one `MetalQueueLanes` line with the frame's counters.
    pub(crate) fn frame_done(frame: u64) {
        if !active() { return; }
        super::super::metal_rt_producer_track::frame_done(frame);
        ordered_settle::frame_done(frame);
        super::super::metal_async_cb_keep::frame_done(frame);
        let [cbs, direct_cbs, cross_signals, cross_waits, fallback_direct, lane_commits, upload_waits, upload_commit_waits, rt_settles, rt_settle_timeouts,
            rt_settle_fast_fails, rt_settle_defers] = counters().take();
        if telemetry() || super::super::metal_frame_profile::enabled() {
            tracing::info!(
                frame, async_q_cbs = cbs, async_q_direct_cbs = direct_cbs, async_q_cross_signals = cross_signals,
                async_q_cross_waits = cross_waits, async_q_fallback_direct = fallback_direct,
                async_q_lane_commits = lane_commits, async_q_upload_waits = upload_waits,
                async_q_upload_commit_waits = upload_commit_waits, async_q_rt_settles = rt_settles,
                async_q_rt_settle_timeouts = rt_settle_timeouts, async_q_rt_settle_fast_fails = rt_settle_fast_fails,
                async_q_rt_settle_defers = rt_settle_defers,
                "MetalQueueLanes"
            );
        }
        let verbose = telemetry() || super::super::metal_frame_profile::enabled();
        let aggressive = AGGRESSIVE.load(Ordering::Relaxed);
        if coverage_due(verbose, aggressive, frame) {
            tracing::info!("{}", Coverage::line(frame, aggressive, coverage().take()));
        } else if !aggressive {
            coverage().take();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_s_async_pair_defaults_on_without_native_rt() {
        use crate::console::Console::{SeriesS, SeriesX};
        use crate::rt::Mode;
        let unset: Option<&OsStr> = None;
        assert!(series_default(unset, SeriesS, Mode::Log));
        assert!(series_default(unset, SeriesS, Mode::Off));
        assert!(series_default(Some(OsStr::new("")), SeriesS, Mode::Log));
        assert!(!series_default(unset, SeriesS, Mode::Native));
        assert!(!series_default(unset, SeriesX, Mode::Log));
        assert!(!series_default(unset, SeriesX, Mode::Off));
        for explicit in ["0", "off", "1", "shadow"] {
            assert!(!series_default(Some(OsStr::new(explicit)), SeriesS, Mode::Log), "{explicit}");
        }
        assert_eq!(AsyncQueueMode::parse(Some(OsStr::new("off"))), AsyncQueueMode::Off);
    }

    /// A model of the native path over [`Joins`]: one global serial, each
    /// lane its own boundary counter, buffers committed in encode order.
    #[derive(Default)]
    struct Model {
        joins: Joins,
        serial: u64,
        boundary: [u64; 2],
        completed: u64,
        /// (lane, other-lane boundary waited for) per buffer, in order.
        waits: Vec<(Lane, Option<u64>)>,
        /// Guest fence values and the flight that signals each.
        fence: Vec<(u64, u64)>,
    }

    impl Model {
        /// Encodes and commits one buffer of `lane`; its serial.
        fn buffer(&mut self, lane: Lane) -> u64 {
            let wait = self.joins.begin(lane);
            if let Some(value) = wait {
                // No deadlock: a wait is only ever for a committed boundary.
                assert!(value <= self.boundary[lane.other().index()], "wait for an uncommitted boundary");
            }
            self.waits.push((lane, wait));
            self.serial += 1;
            self.boundary[lane.index()] += 1;
            self.joins.committed(lane, self.serial, self.boundary[lane.index()], self.completed);
            self.serial
        }

        /// Begins one buffer of `lane` and drops it uncommitted (a
        /// `BufferEnd::Discard`, or an exit before the commit).
        fn discarded(&mut self, lane: Lane) -> Option<u64> {
            self.joins.begin(lane)
        }

        /// Encodes one buffer of `lane` whose recording failed: it gets a
        /// serial (retired through the failure FIFO) but is never committed
        /// to Metal and signals no boundary. Its serial.
        fn failed(&mut self, lane: Lane) -> u64 {
            self.joins.begin(lane);
            self.serial += 1;
            self.joins.failed(lane, self.serial, self.completed);
            self.serial
        }

        /// A queue of `lane` signals `value` after the flight `serial` (its
        /// `metal_submission`), as the `MetalSignal` drain does.
        fn signal(&mut self, lane: Lane, serial: u64, value: u64) {
            self.joins.attached(lane, serial, self.completed);
            self.fence.push((value, serial));
        }

        /// A line of `lane` passes `Wait(F, value)` on the GPU (the
        /// signaling flight is pending), as `pending_fence_wait` finds it.
        fn wait(&mut self, lane: Lane, value: u64) {
            let serial = self.fence.iter().find(|&&(v, _)| v >= value).map(|&(_, s)| s).expect("a pending signal");
            self.joins.depend_on_flight(lane, serial, self.completed);
        }
    }

    /// W12-229 (`VICTORY_METAL_ASYNC_CB_KEEP=1`): consecutive compute
    /// packets share one open buffer (no owed wait closes it); its parked
    /// signal's alias is replaced once the waiter commits it, so a direct
    /// wait on that signal waits for the whole buffer, and the direct
    /// buffer, begun after the lane switch closed it, waits for it.
    #[test]
    fn kept_compute_buffer_orders_the_direct_lane_after_its_commit() {
        let mut j = Joins::default();
        // An earlier compute flight: serial 1, boundary 1.
        assert_eq!(j.begin(Lane::Compute), None);
        j.committed(Lane::Compute, 1, 1, 0);
        // The kept buffer begins; three more compute packets find nothing owed.
        assert_eq!(j.begin(Lane::Compute), None);
        for _ in 0..3 {
            assert!(!j.owes(Lane::Compute), "a compute packet with nothing owed stays in the open buffer");
        }
        let reserved = 2;
        // The packets' queue signals a fence: parked on the reserved serial,
        // its alias stands at the lane's earlier boundary.
        j.attached(Lane::Compute, reserved, 0);
        assert_eq!(boundary_of(&j.compute_flights, reserved), Some(1));
        // The direct waiter commits the open buffer first (`waits_on`).
        j.committed(Lane::Compute, reserved, 2, 0);
        assert_eq!(boundary_of(&j.compute_flights, reserved), Some(2), "the flight replaces its alias");
        assert!(j.depend_on_flight(Lane::Direct, reserved, 0));
        assert_eq!(j.begin(Lane::Direct), Some(2), "the direct buffer waits for the kept buffer");
        // The RT settle never targets the reserved serial of an open buffer.
        assert_eq!(settle_target(None, 1, 0), Some(1));
        assert_eq!(settle_target(Some(reserved), 1, 0), None);
    }

    /// Why the waiter must commit the kept buffer before the direct wait
    /// passes (`MutKeepStaleAlias`): on the alias alone, the direct buffer
    /// would wait only for the compute lane's earlier boundary.
    #[test]
    fn a_direct_wait_on_an_uncommitted_kept_buffer_would_wait_for_too_little() {
        let mut j = Joins::default();
        assert_eq!(j.begin(Lane::Compute), None);
        j.committed(Lane::Compute, 1, 1, 0);
        assert_eq!(j.begin(Lane::Compute), None);
        j.attached(Lane::Compute, 2, 0);
        j.depend_on_flight(Lane::Direct, 2, 0);
        assert_eq!(j.begin(Lane::Direct), Some(1), "boundary 2 (the kept buffer) is missed");
    }

    /// A compute packet that owes a direct boundary closes the kept buffer:
    /// the wait goes only at a buffer's start.
    #[test]
    fn an_owed_wait_closes_the_kept_compute_buffer() {
        let mut j = Joins::default();
        assert_eq!(j.begin(Lane::Compute), None);
        assert!(!j.owes(Lane::Compute));
        // Coarse join: a direct buffer committed meanwhile is owed.
        j.committed(Lane::Direct, 1, 1, 0);
        assert!(j.owes(Lane::Compute));
        j.committed(Lane::Compute, 2, 1, 0);
        assert_eq!(j.begin(Lane::Compute), Some(1));
        assert!(!j.owes(Lane::Compute));
    }

    /// W12-206 (`VICTORY_METAL_RT_ORDERED_SETTLE`): the RT op (direct lane)
    /// is ordered after exactly the compute flights the direct lane waits
    /// for; an unordered flight, however new, is not in its settle.
    #[test]
    fn ordered_compute_serial_follows_the_direct_lanes_waits_only() {
        let mut j = Joins::new();
        j.committed(Lane::Compute, 1, 1, 0);
        j.committed(Lane::Direct, 2, 1, 0);
        assert_eq!(j.ordered_compute_serial(0), 0, "the direct lane waited for nothing");
        // A passed fence on compute flight 1: owed, then encoded, then waited.
        assert!(j.depend_on_flight(Lane::Direct, 1, 0));
        assert_eq!(j.ordered_compute_serial(0), 1, "owed counts before the buffer begins");
        assert_eq!(j.begin(Lane::Direct), Some(1));
        assert_eq!(j.ordered_compute_serial(0), 1, "the open buffer began with the wait");
        j.committed(Lane::Direct, 3, 2, 0);
        // A newer compute flight the title runs alongside: not ordered.
        j.committed(Lane::Compute, 4, 2, 0);
        assert_eq!(j.ordered_compute_serial(0), 1);
        // A failed compute buffer stands at the boundary before it.
        j.failed(Lane::Compute, 5, 0);
        assert_eq!(j.ordered_compute_serial(0), 1, "boundary 2 is not waited for");
        // An unmet wait at a present: everything committed on the compute lane.
        j.depend_on_latest(Lane::Direct);
        assert_eq!(j.ordered_compute_serial(0), 5, "the failed serial is at or after flight 4");
        // Completed flights drop out.
        assert_eq!(j.ordered_compute_serial(5), 0);
    }

    #[test]
    fn ordered_compute_serial_takes_compute_depth_copies() {
        let mut j = Joins::new();
        assert_eq!(j.begin(Lane::Compute), None);
        j.depth_copies(Lane::Compute);
        j.committed(Lane::Compute, 1, 1, 0);
        assert_eq!(j.ordered_compute_serial(0), 1, "the direct lane reads their planes");
    }

    #[test]
    fn off_routes_every_queue_to_the_primary_queue() {
        for kind in [0, 1, COMPUTE_KIND, 3] {
            assert_eq!(route(false, kind, false), Route::Lane(Lane::Direct));
            assert_eq!(route(false, kind, true), Route::Lane(Lane::Direct));
        }
        assert_eq!(Lane::default(), Lane::Direct);
        assert_eq!(route(true, 0, false), Route::Lane(Lane::Direct));
        assert_eq!(route(true, 3, false), Route::Lane(Lane::Direct));
        assert_eq!(route(true, COMPUTE_KIND, false), Route::Lane(Lane::Compute));
        assert_eq!(route(true, COMPUTE_KIND, true), Route::FallbackDirect);
        // Joins never touched: nothing to wait for on either lane.
        let mut joins = Joins::default();
        assert_eq!(joins.begin(Lane::Direct), None);
        assert!(!joins.owes(Lane::Direct));
    }

    #[test]
    fn guest_fences_become_cross_lane_waits_in_causal_order() {
        let mut m = Model::default();
        // Direct: work, Signal(F, 1).
        let d1 = m.buffer(Lane::Direct);
        m.signal(Lane::Direct, d1, 1);
        // Compute: Wait(F, 1) passes on the GPU; its buffer starts after d1.
        m.wait(Lane::Compute, 1);
        let c1 = m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
        // Compute: Signal(F, 2).
        m.signal(Lane::Compute, c1, 2);
        // Direct work the title did not order after compute runs alongside it.
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
        // Direct: Wait(F, 2) passes on the GPU; the next direct buffer waits for c1.
        m.wait(Lane::Direct, 2);
        assert!(m.joins.owes(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))));
        // Once waited for, later direct buffers are chained behind that wait.
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
        assert_eq!(m.waits, vec![
            (Lane::Direct, None),
            (Lane::Compute, Some(1)),
            (Lane::Direct, None),
            (Lane::Direct, Some(1)),
            (Lane::Direct, None),
        ]);
    }

    #[test]
    fn compute_lane_always_starts_after_committed_direct_work() {
        let mut m = Model::default();
        m.buffer(Lane::Direct);
        m.buffer(Lane::Direct);
        assert!(m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(2))));
        assert!(!m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
        m.buffer(Lane::Direct);
        assert!(m.joins.owes(Lane::Compute));
    }

    #[test]
    fn a_wait_on_a_direct_or_completed_flight_adds_nothing() {
        let mut m = Model::default();
        let d = m.buffer(Lane::Direct);
        let c = m.buffer(Lane::Compute);
        assert!(!m.joins.depend_on_flight(Lane::Direct, d, 0));
        m.completed = c;
        assert!(!m.joins.depend_on_flight(Lane::Direct, c, m.completed));
        assert!(!m.joins.owes(Lane::Direct));
    }

    #[test]
    fn unmet_waits_and_name_switches_join_everything_committed() {
        let mut m = Model::default();
        m.buffer(Lane::Compute);
        m.buffer(Lane::Compute);
        assert!(m.joins.depend_on_latest(Lane::Direct));
        // Raising to the same boundary again adds nothing.
        assert!(!m.joins.depend_on_latest(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(2))));
    }

    #[test]
    fn compute_flights_are_kept_until_the_completion_prefix_passes_them() {
        // Completion is a prefix of the one serial both lanes share: a
        // direct flight done early does not retire an older compute flight.
        let mut joins = Joins::default();
        joins.committed(Lane::Compute, 1, 1, 0);
        joins.committed(Lane::Direct, 2, 1, 0);
        joins.committed(Lane::Compute, 3, 2, 0);
        joins.retire(0);
        assert_eq!(joins.compute_flights.len(), 2);
        joins.retire(1);
        assert_eq!(joins.compute_flights, VecDeque::from([(3, 2)]));
        // Still pending: a direct wait on it is owed.
        assert!(joins.depend_on_flight(Lane::Direct, 3, 2));
        joins.retire(3);
        assert!(joins.compute_flights.is_empty());
    }

    #[test]
    fn commits_retire_completed_flights_without_any_wait() {
        let mut joins = Joins::default();
        for serial in 1..=100 {
            joins.committed(Lane::Compute, serial, serial, serial - 1);
        }
        assert_eq!(joins.compute_flights, VecDeque::from([(100, 100)]));
    }

    #[test]
    fn a_discarded_buffer_leaves_its_cross_lane_wait_owed() {
        let mut m = Model::default();
        m.buffer(Lane::Direct);
        // Compute: the wait for d1 is encoded, then the buffer is discarded.
        assert_eq!(m.discarded(Lane::Compute), Some(1));
        assert_eq!(m.discarded(Lane::Compute), Some(1));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));

        // Direct: a wait a passed fence owes survives a discard too.
        let c = m.buffer(Lane::Compute);
        m.signal(Lane::Compute, c, 7);
        m.wait(Lane::Direct, 7);
        assert_eq!(m.discarded(Lane::Direct), Some(3));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(3))));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
    }

    #[test]
    fn fallback_direct_after_a_compute_submission_waits_for_it() {
        let mut m = Model::default();
        // The compute queue's packet went to the compute lane and was committed.
        m.buffer(Lane::Compute);
        // Its next packet holds MetalFX work: it goes to the direct lane.
        assert!(m.joins.depend_on_latest(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
    }

    #[test]
    fn depend_on_latest_resolves_when_the_buffer_begins() {
        let mut m = Model::default();
        // Nothing committed on the compute lane yet: no wait now.
        assert!(!m.joins.depend_on_latest(Lane::Direct));
        // Compute work committed before the direct buffer begins is joined.
        m.buffer(Lane::Compute);
        m.buffer(Lane::Compute);
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(2))));
        // Resolved once: later compute work does not hold the direct lane.
        m.buffer(Lane::Compute);
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));

        // An open direct buffer covers what was committed before it began...
        m.joins.depend_on_latest(Lane::Direct);
        assert_eq!(m.joins.begin(Lane::Direct), Some(3));
        m.joins.depend_on_latest(Lane::Direct);
        assert!(!m.joins.owes(Lane::Direct));
        // ...but not compute work committed after it began: it must end.
        m.joins.depend_on_latest(Lane::Direct);
        m.buffer(Lane::Compute);
        assert!(m.joins.owes(Lane::Direct));
    }

    #[test]
    fn compute_depth_copies_order_the_next_direct_buffer() {
        let mut m = Model::default();
        m.joins.depth_copies(Lane::Compute);
        m.buffer(Lane::Compute);
        assert!(m.joins.owes(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))));
        // Compute work without depth copies does not hold the direct lane.
        m.buffer(Lane::Compute);
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
    }

    #[test]
    fn a_wait_on_a_failed_compute_buffer_still_waits_for_earlier_compute_work() {
        let mut m = Model::default();
        // C1 writes X and is committed (boundary 1).
        m.buffer(Lane::Compute);
        // C2's recording fails: a serial, no boundary, no flight of its own.
        let c2 = m.failed(Lane::Compute);
        // The title signals F after C2; direct waits for F, passes it on the GPU.
        m.signal(Lane::Compute, c2, 1);
        m.wait(Lane::Direct, 1);
        // Direct still owes C1's boundary before it reads X.
        assert!(m.joins.owes(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))));
        // Once the completion prefix passes C2, nothing is owed for it.
        m.completed = c2;
        assert!(!m.joins.depend_on_flight(Lane::Direct, c2, m.completed));
        assert!(m.joins.compute_flights.is_empty());
    }

    #[test]
    fn a_compute_signal_after_a_waited_direct_flight_still_waits_for_earlier_compute_work() {
        let mut m = Model::default();
        // 1. Compute: C1 writes X (boundary 1).
        let c1 = m.buffer(Lane::Compute);
        // 2. Direct: D1, not ordered after C1.
        let d1 = m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
        assert!(d1 > c1);
        // 3. Compute: Wait(D1) passes; its metal_submission rises to D1.
        m.signal(Lane::Direct, d1, 1);
        m.wait(Lane::Compute, 1);
        // 4. Compute: Signal(F, 2) goes behind D1, the queue's serial.
        m.signal(Lane::Compute, d1, 2);
        // 5. Direct: Wait(F, 2) passes; it reads X, so it owes C1's boundary.
        m.wait(Lane::Direct, 2);
        assert!(m.joins.owes(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))));
        // Later compute work is not owed by that signal.
        m.buffer(Lane::Compute);
        m.wait(Lane::Direct, 2);
        assert!(!m.joins.owes(Lane::Direct));
        // Once D1 completes (and with it C1), the alias is gone.
        m.completed = d1;
        m.joins.retire(m.completed);
        assert_eq!(m.joins.compute_flights.iter().map(|&(s, _)| s).collect::<Vec<_>>(), vec![d1 + 2]);
    }

    #[test]
    fn a_direct_signal_no_compute_queue_attached_to_keeps_the_overlap() {
        let mut m = Model::default();
        m.buffer(Lane::Compute);
        let d1 = m.buffer(Lane::Direct);
        // Only a direct queue signals after D1.
        m.signal(Lane::Direct, d1, 1);
        m.wait(Lane::Direct, 1);
        assert!(!m.joins.owes(Lane::Direct));
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)));
        assert_eq!(m.joins.compute_flights, VecDeque::from([(1, 1)]));
    }

    #[test]
    fn compute_signals_on_compute_or_completed_serials_add_no_alias() {
        let mut m = Model::default();
        let c1 = m.buffer(Lane::Compute);
        let c2 = m.buffer(Lane::Compute);
        // Behind the queue's own flight: that flight is the boundary.
        m.signal(Lane::Compute, c2, 1);
        assert_eq!(m.joins.compute_flights, VecDeque::from([(c1, 1), (c2, 2)]));
        // Behind a direct flight with no compute work pending before it.
        let d = m.buffer(Lane::Direct);
        m.completed = c2;
        m.signal(Lane::Compute, d, 2);
        assert!(m.joins.compute_flights.is_empty());
        // Behind a completed flight: the signal is complete already.
        m.completed = d;
        m.joins.attached(Lane::Compute, d, m.completed);
        assert!(m.joins.compute_flights.is_empty());
        // An alias keeps serial order between later compute flights.
        let c3 = m.buffer(Lane::Compute);
        let d2 = m.buffer(Lane::Direct);
        m.signal(Lane::Compute, d2, 3);
        let c4 = m.buffer(Lane::Compute);
        assert_eq!(m.joins.compute_flights, VecDeque::from([(c3, 3), (d2, 3), (c4, 4)]));
    }

    #[test]
    fn a_signal_attached_before_its_buffer_commits_takes_the_committed_boundary() {
        // A direct queue's signal parked on the open buffer's reserved serial
        // 2 attaches before that buffer commits (`VICTORY_METAL_CB_COALESCE_V2`).
        let mut joins = Joins::aggressive();
        joins.committed(Lane::Direct, 1, 10, 0);
        joins.attached(Lane::Direct, 2, 0);
        assert_eq!(joins.direct_flights, VecDeque::from([(1, 10), (2, 10)]));
        joins.committed(Lane::Direct, 2, 20, 0);
        assert_eq!(joins.direct_flights, VecDeque::from([(1, 10), (2, 20)]));
        // A compute wait on that signal waits for the buffer that holds its work.
        assert!(joins.depend_on_flight(Lane::Compute, 2, 0));
        assert_eq!(joins.begin(Lane::Compute), Some(20));
    }

    #[test]
    fn a_failed_buffer_before_any_compute_work_adds_nothing() {
        let mut m = Model::default();
        let c = m.failed(Lane::Compute);
        assert!(!m.joins.depend_on_flight(Lane::Direct, c, 0));
        assert!(m.joins.compute_flights.is_empty());
        // A failed direct buffer is the direct lane's own chain.
        m.buffer(Lane::Compute);
        let d = m.failed(Lane::Direct);
        assert!(!m.joins.depend_on_flight(Lane::Direct, d, 0));
        assert!(!m.joins.owes(Lane::Direct));
    }

    #[test]
    fn a_failed_compute_buffer_waited_for_nothing() {
        let mut m = Model::default();
        m.buffer(Lane::Direct);
        // Its wait for d1 was encoded, but the buffer never reached Metal.
        m.failed(Lane::Compute);
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
    }

    #[test]
    fn packets_using_renderer_state_stay_on_the_primary_queue() {
        // Guest-only ops go to the compute lane.
        let guest = [None, None];
        assert_eq!(route(true, COMPUTE_KIND, first_private(guest).is_some()), Route::Lane(Lane::Compute));
        assert_eq!(route(true, COMPUTE_KIND, first_private([]).is_some()), Route::Lane(Lane::Compute));
        // One ambient stand-in (its helper's cells), MetalFX or RT op keeps
        // the whole packet on the primary queue.
        for private in [Private::Ambient, Private::Upscale, Private::Rt] {
            let ops = [None, Some(private), None];
            assert_eq!(route(true, COMPUTE_KIND, first_private(ops).is_some()), Route::FallbackDirect, "{private:?}");
            assert_eq!(route(true, 0, first_private(ops).is_some()), Route::Lane(Lane::Direct));
        }
    }

    #[test]
    fn an_upload_committed_while_a_compute_buffer_encodes_holds_its_commit() {
        let mut seqs = UploadSeqs::default();
        // U0 committed and waited for on the GPU when the compute buffer began.
        seqs.committed(1);
        let waited = 1;
        assert_eq!(seqs.behind(waited), None, "its own GPU wait covers U0");
        // U1 commits after the buffer's last split check, before its commit.
        seqs.committed(2);
        let target = seqs.behind(waited).expect("U1 is not covered by the buffer's GPU wait");
        assert_eq!(target, 2);
        assert!(seqs.running_through(waited, target), "commit waits for U1 to complete");
        // U0 completing alone does not release it.
        seqs.completed(1);
        assert!(seqs.running_through(waited, target));
        // Once U1 completed the buffer commits.
        seqs.completed(2);
        assert!(!seqs.running_through(waited, target));
        assert_eq!(seqs.behind(waited), None);
    }

    #[test]
    fn uploads_after_the_wait_target_are_rechecked_not_waited_for_at_once() {
        let mut seqs = UploadSeqs::default();
        seqs.committed(3);
        seqs.committed(4);
        let target = seqs.behind(2).unwrap();
        assert_eq!(target, 4);
        // U5 commits while the compute commit waits without the order.
        seqs.committed(5);
        seqs.completed(4);
        seqs.completed(3);
        assert!(!seqs.running_through(2, target), "the wait ends at its target");
        // The commit order is taken again: U5 is behind now.
        assert_eq!(seqs.behind(2), Some(5));
        seqs.completed(5);
        assert_eq!(seqs.behind(2), None);
    }

    #[test]
    fn a_synchronous_upload_completing_out_of_commit_order_still_counts() {
        let mut seqs = UploadSeqs::default();
        // A batched upload, then an upgrade copy that completes first.
        seqs.committed(6);
        seqs.committed(7);
        seqs.completed(7);
        assert_eq!(seqs.behind(5), Some(6));
        assert_eq!(seqs.behind(6), None, "a buffer that waited for U6 on the GPU commits at once");
        seqs.completed(6);
        assert_eq!(seqs.behind(0), None);
    }

    fn aggressive() -> Model {
        Model { joins: Joins::aggressive(), ..Model::default() }
    }

    #[test]
    fn aggressive_compute_runs_alongside_unordered_direct_work() {
        let mut m = aggressive();
        m.buffer(Lane::Direct);
        m.buffer(Lane::Direct);
        // Nothing the title ordered: the compute buffer does not wait.
        assert!(m.joins.coarse_only());
        assert!(!m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
        // Off, the same history waits for both direct buffers.
        let mut off = Model::default();
        off.buffer(Lane::Direct);
        off.buffer(Lane::Direct);
        assert!(off.joins.coarse_only(), "the shadow count sees the same coarse join");
        off.buffer(Lane::Compute);
        assert_eq!(off.waits.last(), Some(&(Lane::Compute, Some(2))));
    }

    /// TLC `mut-agg_no_flight_join` (formal/async-compute-overlap-v2): a
    /// compute wait on a direct fence must still wait for that flight.
    #[test]
    fn tlc_agg_fence_dc_waits_for_the_signaling_direct_flight() {
        let mut m = aggressive();
        let d1 = m.buffer(Lane::Direct);
        m.signal(Lane::Direct, d1, 1);
        m.buffer(Lane::Direct);
        m.wait(Lane::Compute, 1);
        assert!(m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        // d1 only: the later direct buffer is not ordered before it.
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
        // Once d1 is complete, a wait on it adds nothing.
        m.completed = d1;
        assert!(!m.joins.depend_on_flight(Lane::Compute, d1, m.completed));
    }

    /// TLC `mut-agg_direct_alias_lost`: a direct queue's signal behind a
    /// compute flight it waited for stands for its own earlier direct work.
    #[test]
    fn tlc_agg_direct_signal_behind_a_waited_compute_flight_orders_earlier_direct_work() {
        let mut m = aggressive();
        let d1 = m.buffer(Lane::Direct);
        let c1 = m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
        assert!(c1 > d1);
        // Direct waits for C1 (its serial rises to c1), then signals G there.
        m.signal(Lane::Compute, c1, 1);
        m.wait(Lane::Direct, 1);
        m.signal(Lane::Direct, c1, 2);
        // Compute waits G: it must wait for d1, the direct work before G.
        m.wait(Lane::Compute, 2);
        assert!(m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
    }

    /// TLC `mut-agg_failed_direct_lost`.
    #[test]
    fn tlc_agg_wait_on_a_failed_direct_buffer_still_waits_for_earlier_direct_work() {
        let mut m = aggressive();
        m.buffer(Lane::Direct);
        let d2 = m.failed(Lane::Direct);
        m.signal(Lane::Direct, d2, 1);
        m.wait(Lane::Compute, 1);
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
    }

    /// TLC `mut-agg_depth_lost`: direct-lane depth copies order the next
    /// compute-lane buffer; off, the coarse join covers them.
    #[test]
    fn tlc_agg_direct_depth_copies_order_the_next_compute_buffer() {
        let mut m = aggressive();
        m.joins.depth_copies(Lane::Direct);
        m.buffer(Lane::Direct);
        assert!(m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
        m.buffer(Lane::Direct);
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
        // Off, a direct depth flag adds no owed wait of its own.
        let mut off = Model::default();
        off.joins.depth_copies(Lane::Direct);
        off.buffer(Lane::Direct);
        assert_eq!(off.joins.owed, [0, 0]);
    }

    /// TLC `mut-agg_fallback_no_compute_latest`: the queue's compute-lane
    /// packet after its packet kept on the primary queue waits for it.
    #[test]
    fn tlc_agg_compute_after_its_fallback_packet_waits_for_it() {
        let mut m = aggressive();
        m.buffer(Lane::Compute);
        // enter_guest, FallbackDirect: both lanes depend on the latest.
        m.joins.depend_on_latest(Lane::Direct);
        m.joins.depend_on_latest(Lane::Compute);
        m.buffer(Lane::Direct);
        assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))));
        m.buffer(Lane::Direct);
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
    }

    #[test]
    fn aggressive_waits_are_only_for_committed_boundaries() {
        // Every wait the model encodes is checked against the committed
        // boundaries in `Model::buffer`; exercise each cause once more.
        let mut m = aggressive();
        let d = m.buffer(Lane::Direct);
        m.signal(Lane::Direct, d, 1);
        m.joins.depth_copies(Lane::Direct);
        m.buffer(Lane::Direct);
        m.wait(Lane::Compute, 1);
        m.joins.depend_on_latest(Lane::Compute);
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(2))));
    }

    #[test]
    fn off_keeps_direct_flights_without_changing_any_wait() {
        let mut m = Model::default();
        let d1 = m.buffer(Lane::Direct);
        m.signal(Lane::Direct, d1, 1);
        m.wait(Lane::Compute, 1);
        assert_eq!(m.joins.owed, [0, 0], "off: a compute wait on a direct flight owes nothing extra");
        assert_eq!(m.joins.direct_flights, VecDeque::from([(d1, 1)]));
        m.completed = d1;
        m.joins.retire(m.completed);
        assert!(m.joins.direct_flights.is_empty());
    }

    /// Fable W12-108 P1: a direct-lane RT build (`MetalOp::Rt`) orders the
    /// next compute-lane buffer, so an async `rayQuery` never reads a
    /// BLAS/TLAS still being built, refitted or replaced; off, the coarse
    /// join covers it.
    #[test]
    fn aggressive_direct_rt_build_orders_the_next_compute_buffer() {
        let mut m = aggressive();
        m.buffer(Lane::Direct);
        m.joins.rt_build();
        let d2 = m.buffer(Lane::Direct);
        assert!(m.joins.owes(Lane::Compute));
        assert!(!m.joins.coarse_only(), "the RT build is an exact wait");
        m.buffer(Lane::Compute);
        // The RT buffer's boundary (2), not just the first direct buffer's.
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(2))));
        assert_eq!(m.joins.direct_flights.back(), Some(&(d2, 2)));
        // Direct work after it without an RT build runs alongside compute.
        m.buffer(Lane::Direct);
        assert!(!m.joins.owes(Lane::Compute));
        m.buffer(Lane::Compute);
        assert_eq!(m.waits.last(), Some(&(Lane::Compute, None)));
        // The flag belongs to one direct commit only.
        assert!(!m.joins.direct_rt);
        // Off: the coarse join waits for it, and no owed wait of its own.
        let mut off = Model::default();
        off.joins.rt_build();
        off.buffer(Lane::Direct);
        assert_eq!(off.joins.owed, [0, 0]);
        assert!(!off.joins.coarse_only(), "the shadow sees the RT build as exact");
        off.buffer(Lane::Compute);
        assert_eq!(off.waits.last(), Some(&(Lane::Compute, Some(1))));
    }

    /// W12-169: the instance producer and the BLAS build on a compute queue
    /// (the build kept on the primary queue, [`Private::Rt`]), the TLAS on
    /// the direct queue after a fence, the `rayQuery` back on the compute
    /// lane after another: each GPU step waits for the one before, with
    /// `aggressive` off or on, and every wait is for a committed boundary
    /// ([`Model::buffer`]: no circular wait).
    #[test]
    fn rt_blas_on_a_compute_queue_orders_the_direct_tlas_and_the_trace() {
        for mut m in [Model::default(), aggressive()] {
            m.buffer(Lane::Compute);
            // `enter_guest` for the BLAS packet: after the queue's compute-lane work.
            m.joins.depend_on_latest(Lane::Direct);
            m.joins.fallback_orders_compute();
            m.joins.rt_build();
            let blas = m.buffer(Lane::Direct);
            assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))), "the BLAS buffer waits for the producer");
            // F after the BLAS flight; the direct queue passes Wait(F): its own chain.
            m.signal(Lane::Compute, blas, 1);
            m.wait(Lane::Direct, 1);
            m.joins.rt_build();
            let tlas = m.buffer(Lane::Direct);
            assert_eq!(m.waits.last(), Some(&(Lane::Direct, None)), "chained behind the BLAS buffer");
            // G after the TLAS; the trace waits for the TLAS buffer's boundary.
            m.signal(Lane::Direct, tlas, 2);
            m.wait(Lane::Compute, 2);
            m.buffer(Lane::Compute);
            assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(2))), "the trace waits for the TLAS");
        }
    }

    /// W12-169, the other way: the BLAS on the direct queue, the instance
    /// producer, the TLAS (kept on the primary queue) and the trace on a
    /// compute queue after a fence.
    #[test]
    fn rt_blas_on_the_direct_queue_orders_the_compute_queue_tlas_and_trace() {
        for mut m in [Model::default(), aggressive()] {
            m.joins.rt_build();
            let blas = m.buffer(Lane::Direct);
            m.signal(Lane::Direct, blas, 1);
            m.wait(Lane::Compute, 1);
            m.buffer(Lane::Compute);
            assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(1))), "the producer waits for the BLAS");
            m.joins.depend_on_latest(Lane::Direct);
            m.joins.fallback_orders_compute();
            m.joins.rt_build();
            m.buffer(Lane::Direct);
            assert_eq!(m.waits.last(), Some(&(Lane::Direct, Some(1))), "the TLAS waits for the producer");
            m.buffer(Lane::Compute);
            assert_eq!(m.waits.last(), Some(&(Lane::Compute, Some(2))), "the trace waits for the TLAS");
        }
    }

    /// W12-169c P1 #3 B (TLC `MutNoStallMemo`, `MutStallMemoSticky`): once a
    /// bounded wait gave up with buffer 5 the oldest not complete, every
    /// wait at or past it fails at once while 5 has not completed (no
    /// further 5 s per ring rescue or top level); one before it, or any
    /// once 5 completed, is bounded afresh.
    #[test]
    fn waits_behind_a_stalled_buffer_fail_fast_until_it_completes() {
        assert!(!known_stalled(0, 9, 4), "none known");
        assert!(known_stalled(5, 5, 4));
        assert!(known_stalled(5, 9, 4), "behind it in commit order");
        assert!(!known_stalled(5, 4, 3), "before it: may complete");
        assert!(!known_stalled(5, 9, 5), "it completed: a fresh budget");
        assert!(!known_stalled(5, 9, 7));
    }

    /// W12-169d P2 #2 (TLC `MutStallReread`): a wait for 5 times out with 4
    /// complete; if 5 completes before `COMPLETED` is reread, the wait
    /// succeeded and nothing is marked (storing 6 would fail a later wait
    /// for healthy 6 at once). Otherwise the mark never passes the target.
    #[test]
    fn a_timed_out_wait_marks_no_buffer_past_its_target() {
        assert_eq!(stall_mark(5, 4), Some(5));
        assert_eq!(stall_mark(5, 2), Some(3));
        assert_eq!(stall_mark(5, 5), None, "completed between the timeout and the reread");
        assert_eq!(stall_mark(5, 6), None);
        assert_eq!(stall_mark(u64::MAX, u64::MAX), None, "no eager completed + 1 overflow");
    }

    /// W12-169: an RT read's CPU wait goes only to a committed buffer not yet
    /// complete; never to the one being encoded (past `latest`).
    #[test]
    fn settle_targets_only_committed_incomplete_buffers() {
        assert_eq!(settle_target(None, 7, 4), Some(7));
        assert_eq!(settle_target(None, 7, 7), None, "all complete: no wait");
        assert_eq!(settle_target(Some(5), 7, 4), Some(5));
        assert_eq!(settle_target(Some(3), 7, 4), None, "complete");
        assert_eq!(settle_target(Some(8), 7, 4), None, "the open buffer's reserved serial");
        assert_eq!(settle_target(Some(u64::MAX), 7, 4), None, "UNSEALED");
    }

    /// Fable W12-108 P2: off, a compute buffer ordered by a fence on the
    /// newest direct flight is not counted as coarse-only.
    #[test]
    fn off_fence_ordered_compute_buffer_is_not_coarse_only() {
        let mut off = Model::default();
        let d1 = off.buffer(Lane::Direct);
        off.signal(Lane::Direct, d1, 1);
        off.wait(Lane::Compute, 1);
        assert!(!off.joins.coarse_only());
        off.buffer(Lane::Compute);
        assert_eq!(off.waits.last(), Some(&(Lane::Compute, Some(1))));
        // Unordered direct work after it is coarse-only again.
        off.buffer(Lane::Direct);
        assert!(off.joins.coarse_only());
        // Direct depth copies are an exact wait too.
        off.buffer(Lane::Compute);
        off.joins.depth_copies(Lane::Direct);
        off.buffer(Lane::Direct);
        assert!(!off.joins.coarse_only());
    }

    /// The shadow count off equals what `aggressive` decides, on one history
    /// with every cause and the coarse waits off takes in between.
    #[test]
    fn off_coarse_only_matches_aggressive() {
        let mut off = Model::default();
        let mut on = aggressive();
        let mut seen = Vec::new();
        for m in [&mut off, &mut on] {
            let mut coarse = Vec::new();
            let mut compute = |m: &mut Model| {
                coarse.push(m.joins.coarse_only());
                m.buffer(Lane::Compute);
            };
            let d1 = m.buffer(Lane::Direct);
            m.signal(Lane::Direct, d1, 1);
            m.buffer(Lane::Direct);
            compute(m);
            m.wait(Lane::Compute, 1);
            compute(m);
            m.joins.rt_build();
            m.buffer(Lane::Direct);
            m.buffer(Lane::Direct);
            compute(m);
            m.joins.fallback_orders_compute();
            m.buffer(Lane::Direct);
            compute(m);
            m.buffer(Lane::Direct);
            m.joins.depth_copies(Lane::Direct);
            m.buffer(Lane::Direct);
            compute(m);
            compute(m);
            m.buffer(Lane::Direct);
            assert!(!m.joins.owes(Lane::Direct));
            m.joins.depend_on_latest(Lane::Compute);
            compute(m);
            seen.push(coarse);
        }
        assert_eq!(seen[0], seen[1]);
        assert_eq!(seen[0], vec![true, true, true, false, false, false, false]);
    }

    #[test]
    fn coverage_line_names_every_counter() {
        let line = Coverage::line(7, true, [10, 1, 2, 3, 12, 9, 4, 5, 6, 7, 8]);
        assert_eq!(line, "[vm-async-q] frame=7 aggressive=1 routed=10 fallback=6 fallback_upscale=1 fallback_rt=2 \
            fallback_ambient=3 compute_cbs=12 coarse_only=9 join_flight=4 join_latest=5 join_depth=6 join_rt=7 no_direct_wait=8");
        let v = Coverage::default();
        Counters::add(v.fallback(Private::Rt), 1);
        Counters::add(&v.routed, 2);
        Counters::add(&v.join_rt, 3);
        assert_eq!(v.take(), [2, 0, 1, 0, 0, 0, 0, 0, 0, 3, 0]);
        assert_eq!(v.take(), [0; 11]);
    }

    #[test]
    fn coverage_lines_stay_out_of_player_logs() {
        // Lanes on, no telemetry, no frame profile, not aggressive: never.
        assert!((0..240).all(|frame| !coverage_due(false, false, frame)));
        // Aggressive alone: one line per period.
        assert_eq!((1..=240).filter(|&frame| coverage_due(false, true, frame)).count(), 4);
        // Telemetry or the frame profile: every frame.
        assert!((0..240).all(|frame| coverage_due(true, false, frame) && coverage_due(true, true, frame)));
    }

    #[test]
    fn switches_parse_strictly_one() {
        use std::ffi::OsStr;
        assert!(strict_one(Some(OsStr::new("1"))));
        for off in ["", "0", "2", "true", "on", " 1", "1 ", "01"] {
            assert!(!strict_one(Some(OsStr::new(off))), "{off:?}");
        }
        assert!(!strict_one(None));
    }

    #[test]
    fn async_queue_mode_parses_off_shadow_and_on() {
        use std::ffi::OsStr;
        assert_eq!(AsyncQueueMode::parse(None), AsyncQueueMode::Off);
        for off in ["", "0", "off", "false", "2", "shdow", "on", "true", "TRUE", " 1 ", "1 ", " Shadow ", "SHADOW"] {
            assert_eq!(AsyncQueueMode::parse(Some(OsStr::new(off))), AsyncQueueMode::Off, "{off:?}");
        }
        assert_eq!(AsyncQueueMode::parse(Some(OsStr::new("shadow"))), AsyncQueueMode::Shadow);
        assert_eq!(AsyncQueueMode::parse(Some(OsStr::new("1"))), AsyncQueueMode::On);
    }
}
