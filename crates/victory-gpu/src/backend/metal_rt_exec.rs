//! Native ray-tracing commands run in submit order: the registry turns
//! title addresses into Metal objects, builds become one batch of
//! operations for one bridge crossing, and title memory gets the C3 image
//! in the builder's place (`crate::rt`).
//!
//! A run is the builder commands that follow each other on a list with no
//! other work between them. Within a run, bottom levels are built before a
//! split and top levels after it (Metal wants the bottom levels finished
//! before a top level reads them); a bottom level a top level of the run
//! already read, or a structure built twice, opens the next phase. The
//! whole run is still one encode call.
//!
//! What finds no heap, scratch or staging is deferred: the title's address
//! gets a stub naming no structure (slot 0 for a bottom level,
//! `SLOT_OUT_OF_RANGE` for a top level: traces through it miss) and
//! instances naming it stay invisible to rays (mask 0) with their ordinals
//! kept. So is what the
//! bridge did not encode, and every top level of the run that read it.
//!
//! An object is built in place only while one address names it: after a
//! compacting copy both addresses share it, and a rebuild of either gets a
//! new object so the other keeps what it was given.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::metal_as_async;
use super::metal_rt_heap::{FrameRing, HeapPool};
use crate::rt::{
    self, Bind, Build, Command, Compact, GeometryDesc, InstanceDesc, Kind, ObjectHandle, Op,
    Prepare, RtBridge,
};

/// Scratch offsets are aligned to this (Metal's acceleration-structure
/// scratch alignment on Apple GPUs is at most 256).
const SCRATCH_ALIGN: u64 = 256;
/// Most RT scratch buffers `VICTORY_RT_SCRATCH_SLOTS` takes.
pub(crate) const MAX_SCRATCH_SLOTS: usize = 8;
/// Fewest instances a new top-level object holds; capacity grows by powers
/// of two so a growing scene does not remake it every frame.
const MIN_TOP_CAPACITY: u32 = 16;
/// The serial of a run encoded before its command buffer has one: the
/// buffer's serial comes at its commit ([`RtState::seal`]). Nothing taken
/// with it is released before then (`completed` frees only `<= serial`).
pub(crate) const UNSEALED: u64 = u64::MAX;
/// Refits a top level takes in a row before the next full build: a refit
/// keeps the tree's shape and only widens its boxes, so it slowly traces
/// worse while things move.
const TOP_REFITS_BEFORE_BUILD: u32 = 15;
/// [`TOP_REFITS_BEFORE_BUILD`] with [`FastTrace`] on: a top level traced
/// every frame is built again sooner, before its widened boxes cost more
/// traversal than the build (0.025 ms a frame for all of them on `sxw8`).
const FAST_TRACE_TOP_REFITS: u32 = 4;

/// `VICTORY_RT_SCRATCH_SLOTS=N`: the RT scratch is `N` buffers, and the
/// `j`-th build or refit of a run between splits takes its scratch from
/// buffer `j % N` (Metal runs builds sharing a scratch buffer one after
/// another). Unset: 1, the single buffer. `Err(1)`: not a count in
/// `1..=MAX_SCRATCH_SLOTS`, taken as 1 (the caller warns).
pub(crate) fn parse_scratch_slots(value: Option<&str>) -> Result<usize, usize> {
    let Some(value) = value else { return Ok(1) };
    match value.trim().parse::<usize>() {
        Ok(n @ 1..=MAX_SCRATCH_SLOTS) => Ok(n),
        _ => Err(1),
    }
}

/// `VICTORY_METAL_RT_FAST_TRACE=1` (off by default; anything else is off):
/// trade build time for trace time further than [`FastAs`]. Every bottom
/// level the title does not ask updates for prefers fast intersection (one
/// built again, one built twice in a run, and one the title asks a fast
/// build for, whose fast build it then does not get), and a top level is
/// refit at most [`FAST_TRACE_TOP_REFITS`] times in a row. Bottom levels
/// that allow updates keep the title's usage: they are refit in place.
/// Independent of [`FastAs`] (top levels refit only with it on).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FastTrace(pub bool);

impl FastTrace {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        Self(value.map(str::trim) == Some("1"))
    }

    #[cfg(windows)]
    pub(crate) fn from_env() -> Self {
        let mode = Self::parse(std::env::var("VICTORY_METAL_RT_FAST_TRACE").ok().as_deref());
        tracing::info!(on = mode.0, "Metal native RT fast trace (VICTORY_METAL_RT_FAST_TRACE)");
        mode
    }
}

/// `VICTORY_METAL_RT_FAST_AS`: how native structures trade build for trace.
/// - `Strict` (unset or `1`, the default): a bottom level the title asks
///   neither updates nor a fast build for, at an address not built before
///   (a static mesh: built once, traced every frame), prefers fast
///   intersection (macOS 26+; ignored before); top levels are made
///   refittable and refit in place when their instances moved only (same
///   count, bottom levels, bottom-level generations, masks, flags, ids).
/// - `Moving` (`moving`): as `Strict`, and a top level also refits across
///   rebuilds of the bottom levels it names in place (their generations
///   may differ). Metal's instance refit reads the bottom levels' bounds as
///   D3D12's update does; a diagnostic until a picture check shows it.
/// - `Off` (`0`): every structure as the title asks, every top level built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FastAs {
    Off,
    #[default]
    Strict,
    Moving,
}

impl FastAs {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0") => Self::Off,
            Some("moving") => Self::Moving,
            _ => Self::Strict,
        }
    }

    #[cfg(windows)]
    pub(crate) fn from_env() -> Self {
        let mode = Self::parse(std::env::var("VICTORY_METAL_RT_FAST_AS").ok().as_deref());
        tracing::info!(?mode, "Metal native RT structure usage (VICTORY_METAL_RT_FAST_AS)");
        mode
    }
}

/// Reads title memory (GPU addresses are CPU addresses on the console).
pub(crate) trait GuestMemory {
    fn read(&self, va: u64, len: usize) -> Option<Vec<u8>>;

    /// The bytes the run's recorded window at `va` holds (`None`: none
    /// known): a decoded geometry's plan never asks Metal for more.
    fn window_room(&self, _va: u64) -> Option<u64> {
        None
    }

    /// Reads 4 little-endian bytes at `va` without heap allocation when
    /// overridden (canary checks in [`RtState::sweep`]).
    fn read_u32(&self, va: u64) -> Option<u32> {
        self.read(va, 4)
            .and_then(|b| b.get(..4).and_then(|s| s.try_into().ok()).map(u32::from_le_bytes))
    }

    /// `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1`: GPU work of both queues may be
    /// running while a run reads title memory, and completion follows commit
    /// order across both, so a ring partition can stay busy behind a long
    /// compute-lane flight. Off: false, and the methods below are never asked.
    fn overlap(&self) -> bool {
        false
    }

    /// Before an instance read: if the newest committed command buffer of
    /// either lane has not completed, waits on the CPU for it and so, as
    /// completion follows commit order, for every committed one. No
    /// producer committed before the read, a compute-lane flight or a
    /// direct-lane buffer an encoder split committed ahead of the RT op
    /// alike, is then still writing the table: a torn transform, mask,
    /// pointer or BLAS address, or a zero BLAS about to be filled, reads as
    /// valid, so only a complete table is safe. Never waits for the buffer
    /// being encoded: a producer encoded into it has not run and is read as
    /// before it, with the lanes off or on alike.
    ///
    /// `VICTORY_METAL_RT_ORDERED_SETTLE=shadow`, where the ordered settle
    /// would wait less: `at_ordered` runs once what the RT op is ordered after
    /// has landed and before the rest of the wait, so the read samples the
    /// instances there ([`Self::ordered_parity`]); `shadow0`: before any
    /// wait. Never otherwise.
    fn settle_lanes(&self, _at_ordered: &mut dyn FnMut()) -> SettleOutcome {
        SettleOutcome::Idle
    }

    /// [`Self::settle_lanes`], for a run that reads `reads()` on the CPU
    /// (`None`: unknown): `VICTORY_METAL_RT_ORDERED_SETTLE=skip_overlap`
    /// waits only for a pending attached CPU write that meets it.
    fn settle_lanes_reading(
        &self,
        _reads: &mut dyn FnMut() -> Option<super::metal_rt_ordered_settle::ReadSet>,
        at_ordered: &mut dyn FnMut(),
    ) -> SettleOutcome {
        self.settle_lanes(at_ordered)
    }

    /// The sample taken at `at_ordered` equals the instances read after the wait.
    fn ordered_parity(&self, _same: bool) {}

    /// `skip_overlap`: the mapping changes of title memory begun so far,
    /// `None` while one is under way (`watch::mapping_activity`). A read set
    /// is canonicalized through the views of the moment ([`read_set`]); equal
    /// answers before it and after a read mean no view moved in between, so
    /// no pending write the settle skipped was redirected onto what was
    /// read. Other modes do not narrow by views: a constant.
    fn views(&self) -> Option<u64> {
        Some(0)
    }

    /// `skip_overlap`, the views moved after the run's settle: wait again
    /// as `skip` does (the read set unknown), so every CPU write pending now
    /// lands before the read is taken again. Counted (`overlap_regen`).
    fn settle_again(&self) -> SettleOutcome {
        self.settle_lanes_reading(&mut || None, &mut || {})
    }

    /// Waits on the CPU for committed command buffer `serial`. True once it
    /// completed; false for one not committed, a lost device, a shutdown or
    /// a stalled GPU (the wait is bounded).
    fn settled(&self, _serial: u64) -> bool {
        false
    }
}

/// What [`GuestMemory::settle_lanes`] came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettleOutcome {
    /// No committed work was in flight.
    Idle,
    /// Every committed command buffer completed after a wait.
    Settled,
    /// The bounded wait gave up (a stalled GPU, a shutdown, a lost device,
    /// or a buffer already known stalled): a producer may still be writing,
    /// so the instances are not read and the top level is deferred.
    TimedOut,
}

/// What one run did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunReport {
    pub builds: u32,
    pub refits: u32,
    pub made: u32,
    pub deferred: u32,
    pub copies: u32,
    pub phases: u32,
    pub ops: u32,
    pub encodes: u32,
    pub writes: u32,
    /// Images that would not fit `[dest, dest + prebuild)`: not written.
    pub refused_writes: u32,
    /// Geometries Metal is not given (boxes, unknown formats): kept empty.
    pub skipped_geometries: u32,
    /// Why each of `skipped_geometries` was skipped.
    pub skips: Skips,
    /// Instances whose bottom level is not ours or not built.
    pub missing_bottom: u32,
    /// Top-level builds that, with overlapping queues, waited for the
    /// committed GPU work before reading their instances
    /// ([`GuestMemory::settle_lanes`]).
    pub settles: u32,
    /// Top-level builds deferred unread because that wait gave up
    /// ([`SettleOutcome::TimedOut`]).
    pub unsettled: u32,
    /// Settles taken again as `skip` because title memory's views moved
    /// after a `skip_overlap` settle ([`GuestMemory::settle_again`]).
    pub regens: u32,
    pub unreadable_instances: u32,
    /// Operations the bridge did not encode.
    pub failed_ops: u32,
    /// Compacting copies of a source with nothing native: slot-0 stubs.
    pub stub_copies: u32,
    /// Compacting copies whose instance nodes did not all fit the room the
    /// compacted size gave: the nodes past it are not written.
    pub truncated_copies: u32,
    /// `VICTORY_RT_XBOX_DECODE`: geometries whose plan named more vertices
    /// than the recorded window holds ([`GuestMemory::window_room`]): built
    /// empty, so a refit of them becomes a build (the shape changed).
    pub past_window: u32,
    /// Bottom-level updates `VICTORY_RT_REFIT_AS_REBUILD` built afresh.
    pub refit_rebuilds: u32,
    /// Builds and refits by level, and what the refits started from.
    pub as_ops: AsOps,
}

/// One run's builds and refits by level and what its bottom-level updates
/// came to: the frame profile's `rt_blas_*`, `rt_tlas_*`, `rt_upd_built_*`
/// and `rt_refit_*` fields (`metal_rt_bridge` adds them to the plan's
/// frame). Builds, refits, reasons and chains count what the run gave the
/// encoder; `refit_src_*`, `refit_blown` and `refit_ratio_max` count at
/// the plan against the registry before the run, so an update the run
/// defers, or one whose source the same run builds first, is in them too.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AsOps {
    pub blas_builds: u64,
    /// The triangles of those builds (an emptied geometry has none).
    pub blas_build_tris: u64,
    /// Of those, builds the title made without `ALLOW_UPDATE` (static
    /// geometry, streamed in) and their triangles.
    pub blas_static_builds: u64,
    pub blas_static_build_tris: u64,
    pub blas_refits: u64,
    pub blas_refit_tris: u64,
    pub tlas_builds: u64,
    pub tlas_refits: u64,
    /// The instances of the refit top levels.
    pub tlas_refit_inst: u64,
    /// Bottom-level updates (`PERFORM_UPDATE`) given as builds, by why
    /// ([`UpdBuilt`]).
    pub upd_built_nosrc: u64,
    pub upd_built_norefit: u64,
    pub upd_built_shape: u64,
    pub upd_built_policy: u64,
    /// Bottom-level updates with a source to refit (whether or not
    /// `VICTORY_RT_REFIT_AS_REBUILD` builds them) whose last full build was
    /// flat or kept poisoned vertices (RT probe), or was planned before the
    /// first 3D frame ([`rt::BuildNote`]).
    pub refit_src_flat: u64,
    pub refit_src_poison: u64,
    pub refit_src_pre3d: u64,
    /// RT probe: of those, the ones with a geometry's box past
    /// [`crate::rt_xbox_decode::REFIT_BLOWUP_FACTOR`] times its build's, and
    /// the largest diagonal ratio (×100).
    pub refit_blown: u64,
    pub refit_ratio_max: u64,
    /// The longest chain of refits since a full build a refit of the run
    /// made, and the refits whose chain is 64 or more.
    pub refit_chain_max: u64,
    pub refit_chain_ge64: u64,
}

/// A refit's chain this long or longer counts `rt_refit_chain_ge64`.
pub(crate) const LONG_CHAIN: u32 = 64;

/// Why a bottom-level update was given as a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpdBuilt {
    /// No built bottom level at its source.
    NoSource,
    /// The source was made without `Refit`.
    NoRefit,
    /// Another shape: geometries, usage, or one emptied or back.
    Shape,
    /// `VICTORY_RT_REFIT_AS_REBUILD`.
    Policy,
}

/// What the AS encoders were given, lifetime totals (the RT stats line):
/// whether a segment between splits has builds Metal could run side by
/// side, and on how many scratch buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AsCensus {
    /// AS encoders opened: one per encode call, one more per split.
    pub encoders: u64,
    /// Segments between splits with a build or refit.
    pub segments: u64,
    /// Builds and refits encoded.
    pub ops: u64,
    /// Most builds and refits in one segment.
    pub max_seg_ops: u64,
    /// Segments with two or more.
    pub par_eligible: u64,
    /// Most distinct scratch buffers one segment used.
    pub max_seg_scratch: u64,
}

impl AsCensus {
    /// The operations one encode call encoded.
    pub(crate) fn note(&mut self, encoded: &[Op]) {
        if encoded.is_empty() {
            return;
        }
        for segment in encoded.split(|op| matches!(op, Op::Split)) {
            self.encoders += 1;
            let slots = segment.iter().filter_map(Op::scratch_slot).fold(0u32, |seen, slot| seen | 1 << slot);
            let n = segment.len() as u64;
            if n == 0 {
                continue;
            }
            self.segments += 1;
            self.ops += n;
            self.max_seg_ops = self.max_seg_ops.max(n);
            self.par_eligible += u64::from(n >= 2);
            self.max_seg_scratch = self.max_seg_scratch.max(u64::from(slots.count_ones()));
        }
    }
}

/// [`RunReport::skipped_geometries`] by [`rt::Skip`], with the DXGI formats
/// behind the format skips.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Skips {
    pub boxes: u32,
    pub types: u32,
    pub unwindowed: u32,
    pub vertex_formats: u32,
    pub vertex_strides: u32,
    pub index_formats: u32,
    /// Triangles that are given, with no whole triangle: not skipped.
    pub empty_triangles: u32,
    pub vertex_codes: Codes,
    pub index_codes: Codes,
}

impl Skips {
    pub(crate) fn note(&mut self, skip: rt::Skip) {
        match skip {
            rt::Skip::Boxes => self.boxes += 1,
            rt::Skip::Type(_) => self.types += 1,
            rt::Skip::Unwindowed => self.unwindowed += 1,
            rt::Skip::VertexFormat(code) => {
                self.vertex_formats += 1;
                self.vertex_codes.note(code);
            }
            rt::Skip::VertexStride(_) => self.vertex_strides += 1,
            rt::Skip::IndexFormat(code) => {
                self.index_formats += 1;
                self.index_codes.note(code);
            }
        }
    }

    /// Adds `other`'s counts, saturating (lifetime totals); codes are
    /// tallied by the caller.
    pub(crate) fn add(&mut self, other: &Self) {
        for (total, n) in [
            (&mut self.boxes, other.boxes),
            (&mut self.types, other.types),
            (&mut self.unwindowed, other.unwindowed),
            (&mut self.vertex_formats, other.vertex_formats),
            (&mut self.vertex_strides, other.vertex_strides),
            (&mut self.index_formats, other.index_formats),
            (&mut self.empty_triangles, other.empty_triangles),
        ] {
            *total = total.saturating_add(n);
        }
    }

    pub(crate) fn total(&self) -> u32 {
        [self.boxes, self.types, self.unwindowed, self.vertex_formats, self.vertex_strides, self.index_formats]
            .into_iter()
            .fold(0, u32::saturating_add)
    }
}

/// A run's skipped format codes and how often each was skipped: every
/// distinct code (the title's u32s, so not capped by DXGI's ~130 names).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Codes(BTreeMap<u32, u32>);

impl Codes {
    fn note(&mut self, code: u32) {
        let n = self.0.entry(code).or_default();
        *n = n.saturating_add(1);
    }

    /// `(code, count)` of the codes seen, by code.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.0.iter().map(|(&code, &n)| (code, n))
    }
}

/// How often the `"Metal: native ray tracing peaks"` line is given: by time,
/// so the tail of a run (a 3D window) is in a line, which the power-of-two
/// cadence of the main line misses for up to half the runs.
pub(crate) const PEAKS_EVERY_MS: u64 = 10_000;

/// `VICTORY_RT_STAGING_MB` that holds `need` bytes in one partition of
/// `partitions`: `need × partitions` with half again of room, in MiB, up to
/// a multiple of 16.
pub(crate) fn recommended_staging_mb(need: u64, partitions: u64) -> u64 {
    let bytes = need.saturating_mul(partitions.max(1)).saturating_mul(3) / 2;
    bytes.div_ceil(1 << 20).max(1).next_multiple_of(16)
}

/// Whether a peaks line is due at `now_ms`, with `last` when the last was
/// given (`None`: the first run, which only starts the clock).
pub(crate) fn peaks_due(last: &mut Option<u64>, now_ms: u64) -> bool {
    match *last {
        Some(at) if now_ms.saturating_sub(at) < PEAKS_EVERY_MS => false,
        Some(_) => {
            *last = Some(now_ms);
            true
        }
        None => {
            *last = Some(now_ms);
            false
        }
    }
}

/// The native ray-tracing state of one device.
pub(crate) struct RtState {
    pub registry: rt::Registry,
    pub pool: HeapPool,
    /// One ring per scratch buffer ([`parse_scratch_slots`]).
    pub scratch: Vec<FrameRing>,
    pub staging: FrameRing,
    /// Builds deferred because staging did not hold them (the peaks line's
    /// `staging_deferred`), and whether the run's one warning was given.
    pub staging_deferred: u64,
    staging_warned: bool,
    pub compact: Compact,
    pub census: AsCensus,
    /// Each scratch ring's bytes, partitions aligned.
    scratch_ring: u64,
    buffer_align: u64,
    /// Stubs on their way to title memory.
    pending_visible: Vec<Publication>,
    /// The id of the next write given to the bridge.
    next_write: u64,
    /// Objects no address names, released after `serial` completes.
    retiring: Vec<(u64, rt::Retired)>,
    /// Each top level's last instance nodes and contributions, for copies.
    tops: HashMap<u64, Arc<TopImage>>,
    fast_as: FastAs,
    fast_trace: FastTrace,
    /// How the console's typeless index formats are read
    /// ([`rt::TypelessIndex`]); the environment's as made.
    typeless_index: rt::TypelessIndex,
    /// Addresses a bottom level was built at ([`FastAs`]): one built again
    /// there is not static.
    built_bottoms: HashSet<u64>,
    /// [`rt::extra_vertex_formats`] as made.
    extra_vertex_formats: bool,
    /// `VICTORY_RT_XBOX_DECODE` ([`crate::rt_xbox_decode`]) as made.
    xbox_decode: bool,
    /// `VICTORY_RT_GUARD_BAD_VF6` ([`crate::rt_xbox_decode::guard_enabled`]) as made.
    guard_bad_vf6: bool,
    /// `VICTORY_RT_REFIT_AS_REBUILD`: which bottom-level updates are builds.
    refit_as_rebuild: crate::rt_xbox_decode::RefitAsRebuild,
    /// #5981 `VICTORY_METAL_ASYNC_AS_ENCODE`: the pass whose daemon answer
    /// is not read yet ([`Self::settle_async`]).
    as_pending: Option<AsPending>,
    /// What a settled pass withdrew, for the next run to carry.
    as_late: AsLate,
    /// [`metal_as_async::standin_scratch`]: a top level's refit takes
    /// build-sized scratch (the daemon's stand-in is a full build).
    standin_scratch: bool,
    /// `VICTORY_RT_GPU_PROBE` ([`crate::rt_gpu_probe::on`]) as made.
    probe: bool,
    /// The frame the next run plans for, and whether a 3D frame came
    /// before it ([`Self::set_plan`]): a build's [`rt::BuildNote`].
    plan_frame: u64,
    in_3d: bool,
}

/// A pass taken with a ticket: what its run registered past the prefix it
/// may keep is withdrawn when the answer says less was encoded.
struct AsPending {
    ticket: metal_as_async::Ticket,
    /// The run's command buffer ([`UNSEALED`] until sealed).
    serial: u64,
    /// What the encode returned (the run took `ops[..predicted]` as built).
    predicted: u32,
    ops: Vec<Op>,
    top_reads: Vec<(ObjectHandle, HashSet<u64>)>,
    /// The run's stub writes of objects (as given to the bridge).
    writes: Vec<Write>,
}

/// What a withdrawal leaves for the next run: its stubs went to title
/// memory as built, so the next run writes them again as unbuilt (before
/// its own writes). Its objects stay in the registry's retired list, which
/// the next run (or a sweep before it) takes with that run's command
/// buffer: a slot the withdrawn top level held still names its stand-in
/// until the next run rewrites the slot.
#[derive(Default)]
struct AsLate {
    writes: Vec<Write>,
}

#[derive(Debug, PartialEq)]
struct TopImage {
    nodes: Vec<u8>,
    contributions: Vec<u32>,
    /// The object last built or refit for it, what its instances were
    /// apart from their transforms ([`refit_key`]), and the refits since
    /// its last full build.
    object: ObjectHandle,
    refit_key: u64,
    refits: u32,
}

/// What a top level's Metal instances (72-byte records, the bottom levels'
/// generations beside) are apart from their transforms: a refit keeps the
/// tree, so only the transforms may change between two builds it joins.
fn refit_key(metal: &[u8], generations: &[u32]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (metal.len(), generations).hash(&mut hasher);
    for record in metal.chunks_exact(rt::METAL_INSTANCE_BYTES) {
        // The row-major 3x4 transform is the first 48 bytes.
        record[48..].hash(&mut hasher);
    }
    hasher.finish()
}

/// What the run's one prepare made, and on which heap.
struct Made<'a> {
    items: &'a [Prepare],
    heap: u64,
}

/// The object a build wants.
struct Wanted {
    kind: Kind,
    /// Top: the instances it must hold.
    instances: u32,
    extent: u64,
    shape: u64,
    flags: u32,
}

/// Turns a queued stub into the unbuilt one of its kind.
fn unbuild(write: &mut Write) {
    // A top level's stub carries a slot (1..=8 or out of range).
    let prior = rt::read_stub(&write.bytes).expect("queued C3 image");
    let top = prior.slot != 0;
    let marks = u32::from_le_bytes(write.bytes[..4].try_into().unwrap()) >> 16;
    let payload = if top { &[][..] } else { &write.bytes[rt::INSTANCE_BASE..] };
    write.bytes = rt::structure_image(&rt::Stub {
        slot: unbuilt_slot(if top { Kind::Top } else { Kind::Bottom }),
        elements: prior.elements,
        ..rt::Stub::default()
    }, marks, payload);
    write.object = None;
}

/// Bytes for title memory, in command order, and the object whose state
/// they show: if that object's build is not encoded they become a slot-0
/// stub.
#[derive(Clone)]
struct Write {
    va: u64,
    bytes: Vec<u8>,
    object: Option<ObjectHandle>,
    /// The [`rt::NativeAs::entry_id`] of the structure at `va` whose stub
    /// this is: once it reaches title memory the structure is visible
    /// ([`Publication`]).
    publish: Option<u64>,
}

/// A stub on its way to title memory: write `write` of command buffer
/// `serial` publishes registry entry `entry` at `va`. Only the bridge's
/// report of that very write cancels it ([`RtState::unpublished`]): a
/// dropped write never cancels another one at the same address, of another
/// entry or of another run, and an entry since replaced at that address
/// (even by one of the same generation) is never published by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Publication {
    serial: u64,
    va: u64,
    entry: u64,
    write: u64,
}

/// A slot header to point at a top level, unless its object's build is
/// not encoded.
struct SlotUpdate {
    slot: u8,
    resource_id: u64,
    contributions: Vec<u32>,
    object: ObjectHandle,
}

/// What a build of a run will target, decided before the one prepare call.
enum Target {
    /// The object already bound to the build's address (checked again for
    /// kind, size and sole ownership when the build runs).
    Bound,
    /// Prepare item `n`.
    Item(usize),
}

/// The run's settle ([`RtState::settle`]): what it came to, and the views
/// its read set was taken at ([`GuestMemory::views`]); `None`: the reads
/// need no recheck (no read set narrowed the wait, or it waited as `skip`).
struct Settled {
    outcome: SettleOutcome,
    views: Option<u64>,
}

/// What a CPU read of a settled run comes to ([`RtState::recheck`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recheck {
    /// The read stands.
    Stands,
    /// The views moved: the run settled again as `skip`; read again.
    ReadAgain,
    /// That wait gave up: nothing read counts.
    GaveUp,
}

enum Planned {
    Bottom {
        target: Target,
        geometries: Vec<GeometryDesc>,
        usage: u16,
        shape: u64,
        refit_from: Option<u64>,
        /// `VICTORY_RT_XBOX_DECODE`: what the plan decoded, by geometry
        /// index, for [`RtState::run_bottom`] to stage.
        staged: Vec<(usize, crate::rt_xbox_decode::Decoded)>,
        /// What the plan saw of the build for its [`rt::BuildNote`].
        seen: Seen,
    },
    Top {
        target: Target,
        instances: Vec<InstanceDesc>,
    },
    /// A top level whose instances were not read: the wait for the
    /// committed GPU work before the read gave up. Deferred.
    Unsettled,
    Copy,
}

/// What a bottom level's plan saw for [`RtState::run_bottom`]: why an
/// update is not a refit, and under the RT probe the used-vertex boxes,
/// whether a poisoned geometry is kept and a refit's growth.
#[derive(Default)]
struct Seen {
    why: Option<UpdBuilt>,
    boxes: Vec<(usize, crate::rt_xbox_decode::Aabb)>,
    poison: bool,
    ratio: u32,
}

/// The item a run makes for an address: its kind, and the shape (bottom)
/// or capacity (top) it fits.
struct Making {
    kind: Kind,
    fit: u64,
    item: usize,
}

#[derive(Default)]
struct Phase {
    bottom: Vec<Op>,
    top: Vec<Op>,
    bottom_dsts: HashSet<ObjectHandle>,
    top_dsts: HashSet<ObjectHandle>,
    /// Bottom levels a top level of this phase read.
    read: HashSet<u64>,
}

impl Phase {
    fn is_empty(&self) -> bool {
        self.bottom.is_empty() && self.top.is_empty()
    }
}

/// A geometry list's shapes and the usage it is built with as one key: two
/// builds with the same key fit the same Metal object. Metal sizes an
/// object for its usage too: a build into one made for another usage may
/// overflow it, and a refit of one made without `Refit` is undefined.
fn shape_of(geometries: &[GeometryDesc], usage: u16) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    usage.hash(&mut hasher);
    for g in geometries {
        // A refit updates bounds. Changing a geometry's intersection
        // behaviour must rebuild it with the options written to C3.1.
        (g.shape_key(), g.opaque, g.no_duplicate_anyhit).hash(&mut hasher);
    }
    hasher.finish()
}

/// The object an operation builds.
fn op_dst(op: &Op) -> Option<ObjectHandle> {
    match *op {
        Op::BuildBlas { dst, .. } | Op::RefitBlas { dst, .. } | Op::BuildTlas { dst, .. } => {
            Some(dst)
        }
        Op::Split => None,
    }
}

/// The stub slot of a structure with nothing native: 0 for a bottom level
/// (or the empty structure), out of range for a top level, so the lifter
/// never takes a deferred top level for a bottom level.
fn unbuilt_slot(kind: Kind) -> u32 {
    match kind {
        Kind::Top => rt::SLOT_OUT_OF_RANGE,
        Kind::Bottom => 0,
    }
}

/// The kind the stub at `va` says, newest first: this run's writes, then
/// title memory. No stub of ours there: a bottom level.
fn stub_kind(va: u64, writes: &[Write], memory: &dyn GuestMemory) -> Kind {
    let stub = match writes.iter().rev().find(|w| w.va == va) {
        Some(write) => rt::read_stub(&write.bytes),
        None => memory.read(va, rt::INSTANCE_BASE).and_then(|b| rt::read_stub(&b)),
    };
    match stub {
        Some(stub) if stub.slot != 0 => Kind::Top,
        _ => Kind::Bottom,
    }
}

/// `bytes` aligned to `align` from `ring` for command buffer `serial`; a
/// full partition is [`rescue`]d with overlapping queues.
pub(crate) fn take(ring: &mut FrameRing, bytes: u64, align: u64, serial: u64, memory: &dyn GuestMemory) -> Option<u64> {
    ring.alloc(bytes, align, serial)
        .or_else(|| rescue(ring, bytes, memory).then(|| ring.alloc(bytes, align, serial)).flatten())
}

/// `bytes` from `ring` at an offset (in the whole buffer) that is a multiple
/// of `align`, which need not be a power of two (a Float3 stream's 12 and
/// the platform's alignment); the padding is part of the reservation.
pub(crate) fn take_at_multiple(ring: &mut FrameRing, bytes: u64, align: u64, serial: u64, memory: &dyn GuestMemory) -> Option<u64> {
    let attempt = |ring: &mut FrameRing| {
        let cursor = ring.alloc(0, 1, serial)?;
        let start = cursor.checked_next_multiple_of(align.max(1))?;
        ring.alloc(start.checked_add(bytes)? - cursor, 1, serial)?;
        Some(start)
    };
    attempt(ring).or_else(|| rescue(ring, bytes, memory).then(|| attempt(ring)).flatten())
}

/// With overlapping queues, completion follows commit order across both, so
/// the next partition can stay busy behind a compute-lane flight while a
/// frame's builds fill the current one: rather than defer a build (its
/// address then names no bottom level, `missing_bottom`), move on to the
/// next partition once its last command buffer completed, waiting for it
/// when committed. Never for [`UNSEALED`] work, the buffer being encoded.
fn rescue(ring: &mut FrameRing, bytes: u64, memory: &dyn GuestMemory) -> bool {
    memory.overlap() && ring.rescue(bytes, UNSEALED, |serial| memory.settled(serial))
}

/// Where [`read_instances`] reads a top level's instances: the pointer
/// array (`pointers`, with the bytes read from it to find the rest) and the
/// descriptor regions, in read order. A direct table is one region of all
/// its descriptors; a pointer array, one region per entry. `None` when a
/// size overflows or the pointer array is unreadable.
struct InstanceRegions {
    pointers: Option<(u64, Vec<u8>)>,
    descs: Vec<(u64, usize)>,
}

fn instance_regions(memory: &dyn GuestMemory, inputs: &rt::Inputs) -> Option<InstanceRegions> {
    let none = InstanceRegions { pointers: None, descs: Vec::new() };
    let rt::Inputs::Instances { va, pointers, count } = *inputs else { return Some(none) };
    let count = count as usize;
    if count == 0 {
        return Some(none);
    }
    if !pointers {
        return Some(InstanceRegions { pointers: None, descs: vec![(va, rt::INSTANCE_DESC_BYTES.checked_mul(count)?)] });
    }
    let table = memory.read(va, 8usize.checked_mul(count)?)?;
    let descs = table
        .chunks_exact(8)
        .map(|p| (u64::from_le_bytes(p.try_into().expect("8 bytes")), rt::INSTANCE_DESC_BYTES))
        .collect();
    Some(InstanceRegions { pointers: Some((va, table)), descs })
}

/// The raw bytes [`read_instances`] parses: the pointer table, if any, then
/// each descriptor. A parity sample compares them bit for bit.
fn instance_bytes(memory: &dyn GuestMemory, inputs: &rt::Inputs) -> Option<Vec<u8>> {
    let regions = instance_regions(memory, inputs)?;
    let mut bytes = regions.pointers.map(|(_, table)| table).unwrap_or_default();
    for (at, len) in regions.descs {
        bytes.extend(memory.read(at, len)?);
    }
    Some(bytes)
}

/// What the run reads on the CPU once settled ([`GuestMemory::settle_lanes_reading`]):
/// [`instance_regions`] of each of `tops`, the stub at each of `stubs`
/// (`stub_kind` of a compacting copy's source), and what the decoder reads
/// for each of `decodes` (`VICTORY_RT_XBOX_DECODE`, [`rt_xbox_decode::ranges`]:
/// format 53's header and meshlet records as tables, since they say where
/// its table is). `None` when a size overflows or a pointer array or a
/// meshlet header is unreadable: the read set is unknown.
fn read_set(
    memory: &dyn GuestMemory,
    tops: &[&rt::Inputs],
    stubs: &[u64],
    decodes: &[GeometryDesc],
) -> Option<super::metal_rt_ordered_settle::ReadSet> {
    use super::metal_rt_ordered_settle::{Bytes, ReadSet};
    let bytes = |at: u64, len: usize| Bytes::at(at, u64::try_from(len).ok()?);
    let mut set = ReadSet::default();
    for inputs in tops {
        let regions = instance_regions(memory, inputs)?;
        if let Some((va, table)) = regions.pointers {
            set.tables.push(bytes(va, table.len())?);
        }
        for (at, len) in regions.descs {
            set.reads.push(bytes(at, len)?);
        }
    }
    for &at in stubs {
        set.reads.push(bytes(at, rt::INSTANCE_BASE)?);
    }
    let mut ranges = crate::rt_xbox_decode::Ranges::default();
    for desc in decodes {
        crate::rt_xbox_decode::ranges(desc, &|va, len| memory.read(va, len), &mut ranges)?;
    }
    for (at, len) in ranges.tables {
        set.tables.push(Bytes::at(at, len)?);
    }
    for (at, len) in ranges.reads {
        set.reads.push(Bytes::at(at, len)?);
    }
    Some(set)
}

fn read_instances(memory: &dyn GuestMemory, inputs: &rt::Inputs) -> Option<Vec<InstanceDesc>> {
    let regions = instance_regions(memory, inputs)?;
    let mut instances = Vec::new();
    for (at, len) in regions.descs {
        let bytes = memory.read(at, len)?;
        if regions.pointers.is_some() {
            instances.push(InstanceDesc::parse(bytes.as_slice().try_into().ok()?));
        } else {
            instances.extend(bytes.chunks_exact(rt::INSTANCE_DESC_BYTES).map(|d| InstanceDesc::parse(d.try_into().expect("64 bytes"))));
        }
    }
    Some(instances)
}

impl RtState {
    pub(crate) fn new(
        pool: HeapPool,
        scratch_bytes: u64,
        staging_bytes: u64,
        compact: Compact,
        buffer_align: u64,
    ) -> Self {
        // FrameRing aligns its local cursor. Make every partition base aligned too.
        let ring = |bytes: u64, align| {
            let frame_count = super::metal_rt_heap::RING_FRAMES as u64;
            let partition = bytes / frame_count;
            (partition - partition % align) * frame_count
        };
        let scratch_ring = ring(scratch_bytes, buffer_align.max(SCRATCH_ALIGN));
        Self {
            registry: rt::Registry::default(),
            pool,
            scratch: vec![FrameRing::new(scratch_ring)],
            staging: FrameRing::new(ring(staging_bytes, buffer_align.max(64))),
            staging_deferred: 0,
            staging_warned: false,
            census: AsCensus::default(),
            scratch_ring,
            buffer_align,
            compact,
            pending_visible: Vec::new(),
            next_write: 0,
            retiring: Vec::new(),
            tops: HashMap::new(),
            fast_as: FastAs::Off,
            fast_trace: FastTrace(false),
            typeless_index: rt::TypelessIndex::from_env(),
            built_bottoms: HashSet::new(),
            extra_vertex_formats: rt::extra_vertex_formats(),
            xbox_decode: crate::rt_xbox_decode::enabled(),
            guard_bad_vf6: crate::rt_xbox_decode::guard_enabled(),
            refit_as_rebuild: crate::rt_xbox_decode::refit_as_rebuild(),
            as_pending: None,
            as_late: AsLate::default(),
            standin_scratch: metal_as_async::standin_scratch(),
            probe: crate::rt_gpu_probe::on(),
            plan_frame: 0,
            in_3d: false,
        }
    }

    /// The frame the next run plans for, and whether a 3D frame came before.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn set_plan(&mut self, frame: u64, in_3d: bool) {
        self.plan_frame = frame;
        self.in_3d = in_3d;
    }

    /// `slots` scratch rings of the bytes [`Self::new`] gave one; one as
    /// made. Before the first frame.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn with_scratch_slots(mut self, slots: usize) -> Self {
        self.scratch = (0..slots.max(1)).map(|_| FrameRing::new(self.scratch_ring)).collect();
        self
    }

    /// The scratch rings' `(overflows, stalls, rescues)`, summed.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn scratch_counts(&self) -> (u64, u64, u64) {
        self.scratch.iter().fold((0, 0, 0), |(o, s, r), ring| (o + ring.overflows, s + ring.stalls, r + ring.rescues))
    }

    /// The peaks since the last call, for the `"Metal: native ray tracing peaks"`
    /// line ([`peaks_due`]): `(scratch, staging, heap used)` bytes. Scratch is the most one
    /// partition of any scratch buffer held (`VICTORY_RT_SCRATCH_SLOTS`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn take_peaks(&mut self) -> (u64, u64, u64) {
        let scratch = self.scratch.iter_mut().map(FrameRing::take_peak).max().unwrap_or(0);
        (scratch, self.staging.take_peak(), self.pool.take_peak_used())
    }

    /// Scratch for the `index`-th build of its segment: `(slot, offset)`.
    fn take_scratch(&mut self, index: usize, bytes: u64, serial: u64, memory: &dyn GuestMemory) -> Option<(u8, u64)> {
        let slot = index % self.scratch.len();
        let align = self.buffer_align.max(SCRATCH_ALIGN);
        let at = take(&mut self.scratch[slot], bytes, align, serial, memory)?;
        Some((slot as u8, at))
    }

    /// Whether [`rt::extra_vertex_format`] is taken; the environment's
    /// [`rt::extra_vertex_formats`] as made.
    #[cfg(test)]
    fn with_extra_vertex_formats(mut self, extra: bool) -> Self {
        self.extra_vertex_formats = extra;
        self
    }

    /// `VICTORY_RT_XBOX_DECODE`; the environment's as made.
    #[cfg(test)]
    fn with_xbox_decode(mut self, xbox_decode: bool) -> Self {
        self.xbox_decode = xbox_decode;
        self
    }

    /// `VICTORY_RT_GUARD_BAD_VF6`; the environment's as made.
    #[cfg(test)]
    fn with_guard_bad_vf6(mut self, guard: bool) -> Self {
        self.guard_bad_vf6 = guard;
        self
    }

    /// `VICTORY_RT_REFIT_AS_REBUILD`; the environment's as made.
    #[cfg(test)]
    fn with_refit_as_rebuild(mut self, mode: crate::rt_xbox_decode::RefitAsRebuild) -> Self {
        self.refit_as_rebuild = mode;
        self
    }

    /// `VICTORY_RT_GPU_PROBE`; the environment's as made.
    #[cfg(test)]
    fn with_probe(mut self, probe: bool) -> Self {
        self.probe = probe;
        self
    }

    /// [`Self::standin_scratch`]; the switch's as made.
    #[cfg(test)]
    fn with_standin_scratch(mut self, standin_scratch: bool) -> Self {
        self.standin_scratch = standin_scratch;
        self
    }

    /// Native structures' usage ([`FastAs`]); `Off` as made.
    pub(crate) fn with_fast_as(mut self, fast_as: FastAs) -> Self {
        self.fast_as = fast_as;
        self
    }

    /// [`FastTrace`]; off as made.
    pub(crate) fn with_fast_trace(mut self, fast_trace: FastTrace) -> Self {
        self.fast_trace = fast_trace;
        self
    }

    /// [`rt::TypelessIndex`]; the environment's as made.
    #[cfg(test)]
    pub(crate) fn with_typeless_index(mut self, typeless_index: bool) -> Self {
        self.typeless_index = rt::TypelessIndex(typeless_index);
        self
    }

    /// Refits a top level takes in a row before its next full build.
    fn top_refits_before_build(&self) -> u32 {
        if self.fast_trace.0 { FAST_TRACE_TOP_REFITS } else { TOP_REFITS_BEFORE_BUILD }
    }

    /// A bottom level's usage: the title's, and a fast trace for a static
    /// one ([`FastAs`]) or for any without updates ([`FastTrace`]); `again`:
    /// this run builds its address before. Planned once per build, then
    /// carried.
    fn bottom_usage(&self, build: &Build, again: bool) -> u16 {
        let usage = rt::usage_bits(Kind::Bottom, build.flags);
        if self.fast_trace.0 && build.flags & rt::build_flags::ALLOW_UPDATE == 0 {
            return (usage & !rt::usage::FAST_BUILD) | rt::usage::FAST_TRACE;
        }
        let asks_updates = build.flags & (rt::build_flags::ALLOW_UPDATE | rt::build_flags::PREFER_FAST_BUILD) != 0;
        if self.fast_as == FastAs::Off || asks_updates || again || self.built_bottoms.contains(&build.dest) {
            usage
        } else {
            usage | rt::usage::FAST_TRACE
        }
    }

    /// A top level's usage, also its shape: refittable with [`FastAs`].
    fn top_usage(&self, build: &Build) -> u16 {
        let usage = rt::usage_bits(Kind::Top, build.flags);
        if self.fast_as == FastAs::Off { usage } else { usage | rt::usage::REFIT }
    }

    /// The instance nodes (C3, [`rt::INSTANCE_STRIDE`] bytes each, in
    /// instance order) of the top level last built at `dest`: what its
    /// image holds, kept on the host (`VICTORY_RT_GPU_PROBE`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn top_nodes(&self, dest: u64) -> Option<&[u8]> {
        self.tops.get(&dest).map(|top| &top.nodes[..])
    }

    /// A new frame for the scratch and staging rings.
    pub(crate) fn begin_frame(&mut self) {
        for ring in &mut self.scratch {
            ring.begin_frame();
        }
        self.staging.begin_frame();
    }

    /// Runs one run of builder commands for command buffer `serial`.
    pub(crate) fn run(
        &mut self,
        serial: u64,
        commands: &[Command],
        bridge: &mut dyn RtBridge,
        memory: &dyn GuestMemory,
    ) -> RunReport {
        let mut report = RunReport::default();
        // The caller settles a pending pass first; one it did not settle
        // has no answer: nothing of its withdrawable tail stays.
        if self.as_pending.is_some() {
            self.settle_async(None);
        }
        // The wait for the committed GPU work before the run's first
        // instance read, once it settled ([`Self::settle`]); the copies
        // recheck their reads against it too ([`Self::recheck`]).
        let mut lanes = None;
        let (plans, mut items) = self.plan(commands, memory, &mut lanes, &mut report);
        if self.fast_as != FastAs::Off {
            for command in commands {
                if let Command::Build(build) = command
                    && matches!(build.inputs, rt::Inputs::Geometry(_))
                {
                    self.built_bottoms.insert(build.dest);
                }
            }
        }
        let heap = self.prepare(bridge, &mut items, &mut report);
        let made = Made {
            items: &items,
            heap,
        };

        let mut phases = vec![Phase::default()];
        let mut uploads: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut writes: Vec<Write> = Vec::new();
        let mut slots: Vec<SlotUpdate> = Vec::new();
        // Each top level built: its object and the bottom levels it read.
        let mut top_reads: Vec<(ObjectHandle, HashSet<u64>)> = Vec::new();
        for (command, plan) in commands.iter().zip(plans) {
            let slot = match (command, plan) {
                (
                    Command::Build(build),
                    Planned::Bottom {
                        target,
                        geometries,
                        usage,
                        shape,
                        refit_from,
                        staged,
                        seen,
                    },
                ) => {
                    self.run_bottom(
                        serial,
                        build,
                        &target,
                        (geometries, staged),
                        (usage, shape),
                        (refit_from, seen),
                        &made,
                        &mut phases,
                        (&mut uploads, &mut writes),
                        memory,
                        &mut report,
                    );
                    None
                }
                (Command::Build(build), Planned::Top { target, instances }) => self.run_top(
                    serial,
                    build,
                    &target,
                    instances,
                    &made,
                    &mut phases,
                    &mut uploads,
                    &mut writes,
                    &mut top_reads,
                    memory,
                    &mut report,
                ),
                (Command::Build(build), Planned::Unsettled) => {
                    report.unsettled += 1;
                    self.defer(build, &mut writes, &mut report);
                    None
                }
                (Command::Copy(copy), Planned::Copy) => {
                    self.run_copy(copy, memory, bridge, &mut writes, &mut lanes, &mut report)
                }
                _ => unreachable!("a plan per command, of its kind"),
            };
            slots.extend(slot);
        }

        let mut ops = Vec::new();
        for phase in phases.into_iter().filter(|p| !p.is_empty()) {
            if !ops.is_empty() {
                ops.push(Op::Split);
            }
            let both = !phase.bottom.is_empty() && !phase.top.is_empty();
            ops.extend(phase.bottom);
            if both {
                ops.push(Op::Split);
            }
            ops.extend(phase.top);
            report.phases += 1;
        }
        report.ops = ops.len() as u32;
        let mut done = ops.len();
        if !ops.is_empty() {
            let staging = &mut self.staging;
            let encoded = bridge.encode_with_staging(&ops, &uploads, "victory rt", &mut |len, align| {
                // Vertex strides need not be powers of two. Align the absolute buffer
                // address and include its padding in the fenced reservation.
                let attempt = |ring: &mut FrameRing| {
                    let cursor = ring.alloc(0, 1, serial)?;
                    let start = cursor.checked_next_multiple_of(align)?;
                    ring.alloc(start.checked_add(len)? - cursor, 1, serial)?;
                    Some(start)
                };
                attempt(staging).or_else(|| rescue(staging, len, memory).then(|| attempt(staging)).flatten())
            });
            done = usize::try_from(encoded).map_or(ops.len(), |n| n.min(ops.len()));
            report.encodes += 1;
            self.census.note(&ops[..done]);
            if let Some(ticket) = metal_as_async::Ticket::from_pad(bridge.take_pad()) {
                self.as_pending = Some(AsPending {
                    ticket,
                    serial,
                    predicted: done as u32,
                    ops: ops[..done].to_vec(),
                    top_reads: top_reads.clone(),
                    writes: Vec::new(),
                });
            }
        }
        if done < ops.len() {
            self.fail(
                serial,
                &ops[done..],
                &top_reads,
                &mut writes,
                &mut slots,
                &mut report,
            );
        }
        if let Some(pending) = self.as_pending.as_mut() {
            pending.writes = writes.iter().filter(|w| w.object.is_some()).cloned().collect();
        }
        // A withdrawn pass's stubs as unbuilt first: this run's own writes
        // to the same addresses come after them.
        let late = std::mem::take(&mut self.as_late);
        for write in late.writes.iter().chain(&writes) {
            let id = self.next_write;
            self.next_write = id.wrapping_add(1);
            if let Some(entry) = write.publish {
                self.pending_visible.push(Publication { serial, va: write.va, entry, write: id });
            }
            bridge.write(id, write.va, &write.bytes);
        }
        report.writes = writes.len() as u32;
        for update in &slots {
            bridge.set_slot(update.slot, update.resource_id, &update.contributions);
        }
        for (slot, resource_id) in self.registry.take_dirty_slots() {
            if !slots
                .iter()
                .any(|u| u.slot == slot && u.resource_id == resource_id)
            {
                bridge.set_slot(slot, resource_id, &[]);
            }
        }
        // Addresses that stopped naming a top level (rebuilt as bottom
        // levels, overlapped, failed) keep no instance nodes for copies.
        self.forget_stale_tops();
        for retired in self.registry.take_retired() {
            self.retiring.push((serial, retired));
        }
        report
    }

    /// The ticket of the pass whose answer is still to be read.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn pending_ticket(&self) -> Option<metal_as_async::Ticket> {
        self.as_pending.as_ref().map(|p| p.ticket)
    }

    /// Settles the pending pass with the daemon's `answer` (`None`: none
    /// came): returns the ticket, what the encode predicted and the
    /// decision. What the run registered past the prefix kept is withdrawn
    /// as a failed encode is ([`Self::fail`]): those structures and the top
    /// levels that read them leave the registry, their stubs are never
    /// published, the next run writes them unbuilt and retires their objects.
    pub(crate) fn settle_async(
        &mut self,
        answer: Option<metal_as_async::Answer>,
    ) -> Option<(metal_as_async::Ticket, u32, metal_as_async::Settled)> {
        let pending = self.as_pending.take()?;
        let settled = metal_as_async::settle(pending.ticket, pending.predicted, answer);
        if settled.keep < pending.predicted {
            self.withdraw(pending.serial, &pending.ops[settled.keep as usize..], &pending.top_reads, pending.writes);
        }
        Some((pending.ticket, pending.predicted, settled))
    }

    /// [`Self::fail`] after the run: its writes already went to the bridge.
    fn withdraw(&mut self, serial: u64, failed: &[Op], top_reads: &[(ObjectHandle, HashSet<u64>)], mut writes: Vec<Write>) {
        let mut objects: HashSet<ObjectHandle> = failed.iter().filter_map(op_dst).collect();
        let mut gone: HashSet<u64> = objects.iter().flat_map(|&o| self.registry.addresses_of(o)).collect();
        for (top, read) in top_reads {
            if !objects.contains(top) && !read.is_disjoint(&gone) {
                objects.insert(*top);
                gone.extend(self.registry.addresses_of(*top));
            }
        }
        for &va in &gone {
            self.registry.remove(va);
            self.tops.remove(&va);
        }
        self.pending_visible.retain(|p| p.serial != serial || !gone.contains(&p.va));
        writes.retain(|w| w.object.is_some_and(|o| objects.contains(&o)));
        for write in &mut writes {
            unbuild(write);
            write.publish = None;
        }
        self.as_late.writes.extend(writes);
        self.forget_stale_tops();
    }

    /// Command buffers up to `serial` completed: their stubs are in title
    /// memory, their ring ranges free, and the objects retired by them
    /// can go. Returns those objects for the bridge to release.
    pub(crate) fn completed(&mut self, serial: u64) -> Vec<rt::Retired> {
        let (done, pending): (Vec<_>, Vec<_>) = self
            .pending_visible
            .drain(..)
            .partition(|p| p.serial <= serial);
        self.pending_visible = pending;
        for p in done {
            self.registry.mark_visible(p.va, p.entry);
        }
        for ring in &mut self.scratch {
            ring.completed(serial);
        }
        self.staging.completed(serial);
        let (gone, kept): (Vec<_>, Vec<_>) =
            self.retiring.drain(..).partition(|&(s, _)| s <= serial);
        self.retiring = kept;
        gone.into_iter().map(|(_, r)| r).collect()
    }

    /// The bridge dropped the writes `dropped` (ids given to
    /// [`RtBridge::write`]): those stubs never reach title memory, so they
    /// make nothing visible (a visible stub the title never got would read
    /// as reused memory to [`Self::sweep`]). Only those very writes: another
    /// write to the same address, of another entry or another run, still
    /// publishes what it carries. An entry none of whose writes
    /// reached or can still reach title memory is unpublished
    /// ([`rt::Registry::mark_lost`]): the next sweep drops it, as nothing
    /// can tell whether the title still owns that memory.
    pub(crate) fn unpublished(&mut self, dropped: &[u64]) {
        if dropped.is_empty() {
            return;
        }
        let (lost, kept): (Vec<_>, Vec<_>) =
            self.pending_visible.drain(..).partition(|p| dropped.contains(&p.write));
        self.pending_visible = kept;
        for p in lost {
            if !self.pending_visible.iter().any(|q| q.va == p.va && q.entry == p.entry) {
                self.registry.mark_lost(p.va, p.entry);
            }
        }
    }

    /// Called after the bridge drops the Metal object, including a retired
    /// bottom level whose last TLAS pin outlived its last address.
    pub(crate) fn released(&mut self, object: ObjectHandle, heap: u64, bytes: u64) {
        self.registry.released(object);
        self.pool.released(heap, bytes);
    }

    /// Runs encoded with [`UNSEALED`] went into command buffer `serial`.
    pub(crate) fn seal(&mut self, serial: u64) {
        debug_assert_ne!(serial, UNSEALED);
        if let Some(p) = self.as_pending.as_mut().filter(|p| p.serial == UNSEALED) {
            p.serial = serial;
        }
        for p in self.pending_visible.iter_mut().filter(|p| p.serial == UNSEALED) {
            p.serial = serial;
        }
        for e in self.retiring.iter_mut().filter(|e| e.0 == UNSEALED) {
            e.0 = serial;
        }
        for ring in &mut self.scratch {
            ring.seal(UNSEALED, serial);
        }
        self.staging.seal(UNSEALED, serial);
    }

    /// Whether objects wait for their command buffer to complete.
    pub(crate) fn retiring(&self) -> bool {
        !self.retiring.is_empty()
    }

    /// Drops structures whose memory the title reused (their canary is
    /// gone). The objects retire with `serial`.
    pub(crate) fn sweep(&mut self, serial: u64, memory: &dyn GuestMemory) -> usize {
        let dropped = self.registry.sweep(|va| memory.read_u32(va));
        self.forget_stale_tops();
        for retired in self.registry.take_retired() {
            self.retiring.push((serial, retired));
        }
        dropped
    }

    fn forget_stale_tops(&mut self) {
        let registry = &self.registry;
        self.tops
            .retain(|va, _| registry.get(*va).is_some_and(|e| e.kind == Kind::Top));
    }

    /// Decides every build's target and gathers what must be made. Follows
    /// the run's own effects on each address: what an earlier command made
    /// there (by kind), and which addresses a compacting copy shares.
    fn plan(
        &self,
        commands: &[Command],
        memory: &dyn GuestMemory,
        lanes: &mut Option<Settled>,
        report: &mut RunReport,
    ) -> (Vec<Planned>, Vec<Prepare>) {
        let mut items: Vec<Prepare> = Vec::new();
        // The item the run last made for each address.
        let mut making: HashMap<u64, Making> = HashMap::new();
        // Addresses whose object a copy of this run shares.
        let mut shared: HashSet<u64> = HashSet::new();
        // Addresses of bottom levels this run builds ([`Self::bottom_usage`]).
        let mut planned_bottoms: HashSet<u64> = HashSet::new();
        // Addresses an unsettled top level of this run defers: the object
        // there is unbound when it runs, so no later build may take it.
        let mut vacated: HashSet<u64> = HashSet::new();
        let mut plans = Vec::with_capacity(commands.len());
        // Every top level's inputs in the run: the parity sample covers each
        // TLAS a later top level of the run reads, not only the first.
        let tops: Vec<&rt::Inputs> = commands
            .iter()
            .filter_map(|c| match c {
                Command::Build(b) if matches!(b.inputs, rt::Inputs::Instances { .. }) => Some(&b.inputs),
                _ => None,
            })
            .collect();
        // Compacting copies to another address read the source's stub
        // (`run_copy`), after the settle when they follow a top level.
        let stubs: Vec<u64> = commands
            .iter()
            .filter_map(|c| match c {
                Command::Copy(copy) if copy.mode == rt::copy_mode::COMPACT && copy.dst != copy.src => Some(copy.src),
                _ => None,
            })
            .collect();
        // `VICTORY_RT_XBOX_DECODE`: every geometry of the run the decoder
        // reads on the CPU, for the settle's read set (empty when off).
        let decodes: Vec<GeometryDesc> = if self.xbox_decode {
            commands
                .iter()
                .filter_map(|c| match c {
                    Command::Build(build @ Build { inputs: rt::Inputs::Geometry(g), .. }) => Some((g, build.is_update())),
                    _ => None,
                })
                .flat_map(|(g, update)| g.iter().map(move |g| (g, update)))
                .map(|(g, update)| {
                    let (d, skip) = GeometryDesc::classify_xbox(g, self.extra_vertex_formats, self.typeless_index, true);
                    (crate::rt_xbox_decode::for_build(d, g, update), skip)
                })
                .filter(|(d, skip)| skip.is_none() && d.xbox.on && d.triangle_count != 0)
                .map(|(d, _)| d)
                .collect()
        } else {
            Vec::new()
        };
        // The object at `va` before the run, if this run did not touch the
        // address and no other address names it.
        let bound = |va: u64, shared: &HashSet<u64>, vacated: &HashSet<u64>| {
            self.registry.get(va).filter(|e| {
                !shared.contains(&va) && !vacated.contains(&va) && self.registry.refs(e.object) == 1
            })
        };
        for command in commands {
            let build = match command {
                Command::Build(build) => build,
                Command::Copy(copy) => {
                    if copy.mode == rt::copy_mode::COMPACT && copy.dst != copy.src {
                        making.remove(&copy.src);
                        making.remove(&copy.dst);
                        shared.insert(copy.src);
                        shared.insert(copy.dst);
                    }
                    plans.push(Planned::Copy);
                    continue;
                }
            };
            let prior = making.get(&build.dest).map(|m| (m.kind, m.fit, m.item));
            let mut make = |items: &mut Vec<Prepare>, kind: Kind, fit: u64, prepare: Prepare| {
                items.push(prepare);
                let item = items.len() - 1;
                making.insert(build.dest, Making { kind, fit, item });
                Target::Item(item)
            };
            match &build.inputs {
                rt::Inputs::Geometry(geometry) => {
                    let mut geometries: Vec<GeometryDesc> = geometry
                        .iter()
                        .map(|g| {
                            let (desc, skip) = GeometryDesc::classify_xbox(g, self.extra_vertex_formats, self.typeless_index, self.xbox_decode);
                            // An update reads format 53 from `IB` as given (`ReloadTriangles`).
                            let desc = crate::rt_xbox_decode::for_build(desc, g, build.is_update());
                            match skip {
                                Some(skip) => {
                                    report.skipped_geometries += 1;
                                    report.skips.note(skip);
                                }
                                None => report.skips.empty_triangles += u32::from(desc.triangle_count == 0),
                            }
                            desc
                        })
                        .collect();
                    // `VICTORY_RT_XBOX_DECODE`: decoded or checked now, on
                    // the CPU, after the settle (as a top level's instances).
                    let mut staged = Vec::new();
                    let mut emptied = false;
                    let decoding = geometries.iter().any(|d| d.xbox.on && d.triangle_count != 0);
                    if decoding {
                        let started = crate::clock_diet::start(true);
                        let read = Self::settle(memory, lanes, report, &tops, &stubs, &decodes)
                            .then(|| loop {
                                let decoded: Vec<_> = geometries
                                    .iter()
                                    .map(|d| (d.xbox.on && d.triangle_count != 0).then(|| crate::rt_xbox_decode::decode(d, &|va, len| memory.read(va, len))))
                                    .collect();
                                match Self::recheck(memory, lanes, report) {
                                    Recheck::Stands => break Some(decoded),
                                    Recheck::ReadAgain => {}
                                    Recheck::GaveUp => break None,
                                }
                            })
                            .flatten();
                        // The settle's wait is in the time too: what decoding costs the submit thread.
                        let decoded_tris = geometries.iter().filter(|d| d.xbox.on).map(|d| u64::from(d.triangle_count)).sum();
                        crate::rt_xbox_decode::note_cost(started.map_or(0, |at| at.elapsed().as_micros() as u64), decoded_tris);
                        let Some(decoded) = read else {
                            making.remove(&build.dest);
                            vacated.insert(build.dest);
                            plans.push(Planned::Unsettled);
                            continue;
                        };
                        for (i, result) in decoded.into_iter().enumerate() {
                            match result {
                                None => {}
                                Some(Ok(d)) => {
                                    crate::rt_xbox_decode::note_decoded(&geometries[i], &d, &|va, len| memory.read(va, len));
                                    // Formula A: Metal's vertex window (or
                                    // the staged vertices) holds `max_idx + 1`.
                                    if let Some(used) = d.used {
                                        geometries[i].vertex_count = used;
                                    }
                                    // The title's vertices past the recorded window: Metal
                                    // would not be given them (the indices moved since).
                                    let g = &geometries[i];
                                    if d.vertices.is_none()
                                        && memory.window_room(g.vertex_va).is_some_and(|room| g.vertex_bytes().is_none_or(|b| b > room))
                                    {
                                        report.past_window += 1;
                                        geometries[i] = geometries[i].emptied();
                                        emptied = true;
                                        continue;
                                    }
                                    if d.vertices.is_some() || d.indices.is_some() {
                                        staged.push((i, d));
                                    }
                                }
                                Some(Err(reject)) => {
                                    crate::rt_xbox_decode::note_rejected(&geometries[i], &reject, &|va, len| memory.read(va, len), build.dest);
                                    geometries[i] = geometries[i].emptied();
                                    emptied = true;
                                }
                            }
                        }
                    }
                    let probe = self.probe;
                    let (boxes, poison) = if probe || self.guard_bad_vf6 {
                        Self::scan_vf6(build.dest, geometry, &mut geometries, &mut staged, emptied, self.guard_bad_vf6, probe, memory)
                    } else {
                        (Vec::new(), false)
                    };
                    let usage = self.bottom_usage(build, !planned_bottoms.insert(build.dest));
                    let shape = shape_of(&geometries, usage);
                    let source = if build.source == 0 {
                        build.dest
                    } else {
                        build.source
                    };
                    let mut seen = Seen { boxes, poison, ..Seen::default() };
                    let found = build.is_update().then(|| self.registry.bottom(source));
                    seen.why = match found {
                        Some(None) => Some(UpdBuilt::NoSource),
                        Some(Some(e)) if !e.refit => Some(UpdBuilt::NoRefit),
                        Some(Some(e)) if e.shape != shape => Some(UpdBuilt::Shape),
                        _ => None,
                    };
                    let refit_src = found.flatten().filter(|e| e.refit && e.shape == shape);
                    let refit_from = refit_src.map(|_| source);
                    // What the update starts from, and under the probe its
                    // boxes against its last full build's, whether or not
                    // the lever builds it afresh. A lever build starts a new
                    // note, so past the first update that arm compares with
                    // the previous update, not with the title's build.
                    if let Some(e) = refit_src {
                        let ops = &mut report.as_ops;
                        ops.refit_src_pre3d += u64::from(e.note.pre3d);
                        if probe {
                            ops.refit_src_flat += u64::from(e.note.flat);
                            ops.refit_src_poison += u64::from(e.note.poison);
                            let growth = crate::rt_xbox_decode::refit_growth(build.dest, source, &e.note.boxes, &seen.boxes);
                            ops.refit_blown += u64::from(growth.blown);
                            ops.refit_ratio_max = ops.refit_ratio_max.max(u64::from(growth.ratio));
                            seen.ratio = growth.ratio;
                        }
                    }
                    let refit_from = refit_from.filter(|_| {
                        let rebuild = self.refit_as_rebuild.rebuilds(geometry);
                        if rebuild {
                            report.refit_rebuilds += 1;
                            crate::rt_xbox_decode::note_refit_rebuild();
                            seen.why = Some(UpdBuilt::Policy);
                        }
                        !rebuild
                    });
                    let target = match prior {
                        Some((Kind::Bottom, fit, item)) if fit == shape => Target::Item(item),
                        // Something else of this run is there by then.
                        Some(_) => {
                            make(&mut items, Kind::Bottom, shape, bottom_item(usage, &geometries))
                        }
                        None if bound(build.dest, &shared, &vacated)
                            .is_some_and(|e| e.kind == Kind::Bottom && e.shape == shape) =>
                        {
                            Target::Bound
                        }
                        None => {
                            make(&mut items, Kind::Bottom, shape, bottom_item(usage, &geometries))
                        }
                    };
                    plans.push(Planned::Bottom {
                        target,
                        geometries,
                        usage,
                        shape,
                        refit_from,
                        staged,
                        seen,
                    });
                }
                rt::Inputs::Instances { .. } => {
                    // The read first, then the recheck: equal views after it
                    // mean the read set held while it was taken.
                    let read = Self::settle(memory, lanes, report, &tops, &stubs, &decodes)
                        .then(|| loop {
                            let instances = read_instances(memory, &build.inputs);
                            match Self::recheck(memory, lanes, report) {
                                Recheck::Stands => break Some(instances),
                                Recheck::ReadAgain => {}
                                Recheck::GaveUp => break None,
                            }
                        })
                        .flatten();
                    let Some(instances) = read else {
                        making.remove(&build.dest);
                        vacated.insert(build.dest);
                        plans.push(Planned::Unsettled);
                        continue;
                    };
                    let instances = instances.unwrap_or_else(|| {
                        report.unreadable_instances += 1;
                        Vec::new()
                    });
                    let n = instances.len() as u32;
                    let capacity = n.next_power_of_two().max(MIN_TOP_CAPACITY);
                    // A top level's shape is its usage.
                    let usage = self.top_usage(build);
                    let item = || Prepare {
                        kind: rt::as_kind::TLAS_INDIRECT,
                        usage,
                        count: capacity,
                        geometries: Vec::new(),
                        made: None,
                    };
                    let target = match prior {
                        Some((Kind::Top, fit, item))
                            if fit >= u64::from(n) && items[item].usage == usage =>
                        {
                            Target::Item(item)
                        }
                        Some(_) => make(&mut items, Kind::Top, u64::from(capacity), item()),
                        None if bound(build.dest, &shared, &vacated).is_some_and(|e| {
                            e.kind == Kind::Top && e.capacity >= n && e.shape == u64::from(usage)
                        }) =>
                        {
                            Target::Bound
                        }
                        None => make(&mut items, Kind::Top, u64::from(capacity), item()),
                    };
                    plans.push(Planned::Top { target, instances });
                }
            }
        }
        debug_assert_eq!(report.skips.total(), report.skipped_geometries);
        (plans, items)
    }

    /// Whether a top level may read its instances from title memory on the
    /// CPU ([`read_instances`]). With overlapping queues a producer
    /// committed before the run may still be writing them: the run's first
    /// read waits for every committed buffer ([`GuestMemory::settle_lanes`]),
    /// so no torn instance is read. Nothing is committed while the run is
    /// planned (one submit thread encodes it), so the later reads of a
    /// settled run need no wait. A wait that gave up settles nothing: no
    /// read, and the next top level asks again (a buffer known stalled then
    /// fails at once).
    ///
    /// With the lanes off (`overlap()` false) it returns at once: no wait,
    /// not even for a CPU write or copy the guest queue attached to a
    /// committed buffer (`metal_render::write_after`), which the completion
    /// worker runs only once that buffer completes. The lanes-on
    /// `VICTORY_METAL_RT_ORDERED_SETTLE=skip` drops the GPU producers' wait
    /// as the lanes-off path does but still waits for that buffer
    /// (`metal_rt_ordered_settle`, `Bounds::cpu`); `skip_overlap` only for
    /// such a write meeting what the run reads ([`read_set`]: its top levels'
    /// instances and its compacting copies' source stubs).
    ///
    /// The shadow parity sample reads every top level's instances in the run
    /// (`tops`) and compares them all after the wait: the settled run reads
    /// each of them without another wait.
    ///
    /// `skip_overlap` takes the views ([`GuestMemory::views`]) before the
    /// read set; each read after the settle is then rechecked against them
    /// ([`Self::recheck`]). Views changing at that moment: no read set (the
    /// wait is `skip`'s), nothing to recheck.
    fn settle(
        memory: &dyn GuestMemory,
        lanes: &mut Option<Settled>,
        report: &mut RunReport,
        tops: &[&rt::Inputs],
        stubs: &[u64],
        decodes: &[GeometryDesc],
    ) -> bool {
        if !memory.overlap() || lanes.is_some() {
            return true;
        }
        let views = memory.views();
        let read_all = || tops.iter().map(|inputs| instance_bytes(memory, inputs)).collect::<Vec<_>>();
        let mut sample = None;
        let mut reads = || views.and_then(|_| read_set(memory, tops, stubs, decodes));
        match memory.settle_lanes_reading(&mut reads, &mut || sample = Some(read_all())) {
            SettleOutcome::TimedOut => false,
            outcome => {
                if let Some(before) = sample && outcome == SettleOutcome::Settled {
                    memory.ordered_parity(before == read_all());
                }
                report.settles += u32::from(outcome == SettleOutcome::Settled);
                *lanes = Some(Settled { outcome, views });
                true
            }
        }
    }

    /// After a CPU read of title memory in a settled run (an instance table,
    /// a copy's source stub): whether it stands. It does when the run did
    /// not settle, or its settle needs no recheck, or the views are those its
    /// read set was taken at. Otherwise a pending write the settle skipped
    /// may have been redirected onto what was read: the run settles again as
    /// `skip` ([`GuestMemory::settle_again`]) and the caller reads again,
    /// with nothing more to recheck; a wait that gives up leaves the run
    /// unsettled, so a later read settles afresh.
    fn recheck(memory: &dyn GuestMemory, lanes: &mut Option<Settled>, report: &mut RunReport) -> Recheck {
        let Some(settled) = lanes.as_mut() else { return Recheck::Stands };
        let Some(views) = settled.views else { return Recheck::Stands };
        if memory.views() == Some(views) {
            return Recheck::Stands;
        }
        settled.views = None;
        report.regens += 1;
        match memory.settle_again() {
            SettleOutcome::TimedOut => {
                *lanes = None;
                Recheck::GaveUp
            }
            outcome => {
                settled.outcome = outcome;
                Recheck::ReadAgain
            }
        }
    }

    /// One prepare crossing for everything the run makes, on the current
    /// heap; what does not fit is deferred. The heap used (0: none).
    fn prepare(
        &mut self,
        bridge: &mut dyn RtBridge,
        items: &mut [Prepare],
        report: &mut RunReport,
    ) -> u64 {
        if items.is_empty() {
            return 0;
        }
        let Some(heap) = self.pool.current() else {
            self.pool.note_deferred(items.len() as u64);
            return 0;
        };
        let made = bridge.prepare(heap, items).min(items.len());
        for item in &mut items[made..] {
            item.made = None;
        }
        let bytes = items[..made]
            .iter()
            .filter_map(|i| i.made.map(|m| m.heap_size))
            .fold(0, u64::saturating_add);
        self.pool.placed(heap, bytes, made, items.len());
        report.made += made as u32;
        heap
    }

    /// The object for a build: bound already, or just made and bound now.
    /// `None` (the build is deferred) for an object of another kind or too
    /// small, one that retired, or one another address shares.
    fn object_for(
        &mut self,
        va: u64,
        target: &Target,
        made: &Made,
        wanted: Wanted,
    ) -> Option<(ObjectHandle, u64, u64)> {
        let found = match *target {
            Target::Bound => {
                let e = self.registry.get(va)?;
                let fits = e.kind == wanted.kind
                    && match wanted.kind {
                        Kind::Top => wanted.instances <= e.capacity && e.shape == wanted.shape,
                        Kind::Bottom => e.shape == wanted.shape,
                    };
                if !fits {
                    return None;
                }
                (e.object, e.build_scratch, e.refit_scratch)
            }
            Target::Item(n) => {
                let item = &made.items[n];
                let object = item.made?;
                let fits = match wanted.kind {
                    Kind::Top => {
                        item.kind == rt::as_kind::TLAS_INDIRECT && wanted.instances <= item.count
                    }
                    Kind::Bottom => item.kind == rt::as_kind::BLAS_TRIANGLES,
                };
                if !fits {
                    return None;
                }
                if self
                    .registry
                    .get(va)
                    .is_none_or(|e| e.object != object.object)
                {
                    self.registry.bind(
                        va,
                        Bind {
                            kind: wanted.kind,
                            object: object.object,
                            resource_id: object.resource_id,
                            capacity: item.count,
                            elements: 0,
                            extent: wanted.extent,
                            build_scratch: object.build_scratch,
                            refit_scratch: object.refit_scratch,
                            shape: wanted.shape,
                            refit: wanted.flags & rt::build_flags::ALLOW_UPDATE != 0,
                            heap: made.heap,
                            heap_size: object.heap_size,
                        },
                    )?;
                }
                (object.object, object.build_scratch, object.refit_scratch)
            }
        };
        // Built in place only when no copy shares it.
        (self.registry.refs(found.0) == 1).then_some(found)
    }

    /// `VICTORY_RT_GPU_PROBE` or `VICTORY_RT_GUARD_BAD_VF6` (`guard`): the
    /// used vertices of each Float3 geometry Metal reads from the title
    /// (read now, on the CPU, [`crate::rt_xbox_decode::poison_scan`]; format
    /// 53's indices from `staged`). A NaN, infinite or huge one is logged
    /// (`poison`) and counts the build once (`rt_blas_bad_refs`); `guard`
    /// builds that geometry empty (its staging dropped), until a build that
    /// finds it clean. The probe marks what the bottom level at `dest` holds
    /// that could poison a trace ([`crate::rt_gpu_probe::mark`]): a geometry
    /// the decoder refused or the guard emptied (`emptied`), a poisoned one.
    /// Returns the used-vertex boxes and whether a poisoned geometry is kept
    /// (not built empty).
    #[allow(clippy::too_many_arguments)]
    fn scan_vf6(
        dest: u64,
        raw: &[rt::Geometry],
        geometries: &mut [GeometryDesc],
        staged: &mut Vec<(usize, crate::rt_xbox_decode::Decoded)>,
        emptied: bool,
        guard: bool,
        probe: bool,
        memory: &dyn GuestMemory,
    ) -> (Vec<(usize, crate::rt_xbox_decode::Aabb)>, bool) {
        let mut flags = if emptied { crate::rt_gpu_probe::EMPTIED } else { 0 };
        let mut bad = false;
        let mut kept = false;
        let mut boxes = Vec::new();
        for (i, (g, desc)) in raw.iter().zip(geometries.iter_mut()).enumerate() {
            let rt::Shape::Triangles(t) = &g.shape else { continue };
            if t.vertex_format != rt::dxgi::R32G32B32_FLOAT {
                continue;
            }
            let indices = staged.iter().find(|(k, _)| *k == i).and_then(|(_, d)| d.indices.as_deref());
            let Some(scan) = crate::rt_xbox_decode::poison_scan(desc, &|va, len| memory.read(va, len), indices) else { continue };
            if let Some(bounds) = scan.bounds {
                boxes.push((i, bounds));
            }
            if !scan.poisoned() {
                continue;
            }
            bad = true;
            flags |= crate::rt_gpu_probe::POISON;
            let class = format!("vf{}/s{:#x}/if{}", t.vertex_format, t.vertex_stride as u32, t.index_format);
            crate::rt_xbox_decode::note_poison(dest, &class, &scan);
            if guard {
                *desc = desc.emptied();
                staged.retain(|(k, _)| *k != i);
                crate::rt_xbox_decode::note_guarded();
                flags |= crate::rt_gpu_probe::EMPTIED;
            } else {
                kept = true;
            }
        }
        if bad {
            crate::rt_xbox_decode::note_bad_ref();
        }
        if probe {
            crate::rt_gpu_probe::mark(dest, flags);
        }
        (boxes, kept)
    }

    /// [`Self::defer`] for a build staging did not hold: `request` bytes
    /// asked with `held` already in the partition. Counted
    /// (`staging_deferred`); the first of the run warns with the size that
    /// would have held it ([`recommended_staging_mb`]).
    fn defer_staging(&mut self, request: u64, held: u64, build: &Build, writes: &mut Vec<Write>, report: &mut RunReport) {
        self.staging_deferred += 1;
        if !self.staging_warned {
            self.staging_warned = true;
            let partitions = super::metal_rt_heap::RING_FRAMES as u64;
            let partition = self.staging.partition();
            let mib_up = |bytes: u64| bytes.div_ceil(1 << 20);
            tracing::warn!(
                target: "rt",
                dest = format_args!("{:#x}", build.dest),
                request_mib = mib_up(request),
                held_mib = mib_up(held),
                partition_mib = mib_up(partition),
                partitions,
                staging_mb = mib_up(partition * partitions),
                recommended_staging_mb = recommended_staging_mb(held.saturating_add(request), partitions),
                "Metal: native ray tracing build deferred: the staging partition is too small (VICTORY_RT_STAGING_MB; the deferred build is not retried)"
            );
        }
        self.defer(build, writes, report);
    }

    /// A deferred build: the address names nothing native, its stub says
    /// slot 0 (a bottom level) or [`rt::SLOT_OUT_OF_RANGE`] (a top level:
    /// a lifted program walks the empty root, never a slot), and its
    /// postbuild answers are written as for a built one.
    fn defer(&mut self, build: &Build, writes: &mut Vec<Write>, report: &mut RunReport) {
        self.registry.remove(build.dest);
        self.tops.remove(&build.dest);
        report.deferred += 1;
        let stub = rt::Stub {
            slot: unbuilt_slot(build.kind()),
            elements: build.inputs.elements_u32(),
            ..rt::Stub::default()
        };
        let prebuild = rt::prebuild_size(build.kind(), build.inputs.elements());
        let flags = match &build.inputs {
            rt::Inputs::Geometry(g) if rt::image_len(Kind::Bottom, g.len() as u32) <= prebuild => {
                g.iter().map(|g| g.flags as u8).collect::<Vec<_>>()
            }
            _ => Vec::new(),
        };
        push_image(
            writes,
            build.dest,
            rt::structure_image(&stub, rehydrated_mark(build.rehydrate), &flags),
            (None, None),
            prebuild,
            report,
        );
        Self::postbuild(build, build.inputs.compact_room(prebuild, self.compact), writes);
    }

    /// The bridge encoded none of `failed`: their objects hold no finished
    /// build, and neither does a top level of the run that read one of
    /// them. Each address naming one of those becomes a deferred build:
    /// a stub without a slot, retired with `serial`.
    fn fail(
        &mut self,
        serial: u64,
        failed: &[Op],
        top_reads: &[(ObjectHandle, HashSet<u64>)],
        writes: &mut [Write],
        slots: &mut Vec<SlotUpdate>,
        report: &mut RunReport,
    ) {
        let mut objects: HashSet<ObjectHandle> = failed.iter().filter_map(op_dst).collect();
        report.failed_ops += failed.iter().filter(|op| op_dst(op).is_some()).count() as u32;
        let mut gone: HashSet<u64> = objects
            .iter()
            .flat_map(|&o| self.registry.addresses_of(o))
            .collect();
        for (top, read) in top_reads {
            if !objects.contains(top) && !read.is_disjoint(&gone) {
                objects.insert(*top);
                gone.extend(self.registry.addresses_of(*top));
            }
        }
        for &va in &gone {
            self.registry.remove(va);
            self.tops.remove(&va);
        }
        report.deferred += gone.len() as u32;
        // Their entries are gone: nothing of theirs is published, by this
        // run or an earlier one of the command buffer.
        self.pending_visible
            .retain(|p| p.serial != serial || !gone.contains(&p.va));
        for write in writes.iter_mut().filter(|w| gone.contains(&w.va)) {
            write.publish = None;
        }
        for write in writes
            .iter_mut()
            .filter(|w| w.object.is_some_and(|o| objects.contains(&o)))
        {
            unbuild(write);
        }
        slots.retain(|u| !objects.contains(&u.object));
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bottom(
        &mut self,
        serial: u64,
        build: &Build,
        target: &Target,
        (mut geometries, staged): (Vec<GeometryDesc>, Vec<(usize, crate::rt_xbox_decode::Decoded)>),
        (usage, shape): (u16, u64),
        (refit_from, seen): (Option<u64>, Seen),
        made: &Made,
        phases: &mut Vec<Phase>,
        (uploads, writes): (&mut Vec<(u64, Vec<u8>)>, &mut Vec<Write>),
        memory: &dyn GuestMemory,
        report: &mut RunReport,
    ) {
        // Whatever top level was here, its nodes are not this address's.
        self.tops.remove(&build.dest);
        let extent = rt::image_len(Kind::Bottom, geometries.len() as u32);
        let prebuild = rt::prebuild_size(Kind::Bottom, build.inputs.elements());
        if extent > prebuild {
            report.refused_writes += 1;
            return self.defer(build, writes, report);
        }
        let source = refit_from.and_then(|va| {
            self.registry
                .bottom(va)
                .filter(|e| e.refit && e.shape == shape)
                .map(|e| (e.object, e.note.clone()))
        });
        let (source, source_note) = source.unzip();
        let wanted = Wanted {
            kind: Kind::Bottom,
            instances: 0,
            extent,
            shape,
            flags: build.flags,
        };
        let Some((object, build_scratch, refit_scratch)) =
            self.object_for(build.dest, target, made, wanted)
        else {
            return self.defer(build, writes, report);
        };
        let need = if source.is_some() {
            refit_scratch
        } else {
            build_scratch
        };
        let phase = phases.last_mut().expect("a phase");
        let opens = phase.read.contains(&build.dest) || phase.bottom_dsts.contains(&object);
        let index = if opens { 0 } else { phase.bottom.len() };
        let Some((scratch_slot, scratch)) = self.take_scratch(index, need.max(1), serial, memory) else {
            return self.defer(build, writes, report);
        };
        // `VICTORY_RT_XBOX_DECODE`: the decoded vertices and indices from
        // this frame's staging; one that does not fit (the ring counts it,
        // `staging_overflows`) defers the build, nothing is cut short.
        let mut decoded = Vec::with_capacity(2 * staged.len());
        let request: u64 = staged.iter().map(|(_, d)| d.vertices.as_ref().map_or(0, Vec::len) as u64 + d.indices.as_ref().map_or(0, Vec::len) as u64).sum();
        let held = self.staging.used();
        for (i, d) in staged {
            let x = &mut geometries[i].xbox;
            if let Some(vertices) = d.vertices {
                let align = crate::rt_xbox_decode::vertex_align(self.buffer_align);
                let Some(at) = take_at_multiple(&mut self.staging, vertices.len() as u64, align, serial, memory) else {
                    return self.defer_staging(request, held, build, writes, report);
                };
                x.staged_vertex = Some(at);
                decoded.push((at, vertices));
            }
            if let Some(indices) = d.indices {
                let Some(at) = take(&mut self.staging, indices.len() as u64, self.buffer_align.max(4), serial, memory) else {
                    return self.defer_staging(request, held, build, writes, report);
                };
                x.staged_index = Some(at);
                decoded.push((at, indices));
            }
        }
        uploads.extend(decoded);
        if opens {
            phases.push(Phase::default());
        }
        let phase = phases.last_mut().expect("a phase");
        phase.bottom_dsts.insert(object);
        let tris: u64 = geometries.iter().map(|g| u64::from(g.triangle_count)).sum();
        let note = self.bottom_note(build, source_note, seen, tris, report);
        phase.bottom.push(match source {
            Some(src) => {
                report.refits += 1;
                Op::RefitBlas {
                    dst: object,
                    src: if src == object { 0 } else { src },
                    geometries,
                    scratch,
                    scratch_slot,
                }
            }
            None => {
                report.builds += 1;
                Op::BuildBlas {
                    dst: object,
                    usage,
                    geometries,
                    scratch,
                    scratch_slot,
                }
            }
        });
        let elements = build.inputs.elements_u32();
        let entry = self
            .registry
            .rebuilt_entry(build.dest, elements, extent)
            .expect("bound above");
        let rt::Inputs::Geometry(guest) = &build.inputs else { unreachable!("bottom build") };
        entry.geometry_flags = guest.iter().map(|g| g.flags as u8).collect();
        entry.note = note;
        entry.rehydrated = build.rehydrate;
        entry.compact_room = build.inputs.compact_room(prebuild, self.compact);
        let stub = rt::Stub {
            slot: 0,
            resource_id: entry.resource_id,
            generation: entry.generation,
            instances: 0,
            elements,
        };
        push_image(
            writes,
            build.dest,
            rt::structure_image(&stub, rehydrated_mark(entry.rehydrated), &entry.geometry_flags),
            (Some(object), Some(entry.entry_id)),
            prebuild,
            report,
        );
        Self::postbuild(build, entry.compact_room, writes);
    }

    /// Counts a bottom level given to the encoder (`tris` triangles): a
    /// refit of a source whose note is `source`, or a build. Returns its
    /// entry's [`rt::BuildNote`]: the source's, one refit longer, or a new
    /// chain from this build.
    fn bottom_note(&self, build: &Build, source: Option<rt::BuildNote>, seen: Seen, tris: u64, report: &mut RunReport) -> rt::BuildNote {
        let ops = &mut report.as_ops;
        if let Some(mut note) = source {
            ops.blas_refits += 1;
            ops.blas_refit_tris += tris;
            note.refits = note.refits.saturating_add(1);
            if self.probe {
                note.ratio = seen.ratio;
            }
            ops.refit_chain_max = ops.refit_chain_max.max(u64::from(note.refits));
            ops.refit_chain_ge64 += u64::from(note.refits >= LONG_CHAIN);
            return note;
        }
        ops.blas_builds += 1;
        ops.blas_build_tris += tris;
        if build.flags & rt::build_flags::ALLOW_UPDATE == 0 {
            ops.blas_static_builds += 1;
            ops.blas_static_build_tris += tris;
        }
        if build.is_update() {
            // A source the plan found and the run did not is gone.
            match seen.why.unwrap_or(UpdBuilt::NoSource) {
                UpdBuilt::NoSource => ops.upd_built_nosrc += 1,
                UpdBuilt::NoRefit => ops.upd_built_norefit += 1,
                UpdBuilt::Shape => ops.upd_built_shape += 1,
                UpdBuilt::Policy => ops.upd_built_policy += 1,
            }
        }
        rt::BuildNote {
            refits: 0,
            frame: self.plan_frame,
            pre3d: !self.in_3d,
            flat: self.probe && crate::rt_xbox_decode::flat(&seen.boxes),
            poison: self.probe && seen.poison,
            boxes: if self.probe {
                seen.boxes.iter().map(|&(i, b)| (i, crate::rt_xbox_decode::box_bits(b))).collect()
            } else {
                Arc::default()
            },
            ratio: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_top(
        &mut self,
        serial: u64,
        build: &Build,
        target: &Target,
        instances: Vec<InstanceDesc>,
        made: &Made,
        phases: &mut Vec<Phase>,
        uploads: &mut Vec<(u64, Vec<u8>)>,
        writes: &mut Vec<Write>,
        top_reads: &mut Vec<(ObjectHandle, HashSet<u64>)>,
        memory: &dyn GuestMemory,
        report: &mut RunReport,
    ) -> Option<SlotUpdate> {
        let n = instances.len() as u32;
        let extent = rt::image_len(Kind::Top, n);
        let usage = self.top_usage(build);
        let wanted = Wanted {
            kind: Kind::Top,
            instances: n,
            extent,
            shape: u64::from(usage),
            flags: build.flags,
        };
        let Some((object, build_scratch, refit_scratch)) = self.object_for(build.dest, target, made, wanted)
        else {
            self.defer(build, writes, report);
            return None;
        };
        let mut metal = Vec::with_capacity(instances.len() * rt::METAL_INSTANCE_BYTES);
        let mut nodes = Vec::with_capacity(instances.len() * rt::INSTANCE_STRIDE);
        let mut read = HashSet::new();
        // The bottom levels' generations, for a refit's key (`Strict`).
        let mut generations = Vec::with_capacity(if self.fast_as == FastAs::Strict { instances.len() } else { 0 });
        for desc in &instances {
            let desc = &rt::masked_if_not_finite(desc);
            let bottom = self.registry.bottom(desc.blas);
            report.missing_bottom += u32::from(bottom.is_none());
            if self.fast_as == FastAs::Strict {
                generations.push(bottom.map_or(0, |e| e.generation));
            }
            metal.extend_from_slice(&rt::metal_instance(desc, bottom.map(|e| e.resource_id)));
            // An instance without a bottom level of ours points at this
            // structure's own empty root.
            let base = if bottom.is_some() {
                desc.blas
            } else {
                build.dest
            };
            nodes.extend_from_slice(&rt::instance_node(desc, base));
            if bottom.is_some() {
                read.insert(desc.blas);
            }
        }
        // A refit in place of the object's last build: the same instances
        // but for their transforms, not too many refits in a row.
        let key = refit_key(&metal, &generations);
        let refits = self.tops.get(&build.dest).filter(|prior| {
            self.fast_as != FastAs::Off
                && n != 0
                && usage & rt::usage::REFIT != 0
                && prior.object == object
                && prior.refit_key == key
                && prior.refits < self.top_refits_before_build()
        }).map(|prior| prior.refits + 1);
        let refit = refits.is_some();
        let need = match (refit, self.standin_scratch) {
            (true, false) => refit_scratch,
            (true, true) => refit_scratch.max(build_scratch),
            (false, _) => build_scratch,
        };
        let phase = phases.last_mut().expect("a phase");
        let opens = phase.top_dsts.contains(&object);
        let index = if opens { 0 } else { phase.top.len() };
        let (request, held) = (metal.len().max(rt::METAL_INSTANCE_BYTES) as u64 + 4, self.staging.used());
        let staged = (
            take(&mut self.staging, metal.len().max(rt::METAL_INSTANCE_BYTES) as u64, self.buffer_align.max(64), serial, memory),
            take(&mut self.staging, 4, self.buffer_align.max(4), serial, memory),
            self.take_scratch(index, need.max(1), serial, memory),
        );
        let (Some(at), Some(count_at), Some((scratch_slot, scratch))) = staged else {
            if staged.0.is_none() || staged.1.is_none() {
                self.defer_staging(request, held, build, writes, report);
            } else {
                self.defer(build, writes, report);
            }
            return None;
        };
        uploads.push((at, metal));
        uploads.push((count_at, n.to_le_bytes().to_vec()));

        if opens {
            phases.push(Phase::default());
        }
        let phase = phases.last_mut().expect("a phase");
        phase.top_dsts.insert(object);
        phase.read.extend(read.iter().copied());
        top_reads.push((object, read));
        phase.top.push(Op::BuildTlas {
            dst: object,
            usage,
            instances: at,
            count: n,
            count_at,
            scratch,
            scratch_slot,
            refit,
        });
        if refit {
            report.refits += 1;
            report.as_ops.tlas_refits += 1;
            report.as_ops.tlas_refit_inst += u64::from(n);
        } else {
            report.builds += 1;
            report.as_ops.tlas_builds += 1;
        }

        let entry = self
            .registry
            .rebuilt_entry(build.dest, n, extent)
            .expect("bound above");
        entry.rehydrated = build.rehydrate;
        let prebuild = rt::prebuild_size(Kind::Top, build.inputs.elements());
        entry.compact_room = build.inputs.compact_room(prebuild, self.compact);
        let slot = entry.slot;
        let stub = rt::Stub {
            slot: entry.stub_slot(),
            resource_id: entry.resource_id,
            generation: entry.generation,
            instances: n,
            elements: n,
        };
        let image = rt::structure_image(&stub, rehydrated_mark(entry.rehydrated), &nodes);
        push_image(writes, build.dest, image, (Some(object), Some(entry.entry_id)), prebuild, report);
        let contributions: Vec<u32> = instances.iter().map(|d| d.contribution).collect();
        self.tops.insert(
            build.dest,
            Arc::new(TopImage {
                nodes,
                contributions: contributions.clone(),
                object,
                refit_key: key,
                refits: refits.unwrap_or(0),
            }),
        );
        Self::postbuild(build, entry.compact_room, writes);
        (slot != 0).then_some(SlotUpdate {
            slot,
            resource_id: stub.resource_id,
            contributions,
            object,
        })
    }

    /// A compacting copy names the source's object; others do nothing (as
    /// in the builder). No GPU work either way. The destination's buffer is
    /// as big as the compacted size we answered for the source: no more of
    /// the image is written (nor counted as the copy's extent).
    fn run_copy(
        &mut self,
        copy: &rt::Copy,
        memory: &dyn GuestMemory,
        bridge: &dyn RtBridge,
        writes: &mut Vec<Write>,
        lanes: &mut Option<Settled>,
        report: &mut RunReport,
    ) -> Option<SlotUpdate> {
        if copy.mode != rt::copy_mode::COMPACT {
            return None;
        }
        // The window was acquired when the list was recorded; the source is
        // the one bound now, in submit order. Never publish a live BLAS
        // alias if its geometry flags cannot be written with its header.
        let room = self.registry.get(copy.src).and_then(|e| {
            if e.kind == Kind::Bottom && !bridge.can_write_image(copy.dst, e.extent) {
                report.refused_writes += 1;
                None
            } else {
                Some(e.compact_room)
            }
        });
        let copied = room.is_some_and(|room| self.registry.copy(copy.dst, copy.src, room));
        let Some(room) = room.filter(|_| copied) else {
            // A source with nothing native (deferred, or never ours): the
            // copy names nothing either, and its stub has no slot, of the
            // source's kind, so a traversal of it reads the empty root.
            // Never over the source.
            if copy.dst != copy.src {
                // The read first, then the recheck ([`Self::recheck`]); after
                // a wait that gave up nothing read counts: no stub of ours.
                let kind = loop {
                    let kind = stub_kind(copy.src, writes, memory);
                    match Self::recheck(memory, lanes, report) {
                        Recheck::Stands => break kind,
                        Recheck::ReadAgain => {}
                        Recheck::GaveUp => break Kind::Bottom,
                    }
                };
                self.registry.remove(copy.dst);
                self.tops.remove(&copy.dst);
                report.stub_copies += 1;
                writes.push(Write {
                    va: copy.dst,
                    bytes: rt::structure_image(&rt::Stub { slot: unbuilt_slot(kind), ..rt::Stub::default() }, rt::MARK_COMPACTED, &[]),
                    object: None,
                    publish: None,
                });
            }
            return None;
        };
        report.copies += 1;
        // The probe's mark follows the object to the copy's address.
        if copy.dst != copy.src && crate::rt_gpu_probe::on() {
            crate::rt_gpu_probe::mark(copy.dst, crate::rt_gpu_probe::suspect(copy.src));
        }
        let entry = self.registry.get(copy.dst).cloned()?;
        let top = if entry.kind == Kind::Top {
            self.tops.get(&copy.src).cloned()
        } else {
            None
        };
        let room_nodes = (room - rt::INSTANCE_BASE as u64) / rt::INSTANCE_STRIDE as u64;
        let nodes = top.as_ref().map_or(&[][..], |t| &t.nodes[..]);
        let written = (nodes.len() / rt::INSTANCE_STRIDE).min(room_nodes as usize);
        if written * rt::INSTANCE_STRIDE < nodes.len() {
            report.truncated_copies += 1;
        }
        let stub = rt::Stub {
            slot: entry.stub_slot(),
            resource_id: entry.resource_id,
            generation: entry.generation,
            instances: if top.is_some() { written as u32 } else { 0 },
            elements: entry.elements,
        };
        let payload = if entry.kind == Kind::Bottom {
            &entry.geometry_flags[..]
        } else {
            &nodes[..written * rt::INSTANCE_STRIDE]
        };
        let image = rt::structure_image(&stub, rt::MARK_COMPACTED | rehydrated_mark(entry.rehydrated), payload);
        debug_assert!(image.len() as u64 <= room);
        if copy.dst != copy.src {
            match &top {
                Some(top) => self.tops.insert(copy.dst, top.clone()),
                None => self.tops.remove(&copy.dst),
            };
        }
        writes.push(Write {
            va: copy.dst,
            bytes: image,
            object: Some(entry.object),
            publish: Some(entry.entry_id),
        });
        (entry.slot != 0).then(|| SlotUpdate {
            slot: entry.slot,
            resource_id: entry.resource_id,
            contributions: top.map(|t| t.contributions.clone()).unwrap_or_default(),
            object: entry.object,
        })
    }

    fn postbuild(build: &Build, compact_room: u64, writes: &mut Vec<Write>) {
        for post in &build.postbuild {
            if let Some(bytes) = rt::postbuild_with_size(
                post.info,
                build.kind(),
                build.inputs.elements(),
                compact_room,
            ) {
                writes.push(Write {
                    va: post.dest,
                    bytes,
                    object: None,
                    publish: None,
                });
            }
        }
    }
}

fn rehydrated_mark(rehydrated: bool) -> u32 {
    if rehydrated { rt::MARK_REHYDRATED } else { 0 }
}

/// The prepare item of a new bottom level built with `usage`.
fn bottom_item(usage: u16, geometries: &[GeometryDesc]) -> Prepare {
    Prepare {
        kind: rt::as_kind::BLAS_TRIANGLES,
        usage,
        count: geometries.len() as u32,
        geometries: geometries.to_vec(),
        made: None,
    }
}

/// Queues `image` for `build.dest` if it stays inside the title's
/// allocation (`[dest, dest + prebuild)`).
/// `(object, publish)`: [`Write::object`] and [`Write::publish`]. A refused
/// image publishes nothing.
fn push_image(
    writes: &mut Vec<Write>,
    va: u64,
    image: Vec<u8>,
    (object, publish): (Option<ObjectHandle>, Option<u64>),
    prebuild: u64,
    report: &mut RunReport,
) {
    if image.len() as u64 <= prebuild {
        writes.push(Write {
            va,
            bytes: image,
            object,
            publish,
        });
    } else {
        report.refused_writes += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::super::metal_rt_heap::{HeapBackend, RING_FRAMES};
    use super::*;
    use crate::rt::{
        Geometry, Inputs, Postbuild, Prepared, Shape, Triangles, build_flags, dxgi, postbuild_info,
    };

    #[derive(Default)]
    struct Bridge {
        /// The `pad` every encode comes back with (a #5981 ticket).
        pad: u32,
        pads: Vec<u32>,
        next: u64,
        /// Items a prepare makes before the heap "fills"; `None`: all.
        room: Option<usize>,
        /// Operations an encode takes before it gives up; `None`: all.
        encodes_at_most: Option<u32>,
        image_room: Option<(u64, u64)>,
        /// The `as_kind` each object was made as.
        kinds: HashMap<ObjectHandle, u16>,
        prepares: Vec<usize>,
        encodes: Vec<Vec<Op>>,
        uploads: Vec<(u64, Vec<u8>)>,
        writes: Vec<(u64, Vec<u8>)>,
        /// The id of each of `writes`.
        write_ids: Vec<u64>,
        slots: Vec<(u8, u64, Vec<u32>)>,
    }

    impl RtBridge for Bridge {
        fn prepare(&mut self, _heap: u64, items: &mut [Prepare]) -> usize {
            self.prepares.push(items.len());
            let made = self.room.map_or(items.len(), |r| r.min(items.len()));
            for item in &mut items[..made] {
                self.next += 1;
                self.kinds.insert(self.next, item.kind);
                item.made = Some(Prepared {
                    object: self.next,
                    resource_id: 0xa000 + self.next,
                    size: 4096,
                    build_scratch: 2048,
                    refit_scratch: 512,
                    heap_size: 8192,
                });
            }
            made
        }
        fn take_pad(&mut self) -> u32 {
            self.pads.pop().unwrap_or(0)
        }
        fn encode(&mut self, ops: &[Op], uploads: &[(u64, Vec<u8>)], _label: &str) -> u32 {
            self.pads.push(self.pad);
            self.encodes.push(ops.to_vec());
            self.uploads.extend_from_slice(uploads);
            let all = ops.len() as u32;
            self.encodes_at_most.map_or(all, |n| n.min(all))
        }
        fn write(&mut self, id: u64, va: u64, bytes: &[u8]) {
            self.writes.push((va, bytes.to_vec()));
            self.write_ids.push(id);
        }
        fn can_write_image(&self, va: u64, bytes: u64) -> bool {
            self.image_room.is_none_or(|(limited, room)| va != limited || bytes <= room)
        }
        fn set_slot(&mut self, slot: u8, resource_id: u64, contributions: &[u32]) {
            self.slots.push((slot, resource_id, contributions.to_vec()));
        }
    }

    struct Worker;
    impl HeapBackend for Worker {
        fn new_heap(&mut self, _bytes: u64) -> Option<u64> {
            Some(0x4ea9)
        }
        fn add_to_residency(&mut self, _heap: u64) {}
        fn commit_residency(&mut self) {}
    }

    #[derive(Default)]
    struct Memory(std::collections::BTreeMap<u64, Vec<u8>>);
    impl GuestMemory for Memory {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            let (&base, bytes) = self.0.range(..=va).next_back()?;
            let at = (va - base) as usize;
            bytes.get(at..at + len).map(<[u8]>::to_vec)
        }
    }

    fn ready() -> RtState {
        let mut pool = HeapPool::new(256 << 20, 1 << 30);
        pool.grow(&mut Worker);
        // The decoder as its tests say, not as the environment does.
        let mut state = RtState::new(pool, 3 << 20, 3 << 20, Compact::Min, 4).with_xbox_decode(false).with_guard_bad_vf6(false).with_probe(false);
        state.begin_frame();
        state
    }

    /// The line's peaks: scratch is the fullest partition of any scratch
    /// buffer (1 or N of them), staging and heap used their own; each take
    /// starts the next count from what is held now.
    #[test]
    fn peaks_cover_every_scratch_slot_and_reset_only_when_taken() {
        for slots in [1usize, 3] {
            let mut pool = HeapPool::new(256 << 20, 1 << 30);
            pool.grow(&mut Worker);
            let mut state = RtState::new(pool, 3 << 20, 3 << 20, Compact::Min, 4).with_scratch_slots(slots);
            state.begin_frame();
            let heap = state.pool.current().unwrap();
            state.pool.placed(heap, 5 << 20, 1, 1);
            for (i, ring) in state.scratch.iter_mut().enumerate() {
                assert!(ring.alloc((i as u64 + 1) * 4096, 1, 1).is_some());
            }
            assert!(state.staging.alloc(70_000, 1, 1).is_some());
            assert_eq!(state.take_peaks(), (slots as u64 * 4096, 70_000, 5 << 20), "{slots} slots");
            state.pool.released(heap, 4 << 20);
            state.begin_frame();
            // What was held at the last take counts again; the new frame's empty partitions and the
            // released heap bytes only after it.
            assert_eq!(state.take_peaks(), (slots as u64 * 4096, 70_000, 5 << 20), "{slots} slots");
            assert_eq!(state.take_peaks(), (0, 0, 1 << 20), "{slots} slots");
        }
    }

    #[test]
    fn peaks_lines_come_every_interval_after_the_first_run() {
        let mut last = None;
        assert!(!peaks_due(&mut last, 500), "the first run starts the clock");
        assert!(!peaks_due(&mut last, 500 + PEAKS_EVERY_MS - 1));
        assert!(peaks_due(&mut last, 500 + PEAKS_EVERY_MS));
        assert!(!peaks_due(&mut last, 500 + PEAKS_EVERY_MS + 1), "the clock restarts at a line");
        assert!(peaks_due(&mut last, 500 + 3 * PEAKS_EVERY_MS), "a long gap: one line");
    }

    fn bottom(dest: u64, flags: u32) -> Command {
        Command::Build(Build {
            dest,
            source: 0,
            scratch: 0,
            flags,
            inputs: Inputs::Geometry(vec![
                Geometry {
                    flags: 1,
                    shape: Shape::Triangles(Triangles {
                        index_format: dxgi::R16_UINT,
                        vertex_format: dxgi::R32G32B32_FLOAT,
                        index_count: 6,
                        vertex_count: 4,
                        index_va: dest + 0x10_0000,
                        vertex_va: dest + 0x20_0000,
                        vertex_stride: 12,
                        ..Triangles::default()
                    }),
                },
                // An empty one keeps the next geometry's id.
                Geometry {
                    flags: 0,
                    shape: Shape::Aabbs {
                        count: 0,
                        va: 0,
                        stride: 0,
                    },
                },
            ]),
            postbuild: vec![Postbuild {
                dest: dest + 0x8000,
                info: postbuild_info::COMPACTED_SIZE,
            }],
            rehydrate: false,
        })
    }

    fn top(dest: u64, instances: u64, count: u32) -> Command {
        Command::Build(Build {
            dest,
            source: 0,
            scratch: 0,
            flags: build_flags::PREFER_FAST_TRACE,
            inputs: Inputs::Instances {
                va: instances,
                pointers: false,
                count,
            },
            postbuild: Vec::new(),
            rehydrate: false,
        })
    }

    fn instance_table(blas: &[u64]) -> Vec<u8> {
        blas.iter()
            .enumerate()
            .flat_map(|(i, &b)| {
                InstanceDesc {
                    transform: [
                        [1.0, 0.0, 0.0, i as f32],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    instance_id: 100 + i as u32,
                    mask: 0xff,
                    contribution: 7 * i as u32,
                    flags: 0,
                    blas: b,
                }
                .to_bytes()
            })
            .collect()
    }

    const A: u64 = 0x1_0000_0000;
    const B: u64 = 0x1_0001_0000;
    const C: u64 = 0x1_0002_0000;
    const T: u64 = 0x2_0000_0000;
    const TABLE: u64 = 0x3_0000_0000;

    /// The ids the bridge was given for the writes at `va`, in order.
    fn write_ids(bridge: &Bridge, va: u64) -> Vec<u64> {
        bridge.writes.iter().zip(&bridge.write_ids).filter(|((w, _), _)| *w == va).map(|(_, &id)| id).collect()
    }

    /// TLC traces `MutWave122Bug` and `MutZombieLeak`
    /// (formal/rt-missing-bottom-fix; sx_w12_player2: unwindowed_writes=1):
    /// the bridge drops a bottom level's stub for good (staging full, or no
    /// window even after `rebind_missed`). It never turns visible, so its
    /// missing canary is never read as reused memory, and while it is on
    /// its way no sweep touches it. But nothing in title memory names it
    /// either, so it cannot stay registered for ever: the next sweep drops
    /// it as a deferred build (Astra P1-2), wherever the title's memory went.
    #[test]
    fn tlc_lost_stub_never_turns_visible_and_the_next_sweep_reclaims_it() {
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        // Title memory at A without our stub (the write never landed).
        memory.0.insert(A, vec![0; rt::INSTANCE_BASE]);
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0)], &mut bridge, &memory);
        // On its way: no sweep touches it, canary or not.
        assert_eq!(state.sweep(1, &memory), 0);
        assert!(state.registry.get(A).is_some());
        state.unpublished(&write_ids(&bridge, A));
        assert!(state.registry.get(A).unwrap().stub_lost);
        // The rest of the frame still resolves it.
        assert_eq!(state.run(1, &[top(T, TABLE, 1)], &mut bridge, &memory).missing_bottom, 0);
        // The top level's stub did land.
        let (_, image) = bridge.writes.iter().find(|(va, _)| *va == T).unwrap();
        memory.0.insert(T, image.clone());
        state.completed(1);
        let entry = state.registry.get(A).unwrap();
        assert!(!entry.stub_visible && entry.stub_lost);
        assert_eq!(state.sweep(2, &memory), 1);
        assert!(state.registry.get(A).is_none());
        assert_eq!((state.registry.lost_drops, state.registry.canary_drops), (1, 0));
        // Its object retires with the sweep's serial.
        assert_eq!(state.completed(2).len(), 1);
    }

    /// TLC trace `MutWave122Bug` (sx_w12_player1: record_dest_misses,
    /// refused_writes=1, stub_copies=1, missing_bottom=16): the compacting
    /// copy's destination had no window when the list was recorded, so the
    /// copy is refused and the destination unbound; the title's instances
    /// name the destination. Bound again at submission
    /// ([`super::super::metal_rt_bridge::rebind_missed`]), the copy names
    /// the source's object and no instance is missing.
    #[test]
    fn tlc_copy_into_a_window_bound_at_submission_keeps_its_bottom() {
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[B]));
        for rebound in [false, true] {
            let mut state = ready();
            let mut bridge = Bridge::default();
            state.run(1, &[bottom(A, 0)], &mut bridge, &memory);
            // No window for B: nothing can be written there.
            bridge.image_room = (!rebound).then_some((B, 0));
            let copy = state.run(2, &[compact(B, A)], &mut bridge, &memory);
            assert_eq!((copy.refused_writes, copy.stub_copies, copy.copies), if rebound { (0, 0, 1) } else { (1, 1, 0) });
            let report = state.run(2, &[top(T, TABLE, 1)], &mut bridge, &memory);
            assert_eq!(report.missing_bottom, u32::from(!rebound), "rebound={rebound}");
        }
    }

    /// Title memory with the queue lanes on (`VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1`):
    /// the writes of committed producers still running, on the compute lane
    /// or on the direct lane (a buffer an encoder split committed ahead of
    /// the RT op), land at `settle_lanes`, which waits for every committed
    /// buffer. `lost` (the device is gone, a shutdown or a stalled GPU):
    /// every bounded wait gives up. `reads` notes the addresses read.
    #[derive(Default)]
    struct Lanes {
        memory: std::cell::RefCell<Memory>,
        overlap: bool,
        compute: std::cell::RefCell<Vec<(u64, Vec<u8>)>>,
        direct: std::cell::RefCell<Vec<(u64, Vec<u8>)>>,
        settles: std::cell::Cell<u32>,
        asked: std::cell::RefCell<Vec<u64>>,
        reads: std::cell::RefCell<Vec<u64>>,
        lost: std::cell::Cell<bool>,
        /// `VICTORY_METAL_RT_ORDERED_SETTLE=shadow`: the parity sample is asked.
        preread: bool,
        /// `shadow0`: it is asked before anything lands.
        preread_first: bool,
        parity: std::cell::RefCell<Vec<bool>>,
    }

    impl Lanes {
        fn on() -> Self {
            Self { overlap: true, ..Self::default() }
        }

        fn lost() -> Self {
            Self { lost: std::cell::Cell::new(true), ..Self::on() }
        }

        fn land(&self, writes: &std::cell::RefCell<Vec<(u64, Vec<u8>)>>) {
            for (va, bytes) in writes.borrow_mut().drain(..) {
                self.memory.borrow_mut().0.insert(va, bytes);
            }
        }
    }

    impl GuestMemory for Lanes {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            self.reads.borrow_mut().push(va);
            self.memory.borrow().read(va, len)
        }
        fn overlap(&self) -> bool {
            self.overlap
        }
        fn settle_lanes(&self, at_ordered: &mut dyn FnMut()) -> SettleOutcome {
            self.settles.set(self.settles.get() + 1);
            if self.compute.borrow().is_empty() && self.direct.borrow().is_empty() {
                return SettleOutcome::Idle;
            }
            if self.lost.get() {
                return SettleOutcome::TimedOut;
            }
            if self.preread_first {
                at_ordered();
                self.land(&self.direct);
                self.land(&self.compute);
            } else if self.preread {
                // Shadow's two stages: the direct lane (what the RT op is
                // ordered after) lands, the sample is read, then the compute
                // flights it is not ordered after land.
                self.land(&self.direct);
                at_ordered();
                self.land(&self.compute);
            } else {
                self.land(&self.compute);
                self.land(&self.direct);
            }
            SettleOutcome::Settled
        }
        fn settled(&self, serial: u64) -> bool {
            assert_ne!(serial, UNSEALED, "never a wait for the buffer being encoded");
            self.asked.borrow_mut().push(serial);
            !self.lost.get()
        }
        fn ordered_parity(&self, same: bool) {
            self.parity.borrow_mut().push(same);
        }
    }

    /// W12-206 (`VICTORY_METAL_RT_ORDERED_SETTLE=shadow`): the parity sample
    /// reads the table before the settle and again after it, bit for bit,
    /// directly or through a pointer array: a producer still writing it then
    /// is a mismatch, a settle with nothing landing is parity, a settle that
    /// gave up samples nothing, and the read the TLAS uses is the settled one.
    #[test]
    fn tlc_ordered_shadow_parity_sees_a_producer_land_between_its_reads() {
        for pointers in [false, true] {
            for (torn, lost) in [(true, false), (false, false), (true, true)] {
                let lanes = Lanes { preread: true, ..if lost { Lanes::lost() } else { Lanes::on() } };
                let landed = instance_table(&[A]);
                let early = if torn { instance_table(&[A & 0xffff_ffff]) } else { landed.clone() };
                // Pointers: the table at TABLE names one descriptor at `at`.
                let pointed = TABLE + 0x1000;
                let (at, command) = if pointers {
                    lanes.memory.borrow_mut().0.insert(TABLE, pointed.to_le_bytes().to_vec());
                    let mut command = top(T, TABLE, 1);
                    let Command::Build(build) = &mut command else { unreachable!() };
                    build.inputs = Inputs::Instances { va: TABLE, pointers: true, count: 1 };
                    (pointed, command)
                } else {
                    (TABLE, top(T, TABLE, 1))
                };
                lanes.memory.borrow_mut().0.insert(at, early);
                lanes.compute.borrow_mut().push((at, landed));
                let (_, _, report) = after_bottoms(&lanes, false, &[command]);
                let case = format!("pointers={pointers} torn={torn} lost={lost}");
                assert_eq!(*lanes.parity.borrow(), if lost { vec![] } else { vec![!torn] }, "{case}");
                assert_eq!(report.missing_bottom, 0, "{case}: the TLAS reads after the settle");
                assert_eq!(report.unsettled, u32::from(lost), "{case}");
            }
        }
    }

    /// W12-206 shadow, narrowed: a direct-lane producer the RT op is ordered
    /// after lands before the sample (stage 1), so it is no mismatch; a
    /// compute flight it is not ordered after that lands later (stage 2) is.
    #[test]
    fn ordered_shadow_samples_after_the_ordered_stage() {
        for torn in [false, true] {
            let lanes = Lanes { preread: true, ..Lanes::on() };
            let landed = instance_table(&[A]);
            lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[B]));
            lanes.direct.borrow_mut().push((TABLE, landed.clone()));
            if torn {
                lanes.compute.borrow_mut().push((TABLE, instance_table(&[A & 0xffff_ffff])));
            }
            let (_, _, report) = after_bottoms(&lanes, false, &[top(T, TABLE, 1)]);
            assert_eq!(*lanes.parity.borrow(), vec![!torn], "torn={torn}");
            assert_eq!(report.unsettled, 0, "torn={torn}");
        }
    }

    /// W12-215 shadow0: the sample is read before anything lands, so the
    /// direct-lane producer shadow lets land first (the case above) is a
    /// mismatch too: shadow0 checks what `skip` would read, and the TLAS
    /// still takes the settled table.
    #[test]
    fn shadow0_samples_before_the_direct_lane_lands() {
        for direct in [false, true] {
            let lanes = Lanes { preread: true, preread_first: true, ..Lanes::on() };
            lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[B]));
            let landed = instance_table(&[A]);
            if direct {
                lanes.direct.borrow_mut().push((TABLE, landed));
            } else {
                // Only another buffer is in flight: the table does not change.
                lanes.compute.borrow_mut().push((TABLE + 0x1000, landed));
            }
            let (state, bridge, report) = after_bottoms(&lanes, false, &[top(T, TABLE, 1)]);
            assert_eq!(*lanes.parity.borrow(), vec![!direct], "direct={direct}");
            let want = state.registry.get(if direct { A } else { B }).unwrap().resource_id;
            assert_eq!(uploaded_resource_ids(&bridge), vec![want], "direct={direct}: the settled table");
            assert_eq!((report.settles, report.unsettled), (1, 0), "direct={direct}");
        }
    }

    /// W12-215 shadow and shadow0: the parity sample covers every TLAS of
    /// the run, not only the first. Two top levels; only the second one's
    /// table changes during the wait: a mismatch. Neither changes: parity.
    #[test]
    fn shadow_parity_covers_every_tlas_of_the_run() {
        const T2: u64 = T + 0x1_0000;
        const TABLE2: u64 = TABLE + 0x1_0000;
        for preread_first in [false, true] {
            for mutates in [false, true] {
                let lanes = Lanes { preread: true, preread_first, ..Lanes::on() };
                lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
                lanes.memory.borrow_mut().0.insert(TABLE2, instance_table(&[B]));
                let (va, landed) = if mutates {
                    (TABLE2, instance_table(&[A]))
                } else {
                    // Only another buffer is in flight: no table changes.
                    (TABLE2 + 0x1000, instance_table(&[A]))
                };
                lanes.compute.borrow_mut().push((va, landed));
                let (state, bridge, report) =
                    after_bottoms(&lanes, false, &[top(T, TABLE, 1), top(T2, TABLE2, 1)]);
                let case = format!("preread_first={preread_first} mutates={mutates}");
                assert_eq!(*lanes.parity.borrow(), vec![!mutates], "{case}");
                let id = |va| state.registry.get(va).unwrap().resource_id;
                let second = if mutates { A } else { B };
                assert_eq!(uploaded_resource_ids(&bridge), vec![id(A), id(second)], "{case}: the settled tables");
                assert_eq!((report.settles, report.unsettled), (1, 0), "{case}: one wait for the run");
            }
        }
    }

    /// Runs `commands` after the bottom levels A (and B), in an earlier run
    /// or the same one.
    fn after_bottoms(lanes: &Lanes, same_run: bool, commands: &[Command]) -> (RtState, Bridge, RunReport) {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let bottoms = [bottom(A, 0), bottom(B, 0)];
        let report = if same_run {
            state.run(1, &[&bottoms[..], commands].concat(), &mut bridge, lanes)
        } else {
            state.run(1, &bottoms, &mut bridge, lanes);
            state.run(2, commands, &mut bridge, lanes)
        };
        (state, bridge, report)
    }

    /// The Metal instance records uploaded.
    fn uploaded_records(bridge: &Bridge) -> Vec<Vec<u8>> {
        bridge
            .uploads
            .iter()
            .filter(|(_, bytes)| !bytes.is_empty() && bytes.len() % rt::METAL_INSTANCE_BYTES == 0)
            .flat_map(|(_, bytes)| bytes.chunks_exact(rt::METAL_INSTANCE_BYTES).map(<[u8]>::to_vec))
            .collect()
    }

    /// The bottom levels' resource ids in the Metal instance records uploaded.
    fn uploaded_resource_ids(bridge: &Bridge) -> Vec<u64> {
        uploaded_records(bridge).iter().map(|r| u64::from_le_bytes(r[64..72].try_into().unwrap())).collect()
    }

    /// W12-169 (TLC `MutNoSettle`): a compute-lane producer of the instance
    /// table was committed and is still writing it when the direct lane's
    /// top-level build reads it on the CPU: half of a BLAS address. With the
    /// lanes on, the run waits for the committed work before it reads,
    /// whether the BLAS was built in an earlier run or the same one; off, as
    /// before (no wait asked, the torn instance misses).
    #[test]
    fn tlc_overlap_settles_a_torn_instance_table_before_resolving() {
        for same_run in [false, true] {
            for overlap in [false, true] {
                let lanes = Lanes { overlap, ..Lanes::default() };
                lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A & 0xffff_ffff]));
                lanes.compute.borrow_mut().push((TABLE, instance_table(&[A])));
                let (state, bridge, report) = after_bottoms(&lanes, same_run, &[top(T, TABLE, 1)]);
                let case = format!("same_run={same_run} overlap={overlap}");
                assert_eq!(report.missing_bottom, u32::from(!overlap), "{case}");
                assert_eq!((report.settles, report.unsettled), (u32::from(overlap), 0), "{case}");
                assert_eq!(lanes.settles.get(), u32::from(overlap), "{case}: off never asks");
                let resource_ids = uploaded_resource_ids(&bridge);
                assert_eq!(resource_ids.contains(&state.registry.get(A).unwrap().resource_id), overlap, "{case}");
            }
        }
    }

    /// W12-169b P1 #3: the torn word is a transform or the mask, the BLAS
    /// address valid: nothing misses, so only the wait before the read keeps
    /// the build from taking the half-written instance.
    #[test]
    fn tlc_overlap_settles_a_torn_mask_with_a_valid_bottom_level() {
        for overlap in [false, true] {
            let lanes = Lanes { overlap, ..Lanes::default() };
            lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
            let mut written = instance_table(&[A]);
            written[51] = 0x0f;
            lanes.compute.borrow_mut().push((TABLE, written));
            let (_, bridge, report) = after_bottoms(&lanes, false, &[top(T, TABLE, 1)]);
            assert_eq!(report.missing_bottom, 0);
            let mask = u32::from_le_bytes(uploaded_records(&bridge)[0][52..56].try_into().unwrap());
            assert_eq!(mask, if overlap { 0x0f } else { 0xff }, "overlap={overlap}");
        }
    }

    /// W12-169c P1 #2 (TLC `MutSettleComputeOnly`): an encoder-budget split
    /// committed a direct-lane producer ahead of the RT op, newer than any
    /// compute flight, and it is still writing the table: a mask over a
    /// valid BLAS (no miss to notice), and a BLAS address still zero that it
    /// is about to fill (an inactive instance, no miss either). With the
    /// lanes on, the read waits for it too.
    #[test]
    fn tlc_overlap_settles_a_direct_producer_an_encoder_split_committed() {
        for overlap in [false, true] {
            let lanes = Lanes { overlap, ..Lanes::default() };
            lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A, 0]));
            let mut written = instance_table(&[A, B]);
            written[51] = 0x0f;
            lanes.direct.borrow_mut().push((TABLE, written));
            let (state, bridge, report) = after_bottoms(&lanes, false, &[top(T, TABLE, 2)]);
            let case = format!("overlap={overlap}");
            assert_eq!((report.settles, report.missing_bottom), (u32::from(overlap), u32::from(!overlap)), "{case}");
            let mask = u32::from_le_bytes(uploaded_records(&bridge)[0][52..56].try_into().unwrap());
            assert_eq!(mask, if overlap { 0x0f } else { 0xff }, "{case}");
            let b = state.registry.get(B).unwrap().resource_id;
            assert_eq!(uploaded_resource_ids(&bridge).contains(&b), overlap, "{case}");
        }
    }

    /// W12-169b P1 #3: a pointer-array input whose second pointer names a
    /// descriptor a committed producer has not written yet: unreadable (an
    /// empty top level) unless the read waits for it.
    #[test]
    fn tlc_overlap_settles_an_unreadable_pointer_array() {
        const D0: u64 = 0x4_0000_0000;
        const D1: u64 = 0x5_0000_0000;
        for overlap in [false, true] {
            let lanes = Lanes { overlap, ..Lanes::default() };
            let pointers: Vec<u8> = [D0, D1].iter().flat_map(|p| p.to_le_bytes()).collect();
            lanes.memory.borrow_mut().0.insert(TABLE, pointers);
            lanes.memory.borrow_mut().0.insert(D0, instance_table(&[A]));
            lanes.direct.borrow_mut().push((D1, instance_table(&[B])));
            let mut command = top(T, TABLE, 2);
            if let Command::Build(build) = &mut command {
                build.inputs = Inputs::Instances { va: TABLE, pointers: true, count: 2 };
            }
            let (_, bridge, report) = after_bottoms(&lanes, false, &[command]);
            let case = format!("overlap={overlap}");
            assert_eq!(report.unreadable_instances, u32::from(!overlap), "{case}");
            assert_eq!(uploaded_records(&bridge).len(), if overlap { 2 } else { 0 }, "{case}: an empty top level off");
        }
    }

    /// Overlap is kept: with nothing in flight the run asks once and waits
    /// for nothing; a settled run's later top levels ask no more; a BLAS
    /// that is genuinely not ours, or a zero (inactive) instance, once
    /// every committed producer settled, is read once and counted missing,
    /// never read again.
    #[test]
    fn overlap_waits_only_while_committed_work_is_in_flight() {
        let lanes = Lanes::on();
        lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A, C, 0]));
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0)], &mut bridge, &lanes);
        let report = state.run(2, &[top(T, TABLE, 3), top(T + 0x10_0000, TABLE, 3)], &mut bridge, &lanes);
        assert_eq!((report.settles, report.missing_bottom, report.unsettled), (0, 4, 0), "nothing in flight");
        assert_eq!(lanes.settles.get(), 1, "asked once per run");
        lanes.compute.borrow_mut().push((TABLE + 0x100_0000, vec![0]));
        lanes.reads.borrow_mut().clear();
        let report = state.run(3, &[top(T + 0x20_0000, TABLE, 3), top(T + 0x30_0000, TABLE, 3)], &mut bridge, &lanes);
        assert_eq!((report.settles, report.missing_bottom), (1, 4), "settled once, the misses are real");
        assert_eq!(lanes.settles.get(), 2);
        assert_eq!(lanes.reads.borrow().iter().filter(|&&va| va == TABLE).count(), 2, "one read per top level");
        assert!(lanes.asked.borrow().is_empty());
    }

    /// W12-169c P1 #1 (TLC `MutTimeoutReads`): the wait before the read gave
    /// up (a stalled GPU, a shutdown, a lost device) while a producer may be
    /// writing the table. Every top level of the run is deferred unread, each
    /// asking again (the run is not marked settled); off, the read is as
    /// before. Once the work completes, the next run reads the whole table.
    #[test]
    fn tlc_a_settle_that_gave_up_defers_the_top_level_unread() {
        let lanes = Lanes::lost();
        lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
        let mut written = instance_table(&[A]);
        written[51] = 0x0f;
        lanes.compute.borrow_mut().push((TABLE, written));
        let (mut state, mut bridge, report) = after_bottoms(&lanes, false, &[top(T, TABLE, 1), top(T + 0x10_0000, TABLE, 1)]);
        assert_eq!((report.unsettled, report.deferred, report.settles, report.missing_bottom), (2, 2, 0, 0));
        assert_eq!(lanes.settles.get(), 2, "each top level asks again");
        assert!(!lanes.reads.borrow().contains(&TABLE), "the table is never read");
        assert!(uploaded_records(&bridge).is_empty());
        assert!(state.registry.get(T).is_none());

        lanes.lost.set(false);
        let report = state.run(3, &[top(T, TABLE, 1)], &mut bridge, &lanes);
        assert_eq!((report.unsettled, report.settles, report.missing_bottom), (0, 1, 0));
        let mask = u32::from_le_bytes(uploaded_records(&bridge)[0][52..56].try_into().unwrap());
        assert_eq!(mask, 0x0f, "the complete table");

        let off = Lanes { lost: std::cell::Cell::new(true), ..Lanes::default() };
        off.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
        off.compute.borrow_mut().push((TABLE, vec![0]));
        let (_, bridge, report) = after_bottoms(&off, false, &[top(T, TABLE, 1)]);
        assert_eq!((report.unsettled, report.deferred, off.settles.get()), (0, 0, 0), "off: no wait, as before");
        assert_eq!(uploaded_records(&bridge).len(), 1);
    }

    /// W12-169d P2 #3: an unsettled top level at T, then a bottom level at T
    /// whose object is bound there. The deferral unbinds T when it runs, so
    /// the bottom level plans a fresh object, never `Target::Bound`.
    #[test]
    fn a_bottom_level_after_an_unsettled_top_level_at_its_address_is_built() {
        let lanes = Lanes::lost();
        lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
        let (mut state, mut bridge, _) = after_bottoms(&lanes, false, &[bottom(T, 0)]);
        let bound = state.registry.bottom(T).unwrap().object;
        lanes.compute.borrow_mut().push((TABLE, instance_table(&[A])));
        state.begin_frame();
        let report = state.run(3, &[top(T, TABLE, 1), bottom(T, 0)], &mut bridge, &lanes);
        assert_eq!((report.unsettled, report.deferred, report.builds), (1, 1, 1));
        let entry = state.registry.bottom(T).expect("the bottom level is bound at T");
        assert_ne!(entry.object, bound, "a fresh object");
    }

    /// `VICTORY_RT_SCRATCH_SLOTS`: the `j`-th build of a segment takes slot
    /// `j % N`, a split starts again at slot 0, and the census counts what
    /// the encoder was given (only the encoded part of a short encode).
    #[test]
    fn scratch_slots_spread_a_segment_and_the_census_counts_it() {
        for n in 1..=4usize {
            for short in [false, true] {
                let mut state = RtState::new(
                    {
                        let mut pool = HeapPool::new(256 << 20, 1 << 30);
                        pool.grow(&mut Worker);
                        pool
                    },
                    3 << 20,
                    3 << 20,
                    Compact::Min,
                    4,
                )
                .with_scratch_slots(n);
                state.begin_frame();
                let mut bridge = Bridge { encodes_at_most: short.then_some(2), ..Bridge::default() };
                let mut memory = Memory::default();
                memory.0.insert(TABLE, instance_table(&[A, B]));
                let frame = [bottom(A, 0), bottom(B, 0), bottom(C, 0), top(T, TABLE, 2)];
                state.run(1, &frame, &mut bridge, &memory);
                let slots: Vec<Option<u8>> = bridge.encodes[0].iter().map(Op::scratch_slot).collect();
                let m = |j: usize| Some((j % n) as u8);
                assert_eq!(slots, [m(0), m(1), m(2), None, m(0)], "N = {n}");
                let expected = if short {
                    AsCensus { encoders: 1, segments: 1, ops: 2, max_seg_ops: 2, par_eligible: 1, max_seg_scratch: n.min(2) as u64 }
                } else {
                    AsCensus { encoders: 2, segments: 2, ops: 4, max_seg_ops: 3, par_eligible: 1, max_seg_scratch: n.min(3) as u64 }
                };
                assert_eq!(state.census, expected, "N = {n}, short {short}");
            }
        }
    }

    /// Random runs of builds, refits and top levels on `N` = 1..=4 scratch
    /// buffers, encoded [`UNSEALED`] as live and sealed into a command
    /// buffer at once or with the next run, completed with a random lag, with
    /// and without the overlap rescue: every scratch range the GPU may still
    /// use is in its own bytes of its own buffer (slots resolved through
    /// [`ScratchSlots`], as the bridge does), every buffer an encoded
    /// operation names is in the encoder's `useResources` list, and every
    /// ring is free once the last command buffer completes.
    mod scratch_proptests {
        use proptest::prelude::*;

        use super::super::super::metal_rt_bridge::ScratchSlots;
        use super::*;

        /// `(new frame, [(kind, address)], seal, completion lag)`; kind 0 a
        /// build, 1 a refit, 2 a top level of `address % 3 + 1` instances.
        type Step = (bool, Vec<(u8, usize)>, bool, u64);

        fn step() -> impl Strategy<Value = Step> {
            (any::<bool>(), prop::collection::vec((0u8..3, 0usize..6), 1..7), any::<bool>(), 0u64..4)
        }

        fn scratch_len(op: &Op) -> u64 {
            match op {
                Op::RefitBlas { .. } => 512,
                _ => 2048,
            }
        }

        proptest! {
            // No seed file in the tree: a failure prints its minimal input.
            #![proptest_config(ProptestConfig { cases: 256, failure_persistence: None, ..ProptestConfig::default() })]
            #[test]
            fn live_scratch_ranges_never_share_bytes(
                n in 1usize..=4,
                partition_builds in 1u64..5,
                overlap in any::<bool>(),
                steps in prop::collection::vec(step(), 1..40),
            ) {
                let lanes = if overlap { Lanes::on() } else { Lanes::default() };
                let bottoms: Vec<u64> = (0..6).map(|i| A + i * 0x1_0000).collect();
                for t in 0..3u64 {
                    lanes.memory.borrow_mut().0.insert(TABLE + t * 0x1_0000, instance_table(&bottoms[..=t as usize]));
                }
                let mut pool = HeapPool::new(256 << 20, 1 << 30);
                pool.grow(&mut Worker);
                let ring = RING_FRAMES as u64 * partition_builds * 2048;
                let mut state = RtState::new(pool, ring, 3 << 20, Compact::Min, 4).with_scratch_slots(n);
                state.begin_frame();
                // Buffer `0x5c00 + i` is slot `i`; staging is 0x57a9.
                let buffers = ScratchSlots::new(n, |i| Some(0x5c00 + i as u64)).unwrap();
                let uses = buffers.uses(|&h| h, 0x57a9);
                let mut bridge = Bridge::default();
                // (buffer, start, end, serial) the GPU may still use;
                // UNSEALED until its command buffer is sealed.
                let mut live: Vec<(u64, u64, u64, u64)> = Vec::new();
                let (mut done, mut sealed) = (0u64, 0u64);
                for (begin, picks, seal, lag) in steps {
                    if begin {
                        state.begin_frame();
                    }
                    let commands: Vec<Command> = picks.iter().map(|&(kind, i)| match kind {
                        2 => {
                            let t = (i % 3) as u64;
                            top(T + t * 0x1_0000, TABLE + t * 0x1_0000, t as u32 + 1)
                        }
                        _ => {
                            let mut c = bottom(bottoms[i], build_flags::ALLOW_UPDATE | if kind == 1 { build_flags::PERFORM_UPDATE } else { 0 });
                            let Command::Build(b) = &mut c else { unreachable!() };
                            b.source = if kind == 1 { bottoms[i] } else { 0 };
                            c
                        }
                    }).collect();
                    state.run(UNSEALED, &commands, &mut bridge, &lanes);
                    // A partition the rescue waited for: that buffer and every
                    // one before it completed.
                    done = lanes.asked.borrow().iter().copied().fold(done, u64::max);
                    live.retain(|r| r.3 > done);
                    for ops in bridge.encodes.drain(..) {
                        for op in ops.iter().filter(|op| op.scratch_slot().is_some()) {
                            let buffer = *buffers.get(op.scratch_slot().unwrap()).expect("a slot below N");
                            prop_assert!(uses.contains(&buffer), "{buffer:#x} not in {uses:x?}");
                            let (Op::BuildBlas { scratch: at, .. } | Op::RefitBlas { scratch: at, .. } | Op::BuildTlas { scratch: at, .. }) = op else { unreachable!() };
                            let end = at + scratch_len(op);
                            prop_assert!(end <= ring, "{op:?} past the ring");
                            if let Some(clash) = live.iter().find(|r| r.0 == buffer && *at < r.2 && r.1 < end) {
                                prop_assert!(false, "after serial {sealed}: {op:?} on {buffer:#x} overlaps live {clash:?} (done {done})");
                            }
                            live.push((buffer, *at, end, UNSEALED));
                        }
                    }
                    if seal {
                        sealed += 1;
                        state.seal(sealed);
                        for r in live.iter_mut().filter(|r| r.3 == UNSEALED) {
                            r.3 = sealed;
                        }
                    }
                    if sealed > lag && sealed - lag > done {
                        done = sealed - lag;
                        state.completed(done);
                        live.retain(|r| r.3 > done);
                    }
                }
                // Once the last command buffer completes, every partition of
                // every ring is free again.
                state.seal(sealed + 1);
                state.completed(sealed + 1);
                for (slot, ring) in state.scratch.iter_mut().enumerate() {
                    for _ in 0..RING_FRAMES {
                        prop_assert!(ring.begin_frame(), "slot {slot} keeps a partition after the last completion");
                    }
                }
            }
        }
    }

    /// A scratch ring of one 2048-byte build per partition, the three
    /// partitions taken by serials 1..=3 and none completed: the frame
    /// stalls in the last one, which is full.
    fn stalled_ring(lanes: &Lanes) -> (RtState, Bridge) {
        let mut pool = HeapPool::new(256 << 20, 1 << 30);
        pool.grow(&mut Worker);
        let mut state = RtState::new(pool, 3 * 2048, 3 << 20, Compact::Min, 4);
        let mut bridge = Bridge::default();
        state.begin_frame();
        for (serial, va) in [(1, A), (2, B), (3, C)] {
            let report = state.run(serial, &[bottom(va, 0)], &mut bridge, lanes);
            assert_eq!(report.deferred, 0);
            state.begin_frame();
        }
        assert_eq!(state.scratch[0].stalls, 1, "the oldest partition is still on the GPU");
        (state, bridge)
    }

    const D: u64 = 0x1_0003_0000;

    /// W12-169 (TLC `MutNoRescue`): completion follows commit order across
    /// both queues, so behind a long compute-lane flight the next partition
    /// stays busy and a frame's builds overflow the one it is in. Off, the
    /// BLAS is deferred and the top level misses it; with the lanes on, the
    /// ring moves on once the next partition's buffer completed (waited for
    /// on the CPU: committed, never the buffer being encoded), and the top
    /// level's own scratch likewise.
    #[test]
    fn tlc_overlap_moves_a_full_partition_on_instead_of_deferring_a_blas() {
        for overlap in [false, true] {
            let lanes = Lanes { overlap, ..Lanes::default() };
            lanes.memory.borrow_mut().0.insert(TABLE, instance_table(&[A, B, C, D]));
            let (mut state, mut bridge) = stalled_ring(&lanes);
            let report = state.run(4, &[bottom(D, 0), top(T, TABLE, 4)], &mut bridge, &lanes);
            if overlap {
                assert_eq!((report.deferred, report.missing_bottom), (0, 0));
                assert_eq!(*lanes.asked.borrow(), [1, 2], "the next partitions' buffers, oldest first");
                assert_eq!((state.scratch[0].rescues, state.scratch[0].overflows), (2, 2));
                // The partitions reused hold serial 4 now: free once it completes.
                state.completed(3);
                assert!(state.scratch[0].begin_frame(), "serial 3's partition");
                assert!(!state.scratch[0].begin_frame(), "a reused partition waits for serial 4");
                state.completed(4);
                for _ in 0..RING_FRAMES {
                    assert!(state.scratch[0].begin_frame());
                }
            } else {
                assert_eq!((report.deferred, report.missing_bottom), (2, 1), "BLAS deferred, so missing; then the TLAS");
                assert!(lanes.asked.borrow().is_empty());
                assert!(state.registry.bottom(D).is_none());
                assert_eq!(state.scratch[0].rescues, 0);
            }
        }
    }

    /// A partition whose buffer is lost (device gone) or is the one being
    /// encoded ([`UNSEALED`]) is never reused: the build is deferred.
    #[test]
    fn rescue_never_reuses_a_partition_still_in_use() {
        let lanes = Lanes::lost();
        let (mut state, mut bridge) = stalled_ring(&lanes);
        let report = state.run(4, &[bottom(D, 0)], &mut bridge, &lanes);
        assert_eq!((report.deferred, state.scratch[0].rescues), (1, 0));
        assert_eq!(*lanes.asked.borrow(), [1]);

        let lanes = Lanes::on();
        let mut pool = HeapPool::new(256 << 20, 1 << 30);
        pool.grow(&mut Worker);
        let mut state = RtState::new(pool, 3 * 2048, 3 << 20, Compact::Min, 4);
        state.begin_frame();
        let report = state.run(UNSEALED, &[bottom(A, 0), bottom(B, 0), bottom(C, 0), bottom(D, 0)], &mut bridge, &lanes);
        // A, B and C take the three partitions; D would need one of theirs.
        assert_eq!((report.deferred, state.scratch[0].rescues), (1, 2));
        assert!(lanes.asked.borrow().is_empty());
    }

    /// Only the dropped writes lose their visibility.
    #[test]
    fn unpublished_touches_only_the_dropped_writes() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let memory = Memory::default();
        state.run(1, &[bottom(A, 0)], &mut bridge, &memory);
        state.run(2, &[bottom(B, 0), bottom(C, 0)], &mut bridge, &memory);
        state.unpublished(&write_ids(&bridge, B));
        state.unpublished(&[]);
        state.completed(2);
        let visible = |va| state.registry.get(va).unwrap().stub_visible;
        assert_eq!((visible(A), visible(B), visible(C)), (true, false, true));
    }

    /// Astra P1-1 trace A, TLC `MutCancelAllAtVa`: two generations of the
    /// structure at A in one command buffer; the first one's image is
    /// dropped (staging overflow), the second one's is staged. Only the
    /// dropped write is cancelled: the second generation turns visible.
    /// Dropping the second one instead loses the structure (the first
    /// generation's stub is not the current one).
    #[test]
    fn tlc_dropped_write_never_cancels_another_generation_at_the_same_address() {
        let memory = Memory::default();
        for drop_first in [true, false] {
            let mut state = ready();
            let mut bridge = Bridge::default();
            state.run(UNSEALED, &[bottom(A, 0)], &mut bridge, &memory);
            state.run(UNSEALED, &[bottom(A, 0)], &mut bridge, &memory);
            let ids = write_ids(&bridge, A);
            let generations: Vec<u32> = bridge
                .writes
                .iter()
                .filter(|(va, _)| *va == A)
                .map(|(_, bytes)| rt::read_stub(bytes).unwrap().generation)
                .collect();
            assert_eq!(ids.len(), 2);
            assert!(generations[0] < generations[1]);
            assert_eq!(state.registry.get(A).unwrap().generation, generations[1]);
            state.unpublished(&[ids[usize::from(!drop_first)]]);
            state.seal(1);
            state.completed(1);
            let entry = state.registry.get(A).unwrap();
            assert_eq!((entry.stub_visible, entry.stub_lost), (drop_first, !drop_first), "drop_first={drop_first}");
        }
    }

    /// Astra P1-1 trace B, TLC `MutCancelAllAtVa`: two runs of one open
    /// command buffer (both `UNSEALED`). Run 1 stages A's stub; run 2's
    /// postbuild answer to A is dropped. Run 1's stub still publishes A.
    #[test]
    fn tlc_dropped_postbuild_of_a_later_run_never_cancels_an_earlier_stub() {
        // Its postbuild answer goes to Z + 0x8000 = A.
        const Z: u64 = A - 0x8000;
        let memory = Memory::default();
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(UNSEALED, &[bottom(A, 0)], &mut bridge, &memory);
        let stub = write_ids(&bridge, A);
        state.run(UNSEALED, &[bottom(Z, 0)], &mut bridge, &memory);
        let at_a = write_ids(&bridge, A);
        assert_eq!(at_a.len(), 2, "run 1's stub and run 2's postbuild answer");
        assert_eq!(at_a[0], stub[0]);
        state.unpublished(&at_a[1..]);
        state.seal(7);
        state.completed(7);
        for va in [A, Z] {
            let entry = state.registry.get(va).unwrap();
            assert!(entry.stub_visible && !entry.stub_lost, "{va:#x}");
        }
    }

    /// Astra P1-2, TLC `MutZombieLeak`: top levels at ever new addresses
    /// whose stubs are all dropped. Each goes at the next sweep with its
    /// slot, so they never exhaust the 8 slots, and no registry entry
    /// outlives the sweep after its loss.
    #[test]
    fn tlc_dropped_top_level_stubs_never_hold_slots() {
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        let mut state = ready();
        let mut bridge = Bridge::default();
        let tops = 3 * rt::TLAS_SLOTS as u64;
        for serial in 1..=tops {
            assert_eq!(state.sweep(serial, &memory), usize::from(serial > 1));
            let t = T + serial * 0x1_0000;
            state.run(serial, &[top(t, TABLE, 1)], &mut bridge, &memory);
            assert_ne!(state.registry.get(t).unwrap().slot, 0, "serial {serial}");
            state.unpublished(&write_ids(&bridge, t));
            state.completed(serial);
            assert!(state.registry.get(t).unwrap().stub_lost);
        }
        assert_eq!(state.sweep(tops + 1, &memory), 1);
        assert!(state.registry.is_empty());
        assert_eq!(state.registry.slot_overflows, 0);
        assert_eq!(state.registry.lost_drops, tops);
    }

    /// Astra P1-A: a compacted alias at Y has the generation of its source,
    /// so after Y is removed another source of that generation compacted
    /// into Y gets the same generation. A's copy into Y is staged; a refused
    /// copy removes Y; B's copy into Y is dropped. The replacement is lost
    /// (A's copy, still on its way, is another entry's publication), and
    /// A's copy completing never makes it visible.
    #[test]
    fn stale_publication_never_publishes_a_replacement_of_the_same_generation() {
        const Y: u64 = 0x1_0003_0000;
        let memory = Memory::default();
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0), bottom(B, 0)], &mut bridge, &memory);
        state.run(1, &[compact(Y, A)], &mut bridge, &memory);
        let first = state.registry.get(Y).unwrap().clone();
        // No room at Y: the copy is refused and Y removed.
        bridge.image_room = Some((Y, 0));
        assert_eq!(state.run(1, &[compact(Y, B)], &mut bridge, &memory).refused_writes, 1);
        assert!(state.registry.get(Y).is_none());
        bridge.image_room = None;
        state.run(1, &[compact(Y, B)], &mut bridge, &memory);
        let second = state.registry.get(Y).unwrap().clone();
        assert_eq!(second.generation, first.generation, "the trace needs equal generations");
        assert_ne!(second.entry_id, first.entry_id);
        let ids = write_ids(&bridge, Y);
        state.unpublished(&ids[ids.len() - 1..]);
        assert!(state.registry.get(Y).unwrap().stub_lost);
        state.completed(1);
        let entry = state.registry.get(Y).unwrap();
        assert!(!entry.stub_visible && entry.stub_lost);
        // A and B go too: visible, and no canary in this empty memory.
        assert_eq!(state.sweep(2, &memory), 3);
        assert!(state.registry.get(Y).is_none());
        assert_eq!((state.registry.lost_drops, state.registry.canary_drops), (1, 2));
    }

    /// Astra P1-B: A's build stub is dropped (A is lost), then an in-place
    /// compacting copy of A writes its stub again. While that write is on
    /// its way no sweep drops A; once it lands A is visible. If it is
    /// dropped too, the next sweep reclaims A.
    #[test]
    fn in_place_copy_of_a_lost_structure_is_on_its_way_again() {
        for copy_dropped in [false, true] {
            let mut memory = Memory::default();
            let mut state = ready();
            let mut bridge = Bridge::default();
            state.run(1, &[bottom(A, 0)], &mut bridge, &memory);
            state.unpublished(&write_ids(&bridge, A));
            assert!(state.registry.get(A).unwrap().stub_lost);
            state.completed(1);
            assert_eq!(state.run(2, &[compact(A, A)], &mut bridge, &memory).copies, 1);
            assert!(!state.registry.get(A).unwrap().stub_lost);
            assert_eq!(state.sweep(2, &memory), 0, "copy_dropped={copy_dropped}");
            assert!(state.registry.get(A).is_some());
            let ids = write_ids(&bridge, A);
            if copy_dropped {
                state.unpublished(&ids[ids.len() - 1..]);
            } else {
                let (_, image) = bridge.writes.last().unwrap();
                memory.0.insert(A, image.clone());
            }
            state.completed(2);
            let entry = state.registry.get(A).unwrap();
            assert_eq!((entry.stub_visible, entry.stub_lost), (!copy_dropped, copy_dropped));
            assert_eq!(state.sweep(3, &memory), usize::from(copy_dropped));
            assert_eq!(state.registry.get(A).is_none(), copy_dropped);
        }
    }

    #[test]
    fn op_stream() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let mut memory = Memory::default();
        let mut instances = instance_table(&[A, B, 0xdead_0000]);
        instances[rt::INSTANCE_DESC_BYTES + 51] = 0xd5;
        instances[rt::INSTANCE_DESC_BYTES + 55] = rt::instance_flags::FORCE_NON_OPAQUE as u8;
        memory.0.insert(TABLE, instances);
        // A frame as the title records it: bottoms, one top, another bottom.
        let frame = [
            bottom(A, build_flags::ALLOW_UPDATE),
            bottom(B, 0),
            top(T, TABLE, 3),
            bottom(C, 0),
        ];
        let report = state.run(1, &frame, &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![4], "one prepare crossing");
        assert_eq!(bridge.encodes.len(), 1, "one encode crossing");
        let codes: Vec<u16> = bridge.encodes[0].iter().map(Op::code).collect();
        use rt::op_type::*;
        assert_eq!(
            codes,
            [BUILD_BLAS, BUILD_BLAS, BUILD_BLAS, SPLIT, BUILD_TLAS],
            "bottoms first"
        );
        assert_eq!(
            (report.builds, report.made, report.phases, report.deferred),
            (4, 4, 1, 0)
        );
        assert_eq!(
            report.missing_bottom, 1,
            "the third instance names no structure of ours"
        );
        assert_eq!(
            report.skipped_geometries, 3,
            "the box geometry of each bottom level"
        );
        let Op::BuildBlas { geometries, .. } = &bridge.encodes[0][0] else {
            panic!()
        };
        assert_eq!(geometries.len(), 2, "the empty geometry keeps its place");
        assert_eq!(geometries[1].triangle_count, 0);

        // Scratch ranges of one encoder do not overlap.
        let mut scratch: Vec<u64> = bridge.encodes[0]
            .iter()
            .filter_map(|op| match op {
                Op::BuildBlas { scratch, .. }
                | Op::RefitBlas { scratch, .. }
                | Op::BuildTlas { scratch, .. } => Some(*scratch),
                Op::Split => None,
            })
            .collect();
        scratch.sort_unstable();
        assert_eq!(scratch.len(), 4);
        for w in scratch.windows(2) {
            assert!(w[1] >= w[0] + 2048);
        }

        // The top level's stub, its slot and its instance nodes.
        let (_, image) = bridge.writes.iter().find(|(va, _)| *va == T).unwrap();
        assert_eq!(image.len() as u64, rt::image_len(Kind::Top, 3));
        let stub = rt::read_stub(image).unwrap();
        assert_eq!((stub.slot, stub.instances), (1, 3));
        assert_eq!(stub.resource_id, state.registry.get(T).unwrap().resource_id);
        let node =
            |i: usize| &image[rt::INSTANCE_BASE + 128 * i..rt::INSTANCE_BASE + 128 * (i + 1)];
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(word(node(1), 48), 101 | 0xd5 << 24);
        assert_eq!(word(node(1), 52), 7 | 0x08 << 24);
        assert_eq!(word(node(1), 60), (B >> 8) as u32);
        assert_eq!(
            word(node(2), 60),
            (T >> 8) as u32,
            "an unknown bottom level points at our own empty root"
        );
        // Metal instances: the third invisible, ordinals kept.
        let (_, metal) = &bridge.uploads[0];
        assert_eq!(metal.len(), 3 * 72);
        assert_eq!(word(&metal[72..], 48), 8);
        assert_eq!(word(&metal[72..], 52), 0xd5);
        assert_eq!(word(&metal[144..], 52), 0, "mask 0");
        assert_eq!(word(&metal[144..], 60), 102, "user id");
        assert_eq!(bridge.uploads[1].1, 3u32.to_le_bytes());
        // Postbuild sizes, and the slot header with contributions.
        assert!(
            bridge
                .writes
                .contains(&(A + 0x8000, 1024u64.to_le_bytes().to_vec()))
        );
        assert_eq!(bridge.slots, vec![(1, 0xa003, vec![0, 7, 14])]);
        // Every write stays inside the title's allocation: the prebuild
        // size of what was built there, or the 8-byte postbuild answer.
        let room = |d: u64| {
            let Some(Command::Build(b)) = frame.iter().find(|c| matches!(c, Command::Build(b) if b.dest == d)) else {
                unreachable!()
            };
            rt::prebuild_size(b.kind(), b.inputs.elements())
        };
        for (va, bytes) in &bridge.writes {
            let inside = [A, B, C, T]
                .iter()
                .any(|&d| *va >= d && va + bytes.len() as u64 <= d + room(d))
                || [A, B, C]
                    .iter()
                    .any(|&d| *va == d + 0x8000 && bytes.len() == 8);
            assert!(inside, "{va:#x}");
        }
        assert_eq!(room(A), 1024);
        assert_eq!(room(T), 1024);

        // The next frame: refit A, rebuild T in place. No new objects.
        let mut bridge = Bridge::default();
        let refit = match bottom(A, build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE) {
            Command::Build(b) => Command::Build(Build { source: A, ..b }),
            c => c,
        };
        state.begin_frame();
        let report = state.run(2, &[refit, top(T, TABLE, 3)], &mut bridge, &memory);
        assert!(bridge.prepares.is_empty(), "objects are reused");
        let codes: Vec<u16> = bridge.encodes[0].iter().map(Op::code).collect();
        assert_eq!(codes, [REFIT_BLAS, SPLIT, BUILD_TLAS]);
        assert_eq!((report.refits, report.builds), (1, 1));
        let Op::RefitBlas { src, .. } = bridge.encodes[0][0] else {
            panic!()
        };
        assert_eq!(src, 0, "in place");
        assert_eq!(
            rt::read_stub(&bridge.writes.iter().find(|(va, _)| *va == T).unwrap().1)
                .unwrap()
                .generation,
            3
        );
    }

    #[test]
    fn a_bottom_level_read_by_a_top_level_opens_a_phase() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        let frame = [
            bottom(A, 0),
            top(T, TABLE, 1),
            bottom(A, 0),
            top(T, TABLE, 1),
        ];
        let report = state.run(1, &frame, &mut bridge, &memory);
        use rt::op_type::*;
        let codes: Vec<u16> = bridge.encodes[0].iter().map(Op::code).collect();
        assert_eq!(
            codes,
            [
                BUILD_BLAS, SPLIT, BUILD_TLAS, SPLIT, BUILD_BLAS, SPLIT, BUILD_TLAS
            ]
        );
        assert_eq!(bridge.encodes.len(), 1);
        assert_eq!(report.phases, 2);
        assert_eq!(
            bridge.prepares,
            vec![2],
            "the second builds reuse the objects made for the first"
        );
    }

    #[test]
    fn consecutive_tlas_arrays_and_later_frame_partitions_are_aligned() {
        for platform in [4, 256] {
            let mut pool = HeapPool::new(256 << 20, 1 << 30);
            pool.grow(&mut Worker);
            let mut state = RtState::new(pool, 49 << 20, 49 << 20, Compact::Min, platform);
            let mut memory = Memory::default();
            memory.0.insert(TABLE, instance_table(&[A]));
            for serial in 1..=3 {
                state.begin_frame();
                let mut bridge = Bridge::default();
                state.run(serial, &[top(T, TABLE, 1), top(T, TABLE, 1)], &mut bridge, &memory);
                let offsets: Vec<_> = bridge.encodes.iter().flatten().filter_map(|op| {
                    if let Op::BuildTlas { instances, count_at, scratch, .. } = op {
                        assert!(instances.is_multiple_of(platform.max(64)));
                        assert!(count_at.is_multiple_of(platform.max(4)));
                        assert!(scratch.is_multiple_of(256));
                        Some(*instances)
                    } else { None }
                }).collect();
                assert_eq!(offsets.len(), 2);
                if serial == 1 && platform == 4 { assert_eq!(offsets, [0, 128]); }
                state.completed(serial);
            }
        }
    }

    #[test]
    fn nothing_fits_nothing_native_and_traces_miss() {
        // No heap yet: every structure is deferred.
        let mut state = RtState::new(
            HeapPool::new(256 << 20, 1 << 30),
            3 << 20,
            3 << 20,
            Compact::Min,
            4,
        );
        state.begin_frame();
        let mut bridge = Bridge::default();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        let report = state.run(1, &[bottom(A, 0), top(T, TABLE, 1)], &mut bridge, &memory);
        assert!(bridge.prepares.is_empty() && bridge.encodes.is_empty());
        assert_eq!(report.deferred, 2);
        assert!(state.registry.is_empty());
        let stub =
            rt::read_stub(&bridge.writes.iter().find(|(va, _)| *va == T).unwrap().1).unwrap();
        assert_eq!(
            (stub.slot, stub.resource_id),
            (rt::SLOT_OUT_OF_RANGE, 0),
            "a top level without a slot: the empty root, never a bottom level"
        );
        let stub =
            rt::read_stub(&bridge.writes.iter().find(|(va, _)| *va == A).unwrap().1).unwrap();
        assert_eq!((stub.slot, stub.resource_id), (0, 0), "slot 0: a bottom level");
        assert!(state.pool.wants_heap());

        // A compacting copy of the deferred top level is a top level
        // without a slot too, read from the source's stub (this run's
        // write, then title memory).
        let dst = 0x4_0000_0000u64;
        let frame = [top(T, TABLE, 1), compact(dst, T)];
        let mut bridge = Bridge::default();
        state.begin_frame();
        let report = state.run(2, &frame, &mut bridge, &memory);
        assert_eq!(report.stub_copies, 1);
        assert_eq!(stub_at(&bridge, dst).slot, rt::SLOT_OUT_OF_RANGE);
        let mut stubs = Memory::default();
        stubs.0.insert(T, bridge.writes.iter().find(|(va, _)| *va == T).unwrap().1.clone());
        stubs.0.insert(A, rt::header_image(&rt::Stub::default()).to_vec());
        let mut bridge = Bridge::default();
        state.begin_frame();
        state.run(3, &[compact(dst, T), compact(dst + 0x1000, A)], &mut bridge, &stubs);
        assert_eq!(stub_at(&bridge, dst).slot, rt::SLOT_OUT_OF_RANGE);
        assert_eq!(stub_at(&bridge, dst + 0x1000).slot, 0);

        // A heap that fills after one structure.
        let mut state = ready();
        let mut bridge = Bridge {
            room: Some(1),
            ..Bridge::default()
        };
        let report = state.run(1, &[bottom(A, 0), top(T, TABLE, 1)], &mut bridge, &memory);
        assert_eq!(
            (report.made, report.deferred, report.missing_bottom),
            (1, 1, 0)
        );
        assert_eq!(state.pool.current(), None, "full");
        assert!(state.pool.wants_heap());
    }

    #[test]
    fn copies_compact_and_objects_retire_after_their_command_buffer() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        state.run(
            1,
            &[bottom(A, 0), bottom(B, 0), top(T, TABLE, 2)],
            &mut bridge,
            &memory,
        );
        let dst = 0x4_0000_0000u64;
        let copy = Command::Copy(rt::Copy {
            dst,
            src: T,
            mode: rt::copy_mode::COMPACT,
        });
        let clone = Command::Copy(rt::Copy {
            dst: dst + 0x1_0000,
            src: T,
            mode: rt::copy_mode::CLONE,
        });
        let mut bridge = Bridge::default();
        let report = state.run(2, &[copy, clone], &mut bridge, &memory);
        assert_eq!(report.copies, 1, "only compacting copies are taken");
        assert!(bridge.encodes.is_empty(), "no GPU work");
        let (va, image) = &bridge.writes[0];
        assert_eq!(*va, dst);
        assert_eq!(image.len() as u64, rt::image_len(Kind::Top, 2));
        let stub = rt::read_stub(image).unwrap();
        assert_eq!(stub.slot, 2, "a slot of its own");
        assert_eq!(stub.resource_id, state.registry.get(T).unwrap().resource_id);
        assert_eq!(&image[rt::INSTANCE_BASE..], &state.tops[&T].nodes[..]);
        assert_eq!(
            bridge.slots,
            vec![(2, stub.resource_id, vec![0, 7])],
            "the source's contributions"
        );

        // Stubs become visible as their command buffers complete; then the
        // canary watches them.
        assert!(state.completed(1).is_empty());
        let a = state.registry.get(A).unwrap().clone();
        assert!(a.stub_visible);
        assert!(!state.registry.get(dst).unwrap().stub_visible);
        state.completed(2);
        let mut title = Memory::default();
        for va in [B, T, dst] {
            title
                .0
                .insert(va, rt::header_image(&rt::Stub::default()).to_vec());
        }
        // The title reused A's memory: A goes at the next sweep, its object
        // after the command buffer of that sweep.
        assert_eq!(state.sweep(3, &title), 1);
        let used = state.pool.used();
        assert!(state.completed(2).is_empty());
        let gone = state.completed(3);
        assert_eq!(gone.len(), 1);
        assert_eq!(gone[0].object, a.object);
        assert_eq!(state.pool.used(), used, "retirement is not a Metal drop");
        state.released(a.object, gone[0].heap, gone[0].heap_size);
        assert_eq!(state.pool.used(), used - 8192);
    }

    /// The Series X streaming shape: a batch of bottom levels with several
    /// geometries, some Metal has no form for (the console's index format
    /// 53; a two-component vertex format unless
    /// `VICTORY_RT_EXTRA_VERTEX_FORMATS`, set here either way), compacted
    /// in a later list to the addresses the title's instances name. Every
    /// instance resolves: by the compacted address and by the source's, to
    /// the one object. With `VICTORY_RT_TYPELESS_INDEX` the console's index
    /// format is read as u16 like its typed twin; both switches are pinned
    /// in every combination.
    #[test]
    fn mixed_geometry_bottoms_and_their_compacted_aliases_resolve() {
        for extra in [false, true] {
            for typeless in [false, true] {
                mixed_geometry_bottoms(extra, typeless);
            }
        }
    }

    fn mixed_geometry_bottoms(extra: bool, typeless: bool) {
        let mut state = ready().with_extra_vertex_formats(extra).with_typeless_index(typeless);
        let mut bridge = Bridge::default();
        let mut memory = Memory::default();
        let mixed = |dest: u64| {
            let Command::Build(mut build) = bottom(dest, build_flags::ALLOW_COMPACTION) else {
                unreachable!()
            };
            let Inputs::Geometry(geometry) = &mut build.inputs else {
                unreachable!()
            };
            let Shape::Triangles(good) = geometry[0].shape else {
                unreachable!()
            };
            geometry.push(Geometry {
                flags: 1,
                shape: Shape::Triangles(Triangles {
                    index_format: 53,
                    ..good
                }),
            });
            geometry.push(Geometry {
                flags: 1,
                shape: Shape::Triangles(Triangles {
                    vertex_format: 16,
                    vertex_stride: 8,
                    ..good
                }),
            });
            Command::Build(build)
        };
        let report = state.run(1, &[mixed(A), mixed(B)], &mut bridge, &memory);
        assert_eq!((report.builds, report.deferred), (2, 0), "extra {extra} typeless {typeless}");
        // Per bottom: box; the console index unless typeless is read; the
        // two-component vertices unless they are taken.
        let (vertex_formats, vertex_codes, float2) = if extra { (0, vec![], 2) } else { (2, vec![(16, 2)], 0) };
        let (index_formats, index_codes, console) = if typeless { (0, vec![], 2) } else { (2, vec![(53, 2)], 0) };
        assert_eq!(report.skipped_geometries, 2 + vertex_formats + index_formats, "extra {extra} typeless {typeless}");
        let k = &report.skips;
        assert_eq!(
            (k.boxes, k.index_formats, k.vertex_formats, k.types, k.unwindowed, k.vertex_strides, k.empty_triangles),
            (2, index_formats, vertex_formats, 0, 0, 0, 0),
            "extra {extra} typeless {typeless}"
        );
        assert_eq!(k.vertex_codes.iter().collect::<Vec<_>>(), vertex_codes, "extra {extra} typeless {typeless}");
        assert_eq!(k.index_codes.iter().collect::<Vec<_>>(), index_codes, "extra {extra} typeless {typeless}");
        let Op::BuildBlas { geometries, .. } = &bridge.encodes[0][0] else {
            panic!()
        };
        assert_eq!(geometries.len(), 4, "ids keep their place");
        assert_eq!(
            geometries
                .iter()
                .map(|g| g.triangle_count)
                .collect::<Vec<_>>(),
            [2, 0, console, float2],
            "extra {extra} typeless {typeless}"
        );
        let taken = (geometries[3].vertex_format, geometries[3].vertex_stride);
        assert_eq!(taken, if extra { (rt::mtl_format::FLOAT2, 8) } else { (0, 0) }, "extra {extra}");

        let (da, db) = (0x5_0000_0000u64, 0x5_0001_0000u64);
        let report = state.run(2, &[compact(da, A), compact(db, B)], &mut bridge, &memory);
        assert_eq!((report.copies, report.stub_copies), (2, 0));

        memory.0.insert(TABLE, instance_table(&[da, db, A]));
        // One bridge throughout: its object handles stay unique.
        let report = state.run(3, &[top(T, TABLE, 3)], &mut bridge, &memory);
        assert_eq!((report.builds, report.deferred), (1, 0));
        assert_eq!(
            report.missing_bottom, 0,
            "every instance names a bottom level of ours"
        );
        let rid = |va: u64| state.registry.bottom(va).unwrap().resource_id;
        assert_eq!(rid(da), rid(A));
        let (_, metal) = bridge
            .uploads
            .iter()
            .find(|(_, b)| b.len() == 3 * rt::METAL_INSTANCE_BYTES)
            .unwrap();
        let word64 = |b: &[u8]| u64::from_le_bytes(b[64..72].try_into().unwrap());
        let ids: Vec<u64> = metal
            .chunks_exact(rt::METAL_INSTANCE_BYTES)
            .map(word64)
            .collect();
        assert_eq!(ids, [rid(A), rid(B), rid(A)]);
        let (_, image) = bridge.writes.iter().find(|(va, _)| *va == T).unwrap();
        let base = |i: usize| {
            let at = rt::INSTANCE_BASE + rt::INSTANCE_STRIDE * i + 60;
            u32::from_le_bytes(image[at..at + 4].try_into().unwrap())
        };
        assert_eq!(
            [base(0), base(1), base(2)],
            [(da >> 8) as u32, (db >> 8) as u32, (A >> 8) as u32]
        );
    }

    /// Each operation builds an object made as its own kind.
    fn assert_kinds(bridge: &Bridge) {
        for op in bridge.encodes.iter().flatten() {
            let (dst, kind) = match op {
                Op::BuildBlas { dst, .. } | Op::RefitBlas { dst, .. } => {
                    (dst, rt::as_kind::BLAS_TRIANGLES)
                }
                Op::BuildTlas { dst, .. } => (dst, rt::as_kind::TLAS_INDIRECT),
                Op::Split => continue,
            };
            assert_eq!(bridge.kinds.get(dst), Some(&kind), "{op:?}");
        }
    }

    /// #5981: a ring pass (BLAS A, BLAS B, split, TLAS T over both) the
    /// run took as built on the proxy's prediction. The daemon's answer
    /// settles it: `bug_early_publish` is publishing the prediction.
    fn async_pass(pad: u32) -> (RtState, Memory, Bridge) {
        let mut state = ready();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        let mut bridge = Bridge { pad, ..Bridge::default() };
        let report = state.run(1, &[bottom(A, 0), bottom(B, 0), top(T, TABLE, 2)], &mut bridge, &memory);
        assert_eq!((report.ops, report.failed_ops), (4, 0));
        (state, memory, bridge)
    }

    const RING_PAD: u32 = 5 << 2 | 2;

    #[test]
    fn a_short_answer_withdraws_what_the_prediction_promised() {
        let (mut state, memory, _) = async_pass(RING_PAD);
        assert_eq!(state.pending_ticket(), Some(metal_as_async::Ticket { ticket: 5, ring: true }));
        let answer = metal_as_async::Answer { done: 1, failed: true, standins: 1, missed: 0 };
        let (_, predicted, settled) = state.settle_async(Some(answer)).unwrap();
        assert_eq!((predicted, settled.keep), (4, 1));
        assert!(state.pending_ticket().is_none());
        assert!(state.registry.bottom(A).is_some());
        assert!(state.registry.get(B).is_none() && state.registry.get(T).is_none());
        // Nothing of B or T turns visible when the buffer completes.
        assert!(state.pending_visible.iter().all(|p| p.va == A || p.va == A + 0x8000), "{:?}", state.pending_visible.iter().map(|p| p.va).collect::<Vec<_>>());
        assert!(state.completed(1).is_empty(), "their objects wait for the next run's buffer");
        // The next run writes their stubs unbuilt and empties T's slot.
        let mut next = Bridge { next: 100, ..Bridge::default() };
        state.begin_frame();
        state.run(2, &[], &mut next, &memory);
        assert_eq!(stub_at(&next, B).slot, 0);
        assert_eq!(stub_at(&next, T).slot, rt::SLOT_OUT_OF_RANGE);
        assert_eq!((stub_at(&next, B).resource_id, stub_at(&next, T).resource_id), (0, 0));
        assert_eq!(next.slots, vec![(1, 0, vec![])]);
        assert_eq!(state.completed(2).len(), 2, "B's and T's objects");
    }

    #[test]
    fn an_unanswered_pass_keeps_nothing() {
        let (mut state, memory, _) = async_pass(RING_PAD);
        state.settle_async(None);
        assert!(state.registry.is_empty());
        assert!(state.pending_visible.is_empty());
        let mut next = Bridge { next: 100, ..Bridge::default() };
        state.begin_frame();
        state.run(2, &[], &mut next, &memory);
        for va in [A, B] {
            assert_eq!(stub_at(&next, va).resource_id, 0, "{va:#x}");
        }
        // A run before the answer was read settles it as unanswered.
        let (mut state, memory, _) = async_pass(RING_PAD);
        let mut next = Bridge { next: 100, ..Bridge::default() };
        state.begin_frame();
        state.run(2, &[], &mut next, &memory);
        assert!(state.registry.is_empty() && state.pending_ticket().is_none());
    }

    #[test]
    fn a_full_answer_or_a_shadow_pass_withdraws_nothing() {
        for (pad, done) in [(RING_PAD, 4), (5 << 2 | 1, 4), (5 << 2 | 1, 1)] {
            let (mut state, _, _) = async_pass(pad);
            let answer = metal_as_async::Answer { done, failed: done < 4, standins: 0, missed: 0 };
            let (ticket, _, settled) = state.settle_async(Some(answer)).unwrap();
            assert_eq!(settled.keep, 4);
            assert_eq!(settled.mismatch, !ticket.ring && done != 4);
            assert!(state.registry.get(T).is_some() && state.registry.get(B).is_some());
        }
        // The base's pad: nothing pending.
        let (state, _, _) = async_pass(0);
        assert!(state.pending_ticket().is_none());
    }

    #[test]
    fn a_sealed_pending_pass_withdraws_from_its_buffer() {
        let mut state = ready();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        let mut bridge = Bridge { pad: RING_PAD, ..Bridge::default() };
        state.run(UNSEALED, &[bottom(A, 0), top(T, TABLE, 1)], &mut bridge, &memory);
        state.seal(9);
        state.settle_async(Some(metal_as_async::Answer { done: 0, failed: true, standins: 1, missed: 0 }));
        assert!(state.pending_visible.is_empty());
        assert!(state.registry.is_empty());
    }

    /// P2-2: under `1` a top level's refit takes build-sized scratch (the
    /// daemon's stand-in for it is a full build); otherwise refit-sized.
    #[test]
    fn a_refit_takes_build_sized_scratch_for_its_standin() {
        let mut ends = Vec::new();
        for standin in [false, true] {
            let mut memory = Memory::default();
            memory.0.insert(TABLE, instance_table(&[A, B]));
            let frame = [bottom(A, build_flags::ALLOW_UPDATE), bottom(B, build_flags::ALLOW_UPDATE), top(T, TABLE, 2)];
            let mut state = ready().with_fast_as(FastAs::Strict).with_standin_scratch(standin);
            state.run(1, &frame, &mut Bridge::default(), &memory);
            let mut moved = instance_table(&[A, B]);
            moved[12..16].copy_from_slice(&5.0f32.to_le_bytes());
            memory.0.insert(TABLE, moved);
            state.begin_frame();
            let mut bridge = Bridge::default();
            let report = state.run(2, &[top(T, TABLE, 2)], &mut bridge, &memory);
            assert_eq!(report.refits, 1);
            let Op::BuildTlas { scratch, scratch_slot, .. } = top_op(&bridge) else { unreachable!() };
            // Where the slot's next range starts: past the refit's.
            let next = state.scratch[scratch_slot as usize].alloc(1, 1, 2).unwrap();
            ends.push(next - scratch);
        }
        // The mock's objects: build 2048 B, refit 512 B.
        assert_eq!(ends, [512, 2048]);
    }

    /// A withdrawal rewrites only what it withdrew: the kept bottom level's
    /// stub is not written again.
    #[test]
    fn a_kept_stub_is_not_rewritten() {
        let (mut state, memory, _) = async_pass(RING_PAD);
        let answer = metal_as_async::Answer { done: 1, failed: true, standins: 1, missed: 0 };
        state.settle_async(Some(answer)).unwrap();
        let mut next = Bridge { next: 100, ..Bridge::default() };
        state.begin_frame();
        state.run(2, &[], &mut next, &memory);
        assert!(next.writes.iter().all(|(va, _)| *va != A), "a kept bottom level's stub was rewritten");
        assert!(next.writes.iter().any(|(va, _)| *va == B));
    }

    /// The next run's own build of a withdrawn address comes after the late
    /// unbuilt stub, so title memory ends with the built one.
    #[test]
    fn a_rebuild_after_a_withdrawal_wins() {
        let (mut state, memory, _) = async_pass(RING_PAD);
        let answer = metal_as_async::Answer { done: 1, failed: true, standins: 1, missed: 0 };
        state.settle_async(Some(answer)).unwrap();
        let mut next = Bridge { next: 100, ..Bridge::default() };
        state.begin_frame();
        let report = state.run(2, &[bottom(B, 0)], &mut next, &memory);
        assert_eq!(report.failed_ops, 0);
        let n = next.writes.iter().filter(|(va, _)| *va == B).count();
        assert_eq!(n, 2, "the late stub and the rebuild both write B");
        assert_ne!(stub_at(&next, B).resource_id, 0, "the rebuilt bottom level reads as unbuilt");
    }

    /// Two phases: T reads B, then B is built again. A pass cut at that
    /// second build withdraws T too, though T's own op was encoded: it read
    /// the structure the failed op rebuilds.
    #[test]
    fn a_withdrawn_rebuild_takes_the_top_level_that_read_it() {
        let mut state = ready();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[B]));
        let mut bridge = Bridge { pad: RING_PAD, ..Bridge::default() };
        let report = state.run(1, &[bottom(B, 0), top(T, TABLE, 1), bottom(B, 0)], &mut bridge, &memory);
        assert_eq!(report.failed_ops, 0);
        let ops = bridge.encodes[0].clone();
        assert!(matches!(ops.last(), Some(Op::BuildBlas { .. })), "{ops:?}");
        let t_at = ops.iter().position(|op| matches!(op, Op::BuildTlas { .. })).unwrap();
        let done = ops.len() as u32 - 1;
        assert!(t_at < done as usize, "T is in the kept prefix");
        assert!(state.registry.get(T).is_some());
        let answer = metal_as_async::Answer { done, failed: true, standins: 0, missed: 0 };
        let (_, _, settled) = state.settle_async(Some(answer)).unwrap();
        assert_eq!(settled.keep, done);
        assert!(state.registry.get(B).is_none());
        assert!(state.registry.get(T).is_none(), "a top level over the withdrawn rebuild stays published");
        assert!(state.pending_visible.iter().all(|p| p.va != T));
    }

    /// The bridge's glue (`settle_pending`): a ticket is queried with its
    /// query pad, the answer settles the pass, the census and the drop
    /// gate count it, where it waited goes to its own column.
    #[test]
    fn settle_pending_queries_the_ticket_and_counts() {
        use metal_as_async::{CENSUS, Census, Wait, take_census};
        let _guard = metal_as_async::CENSUS_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = take_census();
        // Nothing pending: no query.
        let mut idle = ready();
        metal_as_async::settle_pending(&mut idle, Wait::Seal, |_| panic!("queried with nothing pending"));
        assert_eq!(take_census(), [0; CENSUS]);

        let (mut state, _, _) = async_pass(RING_PAD);
        let mut asked = Vec::new();
        // ANSWER | READY | FAILED, one stand-in made, one missed, done 1.
        let pad = 1 << 31 | 1 | 2 | 1 << 2 | 1 << 9;
        metal_as_async::settle_pending(&mut state, Wait::Seal, |q| {
            asked.push(q);
            (1, pad, 7)
        });
        assert_eq!(asked, [5 << 2 | metal_as_async::PAD_QUERY]);
        assert!(state.pending_ticket().is_none());
        assert!(state.registry.get(T).is_none() && state.registry.bottom(A).is_some());
        let got = take_census();
        assert_eq!(got[Census::Completed as usize], 1);
        assert_eq!(got[Census::Failed as usize], 1);
        assert_eq!((got[Census::Standins as usize], got[Census::Missed as usize]), (1, 1));
        assert_eq!(got[Census::Withdrawn as usize], 3);
        assert_eq!((got[Census::SealWaitUs as usize], got[Census::RunWaitUs as usize]), (7, 0));

        // Before a run, unanswered (pad 0): nothing kept, the wait in its column.
        let (mut state, _, _) = async_pass(RING_PAD);
        metal_as_async::settle_pending(&mut state, Wait::Run, |_| (4, 0, 9));
        assert!(state.registry.is_empty());
        let got = take_census();
        assert_eq!(got[Census::Completed as usize], 0);
        assert_eq!(got[Census::Withdrawn as usize], 4);
        assert_eq!((got[Census::SealWaitUs as usize], got[Census::RunWaitUs as usize]), (0, 9));
    }

    fn stub_at(bridge: &Bridge, va: u64) -> rt::Stub {
        let (_, image) = bridge.writes.iter().rev().find(|(w, _)| *w == va).unwrap();
        rt::read_stub(image).unwrap()
    }

    fn compact(dst: u64, src: u64) -> Command {
        Command::Copy(rt::Copy {
            dst,
            src,
            mode: rt::copy_mode::COMPACT,
        })
    }

    #[test]
    fn one_address_as_top_and_bottom_level_gets_an_object_of_each_kind() {
        let mut state = ready();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[B]));
        // In one run: a bottom level's shape key is no top level capacity.
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0), top(A, TABLE, 1)], &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![2]);
        assert_kinds(&bridge);
        assert_eq!(state.registry.get(A).unwrap().kind, Kind::Top);

        // Across runs: a bottom level bound at T, then a top level there
        // and the bottom level again in one run. The second is not "bound":
        // by then T holds the run's top level.
        let mut bridge = Bridge {
            next: 50,
            ..Bridge::default()
        };
        state.begin_frame();
        state.run(2, &[bottom(T, 0)], &mut bridge, &memory);
        let blas = state.registry.get(T).unwrap().object;
        let mut bridge = Bridge {
            next: 100,
            ..Bridge::default()
        };
        state.begin_frame();
        let report = state.run(
            3,
            &[top(T, TABLE, 1), bottom(T, 0)],
            &mut bridge,
            &memory,
        );
        assert_eq!(bridge.prepares, vec![2], "a fresh object for each");
        assert_kinds(&bridge);
        assert_eq!(report.deferred, 0);
        let entry = state.registry.get(T).unwrap();
        assert_eq!(entry.kind, Kind::Bottom);
        assert_ne!(entry.object, blas);
        assert!(state.tops.get(&T).is_none(), "no top level's nodes left");

        // A bound bottom level is never handed to a top level's build.
        let mut bridge = Bridge {
            next: 200,
            room: Some(0),
            ..Bridge::default()
        };
        state.begin_frame();
        let report = state.run(4, &[top(T, TABLE, 1)], &mut bridge, &memory);
        assert!(bridge.encodes.is_empty());
        assert_eq!(report.deferred, 1);
        assert_eq!(stub_at(&bridge, T).resource_id, 0);
    }

    #[test]
    fn what_an_encode_did_not_take_is_deferred() {
        let mut state = ready();
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        // BLAS A, BLAS B, split, TLAS T: the bridge takes only the first.
        let mut bridge = Bridge {
            encodes_at_most: Some(1),
            ..Bridge::default()
        };
        let report = state.run(
            1,
            &[bottom(A, 0), bottom(B, 0), top(T, TABLE, 2)],
            &mut bridge,
            &memory,
        );
        assert_eq!(report.ops, 4);
        assert_eq!((report.failed_ops, report.deferred), (2, 2));
        assert!(state.registry.bottom(A).is_some());
        assert!(state.registry.get(B).is_none() && state.registry.get(T).is_none());
        for (va, slot) in [(B, 0), (T, rt::SLOT_OUT_OF_RANGE)] {
            let stub = stub_at(&bridge, va);
            assert_eq!((stub.slot, stub.resource_id), (slot, 0), "{va:#x}");
        }
        assert_eq!(stub_at(&bridge, B).elements, 2, "the header keeps its count");
        assert!(
            bridge
                .writes
                .contains(&(B + 0x8000, 1024u64.to_le_bytes().to_vec())),
            "the postbuild answer still"
        );
        assert_eq!(bridge.slots, vec![(1, 0, vec![])], "the slot names nothing");
        assert_eq!(state.completed(1).len(), 2, "B's and T's objects");

        // The next top level does not name B's object.
        let mut bridge = Bridge {
            next: 50,
            ..Bridge::default()
        };
        state.begin_frame();
        let report = state.run(2, &[top(T, TABLE, 2)], &mut bridge, &memory);
        assert_eq!(report.missing_bottom, 1);
        let (_, metal) = &bridge.uploads[0];
        assert_eq!(u64::from_le_bytes(metal[72 + 64..72 + 72].try_into().unwrap()), 0);

        // A top level encoded before a failed rebuild of what it read goes
        // too: its bottom level's object is released after this buffer.
        let mut state = ready();
        memory.0.insert(TABLE, instance_table(&[A]));
        let mut bridge = Bridge {
            encodes_at_most: Some(3),
            ..Bridge::default()
        };
        let report = state.run(
            1,
            &[bottom(A, 0), top(T, TABLE, 1), bottom(A, 0)],
            &mut bridge,
            &memory,
        );
        use rt::op_type::*;
        let codes: Vec<u16> = bridge.encodes[0].iter().map(Op::code).collect();
        assert_eq!(codes, [BUILD_BLAS, SPLIT, BUILD_TLAS, SPLIT, BUILD_BLAS]);
        assert_eq!(report.failed_ops, 1);
        assert!(state.registry.is_empty());
        assert_eq!(stub_at(&bridge, T).slot, rt::SLOT_OUT_OF_RANGE);
        assert_eq!(bridge.slots, vec![(1, 0, vec![])]);
    }

    #[test]
    fn rebuilding_a_compacted_source_leaves_the_copy_alone() {
        let dst = 0x4_0000_0000u64;
        let memory = Memory::default();
        for same_run in [false, true] {
            let mut state = ready();
            let mut bridge = Bridge::default();
            state.run(1, &[bottom(A, build_flags::ALLOW_UPDATE)], &mut bridge, &memory);
            let shared = state.registry.get(A).unwrap().clone();
            let refit = match bottom(A, build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE) {
                Command::Build(b) => Command::Build(Build { source: A, ..b }),
                c => c,
            };
            let mut bridge = Bridge {
                next: 10,
                ..Bridge::default()
            };
            state.begin_frame();
            if same_run {
                state.run(2, &[compact(dst, A), refit], &mut bridge, &memory);
            } else {
                state.run(2, &[compact(dst, A)], &mut bridge, &memory);
                assert_eq!(state.registry.refs(shared.object), 2);
                state.run(3, &[refit], &mut bridge, &memory);
            }
            assert_eq!(bridge.prepares, vec![1], "a new object for A");
            let ops: Vec<&Op> = bridge.encodes.iter().flatten().collect();
            let [Op::RefitBlas { dst: built, src, .. }] = ops[..] else {
                panic!("{ops:?}")
            };
            assert_ne!(*built, shared.object, "the copy's object is not written");
            assert_eq!(*src, shared.object, "refit from it, into the new one");
            let copy = state.registry.get(dst).unwrap();
            assert_eq!(
                (copy.object, copy.resource_id),
                (shared.object, shared.resource_id)
            );
            assert_eq!(state.registry.refs(shared.object), 1);
            assert_eq!(state.registry.get(A).unwrap().object, *built);
            assert!(state.registry.take_retired().is_empty());
        }
    }

    #[test]
    fn a_deferred_build_does_not_bring_its_object_back() {
        // Scratch too small for any build: each is deferred once bound.
        let mut pool = HeapPool::new(256 << 20, 1 << 30);
        pool.grow(&mut Worker);
        let mut state = RtState::new(pool, 3 << 10, 3 << 20, Compact::Min, 4);
        state.begin_frame();
        let mut bridge = Bridge::default();
        let memory = Memory::default();
        let report = state.run(1, &[bottom(A, 0), bottom(A, 0)], &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![1], "one object for the address");
        assert_eq!(report.deferred, 2);
        assert!(state.registry.is_empty() && state.registry.objects() == 0);
        assert!(state.registry.is_dead(1), "retired, waiting for its buffer");
        assert_eq!(stub_at(&bridge, A).resource_id, 0);
        // A later run at the address makes a new object; the retired one
        // is released once, after its command buffer.
        state.begin_frame();
        let mut bridge = Bridge {
            next: 1,
            ..Bridge::default()
        };
        state.run(2, &[bottom(A, 0)], &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![1]);
        let gone = state.completed(2);
        assert_eq!(gone.iter().filter(|r| r.object == 1).count(), 1);
        for r in gone {
            state.released(r.object, r.heap, r.heap_size);
        }
        assert!(!state.registry.is_dead(1));
    }

    /// A1: a build with another usage never reuses an object made for the
    /// first one, in one run or across runs; a refit needs an object made
    /// with `Refit`.
    #[test]
    fn usage_is_part_of_the_shape() {
        let mut state = ready();
        let memory = Memory::default();
        let mut bridge = Bridge::default();
        state.run(
            1,
            &[bottom(A, build_flags::ALLOW_UPDATE), bottom(A, 0)],
            &mut bridge,
            &memory,
        );
        assert_eq!(bridge.prepares, vec![2], "one object per usage");
        let first = state.registry.get(A).unwrap().clone();
        assert!(!first.refit);

        // Next run: the bound object (made without Refit) is not refit, and
        // a build that asks for Refit gets an object of its own.
        let mut bridge = Bridge {
            next: 10,
            ..Bridge::default()
        };
        state.begin_frame();
        let refit = match bottom(A, build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE) {
            Command::Build(b) => Command::Build(Build { source: A, ..b }),
            c => c,
        };
        state.run(2, &[refit], &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![1], "not Target::Bound");
        let ops: Vec<&Op> = bridge.encodes.iter().flatten().collect();
        assert!(matches!(ops[..], [Op::BuildBlas { usage: rt::usage::REFIT, .. }]), "{ops:?}");
        assert_ne!(state.registry.get(A).unwrap().object, first.object);

        // Top levels: the same instances with another usage.
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        let mut fast = top(T, TABLE, 1);
        if let Command::Build(b) = &mut fast {
            b.flags = build_flags::ALLOW_UPDATE;
        }
        let mut bridge = Bridge {
            next: 20,
            ..Bridge::default()
        };
        state.begin_frame();
        state.run(3, &[top(T, TABLE, 1), fast.clone()], &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![2], "in one run");
        let mut bridge = Bridge {
            next: 30,
            ..Bridge::default()
        };
        state.begin_frame();
        state.run(4, &[fast], &mut bridge, &memory);
        assert!(bridge.prepares.is_empty(), "the same usage is bound");
        let mut bridge = Bridge {
            next: 40,
            ..Bridge::default()
        };
        state.begin_frame();
        state.run(5, &[top(T, TABLE, 1)], &mut bridge, &memory);
        assert_eq!(bridge.prepares, vec![1], "across runs");
        assert_kinds(&bridge);
    }

    /// A2: what a run took with [`UNSEALED`] (ring ranges, retired objects,
    /// stubs on their way) waits for the serial its command buffer gets.
    #[test]
    fn nothing_retires_before_its_seal() {
        let mut state = ready();
        let memory = Memory::default();
        let mut bridge = Bridge::default();
        state.run(UNSEALED, &[bottom(A, 0)], &mut bridge, &memory);
        // A rebuild with another shape retires the first object.
        let other = bottom(A, build_flags::PREFER_FAST_BUILD);
        let first = state.registry.get(A).unwrap().object;
        state.run(UNSEALED, &[other], &mut bridge, &memory);
        assert!(state.retiring());
        assert!(state.completed(1_000).is_empty(), "not before its seal");
        assert!(!state.registry.get(A).unwrap().stub_visible);
        state.seal(12);
        assert!(state.completed(11).is_empty());
        let gone = state.completed(12);
        assert_eq!(gone.iter().map(|r| r.object).collect::<Vec<_>>(), [first]);
        assert!(state.registry.get(A).unwrap().stub_visible);
        assert!(!state.retiring());
        // The rings: the partition of those runs is free again.
        for _ in 0..RING_FRAMES {
            assert!(state.scratch[0].begin_frame() && state.staging.begin_frame());
        }
    }

    #[test]
    fn zombie_blas_counts_against_heap_until_its_last_tlas_pin_drops() {
        use super::super::metal_rt_bridge::Pins;
        let mut pool = HeapPool::new(2 * 8192, 4 * 8192);
        pool.grow(&mut Worker);
        let mut state = RtState::new(pool, 3 << 20, 3 << 20, Compact::Min, 4);
        state.begin_frame();
        let mut mem = Memory::default();
        mem.0.insert(TABLE, instance_table(&[A]));
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0), top(T, TABLE, 1)], &mut bridge, &mem);
        let top = state.registry.get(T).unwrap().object;
        let blas = state.registry.get(A).unwrap().object;
        let mut pins = Pins::default();
        pins.built_top(top, vec![blas], 1);
        state.completed(1);
        mem.0.insert(T, rt::header_image(&rt::Stub::default()).to_vec());
        assert_eq!(state.sweep(2, &mem), 1);
        let gone = state.completed(2);
        assert_eq!(gone.len(), 1);
        let r = gone[0];
        assert_eq!(r.object, blas);
        assert!(!pins.retired(blas));
        assert!(state.registry.is_dead(blas));
        assert_eq!(state.pool.used(), 2 * 8192);
        assert!(state.pool.wants_heap());
        pins.built_top(top, vec![], 3);
        assert!(pins.completed(2).is_empty());
        assert_eq!(pins.completed(3), [blas]);
        state.released(blas, r.heap, r.heap_size);
        assert_eq!(state.pool.used(), 8192);
        assert!(!state.registry.is_dead(blas));
        assert!(!state.pool.wants_heap());
        assert!(pins.completed(4).is_empty());
    }

    #[test]
    fn blas_metadata_survives_compaction_aliases_and_rebuilds() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let mem = Memory::default();
        let Command::Build(mut build) = bottom(A, 0) else { unreachable!() };
        let Inputs::Geometry(ref mut g) = build.inputs else { unreachable!() };
        let triangle = g[0];
        g.resize(641, triangle);
        for (i, geom) in g.iter_mut().enumerate() {
            geom.flags = i as u32 % 4;
        }
        build.rehydrate = true;
        let report = state.run(1, &[Command::Build(build), compact(B, A), compact(C, B), bottom(A, 0)], &mut bridge, &mem);
        assert_eq!((report.deferred, report.copies, report.truncated_copies), (0, 2, 0));
        for (va, mark) in [(A, 0x8002_0006u32), (B, 0x8006_0006), (C, 0x8006_0006)] {
            let image = &bridge.writes.iter().find(|w| w.0 == va).unwrap().1;
            assert_eq!(image[..4], mark.to_le_bytes());
            assert_eq!(image[4..8], ((image.len() / 64 - 1) as u32).to_le_bytes());
            assert_eq!(image[52..56], 0x180u32.to_le_bytes());
            for i in 0..641 {
                assert_eq!(image[0x180 + i], (i % 4) as u8);
            }
        }
        assert!(bridge.writes.contains(&(A + 0x8000, 2048u64.to_le_bytes().to_vec())));
        assert_eq!(state.registry.get(B).unwrap().geometry_flags.len(), 641);
        let rebuilt = &bridge.writes.iter().rfind(|w| w.0 == A).unwrap().1;
        assert_eq!(rebuilt[..4], 0x8000_0006u32.to_le_bytes());
        assert_eq!(rebuilt[0x180..0x182], [1, 0]);

        // Another recorded list anticipated a 1-KiB source at B. The
        // actual 641-geometry BLAS cannot be published through that window.
        bridge.image_room = Some((A, 1024));
        let refused = state.run(2, &[compact(A, B)], &mut bridge, &mem);
        assert_eq!((refused.refused_writes, refused.stub_copies), (1, 1));
        assert!(state.registry.bottom(A).is_none());
        assert_eq!(stub_at(&bridge, A).resource_id, 0);
    }

    #[test]
    fn changing_geometry_opacity_rebuilds_instead_of_refitting_old_flags() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let mem = Memory::default();
        state.run(1, &[bottom(A, build_flags::ALLOW_UPDATE)], &mut bridge, &mem);
        let original = state.registry.bottom(A).unwrap().object;
        let Command::Build(mut update) = bottom(A, build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE)
            else { unreachable!() };
        let Inputs::Geometry(ref mut g) = update.inputs else { unreachable!() };
        g[0].flags = 0;
        let report = state.run(2, &[Command::Build(update)], &mut bridge, &mem);
        assert_eq!((report.builds, report.refits), (1, 0));
        assert_ne!(state.registry.bottom(A).unwrap().object, original);
        let Op::BuildBlas { geometries, .. } = &bridge.encodes[1][0] else { panic!() };
        assert!(!geometries[0].opaque);
        let image = &bridge.writes.iter().rfind(|w| w.0 == A).unwrap().1;
        assert_eq!(image[0x180], 0);
    }

    /// `VICTORY_RT_REFIT_AS_REBUILD`: a refittable update is a build (and
    /// counted) under `1` and `vf6` (the fixture's geometry is Float3), a
    /// refit as made.
    #[test]
    fn refit_as_rebuild_builds_the_update_afresh() {
        use crate::rt_xbox_decode::RefitAsRebuild;
        for (mode, want) in [(RefitAsRebuild::Off, (0, 1, 0)), (RefitAsRebuild::All, (1, 0, 1)), (RefitAsRebuild::Vf6, (1, 0, 1))] {
            let mut state = ready().with_refit_as_rebuild(mode);
            let mut bridge = Bridge::default();
            let mem = Memory::default();
            state.run(1, &[bottom(A, build_flags::ALLOW_UPDATE)], &mut bridge, &mem);
            let update = bottom(A, build_flags::ALLOW_UPDATE | build_flags::PERFORM_UPDATE);
            let report = state.run(2, &[update], &mut bridge, &mem);
            assert_eq!((report.builds, report.refits, report.refit_rebuilds), want, "{mode:?}");
        }
    }

    #[test]
    fn too_many_empty_geometries_leave_a_bounded_unbuilt_stub() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let Command::Build(mut build) = bottom(A, 0) else { unreachable!() };
        let Inputs::Geometry(ref mut g) = build.inputs else { unreachable!() };
        *g = vec![g[1]; 641];
        let report = state.run(1, &[Command::Build(build)], &mut bridge, &Memory::default());
        assert_eq!((report.deferred, report.refused_writes, report.encodes), (1, 1, 0));
        assert!(state.registry.bottom(A).is_none());
        assert_eq!(stub_at(&bridge, A).resource_id, 0);
        assert_eq!(bridge.writes[0].1.len(), rt::INSTANCE_BASE);
    }

    #[test]
    fn a_compacting_copy_writes_no_more_than_the_compacted_size() {
        let mut state = ready();
        let mut bridge = Bridge::default();
        let mut memory = Memory::default();
        let six = [A, B, C, A, B, C];
        memory.0.insert(TABLE, instance_table(&six));
        let dst = 0x4_0000_0000u64;
        // A structure the title packed right after the copy's 1 KiB.
        let next = dst + 1024;
        state.run(
            1,
            &[bottom(A, 0), bottom(B, 0), bottom(C, 0), bottom(next, 0), top(T, TABLE, 6)],
            &mut bridge,
            &memory,
        );
        assert!(rt::image_len(Kind::Top, 6) > 1024);
        let mut bridge = Bridge::default();
        let report = state.run(2, &[compact(dst, T)], &mut bridge, &memory);
        assert_eq!((report.copies, report.truncated_copies), (1, 1));
        let (va, image) = &bridge.writes[0];
        assert_eq!(*va, dst);
        assert!(image.len() <= 1024, "{} bytes", image.len());
        assert_eq!(image.len(), rt::INSTANCE_BASE + 5 * rt::INSTANCE_STRIDE);
        let stub = rt::read_stub(image).unwrap();
        assert_eq!((stub.instances, stub.elements), (5, 6));
        assert!(state.registry.get(dst).unwrap().extent <= 1024);
        assert!(state.registry.get(next).is_some(), "its neighbour stays");
        assert_eq!(bridge.slots[0].2.len(), 6, "the slot has all contributions");

        // T becomes a bottom level: a copy of it carries no top level's nodes.
        let mut bridge = Bridge {
            next: 100,
            ..Bridge::default()
        };
        state.begin_frame();
        let dst2 = 0x5_0000_0000u64;
        state.run(3, &[bottom(T, 0), compact(dst2, T)], &mut bridge, &memory);
        let (_, image) = bridge.writes.iter().find(|(va, _)| *va == dst2).unwrap();
        assert_eq!(image.len() as u64, rt::image_len(Kind::Bottom, 2));
        assert_eq!(&image[rt::INSTANCE_BASE..rt::INSTANCE_BASE + 2], &[1, 0]);
        assert!(!state.tops.contains_key(&T) && !state.tops.contains_key(&dst2));

        // A source with nothing native: the copy gets a slot-0 stub.
        let mut bridge = Bridge::default();
        let dst3 = 0x6_0000_0000u64;
        let report = state.run(4, &[compact(dst3, 0x7_0000_0000)], &mut bridge, &memory);
        assert_eq!((report.copies, report.stub_copies), (0, 1));
        assert_eq!(bridge.writes.len(), 1);
        let stub = stub_at(&bridge, dst3);
        assert_eq!((stub.slot, stub.resource_id), (0, 0));
        assert!(state.registry.get(dst3).is_none());
    }

    #[test]
    fn fast_as_parses_with_strict_by_default() {
        assert_eq!(FastAs::parse(None), FastAs::Strict);
        assert_eq!(FastAs::parse(Some("1")), FastAs::Strict);
        assert_eq!(FastAs::parse(Some(" 0 ")), FastAs::Off);
        assert_eq!(FastAs::parse(Some("moving")), FastAs::Moving);
        assert_eq!(FastAs::parse(Some("yes")), FastAs::Strict);
    }

    /// The usage of each bottom-level build of the last encode.
    fn bottom_usages(bridge: &Bridge) -> Vec<u16> {
        bridge.encodes.last().unwrap().iter().filter_map(|op| match op {
            Op::BuildBlas { usage, .. } => Some(*usage),
            _ => None,
        }).collect()
    }

    /// The last encode's top-level operation.
    fn top_op(bridge: &Bridge) -> Op {
        bridge.encodes.last().unwrap().iter().find(|op| matches!(op, Op::BuildTlas { .. })).cloned().unwrap()
    }

    #[test]
    fn fast_as_prefers_fast_intersection_for_static_bottom_levels_only() {
        use rt::usage::{FAST_BUILD, FAST_TRACE, REFIT};
        const D: u64 = 0x1_0003_0000;
        let memory = Memory::default();
        let mut state = ready().with_fast_as(FastAs::Strict);
        let mut bridge = Bridge::default();
        let frame = [
            bottom(A, 0),
            bottom(B, build_flags::ALLOW_UPDATE),
            bottom(C, build_flags::PREFER_FAST_BUILD),
            bottom(A, 0),
        ];
        let report = state.run(1, &frame, &mut bridge, &memory);
        assert_eq!((report.builds, report.deferred), (4, 0));
        // A once is static; B and C ask updates or a fast build; A built
        // again in the same run is not static.
        assert_eq!(bottom_usages(&bridge), [FAST_TRACE, REFIT, FAST_BUILD, 0]);

        // Next frame: A was built before; D is new.
        state.begin_frame();
        let mut bridge = Bridge { next: 50, ..Bridge::default() };
        state.run(2, &[bottom(A, 0), bottom(D, 0)], &mut bridge, &memory);
        assert_eq!(bottom_usages(&bridge), [0, FAST_TRACE]);

        // Off: as the title asks.
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0), bottom(B, build_flags::ALLOW_UPDATE)], &mut bridge, &memory);
        assert_eq!(bottom_usages(&bridge), [0, REFIT]);
    }

    #[test]
    fn fast_as_refits_a_top_level_whose_instances_only_moved() {
        use rt::usage::{FAST_BUILD, FAST_TRACE, REFIT};
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        let frame = [
            bottom(A, build_flags::ALLOW_UPDATE),
            bottom(B, build_flags::ALLOW_UPDATE),
            top(T, TABLE, 2),
        ];
        let moved = |x: f32| {
            let mut table = instance_table(&[A, B]);
            // The first instance's row 0, column 3: its x translation.
            table[12..16].copy_from_slice(&x.to_le_bytes());
            table
        };
        for mode in [FastAs::Strict, FastAs::Moving] {
            let mut state = ready().with_fast_as(mode);
            let mut bridge = Bridge::default();
            memory.0.insert(TABLE, instance_table(&[A, B]));
            let report = state.run(1, &frame, &mut bridge, &memory);
            assert_eq!((report.builds, report.refits), (3, 0), "{mode:?}");
            let Op::BuildTlas { usage, refit, .. } = top_op(&bridge) else { unreachable!() };
            assert_eq!((usage, refit), (REFIT | FAST_BUILD | FAST_TRACE, false), "made refittable");

            // Only a transform moved: a refit in place, on refit scratch.
            memory.0.insert(TABLE, moved(5.0));
            state.begin_frame();
            let mut bridge = Bridge::default();
            let report = state.run(2, &[top(T, TABLE, 2)], &mut bridge, &memory);
            assert_eq!((report.builds, report.refits, report.made), (0, 1, 0), "{mode:?}");
            let Op::BuildTlas { dst, refit, .. } = top_op(&bridge) else { unreachable!() };
            assert!(refit);
            assert_eq!(dst, state.registry.get(T).unwrap().object, "in place");
            assert!(bridge.encodes[0].iter().all(|op| op.code() != rt::op_type::BUILD_TLAS));
            assert!(bridge.encodes[0].iter().any(|op| op.code() == rt::op_type::REFIT_TLAS));

            // B rebuilt in place (its generation moves): Strict builds the
            // top level again, Moving refits it.
            state.begin_frame();
            let mut bridge = Bridge::default();
            let report = state.run(3, &[bottom(B, build_flags::ALLOW_UPDATE), top(T, TABLE, 2)], &mut bridge, &memory);
            let expected = if mode == FastAs::Strict { (2, 0) } else { (1, 1) };
            assert_eq!((report.builds, report.refits), expected, "{mode:?}");

            // A mask changed: built again.
            let mut masked = moved(5.0);
            masked[rt::INSTANCE_DESC_BYTES + 51] = 0x0f;
            memory.0.insert(TABLE, masked);
            state.begin_frame();
            let mut bridge = Bridge::default();
            let report = state.run(4, &[top(T, TABLE, 2)], &mut bridge, &memory);
            assert_eq!((report.builds, report.refits), (1, 0), "{mode:?}");

            // Fewer instances: built again.
            state.begin_frame();
            let mut bridge = Bridge::default();
            let report = state.run(5, &[top(T, TABLE, 1)], &mut bridge, &memory);
            assert_eq!((report.builds, report.refits), (1, 0), "{mode:?}");

            // Refits in a row up to the limit, then a full build.
            for k in 0..=TOP_REFITS_BEFORE_BUILD {
                memory.0.insert(TABLE, moved(10.0 + k as f32));
                state.begin_frame();
                let mut bridge = Bridge::default();
                let report = state.run(6 + u64::from(k), &[top(T, TABLE, 1)], &mut bridge, &memory);
                let expected = if k < TOP_REFITS_BEFORE_BUILD { (0, 1) } else { (1, 0) };
                assert_eq!((report.builds, report.refits), expected, "{mode:?} {k}");
            }
        }

        // Off: every top level built, as the title asks.
        let mut state = ready();
        let mut bridge = Bridge::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        state.run(1, &frame, &mut bridge, &memory);
        let Op::BuildTlas { usage, .. } = top_op(&bridge) else { unreachable!() };
        assert_eq!(usage, FAST_BUILD | FAST_TRACE);
        memory.0.insert(TABLE, moved(5.0));
        state.begin_frame();
        let mut bridge = Bridge::default();
        let report = state.run(2, &[top(T, TABLE, 2)], &mut bridge, &memory);
        assert_eq!((report.builds, report.refits), (1, 0));
    }

    #[test]
    fn fast_trace_parses_one_only() {
        assert_eq!(FastTrace::parse(None), FastTrace(false));
        assert_eq!(FastTrace::parse(Some("1")), FastTrace(true));
        assert_eq!(FastTrace::parse(Some(" 1 ")), FastTrace(true));
        for off in ["", "0", "yes", "true", "2"] {
            assert_eq!(FastTrace::parse(Some(off)), FastTrace(false), "{off:?}");
        }
    }

    #[test]
    fn fast_trace_prefers_fast_intersection_for_every_bottom_level_without_updates() {
        use rt::usage::{FAST_BUILD, FAST_TRACE, REFIT};
        let memory = Memory::default();
        let frame = [
            bottom(A, 0),
            bottom(B, build_flags::ALLOW_UPDATE),
            bottom(C, build_flags::PREFER_FAST_BUILD),
            bottom(A, 0),
        ];
        for fast_as in [FastAs::Off, FastAs::Strict, FastAs::Moving] {
            let mut state = ready().with_fast_as(fast_as).with_fast_trace(FastTrace(true));
            let mut bridge = Bridge::default();
            let report = state.run(1, &frame, &mut bridge, &memory);
            assert_eq!((report.builds, report.deferred), (4, 0), "{fast_as:?}");
            // A built twice in the run and C's fast build hint trace fast
            // too; B, which the title refits, keeps its usage.
            assert_eq!(bottom_usages(&bridge), [FAST_TRACE, REFIT, FAST_TRACE, FAST_TRACE], "{fast_as:?}");

            // Next frame: A built again at its address still traces fast;
            // updates with a fast build keep the title's usage.
            state.begin_frame();
            let mut bridge = Bridge { next: 50, ..Bridge::default() };
            let update_fast = build_flags::ALLOW_UPDATE | build_flags::PREFER_FAST_BUILD;
            state.run(2, &[bottom(A, 0), bottom(B, update_fast)], &mut bridge, &memory);
            assert_eq!(bottom_usages(&bridge), [FAST_TRACE, REFIT | FAST_BUILD], "{fast_as:?}");
        }
        // Off (the default): FastAs alone, as before.
        let mut state = ready().with_fast_as(FastAs::Strict).with_fast_trace(FastTrace(false));
        let mut bridge = Bridge::default();
        state.run(1, &frame, &mut bridge, &memory);
        assert_eq!(bottom_usages(&bridge), [FAST_TRACE, REFIT, FAST_BUILD, 0]);
    }

    #[test]
    fn fast_trace_builds_a_moving_top_level_after_four_refits() {
        let mut memory = Memory::default();
        let moved = |x: f32| {
            let mut table = instance_table(&[A, B]);
            table[12..16].copy_from_slice(&x.to_le_bytes());
            table
        };
        let frame = [
            bottom(A, build_flags::ALLOW_UPDATE),
            bottom(B, build_flags::ALLOW_UPDATE),
            top(T, TABLE, 2),
        ];
        for (fast_trace, limit) in [(true, FAST_TRACE_TOP_REFITS), (false, TOP_REFITS_BEFORE_BUILD)] {
            let mut state = ready().with_fast_as(FastAs::Strict).with_fast_trace(FastTrace(fast_trace));
            assert_eq!(state.top_refits_before_build(), limit);
            let mut bridge = Bridge::default();
            memory.0.insert(TABLE, instance_table(&[A, B]));
            let report = state.run(1, &frame, &mut bridge, &memory);
            assert_eq!((report.builds, report.refits), (3, 0), "{fast_trace}");
            // `limit` refits in a row, a full build, then refits again.
            for k in 0..=limit + 1 {
                memory.0.insert(TABLE, moved(1.0 + k as f32));
                state.begin_frame();
                let mut bridge = Bridge::default();
                let report = state.run(2 + u64::from(k), &[top(T, TABLE, 2)], &mut bridge, &memory);
                let expected = if k == limit { (1, 0) } else { (0, 1) };
                assert_eq!((report.builds, report.refits), expected, "{fast_trace} {k}");
            }
        }
        assert_eq!(FAST_TRACE_TOP_REFITS, 4);
    }

    /// W12-291b F1 (Probe A): title reuses the memory of 8 live TLASes
    /// (overwriting their canaries) and builds 8 new TLASes at other addresses
    /// on the very next frame under `VICTORY_METAL_RT_SUBMIT_FAST=1`.
    /// `should_sweep_for_run` must force an immediate sweep so all 8 new
    /// TLASes receive valid slots `1..=8` with `slot_overflows == 0` (zero
    /// `SLOT_OUT_OF_RANGE`).
    #[test]
    fn rt_submit_fast_probe_a_tlas_slot_turnover_zero_overflows() {
        use std::collections::HashSet;

        use super::super::metal_rt_bridge::should_sweep_for_run;

        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A]));
        let mut state = ready();
        let mut bridge = Bridge::default();

        // Build 1 BLAS + 8 TLASes occupying all 8 TLAS slots (1..=8).
        let old_addrs: Vec<u64> = (0..rt::TLAS_SLOTS as u64).map(|i| T + i * 0x1_0000).collect();
        let mut frame1 = vec![bottom(A, 0)];
        frame1.extend(old_addrs.iter().map(|&va| top(va, TABLE, 1)));
        state.run(1, &frame1, &mut bridge, &memory);
        state.completed(1);
        assert!(!state.registry.has_free_tlas_slot(), "all 8 TLAS slots must be occupied");
        assert_eq!(state.registry.slot_overflows, 0);

        // Title reuses the memory of all 8 old TLASes (canaries overwritten;
        // BLAS A remains intact with its valid stub header).
        memory.0.insert(A, rt::header_image(&rt::Stub::default()).to_vec());
        for &va in &old_addrs {
            memory.0.insert(va, vec![0xDE, 0xAD, 0xBE, 0xEF]);
        }

        // Next frame (frames_since_sweep = 1 < RT_SWEEP_INTERVAL_FRAMES) under
        // RT_SUBMIT_FAST=1: build 8 new TLASes at different addresses.
        let new_addrs: Vec<u64> = (0..rt::TLAS_SLOTS as u64).map(|i| T + (8 + i) * 0x1_0000).collect();
        let frame2: Vec<Command> = new_addrs.iter().map(|&va| top(va, TABLE, 1)).collect();
        assert!(
            should_sweep_for_run(true, 1, &state, &frame2),
            "RT_SUBMIT_FAST=1 must sweep immediately when all TLAS slots are full or new TLASes are built"
        );
        let dropped = state.sweep(2, &memory);
        assert_eq!(dropped, rt::TLAS_SLOTS, "all 8 overwritten TLASes must be swept");
        assert!(state.registry.has_free_tlas_slot());

        state.begin_frame();
        let mut bridge2 = Bridge { next: 100, ..Bridge::default() };
        state.run(2, &frame2, &mut bridge2, &memory);
        assert_eq!(state.registry.slot_overflows, 0, "must have zero SLOT_OUT_OF_RANGE overflows");

        let mut assigned_slots = HashSet::new();
        for &va in &new_addrs {
            let entry = state.registry.get(va).expect("new TLAS registered");
            assert!(
                (1..=rt::TLAS_SLOTS as u8).contains(&entry.slot),
                "TLAS at {va:#x} got invalid slot {}",
                entry.slot
            );
            assert!(assigned_slots.insert(entry.slot), "duplicate TLAS slot {}", entry.slot);
        }
        assert_eq!(assigned_slots.len(), rt::TLAS_SLOTS);
    }

    /// W12-291b F2 (Probe B): RT heap pool is at cap (`total + chunk > cap`)
    /// and its sole heap is full (`wants_heap() == false`), while a dead BLAS's
    /// canary has been overwritten. Under `VICTORY_METAL_RT_SUBMIT_FAST=1`,
    /// `should_sweep_for_run` must still trigger an immediate sweep so the dead
    /// BLAS is reclaimed and the next build succeeds (`made == 1`, `deferred == 0`).
    #[test]
    fn rt_submit_fast_probe_b_pool_at_cap_sweeps_and_reclaims() {
        use super::super::metal_rt_bridge::should_sweep_for_run;

        // Pool at cap: 1 heap of 8192 B, cap = 8192 B (total + chunk > cap).
        let mut pool = HeapPool::new(8192, 8192);
        assert!(pool.grow(&mut Worker));
        let mut state = RtState::new(pool, 3 << 20, 3 << 20, Compact::Min, 4);
        state.begin_frame();

        let mut memory = Memory::default();
        let mut bridge = Bridge::default();
        let r1 = state.run(1, &[bottom(A, 0)], &mut bridge, &memory);
        assert_eq!((r1.made, r1.deferred), (1, 0));
        state.completed(1);

        // Simulate the heap being full/starved at cap (e.g., an attempted build
        // did not fit, marking the heap full and pool starved, while wants_heap()
        // is false because total + chunk > cap).
        let heap_handle = state.pool.current().expect("single heap present");
        state.pool.placed(heap_handle, 0, 0, 1);
        assert!(!state.pool.wants_heap(), "pool at cap must report wants_heap() == false");
        assert!(state.pool.current().is_none(), "full heap leaves no current() heap");
        assert!(state.pool.is_starved_or_near_full());

        // Overwrite dead BLAS A's canary in title memory.
        memory.0.insert(A, vec![0xBA, 0xAD, 0xF0, 0x0D]);

        // Next frame (frames_since_sweep = 1) under RT_SUBMIT_FAST=1:
        let next_build = [bottom(B, 0)];
        assert!(
            should_sweep_for_run(true, 1, &state, &next_build),
            "RT_SUBMIT_FAST=1 must sweep immediately when pool is at cap and starved/full"
        );
        assert_eq!(state.sweep(2, &memory), 1, "dead BLAS A must be swept immediately");
        for retired in state.completed(2) {
            state.released(retired.object, retired.heap, retired.heap_size);
        }
        assert!(state.pool.current().is_some(), "reclaimed heap must accept new builds");

        state.begin_frame();
        let mut bridge2 = Bridge { next: 20, ..Bridge::default() };
        let r2 = state.run(3, &next_build, &mut bridge2, &memory);
        assert_eq!((r2.made, r2.deferred), (1, 0), "next build must succeed without deferring");
    }

    /// Title memory with the lanes on that records the read set the run's
    /// settle hands over and every read after it.
    struct Reading {
        memory: Memory,
        overlap: bool,
        asked: std::cell::RefCell<Vec<Option<super::super::metal_rt_ordered_settle::ReadSet>>>,
        after: std::cell::RefCell<Vec<(u64, usize)>>,
    }

    impl Reading {
        fn new(memory: Memory, overlap: bool) -> Self {
            Self { memory, overlap, asked: Default::default(), after: Default::default() }
        }
    }

    impl GuestMemory for Reading {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            if !self.asked.borrow().is_empty() {
                self.after.borrow_mut().push((va, len));
            }
            self.memory.read(va, len)
        }
        fn overlap(&self) -> bool {
            self.overlap
        }
        fn settle_lanes_reading(
            &self,
            reads: &mut dyn FnMut() -> Option<super::super::metal_rt_ordered_settle::ReadSet>,
            _at_ordered: &mut dyn FnMut(),
        ) -> SettleOutcome {
            let set = reads();
            self.asked.borrow_mut().push(set);
            SettleOutcome::Settled
        }
    }

    /// A top level reading `count` descriptors through the pointer array at `va`.
    fn top_through(dest: u64, va: u64, count: u32) -> Command {
        let mut command = top(dest, va, count);
        let Command::Build(build) = &mut command else { unreachable!() };
        build.inputs = Inputs::Instances { va, pointers: true, count };
        command
    }

    const POINTERS: u64 = TABLE + 0x2_0000;

    /// L4-AQ `skip_overlap`: the run's one settle hands the bridge what the
    /// run reads on the CPU: every top level's direct table, whole (70
    /// descriptors over two pages), every pointer array (as `tables`, every
    /// entry) and each descriptor it names, and the stub of a compacting
    /// copy's source. A pointer array it cannot read makes the read set
    /// unknown. The lanes off ask nothing.
    #[test]
    fn skip_overlap_settle_asks_what_every_top_level_and_copy_of_the_run_reads() {
        use super::super::metal_rt_ordered_settle::{Bytes, ReadSet};
        let pointed = [TABLE + 0x5_0fe0, TABLE + 0x9_0000];
        let src = 0x7_0000_0000u64;
        for (readable, overlap) in [(true, true), (false, true), (true, false)] {
            let mut memory = Memory::default();
            memory.0.insert(TABLE, instance_table(&[A; 70]));
            for at in pointed {
                memory.0.insert(at, instance_table(&[A]));
            }
            if readable {
                memory.0.insert(POINTERS, pointed.iter().flat_map(|p| p.to_le_bytes()).collect());
            }
            memory.0.insert(src, vec![0; 4096]);
            let lanes = Reading::new(memory, overlap);
            let mut state = ready();
            let mut bridge = Bridge::default();
            state.run(1, &[top(T, TABLE, 70), top_through(T + 0x1000, POINTERS, 2), compact(0x6_0000_0000, src)], &mut bridge, &lanes);
            let case = format!("readable={readable} overlap={overlap}");
            let want = readable.then(|| ReadSet {
                reads: vec![
                    Bytes { start: TABLE, end: TABLE + 70 * 64 },
                    Bytes { start: pointed[0], end: pointed[0] + 64 },
                    Bytes { start: pointed[1], end: pointed[1] + 64 },
                    Bytes { start: src, end: src + rt::INSTANCE_BASE as u64 },
                ],
                tables: vec![Bytes { start: POINTERS, end: POINTERS + 16 }],
            });
            assert_eq!(*lanes.asked.borrow(), if overlap { vec![want] } else { vec![] }, "{case}");
        }
    }

    /// Every title-memory read the run makes after its settle lies inside
    /// the read set the settle was asked with (byte for byte): instance
    /// tables, pointer arrays, the descriptors they name and the source stub
    /// a compacting copy reads.
    #[test]
    fn every_read_after_the_settle_is_in_the_read_set() {
        let mut memory = Memory::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        let pointed = TABLE + 0x5_0fe0;
        memory.0.insert(pointed, instance_table(&[A]));
        memory.0.insert(POINTERS, pointed.to_le_bytes().to_vec());
        let src = 0x7_0000_0000u64;
        memory.0.insert(src, vec![0; 4096]);
        let lanes = Reading::new(memory, true);
        let mut state = ready();
        let mut bridge = Bridge::default();
        let commands = [top(T, TABLE, 2), top_through(T + 0x1000, POINTERS, 1), compact(0x6_0000_0000, src)];
        let report = state.run(1, &commands, &mut bridge, &lanes);
        assert_eq!(report.stub_copies, 1, "the copy read the source's stub from title memory");
        let set = lanes.asked.borrow()[0].clone().expect("known");
        let after = lanes.after.borrow();
        assert!(!after.is_empty());
        for &(va, len) in after.iter() {
            let end = va + len as u64;
            let inside = set.reads.iter().chain(&set.tables).any(|b| b.start <= va && end <= b.end);
            assert!(inside, "read {va:#x}+{len:#x} after the settle, outside {set:x?}");
        }
    }

    /// A pointer whose descriptor would end past the address space, or a
    /// pointer array that does not fit it, makes the read set unknown.
    #[test]
    fn a_pointer_past_the_address_space_makes_the_read_set_unknown() {
        let mut memory = Memory::default();
        memory.0.insert(POINTERS, [TABLE, u64::MAX - 10].iter().flat_map(|p| p.to_le_bytes()).collect());
        memory.0.insert(TABLE, instance_table(&[A]));
        let Command::Build(build) = top_through(T, POINTERS, 2) else { unreachable!() };
        assert_eq!(read_set(&memory, &[&build.inputs], &[], &[]), None);
        let Command::Build(fine) = top_through(T, POINTERS, 1) else { unreachable!() };
        assert!(read_set(&memory, &[&fine.inputs], &[], &[]).is_some());
        let Command::Build(far) = top(T, u64::MAX - 64, 2) else { unreachable!() };
        assert_eq!(read_set(&memory, &[&far.inputs], &[], &[]), None);
        assert_eq!(read_set(&memory, &[], &[u64::MAX - 8], &[]), None);
    }

    // -----------------------------------------------------------------------
    // VICTORY_RT_XBOX_DECODE
    // -----------------------------------------------------------------------

    const XVB: u64 = 0x8_0000_0020;
    const XIB: u64 = 0x8_1000_0000;

    /// Title memory with one console geometry: four format 16 vertices at
    /// `XVB` (stride 8, header at `XVB − 32`: offset 0, mode 2, scale 1) and
    /// a format 53 stream at `XIB` (one meshlet at vbase 1, two triangles,
    /// `H1` 2, table `[9, 0, 1, 2, 3]`).
    fn xbox_memory() -> Memory {
        let mut memory = Memory::default();
        let mut vb: Vec<u8> = [0.0f32, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        vb.extend(2u32.to_le_bytes());
        vb.extend([1.0f32, 1.0, 1.0].iter().flat_map(|f| f.to_le_bytes()));
        vb.extend([0u8; 4]);
        for v in 0u32..4 {
            // a = v, b = 2v, c = 3v.
            vb.extend(((v << 8) | (2 * v)).to_le_bytes());
            vb.extend((3 * v << 16).to_le_bytes());
        }
        memory.0.insert(XVB - 32, vb);
        let words: [u32; 9] = [1, 2, 0, 0, 1, 0, 0, (2 << 14) | (1 << 7), (3 << 14) | (2 << 7) | 1];
        let mut ib: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ib.extend([9u16, 0, 1, 2, 3].iter().flat_map(|i| i.to_le_bytes()));
        memory.0.insert(XIB, ib);
        memory
    }

    fn xbox_triangles(vertex_count: u32) -> Triangles {
        Triangles {
            index_format: dxgi::R16_TYPELESS,
            vertex_format: dxgi::R32G32_FLOAT,
            index_count: 6,
            vertex_count,
            index_va: XIB + 2,
            vertex_va: XVB,
            vertex_stride: 0x8008,
            ..Triangles::default()
        }
    }

    /// A bottom level of `shapes`.
    fn bottom_of(dest: u64, shapes: &[Triangles]) -> Command {
        let Command::Build(mut build) = bottom(dest, 0) else { unreachable!() };
        build.inputs = Inputs::Geometry(shapes.iter().map(|&t| Geometry { flags: 1, shape: Shape::Triangles(t) }).collect());
        Command::Build(build)
    }

    /// On: format 16 and 53 are decoded into staging (Float3 at 12, u16
    /// triples, flipped by the stride's 0x8000). Formula A: an index at or
    /// past `VertexCount` is kept (`rt_decode_past_count`), the vertices
    /// read through `max_idx + 1` (Metal's window for 57); a geometry whose
    /// used vertices are not readable is refused and kept empty. Off: as
    /// before (format 16 skipped, 57 given to Metal unchecked).
    #[test]
    fn xbox_decode_stages_decoded_geometry_and_reads_past_vertex_count() {
        let mut memory = xbox_memory();
        let typed = Triangles {
            index_format: dxgi::R16_UINT,
            vertex_format: dxgi::R32G32B32_FLOAT,
            index_count: 3,
            vertex_count: 3,
            index_va: 0x8_2000_0000,
            vertex_va: 0x8_3000_0000,
            vertex_stride: 12,
            ..Triangles::default()
        };
        memory.0.insert(typed.index_va, [0u16, 1, 3].iter().flat_map(|i| i.to_le_bytes()).collect());
        memory.0.insert(typed.vertex_va, vec![0; 4 * 12]);
        let unreadable = Triangles { vertex_va: 0x8_4000_0000, ..typed };
        let command = bottom_of(A, &[xbox_triangles(4), xbox_triangles(3), typed, unreadable]);
        let [_, _, _, rejected, _, _, _, _, past, ..] = crate::rt_xbox_decode::counters();

        let mut state = ready().with_xbox_decode(true);
        let mut bridge = Bridge::default();
        let report = state.run(1, std::slice::from_ref(&command), &mut bridge, &memory);
        assert_eq!((report.builds, report.deferred, report.skipped_geometries), (1, 0, 0));
        let Op::BuildBlas { geometries, .. } = &bridge.encodes[0][0] else { panic!() };
        let g = &geometries[0];
        assert_eq!((g.vertex_format, g.vertex_stride, g.index_type, g.triangle_count), (rt::mtl_format::FLOAT3, 12, 1, 2));
        let (at_v, at_i) = (g.xbox.staged_vertex.unwrap(), g.xbox.staged_index.unwrap());
        assert_eq!(at_v % crate::rt_xbox_decode::vertex_align(4), 0);
        let upload = |at: u64| bridge.uploads.iter().find(|(o, _)| *o == at).map(|(_, b)| b.clone()).unwrap();
        let floats: Vec<u8> = (0..4).flat_map(|v| [v as f32, 2.0 * v as f32, 3.0 * v as f32]).flat_map(f32::to_le_bytes).collect();
        assert_eq!(upload(at_v), floats);
        // (0, 1, 2) and (1, 2, 3) of the table past vbase 1, flipped.
        let indices: Vec<u8> = [2u16, 1, 0, 3, 2, 1].iter().flat_map(|i| i.to_le_bytes()).collect();
        assert_eq!(upload(at_i), indices);
        // Index 3 of a VertexCount of 3: four vertices decoded, as for the first.
        let g = &geometries[1];
        assert_eq!((g.triangle_count, g.vertex_count), (2, 4));
        assert_eq!(upload(g.xbox.staged_vertex.unwrap()), floats);
        // 57: index 3 of 3, Metal's window holds 4 vertices.
        assert_eq!((geometries[2].triangle_count, geometries[2].vertex_count), (1, 4));
        assert_eq!(geometries[2].vertex_bytes(), Some(4 * 12));
        assert_eq!(geometries[3], GeometryDesc { opaque: true, ..GeometryDesc::default() }, "vertex 3 not readable");
        let after = crate::rt_xbox_decode::counters();
        assert!(after[3] > rejected);
        assert!(after[8] >= past + 2, "rt_decode_past_count");

        let mut state = ready().with_xbox_decode(false);
        let mut bridge = Bridge::default();
        let report = state.run(1, std::slice::from_ref(&command), &mut bridge, &memory);
        assert_eq!((report.builds, report.skipped_geometries, report.skips.vertex_formats), (1, 2, 2));
        let Op::BuildBlas { geometries, .. } = &bridge.encodes[0][0] else { panic!() };
        assert_eq!(geometries.iter().map(|g| g.triangle_count).collect::<Vec<_>>(), [0, 0, 1, 1]);
        assert_eq!(geometries[2].vertex_count, 3, "off: VertexCount as given");
        assert!(geometries.iter().all(|g| !g.xbox.on && g.xbox.staged_vertex.is_none()));
        assert!(bridge.uploads.is_empty());
    }

    /// Decoded bytes that do not fit this frame's staging defer the build
    /// (the ring counts the overflow): nothing reaches Metal cut short.
    #[test]
    fn xbox_decode_staging_overflow_defers_the_build() {
        let mut memory = xbox_memory();
        let count = 100_000u32;
        let mut vb = memory.read(XVB - 32, 32).unwrap();
        vb.resize(32 + 8 * count as usize, 0);
        memory.0.insert(XVB - 32, vb);
        let flat = Triangles { index_format: dxgi::UNKNOWN, index_count: 0, vertex_count: count, vertex_stride: 8, ..xbox_triangles(count) };
        let mut state = ready().with_xbox_decode(true);
        let mut bridge = Bridge::default();
        let overflows = state.staging.overflows;
        let report = state.run(1, &[bottom_of(A, &[flat])], &mut bridge, &memory);
        assert_eq!((report.builds, report.deferred), (0, 1));
        assert!(state.staging.overflows > overflows);
        assert!(bridge.uploads.is_empty());
        assert_eq!(state.staging_deferred, 1, "deferred for staging, counted");
        assert!(state.staging_warned);
        state.run(2, &[bottom_of(A, &[flat])], &mut bridge, &memory);
        assert_eq!(state.staging_deferred, 2);
    }

    /// The size the staging warning recommends: the need of one partition
    /// times the partitions, half again of room, MiB up to a multiple of 16.
    #[test]
    fn recommended_staging_holds_the_need_in_every_partition() {
        // The Mac's load peak: ~33 MiB in one partition of 3.
        assert_eq!(recommended_staging_mb(33 << 20, 3), 160);
        assert_eq!(recommended_staging_mb(1, 3), 16);
        assert_eq!(recommended_staging_mb(0, 3), 16);
        assert_eq!(recommended_staging_mb(32 << 20, 1), 48);
        assert_eq!(recommended_staging_mb(u64::MAX, 3), (u64::MAX / 2).div_ceil(1 << 20).next_multiple_of(16));
        for need in [1u64 << 20, 7 << 20, 33 << 20, 100 << 20] {
            let mb = recommended_staging_mb(need, 3);
            assert!((mb << 20) / 3 >= need + need / 2 - 1, "{need}: {mb}");
        }
    }

    /// L4-AQ `skip_overlap` with the decoder on: the run settles before its
    /// first decode, and the read set covers what it reads: format 16 from
    /// `VB − 32` through vertex `max_idx`, and as tables (their contents say
    /// how far the vertices go) format 53's header, meshlet records, triangle
    /// entries and u16 table to `vbase + 127`; every read after the settle
    /// lies inside. Off, the read
    /// set is the one before (a top level's table only).
    #[test]
    fn xbox_decode_read_set_covers_vb_header_and_all_of_ib() {
        use super::super::metal_rt_ordered_settle::{Bytes, ReadSet};
        let mut memory = xbox_memory();
        memory.0.insert(TABLE, instance_table(&[A]));
        let commands = [bottom_of(A, &[xbox_triangles(4)]), top(T, TABLE, 1)];
        let table = Bytes { start: TABLE, end: TABLE + 64 };
        for xbox in [true, false] {
            let lanes = Reading::new(xbox_memory_with(&memory), true);
            let mut state = ready().with_xbox_decode(xbox);
            let mut bridge = Bridge::default();
            let report = state.run(1, &commands, &mut bridge, &lanes);
            assert_eq!((report.builds, report.deferred), (2, 0), "xbox {xbox}");
            let asked = lanes.asked.borrow();
            if !xbox {
                assert_eq!(*asked, vec![Some(ReadSet { reads: vec![table], tables: vec![] })]);
                continue;
            }
            let set = asked[0].clone().expect("known");
            assert_eq!(asked.len(), 1, "one settle a run");
            assert_eq!(
                set.tables,
                [
                    Bytes { start: XIB, end: XIB + 28 },
                    Bytes { start: XIB + 28, end: XIB + 36 },
                    Bytes { start: XIB + 36, end: XIB + 36 + 2 * (1 + 127 + 1) },
                ]
            );
            assert_eq!(set.reads, [table, Bytes { start: XVB - 32, end: XVB + 3 * 8 + 8 }]);
            let after = lanes.after.borrow();
            assert!(after.iter().any(|&(va, _)| va == XVB - 32), "the decode read after the settle");
            for &(va, len) in after.iter() {
                let end = va + len as u64;
                let inside = set.reads.iter().chain(&set.tables).any(|b| b.start <= va && end <= b.end);
                assert!(inside, "read {va:#x}+{len:#x} after the settle, outside {set:x?}");
            }
        }
    }

    /// `VICTORY_RT_GUARD_BAD_VF6`: a Float3 geometry whose used vertices
    /// hold pool garbage is built empty (a shape change, so a full build)
    /// and counted; garbage in a vertex no index names is not; the next
    /// build that finds it clean builds it again. Off, nothing is scanned
    /// and the geometry is built as given.
    #[test]
    fn guard_bad_vf6_empties_a_poisoned_geometry_until_it_is_clean() {
        const VB: u64 = 0x8_5000_0000;
        const IB: u64 = 0x8_6000_0000;
        let u16s = |i: &[u16]| -> Vec<u8> { i.iter().flat_map(|i| i.to_le_bytes()).collect() };
        let vertices = |garbage: f32| -> Vec<u8> {
            [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, garbage, garbage, garbage].iter().flat_map(|f| f.to_le_bytes()).collect()
        };
        let vf6 = Triangles {
            index_format: dxgi::R16_UINT,
            vertex_format: dxgi::R32G32B32_FLOAT,
            index_count: 3,
            vertex_count: 4,
            index_va: IB,
            vertex_va: VB,
            vertex_stride: 12,
            ..Triangles::default()
        };
        let built = |guard: bool, memory: &Memory, frame: u64| {
            let mut state = ready().with_guard_bad_vf6(guard);
            let mut bridge = Bridge::default();
            let report = state.run(frame, &[bottom_of(A, &[vf6])], &mut bridge, memory);
            assert_eq!(report.builds, 1);
            let Op::BuildBlas { geometries, .. } = &bridge.encodes[0][0] else { panic!() };
            geometries[0]
        };
        let mut memory = Memory::default();
        memory.0.insert(VB, vertices(-1.7e38));
        memory.0.insert(IB, u16s(&[0, 1, 3]));
        let [.., guarded, bad_refs] = crate::rt_xbox_decode::counters();
        assert_eq!(built(true, &memory, 1).triangle_count, 0, "vertex 3 used and huge: emptied");
        let [.., guarded_after, bad_refs_after] = crate::rt_xbox_decode::counters();
        assert!(guarded_after > guarded && bad_refs_after > bad_refs);
        assert_eq!(built(false, &memory, 1).triangle_count, 1, "off: as given");
        // The garbage in a vertex no index names: clean.
        memory.0.insert(IB, u16s(&[0, 1, 2]));
        assert_eq!(built(true, &memory, 2).triangle_count, 1);
        // Used again, now finite: clean.
        memory.0.insert(IB, u16s(&[0, 1, 3]));
        memory.0.insert(VB, vertices(5.0));
        assert_eq!(built(true, &memory, 3).triangle_count, 1);
        // In one state: emptied, then built again once clean, as a full build (the shape changed).
        let mut state = ready().with_guard_bad_vf6(true);
        memory.0.insert(VB, vertices(f32::NAN));
        let mut bridge = Bridge::default();
        state.run(1, &[bottom_of(A, &[vf6])], &mut bridge, &memory);
        memory.0.insert(VB, vertices(5.0));
        let mut bridge = Bridge::default();
        state.run(2, &[bottom_of(A, &[vf6])], &mut bridge, &memory);
        let Op::BuildBlas { geometries, .. } = &bridge.encodes[0][0] else { panic!("a full build, not a refit") };
        assert_eq!(geometries[0].triangle_count, 1);
    }

    // ---- v3.1: decoded windows past VertexCount, past_window updates, REFIT_AS_REBUILD ----

    /// A run's recorded windows as the plan asks them ([`GuestMemory::window_room`]).
    struct Roomed<'a>(&'a Memory, HashMap<u64, u64>);
    impl GuestMemory for Roomed<'_> {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            self.0.read(va, len)
        }
        fn window_room(&self, va: u64) -> Option<u64> {
            self.1.get(&va).copied()
        }
    }

    const RVB: u64 = 0x8_5000_0000;
    const RIB: u64 = 0x8_6000_0000;

    fn v31_typed() -> Triangles {
        Triangles {
            index_format: dxgi::R16_UINT,
            vertex_format: dxgi::R32G32B32_FLOAT,
            index_count: 3,
            vertex_count: 3,
            index_va: RIB,
            vertex_va: RVB,
            vertex_stride: 12,
            ..Triangles::default()
        }
    }

    fn v31_u16s(i: &[u16]) -> Vec<u8> {
        i.iter().flat_map(|i| i.to_le_bytes()).collect()
    }

    fn v31_command(flags: u32, source: u64, dest: u64) -> Command {
        let Command::Build(mut build) = bottom_of(dest, &[v31_typed(), Triangles { index_va: XIB, ..xbox_triangles(4) }]) else { unreachable!() };
        build.flags = flags;
        build.source = source;
        Command::Build(build)
    }

    /// (a): the plan empties a decoded geometry whose vertices outgrew the
    /// recorded window; an update of it is a build; the neighbour keeps its
    /// staging; it stays a refit while emptied and builds again once it fits.
    #[test]
    fn past_window_update_is_a_build() {
        let mut memory = xbox_memory();
        memory.0.insert(RVB, vec![0; 8 * 12]);
        memory.0.insert(RIB, v31_u16s(&[0, 1, 3]));
        let rooms = HashMap::from([(RVB, 48u64)]);
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let mut state = ready().with_xbox_decode(true);
        let mut bridge = Bridge::default();
        let mut serial = 0;
        let mut go = |state: &mut RtState, bridge: &mut Bridge, memory: &Memory, c: Command| {
            serial += 1;
            let before = bridge.encodes.len();
            let report = state.run(serial, &[c], bridge, &Roomed(memory, rooms.clone()));
            let ops = bridge.encodes.get(before).cloned().unwrap_or_default();
            (report, ops)
        };
        // 1: a build that fits (4 vertices, 48 bytes).
        let (r, ops) = go(&mut state, &mut bridge, &memory, v31_command(allow, 0, A));
        assert_eq!((r.builds, r.refits, r.past_window, r.made), (1, 0, 0, 1));
        let Op::BuildBlas { geometries, .. } = &ops[0] else { panic!() };
        assert_eq!((geometries[0].triangle_count, geometries[0].vertex_count), (1, 4));
        // 2: an update: a refit.
        let (r, ops) = go(&mut state, &mut bridge, &memory, v31_command(update, 0, A));
        assert_eq!((r.builds, r.refits, r.past_window, r.made), (0, 1, 0, 0));
        assert!(matches!(ops[0], Op::RefitBlas { .. }));
        // 3: the indices name vertex 5 by the plan (72 bytes of a 48 byte window).
        memory.0.insert(RIB, v31_u16s(&[0, 1, 5]));
        let (r, ops) = go(&mut state, &mut bridge, &memory, v31_command(update, 0, A));
        assert_eq!((r.builds, r.refits, r.past_window, r.deferred, r.failed_ops, r.made), (1, 0, 1, 0, 0, 1), "a build, not a refit");
        let Op::BuildBlas { geometries, usage, .. } = &ops[0] else { panic!("a build") };
        assert_eq!(geometries[0], GeometryDesc { opaque: true, ..GeometryDesc::default() });
        assert!(geometries[1].xbox.staged_vertex.is_some() && geometries[1].xbox.staged_index.is_some(), "the neighbour keeps its staging");
        assert_eq!(geometries[1].triangle_count, 2);
        assert_ne!(usage & rt::usage::REFIT, 0, "refittable again");
        // 4: still past the window: emptied again, the same (emptied) shape, a refit.
        let (r, ops) = go(&mut state, &mut bridge, &memory, v31_command(update, 0, A));
        assert_eq!((r.builds, r.refits, r.past_window, r.made), (0, 1, 1, 0));
        let Op::RefitBlas { geometries, .. } = &ops[0] else { panic!("a refit") };
        assert_eq!(geometries[0].triangle_count, 0);
        // 5: fits again: the shape is back, a build.
        memory.0.insert(RIB, v31_u16s(&[0, 1, 3]));
        let (r, ops) = go(&mut state, &mut bridge, &memory, v31_command(update, 0, A));
        assert_eq!((r.builds, r.refits, r.past_window, r.made), (1, 0, 0, 1));
        let Op::BuildBlas { geometries, .. } = &ops[0] else { panic!("a build") };
        assert_eq!(geometries[0].triangle_count, 1);
        // 6: and refits from there.
        let (r, _) = go(&mut state, &mut bridge, &memory, v31_command(update, 0, A));
        assert_eq!((r.builds, r.refits), (0, 1));
    }

    /// (a) with source != dest: the update into B of A's structure is a
    /// build at B; A keeps its object.
    #[test]
    fn past_window_update_to_another_address() {
        let mut memory = xbox_memory();
        memory.0.insert(RVB, vec![0; 8 * 12]);
        memory.0.insert(RIB, v31_u16s(&[0, 1, 3]));
        let rooms = HashMap::from([(RVB, 48u64)]);
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let mut state = ready().with_xbox_decode(true);
        let mut bridge = Bridge::default();
        state.run(1, &[v31_command(allow, 0, A)], &mut bridge, &Roomed(&memory, rooms.clone()));
        let a = state.registry.bottom(A).map(|e| (e.object, e.shape)).expect("A built");
        // A -> B, fits: a refit from A's object into B's.
        let r = state.run(2, &[v31_command(update, A, B)], &mut bridge, &Roomed(&memory, rooms.clone()));
        assert_eq!((r.builds, r.refits, r.made), (0, 1, 1));
        let Op::RefitBlas { dst, src, .. } = bridge.encodes[1][0] else { panic!() };
        let b = state.registry.bottom(B).map(|e| e.object).expect("B built");
        assert_eq!((dst, src), (b, a.0));
        // A -> B, past the window: a build at B (a new object: the shape changed), A as it was.
        memory.0.insert(RIB, v31_u16s(&[0, 1, 5]));
        let r = state.run(3, &[v31_command(update, A, B)], &mut bridge, &Roomed(&memory, rooms.clone()));
        assert_eq!((r.builds, r.refits, r.past_window, r.deferred, r.made), (1, 0, 1, 0, 1));
        let Op::BuildBlas { dst, ref geometries, .. } = bridge.encodes[2][0] else { panic!("a build") };
        assert_eq!(geometries[0].triangle_count, 0);
        let b2 = state.registry.bottom(B).map(|e| (e.object, e.shape)).expect("B built");
        assert_eq!(dst, b2.0);
        assert_ne!(b2.0, b, "a new object for the emptied shape");
        assert_ne!(b2.1, a.1);
        assert_eq!(state.registry.bottom(A).map(|e| (e.object, e.shape)), Some(a), "A untouched");
        // B -> B next, still past: the emptied shape refits in place.
        let r = state.run(4, &[v31_command(update, 0, B)], &mut bridge, &Roomed(&memory, rooms.clone()));
        assert_eq!((r.builds, r.refits, r.past_window), (0, 1, 1));
    }

    /// `VICTORY_RT_REFIT_AS_REBUILD` with source != dest and in place: a
    /// build into the destination's object, with the title's usage.
    #[test]
    fn refit_as_rebuild_source_and_dest() {
        use crate::rt_xbox_decode::RefitAsRebuild;
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let with = |flags: u32, source: u64, dest: u64| {
            let Command::Build(mut build) = bottom(dest, flags) else { unreachable!() };
            build.source = source;
            Command::Build(build)
        };
        let mem = Memory::default();
        for mode in [RefitAsRebuild::All, RefitAsRebuild::Vf6] {
            let mut state = ready().with_refit_as_rebuild(mode);
            let mut bridge = Bridge::default();
            state.run(1, &[with(allow, 0, A)], &mut bridge, &mem);
            let a = state.registry.bottom(A).map(|e| e.object).unwrap();
            // A -> B: a build at B.
            let r = state.run(2, &[with(update, A, B)], &mut bridge, &mem);
            assert_eq!((r.builds, r.refits, r.refit_rebuilds, r.made, r.deferred), (1, 0, 1, 1, 0), "{mode:?}");
            let b = state.registry.bottom(B).map(|e| e.object).unwrap();
            let Op::BuildBlas { dst, usage, ref geometries, .. } = bridge.encodes[1][0] else { panic!() };
            assert_eq!(dst, b);
            assert_ne!(b, a);
            assert_ne!(usage & rt::usage::REFIT, 0);
            assert_eq!(geometries[0].triangle_count, 2);
            // B in place: a build into the same object (nothing made).
            let r = state.run(3, &[with(update, 0, B)], &mut bridge, &mem);
            assert_eq!((r.builds, r.refits, r.refit_rebuilds, r.made, r.deferred), (1, 0, 1, 0, 0), "{mode:?}");
            let Op::BuildBlas { dst, .. } = bridge.encodes[2][0] else { panic!() };
            assert_eq!(dst, b);
            // A -> B again: into B's object.
            let r = state.run(4, &[with(update, A, B)], &mut bridge, &mem);
            assert_eq!((r.builds, r.refits, r.refit_rebuilds, r.made), (1, 0, 1, 0), "{mode:?}");
        }
        // Off: the same commands refit.
        let mut state = ready().with_refit_as_rebuild(RefitAsRebuild::Off);
        let mut bridge = Bridge::default();
        state.run(1, &[with(allow, 0, A)], &mut bridge, &mem);
        let r = state.run(2, &[with(update, A, B)], &mut bridge, &mem);
        assert_eq!((r.builds, r.refits, r.refit_rebuilds), (0, 1, 0));
    }

    /// `VICTORY_RT_GUARD_BAD_VF6` on an update (Porty's question): poisoned
    /// used vertices at the update empty the geometry and the update is a
    /// build, not a refit; clean again: a build, then refits. Off: a refit
    /// of the poisoned vertices.
    #[test]
    fn guard_bad_vf6_covers_an_update() {
        let vertices = |garbage: f32| -> Vec<u8> {
            [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, garbage, garbage, garbage].iter().flat_map(|f| f.to_le_bytes()).collect()
        };
        let vf6 = Triangles { vertex_count: 4, ..v31_typed() };
        let with = |flags: u32| {
            let Command::Build(mut build) = bottom_of(A, &[vf6]) else { unreachable!() };
            build.flags = flags;
            Command::Build(build)
        };
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        for (guard, decode) in [(true, false), (true, true), (false, true)] {
            let case = format!("guard {guard} decode {decode}");
            let mut memory = Memory::default();
            memory.0.insert(RVB, vertices(5.0));
            memory.0.insert(RIB, v31_u16s(&[0, 1, 3]));
            let mut state = ready().with_guard_bad_vf6(guard).with_xbox_decode(decode);
            let mut bridge = Bridge::default();
            let r = state.run(1, &[with(allow)], &mut bridge, &memory);
            assert_eq!((r.builds, r.refits), (1, 0), "{case}");
            let r = state.run(2, &[with(update)], &mut bridge, &memory);
            assert_eq!((r.builds, r.refits), (0, 1), "{case}: clean, a refit");
            memory.0.insert(RVB, vertices(f32::NAN));
            let r = state.run(3, &[with(update)], &mut bridge, &memory);
            if !guard {
                assert_eq!((r.builds, r.refits), (0, 1), "{case}: off, the poisoned update is a refit");
                continue;
            }
            assert_eq!((r.builds, r.refits, r.deferred, r.failed_ops), (1, 0, 0, 0), "{case}: poisoned at the update, a build");
            let Op::BuildBlas { geometries, .. } = &bridge.encodes[2][0] else { panic!("{case}") };
            assert_eq!(geometries[0].triangle_count, 0, "{case}");
            memory.0.insert(RVB, vertices(5.0));
            let r = state.run(4, &[with(update)], &mut bridge, &memory);
            assert_eq!((r.builds, r.refits), (1, 0), "{case}: clean again, a build (the shape is back)");
            let r = state.run(5, &[with(update)], &mut bridge, &memory);
            assert_eq!((r.builds, r.refits), (0, 1), "{case}");
        }
    }

    /// Format 53 at an unaligned `IB`: a build reads the stream from
    /// `IB & !3` (`LoadTriangles`), an update from `IB` as given
    /// (`ReloadTriangles`); the read set's tables follow it.
    #[test]
    fn xbox_decode_update_reads_meshlet_stream_from_unaligned_ib() {
        use super::super::metal_rt_ordered_settle::Bytes;
        const UIB: u64 = 0x8_1100_0002;
        let mut memory = xbox_memory();
        memory.0.insert(UIB, memory.read(XIB, 36 + 10).unwrap());
        let t = Triangles { index_va: UIB, ..xbox_triangles(4) };
        let update = rt::build_flags::PERFORM_UPDATE | rt::build_flags::ALLOW_UPDATE;
        for (flags, from) in [(rt::build_flags::ALLOW_UPDATE, None), (update, Some(UIB))] {
            let Command::Build(mut build) = bottom_of(A, &[t]) else { unreachable!() };
            build.flags = flags;
            let lanes = Reading::new(xbox_memory_with(&memory), true);
            let mut state = ready().with_xbox_decode(true);
            let mut bridge = Bridge::default();
            let report = state.run(1, &[Command::Build(build)], &mut bridge, &lanes);
            assert_eq!(report.builds, 1, "{flags:#x}");
            let geometries = match &bridge.encodes[0][0] {
                Op::BuildBlas { geometries, .. } | Op::RefitBlas { geometries, .. } => geometries,
                _ => panic!(),
            };
            let set = lanes.asked.borrow()[0].clone();
            match from {
                // `UIB & !3` holds no stream: refused, kept empty (its read set unknown).
                None => assert_eq!((geometries[0].triangle_count, set), (0, None)),
                Some(ib) => {
                    let set = set.expect("known");
                    assert_eq!((geometries[0].triangle_count, geometries[0].index_va), (2, ib));
                    let at = geometries[0].xbox.staged_index.unwrap();
                    let indices: Vec<u8> = [2u16, 1, 0, 3, 2, 1].iter().flat_map(|i| i.to_le_bytes()).collect();
                    assert_eq!(bridge.uploads.iter().find(|(o, _)| *o == at).unwrap().1, indices);
                    assert_eq!(set.tables[0], Bytes { start: ib, end: ib + 28 });
                }
            }
        }
        let desc = |update| {
            let g = Geometry { flags: 1, shape: Shape::Triangles(t) };
            let (d, _) = GeometryDesc::classify_xbox(&g, false, rt::TypelessIndex::from_env(), true);
            crate::rt_xbox_decode::for_build(d, &g, update).index_va
        };
        assert_eq!((desc(false), desc(true)), (UIB & !3, UIB));
        let typed = Geometry { flags: 1, shape: Shape::Triangles(Triangles { index_format: dxgi::R16_UINT, index_va: UIB, ..t }) };
        let (d, _) = GeometryDesc::classify_xbox(&typed, false, rt::TypelessIndex::from_env(), true);
        assert_eq!(crate::rt_xbox_decode::for_build(d, &typed, true), d, "only format 53");
    }

    fn xbox_memory_with(memory: &Memory) -> Memory {
        Memory(memory.0.clone())
    }

    /// Where a remap of title memory comes in a `skip_overlap` run.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Remap {
        Never,
        /// Once the settle returned, before any read.
        AfterSettle,
        /// While the first read at this address after the settle is taken.
        DuringRead(u64),
    }

    /// Title memory with the lanes on under `skip_overlap`: the settle skips
    /// a pending CPU write (`pending`) that does not meet the run's reads,
    /// then a remap (`remap`) redirects it onto what the run reads and moves
    /// the views ([`GuestMemory::views`]). Settling again lands it, or gives
    /// up (`gives_up`).
    struct Moving {
        memory: std::cell::RefCell<Memory>,
        views: std::cell::Cell<Option<u64>>,
        pending: std::cell::RefCell<Vec<(u64, Vec<u8>)>>,
        remap: Remap,
        settled: std::cell::Cell<bool>,
        moved: std::cell::Cell<bool>,
        gives_up: bool,
        asked: std::cell::RefCell<Vec<bool>>,
        agains: std::cell::Cell<u32>,
    }

    impl Moving {
        fn new(remap: Remap) -> Self {
            Self {
                memory: Default::default(),
                views: std::cell::Cell::new(Some(7)),
                pending: Default::default(),
                remap,
                settled: Default::default(),
                moved: Default::default(),
                gives_up: false,
                asked: Default::default(),
                agains: Default::default(),
            }
        }

        fn move_views(&self) {
            if !self.moved.replace(true) {
                self.views.set(Some(self.views.get().map_or(1, |v| v + 1)));
            }
        }
    }

    impl GuestMemory for Moving {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            let bytes = self.memory.borrow().read(va, len);
            // The remap lands while the read is under way: what it read is
            // the old contents, and only a recheck after it can tell.
            if self.settled.get() && self.remap == Remap::DuringRead(va) {
                self.move_views();
            }
            bytes
        }
        fn overlap(&self) -> bool {
            true
        }
        fn views(&self) -> Option<u64> {
            self.views.get()
        }
        fn settle_lanes_reading(
            &self,
            reads: &mut dyn FnMut() -> Option<super::super::metal_rt_ordered_settle::ReadSet>,
            _at_ordered: &mut dyn FnMut(),
        ) -> SettleOutcome {
            let known = reads().is_some();
            self.asked.borrow_mut().push(known);
            self.settled.set(true);
            if self.remap == Remap::AfterSettle {
                self.move_views();
            }
            SettleOutcome::Settled
        }
        fn settle_again(&self) -> SettleOutcome {
            self.agains.set(self.agains.get() + 1);
            if self.gives_up {
                return SettleOutcome::TimedOut;
            }
            for (va, bytes) in self.pending.borrow_mut().drain(..) {
                self.memory.borrow_mut().0.insert(va, bytes);
            }
            SettleOutcome::Settled
        }
    }

    /// Bottom levels A and B built in run 1, then `commands` in run 2.
    fn after_bottoms_moving(memory: &Moving, commands: &[Command]) -> (Bridge, RunReport) {
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, 0), bottom(B, 0)], &mut bridge, memory);
        let report = state.run(2, commands, &mut bridge, memory);
        (bridge, report)
    }

    /// Loopy's `Move=any` trace on the code: the `skip_overlap` settle
    /// skips a pending write that does not meet the table, then a remap
    /// redirects it onto the table, after the settle or while the table is
    /// read. The read comes first, then the recheck: the views moved, so the
    /// run settles again as `skip` (the write lands) and reads the table
    /// again. A check before the read, or none, keeps the stale table
    /// (`missing_bottom`). With no remap the read stands.
    #[test]
    fn a_remap_after_the_skip_overlap_settle_settles_again_and_reads_again() {
        for remap in [Remap::Never, Remap::AfterSettle, Remap::DuringRead(TABLE)] {
            let memory = Moving::new(remap);
            memory.memory.borrow_mut().0.insert(TABLE, instance_table(&[A & 0xffff_ffff]));
            memory.pending.borrow_mut().push((TABLE, instance_table(&[A])));
            let (_, report) = after_bottoms_moving(&memory, &[top(T, TABLE, 1)]);
            let moved = remap != Remap::Never;
            assert_eq!(*memory.asked.borrow(), vec![true], "{remap:?}: the read set was asked with the views known");
            assert_eq!((memory.agains.get(), report.regens), (u32::from(moved), u32::from(moved)), "{remap:?}");
            assert_eq!(report.missing_bottom, u32::from(!moved), "{remap:?}: the table read again after the write landed");
            assert_eq!((report.settles, report.unsettled), (1, 0), "{remap:?}");
        }
    }

    /// The same for a compacting copy's source stub, read in `run_copy`
    /// after the run's settle: a remap while it is read settles again and
    /// reads it again, so the stub written is a top level's.
    #[test]
    fn a_remap_while_a_copy_reads_its_source_stub_settles_again() {
        let src = 0x7_0000_0000u64;
        let dst = 0x6_0000_0000u64;
        let landed = rt::structure_image(&rt::Stub { slot: 5, ..rt::Stub::default() }, 0, &[]);
        for remap in [Remap::Never, Remap::DuringRead(src)] {
            let memory = Moving::new(remap);
            memory.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
            memory.memory.borrow_mut().0.insert(src, vec![0; landed.len().max(rt::INSTANCE_BASE)]);
            memory.pending.borrow_mut().push((src, landed.clone()));
            let (bridge, report) = after_bottoms_moving(&memory, &[top(T, TABLE, 1), compact(dst, src)]);
            let moved = remap != Remap::Never;
            assert_eq!((report.stub_copies, report.regens), (1, u32::from(moved)), "{remap:?}");
            let stub = bridge.writes.iter().rev().find(|(va, _)| *va == dst).and_then(|(_, bytes)| rt::read_stub(bytes)).expect("a stub at dst");
            let want = if moved { unbuilt_slot(Kind::Top) } else { unbuilt_slot(Kind::Bottom) };
            assert_eq!(stub.slot, want, "{remap:?}");
        }
    }

    /// Settling again gives up (a stalled GPU, a shutdown): the table read
    /// before it counts for nothing, the top level is deferred unread; a
    /// later top level of the run settles afresh.
    #[test]
    fn a_settle_again_that_gives_up_defers_the_top_level() {
        let memory = Moving { gives_up: true, ..Moving::new(Remap::DuringRead(TABLE)) };
        memory.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
        let (_, report) = after_bottoms_moving(&memory, &[top(T, TABLE, 1), top(T + 0x1000, TABLE, 1)]);
        assert_eq!((report.regens, report.unsettled), (1, 1));
        assert_eq!(memory.asked.borrow().len(), 2, "the second top level settles afresh");
        assert_eq!(report.missing_bottom, 0);
    }

    /// Views changing when the settle begins: no read set is handed over
    /// (the wait is `skip`'s), and nothing is rechecked after it.
    #[test]
    fn views_changing_at_the_settle_hand_over_no_read_set() {
        let memory = Moving::new(Remap::DuringRead(TABLE));
        memory.views.set(None);
        memory.memory.borrow_mut().0.insert(TABLE, instance_table(&[A]));
        let (_, report) = after_bottoms_moving(&memory, &[top(T, TABLE, 1)]);
        assert_eq!(*memory.asked.borrow(), vec![false]);
        assert_eq!((memory.agains.get(), report.regens), (0, 0));
    }

    /// Per run, by level: bottom-level builds and refits with their
    /// triangles (the empty box geometry has none), top-level builds and
    /// refits with the refit ones' instances.
    #[test]
    fn as_ops_count_builds_and_refits_by_level() {
        let mut memory = Memory::default();
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let mut state = ready().with_fast_as(FastAs::Strict).with_fast_trace(FastTrace(true));
        let mut bridge = Bridge::default();
        memory.0.insert(TABLE, instance_table(&[A, B]));
        let r = state.run(1, &[bottom(A, allow), bottom(B, allow), top(T, TABLE, 2)], &mut bridge, &memory);
        assert_eq!(
            r.as_ops,
            AsOps { blas_builds: 2, blas_build_tris: 4, tlas_builds: 1, ..AsOps::default() }
        );
        let mut moved = instance_table(&[A, B]);
        moved[12..16].copy_from_slice(&3.0f32.to_le_bytes());
        memory.0.insert(TABLE, moved);
        state.begin_frame();
        let r = state.run(2, &[top(T, TABLE, 2)], &mut bridge, &memory);
        assert_eq!(r.as_ops, AsOps { tlas_refits: 1, tlas_refit_inst: 2, ..AsOps::default() });
        state.begin_frame();
        let r = state.run(3, &[bottom(A, update)], &mut bridge, &memory);
        assert_eq!(
            r.as_ops,
            AsOps { blas_refits: 1, blas_refit_tris: 2, refit_src_pre3d: 1, refit_chain_max: 1, ..AsOps::default() }
        );
        assert_eq!((r.builds, r.refits), (0, 1));
    }

    /// An update given as a build counts why: no source, a source made
    /// without `Refit`, another shape, `VICTORY_RT_REFIT_AS_REBUILD`.
    #[test]
    fn as_ops_count_why_an_update_is_a_build() {
        use crate::rt_xbox_decode::RefitAsRebuild;
        let mem = Memory::default();
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let mut bridge = Bridge::default();
        let mut built = |state: &mut RtState, c: Command| {
            state.begin_frame();
            let r = state.run(1, &[c], &mut bridge, &mem);
            assert_eq!((r.as_ops.blas_builds, r.as_ops.blas_refits), (1, 0), "{r:?}");
            r.as_ops
        };
        let mut state = ready();
        let ops = built(&mut state, bottom(A, update));
        assert_eq!(ops.upd_built_nosrc, 1);
        let ops = built(&mut state, bottom(B, 0));
        assert_eq!((ops.upd_built_nosrc, ops.upd_built_norefit), (0, 0), "not an update");
        let ops = built(&mut state, bottom(B, update));
        assert_eq!(ops.upd_built_norefit, 1);
        let Command::Build(mut other) = bottom_of(A, &[v31_typed()]) else { unreachable!() };
        other.flags = update;
        let ops = built(&mut state, Command::Build(other));
        assert_eq!(ops.upd_built_shape, 1);
        let mut state = ready().with_refit_as_rebuild(RefitAsRebuild::All);
        built(&mut state, bottom(A, allow));
        let ops = built(&mut state, bottom(A, update));
        assert_eq!((ops.upd_built_policy, ops.upd_built_nosrc, ops.refit_src_pre3d), (1, 0, 1), "a source to refit, built by the lever");
    }

    /// The chain and its build travel with the structure: an update not in
    /// place (A -> B) carries A's build frame, pre-3D mark and refits to
    /// B; a build starts a new chain; under the probe B's refits compare
    /// with A's build box, so a blow-up shows at B too.
    #[test]
    fn build_note_carries_to_an_update_not_in_place() {
        let vertices = |x: f32| -> Vec<u8> {
            [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, x, x].iter().flat_map(|f| f.to_le_bytes()).collect()
        };
        let vf6 = Triangles { vertex_count: 4, ..v31_typed() };
        let with = |flags: u32, source: u64, dest: u64| {
            let Command::Build(mut build) = bottom_of(dest, &[vf6]) else { unreachable!() };
            build.flags = flags;
            build.source = source;
            Command::Build(build)
        };
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let mut memory = Memory::default();
        memory.0.insert(RVB, vertices(1.0));
        memory.0.insert(RIB, v31_u16s(&[0, 1, 3]));
        let mut state = ready().with_probe(true);
        let mut bridge = Bridge::default();
        let mut run = |state: &mut RtState, frame: u64, in_3d: bool, c: Command, memory: &Memory| {
            state.set_plan(frame, in_3d);
            state.run(frame, &[c], &mut bridge, memory).as_ops
        };
        run(&mut state, 10, false, with(allow, 0, A), &memory);
        let note = |state: &RtState, va: u64| state.registry.bottom(va).expect("built").note.clone();
        assert_eq!((note(&state, A).refits, note(&state, A).frame, note(&state, A).pre3d), (0, 10, true));
        assert_eq!(note(&state, A).boxes.len(), 1);
        run(&mut state, 11, true, with(update, 0, A), &memory);
        // A -> B, the vertices ten times as far: a blow-up against A's build.
        memory.0.insert(RVB, vertices(10.0));
        let ops = run(&mut state, 12, true, with(update, A, B), &memory);
        assert_eq!((ops.blas_refits, ops.refit_src_pre3d, ops.refit_blown, ops.refit_chain_max), (1, 1, 1, 2));
        assert!(ops.refit_ratio_max >= 900, "{}", ops.refit_ratio_max);
        let b = note(&state, B);
        assert_eq!((b.refits, b.frame, b.pre3d, b.boxes.clone()), (2, 10, true, note(&state, A).boxes));
        assert_eq!(u64::from(b.ratio), ops.refit_ratio_max);
        assert_eq!(note(&state, A).refits, 1, "A as it was");
        // B in place: still A's build to compare with.
        let ops = run(&mut state, 13, true, with(update, 0, B), &memory);
        assert_eq!((ops.refit_blown, ops.refit_chain_max, note(&state, B).refits), (1, 3, 3));
        // A build at B: a new chain from this frame, after 3D.
        let ops = run(&mut state, 14, true, with(allow, 0, B), &memory);
        assert_eq!(ops.blas_builds, 1);
        let b = note(&state, B);
        assert_eq!((b.refits, b.frame, b.pre3d, b.ratio), (0, 14, false, 0));
        let ops = run(&mut state, 15, true, with(update, 0, B), &memory);
        assert_eq!((ops.refit_src_pre3d, ops.refit_blown, ops.refit_ratio_max), (0, 0, 100));
        // Off: no boxes kept, no growth measured; the chain still counts.
        let mut state = ready();
        run(&mut state, 1, true, with(allow, 0, A), &memory);
        assert!(note(&state, A).boxes.is_empty());
        let ops = run(&mut state, 2, true, with(update, 0, A), &memory);
        assert_eq!((ops.refit_blown, ops.refit_ratio_max, ops.refit_chain_max), (0, 0, 1));
    }

    /// Under the probe: a build of a single-point box is `flat`, one that
    /// kept poisoned vertices `poison`; the updates of either count it.
    #[test]
    fn refit_of_a_flat_or_poisoned_build_counts() {
        let vertices = |p: [f32; 3]| -> Vec<u8> { [p, p, p, p].iter().flatten().flat_map(|f| f.to_le_bytes()).collect() };
        let vf6 = Triangles { vertex_count: 4, ..v31_typed() };
        let with = |flags: u32| {
            let Command::Build(mut build) = bottom_of(A, &[vf6]) else { unreachable!() };
            build.flags = flags;
            Command::Build(build)
        };
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        for (p, flat, poison) in [([2.0, 2.0, 2.0], 1, 0), ([f32::NAN, 0.0, 0.0], 0, 1)] {
            let mut memory = Memory::default();
            memory.0.insert(RVB, vertices(p));
            memory.0.insert(RIB, v31_u16s(&[0, 1, 3]));
            let mut state = ready().with_probe(true);
            let mut bridge = Bridge::default();
            state.run(1, &[with(allow)], &mut bridge, &memory);
            let ops = state.run(2, &[with(update)], &mut bridge, &memory).as_ops;
            assert_eq!((ops.refit_src_flat, ops.refit_src_poison, ops.blas_refits), (flat, poison, 1), "{p:?}");
        }
    }

    /// `rt_refit_chain_ge64`: each refit whose chain reached 64.
    #[test]
    fn long_refit_chains_count() {
        let mem = Memory::default();
        let allow = build_flags::ALLOW_UPDATE;
        let update = allow | build_flags::PERFORM_UPDATE;
        let mut state = ready();
        let mut bridge = Bridge::default();
        state.run(1, &[bottom(A, allow)], &mut bridge, &mem);
        let mut long = 0;
        for k in 1..=u64::from(LONG_CHAIN) + 1 {
            state.begin_frame();
            let ops = state.run(1 + k, &[bottom(A, update)], &mut bridge, &mem).as_ops;
            assert_eq!(ops.refit_chain_max, k);
            long += ops.refit_chain_ge64;
        }
        assert_eq!(long, 2);
    }
}
