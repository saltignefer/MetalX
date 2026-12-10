//! Accesses of a wave of title dispatches in a concurrent compute encoder,
//! ordered by exact data hazards (`VICTORY_METAL_PARTICLE_CONCURRENT`, W6-A;
//! the planner of `t3/ccs-hazards` `ed32d26d` with two refinements).
//!
//! A wave is the dispatches since the encoder's last barrier. A dispatch
//! joins it unless one of its accesses conflicts with one of the wave's:
//! - buffer bytes: RAW, WAR and WAW over exact ranges, each access named by
//!   its Metal address and its title address (title windows can wrap the
//!   same bytes in different Metal buffers). Whether a view-heap slot is
//!   read, written or only takes commutative atomics comes from what the
//!   shader does through it ([`super::metal_ccs_summary::SlotAccess`]),
//!   never from the descriptor's kind;
//! - R1, textures: a texture view read conflicts only with a texture write.
//!   Inside one compute encoder only shader image stores and atomics write a
//!   texture, and the program says whether it has any
//!   ([`super::metal_ccs_summary::AccessSummary::writes_texture`]); every
//!   texture counts as one location. Under
//!   `VICTORY_METAL_CCS_PRECISE_HAZARDS=1` ([`precise_hazards_enabled`],
//!   off by default) a texture slot is read or written as the shader uses
//!   it, over the levels and slices its view reaches ([`TextureExtent`]);
//!   an image access no slot names, or a view whose subresources cannot be
//!   named, still counts as any texture;
//! - R2, commutative atomics: two accesses through bindings whose every
//!   access is a no-return integer atomic with the same field map, over the
//!   same Metal alias of the bytes and with their fields aligned, commute.
//!
//! An access that cannot be listed makes its dispatch unknown, which keeps
//! it apart from the wave on both sides.
//!
//! [`HoistGuard`] uses the same accesses to decide whether a hazard-ordered
//! encoder (the particle encoder, the cull encoders or every one, by the
//! switch's scope) may move an indirect dispatch's argument translation
//! before the earlier dispatches of its title barrier interval.
//!
//! Each barrier the planner places is counted by its first [`Conflict`]
//! (`[vm-ccs-conflicts]`, diagnostic only): whose accesses are unknown, the
//! texture rule, or the two buffer accesses that overlap, by where each was
//! named ([`Origin`]) and how each takes the bytes.
//! `VICTORY_METAL_CCS_CONFLICT_ALL=1` ([`conflict_all_enabled`], off by
//! default) also counts each barrier of a [`PARTICLE_HEAD`] encoder by
//! every pair behind it, per recording frame (`[vm-ccs-conflict-all]`).
//!
//! `VICTORY_METAL_CCS_EXTENDED=1` ([`ccs_extended_enabled`], off by
//! default; W12-72) widens what the planner can list, each rule as sound as
//! the ones above:
//! - E1: the encoder headed by `11eeb27c` (prescalarize-light-mask, W12-60's
//!   184 serial hops) is ordered by hazards in every scope
//!   (`metal_submit_plan::EXTENDED_HEADS`);
//! - E2: a dispatch whose heap reads do not resolve from root state
//!   ([`Unknown::HeapUnresolved`]) is listed through its binding slots
//!   ([`SlotList::Bindings`], [`super::metal_ccs_summary::binding_slots`])
//!   when the summary proves every buffer access goes through a listed
//!   binding, an unsigned twin or a root view: what the heap analysis could
//!   not name is image loads, samples and gathers alone, taken as reads of
//!   any texture (R1). Otherwise the reason is split
//!   ([`Unknown::HeapBuffer`], [`Unknown::HeapUnnamedWrite`],
//!   [`Unknown::HeapBindingUnnamed`]);
//! - E3: a slot several listed bindings reach, each with commutative atomics
//!   of one and the same map, stays that atomic (R2) instead of a write
//!   ([`super::metal_ccs_summary::BindingAccess::combine_in`]).
//!
//! `VICTORY_METAL_4E7B_SPLIT_READS=1` (off by default; `shadow` plans it
//! beside the live decisions; W12-93, module `split`): a dispatch whose
//! accesses the planner cannot name only read stops being unknown. A
//! constant window's slot is probed as a read; unnamed reads (heap buffer
//! loads, title memory by address, ray node tests) read any bytes
//! ([`DispatchAccess::read_any`]), which meets every store of the other side
//! and no read.
//!
//! `VICTORY_METAL_RT_RESOLVE_BATCH` (`1`, `shadow`; off by default;
//! [`RtResolveBatch`], W12-104, W12-104b) orders the [`RT_RESOLVE_BATCH_HEAD`]
//! encoder by hazards (as E1) and, in that encoder alone, lists a
//! ray-resolve dispatch's every buffer access through its binding slots
//! (`MetalCmd::resolve_slots`, E2's rule; `bindings::collect_planned`).
//! With `1` a write-after-write of plain stores between two first records
//! of indirect ray-resolve dispatches of one shader in one batch goes
//! without a barrier when nothing else orders them and every dispatch of
//! the wave is backed ([`HazardWave::rt_resolve_batch`]); `shadow` leaves
//! the live encoder as without the switch and counts what `1` would leave
//! out on an offline plan ([`HazardWave::dry_for_head`]).
//!
//! `VICTORY_METAL_CCS_HOP_HEADS=1` ([`ccs_hop_heads_enabled`], off by
//! default; W12-125) puts the hop-bound encoders `b7de1a80` and `969c1cef`
//! (`metal_submit_plan::HOP_HEADS`) under the same planner in every scope,
//! as E1 does `11eeb27c`. It only widens the scope; the rules are the ones
//! above, plus one: a hop head's buffer store or atomic whose Metal address
//! is not proven the sole GPU name of its bytes makes the dispatch unknown
//! ([`DispatchAccess::require_sole_backing`]), in the wave and in the
//! translation hoist alike.
//!
//! `VICTORY_METAL_CS_TOP15_CONCURRENT` (`1`, `shadow`; off by default;
//! W12-144, `metal_submit_plan::Top15`) does the same for the top-15 heads
//! `metal_submit_plan::TOP15_HEADS`, sole-backing rule included; `shadow`
//! leaves the live encoders as without it (their sole-backing rule too, so
//! `VICTORY_METAL_PARTICLE_CONCURRENT=all` plans them as without it) and
//! counts what `1` would do.
//!
//! `VICTORY_METAL_CCS_CONST_WINDOW` (`1`, `shadow`; off by default; W12-165,
//! module `const_window`): a dispatch whose heap reads do not resolve
//! (`heap_unresolved`, with its constant windows `const_window`) is listed
//! through its binding slots when E2's proof holds, and each constant
//! window's root through its own slot, probed as a read; never reads of
//! any bytes.
//!
//! `VICTORY_METAL_CCS_HEAP_RESOLVE` (`1`, `shadow`; off by default; W12-180,
//! module `heap_resolve`): the same listing, for a program whose heap access
//! fails only because image reads load their descriptors from the resource
//! heap (`metal_heap_access::HeapAccess::residue`), in a plan that names
//! every dispatch's buffer bytes by their backing (`backed`), so another
//! mapping of a section is met without a per-access sole-name proof.
//!
//! `VICTORY_METAL_HAZARD_WAVE_FAST` (`1`, `shadow`; `2` by default, `0` off; W12-176,
//! module `hazard_fast`): a hazard wave scans a compact copy of its buffer
//! accesses behind page filters, and dedup goes through a key filter; the
//! same decisions, conflicts, barrier scopes and wave lists. `shadow`
//! plans as without it and compares a fast twin (`[vm-hazard-wave-fast]`).
//! `2` (W12-190; `shadow2` its twin): each dispatch's list takes the room
//! of the last one decided ([`DispatchAccess::recycle`]), and a wave reads
//! each next access once, prepared for its decision and its join, keeping
//! no row of its reads. In every mode an atomic's map is an interned
//! [`MapRef`], so accesses are `Copy`: no reference counts per access.
//!
//! `VICTORY_METAL_PARTICLE_ROOT_KINDS` (on unless `0`; [`root_kinds_enabled`]): a title
//! root UAV whose every access is one no-return integer atomic op
//! ([`super::metal_ccs_summary::AccessSummary::roots`]) takes the bytes as
//! that atomic (R2) instead of as a write.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_ccs_summary::{BindingAccess, CommutativeMap, MapRef, SlotAccess};
use super::metal_const_window::{self, Bind, Entries, Fallback, StageWindows};
use super::metal_submit_plan::{DeferredSlot, GpuRange, HeapAccess, IndirectMemoryRange, PARTICLE_HEAD, RT_RESOLVE_BATCH_HEAD};
use super::metal_views::{NoRange, Request, placed_texture};
use crate::descriptor::View;

#[path = "metal_ccs_split.rs"]
mod split;
// W12-236 `VICTORY_METAL_LOCKFREE_FACTS`: `bindings::collect_in`'s slot probes.
#[cfg(windows)]
#[path = "metal_ccs_lockfree.rs"]
mod lockfree;
// `VICTORY_METAL_RT_WRITES_MEMO=shadow`'s content key reads slots as the probes do.
#[cfg(windows)]
pub(super) use lockfree::{Locked, Miss, Source};
pub(super) use split::{SplitReads, split_reads_records};

// `VICTORY_METAL_CCS_MEMBERS`: every program of a planned encoder by head (`[vm-ccs-members]`).
#[path = "metal_ccs_members.rs"]
pub(super) mod members;
#[path = "metal_ccs_const_window.rs"]
mod const_window;
pub(super) use const_window::const_window_records;

#[path = "metal_ccs_heap_resolve.rs"]
mod heap_resolve;
/// [`heap_resolve::admits`] for the census (H1 and H2 offline).
#[cfg(test)]
pub(super) fn heap_resolve_admits(summary: &super::metal_ccs_summary::AccessSummary) -> bool {
    heap_resolve::admits(Some(summary), false)
}
pub(super) use heap_resolve::heap_resolve_records;
#[cfg(windows)]
pub(super) use heap_resolve::{DryPlan as HeapResolveDry, backs_live as heap_resolve_backs_live};

#[path = "metal_ccs_heap_resolve_v2.rs"]
mod heap_resolve_v2;
/// [`heap_resolve_v2::admits`] for the census (V1 offline).
#[cfg(test)]
pub(super) fn heap_resolve_v2_admits(summary: &super::metal_ccs_summary::AccessSummary, ray_resolve: bool) -> bool {
    heap_resolve_v2::admits(Some(summary), ray_resolve)
}
pub(super) use heap_resolve_v2::records as heap_resolve_v2_records;
#[cfg(windows)]
pub(super) use heap_resolve_v2::Plan as HeapResolveV2Plan;

#[path = "metal_render/fast_wave.rs"]
pub(super) mod fast_wave;
use fast_wave::WaveIndex;
pub(super) use fast_wave::LoopFast;
#[cfg(test)]
#[path = "metal_render/fast_wave_tests.rs"]
mod fast_wave_tests;
#[cfg(test)]
#[path = "metal_render/encode_loop_bench_tests.rs"]
mod encode_loop_bench_tests;

#[path = "metal_render/hazard_fast.rs"]
pub(super) mod hazard_fast;
use hazard_fast::{Bloom, HotRows};
use super::metal_lockfree_facts::Inline;
pub(super) use hazard_fast::{Dedup, HazardFast};
#[cfg(test)]
#[path = "metal_render/hazard_fast_tests.rs"]
mod hazard_fast_tests;
#[cfg(test)]
#[path = "metal_rt_resolve_scope_tests.rs"]
mod rt_resolve_scope_tests;

/// `kIRTypedBufferOffset`: a typed buffer view entry.
const TYPED_BUFFER: u64 = 1 << 63;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Read,
    Write,
    /// Only commutative atomics touch it, as the map says.
    Atomic(MapRef),
}

/// Where the planner named a buffer access (diagnostic only: never part of
/// a decision, nor of [`Access`] equality).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(super) enum Origin {
    /// A view-heap slot (exact or deferred).
    Slot,
    /// A title root view (one-view table or window buffer), whose bytes run
    /// from its address to the end of its buffer: a root view has no size.
    Root,
    /// A UAV counter.
    Counter,
    /// Indirect argument or count bytes.
    Indirect,
}

impl Origin {
    pub(super) const COUNT: usize = 4;
    pub(super) const ALL: [Self; Self::COUNT] = [Self::Slot, Self::Root, Self::Counter, Self::Indirect];

    fn key(self) -> &'static str {
        match self {
            Self::Slot => "slot",
            Self::Root => "root",
            Self::Counter => "counter",
            Self::Indirect => "indirect",
        }
    }
}

/// One buffer access: the bytes as the Metal shader addresses them and as
/// the title does. `Copy` (an atomic's map is a [`MapRef`]): a list joins,
/// clears and drops its accesses without reference counts (W12-190).
#[derive(Clone, Copy, Debug)]
pub(super) struct Access {
    gpu: GpuRange,
    title: GpuRange,
    pub(super) kind: Kind,
    origin: Origin,
    /// Also named as an indirect argument read, even when a shader binding
    /// had already named this range and kind (diagnostics keep its origin).
    indirect: bool,
    /// The section bytes behind `title` ([`Backing::Section`], in the
    /// section's alias address space) once [`DispatchAccess::prove_backing`]
    /// proved them: two title views of one section put the same bytes at
    /// disjoint title and Metal addresses, and meet only here. `None`: not
    /// asked, or private title memory, whose title range is its only name.
    backing: Option<GpuRange>,
    /// `VICTORY_METAL_RT_RESOLVE_BATCH` (W12-104b P1-1): a [`Kind::Write`]
    /// proven a plain store, reading none of its bytes: a view-heap slot
    /// write of a raw (untyped) entry only store-only bindings reach
    /// (`ResolveSlots::store_only`). A load and a store through one binding,
    /// a returning, typed or wide atomic, a root UAV and a UAV counter are
    /// never one. Not part of equality: a merge of an equal access keeps it
    /// only when both are.
    store_only: bool,
}

impl PartialEq for Access {
    fn eq(&self, other: &Self) -> bool {
        self.gpu == other.gpu && self.title == other.title && self.kind == other.kind
    }
}

impl Eq for Access {}

impl Access {
    #[inline]
    pub(super) fn title_range(&self) -> (u64, u64) {
        (self.title.start, self.title.end)
    }

    #[inline]
    pub(super) fn gpu_range(&self) -> (u64, u64) {
        (self.gpu.start, self.gpu.end)
    }

    #[inline]
    pub(super) fn is_indirect(&self) -> bool {
        self.indirect
    }

    #[inline]
    pub(super) fn is_write(&self) -> bool {
        !matches!(self.kind, Kind::Read)
    }

    pub(super) fn overlaps(&self, other: &Self) -> bool {
        self.gpu.overlaps(other.gpu)
            || self.title.overlaps(other.title)
            || self.backing.zip(other.backing).is_some_and(|(a, b)| a.overlaps(b))
    }

    /// Whether `self` and `other`, which overlap, may run in either order
    /// or at once with the same result.
    pub(super) fn commutes(&self, other: &Self) -> bool {
        match (&self.kind, &other.kind) {
            (Kind::Read, Kind::Read) => true,
            (Kind::Atomic(a), Kind::Atomic(b)) => {
                // The same Metal alias of the title bytes (and the same
                // title view of their section), so both atomics meet on one
                // address.
                let alias = |x: &Self| {
                    (x.gpu.start.wrapping_sub(x.title.start), x.backing.map(|b| b.start.wrapping_sub(x.title.start)))
                };
                if alias(self) != alias(other) {
                    return false;
                }
                match (&**a, &**b) {
                    (CommutativeMap::Uniform(x), CommutativeMap::Uniform(y)) => x == y,
                    (
                        CommutativeMap::Fields { period: p, fields: f },
                        CommutativeMap::Fields { period: q, fields: g },
                    ) if p == q && f == g => {
                        let distance = self.title.start.abs_diff(other.title.start);
                        match p {
                            // Fields hold across the shader's 2^32 byte wrap
                            // only for a period dividing 2^32 (the summary
                            // makes no other; a map from elsewhere is refused).
                            Some(stride) => {
                                stride.is_power_of_two() && *stride >= 4 && distance.is_multiple_of(u64::from(*stride))
                            }
                            None => distance == 0,
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

/// How two overlapping buffer accesses that do not commute take the bytes:
/// the wave's first, then the next dispatch's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(super) enum Pair {
    WriteWrite,
    WriteRead,
    ReadWrite,
    /// Both atomics, through different Metal aliases of the bytes.
    AtomicAlias,
    /// Both atomics on one alias: other operations or unaligned fields.
    AtomicMap,
    /// An atomic against a load or a store.
    AtomicMixed,
}

impl Pair {
    const COUNT: usize = 6;
    const ALL: [Self; Self::COUNT] =
        [Self::WriteWrite, Self::WriteRead, Self::ReadWrite, Self::AtomicAlias, Self::AtomicMap, Self::AtomicMixed];

    fn of(wave: &Access, next: &Access) -> Self {
        let alias = |x: &Access| x.gpu.start.wrapping_sub(x.title.start);
        match (&wave.kind, &next.kind) {
            (Kind::Atomic(_), Kind::Atomic(_)) if alias(wave) != alias(next) => Self::AtomicAlias,
            (Kind::Atomic(_), Kind::Atomic(_)) => Self::AtomicMap,
            (Kind::Atomic(_), _) | (_, Kind::Atomic(_)) => Self::AtomicMixed,
            (Kind::Write, Kind::Write) => Self::WriteWrite,
            (Kind::Write, Kind::Read) => Self::WriteRead,
            (Kind::Read, Kind::Write) | (Kind::Read, Kind::Read) => Self::ReadWrite,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::WriteWrite => "ww",
            Self::WriteRead => "wr",
            Self::ReadWrite => "rw",
            Self::AtomicAlias => "atomic_alias",
            Self::AtomicMap => "atomic_map",
            Self::AtomicMixed => "atomic_mixed",
        }
    }
}

/// The first reason a dispatch cannot join its wave
/// ([`DispatchAccess::conflict`]), as `[vm-ccs-conflicts]` counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Conflict {
    /// A dispatch of the wave has accesses that are not known.
    UnknownWave,
    /// The next dispatch's accesses are not known.
    UnknownNext,
    /// `VICTORY_METAL_4E7B_SPLIT_READS`: one side reads any bytes
    /// ([`DispatchAccess::read_any`]), the other writes a buffer.
    AnyRead,
    /// R1: a texture write against a texture read or write.
    Texture,
    /// Two buffer accesses overlap and do not commute.
    Buffer {
        wave: Origin,
        next: Origin,
        pair: Pair,
        /// The two accesses name the very same title bytes, and the same
        /// Metal bytes where both Metal ranges are known.
        same: bool,
        /// Metal and title bytes of each: (start, length); Metal `None` for
        /// a UAV counter, which only its title address names.
        wave_gpu: Option<(u64, u64)>,
        wave_title: (u64, u64),
        next_gpu: Option<(u64, u64)>,
        next_title: (u64, u64),
        /// The shader of the wave dispatch that first named the wave's
        /// bytes, and the next dispatch's ([`HazardWave::decide_shader`]); `None`
        /// where the wave did not record it.
        wave_shader: Option<ShaderTag>,
        next_shader: Option<ShaderTag>,
    },
}

/// A shader by the first 8 characters of its hash, as `[vm-ccs-conflict]`
/// names it (`wave_shader=`, `next_shader=`): taken only while conflicts
/// are logged.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ShaderTag([u8; 8], u8);

impl ShaderTag {
    pub(super) fn of(hash: &str) -> Self {
        let bytes = hash.as_bytes();
        let len = bytes.len().min(8);
        let mut tag = [0; 8];
        tag[..len].copy_from_slice(&bytes[..len]);
        Self(tag, len as u8)
    }

    fn as_str(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(&self.0[..usize::from(self.1)])
    }
}

impl std::fmt::Debug for ShaderTag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.as_str())
    }
}

impl Conflict {
    fn buffer(wave: &Access, next: &Access) -> Self {
        let range = |r: GpuRange| (r.start, r.end - r.start);
        // A counter's `gpu` repeats its title address ([`DispatchAccess::slot`]):
        // the planner may compare it, the diagnostic does not take it for Metal bytes.
        let gpu = |a: &Access| (a.origin != Origin::Counter).then(|| range(a.gpu));
        let (wave_gpu, next_gpu) = (gpu(wave), gpu(next));
        Self::Buffer {
            wave: wave.origin,
            next: next.origin,
            pair: Pair::of(wave, next),
            same: wave.title == next.title && (wave_gpu.is_none() || next_gpu.is_none() || wave_gpu == next_gpu),
            wave_gpu,
            wave_title: range(wave.title),
            next_gpu,
            next_title: range(next.title),
            wave_shader: None,
            next_shader: None,
        }
    }
}

/// The first reason found against a wave ([`DispatchAccess::find_conflict`]):
/// a buffer one is only the two accesses until [`Self::conflict`] describes it.
#[derive(Clone, Copy)]
pub(super) enum Found<'a> {
    Reason(Conflict),
    Buffer(&'a Access, &'a Access),
}

impl Found<'_> {
    fn conflict(self) -> Conflict {
        match self {
            Self::Reason(conflict) => conflict,
            Self::Buffer(wave, next) => Conflict::buffer(wave, next),
        }
    }
}

/// `VICTORY_METAL_PARTICLE_ROOT_KINDS`: on by default (Wave 8 Series S ABBA
/// `wave8-1b-ss-clean-pack-abba`), a title root UAV takes its bytes as the
/// summary's commutative atomic ([`root_kind`]); `0`, `off` or `false`
/// ([`super::metal_switch::default_on`]) keeps every root UAV a write.
pub(super) fn root_kinds_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_root_kinds(std::env::var("VICTORY_METAL_PARTICLE_ROOT_KINDS").ok().as_deref());
        if on {
            tracing::info!("Metal particle hazards take root UAV atomics as commutative (VICTORY_METAL_PARTICLE_ROOT_KINDS=1)");
        }
        on
    })
}

fn parse_root_kinds(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// How a dispatch takes the bytes of a title root view: a root UAV (`uav`)
/// writes them and a root SRV or CBV reads them, unless `enabled`
/// ([`root_kinds_enabled`]) and the summary says every access through the
/// UAV is one commutative atomic op (`access`, the summary's
/// [`super::metal_ccs_summary::AccessSummary::root`]). The emitter makes a
/// root view a UAV for any store through it, so the summary's `Read` for a
/// UAV disagrees with it and is not taken; a root SRV never becomes more.
fn root_kind(uav: bool, access: Option<&BindingAccess>, enabled: bool) -> Kind {
    match access {
        _ if !uav => Kind::Read,
        Some(BindingAccess::Atomic(map)) if enabled && matches!(**map, CommutativeMap::Uniform(_)) => Kind::Atomic(*map),
        _ => Kind::Write,
    }
}

/// What the planner needs of a descriptor's view, taken while the views
/// lock keeps the resources it names alive
/// ([`crate::descriptor::read_view_at`]): plain values, nothing that points
/// at a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ViewFacts {
    pub(super) class: ViewClass,
    /// The title bytes the view covers, as `metal_heap::entry` makes the
    /// slot's entry over them.
    pub(super) title: TitleRange,
    /// A UAV counter: `None` without one, `Some(None)` when its title
    /// address is not known.
    pub(super) counter: Option<Option<u64>>,
    /// The subresources a texture (or null) view reaches, read only under
    /// `VICTORY_METAL_CCS_PRECISE_HAZARDS` ([`precise_hazards_enabled`]):
    /// `None` when not read (R1 alone), `Some(None)` when they cannot be
    /// named ([`texture_extent`]), which takes any texture.
    pub(super) texture: Option<Option<TextureExtent>>,
    /// Whether the view is a UAV (`View::Unordered` or `View::Placed(true, ..)`),
    /// cached in `RecordFacts` (`VICTORY_METAL_COMPUTE_ENCODE_V3`).
    pub(super) is_uav: bool,
}

/// `VICTORY_METAL_CCS_PRECISE_HAZARDS=1` (off by default; `1`, `on` or
/// `true`): textures conflict by the subresources each view reaches
/// ([`TextureExtent`]) and by what the shader does through each slot,
/// instead of R1's one location for every texture. An image access the
/// slot lists cannot name
/// ([`super::metal_ccs_summary::AccessSummary::unnamed_image_write`],
/// `unnamed_image_read`) or a view whose subresources cannot be named
/// still takes any texture.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn precise_hazards_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_CCS_PRECISE_HAZARDS").ok().as_deref());
        if on {
            tracing::info!("Metal compute hazards order textures by subresource (VICTORY_METAL_CCS_PRECISE_HAZARDS=1)");
        }
        on
    })
}

/// `VICTORY_METAL_HOIST_WRITES_ONLY=1` (off by default; `1`, `on` or
/// `true`): forced hoisting takes each earlier dispatch of the interval by
/// its proven write set ([`HoistGuard::add_writes`]), so reads the
/// collector cannot list (constant windows, unresolved heap image reads)
/// no longer keep its translations in place; and a merged encoder ordered
/// by hazards takes single-dispatch parts between guest value writes
/// (`ConcurrentCsConfig::choose_across_writes`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn hoist_writes_only_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_HOIST_WRITES_ONLY").ok().as_deref());
        if on {
            tracing::info!("Metal forced hoisting checks earlier writes only (VICTORY_METAL_HOIST_WRITES_ONLY=1)");
        }
        on
    })
}

/// Whether the forced hoist guard (`exact`) takes each earlier dispatch by
/// its write set alone (`writes_only`: [`hoist_writes_only_enabled`]). Never
/// on an `rt` encoder's guard (`VICTORY_METAL_RT_RESOLVE_BATCH`): its list
/// is the wave's own (`collect_planned` through `resolve_slots`, F2's memo),
/// and `collect_writes` lists no ray-resolve dispatch through its
/// `resolve_slots`, so its translations would stay at their dispatches and
/// the wave would elide nothing (W12.3 P2-1).
pub(super) fn hoist_by_writes(exact: bool, rt: bool, writes_only: bool) -> bool {
    exact && !rt && writes_only
}

/// `VICTORY_METAL_NARROW_CS_BARRIER=1` (off by default; `1`, `on` or
/// `true`): a hazard barrier whose conflict is between buffer accesses
/// alone fences buffers alone (`MTLBarrierScopeBuffers`,
/// [`HazardWave::barrier_buffers_only`]). Off, every barrier fences buffers
/// and textures.
pub(super) fn narrow_cs_barrier_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_NARROW_CS_BARRIER").ok().as_deref());
        if on {
            tracing::info!("Metal hazard barriers of buffer conflicts fence buffers alone (VICTORY_METAL_NARROW_CS_BARRIER=1)");
        }
        on
    })
}

/// Whether an encoder's hoist guard (`exact`, the forced one) meets a store
/// through another mapping of the argument bytes' section, which puts them at
/// disjoint Metal and title addresses: every access named by its backing
/// (`backed`, unproven backing unknown), or every store proven the sole GPU
/// name of its bytes by a `sole` head's [`DispatchAccess::require_sole_backing`]
/// (`metal_submit_plan::sole_backing_head`: the hop heads, and the top-15
/// heads under `VICTORY_METAL_CS_TOP15_CONCURRENT`).
/// Both hold on the guard and on the encoder's hazard wave alike. `rt`'s
/// [`HoistGuard::add_rt`] or `writes_only`'s [`HoistGuard::add_writes`] alone
/// does not: on a head of neither kind the wave may still miss an aliased
/// read-write. `VICTORY_METAL_XLATE_ROLLING_SITES` opens sites only on such a
/// guard (W12-157 Astra P1).
pub(super) fn hoist_sees_aliases(exact: bool, backed: bool, sole: bool) -> bool {
    exact && (backed || sole)
}

/// Every level or every slice: a half-open span with no end.
const ALL: (u32, u32) = (0, u32::MAX);

/// The subresources of one texture a view reaches: guest mip levels and
/// array slices, each a half-open span `[first, end)` of the resource's
/// own numbering ([`ALL`] for every one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TextureExtent {
    /// The console memory of the resource the view names
    /// (`crate::resource::texture_memory`), 0 for a null view (the
    /// backend's null textures). The host texture of a view is its
    /// resource's own or, for a view the title places over a target's
    /// memory, that target's (`crate::resource::find_alias`): two
    /// resources share host storage only at the very same address, so two
    /// addresses are two storages.
    pub(super) backing: u64,
    /// The resource the view names (0 for a null view).
    pub(super) resource: u64,
    pub(super) mips: (u32, u32),
    pub(super) slices: (u32, u32),
}

impl TextureExtent {
    /// The backend's null textures: one storage for every null view.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) const NULL: Self = Self { backing: 0, resource: 0, mips: ALL, slices: ALL };

    /// Whether two views may reach the same texels. Two resources over one
    /// memory alias, and an alias's level and slice numbering is not the
    /// other's: they meet wholly. Views of one resource number levels and
    /// slices alike (every host texture of the resource maps a guest level
    /// to one level of it), so they meet where both spans do.
    fn overlaps(&self, other: &Self) -> bool {
        if self.backing != other.backing {
            return false;
        }
        if self.resource != other.resource {
            return true;
        }
        let meet = |a: (u32, u32), b: (u32, u32)| a.0 < b.1 && b.0 < a.1;
        meet(self.mips, other.mips) && meet(self.slices, other.slices)
    }
}

/// What `crate::resource::texture_memory` says of a texture resource, for
/// [`texture_extent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) struct TextureShape {
    /// Its console memory (0: none).
    pub(super) memory: u64,
    /// `D3D12_RESOURCE_DIMENSION`.
    pub(super) dimension: u32,
    pub(super) mips: u16,
    pub(super) layers: u16,
    pub(super) samples: u32,
}

/// `D3D12_RESOURCE_DIMENSION_TEXTURE1D` and `TEXTURE3D`.
#[cfg_attr(not(windows), allow(dead_code))]
const RESOURCE_TEXTURE1D: u32 = 2;
#[cfg_attr(not(windows), allow(dead_code))]
const RESOURCE_TEXTURE3D: u32 = 4;

/// The subresources `view` reaches, as `MetalBackend::texture_entry` makes
/// its host view (`srv_view`, `uav_view`, `view_mips` and the slice clamp),
/// `shape` the resource's ([`TextureShape`]). A null view reaches the null
/// textures ([`TextureExtent::NULL`]). `None`, any texture: a view of
/// placed memory (its texture is looked up by address, `texture_at`), of
/// a resource with no memory or that is not a texture, or a description
/// the entry does not make.
///
/// The host clamps a first level or slice past the texture's last onto
/// the last: such a view reaches every level (or slice). Below that the
/// first is the description's and the count at most the description's, so
/// the span `[first, first + count)` holds what the view reaches.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn texture_extent(view: &View, shape: impl FnOnce(usize) -> Option<TextureShape>) -> Option<TextureExtent> {
    let (resource, words, unordered) = match view {
        View::Shader(0, _) | View::Unordered(0, _, _) => return Some(TextureExtent::NULL),
        View::Shader(resource, words) => (*resource, words.as_ref(), false),
        View::Unordered(resource, _, words) => (*resource, words.as_ref(), true),
        View::Placed(..) | View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => return None,
    };
    let shape = shape(resource)?;
    if shape.memory == 0 {
        return None;
    }
    let (mips, slices) = match words {
        None => (ALL, ALL),
        Some(words) => view_spans(words, unordered, shape),
    };
    Some(TextureExtent { backing: shape.memory, resource: resource as u64, mips, slices })
}

/// The level and slice spans of a texture view described by `w` (a
/// `D3D12_SHADER_RESOURCE_VIEW_DESC`, or with `unordered` a
/// `D3D12_UNORDERED_ACCESS_VIEW_DESC`, as words): [`ALL`] for a
/// description the host makes no view of.
#[cfg_attr(not(windows), allow(dead_code))]
fn view_spans(w: &[u32; 10], unordered: bool, shape: TextureShape) -> ((u32, u32), (u32, u32)) {
    // (first level, count), (first slice, count), as `uav_view` and
    // `srv_view` read them; a level count of 0 or !0 is every level.
    let described = if unordered {
        match w[1] {
            2 | 4 | 8 => Some(((w[2], 1), (0, 1))),
            3 | 5 => Some(((w[2], 1), (w[3], w[4]))),
            _ => None,
        }
    } else {
        let count = match w[5] {
            0 | u32::MAX => u32::MAX,
            count => count,
        };
        match w[1] {
            2 | 4 | 8 => Some(((w[4], count), (0, 1))),
            3 | 5 => Some(((w[4], count), (w[6], w[7]))),
            6 => Some(((0, 1), (0, 1))),
            9 => Some(((w[4], count), (0, 6))),
            10 => Some(((w[4], count), (w[6], w[7].saturating_mul(6)))),
            _ => None,
        }
    };
    let Some((levels, slices)) = described else { return (ALL, ALL) };
    // The host texture's levels and slices (`texture_shape`): a volume and
    // a multisampled texture have one slice, which holds all its depth.
    let mips = u32::from(shape.mips.max(1));
    let layers = if shape.dimension == RESOURCE_TEXTURE3D || (shape.dimension != RESOURCE_TEXTURE1D && shape.samples > 1) {
        1
    } else {
        u32::from(shape.layers.max(1))
    };
    (span(levels, mips), span(slices, layers))
}

/// `[first, first + count)` (a count of 0 is 1) when `first` lies inside
/// the `total` the host clamps by, else [`ALL`].
#[cfg_attr(not(windows), allow(dead_code))]
fn span((first, count): (u32, u32), total: u32) -> (u32, u32) {
    if first >= total { ALL } else { (first, first.saturating_add(count.max(1))) }
}

/// One texture a dispatch reaches by a view-heap slot, and whether the
/// shader may write it there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TextureUse {
    extent: TextureExtent,
    write: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewClass {
    Sampler,
    /// A view of a texture resource, or of placed memory with a texture's
    /// dimension.
    Texture,
    /// A view of no resource: its entry addresses no buffer bytes when null.
    NoResource,
    /// A buffer view, a constant buffer, or a view of placed memory.
    Buffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TitleRange {
    /// The view reads nothing.
    Null,
    /// `bytes` of title memory at `va` (at most 2^32 - 1).
    Range(u64, u64),
    Unknown,
}

/// The class of `view` as its Metal slot entry is made
/// (`MetalBackend::encode_slot_indexed`): a shader or unordered view of a
/// resource that is no buffer (`is_buffer`, read under the views lock) and
/// a view of placed memory with a texture's dimension
/// ([`super::metal_views::placed_texture`]) are texture entries; the latter
/// have no bytes [`super::metal_views::buffer_request`] can name.
pub(super) fn view_class(view: &View, is_buffer: impl Fn(usize) -> bool) -> ViewClass {
    match view {
        View::Sampler(_) | View::ConsoleSampler(_) => ViewClass::Sampler,
        View::Shader(0, _) | View::Unordered(0, _, _) => ViewClass::NoResource,
        View::Shader(resource, _) | View::Unordered(resource, _, _) if !is_buffer(*resource) => ViewClass::Texture,
        View::Placed(_, _, desc) if placed_texture(desc) => ViewClass::Texture,
        View::Shader(..) | View::Unordered(..) | View::Constant(..) | View::Placed(..) => ViewClass::Buffer,
    }
}

/// The title bytes of a buffer view's entry from what
/// [`super::metal_views::buffer_request`] answered for it, capped at the
/// entry's size field. A range at title address 0 or a view whose bytes
/// cannot be named is unknown.
pub(super) fn title_range(request: Result<Request, NoRange>) -> TitleRange {
    match request {
        Ok(Request::Null) => TitleRange::Null,
        Ok(Request::Range { va, bytes }) if va != 0 => TitleRange::Range(va, bytes.min(u32::MAX.into())),
        Err(NoRange::Typed { va, bytes, .. }) => TitleRange::Range(va, bytes.min(u32::MAX.into())),
        Ok(_) | Err(_) => TitleRange::Unknown,
    }
}

/// Where a live view-heap slot's record key can be read
/// ([`live_slot_key`]), each looked up only when asked.
pub(super) struct HeapKeys<T, G, P, Q> {
    /// `texture_keys`: slots holding a texture entry.
    pub(super) texture: T,
    /// `gpu_slots`: buffer entries by their GPU address.
    pub(super) gpu: G,
    /// `pool_ranges`: pure slots under the full pure index.
    pub(super) pool: P,
    /// `guest_slots`: buffer entries by their title range.
    pub(super) guest: Q,
}

/// The record a live view-heap slot was written from, as its entry
/// (`gpu_va`) says where to look:
/// - an entry at no GPU address (a texture, or NULL) by `texture_keys`
///   alone: a NULL entry has no key there, which the planner keeps unknown
///   (Astra P2-2);
/// - a buffer entry by `gpu_slots`; under the full pure index
///   (`gpu_pool`, `VICTORY_METAL_PURE_INDEX`) a pure slot has no record
///   there, nor in `guest_slots`: `pure_write` keeps its key in
///   `pool_ranges` only, and every other writer of the slot clears that
///   record (`finish_write_record`, `prepare_ordinary`, the pending fast
///   path) or nulls the entry (a pool section's retirement). With
///   `pool_keys` (the hazard planner) that record names it, as a
///   `gpu_slots` record does; without, the slot has the `guest_slots` key
///   or none, as before.
///
/// `gpu_pool` is asked only after a `gpu_slots` miss.
pub(super) fn live_slot_key<T, G, P, Q>(
    gpu_va: u64, gpu_pool: impl FnOnce() -> bool, pool_keys: bool, keys: HeapKeys<T, G, P, Q>,
) -> Option<[u32; 2]>
where
    T: FnOnce() -> Option<[u32; 2]>,
    G: FnOnce() -> Option<[u32; 2]>,
    P: FnOnce() -> Option<[u32; 2]>,
    Q: FnOnce() -> Option<[u32; 2]>,
{
    live_slot_key_with_source(gpu_va, gpu_pool, pool_keys, keys).0
}

/// Like [`live_slot_key`], also returning whether the resolved key came from
/// `keys.pool` (`is_pool_key = true`). Callers that probe with `pool_keys = false`
/// see `None` whenever `is_pool_key` is true (under the pure-index invariant
/// `pool_ranges` and `guest_slots` are disjoint).
pub(super) fn live_slot_key_with_source<T, G, P, Q>(
    gpu_va: u64, gpu_pool: impl FnOnce() -> bool, pool_keys: bool, keys: HeapKeys<T, G, P, Q>,
) -> (Option<[u32; 2]>, bool)
where
    T: FnOnce() -> Option<[u32; 2]>,
    G: FnOnce() -> Option<[u32; 2]>,
    P: FnOnce() -> Option<[u32; 2]>,
    Q: FnOnce() -> Option<[u32; 2]>,
{
    if gpu_va == 0 {
        return ((keys.texture)(), false);
    }
    if let Some(key) = (keys.gpu)() {
        return (Some(key), false);
    }
    if !gpu_pool() {
        return (None, false);
    }
    if pool_keys
        && let Some(key) = (keys.pool)()
    {
        return (Some(key), true);
    }
    ((keys.guest)(), false)
}

/// View lookup for a deferred sampler-heap slot. A physical NULL entry (or
/// any zero-id entry, e.g., when Metal sampler-state creation fails and
/// installs `DescriptorEntry::NULL`) has no live view even when the
/// command's handle still names a sampler record, so `DispatchAccess::probed`
/// fences the dispatch as unknown instead of accepting `ViewClass::Sampler`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn deferred_sampler_view<F>(gpu_va: u64, read: impl FnOnce() -> Option<F>) -> Option<F> {
    if gpu_va == 0 {
        return None;
    }
    read()
}

/// Why a dispatch has no exact heap slot list (`metal_heap_slots` in
/// `draw.rs`), from the shader's heap accesses (`access`, `None` while not
/// analysed) and its translation's root-indexed views (`indexed`): heap
/// accesses the analysis could not list ([`Unknown::HeapUnresolved`]:
/// descriptors the CPU cannot name from root state, or a shader whose
/// analysis failed), a translation whose root-indexed views are not the
/// analysis's ([`Unknown::HeapIndexed`]), else a table root not bound into
/// a view heap ([`Unknown::NoHeapSlots`]). Each leaves the slots it reads
/// unknown.
pub(super) fn no_heap_slots_reason(access: Option<&Option<HeapAccess>>, indexed: &[victory_shader::resource::RootIndexedView]) -> Unknown {
    match access {
        Some(None) => Unknown::HeapUnresolved,
        Some(Some(access)) if access.indexed.as_slice() != indexed => Unknown::HeapIndexed,
        Some(Some(_)) | None => Unknown::NoHeapSlots,
    }
}

/// Why a dispatch's accesses are unknown (`[vm-ccs-hazards]`): one bit
/// each in [`DispatchAccess::why`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Unknown {
    /// No access summary: the shader's slot uses are not known.
    NoSummary,
    /// The summary has a store it cannot name the binding of.
    RawWrite,
    /// The shader has no translation.
    Untranslated,
    /// Title memory by address (root SRV `SLOT_MEMORY`): any title bytes.
    RootMemory,
    /// A root SRV or UAV the planner does not know.
    RootOther,
    /// A root parameter without a top-level offset.
    RootOffset,
    /// A root parameter no guest root is bound at.
    RootUnbound,
    /// A root table without its entry.
    RootTable,
    /// A root table entry that is NULL.
    RootNull,
    /// A root view outside a title window.
    RootWindow,
    /// A root view whose bytes leave its buffer or window.
    RootBounds,
    /// No exact heap slot list: a table root the shader reads is not bound
    /// into a view heap ([`no_heap_slots_reason`]).
    NoHeapSlots,
    /// An exact heap slot that did not probe.
    ProbeMiss,
    /// A deferred slot without a heap entry.
    DeferredMiss,
    /// A slot without a live view.
    NoViewFacts,
    /// A buffer view whose title range is not known.
    TitleUnknown,
    /// A NULL entry (refused typed view, unmapped) over a view of bytes.
    NullEntry,
    /// The entry's size or address is not the view's title range.
    TitleMismatch,
    /// A UAV counter at an unknown title address.
    CounterUnknown,
    /// Indirect argument or count bytes outside their buffer or window.
    IndirectBounds,
    /// A range of no bytes, at 0 or past the address space.
    BadRange,
    /// No exact heap slot list: the shader's heap analysis
    /// (`metal_heap_access` in `draw.rs`) listed no heap accesses. Either
    /// it names descriptors the CPU cannot name from root state (per-lane,
    /// built from an address, or indexed by the heap), or the shader did
    /// not analyse (its container, IR, structure or resource tracking
    /// failed): both are kept as `None` alike.
    HeapUnresolved,
    /// No exact heap slot list: the translation's root-indexed views are
    /// not the heap analysis's.
    HeapIndexed,
    /// A texture view over a buffer entry (an entry at a GPU address): the
    /// slot's entry was not made from that view.
    TextureOverBuffer,
    /// A constant window's root CBV whose reads the exact heap slots do not
    /// list ([`window_root`]).
    ConstWindow,
    /// [`Self::HeapUnresolved`] under `VICTORY_METAL_CCS_EXTENDED`: some
    /// buffer access goes through a descriptor no listed binding names
    /// ([`super::metal_ccs_summary::AccessSummary::unnamed_buffer`]), so the
    /// binding slots cannot list its reads.
    HeapBuffer,
    /// [`Self::HeapUnresolved`] under `VICTORY_METAL_CCS_EXTENDED`: a store
    /// or atomic through a descriptor no listed binding names.
    HeapUnnamedWrite,
    /// [`Self::HeapUnresolved`] under `VICTORY_METAL_CCS_EXTENDED`: every
    /// buffer access is through a listed binding, but no binding slot list
    /// was made (a binding outside the view heap, a ray-resolve program,
    /// whose binding slots list its stores alone, or no summary at
    /// recording).
    HeapBindingUnnamed,
    /// A buffer access whose bytes have no proven backing identity
    /// ([`Backing::Unproven`]): a guest snapshot, an opportunistic `Direct`
    /// range, host or remappable memory. Another view can reach the bytes
    /// at disjoint title and Metal addresses.
    Backing,
    /// A UAV counter whose bytes have no proven backing identity.
    Counter,
    /// A buffer store or atomic of a hop-bound encoder whose Metal address
    /// is not proven the sole GPU name of its bytes
    /// ([`DispatchAccess::require_sole_backing`]).
    UnprovenBacking,
}

impl Unknown {
    const COUNT: usize = 31;
    const ALL: [Self; Self::COUNT] = [
        Self::NoSummary, Self::RawWrite, Self::Untranslated, Self::RootMemory, Self::RootOther, Self::RootOffset,
        Self::RootUnbound, Self::RootTable, Self::RootNull, Self::RootWindow, Self::RootBounds, Self::NoHeapSlots,
        Self::ProbeMiss, Self::DeferredMiss, Self::NoViewFacts, Self::TitleUnknown, Self::NullEntry,
        Self::TitleMismatch, Self::CounterUnknown, Self::IndirectBounds, Self::BadRange, Self::HeapUnresolved,
        Self::HeapIndexed, Self::TextureOverBuffer, Self::ConstWindow, Self::HeapBuffer, Self::HeapUnnamedWrite,
        Self::HeapBindingUnnamed, Self::Backing, Self::Counter, Self::UnprovenBacking,
    ];

    fn key(self) -> &'static str {
        match self {
            Self::NoSummary => "no_summary",
            Self::RawWrite => "raw_write",
            Self::Untranslated => "untranslated",
            Self::RootMemory => "root_memory",
            Self::RootOther => "root_other",
            Self::RootOffset => "root_offset",
            Self::RootUnbound => "root_unbound",
            Self::RootTable => "root_table",
            Self::RootNull => "root_null",
            Self::RootWindow => "root_window",
            Self::RootBounds => "root_bounds",
            Self::NoHeapSlots => "no_heap_slots",
            Self::ProbeMiss => "probe_miss",
            Self::DeferredMiss => "deferred_miss",
            Self::NoViewFacts => "no_view_facts",
            Self::TitleUnknown => "title_unknown",
            Self::NullEntry => "null_entry",
            Self::TitleMismatch => "title_mismatch",
            Self::CounterUnknown => "counter_unknown",
            Self::IndirectBounds => "indirect_bounds",
            Self::BadRange => "bad_range",
            Self::HeapUnresolved => "heap_unresolved",
            Self::HeapIndexed => "heap_indexed",
            Self::TextureOverBuffer => "texture_over_buffer",
            Self::ConstWindow => "const_window",
            Self::HeapBuffer => "heap_buffer",
            Self::HeapUnnamedWrite => "heap_unnamed_write",
            Self::HeapBindingUnnamed => "heap_binding_unnamed",
            Self::Backing => "backing",
            Self::Counter => "counter",
            Self::UnprovenBacking => "unproven_backing",
        }
    }
}

/// Planned dispatches, those unknown, and per [`Unknown`] reason the
/// unknown ones it applies to (a dispatch may have several).
static PLANNED: AtomicU64 = AtomicU64::new(0);
static UNKNOWN: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_WHY: [AtomicU64; Unknown::COUNT] = [const { AtomicU64::new(0) }; Unknown::COUNT];
/// Planned dispatches listed through their binding slots
/// (`VICTORY_METAL_CCS_EXTENDED`, E2): never one with the switch off.
static EXTENDED_BINDINGS: AtomicU64 = AtomicU64::new(0);

/// Counts one planned dispatch; logs the totals as `[vm-ccs-hazards]`
/// when the unknown ones cross a power of two (the first one included).
/// Nothing to do unless the line can be logged.
pub(super) fn note_planned(access: &DispatchAccess) {
    if !tracing::enabled!(tracing::Level::INFO) {
        return;
    }
    let planned = PLANNED.fetch_add(1, Ordering::Relaxed) + 1;
    if access.bindings_read && !access.unknown {
        let extended = EXTENDED_BINDINGS.fetch_add(1, Ordering::Relaxed) + 1;
        if extended.is_power_of_two() {
            tracing::info!("[vm-ccs-hazards] ccs_hazard_planned={planned} ccs_extended_bindings={extended}");
        }
    }
    if !access.unknown {
        return;
    }
    // The set reasons only.
    let mut why = access.why;
    while why != 0 {
        UNKNOWN_WHY[why.trailing_zeros() as usize].fetch_add(1, Ordering::Relaxed);
        why &= why - 1;
    }
    let unknown = UNKNOWN.fetch_add(1, Ordering::Relaxed) + 1;
    if unknown.is_power_of_two() {
        let counts = UNKNOWN_WHY.each_ref().map(|count| count.load(Ordering::Relaxed));
        tracing::info!("[vm-ccs-hazards] {}", unknown_line(planned, unknown, &counts));
    }
}

/// `ccs_hazard_planned=.. ccs_hazard_unknown=.. ccs_hazard_unknown_why=a:n,b:m`
/// with the non-zero reasons only.
fn unknown_line(planned: u64, unknown: u64, counts: &[u64; Unknown::COUNT]) -> String {
    format!("ccs_hazard_planned={planned} ccs_hazard_unknown={unknown} ccs_hazard_unknown_why={}", why_list(counts))
}

/// `a:n,b:m`: the non-zero reasons only, in [`Unknown::ALL`] order.
fn why_list(counts: &[u64; Unknown::COUNT]) -> String {
    let why: Vec<String> = Unknown::ALL.iter().zip(counts)
        .filter(|(_, count)| **count != 0)
        .map(|(why, count)| format!("{}:{count}", why.key()))
        .collect();
    why.join(",")
}

/// `VICTORY_METAL_RT_RESOLVE_EXACT`
/// ([`super::metal_submit_plan::RtResolveExact`]): ray-resolve dispatches
/// whose store operands did not name their buffers and were collected
/// here, those whose accesses this collector listed, those whose list the
/// batching rule took (`1` only), those fenced by a UAV counter
/// ([`WriteFence::Counter`]) or by a write whose Metal name was not proven
/// unique (`1` only, [`WriteFence::Backing`]), and per [`Unknown`] reason
/// the unknown ones.
static RT_RESOLVE_CHECKED: AtomicU64 = AtomicU64::new(0);
static RT_RESOLVE_KNOWN: AtomicU64 = AtomicU64::new(0);
static RT_RESOLVE_APPLIED: AtomicU64 = AtomicU64::new(0);
static RT_RESOLVE_COUNTER: AtomicU64 = AtomicU64::new(0);
static RT_RESOLVE_BACKING: AtomicU64 = AtomicU64::new(0);
/// Known ones whose write set came from their binding slots
/// ([`SlotList::Bindings`]).
static RT_RESOLVE_BINDINGS: AtomicU64 = AtomicU64::new(0);
static RT_RESOLVE_WHY: [AtomicU64; Unknown::COUNT] = [const { AtomicU64::new(0) }; Unknown::COUNT];

/// Counts one collected ray-resolve dispatch: `fence` what kept its write
/// list out (`None`: the batching rule took it); logs the totals as
/// `[vm-rt-opt]` when the collected ones cross a power of two (the first
/// one included). Nothing to do unless the line can be logged.
pub(super) fn note_rt_resolve(writes: &ResolveWrites, fence: Option<WriteFence>) {
    if !rt_resolve_log_enabled() {
        return;
    }
    let access = &writes.access;
    let checked = RT_RESOLVE_CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    if access.unknown {
        let mut why = access.why;
        while why != 0 {
            RT_RESOLVE_WHY[why.trailing_zeros() as usize].fetch_add(1, Ordering::Relaxed);
            why &= why - 1;
        }
    } else {
        RT_RESOLVE_KNOWN.fetch_add(1, Ordering::Relaxed);
        if writes.bindings {
            RT_RESOLVE_BINDINGS.fetch_add(1, Ordering::Relaxed);
        }
        match fence {
            None => { RT_RESOLVE_APPLIED.fetch_add(1, Ordering::Relaxed); }
            Some(WriteFence::Counter) => { RT_RESOLVE_COUNTER.fetch_add(1, Ordering::Relaxed); }
            Some(WriteFence::Backing) => { RT_RESOLVE_BACKING.fetch_add(1, Ordering::Relaxed); }
            Some(WriteFence::Unknown | WriteFence::Shadow) => {}
        }
    }
    if checked.is_power_of_two() {
        let counts = RT_RESOLVE_WHY.each_ref().map(|count| count.load(Ordering::Relaxed));
        let fenced = [&RT_RESOLVE_COUNTER, &RT_RESOLVE_BACKING].map(|count| count.load(Ordering::Relaxed));
        tracing::info!("[vm-rt-opt] {}", rt_resolve_line(
            checked, RT_RESOLVE_KNOWN.load(Ordering::Relaxed), RT_RESOLVE_APPLIED.load(Ordering::Relaxed), fenced,
            RT_RESOLVE_BINDINGS.load(Ordering::Relaxed), &counts,
        ));
    }
}

/// Whether [`note_rt_resolve`] can log its `[vm-rt-opt]` line: checked
/// under this module's tracing target, the one the line is emitted at, so
/// a caller gating the `shadow` probe on it asks exactly what the event
/// will (Astra P2: `tracing::enabled!` takes the caller's module path).
pub(super) fn rt_resolve_log_enabled() -> bool {
    tracing::enabled!(tracing::Level::INFO)
}

/// `rt_resolve_exact_checked=.. rt_resolve_exact_known=..
/// rt_resolve_exact_applied=.. rt_resolve_exact_counter=..
/// rt_resolve_exact_backing=.. rt_resolve_exact_bindings=..
/// rt_resolve_exact_unknown_why=a:n,b:m`.
fn rt_resolve_line(
    checked: u64, known: u64, applied: u64, [counter, backing]: [u64; 2], bindings: u64, counts: &[u64; Unknown::COUNT],
) -> String {
    format!(
        "rt_resolve_exact_checked={checked} rt_resolve_exact_known={known} rt_resolve_exact_applied={applied} rt_resolve_exact_counter={counter} rt_resolve_exact_backing={backing} rt_resolve_exact_bindings={bindings} rt_resolve_exact_unknown_why={}",
        why_list(counts),
    )
}

/// What a collect lists: every access, for the hazard planner
/// (`collect`), or the buffer bytes the dispatch may store to alone, for
/// a ray-resolve write set (`collect_writes`). A write set takes no read:
/// a constant window's root CBV is read-only (Metal's constant address
/// space), whatever the submission bound it to, so [`window_root`] and
/// [`window_entry`] decide nothing there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scope {
    All,
    Writes,
}

/// The view-heap slots a collect probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotList<'a> {
    /// The exact list (`MetalCmd::heap_slots`): every slot the shader
    /// reaches.
    Exact(&'a [u32]),
    /// No exact list because the heap reads do not resolve
    /// ([`Unknown::HeapUnresolved`]): the binding and unsigned-twin slots
    /// recording made (`MetalCmd::binding_slots`). For [`Scope::Writes`]
    /// the slots every store goes through; for [`Scope::All`] (E2,
    /// `VICTORY_METAL_CCS_EXTENDED`, only when [`reads_listed`]) every
    /// buffer access ([`super::metal_ccs_summary::binding_slots`]), the
    /// other heap accesses being image reads alone.
    Bindings(&'a [u32]),
}

/// The slots a collect of `scope` probes for a dispatch with the exact list
/// `heap_slots` and the binding slots `binding_slots`; `why` (asked only
/// with no exact list) names why there is none. Unknown with that reason
/// unless the reason is [`Unknown::HeapUnresolved`], the binding slots are
/// named and the scope is [`Scope::Writes`] or `reads_listed` (E2: the
/// binding slots list every buffer access,
/// [`super::metal_ccs_summary::binding_slots`]): any other reason (a table
/// root outside a view heap, root-indexed views the analysis does not
/// share) leaves the stores unnamed too.
pub(super) fn slot_list<'a>(
    scope: Scope, heap_slots: Option<&'a [u32]>, binding_slots: Option<&'a [u32]>, reads_listed: bool, why: impl FnOnce() -> Unknown,
) -> Result<SlotList<'a>, Unknown> {
    if let Some(slots) = heap_slots {
        return Ok(SlotList::Exact(slots));
    }
    match (why(), scope, binding_slots) {
        (Unknown::HeapUnresolved, Scope::Writes, Some(slots)) => Ok(SlotList::Bindings(slots)),
        (Unknown::HeapUnresolved, Scope::All, Some(slots)) if reads_listed => Ok(SlotList::Bindings(slots)),
        (why, ..) => Err(why),
    }
}

/// E2 (`VICTORY_METAL_CCS_EXTENDED`): whether a full collect of a dispatch
/// may take its binding slots for every buffer access it makes. Only a
/// summary without an unnamed buffer access proves it, and only for a
/// program whose binding slots recording made by
/// [`super::metal_ccs_summary::binding_slots`] (a ray-resolve program's
/// list its stores alone, [`super::metal_ccs_summary::write_binding_slots`]).
pub(super) fn reads_listed(extended: bool, ray_resolve: bool, summary: Option<&super::metal_ccs_summary::AccessSummary>) -> bool {
    extended && !ray_resolve && summary.is_some_and(|s| !s.unnamed_buffer && !s.unnamed_write && !s.raw_write)
}

/// Under `VICTORY_METAL_CCS_EXTENDED` the reason a dispatch without exact
/// heap slots stays unknown, split from [`Unknown::HeapUnresolved`] by
/// what its summary says: an unnamed buffer access, an unnamed store, or
/// neither (no binding slot list was made). Any other reason, or the
/// switch off, as it is.
pub(super) fn extended_reason(why: Unknown, extended: bool, summary: Option<&super::metal_ccs_summary::AccessSummary>) -> Unknown {
    match (why, summary) {
        (Unknown::HeapUnresolved, Some(s)) if extended && (s.unnamed_write || s.raw_write) => Unknown::HeapUnnamedWrite,
        (Unknown::HeapUnresolved, Some(s)) if extended && s.unnamed_buffer => Unknown::HeapBuffer,
        (Unknown::HeapUnresolved, _) if extended => Unknown::HeapBindingUnnamed,
        (why, _) => why,
    }
}

/// A dispatch's write set from the collector (`collect_writes`), for a
/// ray-resolve batch or a rescued one (`VICTORY_METAL_INDIRECT_BATCH_RESCUED`):
/// its reads may not all be listed
/// ([`SlotList::Bindings`]), so it only answers what it may store to and
/// never enters the hazard planner.
#[derive(Clone, Debug, Default)]
pub(super) struct ResolveWrites {
    access: DispatchAccess,
    /// Its slots were [`SlotList::Bindings`].
    bindings: bool,
}

impl ResolveWrites {
    /// [`DispatchAccess::write_fence`].
    pub(super) fn write_fence(&self) -> Option<WriteFence> {
        self.access.write_fence()
    }

    /// What `note_rt_resolve` and `listed` read besides the writes:
    /// unknown, its reasons, the fence, [`SlotList::Bindings`]
    /// (`VICTORY_METAL_RT_WRITES_MEMO` `shadow`).
    pub(super) fn observed(&self) -> (bool, u32, Option<WriteFence>, bool) {
        (self.access.unknown, self.access.why, self.write_fence(), self.bindings)
    }

    /// [`DispatchAccess::buffer_writes`].
    pub(super) fn buffer_writes(&self, unique: impl FnMut(GpuRange, GpuRange) -> bool) -> Result<Vec<(GpuRange, GpuRange)>, WriteFence> {
        self.access.buffer_writes(unique)
    }

    /// The write set the indirect batch planner takes from this collect
    /// (`RtResolveExact::On`, `VICTORY_METAL_INDIRECT_BATCH_RESCUED=1`):
    /// none while a [`Self::write_fence`] holds, else every buffer write by
    /// both names once `unique` proves its Metal address the sole GPU name
    /// of its bytes ([`WriteFence::Backing`] otherwise).
    pub(super) fn listed(&self, unique: impl FnMut(GpuRange, GpuRange) -> bool) -> Result<Vec<IndirectMemoryRange>, WriteFence> {
        let writes = match self.write_fence() {
            Some(fence) => Err(fence),
            None => self.buffer_writes(unique),
        };
        writes.map(|writes| writes.into_iter().map(|(gpu, title)| IndirectMemoryRange { gpu, title: Some(title) }).collect())
    }
}

/// `VICTORY_METAL_INDIRECT_BATCH_RESCUED`: whether a rescuer names the
/// binding-slot writes of the write set collect (`collect_writes`):
/// `VICTORY_METAL_CCS_CONST_WINDOW` at `1`. Under `shadow` that collect
/// takes no binding slots the rule made, and the slots recording made for
/// `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` alone are its own collect's
/// ([`shared_binding_slots`]), so neither lists a write there.
pub(super) fn rescuer_live() -> bool {
    rescuers_live(const_window::ConstWindowRule::get())
}

fn rescuers_live(cw: const_window::ConstWindowRule) -> bool {
    cw == const_window::ConstWindowRule::On
}

/// The rescue rules' modes a collect reads ([`shared_binding_slots`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct RuleModes {
    cw: const_window::ConstWindowRule,
    heap: heap_resolve::HeapResolve,
    v2: heap_resolve_v2::HeapResolveV2,
    split: bool,
}

impl RuleModes {
    pub(super) fn get() -> Self {
        Self {
            cw: const_window::ConstWindowRule::get(),
            heap: heap_resolve::HeapResolve::get(),
            v2: heap_resolve_v2::HeapResolveV2::get(),
            split: split::split_reads_records(),
        }
    }
}

/// The binding slots (`slots`, `MetalCmd::binding_slots`) a collect other
/// than `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`'s own takes: none that a
/// `shadow` rule alone recorded (W12-165b P2; `cw`: the constant window
/// rule's own collect), and none that V2 alone recorded (`named`: the
/// program has no unnamed buffer access, so E2's slots are alike).
/// `extended`: `VICTORY_METAL_CCS_EXTENDED`.
pub(super) fn shared_binding_slots(
    slots: Option<&[u32]>, modes: RuleModes, extended: bool, ray_resolve: bool, cw: bool, named: bool,
) -> Option<&[u32]> {
    use const_window::ConstWindowRule;
    let rule = heap_resolve::binding_slot_rule(modes.cw, modes.heap);
    let slots = const_window::live_binding_slots(slots, rule, extended || modes.split || ray_resolve, cw);
    let records = modes.cw != ConstWindowRule::Off || modes.heap != heap_resolve::HeapResolve::Off;
    let same = modes.split || ray_resolve || (named && (extended || records));
    heap_resolve_v2::visible(slots, same, modes.v2 != heap_resolve_v2::HeapResolveV2::Off)
}

/// What backs a buffer access's title bytes ([`DispatchAccess::prove_backing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Backing {
    /// A view of a section (`TitleRange::Alias`): these section bytes, by
    /// the section's alias address, whatever title view maps them.
    Section(GpuRange),
    /// Private title memory (`title_memory_private`): no section view can
    /// map the bytes at another title address.
    Private,
    /// Neither proven.
    Unproven,
}

/// Why [`DispatchAccess::buffer_writes`] lists no write set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WriteFence {
    /// Some access is unknown ([`Unknown`]).
    Unknown,
    /// Some UAV it reaches has a counter. The counter is named by its title
    /// address alone (no Metal address), and XMem can map the same bytes
    /// at another title address, e.g. a later indirect count's.
    Counter,
    /// A write whose Metal address is not proven the sole GPU name of its
    /// bytes: a guest snapshot over scattered or several sections, a pool
    /// or pin buffer, or a slot entry at an address no cached stable
    /// wrapper of its title range has. Such bytes can reach the GPU through
    /// another wrapper at another Metal and title address, disjoint from
    /// this one under both names.
    Backing,
    /// `shadow`: the list is not made.
    Shadow,
}

/// What the hazard planner did over one encoder (live or shadow), for
/// `[vm-ccs-hazards]` by first pipeline ([`note_encoder`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EncoderHazards {
    pub(super) encoders: u64,
    pub(super) dispatches: u64,
    pub(super) concurrent: u64,
    pub(super) barriers: u64,
    pub(super) unknown: u64,
    pub(super) particle_batch_elided: u64,
    /// Unknown dispatches with an unproven backing ([`Unknown::Backing`],
    /// [`Unknown::Counter`]).
    pub(super) backing_unknown: u64,
    /// [`WaveDecision::RtResolveBatchElided`] (`VICTORY_METAL_RT_RESOLVE_BATCH=1`).
    pub(super) rt_resolve_batch_elided: u64,
    /// The [`Unknown`] reasons of its unknown dispatches, one bit each.
    pub(super) why: u32,
    /// `VICTORY_METAL_CCS_UNKNOWN_SHADERS` ([`Self::blame`]): its unknown
    /// dispatches by their own shader, the first [`CULPRITS`] shaders apart
    /// (filled in order) and the rest in `culprit_other`. `why` above is the
    /// reasons of every dispatch of the encoder, not of its head.
    pub(super) culprits: [Culprit; CULPRITS],
    pub(super) culprit_other: u64,
    /// [`unknown_shaders_enabled`], read once per encoder
    /// ([`Self::for_encoder`]) so no dispatch reads the flag.
    pub(super) blame_on: bool,
}

/// How many shaders [`EncoderHazards::culprits`] names apart.
const CULPRITS: usize = 8;

/// The unknown dispatches of one shader in an encoder (or a head's
/// encoders), and their [`Unknown`] reasons, one bit each. `shader` is the
/// full 64-bit digest ([`shader_digest`]); a slot with `unknown == 0` is
/// free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Culprit {
    shader: u64,
    unknown: u64,
    why: u32,
}

impl EncoderHazards {
    /// An empty tally for one encoder, `blame_on` per
    /// `VICTORY_METAL_CCS_UNKNOWN_SHADERS`.
    pub(super) fn for_encoder() -> Self {
        Self { blame_on: unknown_shaders_enabled(), ..Self::default() }
    }

    /// `VICTORY_METAL_CCS_UNKNOWN_SHADERS`: counts `access`, a dispatch of
    /// the shader with logged digest `hash`, against that shader when it is
    /// unknown; against `culprit_other` when `hash` is not a 16-hex-digit
    /// digest. Diagnostic only: no decision reads it. The caller calls it
    /// only when `blame_on`.
    pub(super) fn blame(&mut self, access: &DispatchAccess, hash: &str) {
        if !access.unknown {
            return;
        }
        match shader_digest(hash) {
            Some(shader) => self.blame_n(shader, 1, access.why),
            None => self.culprit_other += 1,
        }
    }

    /// `unknown` (> 0) dispatches of `shader` with reasons `why`: into its
    /// slot, the first free one, or `culprit_other` once all are taken.
    fn blame_n(&mut self, shader: u64, unknown: u64, why: u32) {
        for culprit in &mut self.culprits {
            if culprit.unknown == 0 {
                *culprit = Culprit { shader, unknown, why };
                return;
            }
            if culprit.shader == shader {
                culprit.unknown += unknown;
                culprit.why |= why;
                return;
            }
        }
        self.culprit_other += unknown;
    }

    /// One native dispatch `access` the wave decided `decision` for.
    pub(super) fn note(&mut self, access: &DispatchAccess, decision: WaveDecision) {
        self.dispatches += 1;
        self.unknown += u64::from(access.unknown);
        self.backing_unknown += u64::from(access.backing_unknown());
        self.why |= access.why;
        match decision {
            WaveDecision::First => {}
            WaveDecision::Concurrent => self.concurrent += 1,
            WaveDecision::ParticleBatchElided => {
                self.concurrent += 1;
                self.particle_batch_elided += 1;
            }
            WaveDecision::RtResolveBatchElided => {
                self.concurrent += 1;
                self.rt_resolve_batch_elided += 1;
            }
            WaveDecision::Barrier => self.barriers += 1,
        }
    }

    /// [`Self::note`] for a dry plan (the shadow planner's,
    /// [`HazardWave::dry_for_head`]): a ray-resolve barrier it leaves out is
    /// concurrent, never `rt_resolve_batch_elided` (W12-104b P2-2).
    pub(super) fn note_dry(&mut self, access: &DispatchAccess, decision: WaveDecision) {
        let decision = if decision == WaveDecision::RtResolveBatchElided { WaveDecision::Concurrent } else { decision };
        self.note(access, decision);
    }

    fn add(&mut self, other: &Self) {
        self.encoders += other.encoders;
        self.dispatches += other.dispatches;
        self.concurrent += other.concurrent;
        self.barriers += other.barriers;
        self.unknown += other.unknown;
        self.particle_batch_elided += other.particle_batch_elided;
        self.backing_unknown += other.backing_unknown;
        self.rt_resolve_batch_elided += other.rt_resolve_batch_elided;
        self.why |= other.why;
        // Slots fill in order: an empty first one means nothing was blamed
        // (always so with `VICTORY_METAL_CCS_UNKNOWN_SHADERS` off).
        if other.culprits[0].unknown != 0 {
            for culprit in other.culprits.iter().take_while(|c| c.unknown != 0) {
                self.blame_n(culprit.shader, culprit.unknown, culprit.why);
            }
        }
        self.culprit_other += other.culprit_other;
    }
}

/// Encoders the planner ran over, and its totals by first pipeline.
static ENCODERS: AtomicU64 = AtomicU64::new(0);
/// Keyed by the lowercase head, so a lookup is one hash, not a scan.
static HEADS: std::sync::LazyLock<std::sync::Mutex<HashMap<String, EncoderHazards>>> =
    std::sync::LazyLock::new(Default::default);

/// How many heads each list of `[vm-ccs-hazards] heads` names.
const TOP_HEADS: usize = 8;

/// Adds one planned encoder headed by `head` to its totals; logs the top
/// heads as `[vm-ccs-hazards] heads` at the 64th encoder, each power of two
/// past it and every 16384th, so a run's last line holds about all of it.
/// Nothing to do unless the line can be logged.
pub(super) fn note_encoder(head: &str, tally: &EncoderHazards) {
    if tally.dispatches == 0 || !tracing::enabled!(tracing::Level::INFO) {
        return;
    }
    let tally = EncoderHazards { encoders: 1, ..*tally };
    let mut heads = HEADS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Pipeline hashes are lowercase already: no allocation on the hit path.
    let key: Cow<'_, str> = if head.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(head.to_ascii_lowercase())
    } else {
        Cow::Borrowed(head)
    };
    match heads.get_mut(&*key) {
        Some(total) => total.add(&tally),
        None => { heads.insert(key.into_owned(), tally); }
    }
    let encoders = ENCODERS.fetch_add(1, Ordering::Relaxed) + 1;
    if (encoders >= 64 && encoders.is_power_of_two()) || encoders.is_multiple_of(16384) {
        tracing::info!("[vm-ccs-hazards] {}", heads_line(&heads, TOP_HEADS));
    }
}

/// `ccs_hazard_heads=N top_concurrent=head:encoders/dispatches/concurrent/barriers/unknown,..
/// top_unknown=head:unknown/dispatches[reason+reason],..`: the heads with
/// the most concurrent dispatches (the overlap the planner found) and with
/// the most unknown ones (the overlap it could not prove), `top` each.
fn heads_line(heads: &HashMap<String, EncoderHazards>, top: usize) -> String {
    let mut by_concurrent: Vec<(&String, &EncoderHazards)> = heads.iter().filter(|(_, t)| t.concurrent != 0).collect();
    by_concurrent.sort_by(|(a, x), (b, y)| y.concurrent.cmp(&x.concurrent).then_with(|| a.cmp(b)));
    let concurrent: Vec<String> = by_concurrent.iter().take(top)
        .map(|(h, t)| format!("{h}:{}/{}/{}/{}/{}", t.encoders, t.dispatches, t.concurrent, t.barriers, t.unknown))
        .collect();
    let mut by_unknown: Vec<(&String, &EncoderHazards)> = heads.iter().filter(|(_, t)| t.unknown != 0).collect();
    by_unknown.sort_by(|(a, x), (b, y)| y.unknown.cmp(&x.unknown).then_with(|| a.cmp(b)));
    let unknown: Vec<String> = by_unknown.iter().take(top)
        .map(|(h, t)| format!("{h}:{}/{}[{}]{}", t.unknown, t.dispatches, why_keys(t.why), culprits_list(t)))
        .collect();
    let mut line = format!("ccs_hazard_heads={} top_concurrent={} top_unknown={}", heads.len(), concurrent.join(","), unknown.join(","));
    let elided: u64 = heads.values().map(|t| t.particle_batch_elided).sum();
    if elided != 0 {
        line.push_str(&format!(" particle_batch_elided={elided}"));
    }
    let rt: u64 = heads.values().map(|t| t.rt_resolve_batch_elided).sum();
    if rt != 0 {
        line.push_str(&format!(" rt_resolve_batch_elided={rt}"));
    }
    line
}

/// `a+b`: the [`Unknown`] reasons set in `why`, in [`Unknown::ALL`] order.
fn why_keys(why: u32) -> String {
    let keys: Vec<&str> = Unknown::ALL.iter().filter(|w| why & 1 << **w as u8 != 0).map(|w| w.key()).collect();
    keys.join("+")
}

/// `{shader:n[a+b]|..}+other:n`: a head's unknown dispatches by their own
/// 16-hex-digit shader digest ([`EncoderHazards::blame`]); empty when none
/// was blamed. With no `+other`, each `n` is exact. With `+other:n`, `n`
/// unknown dispatches went unnamed (slots full, or no digest) and a named
/// count is a lower bound: another encoder of the head may have put more of
/// that shader into `other`.
fn culprits_list(tally: &EncoderHazards) -> String {
    let named: Vec<String> = tally.culprits.iter().take_while(|c| c.unknown != 0)
        .map(|c| format!("{:016x}:{}[{}]", c.shader, c.unknown, why_keys(c.why)))
        .collect();
    let mut list = if named.is_empty() { String::new() } else { format!("{{{}}}", named.join("|")) };
    if tally.culprit_other != 0 {
        list.push_str(&format!("+other:{}", tally.culprit_other));
    }
    list
}

/// `VICTORY_METAL_CCS_UNKNOWN_SHADERS` (`1`, `on` or `true`; off by
/// default; W12-153): `[vm-ccs-hazards] heads` names, for each head in
/// `top_unknown`, the shaders of the dispatches that were unknown and why
/// ([`EncoderHazards::blame`]). The head's own `[reason]` list is the union
/// over every dispatch of its encoders, so a head's reason need not be its
/// own shader's. Diagnostic only: decisions do not change.
pub(super) fn unknown_shaders_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_CCS_UNKNOWN_SHADERS").ok().as_deref());
        if on {
            tracing::info!("Metal hazard planner names unknown dispatches by shader (VICTORY_METAL_CCS_UNKNOWN_SHADERS=1)");
        }
        on
    })
}

/// Barriers by their first [`Conflict`] (`[vm-ccs-conflicts]`): the
/// reasons (unknown wave, unknown next, texture, buffer), buffer conflicts
/// by origin pair (wave, next), by [`Pair`], and same or partial bytes, and
/// barriers between two native records of one title dispatch.
struct ConflictCensus {
    barriers: AtomicU64,
    repeat: AtomicU64,
    reasons: [AtomicU64; 5],
    origins: [AtomicU64; Origin::COUNT * Origin::COUNT],
    pairs: [AtomicU64; Pair::COUNT],
    same: [AtomicU64; 2],
    samples: AtomicU64,
}

static CONFLICTS: ConflictCensus = ConflictCensus {
    barriers: AtomicU64::new(0),
    repeat: AtomicU64::new(0),
    reasons: [const { AtomicU64::new(0) }; 5],
    origins: [const { AtomicU64::new(0) }; Origin::COUNT * Origin::COUNT],
    pairs: [const { AtomicU64::new(0) }; Pair::COUNT],
    same: [const { AtomicU64::new(0) }; 2],
    samples: AtomicU64::new(0),
};

/// Buffer conflicts logged one by one (`[vm-ccs-conflict]`), the first ones.
const CONFLICT_SAMPLES: u64 = 24;

/// A snapshot of [`ConflictCensus`], plain numbers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ConflictCounts {
    barriers: u64,
    repeat: u64,
    reasons: [u64; 5],
    origins: [u64; Origin::COUNT * Origin::COUNT],
    pairs: [u64; Pair::COUNT],
    same: [u64; 2],
}

impl ConflictCounts {
    #[cfg(test)]
    fn add(&mut self, conflict: &Conflict, repeat: bool) {
        self.barriers += 1;
        self.repeat += u64::from(repeat);
        match *conflict {
            Conflict::UnknownWave => self.reasons[0] += 1,
            Conflict::UnknownNext => self.reasons[1] += 1,
            Conflict::Texture => self.reasons[2] += 1,
            Conflict::AnyRead => self.reasons[4] += 1,
            Conflict::Buffer { wave, next, pair, same, .. } => {
                self.reasons[3] += 1;
                self.origins[wave as usize * Origin::COUNT + next as usize] += 1;
                self.pairs[pair as usize] += 1;
                self.same[usize::from(!same)] += 1;
            }
        }
    }

    /// `barriers=.. repeat=.. why=unknown_wave:a,.. origins=root>slot:n,..
    /// pairs=ww:n,.. same=.. partial=..`, non-zero entries only.
    fn line(&self) -> String {
        let join = |items: Vec<String>| if items.is_empty() { "-".to_owned() } else { items.join(",") };
        let why: Vec<String> = ["unknown_wave", "unknown_next", "texture", "buffer", "any_read"].iter().zip(&self.reasons)
            .filter(|(_, n)| **n != 0).map(|(k, n)| format!("{k}:{n}")).collect();
        let mut origins = Vec::new();
        for wave in Origin::ALL {
            for next in Origin::ALL {
                let n = self.origins[wave as usize * Origin::COUNT + next as usize];
                if n != 0 {
                    origins.push(format!("{}>{}:{n}", wave.key(), next.key()));
                }
            }
        }
        let pairs: Vec<String> = Pair::ALL.iter().zip(&self.pairs)
            .filter(|(_, n)| **n != 0).map(|(k, n)| format!("{}:{n}", k.key())).collect();
        format!("barriers={} repeat={} why={} origins={} pairs={} same={} partial={}",
            self.barriers, self.repeat, join(why), join(origins), join(pairs), self.same[0], self.same[1])
    }
}

impl ConflictCensus {
    fn add(&self, conflict: &Conflict, repeat: bool) -> u64 {
        self.repeat.fetch_add(u64::from(repeat), Ordering::Relaxed);
        match *conflict {
            Conflict::UnknownWave => self.reasons[0].fetch_add(1, Ordering::Relaxed),
            Conflict::UnknownNext => self.reasons[1].fetch_add(1, Ordering::Relaxed),
            Conflict::Texture => self.reasons[2].fetch_add(1, Ordering::Relaxed),
            Conflict::AnyRead => self.reasons[4].fetch_add(1, Ordering::Relaxed),
            Conflict::Buffer { wave, next, pair, same, .. } => {
                self.origins[wave as usize * Origin::COUNT + next as usize].fetch_add(1, Ordering::Relaxed);
                self.pairs[pair as usize].fetch_add(1, Ordering::Relaxed);
                self.same[usize::from(!same)].fetch_add(1, Ordering::Relaxed);
                self.reasons[3].fetch_add(1, Ordering::Relaxed)
            }
        };
        self.barriers.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn counts(&self) -> ConflictCounts {
        let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
        ConflictCounts {
            barriers: load(&self.barriers),
            repeat: load(&self.repeat),
            reasons: self.reasons.each_ref().map(load),
            origins: self.origins.each_ref().map(load),
            pairs: self.pairs.each_ref().map(load),
            same: self.same.each_ref().map(load),
        }
    }
}

/// One buffer conflict as `[vm-ccs-conflict]` logs it.
fn conflict_sample(conflict: &Conflict) -> Option<String> {
    let Conflict::Buffer { wave, next, pair, same, wave_gpu, wave_title, next_gpu, next_title, wave_shader, next_shader } = *conflict
    else { return None };
    let range = |(start, len): (u64, u64)| format!("{start:#x}+{len:#x}");
    let gpu = |r: Option<(u64, u64)>| r.map_or_else(|| "-".to_owned(), range);
    let shader = |tag: Option<ShaderTag>| tag.map_or_else(|| "-".to_owned(), |tag| tag.as_str().into_owned());
    Some(format!("{}>{} pair={} same={same} wave_shader={} next_shader={} wave_gpu={} wave_title={} next_gpu={} next_title={}",
        wave.key(), next.key(), pair.key(), shader(wave_shader), shader(next_shader),
        gpu(wave_gpu), range(wave_title), gpu(next_gpu), range(next_title)))
}

/// Whether `[vm-ccs-conflict]` and `[vm-ccs-conflicts]` can be logged: the
/// planner describes a barrier's conflict ([`HazardWave::decide_shader`]) only then.
pub(super) fn conflicts_logged() -> bool {
    tracing::enabled!(tracing::Level::INFO)
}

/// Takes one of the [`CONFLICT_SAMPLES`] sample lines from `taken`; `false`
/// once all are taken (the count then stays at the budget).
fn take_sample(taken: &AtomicU64) -> bool {
    taken.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < CONFLICT_SAMPLES).then_some(n + 1)).is_ok()
}

/// Counts one barrier the planner placed before a dispatch, by `conflict`;
/// `repeat`: the dispatch is a later native record of the same title
/// dispatch as the one before it. Logs the totals as `[vm-ccs-conflicts]`
/// when the barriers cross a power of two, and the first buffer conflicts
/// one by one: a sample is formatted only after its slot is taken. Nothing
/// to do unless the lines can be logged.
pub(super) fn note_conflict(conflict: &Conflict, repeat: bool) {
    if !conflicts_logged() {
        return;
    }
    let barriers = CONFLICTS.add(conflict, repeat);
    if matches!(conflict, Conflict::Buffer { .. })
        && take_sample(&CONFLICTS.samples)
        && let Some(sample) = conflict_sample(conflict)
    {
        tracing::info!("[vm-ccs-conflict] repeat={repeat} {sample}");
    }
    if barriers.is_power_of_two() {
        tracing::info!("[vm-ccs-conflicts] {}", CONFLICTS.counts().line());
    }
}

/// `VICTORY_METAL_CCS_CONFLICT_ALL` (`1`, `on` or `true`; off by default):
/// each barrier of a [`PARTICLE_HEAD`] encoder is counted by every pair
/// behind it, not only the first ([`HazardWave::all_pairs`]), and each
/// recording frame's census is logged as `[vm-ccs-conflict-all]`
/// ([`AllCensus::line`]). Diagnostic only: decisions do not change. Needs
/// INFO logging, as `[vm-ccs-conflict]` does ([`conflicts_logged`]).
pub(super) fn conflict_all_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_CCS_CONFLICT_ALL").ok().as_deref());
        if on {
            tracing::info!(head = PARTICLE_HEAD, "Metal hazard conflict census of every pair on (VICTORY_METAL_CCS_CONFLICT_ALL=1)");
        }
        on
    })
}

fn parse_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// `VICTORY_METAL_CCS_EXTENDED=1` (off by default; `1`, `on` or `true`):
/// rules E1-E3 of the module docs. Off, every decision is as before.
pub(super) fn ccs_extended_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_CCS_EXTENDED").ok().as_deref());
        if on {
            tracing::info!("Metal compute hazards: extended head scope, binding-slot reads, same-map atomic slots (VICTORY_METAL_CCS_EXTENDED=1)");
        }
        on
    })
}

/// `VICTORY_METAL_CCS_HOP_HEADS=1` (off by default; the literal `1` only;
/// W12-125): the hop-bound serial encoders of
/// `metal_submit_plan::HOP_HEADS` are ordered by hazards in every scope.
/// Off, every decision is as before.
pub(super) fn ccs_hop_heads_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = hop_heads_switch(std::env::var("VICTORY_METAL_CCS_HOP_HEADS").ok().as_deref());
        if on {
            tracing::info!("Metal compute hazards: hop-bound heads b7de1a80, 969c1cef (VICTORY_METAL_CCS_HOP_HEADS=1)");
        }
        on
    })
}

/// [`ccs_hop_heads_enabled`]'s value: on for exactly `1`.
fn hop_heads_switch(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Title-contract optimization for the particle encoder's same-shader
/// per-emitter batches. Only the exact hazard-ordered encoder uses it.
fn particle_batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("VICTORY_METAL_PARTICLE_BATCH_CONCURRENT").ok().as_deref());
        if on {
            tracing::info!(head = PARTICLE_HEAD, "Metal particle batch concurrency enabled (VICTORY_METAL_PARTICLE_BATCH_CONCURRENT=1)");
        }
        on
    })
}

/// Shader::hash logs the first eight BLAKE3 bytes as 16 hex digits. The
/// probe identifies these shaders by their first four bytes; retain the
/// whole logged digest to require identical shaders between dispatches.
fn particle_batch_shader(hash: &str) -> Option<u64> {
    if hash.len() != 16 {
        return None;
    }
    u64::from_str_radix(hash, 16).ok().filter(|digest| {
        matches!(digest >> 32, 0xc9da71da | 0xf8f50ab8)
    })
}

/// Legacy transitions normally omitted as redundant markers must still end
/// a candidate particle batch, including transitions between read states.
/// A wait between dispatch and transition can be removed at submission.
#[cfg(windows)]
pub(super) fn particle_batch_transition() -> bool {
    particle_batch_enabled()
        && super::metal_submit_plan::ConcurrentCsConfig::get().hazards(PARTICLE_HEAD)
}

/// `VICTORY_METAL_RT_RESOLVE_BATCH` (W12-104, W12-104b; off by default):
/// - `Off` (unset, `0`, anything else): as before the lever.
/// - `Shadow` (`shadow`): every encoder is encoded and ordered as with
///   `Off` (W12-104b P1-3). With the frame profile on, the shadow planner
///   (`metal_submit_plan::ConcurrentCsConfig::shadow_head`) plans the
///   [`RT_RESOLVE_BATCH_HEAD`] encoder offline as `1` would, on a dry wave
///   ([`HazardWave::dry_for_head`]) that keeps every dispatch `1` would
///   (W12-104b P2-2), and counts each barrier `1` would leave out
///   (`rt_resolve_batch_shadow`), never `rt_resolve_batch_elided`.
/// - `On` (`1`): the [`RT_RESOLVE_BATCH_HEAD`] encoder is ordered by hazards
///   (`metal_submit_plan::HazardScope`, as E1), its ray-resolve dispatches
///   listed through `MetalCmd::resolve_slots`, and the barriers
///   [`HazardWave::rt_resolve_batch`] allows go
///   ([`WaveDecision::RtResolveBatchElided`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RtResolveBatch {
    Off,
    Shadow,
    On,
}

impl RtResolveBatch {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<RtResolveBatch> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_RT_RESOLVE_BATCH").ok().as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, head = RT_RESOLVE_BATCH_HEAD, "[vm-rt-resolve-batch] ray-resolve batch WAW elision (VICTORY_METAL_RT_RESOLVE_BATCH)");
            }
            mode
        })
    }
}

/// Whether the encoder headed by `head` is the one
/// `VICTORY_METAL_RT_RESOLVE_BATCH` takes: [`RT_RESOLVE_BATCH_HEAD`] with
/// the switch `1`, or on at all for a `dry` (shadow) plan. Its wave decides
/// by [`HazardWave::rt_resolve_batch`], and its forced hoist guard lists a
/// ray-resolve dispatch as that wave does (`bindings::collect_planned`).
pub(super) fn rt_batch_head(head: &str, dry: bool) -> bool {
    super::metal_rt_resolve_scope::rt_takes(RtResolveBatch::get(), head, dry)
}

/// A ray-resolve batch: shader digest, indirect, argument buffer (IdRound, else 0).
type RtId = (u64, bool, u64);

/// Why [`HazardWave::rt_resolve_batch`] kept a barrier before a ray-resolve
/// dispatch (`[vm-rt-resolve-batch] refused_why=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum RtRefusal {
    /// A buffer conflict, and it reaches a UAV counter or stores to bytes
    /// whose Metal address is not proven their sole GPU name
    /// ([`DispatchAccess::qualify_rt`]).
    Unqualified,
    /// A direct dispatch, or a later native record of one indirect title
    /// dispatch (W12-104b P1-2): not a first record of a bin dispatch.
    NotBin,
    /// A dispatch of the wave stores to bytes not proven their sole GPU
    /// name (W12-104b P1-3), a pre-batch writer too.
    Unbacked,
    /// Unknown accesses (its own or the wave's), or a texture hazard.
    Reason,
    /// Another shader or dispatch kind than the batch's, or no batch yet.
    Identity,
    /// It conflicts with the wave as it was when the batch began.
    Before,
    /// A read against a write (RAW, WAR), an atomic against a load or a
    /// store, a write that is not a plain store on either side, or a
    /// write-after-write over bytes that are not one view's.
    Pair,
    /// It may reach a typed buffer view past a barrier of buffers alone
    /// ([`HazardWave::narrowed`]): a barrier of both scopes goes first.
    Narrowed,
    /// The batch's shader and kind from another argument buffer (IdRound).
    Round,
}

impl RtRefusal {
    pub(super) const COUNT: usize = 9;
    pub(super) const KEYS: [&'static str; Self::COUNT] = ["unqualified", "not_bin", "unbacked", "reason", "identity", "before", "pair", "narrowed", "round"];
}

/// What a ray-resolve dispatch of an [`HazardWave::rt_batch`] wave meets
/// before its batch rule ([`rt_gate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RtGate {
    /// No barrier is owed: no decision to count.
    Free,
    /// A barrier is kept for this reason.
    Refused(RtRefusal),
    /// A buffer conflict the batch rule decides.
    Decide,
}

/// `conflict`: the first conflict with the wave, `Some(true)` when it is
/// two buffer accesses. `ends_narrow`: the dispatch pays the narrow debt
/// ([`HazardWave::narrowed`]), a barrier with no conflict at all too, so
/// it counts as `narrowed` either way (W12-135e).
fn rt_gate(conflict: Option<bool>, ends_narrow: bool) -> RtGate {
    match conflict {
        Some(false) => RtGate::Refused(RtRefusal::Reason),
        _ if ends_narrow => RtGate::Refused(RtRefusal::Narrowed),
        Some(true) => RtGate::Decide,
        None => RtGate::Free,
    }
}

/// `[vm-rt-resolve-batch]`: barriers left out (`1`), would-be ones
/// (`shadow`), and barriers kept before a ray-resolve dispatch by
/// [`RtRefusal`].
static RT_BATCH_ELIDED: AtomicU64 = AtomicU64::new(0);
static RT_BATCH_SHADOW: AtomicU64 = AtomicU64::new(0);
static RT_BATCH_REFUSED: [AtomicU64; RtRefusal::COUNT] = [const { AtomicU64::new(0) }; RtRefusal::COUNT];

/// Counts one ray-resolve decision (`Ok(dry)`: left out live, or on a dry
/// plan, [`HazardWave::dry_for_head`]; `Err`: a barrier kept); logs the
/// totals when they cross a power of two.
fn note_rt_batch(outcome: Result<bool, RtRefusal>) {
    if !tracing::enabled!(tracing::Level::INFO) {
        return;
    }
    rt_batch_counter(outcome).fetch_add(1, Ordering::Relaxed);
    let load = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let refused = RT_BATCH_REFUSED.each_ref().map(load);
    let (elided, shadow) = (load(&RT_BATCH_ELIDED), load(&RT_BATCH_SHADOW));
    if (elided + shadow + refused.iter().sum::<u64>()).is_power_of_two() {
        tracing::info!("[vm-rt-resolve-batch] {}", rt_batch_line(elided, shadow, &refused));
    }
}

/// The counter of one ray-resolve decision ([`note_rt_batch`]): a dry
/// plan's left-out barrier is `rt_resolve_batch_shadow`, only a live one
/// `rt_resolve_batch_elided`.
fn rt_batch_counter(outcome: Result<bool, RtRefusal>) -> &'static AtomicU64 {
    match outcome {
        Ok(false) => &RT_BATCH_ELIDED,
        Ok(true) => &RT_BATCH_SHADOW,
        Err(why) => &RT_BATCH_REFUSED[why as usize],
    }
}

/// `rt_resolve_batch_elided=.. rt_resolve_batch_shadow=..
/// rt_resolve_batch_refused=.. rt_resolve_batch_refused_why=a:n,b:m`.
fn rt_batch_line(elided: u64, shadow: u64, refused: &[u64; RtRefusal::COUNT]) -> String {
    let why: Vec<String> = RtRefusal::KEYS.iter().zip(refused).filter(|(_, n)| **n != 0).map(|(k, n)| format!("{k}:{n}")).collect();
    format!(
        "rt_resolve_batch_elided={elided} rt_resolve_batch_shadow={shadow} rt_resolve_batch_refused={} rt_resolve_batch_refused_why={}",
        refused.iter().sum::<u64>(), why.join(","),
    )
}

/// A pipeline's full logged digest (16 hex digits), the batch identity of
/// [`HazardWave::rt_resolve_batch`]: `None` for any other form.
fn shader_digest(hash: &str) -> Option<u64> {
    (hash.len() == 16).then(|| u64::from_str_radix(hash, 16).ok()).flatten()
}

/// What one pair behind a barrier is ([`HazardWave::all_pairs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AllKind {
    UnknownWave,
    UnknownNext,
    AnyRead,
    Texture,
    Buffer { wave: Origin, next: Origin, pair: Pair },
}

impl AllKind {
    fn key(self) -> Cow<'static, str> {
        match self {
            Self::UnknownWave => Cow::Borrowed("unknown_wave"),
            Self::UnknownNext => Cow::Borrowed("unknown_next"),
            Self::AnyRead => Cow::Borrowed("any_read"),
            Self::Texture => Cow::Borrowed("texture"),
            Self::Buffer { wave, next, pair } => Cow::Owned(format!("{}>{}/{}", wave.key(), next.key(), pair.key())),
        }
    }
}

/// One pair behind a barrier: the wave dispatch's shader (`None`: not
/// recorded, or a reason of no one access), the next dispatch's, and for a
/// buffer pair the next access's title bytes (`next_title`, `bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllPair {
    wave_shader: Option<ShaderTag>,
    next_shader: ShaderTag,
    kind: AllKind,
    bytes: u64,
    next_title: u64,
}

/// `(wave_shader, next_shader, kind, size_kib, repeat)`.
type AllKey = (Option<ShaderTag>, ShaderTag, AllKind, u64, bool);

/// How many groups `top=` of `[vm-ccs-conflict-all]` lists.
const ALL_TOP: usize = 12;

/// One recording frame's barriers of [`PARTICLE_HEAD`] encoders by every
/// pair behind them (`[vm-ccs-conflict-all]`).
#[derive(Debug, Default)]
struct AllCensus {
    /// The open frame; `None` before the first barrier and after a close.
    frame: Option<u64>,
    /// Barriers counted.
    dispatches: u64,
    /// Barriers whose buffer pairs name two or more next-side title ranges:
    /// exact ranges for one buffer alone would still leave a barrier.
    multi: u64,
    pairs: u64,
    groups: HashMap<AllKey, u64>,
}

static CONFLICT_ALL: std::sync::LazyLock<std::sync::Mutex<AllCensus>> = std::sync::LazyLock::new(Default::default);

/// Held by every test that adds to [`CONFLICT_ALL`], so one test's frame
/// never shows up in another's census.
#[cfg(test)]
static CONFLICT_ALL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl AllCensus {
    /// Adds one barrier's `found` pairs of recording frame `frame`; returns
    /// the line of the frame it closes. A later frame closes the open one;
    /// a late barrier of an earlier frame joins the open one.
    fn add(&mut self, frame: u64, found: &[AllPair], repeat: bool) -> Option<String> {
        let closed = if self.frame.is_some_and(|open| frame > open) { self.take_line() } else { None };
        if found.is_empty() {
            return closed;
        }
        self.frame.get_or_insert(frame);
        self.dispatches += 1;
        self.pairs += found.len() as u64;
        let mut ranges: Vec<(u64, u64)> = found.iter()
            .filter(|p| matches!(p.kind, AllKind::Buffer { .. })).map(|p| (p.next_title, p.bytes)).collect();
        ranges.sort_unstable();
        ranges.dedup();
        self.multi += u64::from(ranges.len() > 1);
        for p in found {
            *self.groups.entry((p.wave_shader, p.next_shader, p.kind, p.bytes.div_ceil(1024), repeat)).or_default() += 1;
        }
        closed
    }

    /// The open frame's line, and a new census.
    fn take_line(&mut self) -> Option<String> {
        let frame = self.frame?;
        let line = self.line(frame);
        *self = Self::default();
        Some(line)
    }

    /// `frame=F head=4e7bba07 dispatches=D multi=M pairs=P groups=G
    /// top=wave>next/origin>origin/pair/SIZEKiB/first|repeat=N,..`: the
    /// groups by count, most first, `-` for a shader not recorded and a
    /// reason (`unknown_wave`, `unknown_next`, `texture`) in place of the
    /// buffer kind.
    fn line(&self, frame: u64) -> String {
        let shader = |tag: Option<ShaderTag>| tag.map_or_else(|| "-".to_owned(), |tag| tag.as_str().into_owned());
        let mut groups: Vec<(String, u64)> = self.groups.iter()
            .map(|(&(wave, next, kind, kib, repeat), &n)| {
                let order = if repeat { "repeat" } else { "first" };
                (format!("{}>{}/{}/{kib}KiB/{order}", shader(wave), shader(Some(next)), kind.key()), n)
            })
            .collect();
        groups.sort_by(|(a, x), (b, y)| y.cmp(x).then_with(|| a.cmp(b)));
        let top: Vec<String> = groups.iter().take(ALL_TOP).map(|(key, n)| format!("{key}={n}")).collect();
        format!("frame={frame} head={} dispatches={} multi={} pairs={} groups={} top={}",
            &PARTICLE_HEAD[..8], self.dispatches, self.multi, self.pairs, groups.len(),
            if top.is_empty() { "-".to_owned() } else { top.join(",") })
    }
}

thread_local! {
    /// `VICTORY_METAL_COMPUTE_ENCODE_V2`: the room of recycled lists
    /// ([`DispatchAccess::recycle`]), for the next lists' first pushes.
    static POOL: std::cell::RefCell<Vec<Vec<Access>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Lists [`POOL`] keeps: an encoder's memo recycles one per dispatch.
const POOL_LISTS: usize = 64;

fn take_pooled() -> Vec<Access> {
    POOL.with(|pool| pool.borrow_mut().pop()).unwrap_or_default()
}

fn keep_pooled(mut list: Vec<Access>) {
    if list.capacity() != 0 && list.capacity() <= 4096 {
        list.clear();
        POOL.with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < POOL_LISTS {
                pool.push(list);
            }
        });
    }
}

#[derive(Clone, Default, Debug)]
pub(super) struct DispatchAccess {
    accesses: Vec<Access>,
    /// R1: some texture is read, or written; the texture is not named.
    texture_read: bool,
    texture_write: bool,
    /// Some buffer access goes through a typed buffer view
    /// ([`TYPED_BUFFER`]), which Metal makes a texture over the buffer
    /// (`MTLTextureTypeTextureBuffer`, `MetalBackend::typed_view`): its
    /// loads and stores are texture accesses, which only a barrier of
    /// texture scope orders. Its bytes stay buffer accesses for the
    /// overlap rule; a barrier between a wave and a dispatch either of
    /// which has one is never buffers alone ([`HazardWave::barrier_buffers_only`]).
    typed_buffer: bool,
    /// Textures named by their subresources
    /// (`VICTORY_METAL_CCS_PRECISE_HAZARDS`), one entry per extent.
    textures: Vec<TextureUse>,
    /// The program stores to no image (no image store in its pipeline, and
    /// its summary, when there is one, names no texture write): a slot it
    /// reaches as a write is only read.
    writes_no_texture: bool,
    unknown: bool,
    /// The [`Unknown`] reasons, one bit each (diagnostic only: `unknown`
    /// alone decides).
    why: u32,
    /// Some UAV it reaches has a counter ([`WriteFence::Counter`]); the
    /// counter bytes are listed by title address as a write all the same.
    counter: bool,
    /// E2: listed through its binding slots, its other heap reads taken as
    /// reads of any texture (diagnostic only: `texture_read` decides).
    bindings_read: bool,
    /// `VICTORY_METAL_4E7B_SPLIT_READS`: some access reads bytes no list
    /// names ([`Self::read_any`]).
    any_read: bool,
    /// The split turned a reason into a read (diagnostic only).
    split_rescued: bool,
    /// Constant window slots the split probed as reads (diagnostic only).
    split_windows: u32,
    /// `VICTORY_METAL_CCS_CONST_WINDOW` listed it where the rules without
    /// it leave it unknown ([`const_window`]).
    const_window_rescued: bool,
    /// `shadow`: the same dispatch as the split collects it, planned on a
    /// wave of its own ([`HazardWave::decide_shader`]).
    shadow: Option<Box<DispatchAccess>>,
    /// A ray-resolve dispatch of an [`HazardWave::rt_resolve_batch`] wave
    /// ([`Self::qualify_rt`]). Never joined into a wave.
    rt_resolve: bool,
    /// Of an [`HazardWave::rt_resolve_batch`] wave, every dispatch
    /// (W12-104b P1-3): [`Self::buffer_writes`] lists its stores under
    /// `sole_gpu_name`, so its accesses are known, it reaches no UAV
    /// counter, and any access to its stored bytes by another name of the
    /// title bytes still overlaps it ([`Self::qualify_rt`]). Never joined.
    rt_backed: bool,
    /// `VICTORY_METAL_RT_RESOLVE_SCOPE=chain` (IdRound): the Metal address of
    /// its indirect argument buffer, part of its ray-resolve batch identity.
    pub(super) rt_round: u64,
    /// While `bindings::collect_in` probes a store-only slot of a raw
    /// entry: its slot writes are [`Access::store_only`]. Never joined.
    store_probe: bool,
    /// `VICTORY_METAL_HAZARD_WAVE_FAST` as the list was made, and the keys
    /// [`Self::push_from`] has pushed. Never joined.
    dedup: Dedup,
}

/// [`DispatchAccess::checkpoint`]: no heap allocation for a list of up to
/// 32 accesses and 4 named textures.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) struct Checkpoint {
    accesses: Inline<(bool, bool), 32>,
    textures: Inline<bool, 4>,
    flags: Flags,
    dedup: Dedup,
}

/// Every scalar of a [`DispatchAccess`] (its lists, `shadow` and `dedup` aside).
#[derive(Clone, Copy)]
#[cfg_attr(not(windows), allow(dead_code))]
struct Flags {
    texture_read: bool,
    texture_write: bool,
    typed_buffer: bool,
    writes_no_texture: bool,
    unknown: bool,
    why: u32,
    counter: bool,
    bindings_read: bool,
    any_read: bool,
    split_rescued: bool,
    split_windows: u32,
    const_window_rescued: bool,
    rt_resolve: bool,
    rt_backed: bool,
    store_probe: bool,
    rt_round: u64,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl Flags {
    fn of(a: &DispatchAccess) -> Self {
        Self {
            texture_read: a.texture_read, texture_write: a.texture_write, typed_buffer: a.typed_buffer,
            writes_no_texture: a.writes_no_texture, unknown: a.unknown, why: a.why, counter: a.counter,
            bindings_read: a.bindings_read, any_read: a.any_read, split_rescued: a.split_rescued,
            split_windows: a.split_windows, const_window_rescued: a.const_window_rescued,
            rt_resolve: a.rt_resolve, rt_backed: a.rt_backed, store_probe: a.store_probe, rt_round: a.rt_round,
        }
    }

    fn restore(self, a: &mut DispatchAccess) {
        let Self {
            texture_read, texture_write, typed_buffer, writes_no_texture, unknown, why, counter, bindings_read, any_read,
            split_rescued, split_windows, const_window_rescued, rt_resolve, rt_backed, store_probe, rt_round,
        } = self;
        (a.texture_read, a.texture_write, a.typed_buffer, a.writes_no_texture) = (texture_read, texture_write, typed_buffer, writes_no_texture);
        (a.unknown, a.why, a.counter, a.bindings_read, a.any_read) = (unknown, why, counter, bindings_read, any_read);
        (a.split_rescued, a.split_windows, a.const_window_rescued) = (split_rescued, split_windows, const_window_rescued);
        (a.rt_resolve, a.rt_backed, a.store_probe, a.rt_round) = (rt_resolve, rt_backed, store_probe, rt_round);
    }
}

impl DispatchAccess {
    /// Whether [`Self::buffer_writes`] of this full collect ([`Scope::All`],
    /// `collect_planned`) lists what that of the same dispatch's
    /// `collect_writes` ([`Scope::Writes`]) lists, in the same order. A
    /// write set collect probes the same roots and slots as a full one
    /// without a split or a ray-resolve list, and only skips its checks of
    /// reads (constant windows), each of which marks the full collect
    /// unknown or adds reads alone: with every access known and no UAV
    /// counter, both pushed the same writes. Not proven (`false`) for a
    /// full collect that is unknown or reaches a counter, lists a
    /// ray-resolve dispatch through its `resolve_slots`
    /// ([`Self::qualify_rt`]), or took a split rule (`split_rescued`,
    /// `any_read`) or the constant window rule (`const_window_rescued`),
    /// which can know what the write set collect leaves unknown (a title
    /// memory root, `split::split_list`, a window's slot).
    pub(super) fn writes_as_collected(&self) -> bool {
        self.write_fence().is_none() && !self.rt_resolve && !self.split_rescued && !self.any_read && !self.const_window_rescued
    }

    /// The facts an [`HazardWave::rt_resolve_batch`] wave takes of every
    /// dispatch: whether it is a ray-resolve one (`resolve`), and whether
    /// [`Self::buffer_writes`] lists its stores under `unique` (each
    /// store's Metal address the sole GPU name of its bytes). The split's
    /// [`Self::shadow`] collect too, so its wave plans what `SPLIT_READS=1`
    /// would (W12.3 P2-3).
    pub(super) fn qualify_rt(&mut self, resolve: bool, mut unique: impl FnMut(GpuRange, GpuRange) -> bool) {
        self.qualify_rt_dyn(resolve, &mut unique);
    }

    fn qualify_rt_dyn(&mut self, resolve: bool, unique: &mut dyn FnMut(GpuRange, GpuRange) -> bool) {
        self.rt_resolve = resolve;
        self.rt_backed = self.buffer_writes(&mut *unique).is_ok();
        if let Some(shadow) = self.shadow.as_deref_mut() {
            shadow.qualify_rt_dyn(resolve, unique);
        }
    }

    pub(super) fn mark(&mut self, why: Unknown) {
        self.unknown = true;
        self.why |= 1 << why as u8;
    }

    /// W12-236c: where a collect's slot probes begin, for [`Self::rewind`]
    /// (the lock-free probes' miss reads them all again under the lock).
    /// The probes push accesses and named textures, set flags, and merge
    /// into an equal access already listed (`store_only` may clear;
    /// `indirect` and a texture's `write` may set): those bits are kept for
    /// every entry listed now, on the stack for a list of up to 32.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            accesses: Inline::from_iter(self.accesses.iter().map(|a| (a.indirect, a.store_only))),
            textures: Inline::from_iter(self.textures.iter().map(|t| t.write)),
            flags: Flags::of(self),
            dedup: self.dedup,
        }
    }

    /// Back to `mark` ([`Self::checkpoint`] of this list): what the probes
    /// pushed is dropped (the room kept), what they merged or set undone.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn rewind(&mut self, mark: Checkpoint) {
        let (accesses, textures) = (mark.accesses.as_slice(), mark.textures.as_slice());
        self.accesses.truncate(accesses.len());
        for (access, &(indirect, store_only)) in self.accesses.iter_mut().zip(accesses) {
            access.indirect = indirect;
            access.store_only = store_only;
        }
        self.textures.truncate(textures.len());
        for (texture, &write) in self.textures.iter_mut().zip(textures) {
            texture.write = write;
        }
        mark.flags.restore(self);
        self.dedup = mark.dedup;
    }

    /// Reads bytes no list names, and nothing more is known of them: any
    /// buffer bytes and any texture. Only a read meets it without a barrier
    /// ([`Self::any_read_conflict`]; texture writes by R1).
    fn read_any(&mut self) {
        self.any_read = true;
        self.texture_read = true;
        self.split_rescued = true;
    }

    /// Whether some access stores to buffer bytes: a write, an atomic or a
    /// UAV counter.
    fn writes_buffer(&self) -> bool {
        self.accesses.iter().any(|access| access.kind != Kind::Read)
    }

    /// Whether some access may be a texture access of buffer bytes (a
    /// typed buffer view, [`Self::typed_buffer`]): a typed view, a read of
    /// bytes no list names ([`Self::any_read`], an unresolved heap read,
    /// which may go through a typed view), or an unknown access (an
    /// unresolved heap write among them). Only a barrier of texture scope
    /// orders it.
    fn may_reach_typed(&self) -> bool {
        self.typed_buffer || self.any_read || self.unknown
    }

    /// Reads of any bytes on one side against a buffer store on the other.
    fn any_read_conflict(&self, next: &Self) -> bool {
        (self.any_read && next.writes_buffer()) || (next.any_read && self.writes_buffer())
    }

    #[cfg(test)]
    fn marked(&self, why: Unknown) -> bool {
        self.why & 1 << why as u8 != 0
    }

    fn push(&mut self, gpu: (u64, u64), title: (u64, u64), kind: Kind) {
        self.push_from(Origin::Slot, gpu, title, kind);
    }

    fn push_from(&mut self, origin: Origin, gpu: (u64, u64), title: (u64, u64), kind: Kind) {
        self.push_from_in(self.dedup.mode, origin, gpu, title, kind);
    }

    /// [`Self::push_from`] under `mode`: with the switch, an access whose
    /// key [`Self::dedup`] has not seen has no equal in the list and is
    /// pushed without the search (`shadow`: the search decides, and the
    /// filter's claim is checked against it).
    pub(super) fn push_from_in(&mut self, mode: HazardFast, origin: Origin, gpu: (u64, u64), title: (u64, u64), kind: Kind) {
        let range = |(address, bytes): (u64, u64)| {
            GpuRange::new(address, bytes).filter(|_| address.checked_add(bytes).is_some())
        };
        match range(gpu).zip(range(title)) {
            Some((gpu, title)) => {
                let store_only = self.store_probe && kind == Kind::Write && origin == Origin::Slot;
                let access = Access { gpu, title, kind, origin, indirect: origin == Origin::Indirect, backing: None, store_only };
                if mode != HazardFast::Off {
                    self.push_filtered(mode, access);
                } else if let Some(existing) = self.accesses.iter_mut().find(|existing| **existing == access) {
                    existing.indirect |= access.indirect;
                    existing.store_only &= access.store_only;
                } else {
                    if self.accesses.capacity() == 0
                        && (super::metal_compute_encode_v2::enabled() || super::metal_compute_encode_v3::enabled())
                    {
                        // `VICTORY_METAL_COMPUTE_ENCODE_V2`/`V3`: the room of a recycled list.
                        self.accesses = take_pooled();
                    }
                    self.accesses.push(access);
                }
            }
            None => self.mark(Unknown::BadRange),
        }
    }

    /// [`Self::push_from_in`]'s merge or push of `access` through
    /// [`Self::dedup`]'s filter while it has seen the whole list; `shadow`: the search
    /// decides, the filter's claim is checked against it. `2`: a list's
    /// first push takes the room of the last one recycled ([`Self::recycle`]).
    #[inline(never)]
    fn push_filtered(&mut self, mode: HazardFast, access: Access) {
        if self.accesses.capacity() == 0 {
            if mode.v2() {
                self.accesses = hazard_fast::take_spare();
            } else if super::metal_compute_encode_v2::enabled() || super::metal_compute_encode_v3::enabled() {
                // `VICTORY_METAL_COMPUTE_ENCODE_V2`/`V3`: the pool [`Self::recycle`] fills.
                self.accesses = take_pooled();
            }
            if self.accesses.capacity() == 0 {
                // Most dispatches list 4 to 24: one allocation, not three.
                self.accesses.reserve(24);
            }
        }
        let filtered = self.dedup.covers(self.accesses.len());
        let bit = Bloom::<2>::bit(&access);
        let unseen = filtered && !self.dedup.bloom.may_hold(bit);
        let shadow = mode.shadowed();
        if unseen && !shadow {
            self.dedup.insert(bit);
            self.accesses.push(access);
            return;
        }
        let existing = self.accesses.iter_mut().find(|existing| **existing == access);
        if unseen {
            hazard_fast::note_shadow(existing.is_none());
            if super::metal_compute_encode_v3::is_shadow() {
                super::metal_compute_encode_v3::mismatch(existing.is_none(), "push_from_in");
            }
        }
        match existing {
            Some(existing) => {
                existing.indirect |= access.indirect;
                existing.store_only &= access.store_only;
            }
            None => {
                if filtered {
                    self.dedup.insert(bit);
                }
                self.accesses.push(access);
            }
        }
    }

    /// The list is done with (its dispatch decided): under
    /// `VICTORY_METAL_HAZARD_WAVE_FAST=2` its room goes to the next list
    /// this thread collects; under `VICTORY_METAL_COMPUTE_ENCODE_V2` to
    /// [`POOL`], which every other mode's first push takes from; otherwise
    /// it is dropped.
    pub(in crate::backend) fn recycle(self) {
        if self.dedup.mode.v2() {
            hazard_fast::keep_spare(self.accesses);
        } else if super::metal_compute_encode_v2::enabled() || super::metal_compute_encode_v3::enabled() {
            keep_pooled(self.accesses);
        }
    }

    /// Whether `accesses` or `textures` holds pre-allocated `Vec` capacity worth reusing.
    #[inline]
    pub(in crate::backend) fn has_capacity(&self) -> bool {
        self.accesses.capacity() > 0 || self.textures.capacity() > 0
    }

    /// Resets all fields in place while retaining `accesses` and `textures`
    /// `Vec` capacities (W12-311: eliminates cross-thread malloc/free thrashing
    /// in E5 V2 Fork-Join workers).
    #[inline]
    pub(in crate::backend) fn reset_in_place(&mut self) {
        self.accesses.clear();
        self.textures.clear();
        self.texture_read = false;
        self.texture_write = false;
        self.typed_buffer = false;
        self.writes_no_texture = false;
        self.unknown = false;
        self.why = 0;
        self.counter = false;
        self.bindings_read = false;
        self.any_read = false;
        self.split_rescued = false;
        self.split_windows = 0;
        self.const_window_rescued = false;
        self.shadow = None;
        self.rt_resolve = false;
        self.rt_backed = false;
        self.store_probe = false;
        self.rt_round = 0;
        self.dedup = Dedup::default();
    }

    fn read(&mut self, gpu: (u64, u64), title: (u64, u64)) {
        self.push(gpu, title, Kind::Read);
    }

    fn write(&mut self, gpu: (u64, u64), title: (u64, u64)) {
        self.push(gpu, title, Kind::Write);
    }

    fn atomic(&mut self, gpu: (u64, u64), title: (u64, u64), map: MapRef) {
        self.push(gpu, title, Kind::Atomic(map));
    }

    /// A named texture use, one entry per extent (written if any use writes).
    fn note_texture(&mut self, next: TextureUse) {
        match self.textures.iter_mut().find(|existing| existing.extent == next.extent) {
            Some(existing) => existing.write |= next.write,
            None => self.textures.push(next),
        }
    }

    /// A texture (or null) view-heap slot whose view reaches `extent`
    /// ([`ViewFacts::texture`]), reached as `access`. Without precise
    /// facts (`None`), R1: a read, writes come from the program's image
    /// stores alone. With them, what the shader does through the slot: the
    /// extent's subresources, or any texture when they are not named.
    pub(super) fn texture(&mut self, extent: Option<Option<TextureExtent>>, access: &BindingAccess) {
        let write = *access != BindingAccess::Read && !self.writes_no_texture;
        match extent {
            None => self.texture_read = true,
            Some(Some(extent)) => self.note_texture(TextureUse { extent, write }),
            Some(None) if write => self.texture_write = true,
            Some(None) => self.texture_read = true,
        }
    }

    pub(super) fn unknown(&self) -> bool {
        self.unknown
    }

    /// The [`Unknown`] reasons, one bit each (diagnostic only).
    pub(super) fn why(&self) -> u32 {
        self.why
    }

    /// Serializes every field of this `DispatchAccess` deterministically into `out`
    /// for 100% byte-for-byte verification in `encode_parallel_bench`.
    pub(super) fn serialize_packet(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.unknown));
        out.push(u8::from(self.texture_write));
        out.push(u8::from(self.texture_read));
        out.push(u8::from(self.any_read));
        out.extend_from_slice(&(self.accesses.len() as u32).to_le_bytes());
        for a in &self.accesses {
            out.push(a.origin as u8);
            out.extend_from_slice(&a.gpu.start.to_le_bytes());
            out.extend_from_slice(&a.gpu.end.to_le_bytes());
            out.extend_from_slice(&a.title.start.to_le_bytes());
            out.extend_from_slice(&a.title.end.to_le_bytes());
            let kind_tag: u8 = match a.kind {
                Kind::Read => 0,
                Kind::Write => 1,
                Kind::Atomic(_) => 2,
            };
            out.push(kind_tag);
        }
        out.extend_from_slice(&(self.textures.len() as u32).to_le_bytes());
        for t in &self.textures {
            out.extend_from_slice(&t.extent.backing.to_le_bytes());
            out.extend_from_slice(&t.extent.resource.to_le_bytes());
            out.extend_from_slice(&t.extent.mips.0.to_le_bytes());
            out.extend_from_slice(&t.extent.mips.1.to_le_bytes());
            out.extend_from_slice(&t.extent.slices.0.to_le_bytes());
            out.extend_from_slice(&t.extent.slices.1.to_le_bytes());
            out.push(u8::from(t.write));
        }
    }

    /// Whether an unproven backing ([`Unknown::Backing`], [`Unknown::Counter`])
    /// left it unknown.
    fn backing_unknown(&self) -> bool {
        self.why & (1 << Unknown::Backing as u8 | 1 << Unknown::Counter as u8) != 0
    }

    /// Names each buffer access by its backing too, as `backing` proves the
    /// bytes of its title range: section bytes compare in
    /// [`Access::overlaps`] (so [`HazardWave`] and [`HoistGuard`] see two
    /// title views of one section as the same bytes), private title memory
    /// is named by its title range alone, and any other access leaves the
    /// dispatch unknown ([`Unknown::Backing`], [`Unknown::Counter`] for a
    /// UAV counter), fenced on both sides and hoisting nothing past it.
    pub(super) fn prove_backing(&mut self, mut backing: impl FnMut(GpuRange) -> Backing) {
        if self.unknown {
            return;
        }
        let mut why = Vec::new();
        for access in &mut self.accesses {
            match backing(access.title) {
                Backing::Section(bytes) => access.backing = Some(bytes),
                Backing::Private => {}
                Backing::Unproven if access.origin == Origin::Counter => why.push(Unknown::Counter),
                Backing::Unproven => why.push(Unknown::Backing),
            }
        }
        why.into_iter().for_each(|why| self.mark(why));
    }

    /// What keeps [`Self::buffer_writes`] from listing writes, short of the
    /// per-write backing proof: an unknown access, then a UAV counter.
    pub(super) fn write_fence(&self) -> Option<WriteFence> {
        if self.unknown {
            Some(WriteFence::Unknown)
        } else if self.counter {
            Some(WriteFence::Counter)
        } else {
            None
        }
    }

    /// Every buffer range the dispatch may store to (writes and atomics),
    /// by Metal and by title address, when no [`Self::write_fence`] holds
    /// and `unique` proves, for each write's `(gpu, title)`, that its Metal
    /// address is the sole GPU name of its bytes ([`WriteFence::Backing`]
    /// otherwise). Texture writes are not buffer bytes: a texture view over
    /// a buffer entry is unknown ([`Unknown::TextureOverBuffer`]), the rule
    /// [`HoistGuard`] hoists translations by.
    pub(super) fn buffer_writes(&self, mut unique: impl FnMut(GpuRange, GpuRange) -> bool) -> Result<Vec<(GpuRange, GpuRange)>, WriteFence> {
        if let Some(fence) = self.write_fence() {
            return Err(fence);
        }
        self.accesses.iter()
            .filter(|access| access.kind != Kind::Read)
            .map(|access| unique(access.gpu, access.title).then_some((access.gpu, access.title)).ok_or(WriteFence::Backing))
            .collect()
    }

    /// W12-125 (Astra P1): a dispatch of an encoder whose plan requires sole
    /// backing (`sole`: `metal_submit_plan::sole_backing_head`, a hop-bound
    /// head, or a top-15 head where `VICTORY_METAL_CS_TOP15_CONCURRENT`
    /// takes it, W12-144), is unknown
    /// ([`Unknown::UnprovenBacking`]) unless `unique` proves, for each of its
    /// buffer stores and atomics, that its Metal address is the sole GPU name
    /// of its bytes. [`Access::overlaps`] compares Metal or title addresses,
    /// and a writable section mapped twice puts the same bytes at disjoint
    /// ones under both, so [`HazardWave`] keeps a barrier and [`HoistGuard`]
    /// keeps the interval's translations in place across an unproven write.
    /// The split's [`Self::shadow`] collect too (W12.3 P2-3).
    pub(super) fn require_sole_backing(&mut self, sole: bool, mut unique: impl FnMut(GpuRange, GpuRange) -> bool) {
        if sole {
            self.require_sole_backing_dyn(&mut unique);
        }
    }

    fn require_sole_backing_dyn(&mut self, unique: &mut dyn FnMut(GpuRange, GpuRange) -> bool) {
        if !self.unknown && self.accesses.iter().any(|access| access.kind != Kind::Read && !unique(access.gpu, access.title)) {
            self.mark(Unknown::UnprovenBacking);
        }
        if let Some(shadow) = self.shadow.as_deref_mut() {
            shadow.require_sole_backing_dyn(unique);
        }
    }

    /// Buffer bytes the shader reaches through a view-heap slot, as the
    /// shader uses the slot (`access`), whatever the descriptor's kind: a
    /// store through a slot holding an SRV writes. Atomics commute only on
    /// a raw (untyped) entry.
    fn view(&mut self, gpu: (u64, u64), title: (u64, u64), access: &BindingAccess, raw: bool) {
        match access {
            BindingAccess::Read => self.read(gpu, title),
            BindingAccess::Atomic(map) if raw => self.atomic(gpu, title, *map),
            BindingAccess::Atomic(_) | BindingAccess::Write => self.write(gpu, title),
        }
    }

    /// A view-heap slot as a live probe read it under one heaps lock: its
    /// entry (`gpu_va`, `metadata`) and the facts of the view installed at
    /// its physical slot (`live`, `None`: no record key there), reached as
    /// `access`. A NULL entry with no key stays unknown whatever this
    /// command's own view at the slot (`own`, read only then) says: another
    /// command of the submission may have installed what is there (Astra
    /// P2-2); `own` refines the reason alone ([`null_entry_reason`]).
    fn probed(&mut self, gpu_va: u64, metadata: u64, live: Option<&ViewFacts>, own: impl FnOnce() -> Option<ViewFacts>, access: &BindingAccess) {
        if live.is_none() && gpu_va == 0 && metadata & 0xffff_ffff == 0 {
            self.mark(null_entry_reason(gpu_va, metadata, own().as_ref()));
            return;
        }
        self.slot(gpu_va, metadata, live, access);
    }

    /// The view-heap slot whose entry is `gpu_va` and `metadata` and whose
    /// view is `facts` (`None`: no live view), reached as `access`.
    fn slot(&mut self, gpu_va: u64, metadata: u64, facts: Option<&ViewFacts>, access: &BindingAccess) {
        let Some(facts) = facts else {
            self.mark(Unknown::NoViewFacts);
            return;
        };
        match facts.class {
            ViewClass::Sampler => return,
            // A texture entry has no GPU address: one there is a buffer's,
            // whose bytes a texture read would drop.
            ViewClass::Texture if gpu_va != 0 => {
                self.mark(Unknown::TextureOverBuffer);
                return;
            }
            ViewClass::Texture => {
                self.texture(facts.texture, access);
                return;
            }
            ViewClass::NoResource if gpu_va == 0 => {
                self.texture(facts.texture, access);
                return;
            }
            ViewClass::NoResource | ViewClass::Buffer => {}
        }
        // Both the shader-visible GPU interval and the original title
        // interval, since overlapping no-copy windows may have different
        // Metal virtual addresses.
        //
        // Every writer of a buffer entry (`metal_heap::entry_named`, the
        // typed view, the pure and prepared passes) sizes it with the bytes
        // of `metal_views::buffer_request` under the same clamp switch, as
        // `view_facts` takes them, both capped at `u32::MAX`: raw, typed
        // (bytes, not elements; `gpu_va` at the first byte) and constant
        // views (unrounded) alike. Another size or a NULL entry over a
        // range is an entry not made from this view (a refused typed view,
        // unmapped or contended memory, a slot rewritten since): unknown.
        let bytes = metadata & 0xffff_ffff;
        match facts.title {
            // A null view over a null entry reads and writes nothing.
            TitleRange::Null if gpu_va == 0 && bytes == 0 => {}
            TitleRange::Range(va, len) if va != 0 && len == bytes => {
                let typed = metadata & TYPED_BUFFER != 0;
                self.typed_buffer |= typed;
                self.view((gpu_va, bytes), (va, len), access, !typed);
            }
            TitleRange::Range(..) if gpu_va == 0 && bytes == 0 => self.mark(Unknown::NullEntry),
            TitleRange::Null | TitleRange::Range(..) => self.mark(Unknown::TitleMismatch),
            TitleRange::Unknown => self.mark(Unknown::TitleUnknown),
        }
        if facts.counter.is_some() {
            self.counter = true;
        }
        match facts.counter {
            None => {}
            // Title memory only: named by its title address twice, which
            // overlaps every Metal name of the same bytes through the title
            // interval; a conflict diagnostic names no Metal bytes for it.
            Some(Some(address)) => self.push_from(Origin::Counter, (address, 4), (address, 4), Kind::Write),
            Some(None) => self.mark(Unknown::CounterUnknown),
        }
    }

    /// Why `next` must wait for `self` (or `self` for `next`), the first
    /// reason found; `None` when it need not.
    #[cfg(test)]
    fn conflict(&self, next: &Self) -> Option<Conflict> {
        self.find_conflict(next).map(Found::conflict)
    }

    /// The first reason `next` must wait for `self`, a buffer conflict not
    /// yet described ([`Found::conflict`]).
    #[cfg(test)]
    fn find_conflict<'a>(&'a self, next: &'a Self) -> Option<Found<'a>> {
        self.find_conflict_with(next, None)
    }

    /// [`Self::find_conflict`], the buffer pair found through `index` when
    /// there is one (kept over `self.accesses`, F1): the same pair.
    fn find_conflict_with<'a>(&'a self, next: &'a Self, index: Option<&WaveIndex>) -> Option<Found<'a>> {
        if self.unknown {
            return Some(Found::Reason(Conflict::UnknownWave));
        }
        if next.unknown {
            return Some(Found::Reason(Conflict::UnknownNext));
        }
        if self.any_read_conflict(next) {
            return Some(Found::Reason(Conflict::AnyRead));
        }
        if self.texture_conflict(next) {
            return Some(Found::Reason(Conflict::Texture));
        }
        if let Some(index) = index {
            return index.first_buffer_conflict(&self.accesses, &next.accesses);
        }
        next.accesses.iter()
            .find_map(|n| self.accesses.iter().find(|e| n.overlaps(e) && !n.commutes(e)).map(|e| Found::Buffer(e, n)))
    }

    /// R1 between `self` (the wave) and `next`: an unnamed texture write
    /// against any texture use, an unnamed read against any texture write;
    /// named textures ([`Self::textures`]) where a write meets an extent
    /// that overlaps it ([`TextureExtent::overlaps`]).
    fn texture_conflict(&self, next: &Self) -> bool {
        let touches = |x: &Self| x.texture_read || x.texture_write || !x.textures.is_empty();
        let writes = |x: &Self| x.texture_write || x.textures.iter().any(|t| t.write);
        (next.texture_write && touches(self))
            || (self.texture_write && touches(next))
            || (next.texture_read && writes(self))
            || (self.texture_read && writes(next))
            || next.textures.iter().any(|n| self.textures.iter().any(|e| (n.write || e.write) && n.extent.overlaps(&e.extent)))
    }

    fn join(&mut self, next: &Self) {
        self.join_flags(next);
        for access in &next.accesses {
            if let Some(existing) = self.accesses.iter_mut().find(|existing| **existing == *access) {
                existing.indirect |= access.indirect;
                existing.store_only &= access.store_only;
            } else {
                self.accesses.push(*access);
            }
        }
    }

    /// What [`Self::join`] takes of `next` but its buffer accesses: the
    /// flags and the named textures. The accesses it pushes pass by
    /// [`Self::dedup`]'s filter: forgotten, a later push searches.
    fn join_flags(&mut self, next: &Self) {
        self.dedup.forget();
        self.unknown |= next.unknown;
        self.any_read |= next.any_read;
        self.why |= next.why;
        self.counter |= next.counter;
        self.texture_read |= next.texture_read;
        self.texture_write |= next.texture_write;
        self.typed_buffer |= next.typed_buffer;
        for texture in &next.textures {
            self.note_texture(*texture);
        }
    }

    /// [`Self::find_conflict_with`] with the buffer pair found through
    /// `hot`, the rows of `self.accesses`: the same reason, the same pair.
    fn find_conflict_hot<'a>(&'a self, next: &'a Self, hot: &mut HotRows) -> Option<Found<'a>> {
        if self.unknown {
            return Some(Found::Reason(Conflict::UnknownWave));
        }
        if next.unknown {
            return Some(Found::Reason(Conflict::UnknownNext));
        }
        if self.any_read_conflict(next) {
            return Some(Found::Reason(Conflict::AnyRead));
        }
        if self.texture_conflict(next) {
            return Some(Found::Reason(Conflict::Texture));
        }
        hot.first_buffer_conflict(&self.accesses, &next.accesses)
    }

    #[cfg(test)]
    pub(super) fn set_v3_fuzz_flags(
        &mut self,
        texture_read: bool,
        texture_write: bool,
        typed_buffer: bool,
        counter: bool,
        any_read: bool,
        rt_resolve: bool,
        rt_backed: bool,
    ) {
        self.texture_read |= texture_read;
        self.texture_write |= texture_write;
        self.typed_buffer |= typed_buffer;
        self.counter |= counter;
        self.any_read |= any_read;
        self.rt_resolve = rt_resolve;
        self.rt_backed = rt_backed;
    }

    /// `VICTORY_METAL_HAZARD_WAVE_V3`: direct O(small) conflict check for
    /// `WaveState::Single` without `HotRows` or `WaveIndex`.
    #[inline]
    pub(super) fn find_conflict_direct<'a>(&'a self, next: &'a Self) -> Option<Found<'a>> {
        if self.unknown {
            return Some(Found::Reason(Conflict::UnknownWave));
        }
        if next.unknown {
            return Some(Found::Reason(Conflict::UnknownNext));
        }
        if self.any_read_conflict(next) {
            return Some(Found::Reason(Conflict::AnyRead));
        }
        if self.texture_conflict(next) {
            return Some(Found::Reason(Conflict::Texture));
        }
        super::metal_hazard_wave_v3::find_buffer_conflict_direct(&self.accesses, &next.accesses)
    }

    /// `VICTORY_METAL_HAZARD_WAVE_V3`: fast-copies a single dispatch into an
    /// empty wave list (`self.accesses` empty) without O(N^2) dedup, while
    /// preserving any narrow-barrier textures already held by `self`.
    #[inline]
    pub(super) fn copy_single_from(&mut self, next: &Self) {
        debug_assert!(self.accesses.is_empty());
        self.join_flags(next);
        self.accesses.extend_from_slice(&next.accesses);
    }

    /// Clears all fields of `self` while keeping backing `Vec` capacities.
    #[inline]
    pub(super) fn clear_for_v3_reuse(&mut self) {
        self.accesses.clear();
        self.dedup.clear();
        self.texture_read = false;
        self.texture_write = false;
        self.textures.clear();
        self.typed_buffer = false;
        self.unknown = false;
        self.any_read = false;
        self.why = 0;
        self.counter = false;
    }

    #[inline]
    pub(super) fn accesses_slice(&self) -> &[Access] {
        &self.accesses
    }

    /// Named textures and write flags for E13 (`VICTORY_METAL_DEPS_CENSUS=1`, observation only).
    #[inline]
    pub(super) fn census_textures(&self) -> impl Iterator<Item = (u64, bool)> + '_ {
        self.textures.iter().map(|t| (t.extent.resource, t.write))
    }

    #[inline]
    pub(super) fn find_conflict_hot_pub<'a>(&'a self, next: &'a Self, hot: &mut HotRows) -> Option<Found<'a>> {
        self.find_conflict_hot(next, hot)
    }

    #[inline]
    pub(super) fn find_conflict_with_pub<'a>(&'a self, next: &'a Self, index: Option<&WaveIndex>) -> Option<Found<'a>> {
        self.find_conflict_with(next, index)
    }

    #[inline]
    pub(super) fn join_indexed_pub(&mut self, next: &Self, index: &mut WaveIndex) {
        self.join_indexed(next, index);
    }

    /// Constructs an empty `DispatchAccess` reusing a worker-local `Vec<Access>`.
    #[inline]
    pub(super) fn from_reused_vec(mut buf: Vec<Access>) -> Self {
        buf.clear();
        Self { accesses: buf, ..Self::default() }
    }

    /// Extracts the backing `Vec<Access>` for worker-local recycling.
    #[inline]
    pub(super) fn into_reusable_vec(mut self) -> Option<Vec<Access>> {
        let mut buf = std::mem::take(&mut self.accesses);
        if buf.capacity() == 0 {
            None
        } else {
            buf.clear();
            Some(buf)
        }
    }

    /// Whether two wave lists hold the same accesses (every field, in
    /// order) and the same joined flags and named textures (extents and
    /// write flags, in order).
    fn same_list(&self, other: &Self) -> bool {
        let fields = |a: &Access| (a.gpu, a.title, a.kind, a.origin, a.indirect, a.backing, a.store_only);
        let flags = |d: &Self| (d.unknown, d.why, d.counter, d.any_read, d.texture_read, d.texture_write, d.typed_buffer);
        flags(self) == flags(other)
            && self.textures == other.textures
            && self.accesses.len() == other.accesses.len()
            && self.accesses.iter().zip(&other.accesses).all(|(a, b)| fields(a) == fields(b))
    }
}

/// What a backend root view (`root_layout`'s `RootSlot::Srv` and `Uav`)
/// leaves unknown, `None` for one that cannot meet title bytes:
/// - `SLOT_STRIDES`, `SLOT_VIEW_ADDRESSES` (`metal_memory::ViewTables`) and
///   `SLOT_SAMPLER_HEAP`: tables the host writes on the CPU with the heap
///   entries, read-only to every shader and outside any title window. A
///   view address read there is a number; the program dereferences it
///   only through title memory by address, `SLOT_MEMORY`;
/// - `SLOT_FAULTS`: a backend list of missing pages the shaders only store
///   to and the host reads after the frame (`Directory::take_faults`); no
///   shader reads it and it holds no title bytes. Known only beside the
///   `SLOT_MEMORY` it serves (`memory`: the layout has that SRV, both from
///   `memory_entry`), which leaves the dispatch unknown anyway; alone it is
///   a root UAV the planner does not know;
/// - `SLOT_CONST_WINDOW_FAULTS` (constant windows' shadow mode): the
///   backend's own counters (`MetalBackend::const_window_faults`), which
///   shaders only take no-return `add` and `or` atomics on and the host
///   samples while recording commands (each time recording binds that root,
///   `metal_const_window::note_faults`). No title bytes, no shader read, and
///   the atomics give the same counts in any order;
/// - `SLOT_MEMORY`: loads and stores of any title bytes by address through
///   memory views the slot lists do not show: always unknown.
pub(super) fn backend_root(uav: bool, slot: u8, memory: bool) -> Option<Unknown> {
    use victory_shader::emit::{
        SLOT_CONST_WINDOW_FAULTS, SLOT_FAULTS, SLOT_MEMORY, SLOT_SAMPLER_HEAP, SLOT_STRIDES, SLOT_VIEW_ADDRESSES,
    };
    match (uav, slot) {
        (false, SLOT_STRIDES | SLOT_SAMPLER_HEAP | SLOT_VIEW_ADDRESSES) => None,
        (true, SLOT_FAULTS) if memory => None,
        (true, SLOT_CONST_WINDOW_FAULTS) => None,
        (false, SLOT_MEMORY) => Some(Unknown::RootMemory),
        _ => Some(Unknown::RootOther),
    }
}

/// What the root CBV of a constant window (`b<SLOT_CONST_WINDOWS + k>`,
/// `metal_const_window`) at top-level offset `at` leaves unknown, `None`
/// for one whose title bytes the dispatch's exact heap slots list. It is
/// not a guest root: recording binds the zero buffer there and keeps the
/// window in `windows` with the heap slot it names, which it also adds to
/// the exact list (`heap_slots`) and the deferred slots. Each submission
/// then patches the root (`metal_const_window::patch`) with
/// - the buffer of the live entry at that slot (a buffer view at least the
///   window long): bytes of that view, which the probe of the slot lists;
/// - the zero buffer with the window's heap bit set: the shader reads the
///   slot's view through the heap, as the probe lists it;
/// - the zero buffer alone (a null entry, a texture, no slot: past the
///   heap or no view heap): the backend's own read-only zeros, no title
///   bytes, nothing to list.
///
/// Unknown: no window recorded at `at`, or a slot not in the exact list or
/// of another heap than the summary's (`view_heap`). With no exact list
/// (`heap_slots` `None`) a window is unknown: the binding slots of E2
/// ([`SlotList::Bindings`]) do not list the slot a window reads, so such a
/// dispatch with a window stays unknown even when [`reads_listed`]. What the
/// probe of a listed slot reads must still be what the submission bound
/// ([`window_entry`]).
pub(super) fn window_root(windows: &StageWindows, at: u32, view_heap: Option<usize>, heap_slots: Option<&[u32]>) -> Option<Unknown> {
    let Some(window) = windows.windows.iter().find(|w| w.at == at) else {
        return Some(Unknown::ConstWindow);
    };
    let (heap, index) = window.slot?;
    let listed = heap_slots.is_some_and(|slots| slots.contains(&index)) && view_heap.is_none_or(|h| h == heap);
    (!listed).then_some(Unknown::ConstWindow)
}

/// The constant windows of `windows` whose root reads slot `index` of the
/// view heap `view_heap` ([`window_root`]).
pub(super) fn windows_at(windows: &StageWindows, view_heap: Option<usize>, index: u32) -> usize {
    windows.windows.iter().filter(|w| w.slot.is_some_and(|slot| Some(slot.0) == view_heap && slot.1 == index)).count()
}

/// What the constant windows of `windows` at slot `index` of the view heap
/// leave unknown, given `live`, the `(gpu_va, metadata)` the probe of that
/// slot read (and lists), and `entries`, what the submission bound
/// (`metal_const_window::patch`; [`window_bound`]).
pub(super) fn window_entry(
    windows: &StageWindows, view_heap: Option<usize>, index: u32, live: (u64, u64), entries: &Entries, bounds_checked: bool, shadow: bool,
) -> Option<Unknown> {
    windows.windows.iter()
        .filter(|w| w.slot.is_some_and(|slot| Some(slot.0) == view_heap && slot.1 == index))
        .find_map(|w| {
            let (bind, entry, _) = entries.bound_in(windows, w);
            window_bound(bind, entry.map(|e| (e.gpu_va, e.metadata)), live, w.bytes, bounds_checked, shadow)
        })
}

/// What one constant window of `bytes` leaves unknown when the submission
/// bound it as `bind` from the entry `bound` (its `(gpu_va, metadata)`),
/// and the probe of its slot reads `live`:
/// - [`Bind::Window`]: the root CBV holds `bound`'s buffer, fixed at
///   staging. The probe lists `live`, read later: a slot rewritten in
///   between (refresh ahead for a later packet) leaves the CBV reading
///   bytes the probe does not list, so the two must be the same entry.
/// - [`Bind::Heap`]: the shader reads the slot itself, as every heap read,
///   which the probe lists. Without the converter's bounds checks
///   (`bounds_checked` false) a load the view does not cover reads the
///   memory past its end, unlisted: unknown for a short view at binding
///   ([`Fallback::Short`]) and for any live view that does not cover the
///   window ([`metal_const_window::covers`]).
/// - [`Bind::Zero`]: our read-only zeros in non-shadow mode, whatever the
///   slot holds later. In `shadow` mode (`VICTORY_SHADER_CONST_WINDOW=shadow`)
///   the shader still performs the heap read and returns its value, so with
///   `!bounds_checked` a live entry that does not cover `bytes` stays unknown.
pub(super) fn window_bound(
    bind: Bind, bound: Option<(u64, u64)>, live: (u64, u64), bytes: u32, bounds_checked: bool, shadow: bool,
) -> Option<Unknown> {
    match bind {
        Bind::Window { .. } => (bound != Some(live)).then_some(Unknown::ConstWindow),
        Bind::Heap(why) if !bounds_checked => {
            (why == Fallback::Short || !metal_const_window::covers(live.0, live.1, bytes)).then_some(Unknown::ConstWindow)
        }
        Bind::Zero(_) if shadow && !bounds_checked => {
            (!metal_const_window::covers(live.0, live.1, bytes)).then_some(Unknown::ConstWindow)
        }
        Bind::Heap(_) | Bind::Zero(_) => None,
    }
}

/// What a dispatch takes through slot `index` of the view heap, which its
/// exact list names `reached` times, `windows` of them as a constant
/// window's slot ([`windows_at`]); `access` its summary's slot uses (`None`:
/// none, a write). A window reads its view (by its root CBV or its heap
/// path): a read, not one more unlisted use, which
/// [`SlotAccess::of`] takes for a write in a program that writes through
/// any binding. Never an atomic: a window's read does not commute.
/// `same_atomics`: E3 (`VICTORY_METAL_CCS_EXTENDED`,
/// [`SlotAccess::of_in`]).
pub(super) fn slot_use(access: Option<&SlotAccess>, index: u32, reached: usize, windows: usize, same_atomics: bool) -> BindingAccess {
    let Some(access) = access else { return BindingAccess::Write };
    let used = access.of_in(index, Some(reached.saturating_sub(windows)), same_atomics);
    if windows == 0 { used } else { BindingAccess::combine([&used, &BindingAccess::Read]) }
}

/// Diagnostic classification of a live slot probe (exact or deferred,
/// `DispatchAccess::probed`) that saw a NULL entry with no live heap view
/// key (`facts == None`): the dispatch ALWAYS stays
/// fenced (`unknown = true`), because another command in the same submission
/// may have installed a different view at the same physical slot. Only if
/// this command's own deferred slot names a non-null range do we refine the
/// diagnostic reason from [`Unknown::NoViewFacts`] to [`Unknown::NullEntry`].
pub(super) fn null_entry_reason(
    gpu_va: u64, metadata: u64, deferred_facts: Option<&ViewFacts>,
) -> Unknown {
    if gpu_va == 0
        && metadata & 0xffff_ffff == 0
        && matches!(deferred_facts, Some(ViewFacts { class: ViewClass::NoResource | ViewClass::Buffer, title: TitleRange::Range(..), .. }))
    {
        Unknown::NullEntry
    } else {
        Unknown::NoViewFacts
    }
}

/// The deferred slots of a dispatch that its exact heap slots did not
/// already resolve: `resolved` holds the physical slots of `heap` (the view
/// heap) probed through the exact list. A deferred slot names its physical
/// slot by its twin, if any; when several deferred slots name one physical
/// slot, the last one wins (matching the submission boundary's install order).
pub(super) fn unresolved_deferred<'a>(
    deferred: &'a [DeferredSlot], heap: Option<usize>, resolved: &'a [u32],
) -> impl Iterator<Item = &'a DeferredSlot> {
    let mut seen: Vec<(usize, u32)> = Vec::new();
    deferred.iter().rev().filter(move |slot| {
        let physical = slot.twin.unwrap_or(slot.index);
        if (Some(slot.heap) == heap && resolved.contains(&physical)) || seen.contains(&(slot.heap, physical)) {
            return false;
        }
        seen.push((slot.heap, physical));
        true
    })
}

/// Forced hoisting of indirect argument translations (the encoders
/// `VICTORY_METAL_PARTICLE_CONCURRENT` orders by hazards): a dispatch's translation may
/// move before the earlier dispatches of its title barrier interval only
/// when every one of them lists its accesses and none writes (or takes an
/// atomic on) the argument or count bytes by their Metal address or by
/// their title address. A producer can wrap the same title bytes in
/// another Metal buffer than the one the arguments are read through.
#[derive(Default)]
pub(super) struct HoistGuard {
    earlier: DispatchAccess,
    /// `VICTORY_METAL_FAST_COMPUTE_PLAN` (F1): `earlier`'s accesses indexed.
    index: Option<WaveIndex>,
}

impl HoistGuard {
    /// A guard that indexes its accesses when `fast` (F1); the same answers.
    pub(super) fn new(fast: bool) -> Self {
        Self { earlier: DispatchAccess::default(), index: fast.then(WaveIndex::default) }
    }

    /// A title barrier or a helper ended the interval.
    pub(super) fn clear(&mut self) {
        self.earlier = DispatchAccess::default();
        if let Some(index) = &mut self.index {
            index.clear();
        }
    }

    /// An earlier dispatch of the interval.
    pub(super) fn add(&mut self, dispatch: &DispatchAccess) {
        match &mut self.index {
            Some(index) => self.earlier.join_indexed(dispatch, index),
            None => self.earlier.join(dispatch),
        }
    }

    /// An earlier dispatch of an `RT_RESOLVE_BATCH` encoder's interval, as
    /// its wave lists it (`collect_planned` with `rt`, [`DispatchAccess::qualify_rt`]).
    /// One not [`DispatchAccess::rt_backed`] stores bytes some write of it
    /// may also reach under another name (a second mapping of the section, at
    /// disjoint Metal and title addresses), so the interval turns unknown as
    /// [`Self::add_writes`] does: no translation moves ahead of it, with
    /// `VICTORY_METAL_HOIST_WRITES_ONLY` or without (W12.3 Astra P1).
    pub(super) fn add_rt(&mut self, dispatch: &DispatchAccess) {
        self.add(dispatch);
        if !dispatch.rt_backed {
            self.earlier.unknown = true;
        }
    }

    /// `VICTORY_METAL_HOIST_WRITES_ONLY`: an earlier dispatch by its write
    /// set alone (`collect_writes`; `None`, one whose stores are not all its
    /// own, e.g. an ambient replacement after it). A translation only reads
    /// its argument and count bytes, so only a store to them can stale it.
    /// Every store must be listed and each write's Metal address proven the
    /// sole GPU name of its bytes (`unique`, [`DispatchAccess::buffer_writes`]):
    /// otherwise the interval turns unknown, since an alias wrapper can hold
    /// the argument bytes at another Metal and title address. Whether the
    /// write set was listed.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn add_writes(&mut self, writes: Option<&ResolveWrites>, unique: impl FnMut(GpuRange, GpuRange) -> bool) -> bool {
        self.add_write_list(writes.map(|writes| writes.buffer_writes(unique)))
    }

    /// [`Self::add_writes`] from the dispatch's full collect (`planned`, the
    /// encoder's [`collect_planned`], memoized) instead of a `collect_writes`
    /// of its own, when [`DispatchAccess::writes_as_collected`] proves both
    /// list the same writes: the same answer without another heaps lock.
    /// `None`: not proven, `collect_writes` decides.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn add_planned_writes(&mut self, planned: &DispatchAccess, unique: impl FnMut(GpuRange, GpuRange) -> bool) -> Option<bool> {
        planned.writes_as_collected().then(|| self.add_write_list(Some(planned.buffer_writes(unique))))
    }

    fn add_write_list(&mut self, writes: Option<Result<Vec<(GpuRange, GpuRange)>, WriteFence>>) -> bool {
        match writes {
            Some(Ok(listed)) => {
                // Through `add`, so an indexed guard (F1) finds them too.
                let mut written = DispatchAccess::default();
                for (gpu, title) in listed {
                    written.accesses.push(Access { gpu, title, kind: Kind::Write, origin: Origin::Slot, indirect: false, backing: None, store_only: false });
                }
                self.add(&written);
                true
            }
            _ => {
                self.earlier.unknown = true;
                false
            }
        }
    }

    /// Whether an earlier dispatch is already unknown: every later
    /// translation of the interval stays at its dispatch until [`Self::clear`]
    /// whatever later dispatches list, so they need not be collected.
    pub(super) fn earlier_unknown(&self) -> bool {
        self.earlier.unknown
    }

    /// Whether some earlier dispatch's accesses, or the arguments' own
    /// ranges (`args`), are not known.
    pub(super) fn unknown(&self, args: &DispatchAccess) -> bool {
        self.earlier.unknown || args.unknown
    }

    /// Whether an earlier dispatch writes bytes `args` reads.
    pub(super) fn overlaps(&self, args: &DispatchAccess) -> bool {
        if let Some(index) = &self.index {
            return index.writes_overlap(&self.earlier.accesses, &args.accesses);
        }
        args.accesses.iter().any(|a| self.earlier.accesses.iter().any(|e| e.kind != Kind::Read && a.overlaps(e)))
    }

    /// Whether the translation reading `args` stays at its dispatch.
    #[cfg(test)]
    pub(super) fn refuses(&self, args: &DispatchAccess) -> bool {
        self.unknown(args) || self.overlaps(args)
    }
}

#[derive(Default)]
pub(super) struct HazardWave {
    pending: bool,
    accesses: DispatchAccess,
    particle_batch_enabled: bool,
    /// Full shader digest and whether the title dispatch is indirect.
    batch_identity: Option<(u64, bool)>,
    /// Earlier, unrelated work that shared the wave when the batch began.
    /// Its hazards still require ordering even within a same-shader, same-kind batch.
    before_batch: Option<DispatchAccess>,
    /// [`Self::rt_resolve_batch`] decides: a [`RT_RESOLVE_BATCH_HEAD`] wave
    /// with `VICTORY_METAL_RT_RESOLVE_BATCH=1` ([`Self::for_head`]), or a
    /// dry one with the switch on at all ([`Self::dry_for_head`]). Off, every
    /// decision is as without the switch.
    rt_batch: bool,
    /// A dry plan (W12-104b P2-2): its decisions are `1`'s, counted as
    /// `rt_resolve_batch_shadow`, never as left out.
    dry: bool,
    /// The ray-resolve batch of the wave ([`Self::rt_resolve_batch`]): full
    /// shader digest and dispatch kind, and the wave when it began.
    rt_identity: Option<RtId>,
    rt_before: Option<DispatchAccess>,
    /// A write-after-write was left out since the last barrier: any other
    /// dispatch ends the batch with one (W12-104b P1-4), and so does the
    /// encoder ([`Self::batch_pending`]).
    rt_elided: bool,
    /// Some dispatch of the wave is not [`DispatchAccess::rt_backed`]
    /// (W12-104b P1-3): no write-after-write is left out until a barrier.
    rt_unbacked: bool,
    /// While conflicts are logged: each wave dispatch's shader by the index
    /// of the first access it added to `accesses` (in order), so a buffer
    /// conflict names the dispatch that recorded the wave's side.
    owners: Vec<(usize, ShaderTag)>,
    /// Every pair behind each barrier is taken ([`Self::for_head`],
    /// `VICTORY_METAL_CCS_CONFLICT_ALL`); off, the planner stops at the first.
    all: bool,
    /// The pairs behind the last barrier, until [`Self::note_all`] takes them.
    found_all: Vec<AllPair>,
    /// While `all`: each wave access by every dispatch shader that took it,
    /// where `accesses` keeps one copy of identical ranges, so a barrier
    /// names each shader behind the bytes ([`Self::all_pairs`]). Empty
    /// otherwise.
    all_accesses: Vec<(Access, Option<ShaderTag>)>,
    /// `VICTORY_METAL_4E7B_SPLIT_READS=shadow`: the wave the split would
    /// plan, fed each dispatch's [`DispatchAccess::shadow`]; it ends at the
    /// title's barriers ([`Self::clear`]) and at its own.
    shadow: Option<Box<HazardWave>>,
    /// This wave is another's [`Self::shadow`]: its ray-resolve outcomes
    /// are not counted ([`note_rt_batch`]).
    split_shadow: bool,
    /// `VICTORY_METAL_FAST_COMPUTE_PLAN` (F1): `accesses` indexed, and
    /// `before_batch` while there is one.
    index: Option<WaveIndex>,
    before_index: Option<WaveIndex>,
    /// `VICTORY_METAL_ENCODE_LOOP_FAST` ([`LoopFast`]): `index` is made only
    /// once `accesses` holds this many ([`fast_wave::LAZY_INDEX_AT`]); a
    /// barrier puts it in `spare`, its buckets kept for the next one.
    lazy_at: Option<usize>,
    spare: Option<WaveIndex>,
    /// `VICTORY_METAL_ENCODE_LOOP_FAST=shadow`: a lazy wave fed every
    /// decision and barrier of this one, its answers compared.
    twin: Option<Box<HazardWave>>,
    /// This wave is another's [`Self::twin`]: the split's shared counters
    /// (`split::COUNTERS`) are the live wave's to count, once per decision.
    lazy_twin: bool,
    /// A wave with a [`Self::twin`], and the twin: the first conflict of
    /// the last decision, named or not ([`conflicts_logged`] aside), so the
    /// twin's is compared with the live wave's.
    first: Option<Conflict>,
    /// With [`Self::first`]: a buffer conflict's pair as positions, the
    /// wave access's in the wave list and the next dispatch's in its own,
    /// which two accesses of the same ranges and origin (an atomic map
    /// apart) tell apart where the diagnostic does not.
    first_at: Option<(usize, usize)>,
    /// `VICTORY_METAL_NARROW_CS_BARRIER=1` ([`narrow_cs_barrier_enabled`]).
    narrow_barriers: bool,
    /// The last [`WaveDecision::Barrier`] fences buffers alone
    /// ([`Self::barrier_buffers_only`]).
    buffers_only: bool,
    /// A barrier of buffers alone came since the last of both scopes: the
    /// buffer accesses it cleared from the wave are ordered for raw
    /// accesses only, so the next dispatch that reaches a typed buffer view
    /// (a Metal texture) gets a barrier of both scopes first.
    narrowed: bool,
    /// `VICTORY_METAL_HAZARD_WAVE_FAST` ([`HazardFast`]): `accesses` kept as
    /// [`HotRows`] too, which its decisions scan while it has no index.
    /// `None` without the switch, a word in the default's wave.
    hot: Option<Box<HotRows>>,
    /// `VICTORY_METAL_HAZARD_WAVE_FAST=shadow`: a fast wave fed every
    /// decision and barrier of this one, its answers compared.
    fast_twin: Option<Box<HazardWave>>,
    /// `VICTORY_METAL_HAZARD_WAVE_V3` (W12-279): lazy single-dispatch wave
    /// state machine (`Empty` -> `Single` -> `HotRows` -> `Indexed`).
    /// `None` when the switch is off (zero behavior change by default).
    v3_state: Option<super::metal_hazard_wave_v3::WaveState>,
    /// `VICTORY_METAL_HAZARD_WAVE_V3=shadow`: a V3 twin fed every decision and
    /// barrier of this reference wave, its decisions and state compared.
    v3_twin: Option<Box<HazardWave>>,
    /// Encoder-local dispatch ordinal stored in `WaveState::Single(ord)`.
    v3_dispatch_ord: usize,
    /// Batched per-encoder V3 telemetry (flushed once on drop).
    v3_stats: super::metal_hazard_wave_v3::V3EncoderStats,
    /// The last decision's ray-resolve outcome (`[vm-rt-resolve-scope]`).
    pub(super) last_rt: Option<Result<(), RtRefusal>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaveDecision {
    First,
    Concurrent,
    ParticleBatchElided,
    /// `VICTORY_METAL_RT_RESOLVE_BATCH=1`: a barrier the wave would place
    /// before a ray-resolve dispatch left out ([`HazardWave::rt_resolve_batch`]).
    RtResolveBatchElided,
    Barrier,
}

impl HazardWave {
    /// Named textures of the active wave for E13 (`VICTORY_METAL_DEPS_CENSUS=1`, observation only).
    #[inline]
    pub(super) fn census_wave_textures(&self) -> impl Iterator<Item = (u64, bool)> + '_ {
        self.accesses.census_textures()
    }

    /// The wave of an encoder headed by `head`: it takes every pair behind
    /// its barriers when [`conflict_all_enabled`] and `head` is
    /// [`PARTICLE_HEAD`]. The decisions are the same either way.
    pub(super) fn for_head(head: &str) -> Self {
        Self::of_head(head, rt_batch_head(head, false))
    }

    /// The wave of a dry plan of the encoder headed by `head` (the shadow
    /// planner's): as [`Self::for_head`] with `VICTORY_METAL_RT_RESOLVE_BATCH`
    /// `shadow` taken as `1`, its left-out barriers counted as
    /// `rt_resolve_batch_shadow` (W12-104b P2-2).
    pub(super) fn dry_for_head(head: &str) -> Self {
        Self { dry: true, ..Self::of_head(head, rt_batch_head(head, true)) }
    }

    /// This wave counts no ray-resolve outcome (`[vm-rt-resolve-scope]`'s dry plan).
    pub(super) fn quiet(self) -> Self {
        Self { split_shadow: true, ..self }
    }

    fn of_head(head: &str, rt: bool) -> Self {
        Self::of_head_with(head, rt, LoopFast::get(), super::metal_fast_plan::enabled())
            .with_fast(HazardFast::get())
            .with_v3(super::metal_hazard_wave_v3::mode())
    }

    /// Applies `VICTORY_METAL_HAZARD_WAVE_V3=mode`:
    /// - `Off`: leaves the wave unchanged.
    /// - `On`: enables lazy `WaveState::Single` with deferred reusable
    ///   `HotRows::v2()` and lazy `WaveIndex` promotion at `>= 1024`.
    /// - `Shadow`: keeps the reference wave and runs a V3 twin in parallel,
    ///   comparing every decision and wave state (`mismatches` must be `0`).
    pub(super) fn with_v3(self, mode: super::metal_hazard_wave_v3::Mode) -> Self {
        use super::metal_hazard_wave_v3::{self as v3, Mode, V3EncoderStats, WaveState};
        match mode {
            Mode::Off => self,
            Mode::On => {
                let active = !self.lazy_twin;
                Self {
                    index: None,
                    hot: None,
                    lazy_at: Some(v3::PROMOTE_INDEX_AT),
                    v3_state: Some(WaveState::Empty),
                    v3_stats: V3EncoderStats { active, ..V3EncoderStats::default() },
                    ..self
                }
            }
            Mode::Shadow => {
                let twin = Self {
                    particle_batch_enabled: self.particle_batch_enabled,
                    rt_batch: self.rt_batch,
                    dry: self.dry,
                    narrow_barriers: self.narrow_barriers,
                    index: None,
                    hot: None,
                    lazy_at: Some(v3::PROMOTE_INDEX_AT),
                    split_shadow: true,
                    lazy_twin: true,
                    v3_state: Some(WaveState::Empty),
                    ..Self::default()
                };
                Self { v3_twin: Some(Box::new(twin)), ..self }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn v3_fuzz_pair(batch: bool, rt: bool, narrow: bool) -> (Self, Self) {
        let base = |v3_on: bool| {
            let w = Self {
                particle_batch_enabled: batch,
                rt_batch: rt,
                narrow_barriers: narrow,
                split_shadow: true,
                lazy_twin: true,
                ..Self::default()
            };
            if v3_on { w.with_v3(super::metal_hazard_wave_v3::Mode::On) } else { w }
        };
        (base(false), base(true))
    }

    #[cfg(test)]
    pub(super) fn v3_state(&self) -> Option<super::metal_hazard_wave_v3::WaveState> {
        self.v3_state
    }

    /// This wave under `VICTORY_METAL_HAZARD_WAVE_FAST=mode`: `1` scans
    /// [`HotRows`] (`2`: [`HotRows::v2`]); `shadow` (`shadow2`) keeps the
    /// default and plans a fast twin beside it ([`Self::fast_twin`]),
    /// indexed as this wave is.
    pub(super) fn with_fast(self, mode: HazardFast) -> Self {
        let hot = || Box::new(HotRows::new(mode.v2()));
        match mode {
            HazardFast::Off => self,
            HazardFast::On | HazardFast::V2 => Self { hot: Some(hot()), ..self },
            HazardFast::Shadow | HazardFast::ShadowV2 => {
                let twin = Self {
                    particle_batch_enabled: self.particle_batch_enabled,
                    rt_batch: self.rt_batch,
                    dry: self.dry,
                    narrow_barriers: self.narrow_barriers,
                    index: self.index.clone(),
                    lazy_at: self.lazy_at,
                    split_shadow: true,
                    lazy_twin: true,
                    hot: Some(hot()),
                    ..Self::default()
                };
                Self { fast_twin: Some(Box::new(twin)), ..self }
            }
        }
    }

    fn of_head_with(head: &str, rt: bool, loop_fast: LoopFast, fast_plan: bool) -> Self {
        let particle = head.eq_ignore_ascii_case(PARTICLE_HEAD);
        let lazy = loop_fast == LoopFast::On;
        let wave = Self {
            all: conflict_all_enabled() && particle,
            particle_batch_enabled: particle && particle_batch_enabled(),
            index: (!lazy && fast_plan).then(|| {
                super::metal_fast_plan::hit(super::metal_fast_plan::Hit::F1Wave);
                WaveIndex::default()
            }),
            rt_batch: rt && head.eq_ignore_ascii_case(RT_RESOLVE_BATCH_HEAD),
            lazy_at: lazy.then_some(fast_wave::LAZY_INDEX_AT),
            narrow_barriers: narrow_cs_barrier_enabled(),
            ..Self::default()
        };
        if loop_fast == LoopFast::Shadow { wave.with_lazy_twin() } else { wave }
    }

    /// This wave with a lazy twin ([`Self::twin`]): the same rules, no
    /// diagnostics of its own (no `all` pairs, no ray-resolve counters).
    fn with_lazy_twin(self) -> Self {
        let twin = Self {
            particle_batch_enabled: self.particle_batch_enabled,
            rt_batch: self.rt_batch,
            dry: self.dry,
            narrow_barriers: self.narrow_barriers,
            split_shadow: true,
            lazy_twin: true,
            lazy_at: Some(fast_wave::LAZY_INDEX_AT),
            ..Self::default()
        };
        Self { twin: Some(Box::new(twin)), ..self }
    }

    /// The same wave with `VICTORY_METAL_NARROW_CS_BARRIER` as `on`.
    #[cfg(test)]
    pub(super) fn narrowed(self, on: bool) -> Self {
        Self { narrow_barriers: on, ..self }
    }

    /// Whether the last [`WaveDecision::Barrier`] may fence buffers alone
    /// (`MTLBarrierScopeBuffers`): under `VICTORY_METAL_NARROW_CS_BARRIER=1`,
    /// for a barrier whose first conflict is two buffer accesses
    /// ([`Conflict::Buffer`]), which [`DispatchAccess::find_conflict_with`]
    /// finds only past every unknown, read-of-any-bytes and texture (R1)
    /// conflict of the wave and the next dispatch, where neither the wave
    /// nor the dispatch reaches a typed buffer view (a Metal texture,
    /// [`DispatchAccess::typed_buffer`]), and that ends no batch whose
    /// left-out conflicts it fences. The first dispatch with a typed buffer
    /// view past it gets a barrier of both scopes ([`Self::narrowed`]). Its wave's texture uses stay in
    /// the next wave ([`Self::decide_inner`]): no texture access is ordered
    /// across it, so a later texture conflict with them still gets a
    /// barrier of both scopes. False for every other barrier.
    pub(super) fn barrier_buffers_only(&self) -> bool {
        self.buffers_only
    }

    /// The same wave, its accesses indexed (F1): the same decisions.
    pub(super) fn indexed(self) -> Self {
        Self { index: Some(WaveIndex::default()), ..self }
    }

    /// The same wave, indexed lazily (`VICTORY_METAL_ENCODE_LOOP_FAST=1`).
    #[cfg(test)]
    pub(super) fn lazy(self) -> Self {
        self.lazy_from(fast_wave::LAZY_INDEX_AT)
    }

    /// [`Self::lazy`], indexed from `at` accesses on.
    #[cfg(test)]
    pub(super) fn lazy_from(self, at: usize) -> Self {
        Self { index: None, lazy_at: Some(at), ..self }
    }

    /// The same wave with a lazy twin (`VICTORY_METAL_ENCODE_LOOP_FAST=shadow`).
    #[cfg(test)]
    pub(super) fn shadowed(self) -> Self {
        self.with_lazy_twin()
    }

    /// Whether this wave's dispatches are collected with their ray-resolve
    /// slots and qualified ([`DispatchAccess::qualify_rt`]) before they are
    /// decided: only a [`RT_RESOLVE_BATCH_HEAD`] wave (W12-104b P2-1).
    pub(super) fn rt_resolve_batch_on(&self) -> bool {
        self.rt_batch
    }

    /// A barrier of the title (or a helper) ended the wave, and the shadow
    /// wave of the split.
    pub(super) fn clear(&mut self) {
        self.reset();
        if let Some(shadow) = &mut self.shadow {
            shadow.reset();
        }
        if let Some(twin) = &mut self.twin {
            twin.reset();
        }
        if let Some(twin) = &mut self.fast_twin {
            twin.reset();
        }
        if let Some(twin) = &mut self.v3_twin {
            twin.reset();
        }
    }

    /// A barrier ended this wave.
    fn reset(&mut self) {
        self.pending = false;
        self.accesses.accesses.clear();
        self.accesses.dedup.clear();
        self.accesses.texture_read = false;
        self.accesses.texture_write = false;
        self.accesses.textures.clear();
        self.accesses.typed_buffer = false;
        self.accesses.unknown = false;
        self.accesses.any_read = false;
        self.accesses.why = 0;
        self.accesses.counter = false;
        let clear_hot = match self.v3_state {
            None | Some(super::metal_hazard_wave_v3::WaveState::HotRows) => true,
            Some(_) => false,
        };
        if clear_hot
            && let Some(hot) = &mut self.hot
        {
            hot.clear();
            if self.v3_state.is_some() {
                hot.done();
            }
        }
        if let Some(state) = &mut self.v3_state {
            *state = super::metal_hazard_wave_v3::WaveState::Empty;
        }
        self.owners.clear();
        self.all_accesses.clear();
        self.batch_identity = None;
        self.before_batch = None;
        if self.lazy_at.is_some() {
            if let Some(index) = self.index.take() {
                self.spare = Some(index);
            }
        } else if let Some(index) = &mut self.index {
            index.clear();
        }
        self.before_index = None;
        self.rt_identity = None;
        self.rt_before = None;
        self.rt_elided = false;
        self.rt_unbacked = false;
        self.narrowed = false;
    }

    /// A particle batch whose dispatches have yet to be fenced, or a wave
    /// a ray-resolve write-after-write was left out of: the encoder ends
    /// with a barrier.
    pub(super) fn batch_pending(&self) -> bool {
        self.batch_identity.is_some() || self.rt_elided
    }

    /// Fences RAW, WAR and WAW against every dispatch since the last
    /// barrier: [`WaveDecision::Barrier`] means a barrier goes before
    /// `next`, which then starts a new wave.
    #[cfg(test)]
    pub(super) fn record(&mut self, next: &DispatchAccess) -> WaveDecision {
        self.decide(next, None).0
    }

    /// [`Self::record`], with the conflict behind a barrier when
    /// `diagnose` holds the next dispatch's shader ([`conflicts_logged`]);
    /// the decision is the same either way.
    #[cfg(test)]
    pub(super) fn decide(&mut self, next: &DispatchAccess, diagnose: Option<ShaderTag>) -> (WaveDecision, Option<Conflict>) {
        self.decide_inner(next, None, None, diagnose)
    }

    /// [`Self::decide_record`] of a title dispatch's first native record.
    pub(super) fn decide_shader(&mut self, next: &DispatchAccess, hash: &str, indirect: bool, diagnose: Option<ShaderTag>) -> (WaveDecision, Option<Conflict>) {
        self.decide_record(next, hash, indirect, false, diagnose)
    }

    /// One native record of a title dispatch of shader `hash`: `indirect`,
    /// the title dispatch kind; `repeat`, a later record of the same title
    /// dispatch as the one before.
    pub(super) fn decide_record(
        &mut self, next: &DispatchAccess, hash: &str, indirect: bool, repeat: bool, diagnose: Option<ShaderTag>,
    ) -> (WaveDecision, Option<Conflict>) {
        let batch = self.particle_batch_enabled.then(|| particle_batch_shader(hash)).flatten().map(|digest| (digest, indirect));
        let rt = self.rt_of(next, hash, indirect, repeat);
        // `VICTORY_METAL_4E7B_SPLIT_READS=shadow`: the split's wave plans the
        // split's collect beside.
        let shadow = next.shadow.as_deref().map(|split| {
            split::COUNTERS.planned(split);
            self.decide_split(split, batch, hash, indirect, repeat) == WaveDecision::Barrier
        });
        if shadow.is_none() && SplitReads::get() == SplitReads::On {
            split::COUNTERS.planned(next);
        }
        let decided = self.decide_inner(next, batch, rt, diagnose);
        if let Some(mut twin) = self.twin.take() {
            let lazy = twin.decide_inner(next, batch, rt, diagnose);
            fast_wave::note_shadow(lazy == decided && twin.same_state(self));
            self.twin = Some(twin);
        }
        if let Some(mut twin) = self.fast_twin.take() {
            let fast = twin.decide_inner(next, batch, rt, diagnose);
            hazard_fast::note_shadow(fast == decided && twin.same_state(self) && twin.hot_in_step());
            self.fast_twin = Some(twin);
        }
        if let Some(mut twin) = self.v3_twin.take() {
            let v3 = twin.decide_inner(next, batch, rt, diagnose);
            super::metal_hazard_wave_v3::note_shadow(v3 == decided && twin.same_state(self));
            self.v3_twin = Some(twin);
        }
        if let Some(split_barrier) = shadow {
            split::COUNTERS.shadow_barriers(decided.0 == WaveDecision::Barrier, split_barrier);
        }
        decided
    }

    /// A ray-resolve dispatch's batch (W12-104b P1-2): the shader and kind
    /// of the first record of a backed indirect ray-resolve dispatch of a
    /// [`Self::rt_batch`] wave; why not, for any other ray-resolve dispatch.
    fn rt_of(&self, next: &DispatchAccess, hash: &str, indirect: bool, repeat: bool) -> Option<Result<RtId, RtRefusal>> {
        if !self.rt_batch || !next.rt_resolve {
            None
        } else if !indirect || repeat {
            Some(Err(RtRefusal::NotBin))
        } else if next.rt_round == super::metal_rt_resolve_scope::ROUND_UNKNOWN {
            Some(Err(RtRefusal::Round))
        } else {
            Some(next.rt_backed.then(|| shader_digest(hash)).flatten().map(|digest| (digest, indirect, next.rt_round)).ok_or(RtRefusal::Unqualified))
        }
    }

    /// The split's wave ([`Self::shadow`]) decides `split`, the split's
    /// collect of the record [`Self::decide_record`] takes: with this wave's
    /// particle and ray-resolve batches, as `SPLIT_READS=1` would plan it
    /// (W12.3 Astra P2), its ray-resolve outcomes left out of the
    /// `[vm-rt-resolve-batch]` counters.
    fn decide_split(&mut self, split: &DispatchAccess, batch: Option<(u64, bool)>, hash: &str, indirect: bool, repeat: bool) -> WaveDecision {
        let (particle_batch_enabled, rt_batch, dry, narrow_barriers) = (self.particle_batch_enabled, self.rt_batch, self.dry, self.narrow_barriers);
        let wave = self.shadow.get_or_insert_with(|| {
            Box::new(Self { particle_batch_enabled, rt_batch, dry, narrow_barriers, split_shadow: true, ..Self::default() })
        });
        let rt = wave.rt_of(split, hash, indirect, repeat);
        wave.decide_inner(split, batch, rt, None).0
    }

    /// `rt`: `None` for a dispatch that is not a ray-resolve one of a
    /// [`Self::rt_batch`] wave; else its batch identity, or why it has none.
    fn decide_inner(
        &mut self, next: &DispatchAccess, batch: Option<(u64, bool)>, rt: Option<Result<RtId, RtRefusal>>, diagnose: Option<ShaderTag>,
    ) -> (WaveDecision, Option<Conflict>) {
        let ends_batch = self.batch_identity.is_some() && self.batch_identity != batch;
        let rt_id = rt.and_then(Result::ok);
        // W12-104b P1-4: a batch a write-after-write was left out of ends
        // with a barrier before any dispatch of another identity.
        let ends_rt_batch = self.rt_elided && self.rt_identity != rt_id;
        // A typed buffer view (a Metal texture) past a barrier of buffers
        // alone, or an access that may be one: the stores that barrier
        // fenced meet it only through a barrier of texture scope too. It
        // comes before every batch elision, which would leave that barrier
        // out.
        let ends_narrow = self.narrowed && next.may_reach_typed();
        let mut rt_outcome = None;
        let decision = if !self.pending {
            self.first = None;
            self.first_at = None;
            (WaveDecision::First, None)
        } else {
            let found = match self.v3_state {
                Some(super::metal_hazard_wave_v3::WaveState::Single(_)) => self.accesses.find_conflict_direct(next),
                Some(super::metal_hazard_wave_v3::WaveState::HotRows) => {
                    self.accesses.find_conflict_hot(next, self.hot.as_mut().expect("HotRows materialized"))
                }
                Some(super::metal_hazard_wave_v3::WaveState::Indexed) => {
                    self.accesses.find_conflict_with(next, self.index.as_ref())
                }
                Some(super::metal_hazard_wave_v3::WaveState::Empty) => unreachable!("pending wave cannot be Empty"),
                None => match (&self.index, &mut self.hot) {
                    (None, Some(hot)) => self.accesses.find_conflict_hot(next, hot),
                    (index, _) => self.accesses.find_conflict_with(next, index.as_ref()),
                },
            };
            if self.lazy_twin || self.twin.is_some() || self.fast_twin.is_some() || self.v3_twin.is_some() {
                self.first = found.map(Found::conflict);
                self.first_at = match found {
                    Some(Found::Buffer(wave, n)) => {
                        let at = |list: &[Access], access| list.iter().position(|a| std::ptr::eq(a, access));
                        at(&self.accesses.accesses, wave).zip(at(&next.accesses, n))
                    }
                    _ => None,
                };
            }
            let buffer = matches!(&found, Some(Found::Buffer(..)));
            if let Some(rt) = rt {
                rt_outcome = match rt_gate(found.is_some().then_some(buffer), ends_narrow) {
                    RtGate::Free => None,
                    RtGate::Refused(why) => Some(Err(why)),
                    RtGate::Decide => Some(rt.and_then(|id| self.rt_resolve_batch(next, id))),
                };
            }
            if buffer && !ends_narrow && self.can_elide_batch(next, batch) {
                self.check_any_read(next);
                (WaveDecision::ParticleBatchElided, None)
            } else if rt_outcome == Some(Ok(())) {
                self.check_any_read(next);
                self.rt_elided = true;
                (WaveDecision::RtResolveBatchElided, None)
            } else if ends_batch || ends_rt_batch || ends_narrow || found.is_some() {
                if !self.lazy_twin && matches!(found, Some(Found::Reason(Conflict::AnyRead))) {
                    split::COUNTERS.any_read_barrier();
                }
                let conflict = found.and_then(|found| diagnose.map(|shader| self.describe(found, shader)));
                if self.all && let Some(shader) = diagnose {
                    self.found_all = self.all_pairs(next, shader);
                }
                // A typed buffer view is a Metal texture: a wave or a
                // dispatch with one gets a barrier of both scopes, so no
                // typed access is ordered, or left out of the wave, by a
                // barrier of buffers alone.
                let typed = self.accesses.may_reach_typed() || next.may_reach_typed();
                let narrow = self.narrow_barriers && buffer && !typed && !ends_batch && !ends_rt_batch;
                // A buffer barrier orders no texture access: the wave's
                // texture uses still meet every later dispatch's.
                let textures = narrow.then(|| (self.accesses.texture_read, self.accesses.texture_write, std::mem::take(&mut self.accesses.textures)));
                if matches!(self.v3_state, Some(super::metal_hazard_wave_v3::WaveState::Single(_))) {
                    self.v3_stats.single_wave_barriers += 1;
                }
                self.reset();
                if let Some((read, write, textures)) = textures {
                    (self.accesses.texture_read, self.accesses.texture_write, self.accesses.textures) = (read, write, textures);
                }
                self.buffers_only = narrow;
                self.narrowed = narrow;
                (WaveDecision::Barrier, conflict)
            } else {
                self.check_any_read(next);
                (WaveDecision::Concurrent, None)
            }
        };
        self.last_rt = rt_outcome;
        if let Some(outcome) = rt_outcome.filter(|_| !self.split_shadow) {
            note_rt_batch(outcome.map(|()| self.dry));
        }
        if self.batch_identity != batch {
            self.before_batch = (batch.is_some() && self.pending).then(|| self.accesses.clone());
            self.before_index = self.before_batch.as_ref().and_then(|_| self.index.clone());
            self.batch_identity = batch;
        }
        if self.rt_identity != rt_id {
            self.rt_before = (rt_id.is_some() && self.pending).then(|| self.accesses.clone());
            self.rt_identity = rt_id;
        }
        self.rt_unbacked |= self.rt_batch && !next.rt_backed;
        self.pending = true;
        match diagnose {
            Some(shader) => self.owners.push((self.accesses.accesses.len(), shader)),
            // Accesses no owner names stay unnamed: owners recorded later
            // start past them.
            None if !self.owners.is_empty() => self.owners.clear(),
            None => {}
        }
        if self.all {
            for access in &next.accesses {
                let entry = (*access, diagnose);
                if !self.all_accesses.contains(&entry) {
                    self.all_accesses.push(entry);
                }
            }
        }
        if let Some(state) = self.v3_state {
            use super::metal_hazard_wave_v3::{WaveState, should_promote_index};
            match state {
                WaveState::Empty => {
                    self.accesses.copy_single_from(next);
                    let ord = self.v3_dispatch_ord;
                    self.v3_dispatch_ord += 1;
                    self.v3_state = Some(WaveState::Single(ord));
                }
                WaveState::Single(_) => {
                    self.v3_stats.single_wave_concurrent += 1;
                    self.v3_stats.hotrows_materialized += 1;
                    self.v3_dispatch_ord += 1;
                    let hot = self.hot.get_or_insert_with(|| Box::new(HotRows::v2()));
                    hot.seed_from(&self.accesses.accesses);
                    hot.join(&mut self.accesses, next);
                    hot.done();
                    if should_promote_index(self.accesses.accesses.len()) {
                        self.index = Some(fast_wave::index_of(
                            self.spare.take().unwrap_or_default(),
                            &self.accesses.accesses,
                        ));
                        hot.clear();
                        self.v3_state = Some(WaveState::Indexed);
                    } else {
                        self.v3_state = Some(WaveState::HotRows);
                    }
                }
                WaveState::HotRows => {
                    self.v3_dispatch_ord += 1;
                    let hot = self.hot.as_mut().expect("HotRows materialized");
                    hot.join(&mut self.accesses, next);
                    hot.done();
                    if should_promote_index(self.accesses.accesses.len()) {
                        self.index = Some(fast_wave::index_of(
                            self.spare.take().unwrap_or_default(),
                            &self.accesses.accesses,
                        ));
                        hot.clear();
                        self.v3_state = Some(WaveState::Indexed);
                    }
                }
                WaveState::Indexed => {
                    self.v3_dispatch_ord += 1;
                    let index = self.index.as_mut().expect("WaveIndex present");
                    self.accesses.join_indexed(next, index);
                }
            }
            return decision;
        }
        match &mut self.index {
            // An indexed wave decides and joins through the index; its rows
            // stay empty until the barrier that drops the index.
            Some(index) => self.accesses.join_indexed(next, index),
            None => {
                // A fast wave's scan outruns the index longer.
                let index_at = match &mut self.hot {
                    Some(hot) => {
                        hot.join(&mut self.accesses, next);
                        self.lazy_at.map(|at| at.max(hazard_fast::INDEX_AT))
                    }
                    None => {
                        self.accesses.join(next);
                        self.lazy_at
                    }
                };
                if index_at.is_some_and(|at| self.accesses.accesses.len() >= at) {
                    self.index = Some(fast_wave::index_of(self.spare.take().unwrap_or_default(), &self.accesses.accesses));
                    if let Some(hot) = &mut self.hot {
                        hot.clear();
                    }
                }
            }
        }
        if let Some(hot) = &mut self.hot {
            hot.done();
        }
        decision
    }

    /// Whether this wave (a [`Self::twin`]) is in `live`'s state: the
    /// first conflict of the last decision, the scope of the last barrier
    /// and the narrow debt, the wave list (every field of every access,
    /// the flags and each named texture), and the particle and ray-resolve
    /// batches with the waves they began on.
    pub(super) fn same_state(&self, live: &Self) -> bool {
        let list = |a: Option<&DispatchAccess>, b: Option<&DispatchAccess>| match (a, b) {
            (Some(a), Some(b)) => a.same_list(b),
            (a, b) => a.is_none() && b.is_none(),
        };
        (self.first, self.first_at) == (live.first, live.first_at)
            && (self.pending, self.buffers_only, self.narrowed) == (live.pending, live.buffers_only, live.narrowed)
            && (self.batch_identity, self.rt_identity, self.rt_elided, self.rt_unbacked)
                == (live.batch_identity, live.rt_identity, live.rt_elided, live.rt_unbacked)
            && self.accesses.same_list(&live.accesses)
            && list(self.before_batch.as_ref(), live.before_batch.as_ref())
            && list(self.rt_before.as_ref(), live.rt_before.as_ref())
    }

    /// A fast wave's [`Self::hot`]: the rows of its list while it has no
    /// index, none once it has one.
    fn hot_in_step(&self) -> bool {
        self.hot.as_ref().is_some_and(|hot| match self.index {
            None => hot.same(&self.accesses.accesses),
            Some(_) => hot.is_empty(),
        })
    }

    /// Re-checks a join that involves reads of any bytes by the split's own
    /// statement of the rule ([`split::any_read_hazard`]), counting a
    /// refusal as a violation. Nothing to do without them.
    fn check_any_read(&self, next: &DispatchAccess) {
        if !self.lazy_twin && (self.accesses.any_read || next.any_read) && split::any_read_hazard(&self.accesses, next) {
            split::COUNTERS.violation();
        }
    }

    /// The title dispatches disjoint emitter pool slices and uses atomic
    /// appends/counters. Suppress conservative buffer overlap within that
    /// contract only; unknown/texture hazards are handled by the caller.
    /// Indirect argument reads and earlier non-batch work still need fences.
    fn can_elide_batch(&self, next: &DispatchAccess, batch: Option<(u64, bool)>) -> bool {
        if batch.is_none() || self.batch_identity != batch
            || self.before_batch.as_ref().is_some_and(|before| before.find_conflict_with(next, self.before_index.as_ref()).is_some())
        {
            return false;
        }
        if let Some(index) = &self.index {
            return !index.wave_indirect_conflict(&self.accesses.accesses, &next.accesses)
                && !index.next_indirect_conflict(&self.accesses.accesses, &next.accesses);
        }
        let indirect_conflict = |a: &DispatchAccess, b: &DispatchAccess| {
            a.accesses.iter().filter(|access| access.indirect)
                .any(|access| b.accesses.iter().any(|other| access.overlaps(other) && !access.commutes(other)))
        };
        !indirect_conflict(&self.accesses, next) && !indirect_conflict(next, &self.accesses)
    }

    /// The ray-resolve batch rule (`VICTORY_METAL_RT_RESOLVE_BATCH`, W12-104,
    /// W12-104b; `formal/rt-resolve-batch-elision`): `next`, the first record
    /// of an indirect ray-resolve dispatch of the [`RT_RESOLVE_BATCH_HEAD`]
    /// encoder with a buffer conflict against the wave, may go without a
    /// barrier only when it is backed (`rt`, [`DispatchAccess::qualify_rt`]),
    /// every dispatch of the wave is backed too (pre-batch writers included),
    /// the wave's batch is its shader and dispatch kind (every dispatch since
    /// the batch began qualified too), the wave as it was before the batch
    /// has no conflict with it at all, and every pair of its accesses and
    /// the wave's that overlaps and does not commute is a plain store
    /// ([`Access::store_only`]) against a plain store of the very same Metal
    /// and title bytes: no RAW, no WAR (a load and a store through one
    /// binding, or a returning atomic, is never a plain store), no atomic
    /// against a load or a store, no partial overlap. The texture rule and
    /// unknown accesses come first in [`DispatchAccess::find_conflict`] and
    /// keep their barrier. What the barrier ordered is then two stores of
    /// one shader into one view by two indirect bin dispatches, which the
    /// title's resolve contract keeps to disjoint elements (its bins split
    /// the pixels): the order of such stores does not change the memory (P2
    /// of the suite).
    fn rt_resolve_batch(&self, next: &DispatchAccess, rt: RtId) -> Result<(), RtRefusal> {
        if self.rt_unbacked {
            return Err(RtRefusal::Unbacked);
        }
        if self.rt_identity != Some(rt) {
            return Err(if self.rt_identity.is_some_and(|id| (id.0, id.1) == (rt.0, rt.1)) { RtRefusal::Round } else { RtRefusal::Identity });
        }
        if self.rt_before.as_ref().is_some_and(|before| before.find_conflict_with(next, None).is_some()) {
            return Err(RtRefusal::Before);
        }
        let same_bytes_waw = |e: &Access, n: &Access| {
            e.kind == Kind::Write && n.kind == Kind::Write && e.store_only && n.store_only && e.gpu == n.gpu && e.title == n.title
        };
        let pair = next.accesses.iter()
            .any(|n| self.accesses.accesses.iter().any(|e| n.overlaps(e) && !n.commutes(e) && !same_bytes_waw(e, n)));
        if pair { Err(RtRefusal::Pair) } else { Ok(()) }
    }

    /// `found` described, a buffer conflict with both dispatches' shaders.
    fn describe(&self, found: Found<'_>, next_shader: ShaderTag) -> Conflict {
        let at = match found {
            Found::Buffer(wave, _) => self.accesses.accesses.iter().position(|access| std::ptr::eq(access, wave)),
            Found::Reason(_) => None,
        };
        let mut conflict = found.conflict();
        if let Conflict::Buffer { wave_shader, next_shader: next, .. } = &mut conflict {
            *wave_shader = at.and_then(|at| self.owner(at));
            *next = Some(next_shader);
        }
        conflict
    }

    /// The shader of the wave dispatch that recorded access `at`.
    fn owner(&self, at: usize) -> Option<ShaderTag> {
        self.owners.iter().rev().find(|(start, _)| *start <= at).map(|(_, tag)| *tag)
    }

    /// Every reason `next` must wait for the wave, where
    /// [`DispatchAccess::find_conflict`] stops at the first: the unknown and
    /// texture reasons and each overlapping buffer pair that does not commute,
    /// one per wave shader that took the bytes ([`Self::all_accesses`]).
    fn all_pairs(&self, next: &DispatchAccess, next_shader: ShaderTag) -> Vec<AllPair> {
        let wave = &self.accesses;
        let reason = |kind| AllPair { wave_shader: None, next_shader, kind, bytes: 0, next_title: 0 };
        let mut pairs = Vec::new();
        for (on, kind) in [
            (wave.unknown, AllKind::UnknownWave),
            (next.unknown, AllKind::UnknownNext),
            (wave.any_read_conflict(next), AllKind::AnyRead),
            (wave.texture_conflict(next), AllKind::Texture),
        ] {
            if on {
                pairs.push(reason(kind));
            }
        }
        for n in &next.accesses {
            for (e, wave_shader) in &self.all_accesses {
                if n.overlaps(e) && !n.commutes(e) {
                    pairs.push(AllPair {
                        wave_shader: *wave_shader,
                        next_shader,
                        kind: AllKind::Buffer { wave: e.origin, next: n.origin, pair: Pair::of(e, n) },
                        bytes: n.title.end - n.title.start,
                        next_title: n.title.start,
                    });
                }
            }
        }
        pairs
    }

    /// Adds the pairs behind the barrier [`Self::decide`] just placed to the
    /// census of recording frame `frame` (`[vm-ccs-conflict-all]`, logged as
    /// each frame closes); `repeat` as for [`note_conflict`]. Nothing to do
    /// unless the wave takes every pair.
    pub(super) fn note_all(&mut self, repeat: bool, frame: u64) {
        if self.found_all.is_empty() {
            return;
        }
        let found = std::mem::take(&mut self.found_all);
        let mut census = CONFLICT_ALL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(line) = census.add(frame, &found, repeat) {
            tracing::info!("[vm-ccs-conflict-all] {line}");
        }
    }
}

/// Logs the open frame of `[vm-ccs-conflict-all]` at shutdown: a frame
/// closes only when a later one adds a barrier, so the last frame would be
/// lost. No-op unless [`conflict_all_enabled`].
pub(super) fn flush_conflict_all() {
    if !conflict_all_enabled() {
        return;
    }
    if let Some(line) = take_conflict_all() {
        tracing::info!("[vm-ccs-conflict-all] {line}");
    }
}

/// The open frame's `[vm-ccs-conflict-all]` line, closing it.
fn take_conflict_all() -> Option<String> {
    CONFLICT_ALL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take_line()
}

#[cfg(windows)]
mod bindings {
    use super::{
        Backing, DispatchAccess, Entries, GpuRange, Kind, Origin, ResolveWrites, Scope, SlotList, SplitReads, TextureShape, TitleRange, Unknown,
        ViewClass, ViewFacts, backend_root, ccs_extended_enabled, extended_reason, no_heap_slots_reason, precise_hazards_enabled,
        reads_listed, root_kind, root_kinds_enabled, slot_list, texture_extent, title_range, view_class, window_root,
        split, const_window, heap_resolve, heap_resolve_v2, shader_digest,
    };
    use super::const_window::ConstWindowRule;
    use super::heap_resolve::HeapResolve;
    use super::heap_resolve_v2::HeapResolveV2;
    use crate::backend::metal::{ComputeGrid, MetalBackend, MetalCmd, RootSlot, root_layout};
    use crate::backend::metal_heap;
    use crate::backend::metal_render::MetalIndirectArgs;
    use crate::backend::metal_views::buffer_request;
    use crate::descriptor::View;
    use victory_metal::Buffer;

    /// The [`ViewFacts`] of `view`. Runs under the views lock
    /// ([`crate::descriptor::read_view_at`]), the only place the resources
    /// a view names may be read by a thread that does not own them.
    pub(in crate::backend) fn view_facts(view: &View) -> ViewFacts {
        let class = view_class(view, |resource| crate::resource::is_buffer(resource as crate::object::This));
        let title = match class {
            ViewClass::Sampler | ViewClass::Texture => TitleRange::Unknown,
            ViewClass::NoResource | ViewClass::Buffer => {
                let clamp = crate::descriptor::raw_view::clamp_enabled();
                title_range(buffer_request(view, metal_heap::view_buffer(view), clamp).0)
            }
        };
        let counter = match view {
            View::Unordered(_, counter, desc) if *counter != 0 => Some(desc.as_ref().and_then(|words| {
                if words[1] != 1 { return None; }
                let offset = u64::from(words[6]) | u64::from(words[7]) << 32;
                let (data, width) = crate::resource::buffer_bytes(*counter as crate::object::This)?;
                (offset.checked_add(4)? <= width).then(|| (data as u64).checked_add(offset)).flatten()
            })),
            _ => None,
        };
        // Named only under the switch: the resource is read here, under the
        // views lock, as `is_buffer` reads it.
        let texture = match class {
            ViewClass::Texture | ViewClass::NoResource if precise_hazards_enabled() => Some(texture_extent(view, |resource| {
                let (memory, desc) = crate::resource::texture_memory(resource as crate::object::This)?;
                Some(TextureShape {
                    memory: memory as u64,
                    dimension: desc.dimension,
                    mips: desc.mip_levels,
                    layers: desc.depth_or_array_size,
                    samples: desc.sample_count,
                })
            })),
            _ => None,
        };
        let is_uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        ViewFacts { class, title, counter, texture, is_uav }
    }

    impl DispatchAccess {
        fn buffer(&mut self, origin: Origin, buffer: &Buffer, offset: u64, bytes: u64, kind: Kind, why: Unknown) {
            let gpu = buffer.gpu_address.checked_add(offset)
                .filter(|_| buffer.gpu_address != 0 && offset.checked_add(bytes).is_some_and(|end| end <= buffer.len));
            let title = buffer.guest_window.and_then(|(va, len, start)| {
                let relative = offset.checked_sub(start).filter(|&relative| relative.checked_add(bytes).is_some_and(|end| end <= len))?;
                va.checked_add(relative)
            });
            match gpu.zip(title) {
                Some((gpu, title)) => self.push_from(origin, (gpu, bytes), (title, bytes), kind),
                None => self.mark(why),
            }
        }

        /// The argument and count bytes an indirect dispatch reads.
        fn indirect(&mut self, args: &MetalIndirectArgs) {
            use crate::backend::metal_rt_resolve_scope::{id_round, round_key};
            self.rt_round = round_key(id_round(), args.round);
            if let Some(last) = args.max_count.checked_sub(1) {
                let bytes = u64::from(last) * u64::from(args.stride) + 12;
                self.buffer(Origin::Indirect, &args.buffer, args.offset, bytes, Kind::Read, Unknown::IndirectBounds);
            }
            if let Some((buffer, offset)) = &args.count {
                self.buffer(Origin::Indirect, buffer, *offset, 4, Kind::Read, Unknown::IndirectBounds);
            }
        }
    }

    /// What backs the title bytes `title` ([`DispatchAccess::prove_backing`]):
    /// the section bytes of a section view, private title memory, or not
    /// proven (a guest snapshot, an opportunistic `Direct` range, host or
    /// remappable memory).
    fn title_backing(title: GpuRange) -> Backing {
        use victory_metal::chunks::TitleRange;
        let len = title.end - title.start;
        match crate::backend::title_memory::title_memory_resolve(title.start, len) {
            TitleRange::Alias { address, .. } => GpuRange::new(address, len).map_or(Backing::Unproven, Backing::Section),
            TitleRange::Direct { .. } if crate::backend::title_memory::title_memory_private(title.start, len) => Backing::Private,
            _ => Backing::Unproven,
        }
    }

    /// The argument and count bytes of `args`, by Metal and title address;
    /// `backed`: by their backing too ([`DispatchAccess::prove_backing`]).
    pub(in crate::backend) fn indirect_reads(args: &MetalIndirectArgs, backed: bool) -> DispatchAccess {
        let mut access = DispatchAccess::default();
        access.indirect(args);
        if backed {
            access.prove_backing(title_backing);
        }
        access
    }

    /// The accesses of `cmd`. Its texture writes: the pipeline's image
    /// stores (true when its code does not decode), or the summary's; under
    /// `VICTORY_METAL_CCS_PRECISE_HAZARDS` each texture slot's own, and any
    /// texture only for an image access no slot names (or pipeline image
    /// stores the summary did not see). With no summary (or a store the
    /// planner cannot list) it is unknown.
    /// `windows`: what this submission bound to the constant windows
    /// (`metal_const_window::patch`), checked against the live slots.
    /// `backed`: each buffer access named by its backing too, unproven
    /// backing unknown ([`DispatchAccess::prove_backing`]).
    ///
    /// `VICTORY_METAL_4E7B_SPLIT_READS` ([`SplitReads`]): on, the split's
    /// collect; `shadow`, the collect without it, the split's kept beside
    /// ([`DispatchAccess::shadow`]).
    pub(in crate::backend) fn collect(backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, backed: bool) -> DispatchAccess {
        collect_as(backend, cmd, windows, backed, false)
    }

    /// [`collect`]; `rt_resolve`: list the dispatch through its
    /// `MetalCmd::resolve_slots` ([`collect_in`]).
    fn collect_as(backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, backed: bool, rt_resolve: bool) -> DispatchAccess {
        let v2 = HeapResolveV2::get() == HeapResolveV2::On;
        collect_rules(backend, cmd, windows, backed, rt_resolve, HeapResolve::get() == HeapResolve::On, v2, false)
    }

    /// `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` `shadow`: [`collect_planned`] as
    /// `1` collects it, for the dry plan of an encoder (module
    /// `heap_resolve_v2`). The plan's backing is the live one's: the rule
    /// changes no other dispatch.
    pub(in crate::backend) fn collect_planned_heap_resolve_v2(
        backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, backed: bool, rt: bool,
    ) -> DispatchAccess {
        let resolve = rt && cmd.shader.is_ray_resolve();
        let heap_resolve = HeapResolve::get() == HeapResolve::On;
        let mut access = collect_rules(backend, cmd, windows, backed, resolve, heap_resolve, true, true);
        if rt {
            access.qualify_rt(resolve, |gpu, title| backend.sole_gpu_name(gpu, title));
        }
        access
    }

    /// Whether naming `access`'s buffer bytes by their backing
    /// ([`DispatchAccess::prove_backing`], what W12-180's
    /// `VICTORY_METAL_CCS_HEAP_RESOLVE=1` does in every hazard-ordered
    /// encoder) would make the known dispatch unknown: some access has an
    /// unproven backing.
    pub(in crate::backend) fn backing_unproven(access: &DispatchAccess) -> bool {
        !access.unknown && access.accesses.iter().any(|a| a.backing.is_none() && title_backing(a.title) == Backing::Unproven)
    }

    /// `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`'s collect of an admitted
    /// dispatch (V1): listed as the split lists it, its unnamed accesses
    /// reads of any bytes (V2, V3), its stores sole GPU names unless the
    /// plan is `backed` (V4). Counted in `[vm-ccs-heap-resolve-v2]`.
    fn collect_heap_resolve_v2(
        backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, backed: bool, rt_resolve: bool,
        summary: Option<&crate::backend::metal_ccs_summary::AccessSummary>,
    ) -> DispatchAccess {
        let (mut access, _, _) = collect_in(backend, cmd, windows, Scope::All, true, false, rt_resolve, true);
        if backed {
            access.prove_backing(title_backing);
        }
        let known = !access.unknown;
        let unique = |gpu, title| backend.sole_gpu_name(gpu, title);
        let outcome = if heap_resolve_v2::guard_aliases(&mut access, backed, unique) {
            heap_resolve_v2::Outcome::Rescued {
                ro_buf: heap_resolve_v2::unnamed_buffer_reads(summary),
                holds: !heap_resolve_v2::shadow() || heap_resolve_v2::holds(summary, &access, backed, unique),
            }
        } else {
            heap_resolve_v2::Outcome::Unknown { alias: known }
        };
        heap_resolve_v2::COUNTERS.planned(outcome, shader_digest(&cmd.shader.hash));
        access
    }

    /// `VICTORY_METAL_CCS_HEAP_RESOLVE` `shadow`: [`collect_planned`] as `1`
    /// collects it, for the dry plan of an encoder (module `heap_resolve`).
    /// The plan is `backed` (H4), the rule takes the dispatches it admits,
    /// and neither `shadow` collect of the other rules runs again.
    pub(in crate::backend) fn collect_planned_heap_resolve(backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, rt: bool) -> DispatchAccess {
        let resolve = rt && cmd.shader.is_ray_resolve();
        let v2 = HeapResolveV2::get() == HeapResolveV2::On;
        let mut access = collect_rules(backend, cmd, windows, true, resolve, true, v2, true);
        if rt {
            access.qualify_rt(resolve, |gpu, title| backend.sole_gpu_name(gpu, title));
        }
        access
    }

    /// [`collect_as`] with `VICTORY_METAL_CCS_HEAP_RESOLVE` taken as `1`
    /// where `heap_resolve` is set, and `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`
    /// where `v2` is (it takes the dispatches it admits first). `dry`: the
    /// collect of a dry plan, which runs no `shadow` collect of the constant
    /// window rule and counts nothing for it.
    #[allow(clippy::too_many_arguments)]
    fn collect_rules(
        backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, backed: bool, rt_resolve: bool, heap_resolve: bool, v2: bool, dry: bool,
    ) -> DispatchAccess {
        let rule = ConstWindowRule::get();
        let summary = cmd.shader.access_summary.get().and_then(Option::as_ref).map(std::sync::Arc::as_ref);
        // W12-193 V1: a heap-unresolved program whose stores are all named.
        if v2 && cmd.heap_slots.is_none() {
            if heap_resolve_v2::admits(summary, cmd.shader.is_ray_resolve()) {
                return collect_heap_resolve_v2(backend, cmd, windows, backed, rt_resolve, summary);
            }
            heap_resolve_v2::COUNTERS.planned(heap_resolve_v2::Outcome::Refused, shader_digest(&cmd.shader.hash));
        }
        // H1, H2: a heap-unresolved program whose residue is heap image reads.
        let admitted = heap_resolve && cmd.heap_slots.is_none() && heap_resolve::admits(summary, cmd.shader.is_ray_resolve());
        let collect = |split: bool, cw: bool, counted: bool, live: bool| {
            let (mut access, _, mut rescue) = collect_in(backend, cmd, windows, Scope::All, split, cw, rt_resolve, false);
            if backed {
                access.prove_backing(title_backing);
            }
            if cw {
                // W12-165b P1: another mapping of its bytes meets it in the
                // wave (`backed`), or it is proven the sole name of them.
                let refusable = access.const_window_rescued && !access.unknown;
                rescue.aliases_named = const_window::require_named_aliases(&mut access, backed, |gpu, title| backend.sole_gpu_name(gpu, title));
                rescue.alias_refused = refusable && access.unknown;
                if counted {
                    const_window::COUNTERS.planned(&access, &rescue, summary);
                }
            }
            // The heap rule's own collect: the live one (or the dry plan's),
            // without the split.
            if heap_resolve && live && !split && cmd.heap_slots.is_none() {
                heap_resolve::COUNTERS.planned(&access, &rescue, summary, admitted, backed, shader_digest(&cmd.shader.hash));
            }
            access
        };
        // The constant window rule's collect counts as before; a collect
        // the heap rule alone made is not one of its.
        let cw_counted = !dry && rule != ConstWindowRule::Off;
        // `shadow`: the rule's own collect (without the split), counted
        // beside the live one.
        let live_cw = rule == ConstWindowRule::On || admitted;
        if rule == ConstWindowRule::Shadow && !dry {
            let _ = collect(false, true, true, false);
        }
        match SplitReads::get() {
            SplitReads::Off => collect(false, live_cw, cw_counted, true),
            SplitReads::On => collect(true, live_cw, cw_counted, true),
            SplitReads::Shadow if dry => collect(false, live_cw, false, true),
            SplitReads::Shadow => {
                let mut access = collect(false, live_cw, cw_counted, true);
                access.shadow = Some(Box::new(collect(true, live_cw, cw_counted, false)));
                access
            }
        }
    }

    /// [`collect`] for the hazard planner of an encoder whose wave is `rt`
    /// ([`super::HazardWave::rt_resolve_batch_on`], [`super::rt_batch_head`]).
    /// Only such a wave (the `RT_RESOLVE_BATCH_HEAD` encoder, W12-104b P2-1)
    /// lists a ray-resolve dispatch through its `MetalCmd::resolve_slots`
    /// (its plain stores [`Access::store_only`]), and takes of every
    /// dispatch, ray-resolve or not, whether its stores are backed by
    /// `MetalBackend::sole_gpu_name` ([`DispatchAccess::qualify_rt`],
    /// W12-104b P1-3). Any other wave collects as [`collect`]. The forced
    /// hoist guard of the same encoder takes the same list (W12-104c): a
    /// later bin dispatch's translation can move past a ray-resolve dispatch
    /// (with [`collect`] it is unknown, its interval's later translations
    /// stay at their dispatches, each fenced from the wave); the guard
    /// compares by Metal and by title address and ignores the qualification.
    pub(in crate::backend) fn collect_planned(backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, backed: bool, rt: bool) -> DispatchAccess {
        if !rt {
            return collect(backend, cmd, windows, backed);
        }
        let resolve = cmd.shader.is_ray_resolve();
        let mut access = collect_as(backend, cmd, windows, backed, resolve);
        access.qualify_rt(resolve, |gpu, title| backend.sole_gpu_name(gpu, title));
        access
    }

    /// Whether all optional hazard rescue rules are `Off`, allowing E5
    /// lock-free pre-encode and single-lock batched fallback.
    #[inline]
    pub(in crate::backend) fn e5_fast_rules_clear() -> bool {
        SplitReads::get() == SplitReads::Off
            && ConstWindowRule::get() == ConstWindowRule::Off
            && HeapResolve::get() == HeapResolve::Off
            && HeapResolveV2::get() == HeapResolveV2::Off
    }

    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): whether the active hazard rule
    /// combination can run in lock-free V2 parallel pre-encode. Supports `Off`
    /// and `On` for ALL four rules (`SplitReads`, `ConstWindowRule`,
    /// `HeapResolve`, `HeapResolveV2`); only `Shadow` rule modes fall back to
    /// serial so shadow double-collects stay untouched.
    #[inline]
    pub(in crate::backend) fn e5_v2_rules_supported() -> bool {
        SplitReads::get() != SplitReads::Shadow
            && ConstWindowRule::get() != ConstWindowRule::Shadow
            && HeapResolve::get() != HeapResolve::Shadow
            && HeapResolveV2::get() != HeapResolveV2::Shadow
    }

    /// Pure lock-free pre-collect for E5 parallel compute workers
    /// (`VICTORY_METAL_E5_PARALLEL_COMPUTE`). NEVER acquires `HeapsGuard`,
    /// `VIEWS`, `FLIGHTS`, `NATIVE`, `title_memory`, or `chunks` locks.
    ///
    /// Returns `Ok(access)` when every slot and view record resolved purely
    /// lock-free, or `Err(())` when any cold/torn/slow slot or optional
    /// rescue rule requires serial fallback on `metal-submit`.
    pub(in crate::backend) fn try_collect_planned_lockfree(
        cmd: &MetalCmd,
        windows: &Entries,
        table_cache: &mut Option<(u64, &'static super::super::metal_lockfree_facts::SlotFactsTable)>,
        rt: bool,
    ) -> Result<DispatchAccess, ()> {
        if !e5_fast_rules_clear() {
            return Err(());
        }
        let rt_resolve = rt && cmd.shader.is_ray_resolve();
        let (access, _, _) = collect_in_core(
            cmd,
            windows,
            Scope::All,
            false,
            false,
            rt_resolve,
            false,
            |probes, access, rescue| probes.try_collect_lockfree(table_cache, access, rescue).map_err(|_| ()),
        )?;
        Ok(access)
    }

    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): pure lock-free pre-collect for
    /// V2 parallel compute workers, populating `access` IN PLACE via
    /// [`DispatchAccess::reset_in_place`] so steady-state frames avoid cross-thread
    /// `malloc`/`free` churn. Handles:
    /// - direct AND indirect AND RT-resolve dispatches
    /// - cached `SlowRecordCell` (`TextureExtent` under `PRECISE_HAZARDS=1` & UAV counters)
    /// - `SplitReads::On`, `ConstWindowRule::On`, `HeapResolve::On`, `HeapResolveV2::On`
    ///
    /// NEVER acquires `HeapsGuard`, `VIEWS`, `FLIGHTS`, `NATIVE`, `title_memory`,
    /// or `chunks` locks. Post-collect serial qualifications (`prove_backing`,
    /// `require_named_aliases`, `guard_aliases`, `qualify_rt`,
    /// `require_sole_backing`) run deterministically in
    /// [`finish_planned_on_submit_v2`] on `metal-submit`.
    pub(in crate::backend) fn try_collect_planned_lockfree_v2_into(
        cmd: &MetalCmd,
        windows: &Entries,
        table_cache: &mut Option<(u64, &'static super::super::metal_lockfree_facts::SlotFactsTable)>,
        title_cache: &mut Option<(usize, &'static super::super::metal_lockfree_facts::SlotFactsTable)>,
        rt_resolve: bool,
        access: &mut DispatchAccess,
    ) -> Result<super::super::metal_e5_parallel_compute::V2SlotMeta, ()> {
        use super::super::metal_e5_parallel_compute::{V2RuleKind, V2SlotMeta};
        if !e5_v2_rules_supported() {
            return Err(());
        }
        let split_on = SplitReads::get() == SplitReads::On;
        let cw_rule = ConstWindowRule::get();
        let heap_resolve_on = HeapResolve::get() == HeapResolve::On;
        let v2_on = HeapResolveV2::get() == HeapResolveV2::On;
        let summary = cmd.shader.access_summary.get().and_then(Option::as_ref).map(std::sync::Arc::as_ref);

        if v2_on && cmd.heap_slots.is_none() && heap_resolve_v2::admits(summary, cmd.shader.is_ray_resolve()) {
            let (_, rescue) = collect_in_core_into(
                cmd,
                windows,
                Scope::All,
                true,
                false,
                rt_resolve,
                true,
                access,
                |probes, access, rescue| {
                    probes
                        .try_collect_lockfree_v2(table_cache, title_cache, access, rescue)
                        .map_err(|_| ())
                },
            )?;
            let meta = V2SlotMeta {
                rt_resolve,
                rule: V2RuleKind::HeapResolveV2,
                rescue_windows: rescue.windows,
                rescue_windows_agreed: rescue.windows_agreed,
                rescue_no_exact: rescue.no_exact,
                rescue_bindings: rescue.bindings,
            };
            return Ok(meta);
        }

        let v2_refused = v2_on && cmd.heap_slots.is_none();
        let admitted = heap_resolve_on && cmd.heap_slots.is_none() && heap_resolve::admits(summary, cmd.shader.is_ray_resolve());
        let cw_counted = cw_rule != ConstWindowRule::Off;
        let live_cw = cw_rule == ConstWindowRule::On || admitted;
        let heap_resolve_count = heap_resolve_on && !split_on && cmd.heap_slots.is_none();
        let (_, rescue) = collect_in_core_into(
            cmd,
            windows,
            Scope::All,
            split_on,
            live_cw,
            rt_resolve,
            false,
            access,
            |probes, access, rescue| {
                probes
                    .try_collect_lockfree_v2(table_cache, title_cache, access, rescue)
                    .map_err(|_| ())
            },
        )?;
        let rule = if !live_cw && !heap_resolve_count && !v2_refused {
            V2RuleKind::Standard
        } else {
            V2RuleKind::Rules {
                live_cw,
                cw_counted,
                heap_resolve_count,
                admitted,
                v2_refused,
            }
        };
        let meta = V2SlotMeta {
            rt_resolve,
            rule,
            rescue_windows: rescue.windows,
            rescue_windows_agreed: rescue.windows_agreed,
            rescue_no_exact: rescue.no_exact,
            rescue_bindings: rescue.bindings,
        };
        Ok(meta)
    }

    /// Batched E5 serial fallback probe collection using a lazily-acquired
    /// shared [`crate::backend::metal::SlotProbe`] (`heaps.lock()`). Must only
    /// be called when [`e5_fast_rules_clear`] is true; caller drops `probe`
    /// before calling `lf::dispatch_done()` and [`finish_planned_on_submit`]
    /// so `heaps.lock()` is never held across logging, `title_memory`, or
    /// `sole_gpu_name` checks.
    ///
    /// Returns `(access, needed_probe)` where `needed_probe` is `true` iff
    /// this dispatch hit a slot-fact miss requiring `heaps.lock()`.
    pub(in crate::backend) fn collect_planned_with_probe<'p>(
        backend: &'p MetalBackend,
        cmd: &MetalCmd,
        probe: &mut Option<crate::backend::metal::SlotProbe<'p>>,
        windows: &Entries,
        rt: bool,
    ) -> (DispatchAccess, bool) {
        let rt_resolve = rt && cmd.shader.is_ray_resolve();
        let mut needed_probe = false;
        let (access, _, _) = collect_in_core(
            cmd,
            windows,
            Scope::All,
            false,
            false,
            rt_resolve,
            false,
            |probes, access, rescue| {
                let (go, missed) = probes.collect_with_probe(backend, probe, access, rescue);
                needed_probe |= missed;
                Ok(go)
            },
        )
        .expect("serial probes.collect_with_probe is infallible");
        (access, needed_probe)
    }

    /// Runs the serial `metal-submit` post-collect qualifications (`backed`,
    /// `rt`, `sole`) on a [`DispatchAccess`] produced by
    /// [`try_collect_planned_lockfree`], keeping `SoleCache` and title-memory
    /// checks 100% deterministic on `metal-submit`.
    pub(in crate::backend) fn finish_planned_on_submit(
        backend: &MetalBackend,
        cmd: &MetalCmd,
        access: &mut DispatchAccess,
        backed: bool,
        rt: bool,
        sole: bool,
    ) {
        if backed {
            access.prove_backing(title_backing);
        }
        if rt {
            let resolve = cmd.shader.is_ray_resolve();
            access.qualify_rt(resolve, |gpu, title| backend.sole_gpu_name(gpu, title));
        }
        access.require_sole_backing(sole, |gpu, title| backend.sole_gpu_name(gpu, title));
    }

    /// W12-311 (`VICTORY_METAL_E5_COMPUTE_V2`): deterministic serial
    /// `metal-submit` post-collect qualifications for V2 pre-encoded slots
    /// (including `ConstWindow`, `HeapResolve`, and `HeapResolveV2` rules).
    /// When `count_telemetry` is `false` (shadow comparison), omits rule
    /// counter increments so shadow mode never double-counts.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::backend) fn finish_planned_on_submit_v2(
        backend: &MetalBackend,
        cmd: &MetalCmd,
        access: &mut DispatchAccess,
        meta: super::super::metal_e5_parallel_compute::V2SlotMeta,
        backed: bool,
        rt: bool,
        sole: bool,
        count_telemetry: bool,
    ) {
        use super::super::metal_e5_parallel_compute::V2RuleKind;
        let summary = cmd.shader.access_summary.get().and_then(Option::as_ref).map(std::sync::Arc::as_ref);
        match meta.rule {
            V2RuleKind::Standard => {
                if backed {
                    access.prove_backing(title_backing);
                }
            }
            V2RuleKind::HeapResolveV2 => {
                if backed {
                    access.prove_backing(title_backing);
                }
                let known = !access.unknown;
                let unique = |gpu, title| backend.sole_gpu_name(gpu, title);
                let outcome = if heap_resolve_v2::guard_aliases(access, backed, unique) {
                    heap_resolve_v2::Outcome::Rescued {
                        ro_buf: heap_resolve_v2::unnamed_buffer_reads(summary),
                        holds: !heap_resolve_v2::shadow() || heap_resolve_v2::holds(summary, access, backed, unique),
                    }
                } else {
                    heap_resolve_v2::Outcome::Unknown { alias: known }
                };
                if count_telemetry {
                    heap_resolve_v2::COUNTERS.planned(outcome, shader_digest(&cmd.shader.hash));
                }
            }
            V2RuleKind::Rules {
                live_cw,
                cw_counted,
                heap_resolve_count,
                admitted,
                v2_refused,
            } => {
                if v2_refused && count_telemetry {
                    heap_resolve_v2::COUNTERS.planned(heap_resolve_v2::Outcome::Refused, shader_digest(&cmd.shader.hash));
                }
                if backed {
                    access.prove_backing(title_backing);
                }
                let mut rescue = const_window::Rescue {
                    no_exact: meta.rescue_no_exact,
                    bindings: meta.rescue_bindings,
                    windows: meta.rescue_windows,
                    windows_agreed: meta.rescue_windows_agreed,
                    aliases_named: false,
                    alias_refused: false,
                };
                if live_cw {
                    let refusable = access.const_window_rescued && !access.unknown;
                    rescue.aliases_named =
                        const_window::require_named_aliases(access, backed, |gpu, title| backend.sole_gpu_name(gpu, title));
                    rescue.alias_refused = refusable && access.unknown;
                    if cw_counted && count_telemetry {
                        const_window::COUNTERS.planned(access, &rescue, summary);
                    }
                }
                if heap_resolve_count && count_telemetry {
                    heap_resolve::COUNTERS.planned(access, &rescue, summary, admitted, backed, shader_digest(&cmd.shader.hash));
                }
            }
        }
        if rt {
            let resolve = cmd.shader.is_ray_resolve();
            access.qualify_rt(resolve, |gpu, title| backend.sole_gpu_name(gpu, title));
        }
        access.require_sole_backing(sole, |gpu, title| backend.sole_gpu_name(gpu, title));
    }

    /// The buffer bytes `cmd` may store to, for a ray-resolve write set
    /// (`VICTORY_METAL_RT_RESOLVE_EXACT`) or a rescued one
    /// (`VICTORY_METAL_INDIRECT_BATCH_RESCUED`): [`collect`] in [`Scope::Writes`],
    /// which takes the binding slots ([`SlotList::Bindings`]) where the
    /// heap reads do not resolve.
    pub(in crate::backend) fn collect_writes(backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries) -> ResolveWrites {
        let (access, bindings, _) = collect_in(backend, cmd, windows, Scope::Writes, false, false, false, false);
        ResolveWrites { access, bindings }
    }

    /// [`collect`] in `scope`, and whether its slots were
    /// [`SlotList::Bindings`]. `split`: the rules of
    /// `VICTORY_METAL_4E7B_SPLIT_READS` (module `split`), for [`Scope::All`] only.
    /// `cw`: the rule of `VICTORY_METAL_CCS_CONST_WINDOW` (module
    /// `const_window`), for [`Scope::All`] only, with what it saw.
    /// `rt_resolve`: list the dispatch through its `MetalCmd::resolve_slots`
    /// ([`collect_planned`] of the `RT_RESOLVE_BATCH_HEAD` encoder alone).
    #[allow(clippy::too_many_arguments)]
    fn collect_in(
        backend: &MetalBackend, cmd: &MetalCmd, windows: &Entries, scope: Scope, split: bool, cw: bool, rt_resolve: bool, v2: bool,
    ) -> (DispatchAccess, bool, const_window::Rescue) {
        collect_in_core(cmd, windows, scope, split, cw, rt_resolve, v2, |probes, access, rescue| {
            Ok(probes.collect(backend, access, rescue))
        })
        .expect("serial probes.collect is infallible")
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_in_core(
        cmd: &MetalCmd,
        windows: &Entries,
        scope: Scope,
        split: bool,
        cw: bool,
        rt_resolve: bool,
        v2: bool,
        run_probes: impl FnOnce(&super::lockfree::Probes<'_>, &mut DispatchAccess, &mut const_window::Rescue) -> Result<bool, ()>,
    ) -> Result<(DispatchAccess, bool, const_window::Rescue), ()> {
        let mut access = DispatchAccess::default();
        let (bindings, rescue) = collect_in_core_into(cmd, windows, scope, split, cw, rt_resolve, v2, &mut access, run_probes)?;
        Ok((access, bindings, rescue))
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_in_core_into(
        cmd: &MetalCmd,
        windows: &Entries,
        scope: Scope,
        split: bool,
        cw: bool,
        rt_resolve: bool,
        v2: bool,
        access: &mut DispatchAccess,
        run_probes: impl FnOnce(&super::lockfree::Probes<'_>, &mut DispatchAccess, &mut const_window::Rescue) -> Result<bool, ()>,
    ) -> Result<(bool, const_window::Rescue), ()> {
        let split = split && scope == Scope::All;
        let cw = cw && scope == Scope::All;
        let mut rescue = const_window::Rescue { no_exact: cmd.heap_slots.is_none(), ..const_window::Rescue::default() };
        let slot_access = cmd.slot_access.as_deref();
        let summary = cmd.shader.access_summary.get().and_then(Option::as_ref);
        let precise = precise_hazards_enabled();
        access.reset_in_place();
        access.texture_write = match summary {
            Some(s) if precise => s.unnamed_image_write || (cmd.pso.image_stores && !s.writes_texture),
            _ => cmd.pso.image_stores || summary.is_some_and(|s| s.writes_texture),
        };
        access.texture_read = precise && summary.is_some_and(|s| s.unnamed_image_read);
        access.writes_no_texture = !(cmd.pso.image_stores || summary.is_none_or(|s| s.writes_texture));
        match slot_access {
            None => access.mark(Unknown::NoSummary),
            Some(s) if s.raw_write => access.mark(Unknown::RawWrite),
            Some(_) => {}
        }
        let Some(shader) = cmd.shader.translated() else {
            access.mark(Unknown::Untranslated);
            return Ok((false, rescue));
        };
        let layout_vec;
        let layout: &[RootSlot] = if super::super::metal_compute_encode_v3::enabled() {
            let cached = shader.cached_root_layout();
            if super::super::metal_compute_encode_v3::is_shadow() {
                layout_vec = root_layout(&shader.host);
                super::super::metal_compute_encode_v3::mismatch(cached == layout_vec.as_slice(), "root_layout");
                &layout_vec
            } else {
                cached
            }
        } else {
            layout_vec = root_layout(&shader.host);
            &layout_vec
        };
        let memory = layout.contains(&RootSlot::Srv(victory_shader::emit::SLOT_MEMORY));
        let window_shadow = layout.contains(&RootSlot::Uav(victory_shader::emit::SLOT_CONST_WINDOW_FAULTS));
        let view_heap = slot_access.map(|s| s.heap);
        let root_kinds = root_kinds_enabled();
        // The split: constant window slots to probe as reads with the binding slots.
        let mut window_probes: Vec<u32> = Vec::new();
        for (index, &root) in layout.iter().enumerate() {
            let write = match root {
                RootSlot::Constants(_) => continue,
                // A constant window's root: bound at each submission from
                // the heap slot the exact list probes below, never a guest root.
                RootSlot::Cbv(slot) if shader.host.constant_windows.iter().any(|w| w.slot == slot) => {
                    // Read-only: nothing a write set lists.
                    if scope == Scope::Writes {
                        continue;
                    }
                    match cmd.pso.top_level.offset_of(index) {
                        Some(at) => {
                            if let Some(why) = window_root(&cmd.const_windows, at, view_heap, cmd.heap_slots.as_deref()) {
                                // The split: a CBV only reads, its slot's
                                // view where one is named, else any bytes.
                                // The constant window rule: its slot's view
                                // where one is named, else unknown.
                                rescue.windows += u32::from(cw);
                                let probe = split::window_probe(&cmd.const_windows, at, view_heap, cmd.heap_slots.is_some());
                                match const_window::window_root_step(why, probe, split, cw) {
                                    const_window::WindowRoot::Mark(why) => access.mark(why),
                                    const_window::WindowRoot::Probe(index) => {
                                        window_probes.push(index);
                                        if split { access.split_rescued = true } else { access.const_window_rescued = true }
                                    }
                                    const_window::WindowRoot::ReadAny => access.read_any(),
                                }
                            }
                        }
                        None => access.mark(Unknown::RootOffset),
                    }
                    continue;
                }
                RootSlot::Srv(slot) | RootSlot::Uav(slot) => {
                    match backend_root(matches!(root, RootSlot::Uav(_)), slot, memory) {
                        // The split: title memory by address with no store
                        // by address in the program reads any bytes.
                        Some(Unknown::RootMemory) if split && split::writes_named(summary.map(std::sync::Arc::as_ref)) => access.read_any(),
                        Some(why) => access.mark(why),
                        None => {}
                    }
                    continue;
                }
                // The emitter makes a root view a UAV for any store through it.
                RootSlot::Cbv(_) | RootSlot::TableSrv(_) => false,
                RootSlot::TableUav(_) => true,
            };
            let Some(at) = cmd.pso.top_level.offset_of(index) else {
                access.mark(Unknown::RootOffset);
                continue;
            };
            let Some(bound) = cmd.guest_roots.iter().find(|root| root.trace_binding().2 == at) else {
                access.mark(Unknown::RootUnbound);
                continue;
            };
            let (va, extent, _, table, buffer) = bound.trace_binding();
            // The summary's root facts count only under the switch (and
            // are only filled then).
            let summarized = match root {
                RootSlot::TableUav(slot) if root_kinds => summary.and_then(|s| s.root(slot)),
                _ => None,
            };
            let kind = root_kind(write, summarized, root_kinds);
            if table {
                match cmd.tables.iter().find(|(offset, _)| *offset == at) {
                    Some((_, entry)) if entry.gpu_va == 0 && entry.metadata & 0xffff_ffff == 0 => access.mark(Unknown::RootNull),
                    Some((_, entry)) => {
                        let bytes = entry.metadata & 0xffff_ffff;
                        access.push_from(Origin::Root, (entry.gpu_va, bytes), (va, bytes.min(extent)), kind);
                    }
                    None => access.mark(Unknown::RootTable),
                }
            } else if let Some((_, _, offset)) = buffer.guest_window {
                access.buffer(Origin::Root, buffer, offset, extent, kind, Unknown::RootBounds);
            } else {
                access.mark(Unknown::RootWindow);
            }
        }
        let extended = ccs_extended_enabled();
        // E2 holds under the split and the constant window rule too
        // (recording made the binding slots).
        let e2 = extended || split || cw;
        // `VICTORY_METAL_RT_RESOLVE_BATCH`: a ray-resolve program's slots of
        // every binding, made only when they list every buffer access (E2),
        // taken in the `RT_RESOLVE_BATCH_HEAD` encoder alone (W12-104b P2-1).
        let resolve = (scope == Scope::All && rt_resolve).then_some(cmd.resolve_slots.as_ref()).flatten();
        let all_listed = resolve.is_some()
            || (scope == Scope::All && e2 && reads_listed(e2, cmd.shader.is_ray_resolve(), summary.map(std::sync::Arc::as_ref)));
        let binding_slots = match resolve {
            Some(resolve) => Some(resolve.slots.as_slice()),
            // W12-165b P2: none `shadow` alone recorded in a live collect.
            // W12-180: the slots recording made for the heap rule alone
            // are its own collect's too (`cw` there), in either mode.
            // W12-193: `VICTORY_METAL_CCS_HEAP_RESOLVE_V2`'s own collect
            // lists through the slots recording made for it.
            None if v2 => cmd.binding_slots.as_deref(),
            None => super::shared_binding_slots(
                cmd.binding_slots.as_deref(),
                super::RuleModes::get(),
                extended,
                cmd.shader.is_ray_resolve(),
                cw,
                summary.is_some_and(|s| !s.unnamed_buffer),
            ),
        };
        let list = slot_list(scope, cmd.heap_slots.as_deref(), binding_slots, all_listed, || {
            no_heap_slots_reason(cmd.shader.heap_access.get(), &shader.host.root_indexed_views)
        });
        // A ray-resolve list names every buffer access already.
        let list = if split && resolve.is_none() {
            access.split_rescued |= !extended && all_listed && cmd.heap_slots.is_none();
            let (list, any_read) = split::split_list(list, scope, binding_slots, summary.map(std::sync::Arc::as_ref));
            if any_read {
                access.read_any();
            }
            list
        } else {
            list
        };
        if let Err(why) = list {
            access.mark(if scope == Scope::All { extended_reason(why, extended, summary.map(std::sync::Arc::as_ref)) } else { why });
        }
        let bindings = matches!(list, Ok(SlotList::Bindings(_)));
        rescue.bindings = bindings;
        // The rule alone listed it through its binding slots.
        access.const_window_rescued |= cw && !split && !extended && bindings && resolve.is_none();
        if bindings && scope == Scope::All {
            // E2: the heap reads no binding names are image reads alone.
            access.texture_read = true;
            access.bindings_read = true;
        }
        // An unknown dispatch is fenced from its whole wave on both sides
        // and leaves the wave and the hoist guard unknown until their next
        // barrier ([`DispatchAccess::conflicts`], `join`): what the probes
        // below would add changes no decision, only the reasons counted in
        // `[vm-ccs-hazards]`. Skip their locks.
        if access.unknown {
            return Ok((bindings, rescue));
        }
        // Every probe of this dispatch under one heaps lock, or from the
        // lock-free slot facts (W12-236 `VICTORY_METAL_LOCKFREE_FACTS`).
        let probes = super::lockfree::Probes {
            cmd,
            windows,
            scope,
            split,
            cw,
            bindings,
            view_heap,
            slot_access,
            extended,
            window_shadow,
            store_only: resolve.map(|resolve| resolve.store_only.as_slice()),
            window_probes: &window_probes,
            slots: match list {
                Ok(SlotList::Exact(slots) | SlotList::Bindings(slots)) => Some(slots),
                Err(_) => None,
            },
        };
        if !run_probes(&probes, access, &mut rescue)? {
            return Ok((bindings, rescue));
        }
        if let ComputeGrid::Indirect(args) = &cmd.grid {
            access.indirect(args);
        }
        Ok((bindings, rescue))
    }

    /// `VICTORY_METAL_DEPS_CENSUS=1`: resolves the named root buffers and named table-binding
    /// slots of a class-`T` compute dispatch (where `planned.unknown()` only because
    /// `cmd.heap_slots.is_none()` and optional CCS rescue rules are off).
    /// Returns `None` if any root or binding slot cannot be resolved cleanly (caller downgrades
    /// the pass class conservatively to `W`).
    pub(in crate::backend) fn collect_census_class_t(
        backend: &MetalBackend,
        cmd: &MetalCmd,
        slots: &[(u32, bool)],
        out: &mut crate::backend::metal_deps_census::PassAccess,
    ) -> bool {
        use crate::backend::metal_deps_census::BufRange;
        use crate::backend::metal_state_contract::texture_identity;

        let Some(shader) = cmd.shader.translated() else { return false };
        let layout = root_layout(&shader.host);
        if layout.contains(&RootSlot::Srv(victory_shader::emit::SLOT_MEMORY)) {
            return false;
        }
        for (index, &root) in layout.iter().enumerate() {
            let write = match root {
                RootSlot::Constants(_) => continue,
                RootSlot::Cbv(slot) if shader.host.constant_windows.iter().any(|w| w.slot == slot) => continue,
                RootSlot::Srv(slot) | RootSlot::Uav(slot) => {
                    if backend_root(matches!(root, RootSlot::Uav(_)), slot, false).is_some() {
                        return false;
                    }
                    continue;
                }
                RootSlot::Cbv(_) | RootSlot::TableSrv(_) => false,
                RootSlot::TableUav(_) => true,
            };
            let Some(at) = cmd.pso.top_level.offset_of(index) else { return false };
            let Some(bound) = cmd.guest_roots.iter().find(|r| r.trace_binding().2 == at) else { return false };
            let (va, extent, _, table, buffer) = bound.trace_binding();
            let range = if table {
                let Some((_, entry)) = cmd.tables.iter().find(|(offset, _)| *offset == at) else { return false };
                let bytes = entry.metadata & 0xffff_ffff;
                if entry.gpu_va != 0 && bytes != 0 {
                    BufRange::new(entry.gpu_va, bytes)
                } else if va != 0 && extent != 0 {
                    BufRange::new(va, extent)
                } else {
                    None
                }
            } else if let Some((_, _, offset)) = buffer.guest_window {
                BufRange::new(buffer.gpu_address.saturating_add(offset), extent)
            } else {
                return false;
            };
            if let Some(br) = range {
                if write {
                    out.buf_writes.push(br);
                } else {
                    out.buf_reads.push(br);
                }
            }
        }
        if slots.is_empty() {
            return true;
        }
        let probe = backend.slot_probe();
        let Some(heap) = probe.view_heap(cmd.heap.as_deref()) else { return false };
        for &(slot, is_write) in slots {
            let Some((entry, view_opt)) = probe.view_slot(heap, slot, |view| {
                let tex = match *view {
                    View::Shader(res, _) | View::Unordered(res, _, _) if res != 0 => texture_identity(res),
                    _ => 0,
                };
                let facts = if tex == 0 { Some(view_facts(view)) } else { None };
                (tex, facts)
            }) else {
                return false;
            };
            if entry == victory_metal::ir::DescriptorEntry::NULL {
                continue;
            }
            let Some((tex, facts)) = view_opt else { return false };
            if tex != 0 {
                if is_write {
                    out.tex_writes.push(tex);
                } else {
                    out.tex_reads.push(tex);
                }
            } else if let Some(facts) = facts {
                match facts.class {
                    ViewClass::Sampler => {}
                    ViewClass::Texture => return false,
                    ViewClass::Buffer | ViewClass::NoResource => {
                        let bytes = entry.metadata & 0xffff_ffff;
                        let range = if entry.gpu_va != 0 && bytes != 0 {
                            BufRange::new(entry.gpu_va, bytes)
                        } else if let TitleRange::Range(start, bytes) = facts.title {
                            BufRange::new(start, bytes)
                        } else {
                            None
                        };
                        if let Some(br) = range {
                            if is_write {
                                out.buf_writes.push(br);
                            } else {
                                out.buf_reads.push(br);
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

#[cfg(windows)]
pub(super) use bindings::{
    backing_unproven, collect_census_class_t, collect_planned, collect_planned_heap_resolve, collect_planned_heap_resolve_v2, collect_planned_with_probe, collect_writes,
    e5_fast_rules_clear, e5_v2_rules_supported, finish_planned_on_submit, finish_planned_on_submit_v2, indirect_reads,
    try_collect_planned_lockfree, try_collect_planned_lockfree_v2_into, view_facts,
};


/// Tests (W12-244b): a dispatch storing title bytes `title` at Metal
/// address `gpu` in an encoder whose plan requires sole backing, its
/// writes proven by `unique` as `MetalBackend::hazard_access` proves them.
#[cfg(test)]
pub(super) fn sole_store(gpu: (u64, u64), title: (u64, u64), unique: impl FnMut(GpuRange, GpuRange) -> bool) -> DispatchAccess {
    let mut store = DispatchAccess::default();
    store.write(gpu, title);
    store.require_sole_backing(true, unique);
    store
}

#[cfg(test)]
impl DispatchAccess {
    pub(super) fn for_test_mode(mode: HazardFast) -> Self {
        Self { dedup: Dedup::of(mode), ..Self::default() }
    }

    pub(super) fn test_push(&mut self, gpu_va: u64, gpu_len: u64, title_va: u64, title_len: u64, write: bool, indirect: bool) {
        let origin = if indirect { Origin::Indirect } else { Origin::Slot };
        let kind = if write { Kind::Write } else { Kind::Read };
        self.push_from(origin, (gpu_va, gpu_len), (title_va, title_len), kind);
    }

    /// A plain store ([`Access::store_only`]), for other modules' tests.
    pub(super) fn test_store(&mut self, gpu: (u64, u64), title: (u64, u64)) {
        self.store_probe = true;
        self.write(gpu, title);
        self.store_probe = false;
    }

    pub(super) fn same_plan_as(&self, other: &Self) -> bool {
        let a = Self { dedup: Dedup::of(HazardFast::Off), ..self.clone() };
        let b = Self { dedup: Dedup::of(HazardFast::Off), ..other.clone() };
        format!("{a:?}") == format!("{b:?}")
    }
}

/// Other modules' tests (G2): a wave with the particle batch rule, the
/// ray-resolve batch rule and a dry plan's ray-resolve listing as given.
#[cfg(test)]
impl HazardWave {
    pub(super) fn with_rules_for_test(particle: bool, rt: bool, dry: bool) -> Self {
        Self { particle_batch_enabled: particle, rt_batch: rt, dry, ..Self::default() }
    }

    /// A wave under the live base's rules, whatever the process switches:
    /// `NARROW_CS_BARRIER=1`, `ENCODE_LOOP_FAST=1` (lazy index),
    /// `HAZARD_WAVE_V3=1`, and the particle and ray-resolve batch rules as
    /// `particle`, `rt` say.
    pub(super) fn base_rules_for_test(particle: bool, rt: bool) -> Self {
        Self { lazy_at: Some(fast_wave::LAZY_INDEX_AT), ..Self::with_rules_for_test(particle, rt, false).narrowed(true) }
            .with_v3(super::metal_hazard_wave_v3::Mode::On)
    }
}

/// Tests (W12-244b): the encoder wave's decision for `next` after a
/// dispatch reading bytes nothing else names.
#[cfg(test)]
pub(super) fn decision_after_unrelated_read(next: &DispatchAccess) -> WaveDecision {
    let mut earlier = DispatchAccess::default();
    earlier.read((0x4000, 4), (0x4000, 4));
    let mut wave = HazardWave::for_head("w12-244b");
    assert_eq!(wave.record(&earlier), WaveDecision::First);
    wave.record(next)
}

#[cfg(test)]
mod tests;
