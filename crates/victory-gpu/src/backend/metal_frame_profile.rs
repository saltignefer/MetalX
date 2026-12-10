//! Per-frame CPU stage budget of the Metal backend, opt-in with
//! `VICTORY_METAL_FRAME_PROFILE=1`. Off, every entry point is one cached
//! flag check: no clock reads, no allocation, no locks.
//!
//! Time is charged by laps. Each thread holds the stage it is in; entering
//! a nested stage charges the elapsed lap to the outer one, and leaving
//! charges it to the inner one, so stages never overlap. While any thread
//! is inside a stage the backend is busy; the rest of the present-to-present
//! interval is `guest_between_submits`. So `unaccounted = wall - guest -
//! stages` is zero for serial work, negative when two threads were in
//! stages at once, and positive only if a lap went uncharged.
//!
//! One `MetalFrameProfile` line is logged every
//! `VICTORY_METAL_FRAME_PROFILE_EVERY` presents (default 1). Its values are
//! totals over those `frames`; `scripts/macos/analyze_frame_profile.py`
//! reads them. The CPU columns form a complete frame budget, with recording
//! now measured separately from guest time.
//! Detail columns are exclusive laps within those totals: `sync_heap_ms`
//! includes submission setup, heap drains, textures, uploads and
//! CPU lock waits; `present_ms` includes `drawable_wait_ms` and
//! `present_gpu_profile_ms`. The
//! `submit_*` setup details roll into `submit_setup_ms`, including its
//! residual `submit_setup_other_ms`. The residual `sync_heap_other_ms`
//! and `present_other_ms` complete the top-level breakdowns.
#![cfg_attr(not(windows), allow(dead_code))]

use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;
#[cfg(windows)]
use victory_metal::ir::DescriptorEntry;

#[cfg(windows)]
use super::metal_guest_fallback::GuestMiss;

/// Where the backend spends CPU time. Every stage is a column of the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// Descriptor heap sync, ring and texture setup, residency, upload staging.
    SyncHeap,
    /// `DepthUavSync` copies and ordering.
    DepthSync,
    /// Tiled UAV writeback encoding.
    Writeback,
    /// Clears, rectangle clears and MSAA resolves.
    ResolveClear,
    /// Graphics, rectangle and mesh passes.
    EncodeDraw,
    EncodeCompute,
    /// Native ray-tracing AS builds, refits, and slot/stub publication (`MetalOp::Rt`).
    EncodeRt,
    /// Buffer and texture copies and bottom-of-pipe writes.
    EncodeCopy,
    /// Pipeline lookups, including waits for a compile.
    PsoLookup,
    /// MetalFX temporal scaling and frame interpolation.
    MetalFx,
    /// Command buffer commits and their completion bookkeeping.
    Commit,
    /// The title's present: drawable, composite and pacing.
    Present,
    /// CPU waits for GPU completion or upload space.
    FenceWait,
    /// Recording draw and dispatch commands on the CPU.
    Record,
    SubmitSetup,
    HeapDrain,
    TextureFor,
    Upload,
    NativeLockWait,
    ReleasingWait,
    DrawableWait,
    SubmitTextureRefresh,
    SubmitHeapUse,
    SubmitReclaim,
    SubmitHeapSync,
    SubmitDeferredPlan,
    SubmitDeferredRefresh,
    SubmitGuestRemap,
    SubmitGuestRebind,
    SubmitOpPlan,
    SubmitStaging,
    SubmitResidency,
    /// The GPU timing lines of `VICTORY_METAL_GPU_PROFILE` (`gpu_profile::frame`),
    /// formatted at the present: outside `present_other`.
    PresentGpuProfile,
}

const TOP_LEVEL_STAGES: usize = 14;
const STAGES: usize = 33;

impl Stage {
    const ALL: [Self; STAGES] = [
        Self::SyncHeap,
        Self::DepthSync,
        Self::Writeback,
        Self::ResolveClear,
        Self::EncodeDraw,
        Self::EncodeCompute,
        Self::EncodeRt,
        Self::EncodeCopy,
        Self::PsoLookup,
        Self::MetalFx,
        Self::Commit,
        Self::Present,
        Self::FenceWait,
        Self::Record,
        Self::SubmitSetup,
        Self::HeapDrain,
        Self::TextureFor,
        Self::Upload,
        Self::NativeLockWait,
        Self::ReleasingWait,
        Self::DrawableWait,
        Self::SubmitTextureRefresh,
        Self::SubmitHeapUse,
        Self::SubmitReclaim,
        Self::SubmitHeapSync,
        Self::SubmitDeferredPlan,
        Self::SubmitDeferredRefresh,
        Self::SubmitGuestRemap,
        Self::SubmitGuestRebind,
        Self::SubmitOpPlan,
        Self::SubmitStaging,
        Self::SubmitResidency,
        Self::PresentGpuProfile,
    ];

    fn key(self) -> &'static str {
        match self {
            Self::SyncHeap => "sync_heap",
            Self::DepthSync => "depth_sync",
            Self::Writeback => "writeback",
            Self::ResolveClear => "resolve_clear",
            Self::EncodeDraw => "encode_draw",
            Self::EncodeCompute => "encode_compute",
            Self::EncodeRt => "encode_rt",
            Self::EncodeCopy => "encode_copy",
            Self::PsoLookup => "pso_lookup",
            Self::MetalFx => "metalfx",
            Self::Commit => "commit",
            Self::Present => "present",
            Self::FenceWait => "fence_wait",
            Self::Record => "record",
            Self::SubmitSetup => "submit_setup",
            Self::HeapDrain => "heap_drain",
            Self::TextureFor => "texture_for",
            Self::Upload => "upload",
            Self::NativeLockWait => "native_lock_wait",
            Self::ReleasingWait => "releasing_wait",
            Self::DrawableWait => "drawable_wait",
            Self::SubmitTextureRefresh => "submit_texture_refresh",
            Self::SubmitHeapUse => "submit_heap_use",
            Self::SubmitReclaim => "submit_reclaim",
            Self::SubmitHeapSync => "submit_heap_sync",
            Self::SubmitDeferredPlan => "submit_deferred_plan",
            Self::SubmitDeferredRefresh => "submit_deferred_refresh",
            Self::SubmitGuestRemap => "submit_guest_remap",
            Self::SubmitGuestRebind => "submit_guest_rebind",
            Self::SubmitOpPlan => "submit_op_plan",
            Self::SubmitStaging => "submit_staging",
            Self::SubmitResidency => "submit_residency",
            Self::PresentGpuProfile => "present_gpu_profile",
        }
    }

    /// Roll up exclusive laps. Parents precede their details in `ALL`.
    fn parent(self) -> Self {
        match self {
            Self::SubmitSetup | Self::HeapDrain | Self::TextureFor
            | Self::Upload | Self::NativeLockWait | Self::ReleasingWait => Self::SyncHeap,
            Self::DrawableWait | Self::PresentGpuProfile => Self::Present,
            Self::SubmitTextureRefresh | Self::SubmitHeapUse | Self::SubmitReclaim
            | Self::SubmitHeapSync | Self::SubmitDeferredPlan | Self::SubmitDeferredRefresh
            | Self::SubmitGuestRemap | Self::SubmitGuestRebind | Self::SubmitOpPlan
            | Self::SubmitStaging | Self::SubmitResidency => Self::SubmitSetup,
            stage => stage,
        }
    }
}

macro_rules! profile_tags {
    ($name:ident, $($tag:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) enum $name { $($tag),+ }
        impl $name { const NAMES: &[&str] = &[$(stringify!($tag)),+]; }
    };
}

profile_tags!(OpTag, Draw, Compute, ClearRtv, ClearDsv, ClearRects, Resolve, CopyTexture,
    CopyBufferToTexture, CopyTextureToBuffer, CopyBuffer, WriteBuffer, DepthToNative,
    UavBarrier, Discard, ResolveUnread, SkinFill, Upscale, Wait, Write, CopyMemory, Rt, End);
profile_tags!(Split, RenderAttachments, RenderTrailingNulls, RenderWriterTranslate, RenderDepthConflict,
    RenderSamplesClear, ComputeDepthConflict, SubmissionEnd, BudgetSplit, DepthSyncBlit,
    DepthSyncConvert, IndirectTranslate, Writeback, Upload, Present, SameAttachments, UavBarriers, Epochs, MaxEpochOps);

pub(crate) enum EncoderBreak { Reason(Split), RenderNext(OpTag), ComputeNext(OpTag), Helper(OpTag) }
const BREAK_COUNT: usize = Split::NAMES.len() + 3 * OpTag::NAMES.len();

struct BreakCounts([AtomicU64; BREAK_COUNT]);

impl BreakCounts {
    const fn new() -> Self { Self([const { AtomicU64::new(0) }; BREAK_COUNT]) }
    fn add(&self, why: EncoderBreak, count: u64) {
        let base = Split::NAMES.len();
        let n = OpTag::NAMES.len();
        let i = match why {
            EncoderBreak::Reason(r) => r as usize,
            EncoderBreak::RenderNext(tag) => base + tag as usize,
            EncoderBreak::ComputeNext(tag) => base + n + tag as usize,
            EncoderBreak::Helper(tag) => base + 2 * n + tag as usize,
        };
        if i == Split::MaxEpochOps as usize { self.0[i].fetch_max(count, Ordering::Relaxed); }
        else { self.0[i].fetch_add(count, Ordering::Relaxed); }
    }

    fn take(&self) -> String {
        use std::fmt::Write;
        let mut values = self.0.iter();
        let mut out = String::new();
        for (prefix, names) in [("", Split::NAMES), ("RenderNext.", OpTag::NAMES),
            ("ComputeNext.", OpTag::NAMES), ("Helper.", OpTag::NAMES)] {
            for name in names {
                let count = values.next().unwrap().swap(0, Ordering::Relaxed);
                if count != 0 {
                    if !out.is_empty() { out.push(','); }
                    let _ = write!(out, "{prefix}{name}:{count}");
                }
            }
        }
        if out.is_empty() { out.push('-'); }
        out
    }
}

/// Work counted on the Rust side; encoders and allocations come from victorymetal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Counter {
    Draws,
    RectDraws,
    MeshDraws,
    Dispatches,
    CbSplits,
    FramegenPresents,
    /// Submissions that waited for the GPU to free their staging slot.
    StagingWaits,
    /// Queue dependency drains requested at present time.
    PresentDrains,
    /// CPU fallback copies or writes that drain their producer submission.
    CpuCopyDrains,
    /// Allocation pressure drains that wait on the latest submission.
    VramDrains,
    WrappedEvictions,
    GuestWraps,
    /// Bytes of the guest wrappers created.
    GuestWrapBytes,
    GuestRewraps,
    GuestHoleFallback,
    /// Recorded guest arguments that could not be resolved again at
    /// submission and were nulled (or kept their recorded binding).
    GuestSubmitNulls,
    /// Remapped ranges and descriptor slots left for the next refresh
    /// because their mapping lock was contended.
    GuestRemapDefers,
    /// Recorded guest arguments that kept their snapshot at submission
    /// because their mapping lock was contended.
    GuestSubmitKept,
    /// Of `GuestHoleFallback`: wrappers refused on a busy mapping lock.
    GuestContendedFallback,
    DepthToNativeCopies,
    DepthToShadowCopies,
    DepthToNativeBlitBytes,
    DepthToShadowBlitBytes,
    DepthStencilBlitBytes,
    DepthNonzeroMipBlitBytes,
    /// Shadow depth subresources marked written through a resolved slot.
    DepthMarksResolved,
    /// Marked through unresolved slots only, making the shadow the fresh side.
    DepthMarksFallback,
    /// Marked through unresolved slots only, left in sync until the
    /// texture leaves UNORDERED_ACCESS.
    DepthMarksDeferred,
    /// Of `DepthToNativeCopies` (and their bytes): the ones only unresolved
    /// slots' writes asked for.
    DepthFallbackCopies,
    DepthFallbackBytes,
    /// The title's transitions of depth textures out of UNORDERED_ACCESS.
    DepthUavExits,
    /// Title compute encoders with at least two title dispatches.
    CsMultiEncoders,
    /// Of those: encoded concurrent (`VICTORY_METAL_CONCURRENT_CS`).
    CsConcurrentEncoders,
    /// Their native dispatches with no barrier since an earlier dispatch
    /// of the encoder: the ones that may overlap.
    CsConcurrentUnbarriered,
    /// The hazard planner's slots (`VICTORY_METAL_PARTICLE_CONCURRENT`
    /// `shadow` or `1`, the particle encoder only; 0 with it off).
    /// Native title dispatches planned by the concurrent hazard mode.
    CcsHazardDispatches,
    /// Dispatches free to overlap an earlier dispatch in their wave.
    CcsHazardConcurrent,
    /// Extra barriers inserted by the hazard mode.
    CcsHazardBarriers,
    /// Dispatches with an unresolved access range.
    CcsHazardUnknown,
    /// Conservative intra-batch barriers suppressed by the particle contract.
    ParticleBatchElided,
    /// Kept serial with the mode on: `VICTORY_METAL_CONCURRENT_CS_ONLY`
    /// (unset: the default heads) does not name the first pipeline.
    CsSerialNotOnly,
    /// Kept serial with the mode on: `VICTORY_METAL_CONCURRENT_CS_SKIP` names it.
    CsSerialSkipped,
    /// UAV barriers put between the command lists of one execute.
    CsListBoundaryBarriers,
    /// Guest draw ops before queue waits and backend encoding.
    GuestSubmitDraws,
    GuestSubmitMeshDraws,
    /// Descriptor slots left null by a transiently refused texture and
    /// queued to be encoded again at a boundary.
    TextureRetryQueued,
    /// Of those: encoded again with an entry.
    TextureRetryFilled,
    /// Of those: dropped (descriptor rewritten, view dead, queue full).
    TextureRetryDropped,
    /// Submit-thread wakes by cause (`queue::submit_events`): a packet arrived.
    /// These through `SubmitWakeLatencyUs` count whenever the profile is on.
    SubmitWakePush,
    /// A producer or drainer asked for a drain.
    SubmitWakeNudge,
    /// A native command buffer completed.
    SubmitWakeCompletion,
    /// The open command buffer reached its age limit.
    SubmitWakeDeadline,
    /// The 2 ms tick, or the poll for held work with nothing on the GPU.
    SubmitWakePoll,
    /// The long safety timeout.
    SubmitWakeSafety,
    /// Of those, the ones whose drain ran something: a missed wake.
    SubmitWakeSafetyMoved,
    /// Submit-thread sleeps while a queue held work, after a drain stopped at a held front.
    SubmitBlockedSleeps,
    SubmitBlockedUs,
    /// Of those sleeps, by the fronts the drain stopped at (one sleep can count under several).
    SubmitBlockValueRecorded,
    SubmitBlockValueRecordedUs,
    SubmitBlockValueUnrecorded,
    SubmitBlockValueUnrecordedUs,
    SubmitBlockWriteTimestamp,
    SubmitBlockWriteTimestampUs,
    SubmitBlockWriteValue,
    SubmitBlockWriteValueUs,
    SubmitBlockCopy,
    SubmitBlockCopyUs,
    SubmitBlockFence,
    SubmitBlockFenceUs,
    /// Fence waits passed behind the submitted flight that signals them.
    SubmitPassFence,
    /// Timestamps left to the completion worker instead of stopping the line.
    SubmitPassTimestamp,
    /// Native completions, and the time from their CPU wait returning to the submit-thread wake.
    CompletionWakes,
    CompletionWakeUs,
    /// From a completion's wake to the submit thread running.
    SubmitWakeLatencyUs,
    /// Value writes into CPU-only title memory left to the completion worker.
    HostValuesDeferred,
    /// The title's waits in `PresentX` for those writes to land, and their time.
    HostValueWaits,
    HostValueWaitUs,
    /// Indirect argument translation (`victory_metal::indirect`), with
    /// batched: dispatches encoded, calls
    /// and records translated.
    IndirectHelpers,
    IndirectCalls,
    IndirectRecords,
    /// Batch dispatches (two calls or more) and the calls they translate.
    IndirectBatchedRuns,
    IndirectBatchedCalls,
    /// Runs broken, by reason: a compute dispatch's own translation (title
    /// work before it may write its arguments), another arena chunk, a full
    /// job table, a source without a GPU address.
    IndirectBreakDispatch,
    IndirectBreakChunk,
    IndirectBreakTable,
    IndirectBreakAddress,
    /// `VICTORY_METAL_INDIRECT_INTERVAL` (`shadow`: what `1` would do):
    /// dispatch translations moved to their title barrier interval's start
    /// and the sites they form; translations kept in place because an
    /// earlier dispatch of the interval binds a buffer UAV over their bytes,
    /// or binds what the guard cannot list.
    IndirectIntervalHoisted,
    IndirectIntervalSites,
    IndirectIntervalOverlap,
    IndirectIntervalUnknown,
    /// `VICTORY_METAL_INDIRECT_ACCESS_HOIST=1` (E12 Part B): indirect dispatches
    /// whose argument translations were hoisted to the start of the interval
    /// under enhanced buffer-barrier write protection.
    IndirectAccessHoisted,
    /// `VICTORY_METAL_XLATE_ROLLING_SITES`: translations kept in place that
    /// opened a site (`1`), the later ones that joined such a site (`1`),
    /// and with `shadow` what `1` would save: joined translations, and their
    /// `Barrier, Translate, Barrier` fences on a concurrent encoder.
    XlateRollingSites,
    XlateRollingJoined,
    XlateRollingSavedSites,
    XlateRollingSavedBarriers,
    XlatePasses,
    XlateBarriers,
    XlateBatches,
    XlateBatchCalls,
    XlateWouldMerge,
    XlateSplitBoundary,
    XlateSplitUnknown,
    XlateSplitWriter,
    XlateShadowConflicts,
    /// `VICTORY_METAL_RT_XLATE_BATCH`: of serial encoders with ray-resolve
    /// dispatches, the translations a batch would fold into its head (also
    /// in `shadow`), the ones it did fold, and the translation dispatches
    /// that saved (`metal_submit_plan::compute_xlate_batch_rule`).
    RtXlateWouldMerge,
    RtXlateBatched,
    RtXlateSavedPasses,
    /// Native command buffers committed, with open buffers by why: the age
    /// limit, the encoder limit, or early for a wait, present or boundary;
    /// other: without open buffers, present and depth-sync buffers,
    /// recording failures.
    CbCommits,
    CbCommitAge,
    CbCommitFull,
    CbCommitForced,
    CbCommitOther,
    /// Encoders in the committed buffers (the mean is this over `CbCommits`).
    CbEncoders,
    /// The most encoders in one committed buffer (a maximum, not a sum).
    CbEncodersMax,
    /// Chained buffers that begin with a wait for the previous buffer's
    /// boundary event, and for the CPU writes event.
    CbWaitBoundary,
    CbWaitCpuWrites,
    /// Always 0 (boundary waits are never left out: the order event is
    /// GPU-only); kept for the profile line's columns.
    CbWaitElided,
    /// `VICTORY_METAL_ENCODE_THREAD`: pass batches handed to the encode thread,
    EncodeThreadBatches,
    /// its time replaying them,
    EncodeThreadBusyUs,
    /// waits of the submitting thread for it (a batch not encoded yet or a
    /// full queue) and their time,
    EncodeThreadWaits,
    EncodeThreadWaitUs,
    /// of those, submissions blocked on a full queue,
    EncodeThreadFullWaits,
    /// and the most batches queued or in progress at once (a maximum, not a sum).
    EncodeThreadDepthMax,
    /// The parts of `boundary_slots` outside the deferred plan and refresh
    /// (`submit_heap_sync` is their exclusive time), wall microseconds with
    /// the stages nested in them (texture makes, uploads): idle and remap
    /// texture eviction, taking the heaps lock with forced retire, the pin
    /// boundary, pending title slot writes (and their count), texture alias
    /// refreshes, evicted and provisional slots, ending the heap drains.
    HsEvictIdleUs,
    HsEvictRemappedUs,
    HsLockUs,
    HsPinUs,
    HsPendingUs,
    HsPendingSlots,
    HsAliasesUs,
    HsEvictedUs,
    HsDrainsUs,
    /// `boundary_slots` calls, and title heaps drained in them.
    HsCalls,
    HsHeaps,
    /// Textures recorded by lists whose first fill is staged at the
    /// boundary, and the wall microseconds of that (staging included).
    HsRecordedUs,
    HsRecordedTextures,
    /// Pending title slots skipped because their stamp still held, and of
    /// those written, the ones whose entry came out as it was.
    HsPendingHeld,
    HsPendingSame,
    /// Cells refreshed for changed texture aliases, for provisional slots
    /// after the heap epoch moved, and for evicted slots; of each, the ones
    /// whose entry came out as it was (twins never count as unchanged).
    HsAliasCells,
    HsAliasSame,
    HsProvisionalCells,
    HsProvisionalSame,
    HsEvictedCells,
    HsEvictedSame,
    /// Title texture stagings (`stage_title_texture_now`, any stage and
    /// thread): calls, wall microseconds, the ones that found the memory
    /// unchanged after hashing it (nothing to upload), and KiB hashed.
    TexStageCalls,
    TexStageUs,
    TexStageUnchanged,
    TexStageHashedKib,
    /// Microseconds of those hashes (snapshot copies included), and the KiB
    /// hashed for textures whose hash can be compared (`keep_refreshing ||
    /// refresh_eligible`); the rest is what
    /// `VICTORY_METAL_TEX_STAGE_SKIP_DEAD_HASH=1` skips.
    TexStageHashUs,
    TexStageHashedKibComparable,
    /// Pending title slots written in `boundary_slots` (stamp not held), by
    /// why the stamp failed (`SlotStamp::miss_class`): not published
    /// (invalidated by a title write of another record, or dirty), published
    /// for another record, same record under the global scope, same record
    /// under a narrower scope; each with the ones whose entry came out as it
    /// was.
    HsPendInvalidated,
    HsPendInvalidatedSame,
    HsPendOtherKey,
    HsPendOtherKeySame,
    HsPendGlobal,
    HsPendGlobalSame,
    HsPendScoped,
    HsPendScopedSame,
    /// `heap_epoch` moves between consecutive `boundary_slots` calls.
    HsEpochMoves,
    /// `VICTORY_METAL_PROVISIONAL_LEVELS`: provisional slots due to be made
    /// again that carry a token, those the rule skips (on) or would skip
    /// (shadow), and in shadow the would-skips whose entry changed.
    HsProvTokens,
    HsProvSkip,
    HsProvMismatch,
    /// Of `HsProvSkip`: slots kept as a null texture (no level of their
    /// view filled), read as zeros until their texture's levels are in.
    HsProvSkipNull,
    /// Sampled views shown with levels their upload batch staged, not yet
    /// published. Always 0: staged levels are not shown (e10dbef8 reverted),
    /// the slot stays in the schema.
    HsProvStaged,
    /// `VICTORY_METAL_PENDING_STAMPS`: stamps published after pending title
    /// slot writes, and the writes left without one (`Global` in `on`/`shadow`,
    /// non-`Texture`/`Static` scope in `narrow` as `RefusedRange`, or not
    /// cacheable — plus provisional/evicted slots in `narrow` — as `RefusedUnfit`).
    PendStampPublished,
    PendStampRefusedGlobal,
    PendStampRefusedRange,
    PendStampRefusedUnfit,
    /// Shadow: pending slots whose shadow stamp would hold, made again
    /// anyway; entries that came out different where any site checked the
    /// hold (pending, refresh, pure pass), by the scope kind of the stamp.
    /// Then refresh's own checks: holds, and of the mismatches its share.
    PendStampShadowHolds,
    PendStampMismatchTexture,
    PendStampMismatchStatic,
    PendStampMismatchRange,
    PendStampMismatchPool,
    PendStampRefreshHolds,
    PendStampRefreshMismatch,
    /// Pending writes left without a stamp because the pure pass owns the
    /// slot (`pure_owns`: a pool alias buffer, or a pool stamp).
    PendStampRefusedPure,
    /// Shadow: slots the pure pass wrote although a pending write's stamp
    /// would hold there, and of those, the entries that came out different.
    PendStampPureHolds,
    PendStampPureMismatch,
    /// Of the pending writes of class 0 (`hs_pend_invalidated`), the slots
    /// the pure pass owns, and of those, the ones whose entry came out as
    /// it was: what `pend_stamp_refused_pure` gives up.
    HsPendPure,
    HsPendPureSame,
    /// Of the pending writes of class 0 (`hs_pend_invalidated`), breakdown by
    /// the stamp scope kind (`resource_slot_scope` / buffer window / pool),
    /// each with the ones whose entry came out as it was.
    HsPendInvTex,
    HsPendInvTexSame,
    HsPendInvStatic,
    HsPendInvStaticSame,
    HsPendInvRange,
    HsPendInvRangeSame,
    HsPendInvPool,
    HsPendInvPoolSame,
    /// The work the indirect records of completed command buffers launch, read on the GPU
    /// after their bounds (`victory_metal::IndirectCounts`): what the title's GPU culling
    /// decided to draw. Live mesh records with work and their mesh groups, the groups of
    /// indirect dispatches, live draw records and their instances. Counted when the command
    /// buffer completes, so in the frame window of its completion.
    IndirectMeshRecords,
    IndirectMeshGroups,
    IndirectDispatchGroups,
    IndirectDrawRecords,
    IndirectDrawInstances,
    /// Of the same command buffers, every indirect dispatch record encoded
    /// (live or past its count) by whether its grid launches a group, and
    /// the same for the ray-resolve dispatches (`CS_RaytracingResolve`),
    /// which the first two leave out: an empty one costs a launch and runs
    /// nothing (the empty bins after `GenerateShaderBins`).
    IndirectDispatchRecords,
    IndirectDispatchEmpty,
    RtResolveRecords,
    RtResolveEmpty,
    /// Of the ray-resolve records: the groups the non-empty ones launch and
    /// the records whose grid the translation bounded.
    RtResolveGroups,
    RtResolveClamped,
    /// Bottom levels built or updated with a Float3 geometry whose used
    /// vertices hold a NaN, infinite or huge position (counted while the
    /// RT probe or `VICTORY_RT_GUARD_BAD_VF6` scans).
    RtBlasBadRefs,
    /// `VICTORY_RT_GPU_SANITIZE_VF6`: bad triangles (and the geometries
    /// holding one) the GPU pass found right before a bottom-level build or
    /// refit, by the frame that read the pass's records back (a frame or
    /// more after the build).
    RtGpuBadTris,
    RtGpuBadGeoms,
    /// Native RT, by the frame whose run planned them
    /// (`metal_rt_exec::AsOps`): bottom-level builds and refits and their
    /// triangles, top-level builds and refits and the refit ones'
    /// instances; bottom-level updates given as builds, by why (no
    /// source, a source without `Refit`, another shape,
    /// `VICTORY_RT_REFIT_AS_REBUILD`); updates whose source's last build
    /// was flat or kept poisoned vertices (RT probe) or came before the
    /// first 3D frame; under the probe, refits past 4x their build's box
    /// and the largest box ratio (x100, max); the longest refit chain
    /// (max) and the refits whose chain is 64 or more.
    RtBlasBuilds,
    RtBlasBuildTris,
    /// Of those, builds without `ALLOW_UPDATE` (static geometry) and their
    /// triangles.
    RtBlasStaticBuilds,
    RtBlasStaticBuildTris,
    RtBlasRefits,
    RtBlasRefitTris,
    RtTlasBuilds,
    RtTlasRefits,
    RtTlasRefitInst,
    RtUpdBuiltNosrc,
    RtUpdBuiltNorefit,
    RtUpdBuiltShape,
    RtUpdBuiltPolicy,
    RtRefitSrcFlat,
    RtRefitSrcPoison,
    RtRefitSrcPre3d,
    RtRefitBlown,
    RtRefitRatioMax,
    RtRefitChainMax,
    RtRefitChainGe64,
    /// CPU writes and copies attached to a flight for the completion worker
    /// (`metal_render::write_after`), counted under the frame profile, by
    /// kind with their bytes: timestamps, value writes into CPU-only title
    /// memory (`TitleRange::Host`), other value writes, copies.
    CwAttachTimestamp,
    CwAttachTimestampBytes,
    CwAttachHostValue,
    CwAttachHostValueBytes,
    CwAttachValue,
    CwAttachValueBytes,
    CwAttachCopy,
    CwAttachCopyBytes,
    /// The same attaches by the memory class of what they write (a copy:
    /// its destination): `Host` has no GPU reader (no window, descriptor or
    /// encoder reads it); `Direct`/`Alias`/`Guest`/`Remappable` are memory a
    /// wrapper or the pool can put on the GPU.
    CwTargetHost,
    CwTargetDirect,
    CwTargetAlias,
    CwTargetGuest,
    CwTargetRemappable,
    /// Command buffers that began with the wait on the CPU writes event
    /// (`cb_wait_cpu_writes`) split by what they waited for: only writes
    /// into `Host` memory (no GPU reader: proven not read), or at least one
    /// into GPU-reachable memory (may be read; the buffer's reads are not
    /// checked).
    CwWaitHostOnly,
    CwWaitReachable,
    /// `cb_commit_forced` by the caller that committed the open buffer
    /// early (`metal_render::ForcedBy`): at the head of a held line, a list
    /// waiting for a memory value, a CPU write, a copy or a fence signal
    /// left to the completion worker; the wait for the title's queues before a present (settle),
    /// the present, a CPU wait for an open buffer's reserved serial, a
    /// retirement boundary, a release of title memory, a reclaim, other.
    CbForcedMemoryWait,
    CbForcedHeldWrite,
    CbForcedHeldCopy,
    CbForcedHeldSignal,
    CbForcedSettle,
    CbForcedPresent,
    CbForcedWaitSerial,
    CbForcedRetire,
    CbForcedTitleRelease,
    CbForcedReclaim,
    CbForcedOther,
    /// Whether the forced commits at a held line's head were needed
    /// (`queue::ForcedLine`): a CPU write, copy or signal whose queue's
    /// newest work was in the open buffer, or not; a memory wait that
    /// passed before the commit (needless), was blocked and passed after
    /// it (unblocked), or stayed blocked by a recorded or an unrecorded
    /// producer; and for an unrecorded block, whether the committed flight
    /// had completed when the block cleared (after) or not (before).
    CbForcedLineNeeded,
    CbForcedLineNeedless,
    CbForcedValueNeedless,
    CbForcedValueUnblocked,
    CbForcedValueBlockedRecorded,
    CbForcedValueBlockedUnrecorded,
    CbForcedValueClearedAfter,
    CbForcedValueClearedBefore,
    /// The GPU-only order event: boundary waits encoded on the
    /// GPU-only order event (also in `cb_wait_boundary`); failed buffers
    /// whose boundary the recovery queue signaled. `VICTORY_METAL_CHAIN_PROBE=1`:
    /// chained buffers whose start the probe checked, those that started
    /// before the buffer they waited for ended, and those left unchecked
    /// (their buffer failed).
    CbWaitBoundaryGpu,
    OrderSignalRecovered,
    ChainProbeChecked,
    ChainProbeBad,
    OrderUnproven,
    /// `VICTORY_METAL_FEWER_CUTS` (`1`: left out; `shadow`: would be): open
    /// buffer commits at a held line's head for a memory wait that passes
    /// already.
    FewerCutsValue,
    /// Nonempty submit scratch buffers classified by capacity change.
    SubmitScratchFreshBuffers,
    SubmitScratchReusedBuffers,
    SubmitScratchGrownBuffers,
    /// Pending title slot writes in `boundary_slots` handled by the O(1)
    /// `same_binding` fast path (`safe`), fallen back to full side-table
    /// bookkeeping (`fallback`), mismatched in `VICTORY_METAL_PENDING_FAST=shadow`
    /// (`mismatch`), and whose `ViewTables` words were unchanged (`tables_skipped`).
    HsPendFastSafe,
    HsPendFastFallback,
    HsPendFastMismatch,
    HsPendTablesSkipped,
    /// Buffer descriptors answered with a guest wrapper over a range the
    /// registry resolves as `TitleRange::Alias`: pages that a section buffer
    /// (or alias wrapper) names too, so one page has two GPU names.
    GuestOverAlias,
    ViewSameHits,
    ViewSameKeyHits,
    ViewSameMisses,
    ViewSameMismatch,
    VsHitsStatic,
    VsHitsTex,
    VsHitsBuf,
    VsHitsPool,
    VsHitsBufAltSpan,
    VsMismatchStatic,
    VsMismatchTex,
    VsMismatchBuf,
    VsMismatchPool,
    VsMissUncached,
    VsMissEntry,
    VsMissView,
    VsMissPoolExcl,
    VsMissAliasesClean,
    VsMissTexEpoch,
    VsMissBufMemory,
    VsMissBufSnapshot,
    VsMissClassify,
    VsPagesAlloc,
    PurePcHits,
    PurePcNegHits,
    PurePcFills,
    PurePcMemHits,
    PurePcRestReused,
    PurePcMismatch,
    PurePcRaced,
    PureRegReads,
    PurePcRegReads,
    PureEpochScans,
    PurePcEpochScans,
    /// The descriptor `heaps` lock (`metal::heaps_lock`), timed only when it
    /// does not come at once. Threads other than metal-submit: microseconds
    /// spent waiting and the number of waits, then the wait by call site
    /// (refresh-ahead helper waits are outside the title totals).
    TitleHeapsWaitUs,
    TitleHeapsWaits,
    TitleHeapsWaitUsRecordHeap,
    TitleHeapsWaitUsViewTables,
    TitleHeapsWaitUsHalfTwin,
    TitleHeapsWaitUsMemoryRun,
    TitleHeapsWaitUsRefreshSlots,
    TitleHeapsWaitUsRetireBacking,
    TitleHeapsWaitUsRefreshAhead,
    TitleHeapsWaitUsOther,
    /// metal-submit: its own waits for `heaps`, then its hold time and holds,
    /// split into the boundary refresh, other holds inside `sync_heap`, and
    /// the rest.
    SubmitHeapsWaitUs,
    SubmitHeapsWaits,
    SubmitHeapsHoldUs,
    SubmitHeapsHolds,
    SubmitHeapsHoldUsBoundary,
    SubmitHeapsHoldUsSyncHeap,
    SubmitHeapsHoldUsOther,
    /// metal-submit's waits for `heaps` by its own site (the boundary
    /// refresh, other holds inside `sync_heap`, the rest), its longest wait
    /// (a maximum), and the wait by the site of the thread that held the
    /// lock when the wait began (`other`: unknown, or a site without its own
    /// column).
    SubmitHeapsWaitUsBoundary,
    SubmitHeapsWaitUsSyncHeap,
    SubmitHeapsWaitUsOther,
    SubmitHeapsWaitMaxUs,
    SubmitHeapsWaitUsHeldRecordHeap,
    SubmitHeapsWaitUsHeldViewTables,
    SubmitHeapsWaitUsHeldHalfTwin,
    SubmitHeapsWaitUsHeldMemoryRun,
    SubmitHeapsWaitUsHeldRefreshSlots,
    SubmitHeapsWaitUsHeldRetireBacking,
    SubmitHeapsWaitUsHeldRefreshAhead,
    SubmitHeapsWaitUsHeldOther,
    /// Holds of `heaps` by threads other than metal-submit, timed with the
    /// profile on: title threads (and the completion worker) in total, their
    /// count and longest hold (a maximum), then by call site; the
    /// refresh-ahead helper's apart, with its longest hold.
    TitleHeapsHoldUs,
    TitleHeapsHolds,
    TitleHeapsHoldMaxUs,
    TitleHeapsHoldUsRecordHeap,
    TitleHeapsHoldUsViewTables,
    TitleHeapsHoldUsHalfTwin,
    TitleHeapsHoldUsMemoryRun,
    TitleHeapsHoldUsRefreshSlots,
    TitleHeapsHoldUsRetireBacking,
    TitleHeapsHoldUsOther,
    AheadHeapsHoldUs,
    AheadHeapsHoldMaxUs,
    /// Title half twins answered from the published snapshot without the
    /// `heaps` lock (`classify_half_twin`), and lookups only the lock could
    /// answer (a slot's first twin).
    SnapshotHits,
    SnapshotFallback,
    /// `VICTORY_METAL_HS_STAGE_UNLOCKED`: pending slots that kept the record
    /// decoded before the heaps lock, slots the pre-pass did not cover, entries
    /// made before the lock, shadow comparisons of the decoded record and their
    /// mismatches, shadow entries made without the lock that differ from the
    /// locked ones (information), and the pre-pass time.
    HsuCarried,
    HsuSkipped,
    HsuWarmed,
    HsuCompared,
    HsuMismatch,
    HsuEntryDiff,
    HsuPrepassUs,
    /// `VICTORY_METAL_REMAP_KEEP` (`metal_remap_keep`; `shadow`: what `1`
    /// would have done; 0 when off): remapped textures kept in the cache, and
    /// those evicted later after all (age, byte cap, memory pressure). Kept
    /// textures checked at their next staging (`shadow`: re-made ones
    /// compared at their first). Of those, the ones with some subresource
    /// left as it was, and the ones with every subresource left as it was.
    /// Subresources left as they were, and their KiB. Subresources uploaded
    /// after the check. Skipped subresources whose staged bytes differ
    /// from the checked ones (`shadow` only; must be 0). Check µs.
    /// `shadow`: µs the re-make spent that keeping saves (make, plus the
    /// skipped share of staging). Parked KiB at each 3D present.
    RemapKeepKept,
    RemapKeepExpired,
    RemapKeepChecked,
    RemapKeepHits,
    RemapKeepWhole,
    RemapKeepBandsSkipped,
    RemapKeepSkippedKib,
    RemapKeepBandsUploaded,
    RemapKeepMismatch,
    RemapKeepCheckUs,
    RemapKeepSavedUs,
    RemapKeepParkedKib,
    /// `VICTORY_METAL_DIRECT_PIN=sole`, the name switches of a pinned range
    /// (`metal_direct_pin::take_name_switch`): open buffers committed so
    /// work naming the new name starts in a buffer of its own; switches;
    /// those that met a flight or an open buffer which may still name the
    /// old name (live); of the live ones, those the GPU chain orders (the
    /// next buffer waits on the GPU for the end of the one before, no CPU
    /// wait) and those the submit thread waited for (no chain).
    CbForcedNameSwitch,
    NameSwitches,
    NameSwitchLive,
    NameSwitchChained,
    NameSwitchWaited,
    /// `sole`: recorded command arguments (buffers and roots) holding a
    /// chunk wrapper a pin's make took away, rebound to the pin at
    /// submission (`refresh_guest_ops`).
    NameSwitchRebound,
    /// `sole`: stale recorded arguments inside a live pin that keep their
    /// old chunk wrapper (not resolved again). Must stay 0.
    NameSwitchUnbound,
    /// `VICTORY_METAL_PLAN_CENSUS=1` (`metal_plan_scratch`), ns per frame:
    /// `submit_op_plan`'s merge plan, of which the draws' merge facts and
    /// the read-only run plan, its barrier plan, and the planned op lists.
    PlanCensusMergeNs,
    PlanCensusDrawsNs,
    PlanCensusEncloseNs,
    PlanCensusBarriersNs,
    PlanCensusRefsNs,
    /// `submit_deferred_plan`'s input: slot references and non-empty
    /// groups (one per op) before deduplication.
    PlanCensusDeferredSlots,
    PlanCensusDeferredGroups,
    /// Parts of `submit_setup_other`, ns: the reclaim commit of the open
    /// buffer, late upgrades, sampled CPU textures, the view snapshot, a
    /// new command buffer, the autorelease pool, the two ring locks. Every
    /// census timer counts only its enclosing stage's own time: commits
    /// and other nested stages inside it are charged to them, not here.
    PlanCensusFlushOpenNs,
    PlanCensusLateUpgradesNs,
    PlanCensusSampledCpuNs,
    PlanCensusViewHeapsNs,
    PlanCensusNewCbNs,
    PlanCensusPoolNs,
    PlanCensusRingLockNs,
    /// View snapshots rebuilt by `view_heaps` under its own heaps lock, and
    /// those the boundary rebuilt under its lock
    /// (`VICTORY_METAL_PLAN_SCRATCH_FAST`); counted with the census only.
    ViewSnapshotRebuilds,
    ViewSnapshotPrebuilt,
    /// `VICTORY_METAL_PLAN_CENSUS=1`, ns per frame: the rest of the merge
    /// plan (W12-148): clear ordering, value-write deferral, pass hoisting,
    /// the image-writer gap census (`same_att_v2_writer_head_*`), and the
    /// planned op list.
    PlanCensusClearOrderNs,
    PlanCensusDeferNs,
    PlanCensusHoistNs,
    PlanCensusWriterGapsNs,
    PlanCensusCollectNs,
    /// #5918 `VICTORY_METAL_STALE_SLOTS` (on the line only with the lever
    /// on, `metal_stale_slots::Census`): ordinary slots the plans named,
    /// refreshed as stale, left out as clean (or would be, `shadow`), clean
    /// ones the shadow refresh changed, bits cleared after the writes, held
    /// slots under a narrower scope, era moves, clear bits whose stamp moved
    /// unmarked, slots refreshed after a token move, boundaries bypassed.
    StaleSlotsNamed,
    StaleSlotsStale,
    StaleSlotsSkipped,
    StaleSlotsShadowMismatch,
    StaleSlotsCleared,
    StaleSlotsUnscoped,
    StaleSlotsEraMoves,
    StaleSlotsRevCaught,
    StaleSlotsCatchUp,
    StaleSlotsBypass,
    /// `VICTORY_METAL_STAGE_FENCE_FRAGMENT` (on the line only when set):
    /// render encoders on a fence chain the solver looked at. A ceiling of
    /// the compute->render waits: their predecessor may be a render, blit
    /// or helper encoder too, and the chain may elide the wait,
    StageFenceFencedPasses,
    /// those the solver narrowed with the oracle's assent,
    StageFenceEligible,
    /// those whose waits did skip the pre-fragment stages (`1`),
    StageFenceNarrowed,
    /// refusals: indirect arguments, unknown footprint (alias), a later
    /// merged subpass, vertex or index fetch,
    StageFenceRefusedIndirect,
    StageFenceRefusedAlias,
    StageFenceRefusedMerge,
    StageFenceRefusedVertexRead,
    /// and narrowings the oracle refused (each also warns).
    StageFenceMismatch,
    /// L1c `VICTORY_METAL_ORDINARY_VIEW_SAME` (on the line only when set,
    /// `metal_view_same::OrdinaryCounts`): deferred ordinary slots the
    /// view-same predictor looked at, its hits (`shadow`: predicted), those
    /// under another record key, on a pool guard, on a texture and a direct
    /// buffer guard, predicted hits the full
    /// write disagreed with, misses by reason, and slots the boundary's
    /// pending phase had written.
    OrdinaryViewSameChecked,
    OrdinaryViewSameHits,
    OrdinaryViewSameHitsRekey,
    OrdinaryViewSamePoolHits,
    OrdinaryViewSameHitsTexture,
    OrdinaryViewSameHitsBuffer,
    OrdinaryViewSameMismatch,
    OrdinaryViewSameMissUncached,
    OrdinaryViewSameMissEntry,
    OrdinaryViewSameMissView,
    OrdinaryViewSameMissPoolExcluded,
    OrdinaryViewSameMissAliasesClean,
    OrdinaryViewSameMissTexEpoch,
    OrdinaryViewSameMissBufMemory,
    OrdinaryViewSameMissBufSnapshot,
    OrdinaryViewSameMissClassify,
    OrdinaryViewSameAfterPending,
    /// Depth UAV planes made (`DepthUavPlane::new`: a Private texture
    /// outside the heaps and a residency commit each).
    DepthUavPlanesMade,
    /// Depth UAV planes a dropped texture took with it to retirement.
    DepthUavPlanesDropped,
    /// Retired poolable textures the reuse pool released for carrying
    /// depth UAV planes (`metal_retire::ReuseIntake::DepthPlanes`).
    DepthUavReuseBlocked,
    /// O1: metal-submit's `submit_heaps_wait_us_other`, again by its own
    /// site and by whether the V3 intent window was open (each wait once
    /// in each split, so every split sums to `other`), then the waits in
    /// the same splits. At the end of the line.
    SubmitHeapsWaitUsOtherRecordHeap,
    SubmitHeapsWaitUsOtherViewTables,
    SubmitHeapsWaitUsOtherHalfTwin,
    SubmitHeapsWaitUsOtherMemoryRun,
    SubmitHeapsWaitUsOtherRefreshSlots,
    SubmitHeapsWaitUsOtherRetireBacking,
    SubmitHeapsWaitUsOtherOther,
    SubmitHeapsWaitUsOtherInIntent,
    SubmitHeapsWaitUsOtherAfterIntent,
    SubmitHeapsWaitsOtherRecordHeap,
    SubmitHeapsWaitsOtherViewTables,
    SubmitHeapsWaitsOtherHalfTwin,
    SubmitHeapsWaitsOtherMemoryRun,
    SubmitHeapsWaitsOtherRefreshSlots,
    SubmitHeapsWaitsOtherRetireBacking,
    SubmitHeapsWaitsOtherOther,
    SubmitHeapsWaitsOtherInIntent,
    SubmitHeapsWaitsOtherAfterIntent,
    /// E1, from the same indirect translations as `IndirectMeshRecords`:
    /// live mesh records the title wrote as `(x, 0, 0)` with `x > 0` (y or
    /// z zero; Metal launches no group unless `VICTORY_METAL_MESH_ZERO_AXIS`)
    /// and with y or z past 1; for live draw records (not rectangles), the
    /// most instances one asked for and the most vertices times instances
    /// (maxima), and the records past 2^20 instances or 2^26 vertices
    /// times instances that draw nothing. Then the indirect draws Metal
    /// reads untranslated from the title's buffer, which none of the above
    /// sees (counted on the CPU as encoded). At the end of the line.
    IndirectMeshZeroAxis,
    IndirectMesh3d,
    IndirectInstMax,
    IndirectVertsInstMax,
    IndirectInstDropped,
    IndirectDrawUntranslated,
}
const COUNTERS: usize = 455;

/// O1: metal-submit's own `heaps` call site for a wait outside the
/// boundary and `sync_heap` (`heaps_lock::HeapsSite` without those two).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OtherWaitSite { RecordHeap, ViewTables, HalfTwin, MemoryRun, RefreshSlots, RetireBacking, Other }

/// metal-submit waited `us` for `heaps` outside the boundary and
/// `sync_heap`: `submit_heaps_wait_us_other`, then once by `site` and once
/// by the V3 intent window (`in_intent`), each with one wait.
pub(crate) fn charge_other_wait(site: OtherWaitSite, in_intent: bool, us: u64, mut count: impl FnMut(Counter, u64)) {
    use Counter as C;
    count(C::SubmitHeapsWaitUsOther, us);
    let by_site = match site {
        OtherWaitSite::RecordHeap => (C::SubmitHeapsWaitUsOtherRecordHeap, C::SubmitHeapsWaitsOtherRecordHeap),
        OtherWaitSite::ViewTables => (C::SubmitHeapsWaitUsOtherViewTables, C::SubmitHeapsWaitsOtherViewTables),
        OtherWaitSite::HalfTwin => (C::SubmitHeapsWaitUsOtherHalfTwin, C::SubmitHeapsWaitsOtherHalfTwin),
        OtherWaitSite::MemoryRun => (C::SubmitHeapsWaitUsOtherMemoryRun, C::SubmitHeapsWaitsOtherMemoryRun),
        OtherWaitSite::RefreshSlots => (C::SubmitHeapsWaitUsOtherRefreshSlots, C::SubmitHeapsWaitsOtherRefreshSlots),
        OtherWaitSite::RetireBacking => (C::SubmitHeapsWaitUsOtherRetireBacking, C::SubmitHeapsWaitsOtherRetireBacking),
        OtherWaitSite::Other => (C::SubmitHeapsWaitUsOtherOther, C::SubmitHeapsWaitsOtherOther),
    };
    let window = if in_intent {
        (C::SubmitHeapsWaitUsOtherInIntent, C::SubmitHeapsWaitsOtherInIntent)
    } else {
        (C::SubmitHeapsWaitUsOtherAfterIntent, C::SubmitHeapsWaitsOtherAfterIntent)
    };
    for (wait_us, waits) in [by_site, window] {
        count(wait_us, us);
        count(waits, 1);
    }
}

impl Counter {
    const ALL: [Self; COUNTERS] = [
        Self::Draws,
        Self::RectDraws,
        Self::MeshDraws,
        Self::Dispatches,
        Self::CbSplits,
        Self::FramegenPresents,
        Self::StagingWaits,
        Self::PresentDrains,
        Self::CpuCopyDrains,
        Self::VramDrains,
        Self::WrappedEvictions,
        Self::GuestWraps,
        Self::GuestWrapBytes,
        Self::GuestRewraps,
        Self::GuestHoleFallback,
        Self::GuestSubmitNulls,
        Self::GuestRemapDefers,
        Self::GuestSubmitKept,
        Self::GuestContendedFallback,
        Self::DepthToNativeCopies,
        Self::DepthToShadowCopies,
        Self::DepthToNativeBlitBytes,
        Self::DepthToShadowBlitBytes,
        Self::DepthStencilBlitBytes,
        Self::DepthNonzeroMipBlitBytes,
        Self::DepthMarksResolved,
        Self::DepthMarksFallback,
        Self::DepthMarksDeferred,
        Self::DepthFallbackCopies,
        Self::DepthFallbackBytes,
        Self::DepthUavExits,
        Self::CsMultiEncoders,
        Self::CsConcurrentEncoders,
        Self::CsConcurrentUnbarriered,
        Self::CcsHazardDispatches,
        Self::CcsHazardConcurrent,
        Self::CcsHazardBarriers,
        Self::CcsHazardUnknown,
        Self::ParticleBatchElided,
        Self::CsSerialNotOnly,
        Self::CsSerialSkipped,
        Self::CsListBoundaryBarriers,
        Self::GuestSubmitDraws,
        Self::GuestSubmitMeshDraws,
        Self::TextureRetryQueued,
        Self::TextureRetryFilled,
        Self::TextureRetryDropped,
        Self::SubmitWakePush,
        Self::SubmitWakeNudge,
        Self::SubmitWakeCompletion,
        Self::SubmitWakeDeadline,
        Self::SubmitWakePoll,
        Self::SubmitWakeSafety,
        Self::SubmitWakeSafetyMoved,
        Self::SubmitBlockedSleeps,
        Self::SubmitBlockedUs,
        Self::SubmitBlockValueRecorded,
        Self::SubmitBlockValueRecordedUs,
        Self::SubmitBlockValueUnrecorded,
        Self::SubmitBlockValueUnrecordedUs,
        Self::SubmitBlockWriteTimestamp,
        Self::SubmitBlockWriteTimestampUs,
        Self::SubmitBlockWriteValue,
        Self::SubmitBlockWriteValueUs,
        Self::SubmitBlockCopy,
        Self::SubmitBlockCopyUs,
        Self::SubmitBlockFence,
        Self::SubmitBlockFenceUs,
        Self::SubmitPassFence,
        Self::SubmitPassTimestamp,
        Self::CompletionWakes,
        Self::CompletionWakeUs,
        Self::SubmitWakeLatencyUs,
        Self::HostValuesDeferred,
        Self::HostValueWaits,
        Self::HostValueWaitUs,
        Self::IndirectHelpers,
        Self::IndirectCalls,
        Self::IndirectRecords,
        Self::IndirectBatchedRuns,
        Self::IndirectBatchedCalls,
        Self::IndirectBreakDispatch,
        Self::IndirectBreakChunk,
        Self::IndirectBreakTable,
        Self::IndirectBreakAddress,
        Self::IndirectIntervalHoisted,
        Self::IndirectIntervalSites,
        Self::IndirectIntervalOverlap,
        Self::IndirectIntervalUnknown,
        Self::IndirectAccessHoisted,
        Self::XlateRollingSites,
        Self::XlateRollingJoined,
        Self::XlateRollingSavedSites,
        Self::XlateRollingSavedBarriers,
        Self::XlatePasses,
        Self::XlateBarriers,
        Self::XlateBatches,
        Self::XlateBatchCalls,
        Self::XlateWouldMerge,
        Self::XlateSplitBoundary,
        Self::XlateSplitUnknown,
        Self::XlateSplitWriter,
        Self::XlateShadowConflicts,
        Self::RtXlateWouldMerge,
        Self::RtXlateBatched,
        Self::RtXlateSavedPasses,
        Self::CbCommits,
        Self::CbCommitAge,
        Self::CbCommitFull,
        Self::CbCommitForced,
        Self::CbCommitOther,
        Self::CbEncoders,
        Self::CbEncodersMax,
        Self::CbWaitBoundary,
        Self::CbWaitCpuWrites,
        Self::CbWaitElided,
        Self::EncodeThreadBatches,
        Self::EncodeThreadBusyUs,
        Self::EncodeThreadWaits,
        Self::EncodeThreadWaitUs,
        Self::EncodeThreadFullWaits,
        Self::EncodeThreadDepthMax,
        Self::HsEvictIdleUs,
        Self::HsEvictRemappedUs,
        Self::HsLockUs,
        Self::HsPinUs,
        Self::HsPendingUs,
        Self::HsPendingSlots,
        Self::HsAliasesUs,
        Self::HsEvictedUs,
        Self::HsDrainsUs,
        Self::HsCalls,
        Self::HsHeaps,
        Self::HsRecordedUs,
        Self::HsRecordedTextures,
        Self::HsPendingHeld,
        Self::HsPendingSame,
        Self::HsAliasCells,
        Self::HsAliasSame,
        Self::HsProvisionalCells,
        Self::HsProvisionalSame,
        Self::HsEvictedCells,
        Self::HsEvictedSame,
        Self::TexStageCalls,
        Self::TexStageUs,
        Self::TexStageUnchanged,
        Self::TexStageHashedKib,
        Self::TexStageHashUs,
        Self::TexStageHashedKibComparable,
        Self::HsPendInvalidated,
        Self::HsPendInvalidatedSame,
        Self::HsPendOtherKey,
        Self::HsPendOtherKeySame,
        Self::HsPendGlobal,
        Self::HsPendGlobalSame,
        Self::HsPendScoped,
        Self::HsPendScopedSame,
        Self::HsEpochMoves,
        Self::HsProvTokens,
        Self::HsProvSkip,
        Self::HsProvMismatch,
        Self::HsProvSkipNull,
        Self::HsProvStaged,
        Self::PendStampPublished,
        Self::PendStampRefusedGlobal,
        Self::PendStampRefusedRange,
        Self::PendStampRefusedUnfit,
        Self::PendStampShadowHolds,
        Self::PendStampMismatchTexture,
        Self::PendStampMismatchStatic,
        Self::PendStampMismatchRange,
        Self::PendStampMismatchPool,
        Self::PendStampRefreshHolds,
        Self::PendStampRefreshMismatch,
        Self::PendStampRefusedPure,
        Self::PendStampPureHolds,
        Self::PendStampPureMismatch,
        Self::HsPendPure,
        Self::HsPendPureSame,
        Self::HsPendInvTex,
        Self::HsPendInvTexSame,
        Self::HsPendInvStatic,
        Self::HsPendInvStaticSame,
        Self::HsPendInvRange,
        Self::HsPendInvRangeSame,
        Self::HsPendInvPool,
        Self::HsPendInvPoolSame,
        Self::IndirectMeshRecords,
        Self::IndirectMeshGroups,
        Self::IndirectDispatchGroups,
        Self::IndirectDrawRecords,
        Self::IndirectDrawInstances,
        Self::IndirectDispatchRecords,
        Self::IndirectDispatchEmpty,
        Self::RtResolveRecords,
        Self::RtResolveEmpty,
        Self::RtResolveGroups,
        Self::RtResolveClamped,
        Self::RtBlasBadRefs,
        Self::RtGpuBadTris,
        Self::RtGpuBadGeoms,
        Self::RtBlasBuilds,
        Self::RtBlasBuildTris,
        Self::RtBlasStaticBuilds,
        Self::RtBlasStaticBuildTris,
        Self::RtBlasRefits,
        Self::RtBlasRefitTris,
        Self::RtTlasBuilds,
        Self::RtTlasRefits,
        Self::RtTlasRefitInst,
        Self::RtUpdBuiltNosrc,
        Self::RtUpdBuiltNorefit,
        Self::RtUpdBuiltShape,
        Self::RtUpdBuiltPolicy,
        Self::RtRefitSrcFlat,
        Self::RtRefitSrcPoison,
        Self::RtRefitSrcPre3d,
        Self::RtRefitBlown,
        Self::RtRefitRatioMax,
        Self::RtRefitChainMax,
        Self::RtRefitChainGe64,
        Self::CwAttachTimestamp,
        Self::CwAttachTimestampBytes,
        Self::CwAttachHostValue,
        Self::CwAttachHostValueBytes,
        Self::CwAttachValue,
        Self::CwAttachValueBytes,
        Self::CwAttachCopy,
        Self::CwAttachCopyBytes,
        Self::CwTargetHost,
        Self::CwTargetDirect,
        Self::CwTargetAlias,
        Self::CwTargetGuest,
        Self::CwTargetRemappable,
        Self::CwWaitHostOnly,
        Self::CwWaitReachable,
        Self::CbForcedMemoryWait,
        Self::CbForcedHeldWrite,
        Self::CbForcedHeldCopy,
        Self::CbForcedHeldSignal,
        Self::CbForcedSettle,
        Self::CbForcedPresent,
        Self::CbForcedWaitSerial,
        Self::CbForcedRetire,
        Self::CbForcedTitleRelease,
        Self::CbForcedReclaim,
        Self::CbForcedOther,
        Self::CbForcedLineNeeded,
        Self::CbForcedLineNeedless,
        Self::CbForcedValueNeedless,
        Self::CbForcedValueUnblocked,
        Self::CbForcedValueBlockedRecorded,
        Self::CbForcedValueBlockedUnrecorded,
        Self::CbForcedValueClearedAfter,
        Self::CbForcedValueClearedBefore,
        Self::CbWaitBoundaryGpu,
        Self::OrderSignalRecovered,
        Self::ChainProbeChecked,
        Self::ChainProbeBad,
        Self::OrderUnproven,
        Self::FewerCutsValue,
        Self::SubmitScratchFreshBuffers,
        Self::SubmitScratchReusedBuffers,
        Self::SubmitScratchGrownBuffers,
        Self::HsPendFastSafe,
        Self::HsPendFastFallback,
        Self::HsPendFastMismatch,
        Self::HsPendTablesSkipped,
        Self::GuestOverAlias,
        Self::ViewSameHits,
        Self::ViewSameKeyHits,
        Self::ViewSameMisses,
        Self::ViewSameMismatch,
        Self::VsHitsStatic,
        Self::VsHitsTex,
        Self::VsHitsBuf,
        Self::VsHitsPool,
        Self::VsHitsBufAltSpan,
        Self::VsMismatchStatic,
        Self::VsMismatchTex,
        Self::VsMismatchBuf,
        Self::VsMismatchPool,
        Self::VsMissUncached,
        Self::VsMissEntry,
        Self::VsMissView,
        Self::VsMissPoolExcl,
        Self::VsMissAliasesClean,
        Self::VsMissTexEpoch,
        Self::VsMissBufMemory,
        Self::VsMissBufSnapshot,
        Self::VsMissClassify,
        Self::VsPagesAlloc,
        Self::PurePcHits,
        Self::PurePcNegHits,
        Self::PurePcFills,
        Self::PurePcMemHits,
        Self::PurePcRestReused,
        Self::PurePcMismatch,
        Self::PurePcRaced,
        Self::PureRegReads,
        Self::PurePcRegReads,
        Self::PureEpochScans,
        Self::PurePcEpochScans,
        Self::TitleHeapsWaitUs,
        Self::TitleHeapsWaits,
        Self::TitleHeapsWaitUsRecordHeap,
        Self::TitleHeapsWaitUsViewTables,
        Self::TitleHeapsWaitUsHalfTwin,
        Self::TitleHeapsWaitUsMemoryRun,
        Self::TitleHeapsWaitUsRefreshSlots,
        Self::TitleHeapsWaitUsRetireBacking,
        Self::TitleHeapsWaitUsRefreshAhead,
        Self::TitleHeapsWaitUsOther,
        Self::SubmitHeapsWaitUs,
        Self::SubmitHeapsWaits,
        Self::SubmitHeapsHoldUs,
        Self::SubmitHeapsHolds,
        Self::SubmitHeapsHoldUsBoundary,
        Self::SubmitHeapsHoldUsSyncHeap,
        Self::SubmitHeapsHoldUsOther,
        Self::SubmitHeapsWaitUsBoundary,
        Self::SubmitHeapsWaitUsSyncHeap,
        Self::SubmitHeapsWaitUsOther,
        Self::SubmitHeapsWaitMaxUs,
        Self::SubmitHeapsWaitUsHeldRecordHeap,
        Self::SubmitHeapsWaitUsHeldViewTables,
        Self::SubmitHeapsWaitUsHeldHalfTwin,
        Self::SubmitHeapsWaitUsHeldMemoryRun,
        Self::SubmitHeapsWaitUsHeldRefreshSlots,
        Self::SubmitHeapsWaitUsHeldRetireBacking,
        Self::SubmitHeapsWaitUsHeldRefreshAhead,
        Self::SubmitHeapsWaitUsHeldOther,
        Self::TitleHeapsHoldUs,
        Self::TitleHeapsHolds,
        Self::TitleHeapsHoldMaxUs,
        Self::TitleHeapsHoldUsRecordHeap,
        Self::TitleHeapsHoldUsViewTables,
        Self::TitleHeapsHoldUsHalfTwin,
        Self::TitleHeapsHoldUsMemoryRun,
        Self::TitleHeapsHoldUsRefreshSlots,
        Self::TitleHeapsHoldUsRetireBacking,
        Self::TitleHeapsHoldUsOther,
        Self::AheadHeapsHoldUs,
        Self::AheadHeapsHoldMaxUs,
        Self::SnapshotHits,
        Self::SnapshotFallback,
        Self::HsuCarried,
        Self::HsuSkipped,
        Self::HsuWarmed,
        Self::HsuCompared,
        Self::HsuMismatch,
        Self::HsuEntryDiff,
        Self::HsuPrepassUs,
        Self::RemapKeepKept,
        Self::RemapKeepExpired,
        Self::RemapKeepChecked,
        Self::RemapKeepHits,
        Self::RemapKeepWhole,
        Self::RemapKeepBandsSkipped,
        Self::RemapKeepSkippedKib,
        Self::RemapKeepBandsUploaded,
        Self::RemapKeepMismatch,
        Self::RemapKeepCheckUs,
        Self::RemapKeepSavedUs,
        Self::RemapKeepParkedKib,
        Self::CbForcedNameSwitch,
        Self::NameSwitches,
        Self::NameSwitchLive,
        Self::NameSwitchChained,
        Self::NameSwitchWaited,
        Self::NameSwitchRebound,
        Self::NameSwitchUnbound,
        Self::PlanCensusMergeNs,
        Self::PlanCensusDrawsNs,
        Self::PlanCensusEncloseNs,
        Self::PlanCensusBarriersNs,
        Self::PlanCensusRefsNs,
        Self::PlanCensusDeferredSlots,
        Self::PlanCensusDeferredGroups,
        Self::PlanCensusFlushOpenNs,
        Self::PlanCensusLateUpgradesNs,
        Self::PlanCensusSampledCpuNs,
        Self::PlanCensusViewHeapsNs,
        Self::PlanCensusNewCbNs,
        Self::PlanCensusPoolNs,
        Self::PlanCensusRingLockNs,
        Self::ViewSnapshotRebuilds,
        Self::ViewSnapshotPrebuilt,
        Self::PlanCensusClearOrderNs,
        Self::PlanCensusDeferNs,
        Self::PlanCensusHoistNs,
        Self::PlanCensusWriterGapsNs,
        Self::PlanCensusCollectNs,
        Self::StaleSlotsNamed,
        Self::StaleSlotsStale,
        Self::StaleSlotsSkipped,
        Self::StaleSlotsShadowMismatch,
        Self::StaleSlotsCleared,
        Self::StaleSlotsUnscoped,
        Self::StaleSlotsEraMoves,
        Self::StaleSlotsRevCaught,
        Self::StaleSlotsCatchUp,
        Self::StaleSlotsBypass,
        Self::StageFenceFencedPasses,
        Self::StageFenceEligible,
        Self::StageFenceNarrowed,
        Self::StageFenceRefusedIndirect,
        Self::StageFenceRefusedAlias,
        Self::StageFenceRefusedMerge,
        Self::StageFenceRefusedVertexRead,
        Self::StageFenceMismatch,
        Self::OrdinaryViewSameChecked,
        Self::OrdinaryViewSameHits,
        Self::OrdinaryViewSameHitsRekey,
        Self::OrdinaryViewSamePoolHits,
        Self::OrdinaryViewSameHitsTexture,
        Self::OrdinaryViewSameHitsBuffer,
        Self::OrdinaryViewSameMismatch,
        Self::OrdinaryViewSameMissUncached,
        Self::OrdinaryViewSameMissEntry,
        Self::OrdinaryViewSameMissView,
        Self::OrdinaryViewSameMissPoolExcluded,
        Self::OrdinaryViewSameMissAliasesClean,
        Self::OrdinaryViewSameMissTexEpoch,
        Self::OrdinaryViewSameMissBufMemory,
        Self::OrdinaryViewSameMissBufSnapshot,
        Self::OrdinaryViewSameMissClassify,
        Self::OrdinaryViewSameAfterPending,
        Self::DepthUavPlanesMade,
        Self::DepthUavPlanesDropped,
        Self::DepthUavReuseBlocked,
        Self::SubmitHeapsWaitUsOtherRecordHeap,
        Self::SubmitHeapsWaitUsOtherViewTables,
        Self::SubmitHeapsWaitUsOtherHalfTwin,
        Self::SubmitHeapsWaitUsOtherMemoryRun,
        Self::SubmitHeapsWaitUsOtherRefreshSlots,
        Self::SubmitHeapsWaitUsOtherRetireBacking,
        Self::SubmitHeapsWaitUsOtherOther,
        Self::SubmitHeapsWaitUsOtherInIntent,
        Self::SubmitHeapsWaitUsOtherAfterIntent,
        Self::SubmitHeapsWaitsOtherRecordHeap,
        Self::SubmitHeapsWaitsOtherViewTables,
        Self::SubmitHeapsWaitsOtherHalfTwin,
        Self::SubmitHeapsWaitsOtherMemoryRun,
        Self::SubmitHeapsWaitsOtherRefreshSlots,
        Self::SubmitHeapsWaitsOtherRetireBacking,
        Self::SubmitHeapsWaitsOtherOther,
        Self::SubmitHeapsWaitsOtherInIntent,
        Self::SubmitHeapsWaitsOtherAfterIntent,
        Self::IndirectMeshZeroAxis,
        Self::IndirectMesh3d,
        Self::IndirectInstMax,
        Self::IndirectVertsInstMax,
        Self::IndirectInstDropped,
        Self::IndirectDrawUntranslated,
    ];

    /// A maximum over the frame (kept with `fetch_max`), not a sum.
    /// `VICTORY_METAL_PLAN_CENSUS` counters: neither taken nor written to
    /// the line with the census off, so no window shows zeros it never measured.
    fn is_census(self) -> bool {
        matches!(self, Self::PlanCensusMergeNs | Self::PlanCensusDrawsNs | Self::PlanCensusEncloseNs
            | Self::PlanCensusBarriersNs | Self::PlanCensusRefsNs | Self::PlanCensusDeferredSlots
            | Self::PlanCensusDeferredGroups | Self::PlanCensusFlushOpenNs | Self::PlanCensusLateUpgradesNs
            | Self::PlanCensusSampledCpuNs | Self::PlanCensusViewHeapsNs | Self::PlanCensusNewCbNs
            | Self::PlanCensusPoolNs | Self::PlanCensusRingLockNs | Self::ViewSnapshotRebuilds
            | Self::ViewSnapshotPrebuilt | Self::PlanCensusClearOrderNs | Self::PlanCensusDeferNs
            | Self::PlanCensusHoistNs | Self::PlanCensusWriterGapsNs | Self::PlanCensusCollectNs)
    }

    /// #5918: written to the line only with `VICTORY_METAL_STALE_SLOTS` on.
    fn is_stale_slots(self) -> bool {
        matches!(self, Self::StaleSlotsNamed | Self::StaleSlotsStale | Self::StaleSlotsSkipped | Self::StaleSlotsShadowMismatch | Self::StaleSlotsCleared | Self::StaleSlotsUnscoped | Self::StaleSlotsEraMoves | Self::StaleSlotsRevCaught | Self::StaleSlotsCatchUp | Self::StaleSlotsBypass)
    }

    /// `VICTORY_METAL_STAGE_FENCE_FRAGMENT` counters: on the line only with
    /// the switch set, so the line of the default run stays the base's.
    fn is_stage_fence(self) -> bool {
        matches!(self, Self::StageFenceFencedPasses | Self::StageFenceEligible | Self::StageFenceNarrowed
            | Self::StageFenceRefusedIndirect | Self::StageFenceRefusedAlias | Self::StageFenceRefusedMerge
            | Self::StageFenceRefusedVertexRead | Self::StageFenceMismatch)
    }

    /// L1c: written to the line only with `VICTORY_METAL_ORDINARY_VIEW_SAME` set.
    fn is_ordinary_view_same(self) -> bool {
        (Self::OrdinaryViewSameChecked as usize..=Self::OrdinaryViewSameAfterPending as usize).contains(&(self as usize))
    }

    /// Written after `record_max_thread_ms`, at the end of the line, so
    /// every older column keeps its place.
    fn is_tail(self) -> bool {
        (Self::DepthUavPlanesMade as usize..=Self::IndirectDrawUntranslated as usize).contains(&(self as usize))
    }

    fn is_max(self) -> bool {
        matches!(
            self,
            Self::CbEncodersMax
                | Self::SubmitHeapsWaitMaxUs
                | Self::TitleHeapsHoldMaxUs
                | Self::AheadHeapsHoldMaxUs
                | Self::RtRefitRatioMax
                | Self::RtRefitChainMax
                | Self::IndirectInstMax
                | Self::IndirectVertsInstMax
        )
    }

    fn key(self) -> &'static str {
        match self {
            Self::Draws => "draws",
            Self::RectDraws => "rect_draws",
            Self::MeshDraws => "mesh_draws",
            Self::Dispatches => "dispatches",
            Self::CbSplits => "cb_splits",
            Self::FramegenPresents => "framegen_presents",
            Self::StagingWaits => "staging_waits",
            Self::PresentDrains => "present_drains",
            Self::CpuCopyDrains => "cpu_copy_drains",
            Self::VramDrains => "vram_drains",
            Self::WrappedEvictions => "wrapped_evictions",
            Self::GuestWraps => "guest_wraps",
            Self::GuestWrapBytes => "guest_wrap_bytes",
            Self::GuestRewraps => "guest_rewraps",
            Self::GuestHoleFallback => "guest_hole_fallback",
            Self::GuestSubmitNulls => "guest_submit_nulls",
            Self::GuestRemapDefers => "guest_remap_defers",
            Self::GuestSubmitKept => "guest_submit_kept",
            Self::GuestContendedFallback => "guest_contended_fallback",
            Self::DepthToNativeCopies => "depth_to_native_copies",
            Self::DepthToShadowCopies => "depth_to_shadow_copies",
            Self::DepthToNativeBlitBytes => "depth_to_native_blit_bytes",
            Self::DepthToShadowBlitBytes => "depth_to_shadow_blit_bytes",
            Self::DepthStencilBlitBytes => "depth_stencil_blit_bytes",
            Self::DepthNonzeroMipBlitBytes => "depth_nonzero_mip_blit_bytes",
            Self::DepthMarksResolved => "depth_marks_resolved",
            Self::DepthMarksFallback => "depth_marks_fallback",
            Self::DepthMarksDeferred => "depth_marks_deferred",
            Self::DepthFallbackCopies => "depth_fallback_copies",
            Self::DepthFallbackBytes => "depth_fallback_bytes",
            Self::DepthUavExits => "depth_uav_exits",
            Self::CsMultiEncoders => "cs_multi_encoders",
            Self::CsConcurrentEncoders => "cs_concurrent_encoders",
            Self::CsConcurrentUnbarriered => "cs_concurrent_unbarriered",
            Self::CcsHazardDispatches => "ccs_hazard_dispatches",
            Self::CcsHazardConcurrent => "ccs_hazard_concurrent",
            Self::CcsHazardBarriers => "ccs_hazard_barriers",
            Self::CcsHazardUnknown => "ccs_hazard_unknown",
            Self::ParticleBatchElided => "particle_batch_elided",
            Self::CsSerialNotOnly => "cs_serial_not_only",
            Self::CsSerialSkipped => "cs_serial_skipped",
            Self::CsListBoundaryBarriers => "cs_list_boundary_barriers",
            Self::GuestSubmitDraws => "guest_submit_draws",
            Self::GuestSubmitMeshDraws => "guest_submit_mesh_draws",
            Self::TextureRetryQueued => "texture_retry_queued",
            Self::TextureRetryFilled => "texture_retry_filled",
            Self::TextureRetryDropped => "texture_retry_dropped",
            Self::SubmitWakePush => "submit_wake_push",
            Self::SubmitWakeNudge => "submit_wake_nudge",
            Self::SubmitWakeCompletion => "submit_wake_completion",
            Self::SubmitWakeDeadline => "submit_wake_deadline",
            Self::SubmitWakePoll => "submit_wake_poll",
            Self::SubmitWakeSafety => "submit_wake_safety",
            Self::SubmitWakeSafetyMoved => "submit_wake_safety_moved",
            Self::SubmitBlockedSleeps => "submit_blocked_sleeps",
            Self::SubmitBlockedUs => "submit_blocked_us",
            Self::SubmitBlockValueRecorded => "submit_block_value_recorded",
            Self::SubmitBlockValueRecordedUs => "submit_block_value_recorded_us",
            Self::SubmitBlockValueUnrecorded => "submit_block_value_unrecorded",
            Self::SubmitBlockValueUnrecordedUs => "submit_block_value_unrecorded_us",
            Self::SubmitBlockWriteTimestamp => "submit_block_write_timestamp",
            Self::SubmitBlockWriteTimestampUs => "submit_block_write_timestamp_us",
            Self::SubmitBlockWriteValue => "submit_block_write_value",
            Self::SubmitBlockWriteValueUs => "submit_block_write_value_us",
            Self::SubmitBlockCopy => "submit_block_copy",
            Self::SubmitBlockCopyUs => "submit_block_copy_us",
            Self::SubmitBlockFence => "submit_block_fence",
            Self::SubmitBlockFenceUs => "submit_block_fence_us",
            Self::SubmitPassFence => "submit_pass_fence",
            Self::SubmitPassTimestamp => "submit_pass_timestamp",
            Self::CompletionWakes => "completion_wakes",
            Self::CompletionWakeUs => "completion_wake_us",
            Self::SubmitWakeLatencyUs => "submit_wake_latency_us",
            Self::HostValuesDeferred => "host_values_deferred",
            Self::HostValueWaits => "host_value_waits",
            Self::HostValueWaitUs => "host_value_wait_us",
            Self::IndirectHelpers => "indirect_helpers",
            Self::IndirectCalls => "indirect_calls",
            Self::IndirectRecords => "indirect_records",
            Self::IndirectBatchedRuns => "indirect_batched_runs",
            Self::IndirectBatchedCalls => "indirect_batched_calls",
            Self::IndirectBreakDispatch => "indirect_break_dispatch",
            Self::IndirectBreakChunk => "indirect_break_chunk",
            Self::IndirectBreakTable => "indirect_break_table",
            Self::IndirectBreakAddress => "indirect_break_address",
            Self::IndirectIntervalHoisted => "indirect_interval_hoisted",
            Self::IndirectIntervalSites => "indirect_interval_sites",
            Self::IndirectIntervalOverlap => "indirect_interval_overlap",
            Self::IndirectIntervalUnknown => "indirect_interval_unknown",
            Self::IndirectAccessHoisted => "indirect_access_hoisted",
            Self::XlateRollingSites => "xlate_rolling_sites",
            Self::XlateRollingJoined => "xlate_rolling_joined",
            Self::XlateRollingSavedSites => "xlate_rolling_saved_sites",
            Self::XlateRollingSavedBarriers => "xlate_rolling_saved_barriers",
            Self::XlatePasses => "xlate_passes",
            Self::XlateBarriers => "xlate_barriers",
            Self::XlateBatches => "xlate_batches",
            Self::XlateBatchCalls => "xlate_batch_calls",
            Self::XlateWouldMerge => "xlate_would_merge",
            Self::XlateSplitBoundary => "xlate_split_boundary",
            Self::XlateSplitUnknown => "xlate_split_unknown",
            Self::XlateSplitWriter => "xlate_split_writer",
            Self::XlateShadowConflicts => "xlate_shadow_conflicts",
            Self::RtXlateWouldMerge => "rt_xlate_would_merge",
            Self::RtXlateBatched => "rt_xlate_batched",
            Self::RtXlateSavedPasses => "rt_xlate_saved_passes",
            Self::CbCommits => "cb_commits",
            Self::CbCommitAge => "cb_commit_age",
            Self::CbCommitFull => "cb_commit_full",
            Self::CbCommitForced => "cb_commit_forced",
            Self::CbCommitOther => "cb_commit_other",
            Self::CbEncoders => "cb_encoders",
            Self::CbEncodersMax => "cb_encoders_max",
            Self::CbWaitBoundary => "cb_wait_boundary",
            Self::CbWaitCpuWrites => "cb_wait_cpu_writes",
            Self::CbWaitElided => "cb_wait_elided",
            Self::EncodeThreadBatches => "encode_thread_batches",
            Self::EncodeThreadBusyUs => "encode_thread_busy_us",
            Self::EncodeThreadWaits => "encode_thread_waits",
            Self::EncodeThreadWaitUs => "encode_thread_wait_us",
            Self::EncodeThreadFullWaits => "encode_thread_full_waits",
            Self::EncodeThreadDepthMax => "encode_thread_depth_max",
            Self::HsEvictIdleUs => "hs_evict_idle_us",
            Self::HsEvictRemappedUs => "hs_evict_remapped_us",
            Self::HsLockUs => "hs_lock_us",
            Self::HsPinUs => "hs_pin_us",
            Self::HsPendingUs => "hs_pending_us",
            Self::HsPendingSlots => "hs_pending_slots",
            Self::HsAliasesUs => "hs_aliases_us",
            Self::HsEvictedUs => "hs_evicted_us",
            Self::HsDrainsUs => "hs_drains_us",
            Self::HsCalls => "hs_calls",
            Self::HsHeaps => "hs_heaps",
            Self::HsRecordedUs => "hs_recorded_us",
            Self::HsRecordedTextures => "hs_recorded_textures",
            Self::HsPendingHeld => "hs_pending_held",
            Self::HsPendingSame => "hs_pending_same",
            Self::HsAliasCells => "hs_alias_cells",
            Self::HsAliasSame => "hs_alias_same",
            Self::HsProvisionalCells => "hs_provisional_cells",
            Self::HsProvisionalSame => "hs_provisional_same",
            Self::HsEvictedCells => "hs_evicted_cells",
            Self::HsEvictedSame => "hs_evicted_same",
            Self::TexStageCalls => "tex_stage_calls",
            Self::TexStageUs => "tex_stage_us",
            Self::TexStageUnchanged => "tex_stage_unchanged",
            Self::TexStageHashedKib => "tex_stage_hashed_kib",
            Self::TexStageHashUs => "tex_stage_hash_us",
            Self::TexStageHashedKibComparable => "tex_stage_hashed_kib_comparable",
            Self::HsPendInvalidated => "hs_pend_invalidated",
            Self::HsPendInvalidatedSame => "hs_pend_invalidated_same",
            Self::HsPendOtherKey => "hs_pend_other_key",
            Self::HsPendOtherKeySame => "hs_pend_other_key_same",
            Self::HsPendGlobal => "hs_pend_global",
            Self::HsPendGlobalSame => "hs_pend_global_same",
            Self::HsPendScoped => "hs_pend_scoped",
            Self::HsPendScopedSame => "hs_pend_scoped_same",
            Self::HsEpochMoves => "hs_epoch_moves",
            Self::HsProvTokens => "hs_prov_tokens",
            Self::HsProvSkip => "hs_prov_skip",
            Self::HsProvMismatch => "hs_prov_mismatch",
            Self::HsProvSkipNull => "hs_prov_skip_null",
            Self::HsProvStaged => "hs_prov_staged",
            Self::PendStampPublished => "pend_stamp_published",
            Self::PendStampRefusedGlobal => "pend_stamp_refused_global",
            Self::PendStampRefusedRange => "pend_stamp_refused_range",
            Self::PendStampRefusedUnfit => "pend_stamp_refused_unfit",
            Self::PendStampShadowHolds => "pend_stamp_shadow_holds",
            Self::PendStampMismatchTexture => "pend_stamp_mismatch_texture",
            Self::PendStampMismatchStatic => "pend_stamp_mismatch_static",
            Self::PendStampMismatchRange => "pend_stamp_mismatch_range",
            Self::PendStampMismatchPool => "pend_stamp_mismatch_pool",
            Self::PendStampRefreshHolds => "pend_stamp_refresh_holds",
            Self::PendStampRefreshMismatch => "pend_stamp_refresh_mismatch",
            Self::PendStampRefusedPure => "pend_stamp_refused_pure",
            Self::PendStampPureHolds => "pend_stamp_pure_holds",
            Self::PendStampPureMismatch => "pend_stamp_pure_mismatch",
            Self::HsPendPure => "hs_pend_pure",
            Self::HsPendPureSame => "hs_pend_pure_same",
            Self::HsPendInvTex => "hs_pend_inv_tex",
            Self::HsPendInvTexSame => "hs_pend_inv_tex_same",
            Self::HsPendInvStatic => "hs_pend_inv_static",
            Self::HsPendInvStaticSame => "hs_pend_inv_static_same",
            Self::HsPendInvRange => "hs_pend_inv_range",
            Self::HsPendInvRangeSame => "hs_pend_inv_range_same",
            Self::HsPendInvPool => "hs_pend_inv_pool",
            Self::HsPendInvPoolSame => "hs_pend_inv_pool_same",
            Self::IndirectMeshRecords => "indirect_mesh_records",
            Self::IndirectMeshGroups => "indirect_mesh_groups",
            Self::IndirectDispatchGroups => "indirect_dispatch_groups",
            Self::IndirectDrawRecords => "indirect_draw_records",
            Self::IndirectDrawInstances => "indirect_draw_instances",
            Self::IndirectDispatchRecords => "indirect_dispatch_records",
            Self::IndirectDispatchEmpty => "indirect_dispatch_empty",
            Self::RtResolveRecords => "rt_resolve_records",
            Self::RtResolveEmpty => "rt_resolve_empty",
            Self::RtResolveGroups => "rt_resolve_groups",
            Self::RtResolveClamped => "rt_resolve_clamped",
            Self::RtBlasBadRefs => "rt_blas_bad_refs",
            Self::RtGpuBadTris => "rt_gpu_bad_tris",
            Self::RtGpuBadGeoms => "rt_gpu_bad_geoms",
            Self::RtBlasBuilds => "rt_blas_builds",
            Self::RtBlasBuildTris => "rt_blas_build_tris",
            Self::RtBlasStaticBuilds => "rt_blas_static_builds",
            Self::RtBlasStaticBuildTris => "rt_blas_static_build_tris",
            Self::RtBlasRefits => "rt_blas_refits",
            Self::RtBlasRefitTris => "rt_blas_refit_tris",
            Self::RtTlasBuilds => "rt_tlas_builds",
            Self::RtTlasRefits => "rt_tlas_refits",
            Self::RtTlasRefitInst => "rt_tlas_refit_inst",
            Self::RtUpdBuiltNosrc => "rt_upd_built_nosrc",
            Self::RtUpdBuiltNorefit => "rt_upd_built_norefit",
            Self::RtUpdBuiltShape => "rt_upd_built_shape",
            Self::RtUpdBuiltPolicy => "rt_upd_built_policy",
            Self::RtRefitSrcFlat => "rt_refit_src_flat",
            Self::RtRefitSrcPoison => "rt_refit_src_poison",
            Self::RtRefitSrcPre3d => "rt_refit_src_pre3d",
            Self::RtRefitBlown => "rt_refit_blown",
            Self::RtRefitRatioMax => "rt_refit_ratio_max",
            Self::RtRefitChainMax => "rt_refit_chain_max",
            Self::RtRefitChainGe64 => "rt_refit_chain_ge64",
            Self::CwAttachTimestamp => "cw_attach_timestamp",
            Self::CwAttachTimestampBytes => "cw_attach_timestamp_bytes",
            Self::CwAttachHostValue => "cw_attach_host_value",
            Self::CwAttachHostValueBytes => "cw_attach_host_value_bytes",
            Self::CwAttachValue => "cw_attach_value",
            Self::CwAttachValueBytes => "cw_attach_value_bytes",
            Self::CwAttachCopy => "cw_attach_copy",
            Self::CwAttachCopyBytes => "cw_attach_copy_bytes",
            Self::CwTargetHost => "cw_target_host",
            Self::CwTargetDirect => "cw_target_direct",
            Self::CwTargetAlias => "cw_target_alias",
            Self::CwTargetGuest => "cw_target_guest",
            Self::CwTargetRemappable => "cw_target_remappable",
            Self::CwWaitHostOnly => "cw_wait_host_only",
            Self::CwWaitReachable => "cw_wait_reachable",
            Self::CbForcedMemoryWait => "cb_forced_memory_wait",
            Self::CbForcedHeldWrite => "cb_forced_held_write",
            Self::CbForcedHeldCopy => "cb_forced_held_copy",
            Self::CbForcedHeldSignal => "cb_forced_held_signal",
            Self::CbForcedSettle => "cb_forced_settle",
            Self::CbForcedPresent => "cb_forced_present",
            Self::CbForcedWaitSerial => "cb_forced_wait_serial",
            Self::CbForcedRetire => "cb_forced_retire",
            Self::CbForcedTitleRelease => "cb_forced_title_release",
            Self::CbForcedReclaim => "cb_forced_reclaim",
            Self::CbForcedOther => "cb_forced_other",
            Self::CbForcedLineNeeded => "cb_forced_line_needed",
            Self::CbForcedLineNeedless => "cb_forced_line_needless",
            Self::CbForcedValueNeedless => "cb_forced_value_needless",
            Self::CbForcedValueUnblocked => "cb_forced_value_unblocked",
            Self::CbForcedValueBlockedRecorded => "cb_forced_value_blocked_recorded",
            Self::CbForcedValueBlockedUnrecorded => "cb_forced_value_blocked_unrecorded",
            Self::CbForcedValueClearedAfter => "cb_forced_value_cleared_after",
            Self::CbForcedValueClearedBefore => "cb_forced_value_cleared_before",
            Self::CbWaitBoundaryGpu => "cb_wait_boundary_gpu",
            Self::OrderSignalRecovered => "order_signal_recovered",
            Self::ChainProbeChecked => "chain_probe_checked",
            Self::ChainProbeBad => "chain_probe_bad",
            Self::OrderUnproven => "order_unproven",
            Self::FewerCutsValue => "fewer_cuts_value",
            Self::SubmitScratchFreshBuffers => "submit_scratch_fresh_buffers",
            Self::SubmitScratchReusedBuffers => "submit_scratch_reused_buffers",
            Self::SubmitScratchGrownBuffers => "submit_scratch_grown_buffers",
            Self::HsPendFastSafe => "hs_pend_fast_safe",
            Self::HsPendFastFallback => "hs_pend_fast_fallback",
            Self::HsPendFastMismatch => "hs_pend_fast_mismatch",
            Self::HsPendTablesSkipped => "hs_pend_tables_skipped",
            Self::GuestOverAlias => "guest_over_alias",
            Self::ViewSameHits => "view_same_hits",
            Self::ViewSameKeyHits => "view_same_key_hits",
            Self::ViewSameMisses => "view_same_misses",
            Self::ViewSameMismatch => "view_same_mismatch",
            Self::VsHitsStatic => "vs_hits_static",
            Self::VsHitsTex => "vs_hits_tex",
            Self::VsHitsBuf => "vs_hits_buf",
            Self::VsHitsPool => "vs_hits_pool",
            Self::VsHitsBufAltSpan => "vs_hits_buf_alt_span",
            Self::VsMismatchStatic => "vs_mismatch_static",
            Self::VsMismatchTex => "vs_mismatch_tex",
            Self::VsMismatchBuf => "vs_mismatch_buf",
            Self::VsMismatchPool => "vs_mismatch_pool",
            Self::VsMissUncached => "vs_miss_uncached",
            Self::VsMissEntry => "vs_miss_entry",
            Self::VsMissView => "vs_miss_view",
            Self::VsMissPoolExcl => "vs_miss_pool_excl",
            Self::VsMissAliasesClean => "vs_miss_aliases_clean",
            Self::VsMissTexEpoch => "vs_miss_tex_epoch",
            Self::VsMissBufMemory => "vs_miss_buf_memory",
            Self::VsMissBufSnapshot => "vs_miss_buf_snapshot",
            Self::VsMissClassify => "vs_miss_classify",
            Self::VsPagesAlloc => "vs_pages_alloc",
            Self::PurePcHits => "pure_pc_hits",
            Self::PurePcNegHits => "pure_pc_neg_hits",
            Self::PurePcFills => "pure_pc_fills",
            Self::PurePcMemHits => "pure_pc_mem_hits",
            Self::PurePcRestReused => "pure_pc_rest_reused",
            Self::PurePcMismatch => "pure_pc_mismatch",
            Self::PurePcRaced => "pure_pc_raced",
            Self::PureRegReads => "pure_reg_reads",
            Self::PurePcRegReads => "pure_pc_reg_reads",
            Self::PureEpochScans => "pure_epoch_scans",
            Self::PurePcEpochScans => "pure_pc_epoch_scans",
            Self::TitleHeapsWaitUs => "title_heaps_wait_us",
            Self::TitleHeapsWaits => "title_heaps_waits",
            Self::TitleHeapsWaitUsRecordHeap => "title_heaps_wait_us_record_heap",
            Self::TitleHeapsWaitUsViewTables => "title_heaps_wait_us_view_tables",
            Self::TitleHeapsWaitUsHalfTwin => "title_heaps_wait_us_half_twin",
            Self::TitleHeapsWaitUsMemoryRun => "title_heaps_wait_us_memory_run",
            Self::TitleHeapsWaitUsRefreshSlots => "title_heaps_wait_us_refresh_slots",
            Self::TitleHeapsWaitUsRetireBacking => "title_heaps_wait_us_retire_backing",
            Self::TitleHeapsWaitUsRefreshAhead => "title_heaps_wait_us_refresh_ahead",
            Self::TitleHeapsWaitUsOther => "title_heaps_wait_us_other",
            Self::SubmitHeapsWaitUs => "submit_heaps_wait_us",
            Self::SubmitHeapsWaits => "submit_heaps_waits",
            Self::SubmitHeapsHoldUs => "submit_heaps_hold_us",
            Self::SubmitHeapsHolds => "submit_heaps_holds",
            Self::SubmitHeapsHoldUsBoundary => "submit_heaps_hold_us_boundary",
            Self::SubmitHeapsHoldUsSyncHeap => "submit_heaps_hold_us_sync_heap",
            Self::SubmitHeapsHoldUsOther => "submit_heaps_hold_us_other",
            Self::SubmitHeapsWaitUsBoundary => "submit_heaps_wait_us_boundary",
            Self::SubmitHeapsWaitUsSyncHeap => "submit_heaps_wait_us_sync_heap",
            Self::SubmitHeapsWaitUsOther => "submit_heaps_wait_us_other",
            Self::SubmitHeapsWaitMaxUs => "submit_heaps_wait_max_us",
            Self::SubmitHeapsWaitUsHeldRecordHeap => "submit_heaps_wait_us_held_record_heap",
            Self::SubmitHeapsWaitUsHeldViewTables => "submit_heaps_wait_us_held_view_tables",
            Self::SubmitHeapsWaitUsHeldHalfTwin => "submit_heaps_wait_us_held_half_twin",
            Self::SubmitHeapsWaitUsHeldMemoryRun => "submit_heaps_wait_us_held_memory_run",
            Self::SubmitHeapsWaitUsHeldRefreshSlots => "submit_heaps_wait_us_held_refresh_slots",
            Self::SubmitHeapsWaitUsHeldRetireBacking => "submit_heaps_wait_us_held_retire_backing",
            Self::SubmitHeapsWaitUsHeldRefreshAhead => "submit_heaps_wait_us_held_refresh_ahead",
            Self::SubmitHeapsWaitUsHeldOther => "submit_heaps_wait_us_held_other",
            Self::TitleHeapsHoldUs => "title_heaps_hold_us",
            Self::TitleHeapsHolds => "title_heaps_holds",
            Self::TitleHeapsHoldMaxUs => "title_heaps_hold_max_us",
            Self::TitleHeapsHoldUsRecordHeap => "title_heaps_hold_us_record_heap",
            Self::TitleHeapsHoldUsViewTables => "title_heaps_hold_us_view_tables",
            Self::TitleHeapsHoldUsHalfTwin => "title_heaps_hold_us_half_twin",
            Self::TitleHeapsHoldUsMemoryRun => "title_heaps_hold_us_memory_run",
            Self::TitleHeapsHoldUsRefreshSlots => "title_heaps_hold_us_refresh_slots",
            Self::TitleHeapsHoldUsRetireBacking => "title_heaps_hold_us_retire_backing",
            Self::TitleHeapsHoldUsOther => "title_heaps_hold_us_other",
            Self::AheadHeapsHoldUs => "ahead_heaps_hold_us",
            Self::AheadHeapsHoldMaxUs => "ahead_heaps_hold_max_us",
            Self::SnapshotHits => "snapshot_hits",
            Self::SnapshotFallback => "snapshot_fallback",
            Self::HsuCarried => "hsu_carried",
            Self::HsuSkipped => "hsu_skipped",
            Self::HsuWarmed => "hsu_warmed",
            Self::HsuCompared => "hsu_compared",
            Self::HsuMismatch => "hsu_mismatch",
            Self::HsuEntryDiff => "hsu_entry_diff",
            Self::HsuPrepassUs => "hsu_prepass_us",
            Self::RemapKeepKept => "remap_keep_kept",
            Self::RemapKeepExpired => "remap_keep_expired",
            Self::RemapKeepChecked => "remap_keep_checked",
            Self::RemapKeepHits => "remap_keep_hits",
            Self::RemapKeepWhole => "remap_keep_whole",
            Self::RemapKeepBandsSkipped => "remap_keep_bands_skipped",
            Self::RemapKeepSkippedKib => "remap_keep_skipped_kib",
            Self::RemapKeepBandsUploaded => "remap_keep_bands_uploaded",
            Self::RemapKeepMismatch => "remap_keep_mismatch",
            Self::RemapKeepCheckUs => "remap_keep_check_us",
            Self::RemapKeepSavedUs => "remap_keep_saved_us",
            Self::RemapKeepParkedKib => "remap_keep_parked_kib",
            Self::CbForcedNameSwitch => "cb_forced_name_switch",
            Self::NameSwitches => "name_switches",
            Self::NameSwitchLive => "name_switch_live",
            Self::NameSwitchChained => "name_switch_chained",
            Self::NameSwitchWaited => "name_switch_waited",
            Self::NameSwitchRebound => "name_switch_rebound",
            Self::NameSwitchUnbound => "name_switch_unbound",
            Self::PlanCensusMergeNs => "plan_census_merge_ns",
            Self::PlanCensusDrawsNs => "plan_census_draws_ns",
            Self::PlanCensusEncloseNs => "plan_census_enclose_ns",
            Self::PlanCensusBarriersNs => "plan_census_barriers_ns",
            Self::PlanCensusRefsNs => "plan_census_refs_ns",
            Self::PlanCensusDeferredSlots => "plan_census_deferred_slots",
            Self::PlanCensusDeferredGroups => "plan_census_deferred_groups",
            Self::PlanCensusFlushOpenNs => "plan_census_flush_open_ns",
            Self::PlanCensusLateUpgradesNs => "plan_census_late_upgrades_ns",
            Self::PlanCensusSampledCpuNs => "plan_census_sampled_cpu_ns",
            Self::PlanCensusViewHeapsNs => "plan_census_view_heaps_ns",
            Self::PlanCensusNewCbNs => "plan_census_new_cb_ns",
            Self::PlanCensusPoolNs => "plan_census_pool_ns",
            Self::PlanCensusRingLockNs => "plan_census_ring_lock_ns",
            Self::ViewSnapshotRebuilds => "view_snapshot_rebuilds",
            Self::ViewSnapshotPrebuilt => "view_snapshot_prebuilt",
            Self::PlanCensusClearOrderNs => "plan_census_clear_order_ns",
            Self::PlanCensusDeferNs => "plan_census_defer_ns",
            Self::PlanCensusHoistNs => "plan_census_hoist_ns",
            Self::PlanCensusWriterGapsNs => "plan_census_writer_gaps_ns",
            Self::PlanCensusCollectNs => "plan_census_collect_ns",
            Self::StaleSlotsNamed => "stale_slots_named",
            Self::StaleSlotsStale => "stale_slots_stale",
            Self::StaleSlotsSkipped => "stale_slots_skipped",
            Self::StaleSlotsShadowMismatch => "stale_slots_shadow_mismatch",
            Self::StaleSlotsCleared => "stale_slots_cleared",
            Self::StaleSlotsUnscoped => "stale_slots_unscoped",
            Self::StaleSlotsEraMoves => "stale_slots_era_moves",
            Self::StaleSlotsRevCaught => "stale_slots_rev_caught",
            Self::StaleSlotsCatchUp => "stale_slots_catch_up",
            Self::StaleSlotsBypass => "stale_slots_bypass",
            Self::StageFenceFencedPasses => "stage_fence_fenced_passes",
            Self::StageFenceEligible => "stage_fence_eligible",
            Self::StageFenceNarrowed => "stage_fence_narrowed",
            Self::StageFenceRefusedIndirect => "stage_fence_refused_indirect",
            Self::StageFenceRefusedAlias => "stage_fence_refused_alias",
            Self::StageFenceRefusedMerge => "stage_fence_refused_merge",
            Self::StageFenceRefusedVertexRead => "stage_fence_refused_vertex_read",
            Self::StageFenceMismatch => "stage_fence_mismatch",
            Self::OrdinaryViewSameChecked => "ordinary_view_same_checked",
            Self::OrdinaryViewSameHits => "ordinary_view_same_hits",
            Self::OrdinaryViewSameHitsRekey => "ordinary_view_same_hits_rekey",
            Self::OrdinaryViewSamePoolHits => "ordinary_view_same_pool_hits",
            Self::OrdinaryViewSameHitsTexture => "ordinary_view_same_hits_texture",
            Self::OrdinaryViewSameHitsBuffer => "ordinary_view_same_hits_buffer",
            Self::OrdinaryViewSameMismatch => "ordinary_view_same_mismatch",
            Self::OrdinaryViewSameMissUncached => "ordinary_view_same_miss_uncached",
            Self::OrdinaryViewSameMissEntry => "ordinary_view_same_miss_entry",
            Self::OrdinaryViewSameMissView => "ordinary_view_same_miss_view",
            Self::OrdinaryViewSameMissPoolExcluded => "ordinary_view_same_miss_pool_excluded",
            Self::OrdinaryViewSameMissAliasesClean => "ordinary_view_same_miss_aliases_clean",
            Self::OrdinaryViewSameMissTexEpoch => "ordinary_view_same_miss_tex_epoch",
            Self::OrdinaryViewSameMissBufMemory => "ordinary_view_same_miss_buf_memory",
            Self::OrdinaryViewSameMissBufSnapshot => "ordinary_view_same_miss_buf_snapshot",
            Self::OrdinaryViewSameMissClassify => "ordinary_view_same_miss_classify",
            Self::OrdinaryViewSameAfterPending => "ordinary_view_same_after_pending",
            Self::DepthUavPlanesMade => "depth_uav_planes_made",
            Self::DepthUavPlanesDropped => "depth_uav_planes_dropped",
            Self::DepthUavReuseBlocked => "depth_uav_reuse_blocked",
            Self::SubmitHeapsWaitUsOtherRecordHeap => "submit_heaps_wait_us_other_record_heap",
            Self::SubmitHeapsWaitUsOtherViewTables => "submit_heaps_wait_us_other_view_tables",
            Self::SubmitHeapsWaitUsOtherHalfTwin => "submit_heaps_wait_us_other_half_twin",
            Self::SubmitHeapsWaitUsOtherMemoryRun => "submit_heaps_wait_us_other_memory_run",
            Self::SubmitHeapsWaitUsOtherRefreshSlots => "submit_heaps_wait_us_other_refresh_slots",
            Self::SubmitHeapsWaitUsOtherRetireBacking => "submit_heaps_wait_us_other_retire_backing",
            Self::SubmitHeapsWaitUsOtherOther => "submit_heaps_wait_us_other_other",
            Self::SubmitHeapsWaitUsOtherInIntent => "submit_heaps_wait_us_other_in_intent",
            Self::SubmitHeapsWaitUsOtherAfterIntent => "submit_heaps_wait_us_other_after_intent",
            Self::SubmitHeapsWaitsOtherRecordHeap => "submit_heaps_waits_other_record_heap",
            Self::SubmitHeapsWaitsOtherViewTables => "submit_heaps_waits_other_view_tables",
            Self::SubmitHeapsWaitsOtherHalfTwin => "submit_heaps_waits_other_half_twin",
            Self::SubmitHeapsWaitsOtherMemoryRun => "submit_heaps_waits_other_memory_run",
            Self::SubmitHeapsWaitsOtherRefreshSlots => "submit_heaps_waits_other_refresh_slots",
            Self::SubmitHeapsWaitsOtherRetireBacking => "submit_heaps_waits_other_retire_backing",
            Self::SubmitHeapsWaitsOtherOther => "submit_heaps_waits_other_other",
            Self::SubmitHeapsWaitsOtherInIntent => "submit_heaps_waits_other_in_intent",
            Self::SubmitHeapsWaitsOtherAfterIntent => "submit_heaps_waits_other_after_intent",
            Self::IndirectMeshZeroAxis => "indirect_mesh_zero_axis",
            Self::IndirectMesh3d => "indirect_mesh_3d",
            Self::IndirectInstMax => "indirect_inst_max",
            Self::IndirectVertsInstMax => "indirect_verts_inst_max",
            Self::IndirectInstDropped => "indirect_inst_dropped",
            Self::IndirectDrawUntranslated => "indirect_draw_untranslated",
        }
    }
}

/// Unix call numbers named on the line, most called first.
#[cfg(windows)]
const UNIX_TOP: usize = 10;

/// What victorymetal measured over the window (`VM_TakeGpuTimingStats`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NativeStats {
    pub committed_cbs: u64,
    pub completed_cbs: u64,
    pub failed_cbs: u64,
    pub gpu_exec_ns: u64,
    pub gpu_exec_max_ns: u64,
    pub gpu_queue_delay_ns: u64,
    pub gpu_span_ns: u64,
    pub render_encoders: u64,
    pub compute_encoders: u64,
    pub blit_encoders: u64,
    pub textures: u64,
    pub buffers: u64,
    pub unix_calls: u64,
    /// Thread CPU and wall time inside the unix side's `VM_Encode*Pass`
    /// (native work), and the PE-side wall time of the same calls
    /// (`victory_metal::pass::take_encode_cross_ns`): the crossing costs
    /// `encode_cross_ns - encode_native_wall_ns`.
    pub encode_native_cpu_ns: u64,
    pub encode_native_wall_ns: u64,
    pub encode_cross_ns: u64,
    /// The bridge functions called most (`VM_TakeUnixCallHistogram`), at most
    /// `UNIX_TOP`; empty when victorymetal does not count them.
    pub unix_top: Vec<(&'static str, u64)>,
}

#[cfg(windows)]
impl From<victory_metal::frame_profile::GpuTimingStats> for NativeStats {
    fn from(s: victory_metal::frame_profile::GpuTimingStats) -> Self {
        Self {
            committed_cbs: s.committed_cbs,
            completed_cbs: s.completed_cbs,
            failed_cbs: s.failed_cbs,
            gpu_exec_ns: s.gpu_exec_ns,
            gpu_exec_max_ns: s.gpu_exec_max_ns,
            gpu_queue_delay_ns: s.gpu_queue_delay_ns,
            gpu_span_ns: s.gpu_span_ns,
            render_encoders: s.render_encoders,
            compute_encoders: s.compute_encoders,
            blit_encoders: s.blit_encoders,
            textures: s.textures,
            buffers: s.buffers,
            unix_calls: s.unix_calls,
            encode_native_cpu_ns: s.encode_native_cpu_ns,
            encode_native_wall_ns: s.encode_native_wall_ns,
            encode_cross_ns: 0,
            unix_top: Vec::new(),
        }
    }
}

/// The totals and, when victorymetal counts them, the top unix callers.
#[cfg(windows)]
fn take_native() -> Option<NativeStats> {
    use victory_metal::unix_calls;
    let mut stats = NativeStats::from(victory_metal::frame_profile::take()?);
    stats.encode_cross_ns = victory_metal::pass::take_encode_cross_ns();
    if let Some(counts) = unix_calls::take() {
        stats.unix_top = unix_calls::top(&counts, UNIX_TOP)
            .into_iter()
            .map(|(code, calls)| (unix_calls::name(code), calls))
            .collect();
    }
    Some(stats)
}

/// The stage a thread is in. `since` is set while `depth > 0`.
#[derive(Clone, Copy)]
struct Lap {
    depth: u32,
    stage: Stage,
    since: Option<Instant>,
}

impl Lap {
    const IDLE: Self = Self {
        depth: 0,
        stage: Stage::SyncHeap,
        since: None,
    };
}

std::thread_local! {
    /// This thread's time charged to each stage: the clock of the census
    /// laps (`metal_plan_scratch::lap`), which leave out nested stages.
    static OWN: [std::cell::Cell<u64>; STAGES] = const { [const { std::cell::Cell::new(0) }; STAGES] };
    /// This thread's `Record` time in window [`Profile::windows`] `.0`.
    static RECORD_OWN: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// This thread's time charged to `stage` up to `now`, with the running
/// stretch of `lap` when `stage` is the stage it is in.
#[cfg_attr(not(windows), allow(dead_code))]
fn own_ns(lap: &Lap, stage: Stage, now: Instant) -> u64 {
    let running = match lap.since {
        Some(since) if lap.depth != 0 && lap.stage == stage => nanos(since, now),
        _ => 0,
    };
    OWN.with(|own| own[stage as usize].get()) + running
}

#[derive(Clone, Copy)]
pub(super) enum DeferredPhase {
    Ordinary,
    Twin,
    UploadFinish,
    Publish,
}

const DEFERRED_PHASE_KEYS: [&str; 4] = [
    "deferred_ordinary", "deferred_twin", "deferred_upload_finish", "deferred_publish",
];

#[derive(Clone, Copy)]
pub(super) enum DeferredKind {
    Ordinary,
    Twin,
}

#[derive(Clone, Copy)]
pub(super) enum DeferredMiss {
    InvalidDestination,
    NoRecord,
    Contended,
    Denied,
    AwaitsRemap,
    Unavailable,
    Empty,
    Buffer,
    TypedBuffer,
    Other,
}

const DEFERRED_MISS_KEYS: [&str; 10] = [
    "deferred_miss_invalid_destination", "deferred_miss_no_record", "deferred_miss_contended",
    "deferred_miss_denied", "deferred_miss_awaits_remap", "deferred_miss_unavailable",
    "deferred_miss_empty", "deferred_miss_buffer", "deferred_miss_typed_buffer", "deferred_miss_other",
];

#[cfg(windows)]
impl DeferredMiss {
    pub(super) fn from_write(has_record: bool, entry: DescriptorEntry, missing: bool, guest: GuestMiss) -> Self {
        if !has_record { Self::NoRecord }
        else if guest.contended { Self::Contended }
        else if guest.denied { Self::Denied }
        else if guest.awaits_remap { Self::AwaitsRemap }
        else if missing { Self::Unavailable }
        else if entry == DescriptorEntry::NULL { Self::Empty }
        else if entry.gpu_va == 0 { Self::Other }
        else if entry.texture_view_id == 0 { Self::Buffer }
        else { Self::TypedBuffer }
    }
}

/// Exclusive laps inside the slot misses of a deferred boundary, on the
/// thread running it. `Slot` is what a miss spends outside the others.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeferredSub {
    Slot,
    /// The slot's view and freshness scope (`resource_slot_scope`, view tables).
    Record,
    /// Encoding the entry, outside the title window it names.
    Encode,
    /// Provenance and freshness scope of a buffer's title range.
    WindowResolve,
    /// The wrapper lookup or creation (`bind_title_window`), VM queries included.
    WindowBind,
    /// `VICTORY_METAL_FAST_BUFFER_SLOTS` cache lookups, hits and misses.
    FastWindow,
    /// Freshness, remap, eviction, alias and texture indexes of the slot.
    Bookkeeping,
    /// The heap entry write and depth or writeback views.
    EntryWrite,
    Publish,
}

const DEFERRED_SUB_KEYS: [&str; 9] = [
    "deferred_sub_slot", "deferred_sub_record", "deferred_sub_encode", "deferred_sub_window_resolve",
    "deferred_sub_window_bind", "deferred_sub_fast_window", "deferred_sub_bookkeeping",
    "deferred_sub_entry_write", "deferred_sub_publish",
];
const DEFERRED_SUB_COUNT_KEYS: [&str; 9] = [
    "deferred_sub_slot_n", "deferred_sub_record_n", "deferred_sub_encode_n", "deferred_sub_window_resolve_n",
    "deferred_sub_window_bind_n", "deferred_sub_fast_window_n", "deferred_sub_bookkeeping_n",
    "deferred_sub_entry_write_n", "deferred_sub_publish_n",
];

/// Outcomes of the fast buffer window cache (`metal_fast_slots`).
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(super) enum FastEvent {
    Hit,
    Fill,
    /// A cached wrapper that matched but no longer held.
    Stale,
}

const DEFERRED_FAST_KEYS: [&str; 3] = ["deferred_fast_hits", "deferred_fast_fills", "deferred_fast_stale"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SubTotals {
    /// Time charged outside any slot (every scope timed).
    ns: [u64; DEFERRED_SUB_KEYS.len()],
    /// Time charged inside the timed slots only ([`sub_sample`]): scaled by
    /// `slots / timed_slots` when printed.
    sampled_ns: [u64; DEFERRED_SUB_KEYS.len()],
    /// Slot scopes, and the ones timed.
    slots: u64,
    timed_slots: u64,
    counts: [u64; DEFERRED_SUB_KEYS.len()],
    fast: [u64; DEFERRED_FAST_KEYS.len()],
    vm_queries: u64,
    vm_query_ns: u64,
}

/// `VICTORY_METAL_PROFILE_SUB_SAMPLE`: one slot in this many has its
/// sub-phase scopes timed (two clock reads each, some 8 scopes a general
/// slot); the others are only counted, and the timed ones' time is scaled
/// up when printed. Unset: 16; `1`: every slot (the exact timers); `0`: no
/// sub-phase laps at all (nothing timed or counted). The frame profile's
/// stages are untouched.
fn sub_sample() -> u32 {
    static RATE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| sub_sample_for(std::env::var("VICTORY_METAL_PROFILE_SUB_SAMPLE").ok().as_deref()))
}

fn sub_sample_for(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(16)
}

/// The sub-phase a thread is in while a deferred batch runs on it.
struct SubLaps {
    active: bool,
    current: Option<DeferredSub>,
    since: Option<Instant>,
    /// Inside a slot scope, and whether it is timed.
    in_slot: bool,
    timed: bool,
    /// Slot scopes met on this thread (picks the timed ones).
    tick: u64,
    totals: SubTotals,
}

impl SubLaps {
    const IDLE: Self = Self { active: false, current: None, since: None, in_slot: false, timed: true, tick: 0, totals: SubTotals {
        ns: [0; DEFERRED_SUB_KEYS.len()], sampled_ns: [0; DEFERRED_SUB_KEYS.len()], slots: 0, timed_slots: 0,
        counts: [0; DEFERRED_SUB_KEYS.len()], fast: [0; DEFERRED_FAST_KEYS.len()], vm_queries: 0, vm_query_ns: 0,
    } };

    fn start(&mut self) {
        let tick = self.tick;
        *self = Self { active: true, tick, ..Self::IDLE };
    }

    fn charge(&mut self, now: Instant) {
        if let (Some(sub), Some(since)) = (self.current, self.since) {
            let to = if self.in_slot { &mut self.totals.sampled_ns } else { &mut self.totals.ns };
            to[sub as usize] += nanos(since, now);
        }
        self.since = Some(now);
    }

    fn fast(&mut self, event: FastEvent) {
        if self.active { self.totals.fast[event as usize] += 1; }
    }

    fn finish(&mut self) -> SubTotals {
        let tick = self.tick;
        let totals = std::mem::replace(self, Self::IDLE).totals;
        self.tick = tick;
        totals
    }

    /// Enters `sub`, reading the clock only where this slot is timed: a
    /// slot scope outside any slot picks whether it is (one in `rate`).
    #[cfg(test)]
    fn enter_sampled(&mut self, sub: DeferredSub, rate: u32) -> SubGuard {
        self.enter_dieted(sub, rate, false)
    }

    /// Enters `sub`, reading the clock only where this slot is timed: a
    /// slot scope outside any slot picks whether it is (one in `rate`).
    /// `diet` (`VICTORY_METAL_CLOCK_DIET=1`): no scope is timed, all are
    /// still counted.
    fn enter_dieted(&mut self, sub: DeferredSub, rate: u32, diet: bool) -> SubGuard {
        if !self.active { return SubGuard::INERT; }
        let opens_slot = sub == DeferredSub::Slot && !self.in_slot;
        if opens_slot {
            self.timed = !diet && (rate <= 1 || self.tick.is_multiple_of(u64::from(rate)));
            self.tick += 1;
            self.totals.slots += 1;
            self.totals.timed_slots += u64::from(self.timed);
        }
        if diet || !self.timed {
            self.totals.counts[sub as usize] += 1;
            if opens_slot { self.in_slot = true; }
            return SubGuard { previous: Some(self.current.replace(sub)), timed: false, opens_slot };
        }
        let now = Instant::now();
        self.charge(now);
        if opens_slot { self.in_slot = true; }
        self.totals.counts[sub as usize] += 1;
        SubGuard { previous: Some(self.current.replace(sub)), timed: true, opens_slot }
    }

    fn exit_sampled(&mut self, guard: &SubGuard) {
        let Some(previous) = guard.previous else { return };
        if !self.active { return; }
        if guard.timed {
            self.charge(Instant::now());
        }
        self.current = previous;
        if guard.opens_slot {
            self.in_slot = false;
            // An untimed slot left no clock behind: the next charge starts
            // from the next read (outside a slot nothing is current).
            if !guard.timed { self.since = None; }
            self.timed = true;
        }
    }
}

thread_local! {
    static SUBS: std::cell::RefCell<SubLaps> = const { std::cell::RefCell::new(SubLaps::IDLE) };
}

fn subs_on() -> bool {
    #[cfg(windows)]
    return live::enabled() && sub_sample() != 0;
    #[cfg(not(windows))]
    true
}

/// Charges this thread's time to `sub` until the guard drops, while a
/// deferred batch runs on it and the slot is timed ([`sub_sample`]);
/// counts it either way; inert outside a batch.
#[must_use]
pub(super) struct SubGuard {
    previous: Option<Option<DeferredSub>>,
    timed: bool,
    opens_slot: bool,
}

impl SubGuard {
    const INERT: Self = Self { previous: None, timed: false, opens_slot: false };
}

impl Drop for SubGuard {
    fn drop(&mut self) {
        if self.previous.is_some() {
            SUBS.with_borrow_mut(|laps| laps.exit_sampled(self));
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn sub(phase: DeferredSub) -> SubGuard {
    if !subs_on() { return SubGuard::INERT; }
    sub_dieted(phase, sub_sample(), crate::clock_diet::on())
}

/// [`sub`] at `rate`; rate 0 is inert (no clock read, nothing counted).
#[cfg(test)]
fn sub_at(phase: DeferredSub, rate: u32) -> SubGuard {
    sub_dieted(phase, rate, false)
}

/// [`sub`] at `rate`; `diet`: counted, never timed.
fn sub_dieted(phase: DeferredSub, rate: u32, diet: bool) -> SubGuard {
    if rate == 0 { return SubGuard::INERT; }
    SUBS.with_borrow_mut(|laps| laps.enter_dieted(phase, rate, diet))
}

/// Whether this thread's current slot scope is timed (other per-slot
/// timers sample with it); true outside a slot. Never with
/// `VICTORY_METAL_PROFILE_SUB_SAMPLE=0`: no per-slot clock reads at all.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn slot_timed() -> bool {
    let rate = sub_sample();
    // VICTORY_METAL_CLOCK_DIET=1: no per-slot clock reads either.
    if rate == 0 || crate::clock_diet::on() { return false; }
    !subs_on() || SUBS.with_borrow(|laps| slot_timed_at(rate, laps))
}

fn slot_timed_at(rate: u32, laps: &SubLaps) -> bool {
    rate != 0 && (!laps.in_slot || laps.timed)
}

pub(super) fn fast_event(event: FastEvent) {
    if subs_on() { SUBS.with_borrow_mut(|laps| laps.fast(event)); }
}

/// VirtualQuery calls and time on this thread since the last take.
fn take_vm_queries() -> (u64, u64) {
    #[cfg(windows)]
    return victory_metal::chunks::take_thread_vm_queries();
    #[cfg(not(windows))]
    (0, 0)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DeferredTotals {
    batches: u64,
    destinations: u64,
    hits: [u64; 2],
    misses: [u64; 2],
    miss_reasons: [u64; DEFERRED_MISS_KEYS.len()],
    entry_writes: u64,
    publications: u64,
    phase_ns: [u64; DEFERRED_PHASE_KEYS.len()],
    /// Ordinary misses that wrote a buffer or typed buffer entry, and their
    /// inclusive time over the timed ones (scaled when printed).
    buffer_misses: u64,
    buffer_misses_timed: u64,
    buffer_miss_ns: u64,
    subs: SubTotals,
}

impl DeferredTotals {
    fn merge(&mut self, batch: Self) {
        fn add<const N: usize>(dst: &mut [u64; N], src: [u64; N]) {
            for (total, count) in dst.iter_mut().zip(src) { *total += count; }
        }
        self.batches += batch.batches;
        self.destinations += batch.destinations;
        self.entry_writes += batch.entry_writes;
        self.publications += batch.publications;
        self.buffer_misses += batch.buffer_misses;
        self.buffer_misses_timed += batch.buffer_misses_timed;
        self.buffer_miss_ns += batch.buffer_miss_ns;
        add(&mut self.subs.sampled_ns, batch.subs.sampled_ns);
        self.subs.slots += batch.subs.slots;
        self.subs.timed_slots += batch.subs.timed_slots;
        add(&mut self.hits, batch.hits);
        add(&mut self.misses, batch.misses);
        add(&mut self.miss_reasons, batch.miss_reasons);
        add(&mut self.phase_ns, batch.phase_ns);
        add(&mut self.subs.ns, batch.subs.ns);
        add(&mut self.subs.counts, batch.subs.counts);
        add(&mut self.subs.fast, batch.subs.fast);
        self.subs.vm_queries += batch.subs.vm_queries;
        self.subs.vm_query_ns += batch.subs.vm_query_ns;
    }
}

/// Inclusive timings for the four consecutive phases of one boundary.
/// The regular CPU budget still charges nested stages to their own buckets.
/// While it lives, [`sub`] laps on this thread are charged to it.
pub(super) struct DeferredRefreshBatch {
    since: Instant,
    totals: DeferredTotals,
}

impl Drop for DeferredRefreshBatch {
    fn drop(&mut self) {
        SUBS.with_borrow_mut(SubLaps::finish);
    }
}

impl DeferredRefreshBatch {
    pub(super) fn new(destinations: usize, now: Instant) -> Self {
        SUBS.with_borrow_mut(SubLaps::start);
        take_vm_queries();
        Self {
            since: now,
            totals: DeferredTotals { batches: 1, destinations: destinations as u64, ..Default::default() },
        }
    }

    /// The batch's totals, with the sub-phase laps of this thread.
    fn finish(mut self) -> DeferredTotals {
        let mut totals = std::mem::take(&mut self.totals);
        totals.subs = SUBS.with_borrow_mut(SubLaps::finish);
        (totals.subs.vm_queries, totals.subs.vm_query_ns) = take_vm_queries();
        totals
    }

    /// An ordinary miss that wrote a buffer or typed buffer entry, with its
    /// inclusive time if its slot was timed.
    pub(super) fn buffer_miss(&mut self, ns: Option<u64>) {
        self.totals.buffer_misses += 1;
        if let Some(ns) = ns {
            self.totals.buffer_misses_timed += 1;
            self.totals.buffer_miss_ns += ns;
        }
    }

    pub(super) fn lap(&mut self, phase: DeferredPhase, now: Instant) {
        self.totals.phase_ns[phase as usize] += nanos(self.since, now);
        self.since = now;
    }

    pub(super) fn hit(&mut self, kind: DeferredKind) {
        self.totals.hits[kind as usize] += 1;
    }

    pub(super) fn miss(&mut self, kind: DeferredKind, reason: DeferredMiss, entry_written: bool, published: bool) {
        self.totals.misses[kind as usize] += 1;
        self.totals.miss_reasons[reason as usize] += 1;
        self.totals.entry_writes += u64::from(entry_written);
        self.totals.publications += u64::from(published);
    }
}

/// Per-window state, touched once per present and once per deferred batch.
struct WindowClock {
    window_start: Option<Instant>,
    frames: u64,
    deferred: Option<DeferredTotals>,
}

/// The idle clock, changed only at the boundaries of busy time: a first
/// thread entering a stage (`0 -> 1`), the last one leaving (`1 -> 0`) and a
/// window rotation. Each reads its clock under [`Profile::idle`], so the
/// boundaries are stamped in the order they happen.
#[derive(Debug, PartialEq)]
struct IdleClock {
    /// The latest boundary stamp. A later boundary is stamped no earlier, so
    /// idle stretches never overlap and a window never starts before the last.
    last: Option<Instant>,
    /// The start of the current idle stretch; `Some` exactly while no thread
    /// is inside a stage (once the first boundary has been stamped).
    idle_since: Option<Instant>,
    /// Idle time of the current window.
    guest_ns: u64,
}

impl IdleClock {
    /// `clock()`, no earlier than the latest boundary.
    fn stamp(&mut self, clock: impl Fn() -> Instant) -> Instant {
        let now = clock();
        let now = self.last.map_or(now, |last| now.max(last));
        self.last = Some(now);
        now
    }

    /// The backend leaves idle: credit the stretch; returns its end stamp.
    fn end_idle(&mut self, clock: impl Fn() -> Instant) -> Instant {
        let now = self.stamp(clock);
        if let Some(since) = self.idle_since.take() {
            self.guest_ns += nanos(since, now);
        }
        now
    }

    /// The backend becomes idle; returns the stamp the stretch starts at.
    fn start_idle(&mut self, clock: impl Fn() -> Instant) -> Instant {
        let now = self.stamp(clock);
        self.idle_since = Some(now);
        now
    }

    /// Ends the window at a new stamp; returns its idle time and the stamp.
    /// An idle stretch in progress is split at the stamp.
    fn rotate(&mut self, idle: bool, clock: impl Fn() -> Instant) -> (u64, Instant) {
        let now = self.stamp(clock);
        if idle {
            if let Some(since) = self.idle_since {
                self.guest_ns += nanos(since, now);
            }
            self.idle_since = Some(now);
        }
        (std::mem::take(&mut self.guest_ns), now)
    }
}

struct Profile {
    stages: [AtomicU64; STAGES],
    background: [AtomicU64; STAGES],
    counters: [AtomicU64; COUNTERS],
    /// Threads inside a top-level stage. `0 -> 1` and `1 -> 0` happen only
    /// under [`Self::idle`]; outside it a thread only moves the count from at
    /// least 1 up, or from at least 2 down. So while the lock is held the
    /// count stays 0 if it is 0 and nonzero if it is nonzero.
    busy: AtomicU32,
    /// See [`IdleClock`]. Never taken by a scope while the backend stays busy;
    /// never held while taking [`Self::window`].
    idle: Mutex<IdleClock>,
    window: Mutex<WindowClock>,
    /// Whether the census counters ([`Counter::is_census`]) are measured.
    census: AtomicBool,
    /// Windows taken so far: a thread's `Record` sum restarts in a new one.
    windows: AtomicU64,
    /// The largest one thread's `Record` time in this window. A charge
    /// racing the rotation may land in the next window.
    record_max: AtomicU64,
}

/// One emitted window: totals over `frames` presents.
#[derive(Clone, Debug, PartialEq)]
struct Window {
    frames: u64,
    wall_ns: u64,
    guest_ns: u64,
    stages_ns: [u64; STAGES],
    background_ns: [u64; STAGES],
    counters: [u64; COUNTERS],
    deferred: DeferredTotals,
    native: Option<NativeStats>,
    /// The census counters were measured and go on the line.
    census: bool,
    /// #5918 `VICTORY_METAL_STALE_SLOTS` is on: its counters go on the line.
    stale_slots: bool,
    /// `VICTORY_METAL_FAST_COMPUTE_PLAN` on: its hits since the last line
    /// (`metal_fast_plan::HIT_KEYS`). Off, the line has no such columns.
    fast_plan: Option<[u64; 3]>,
    /// `VICTORY_METAL_INDIRECT_BATCH_RESCUED` set: its collects since the
    /// last line (`metal_indirect_batch_v2::RESCUED_KEYS`). Off, no columns.
    rescued: Option<[u64; 4]>,
    /// #5981 `VICTORY_METAL_ASYNC_AS_ENCODE` set: its census since the last
    /// line (`metal_as_async::CENSUS_KEYS`). Unset, no such columns.
    as_async: Option<[u64; super::metal_as_async::CENSUS]>,
    /// `VICTORY_METAL_STAGE_FENCE_FRAGMENT` is set: its counters go on the line.
    stage_fence: bool,
    /// The largest one thread's `Record` time; `record_ms` sums all threads.
    record_max_thread_ns: u64,
    /// L1c `VICTORY_METAL_ORDINARY_VIEW_SAME` is set: its counters go on the line.
    ordinary_view_same: bool,
}

/// Stage, background-stage and counter totals taken at a window end.
type Totals = ([u64; STAGES], [u64; STAGES], [u64; COUNTERS]);

fn nanos(from: Instant, to: Instant) -> u64 {
    to.saturating_duration_since(from).as_nanos() as u64
}

impl Profile {
    const fn new() -> Self {
        Self {
            stages: [const { AtomicU64::new(0) }; STAGES],
            background: [const { AtomicU64::new(0) }; STAGES],
            counters: [const { AtomicU64::new(0) }; COUNTERS],
            busy: AtomicU32::new(0),
            census: AtomicBool::new(false),
            windows: AtomicU64::new(0),
            record_max: AtomicU64::new(0),
            idle: Mutex::new(IdleClock {
                last: None,
                idle_since: None,
                guest_ns: 0,
            }),
            window: Mutex::new(WindowClock {
                window_start: None,
                frames: 0,
                deferred: None,
            }),
        }
    }

    fn idle(&self) -> std::sync::MutexGuard<'_, IdleClock> {
        self.idle.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One more thread inside a stage. While the backend is busy this is one
    /// CAS; the thread that ends an idle stretch credits it under the lock and
    /// returns the boundary stamp. The stamp comes before the count leaves 0,
    /// so no thread runs busy ahead of the end of the idle credit.
    fn enter_busy(&self, clock: impl Fn() -> Instant) -> Option<Instant> {
        let mut busy = self.busy.load(Ordering::Relaxed);
        while busy > 0 {
            match self.busy.compare_exchange_weak(busy, busy + 1, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return None,
                Err(seen) => busy = seen,
            }
        }
        let mut idle = self.idle();
        // Under the lock a 0 stays 0 until this store; a nonzero count means
        // another thread ended the stretch before this one got the lock.
        if self.busy.load(Ordering::Acquire) == 0 {
            let now = idle.end_idle(clock);
            self.busy.store(1, Ordering::Release);
            return Some(now);
        }
        self.busy.fetch_add(1, Ordering::AcqRel);
        None
    }

    /// One thread fewer; charges `lap` up to the returned stamp, its end.
    /// While others stay inside a stage the lap is stamped and charged before
    /// the count drops, so a later last exit cannot start idle inside it.
    /// The last one out starts an idle stretch under the lock and charges the
    /// rest of its lap before releasing it, so a rotation that sees the
    /// stretch also sees the charge.
    fn exit_busy(&self, lap: &Lap, clock: impl Fn() -> Instant) -> Instant {
        let mut charged_to = None;
        let mut busy = self.busy.load(Ordering::Relaxed);
        while busy > 1 {
            let now = *charged_to.get_or_insert_with(|| {
                let now = clock();
                self.charge(lap, now);
                now
            });
            match self.busy.compare_exchange_weak(busy, busy - 1, Ordering::Release, Ordering::Relaxed) {
                Ok(_) => return now,
                Err(seen) => busy = seen,
            }
        }
        let mut idle = self.idle();
        // Another thread may have entered or left before this one got the
        // lock; an unbalanced exit (count 0) changes nothing. Under the lock
        // the count cannot cross 0, so no rotation runs until the charge.
        let last = self.busy.try_update(Ordering::AcqRel, Ordering::Relaxed, |busy| busy.checked_sub(1)) == Ok(1);
        let now = if last { idle.start_idle(&clock) } else { charged_to.unwrap_or_else(&clock) };
        let since = charged_to.or(lap.since);
        self.charge(&Lap { since, ..*lap }, now);
        drop(idle);
        now
    }

    /// Starts the next window at a stamp read from `clock` under the idle
    /// lock; returns the ending window's idle time, the stamp and the totals.
    /// The totals are taken under the lock too, so a last exit's lap charge
    /// lands in the window that ends after its idle start, never in a later one.
    fn rotate_idle(&self, clock: impl Fn() -> Instant) -> (u64, Instant, Totals) {
        let mut idle = self.idle();
        // Under the lock the count cannot cross 0 either way.
        let is_idle = self.busy.load(Ordering::Acquire) == 0;
        let (guest_ns, now) = idle.rotate(is_idle, clock);
        (guest_ns, now, self.take_totals())
    }

    fn charge(&self, lap: &Lap, now: Instant) {
        if let Some(since) = lap.since {
            let ns = nanos(since, now);
            self.stages[lap.stage as usize].fetch_add(ns, Ordering::Relaxed);
            // Only census laps read `OWN`: off, a charge does no TLS work.
            if self.census.load(Ordering::Relaxed) {
                OWN.with(|own| own[lap.stage as usize].set(own[lap.stage as usize].get() + ns));
            }
            if lap.stage == Stage::Record {
                self.note_record(ns);
            }
        }
    }

    /// Adds `ns` to this thread's `Record` time in the window and keeps the
    /// window's largest.
    fn note_record(&self, ns: u64) {
        let window = self.windows.load(Ordering::Relaxed);
        let sum = RECORD_OWN.with(|own| {
            let (seen, sum) = own.get();
            let sum = if seen == window { sum + ns } else { ns };
            own.set((window, sum));
            sum
        });
        self.record_max.fetch_max(sum, Ordering::Relaxed);
    }

    /// The window's largest one-thread `Record` time; starts the next window.
    fn take_record_max(&self) -> u64 {
        self.windows.fetch_add(1, Ordering::Relaxed);
        self.record_max.swap(0, Ordering::Relaxed)
    }

    /// Enters `stage` and returns the stage to restore on exit. `clock` is
    /// read once: at the boundary when this ends an idle stretch, else for
    /// the lap. The lap starts at the boundary stamp, so lap and idle meet.
    fn enter(&self, lap: &mut Lap, stage: Stage, clock: impl Fn() -> Instant) -> Stage {
        let boundary = if lap.depth == 0 { self.enter_busy(&clock) } else { None };
        let now = boundary.unwrap_or_else(&clock);
        // Nothing to charge on a thread's first stage: its lap is unset.
        self.charge(lap, now);
        let previous = lap.stage;
        *lap = Lap {
            depth: lap.depth + 1,
            stage,
            since: Some(now),
        };
        previous
    }

    /// Leaves the current stage. `clock` is read once, except by a non-last
    /// top-level exit that turns out last: the last thread out ends its lap
    /// at the stamp that starts the idle stretch (see [`Self::exit_busy`]).
    fn exit(&self, lap: &mut Lap, previous: Stage, clock: impl Fn() -> Instant) {
        let depth = lap.depth - 1;
        let now = if depth == 0 {
            self.exit_busy(lap, &clock)
        } else {
            let now = clock();
            self.charge(lap, now);
            now
        };
        *lap = Lap {
            depth,
            stage: previous,
            since: (depth > 0).then_some(now),
        };
    }

    fn count(&self, counter: Counter, n: u64) {
        let slot = &self.counters[counter as usize];
        if counter.is_max() {
            slot.fetch_max(n, Ordering::Relaxed);
        } else {
            slot.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// The encode thread's totals since the last present
    /// (`victory_metal::encode_thread::take_stats`, in field order).
    fn add_encode_thread(&self, [batches, busy_us, waits, wait_us, full_waits, depth_max]: [u64; 6]) {
        for (counter, n) in [
            (Counter::EncodeThreadBatches, batches),
            (Counter::EncodeThreadBusyUs, busy_us),
            (Counter::EncodeThreadWaits, waits),
            (Counter::EncodeThreadWaitUs, wait_us),
            (Counter::EncodeThreadFullWaits, full_waits),
        ] {
            self.count(counter, n);
        }
        self.counters[Counter::EncodeThreadDepthMax as usize].fetch_max(depth_max, Ordering::Relaxed);
    }

    fn record_deferred(&self, batch: DeferredRefreshBatch) {
        let totals = batch.finish();
        let mut window = self.window.lock().unwrap_or_else(|e| e.into_inner());
        window.deferred.get_or_insert_default().merge(totals);
    }

    /// Ends a frame. Every `every` frames returns the window and starts the
    /// next at the instant `now` gives inside the rotation (see
    /// [`Self::rotate_idle`]); the first call only starts the first window.
    fn finish(
        &self,
        now: impl Fn() -> Instant,
        every: u64,
        native: impl FnOnce() -> Option<NativeStats>,
    ) -> Option<Window> {
        let mut clock = self.window.lock().unwrap_or_else(|e| e.into_inner());
        let Some(start) = clock.window_start else {
            // Idle time before the first window is dropped.
            let (_, now, _) = self.rotate_idle(now);
            clock.window_start = Some(now);
            clock.deferred = None;
            drop(clock);
            native();
            return None;
        };
        clock.frames += 1;
        if clock.frames < every.max(1) {
            return None;
        }
        let frames = std::mem::take(&mut clock.frames);
        let (guest_ns, now, (stages_ns, background_ns, counters)) = self.rotate_idle(now);
        let record_max_thread_ns = self.take_record_max();
        let deferred = clock.deferred.take().unwrap_or_default();
        clock.window_start = Some(now);
        drop(clock);
        Some(Window {
            frames,
            wall_ns: nanos(start, now),
            guest_ns,
            stages_ns,
            background_ns,
            counters,
            deferred,
            native: native(),
            census: self.census.load(Ordering::Relaxed),
            stale_slots: super::metal_stale_slots::active(),
            fast_plan: None, rescued: None, as_async: None,
            stage_fence: super::metal_stage_fence::mode() != super::metal_stage_fence::Mode::Off,
            record_max_thread_ns,
            ordinary_view_same: super::metal_view_same::ordinary_mode() != super::metal_view_same::OrdinaryMode::Off,
        })
    }

    fn take_totals(&self) -> Totals {
        let take = |slot: &AtomicU64| slot.swap(0, Ordering::Relaxed);
        let census = self.census.load(Ordering::Relaxed);
        (
            std::array::from_fn(|i| take(&self.stages[i])),
            std::array::from_fn(|i| take(&self.background[i])),
            std::array::from_fn(|i| if census || !Counter::ALL[i].is_census() { take(&self.counters[i]) } else { 0 }),
        )
    }
}

impl Window {
    fn submit_total_ns(&self) -> u64 {
        self.stages_ns.iter().sum()
    }

    fn unaccounted_ns(&self) -> i128 {
        i128::from(self.wall_ns) - i128::from(self.guest_ns) - i128::from(self.submit_total_ns())
    }

    fn line(&self, frame: u64) -> String {
        fn ms(out: &mut String, key: &str, ns: i128) {
            let _ = write!(out, " {key}_ms={:.3}", ns as f64 / 1e6);
        }
        let mut out = String::with_capacity(1024);
        let _ = write!(
            out,
            "MetalFrameProfile frame={frame} frames={}",
            self.frames
        );
        ms(&mut out, "wall", self.wall_ns.into());
        ms(&mut out, "guest_between_submits", self.guest_ns.into());
        ms(&mut out, "submit_total", self.submit_total_ns().into());
        let mut totals = self.stages_ns;
        for &stage in Stage::ALL[TOP_LEVEL_STAGES..].iter().rev() {
            totals[stage.parent() as usize] += totals[stage as usize];
        }
        for stage in Stage::ALL {
            ms(&mut out, stage.key(), totals[stage as usize].into());
        }
        ms(&mut out, "submit_setup_other", self.stages_ns[Stage::SubmitSetup as usize].into());
        ms(&mut out, "sync_heap_other", self.stages_ns[Stage::SyncHeap as usize].into());
        ms(&mut out, "present_other", self.stages_ns[Stage::Present as usize].into());
        ms(&mut out, "unaccounted", self.unaccounted_ns());
        for counter in Counter::ALL {
            if counter.is_census() && !self.census { continue; }
            if counter.is_stale_slots() && !self.stale_slots { continue; }
            if counter.is_stage_fence() && !self.stage_fence { continue; }
            if counter.is_ordinary_view_same() && !self.ordinary_view_same { continue; }
            if counter.is_tail() { continue; }
            let _ = write!(
                out,
                " {}={}",
                counter.key(),
                self.counters[counter as usize]
            );
        }
        for (key, hits) in self.fast_plan.iter().flat_map(|hits| super::metal_fast_plan::HIT_KEYS.into_iter().zip(*hits)) {
            let _ = write!(out, " {key}={hits}");
        }
        for (key, count) in self.rescued.iter().flat_map(|counts| super::metal_indirect_batch_v2::RESCUED_KEYS.into_iter().zip(*counts)) {
            let _ = write!(out, " {key}={count}");
        }
        for (key, n) in self.as_async.iter().flat_map(|c| super::metal_as_async::CENSUS_KEYS.into_iter().zip(*c)) {
            let _ = write!(out, " {key}={n}");
        }
        let batches = self.counters[Counter::XlateBatches as usize];
        let calls = self.counters[Counter::XlateBatchCalls as usize];
        let average = if batches == 0 { 0.0 } else { calls as f64 / batches as f64 };
        let _ = write!(out, " xlate_avg_batch_size={average:.2}");
        let deferred = &self.deferred;
        ms(&mut out, "deferred_boundary", deferred.phase_ns.iter().sum::<u64>().into());
        for (key, ns) in DEFERRED_PHASE_KEYS.into_iter().zip(deferred.phase_ns) {
            ms(&mut out, key, ns.into());
        }
        let [ordinary_hits, twin_hits] = deferred.hits;
        let [ordinary_misses, twin_misses] = deferred.misses;
        let _ = write!(out,
            " deferred_batches={} deferred_destinations={} deferred_ordinary_hits={ordinary_hits} \
            deferred_ordinary_misses={ordinary_misses} deferred_twin_hits={twin_hits} \
            deferred_twin_misses={twin_misses} deferred_entry_writes={} deferred_publications={}",
            deferred.batches, deferred.destinations, deferred.entry_writes, deferred.publications,
        );
        for (key, count) in DEFERRED_MISS_KEYS.into_iter().zip(deferred.miss_reasons) {
            let _ = write!(out, " {key}={count}");
        }
        // Sampled timers (VICTORY_METAL_PROFILE_SUB_SAMPLE) are scaled to all;
        // the counts of timed ones are printed beside them.
        let scale = |ns: u64, all: u64, timed: u64| if timed == 0 { 0 } else { (u128::from(ns) * u128::from(all) / u128::from(timed)) as i128 };
        ms(&mut out, "deferred_buffer_miss", scale(deferred.buffer_miss_ns, deferred.buffer_misses, deferred.buffer_misses_timed));
        let _ = write!(out, " deferred_buffer_misses={} deferred_buffer_misses_timed={}", deferred.buffer_misses, deferred.buffer_misses_timed);
        let subs = &deferred.subs;
        for ((key, count_key), ((ns, sampled), count)) in DEFERRED_SUB_KEYS.into_iter().zip(DEFERRED_SUB_COUNT_KEYS)
            .zip(subs.ns.into_iter().zip(subs.sampled_ns).zip(subs.counts))
        {
            ms(&mut out, key, i128::from(ns) + scale(sampled, subs.slots, subs.timed_slots));
            let _ = write!(out, " {count_key}={count}");
        }
        let _ = write!(out, " deferred_sub_slots={} deferred_sub_slots_timed={} deferred_sub_sample={}",
            subs.slots, subs.timed_slots, sub_sample());
        let _ = write!(out, " deferred_vm_queries={}", subs.vm_queries);
        ms(&mut out, "deferred_vm_query", subs.vm_query_ns.into());
        for (key, count) in DEFERRED_FAST_KEYS.into_iter().zip(subs.fast) {
            let _ = write!(out, " {key}={count}");
        }
        let native = self.native.clone().unwrap_or_default();
        let _ = write!(
            out,
            " render_encoders={} compute_encoders={} blit_encoders={} tex_allocs={} buf_allocs={} unix_calls={} \
             gpu_stats={} gpu_cb_count={} gpu_committed_cbs={} gpu_failed_cbs={}",
            native.render_encoders,
            native.compute_encoders,
            native.blit_encoders,
            native.textures,
            native.buffers,
            native.unix_calls,
            u8::from(self.native.is_some()),
            native.completed_cbs,
            native.committed_cbs,
            native.failed_cbs,
        );
        ms(&mut out, "gpu_exec", native.gpu_exec_ns.into());
        ms(&mut out, "gpu_exec_max", native.gpu_exec_max_ns.into());
        ms(&mut out, "gpu_span", native.gpu_span_ns.into());
        ms(
            &mut out,
            "gpu_queue_delay",
            native.gpu_queue_delay_ns.into(),
        );
        ms(&mut out, "encode_native_cpu", native.encode_native_cpu_ns.into());
        ms(&mut out, "encode_native_wall", native.encode_native_wall_ns.into());
        ms(&mut out, "encode_cross", native.encode_cross_ns.into());
        for stage in Stage::ALL {
            let ns = self.background_ns[stage as usize];
            if ns != 0 {
                ms(&mut out, &format!("bg_{}", stage.key()), ns.into());
            }
        }
        for (i, (name, calls)) in native.unix_top.iter().enumerate() {
            let _ = write!(out, "{}{name}:{calls}", if i == 0 { " unix_top=" } else { "," });
        }
        ms(&mut out, "record_max_thread", self.record_max_thread_ns.into());
        for counter in Counter::ALL.into_iter().filter(|c| c.is_tail()) {
            let _ = write!(out, " {}={}", counter.key(), self.counters[counter as usize]);
        }
        out
    }
}

// The process-wide profile, used only by the Windows backend.
#[cfg(windows)]
mod live {
    use super::*;
    use std::cell::Cell;
    use std::marker::PhantomData;
    use std::sync::OnceLock;

    static PROFILE: Profile = Profile::new();
    static BREAKS: BreakCounts = BreakCounts::new();

    pub(crate) fn breaks_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        enabled() && *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_ENCODER_BREAKS").as_deref() != Some(std::ffi::OsStr::new("0")))
    }

    pub(crate) fn encoder_break(why: EncoderBreak, count: u64) {
        if breaks_enabled() { BREAKS.add(why, count); }
    }


    thread_local! {
        static LAP: Cell<Lap> = const { Cell::new(Lap::IDLE) };
    }

    /// Whether `VICTORY_METAL_FRAME_PROFILE=1`. The first true check also turns
    /// on victorymetal's GPU timing.
    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var_os("VICTORY_METAL_FRAME_PROFILE").is_some_and(|v| v == "1");
            #[cfg(windows)]
            if on {
                let native = victory_metal::frame_profile::enable();
                tracing::info!(native, every = every(), "Metal frame profile on");
            }
            on
        })
    }

    fn every() -> u64 {
        static EVERY: OnceLock<u64> = OnceLock::new();
        *EVERY.get_or_init(|| {
            std::env::var("VICTORY_METAL_FRAME_PROFILE_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .max(1)
        })
    }

    /// Charges this thread's time to `stage` until the guard drops.
    #[must_use]
    pub(crate) struct StageGuard {
        previous: Option<Stage>,
        _thread: PhantomData<*const ()>,
    }

    impl Drop for StageGuard {
        fn drop(&mut self) {
            if let Some(previous) = self.previous {
                LAP.with(|cell| {
                    let mut lap = cell.get();
                    PROFILE.exit(&mut lap, previous, Instant::now);
                    cell.set(lap);
                });
            }
        }
    }

    const INERT: StageGuard = StageGuard {
        previous: None,
        _thread: PhantomData,
    };

    fn enter(stage: Stage, top_level: bool) -> StageGuard {
        if !enabled() {
            return INERT;
        }
        LAP.with(|cell| {
            let mut lap = cell.get();
            if !top_level && lap.depth == 0 {
                return INERT;
            }
            let previous = PROFILE.enter(&mut lap, stage, Instant::now);
            cell.set(lap);
            StageGuard {
                previous: Some(previous),
                _thread: PhantomData,
            }
        })
    }

    /// An entry point of backend work on this thread (a submission, a present,
    /// a pipeline lookup while recording). Marks the backend busy.
    pub(crate) fn scope(stage: Stage) -> StageGuard {
        enter(stage, true)
    }

    /// A sub-stage of the work this thread is already doing. Inert on threads
    /// outside a [`scope`], such as the completion worker, so shared helpers
    /// can use it.
    pub(crate) fn nested(stage: Stage) -> StageGuard {
        enter(stage, false)
    }

    /// Time on a helper thread (completion worker), logged as `bg_<stage>_ms`
    /// beside the frame budget rather than in it.
    #[must_use]
    pub(crate) struct BackgroundGuard(Option<(Stage, Instant)>);

    impl Drop for BackgroundGuard {
        fn drop(&mut self) {
            if let Some((stage, start)) = self.0 {
                PROFILE.background[stage as usize]
                    .fetch_add(nanos(start, Instant::now()), Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn background(stage: Stage) -> BackgroundGuard {
        BackgroundGuard(enabled().then(|| (stage, Instant::now())))
    }

    /// Whether a [`nested`] stage would charge this thread now (the profile
    /// on, inside a [`scope`]): `metal_fence_sites` measures only there.
    pub(crate) fn charged() -> bool {
        enabled() && LAP.with(|cell| cell.get().depth != 0)
    }

    /// Whether this thread is charging `sync_heap` or one of its details now.
    pub(crate) fn in_sync_heap() -> bool {
        LAP.with(|cell| {
            let lap = cell.get();
            lap.depth != 0 && lap.stage.parent().parent() == Stage::SyncHeap
        })
    }

    /// This thread's stage and its own time so far (`None` off or outside
    /// any stage); [`own_time_of`] later gives the time charged to it since.
    /// Called only by a census lap, so it turns on [`Profile::census`] (and
    /// with it the `OWN` charges) before the first present sets it.
    pub(crate) fn own_time() -> Option<(Stage, u64)> {
        if !enabled() { return None; }
        PROFILE.census.store(true, Ordering::Relaxed);
        LAP.with(|cell| {
            let lap = cell.get();
            (lap.depth != 0).then(|| (lap.stage, own_ns(&lap, lap.stage, Instant::now())))
        })
    }

    pub(crate) fn own_time_of(stage: Stage) -> u64 {
        LAP.with(|cell| own_ns(&cell.get(), stage, Instant::now()))
    }

    pub(crate) fn count(counter: Counter, n: u64) {
        if n != 0 && enabled() {
            PROFILE.count(counter, n);
        }
    }

    /// Wall microseconds into `counter` from now until dropped (inert
    /// unless the profile is on).
    #[must_use]
    pub(crate) fn count_us(counter: Counter) -> CountUs {
        CountUs(enabled().then(|| (counter, Instant::now())))
    }

    pub(crate) struct CountUs(Option<(Counter, Instant)>);

    /// `f`'s result and its wall microseconds (0 unless the profile is on,
    /// whatever `VICTORY_METAL_CLOCK_DIET` says): for a census that goes on
    /// the profile line only.
    pub(crate) fn wall_us<R>(f: impl FnOnce() -> R) -> (R, u64) {
        let start = enabled().then(Instant::now);
        let out = f();
        (out, start.map_or(0, |s| s.elapsed().as_micros() as u64))
    }

    impl Drop for CountUs {
        fn drop(&mut self) {
            if let Some((counter, start)) = self.0 {
                PROFILE.count(counter, start.elapsed().as_micros() as u64);
            }
        }
    }

    pub(in crate::backend) fn record_deferred(batch: DeferredRefreshBatch) {
        PROFILE.record_deferred(batch);
    }

    /// The title's present, as a [`scope`]. Dropping it ends the frame and
    /// logs the line when the window is complete.
    #[must_use]
    pub(crate) struct PresentScope {
        stage: Option<StageGuard>,
        frame: u64,
    }

    impl PresentScope {
        pub(crate) fn set_frame(&mut self, frame: u64) {
            self.frame = frame;
        }
    }

    pub(crate) fn present() -> PresentScope {
        PresentScope {
            stage: enabled().then(|| scope(Stage::Present)),
            frame: 0,
        }
    }

    impl Drop for PresentScope {
        fn drop(&mut self) {
            // Bet A's guest memory line, only while its switches are on.
            super::super::metal_pool::log_present(self.frame);
            // VICTORY_METAL_TBDR_PLANE_CENSUS: unwritten planes loaded and stored, only while it is on.
            super::super::metal_tbdr_plane_census::log_present(self.frame);
            // VICTORY_METAL_VIEW_CONST_FAST (lever C4): its view-read counts, only while it is on.
            crate::descriptor::log_view_reads(self.frame);
            // E11 (`VICTORY_METAL_PURE_FIXED_LAPS=1`): pure_pass fixed-part laps, independent of frame profile and clock diet.
            super::super::metal_pure_fixed_laps::log_present(self.frame);
            let Some(stage) = self.stage.take() else {
                return;
            };
            drop(stage);
            #[cfg(windows)]
            {
                let s = victory_metal::encode_thread::take_stats();
                PROFILE.add_encode_thread([s.batches, s.busy_us, s.waits, s.wait_us, s.full_waits, s.depth_max]);
            }
            #[cfg(windows)]
            let native = take_native;
            #[cfg(not(windows))]
            let native = || None;
            PROFILE.census.store(super::super::metal_plan_scratch::census(), Ordering::Relaxed);
            if let Some(mut window) = PROFILE.finish(Instant::now, every(), native) {
                window.fast_plan = super::super::metal_fast_plan::enabled().then(super::super::metal_fast_plan::take_hits);
                window.rescued = super::super::metal_indirect_batch_v2::rescued_mode()
                    .map(|_| super::super::metal_indirect_batch_v2::take_rescued());
                window.as_async = (super::super::metal_as_async::mode() != super::super::metal_as_async::Mode::Off)
                    .then(super::super::metal_as_async::take_census);
                if breaks_enabled() {
                    tracing::info!("{} breaks={} elision_violations={}", window.line(self.frame), BREAKS.take(),
                        victory_metal::CommandBuffer::take_elision_violations());
                } else { tracing::info!("{}", window.line(self.frame)); }
                if let Some(line) = super::super::metal_refresh_ahead::take_line(self.frame, window.frames) {
                    tracing::info!("{line}");
                }
                if let Some(line) = crate::up_census::take_line(self.frame, window.frames) {
                    tracing::info!("{line}");
                }
                let mode = super::super::metal_direct_pin::mode_name();
                if let Some(line) = super::super::metal_dual_name::take_line(self.frame, window.frames, mode) {
                    tracing::info!("{line}");
                }
            }
        }
    }
}

#[cfg(windows)]
pub(crate) use live::{background, breaks_enabled, charged, encoder_break, count, count_us, enabled, in_sync_heap, nested, own_time, own_time_of, present, scope, wall_us};
#[cfg(windows)]
pub(super) use live::record_deferred;

#[cfg(windows)]
pub(super) fn note_submit_scratch(before: usize, len: usize, after: usize) {
    if len == 0 { return; }
    let counter = if before == 0 {
        Counter::SubmitScratchFreshBuffers
    } else if after > before {
        Counter::SubmitScratchGrownBuffers
    } else {
        Counter::SubmitScratchReusedBuffers
    };
    count(counter, 1);
}

#[cfg(windows)]
pub(crate) fn note_pass(cb: &victory_metal::CommandBuffer, kind: char, hash: &str) {
    if enabled() {
        cb.profile_pass(kind, hash);
    }
}

#[cfg(windows)]
pub(crate) fn note_translation(cb: &victory_metal::CommandBuffer) {
    if enabled() {
        cb.profile_translation();
    }
}

/// Counts translations of indirect arguments.
#[cfg(windows)]
pub(crate) fn note_indirect(stats: &victory_metal::indirect::IndirectSiteStats) {
    for (counter, n) in [
        (Counter::IndirectHelpers, stats.helpers),
        (Counter::IndirectCalls, stats.calls),
        (Counter::IndirectRecords, stats.records),
        (Counter::IndirectBatchedRuns, stats.batched_runs),
        (Counter::IndirectBatchedCalls, stats.batched_calls),
        (Counter::IndirectBreakDispatch, stats.break_dispatch),
        (Counter::IndirectBreakChunk, stats.break_chunk),
        (Counter::IndirectBreakTable, stats.break_table),
        (Counter::IndirectBreakAddress, stats.break_address),
    ] {
        count(counter, n);
    }
}

#[cfg(windows)]
pub(crate) fn note_event(cb: &victory_metal::CommandBuffer) {
    if enabled() {
        cb.profile_event();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::time::Duration;

    /// The O1 split of `submit_heaps_wait_us_other` and E1's indirect columns with nothing
    /// charged: the end of every line.
    const O1_ZEROS: &str = " submit_heaps_wait_us_other_record_heap=0 submit_heaps_wait_us_other_view_tables=0 submit_heaps_wait_us_other_half_twin=0 submit_heaps_wait_us_other_memory_run=0 submit_heaps_wait_us_other_refresh_slots=0 submit_heaps_wait_us_other_retire_backing=0 submit_heaps_wait_us_other_other=0 submit_heaps_wait_us_other_in_intent=0 submit_heaps_wait_us_other_after_intent=0 submit_heaps_waits_other_record_heap=0 submit_heaps_waits_other_view_tables=0 submit_heaps_waits_other_half_twin=0 submit_heaps_waits_other_memory_run=0 submit_heaps_waits_other_refresh_slots=0 submit_heaps_waits_other_retire_backing=0 submit_heaps_waits_other_other=0 submit_heaps_waits_other_in_intent=0 submit_heaps_waits_other_after_intent=0 indirect_mesh_zero_axis=0 indirect_mesh_3d=0 indirect_inst_max=0 indirect_verts_inst_max=0 indirect_inst_dropped=0 indirect_draw_untranslated=0";

    fn at(base: Instant, us: u64) -> Instant {
        base + Duration::from_micros(us)
    }

    #[test]
    fn nested_stages_split_time_without_overlap() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        assert_eq!(profile.finish(|| t, 1, || None), None);
        // 0..100 guest, 100..1000 submit with a draw pass and a depth sync inside it.
        let outer = profile.enter(&mut lap, Stage::SyncHeap, || at(t, 100));
        let draw = profile.enter(&mut lap, Stage::EncodeDraw, || at(t, 300));
        let depth = profile.enter(&mut lap, Stage::DepthSync, || at(t, 400));
        profile.exit(&mut lap, depth, || at(t, 450));
        profile.exit(&mut lap, draw, || at(t, 900));
        profile.exit(&mut lap, outer, || at(t, 1000));
        assert_eq!(lap.depth, 0);
        // 1000..1600 guest, 1600..2000 present with a fence wait.
        let present = profile.enter(&mut lap, Stage::Present, || at(t, 1600));
        let wait = profile.enter(&mut lap, Stage::FenceWait, || at(t, 1700));
        profile.exit(&mut lap, wait, || at(t, 1950));
        profile.exit(&mut lap, present, || at(t, 2000));

        let window = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!(window.frames, 1);
        assert_eq!(window.wall_ns, 2_000_000);
        assert_eq!(window.guest_ns, 700_000);
        let stage = |s: Stage| window.stages_ns[s as usize] / 1000;
        assert_eq!(stage(Stage::SyncHeap), 300);
        assert_eq!(stage(Stage::EncodeDraw), 550);
        assert_eq!(stage(Stage::DepthSync), 50);
        assert_eq!(stage(Stage::Present), 150);
        assert_eq!(stage(Stage::FenceWait), 250);
        assert_eq!(window.submit_total_ns(), 1_300_000);
        assert_eq!(window.unaccounted_ns(), 0);
    }

    #[test]
    fn gpu_profile_lines_stay_out_of_present_other() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);
        let present = profile.enter(&mut lap, Stage::Present, || at(t, 100));
        let lines = profile.enter(&mut lap, Stage::PresentGpuProfile, || at(t, 150));
        profile.exit(&mut lap, lines, || at(t, 950));
        profile.exit(&mut lap, present, || at(t, 1000));
        let line = profile.finish(|| at(t, 1000), 1, || None).unwrap().line(1);
        for field in ["present_ms=0.900", "present_gpu_profile_ms=0.800", "present_other_ms=0.100"] {
            assert!(line.split_whitespace().any(|word| word == field), "missing {field}: {line}");
        }
    }

    #[test]
    fn recording_is_separate_from_sync_heap_and_guest_budget() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);

        let record = profile.enter(&mut lap, Stage::Record, || at(t, 100));
        let heap = profile.enter(&mut lap, Stage::HeapDrain, || at(t, 200));
        let texture = profile.enter(&mut lap, Stage::TextureFor, || at(t, 250));
        let upload = profile.enter(&mut lap, Stage::Upload, || at(t, 300));
        let fence = profile.enter(&mut lap, Stage::FenceWait, || at(t, 350));
        profile.exit(&mut lap, fence, || at(t, 400));
        profile.exit(&mut lap, upload, || at(t, 450));
        profile.exit(&mut lap, texture, || at(t, 500));
        profile.exit(&mut lap, heap, || at(t, 550));
        profile.exit(&mut lap, record, || at(t, 600));

        let setup = profile.enter(&mut lap, Stage::SubmitSetup, || at(t, 700));
        let lock = profile.enter(&mut lap, Stage::NativeLockWait, || at(t, 750));
        profile.exit(&mut lap, lock, || at(t, 800));
        let plan = profile.enter(&mut lap, Stage::SubmitHeapUse, || at(t, 810));
        profile.exit(&mut lap, plan, || at(t, 840));
        let sync = profile.enter(&mut lap, Stage::SubmitHeapSync, || at(t, 840));
        let deferred = profile.enter(&mut lap, Stage::SubmitDeferredRefresh, || at(t, 850));
        let upload = profile.enter(&mut lap, Stage::Upload, || at(t, 870));
        profile.exit(&mut lap, upload, || at(t, 890));
        profile.exit(&mut lap, deferred, || at(t, 900));
        profile.exit(&mut lap, sync, || at(t, 920));
        profile.exit(&mut lap, setup, || at(t, 950));
        let release = profile.enter(&mut lap, Stage::ReleasingWait, || at(t, 950));
        profile.exit(&mut lap, release, || at(t, 1000));
        let present = profile.enter(&mut lap, Stage::Present, || at(t, 1000));
        let drawable = profile.enter(&mut lap, Stage::DrawableWait, || at(t, 1100));
        profile.exit(&mut lap, drawable, || at(t, 1200));
        profile.exit(&mut lap, present, || at(t, 1300));
        profile.count(Counter::PresentDrains, 1);
        profile.count(Counter::CpuCopyDrains, 2);
        profile.count(Counter::VramDrains, 3);
        profile.count(Counter::CbEncoders, 18);
        profile.count(Counter::CbEncoders, 4);
        profile.count(Counter::CbEncodersMax, 18);
        profile.count(Counter::CbEncodersMax, 4);
        // Two presents' worth of encode-thread totals: sums, and a maximum.
        profile.add_encode_thread([3, 900, 2, 40, 1, 4]);
        profile.add_encode_thread([5, 1100, 1, 10, 0, 2]);

        let window = profile.finish(|| at(t, 1400), 1, || None).unwrap();
        assert_eq!(window.guest_ns, 300_000);
        assert_eq!(window.submit_total_ns(), 1_100_000);
        assert_eq!(window.unaccounted_ns(), 0);
        let line = window.line(1);
        for field in [
            "guest_between_submits_ms=0.300", "submit_total_ms=1.100",
            "sync_heap_ms=0.600", "present_ms=0.300", "fence_wait_ms=0.050",
            "record_ms=0.150", "submit_setup_ms=0.180", "heap_drain_ms=0.100",
            "submit_setup_other_ms=0.090", "submit_heap_use_ms=0.030",
            "submit_heap_sync_ms=0.030", "submit_deferred_refresh_ms=0.030",
            "texture_for_ms=0.100", "upload_ms=0.120", "native_lock_wait_ms=0.050",
            "releasing_wait_ms=0.050", "drawable_wait_ms=0.100",
            "sync_heap_other_ms=0.000", "present_other_ms=0.200",
            "present_drains=1", "cpu_copy_drains=2", "vram_drains=3",
            "cb_encoders=22", "cb_encoders_max=18",
            "encode_thread_batches=8", "encode_thread_busy_us=2000", "encode_thread_waits=3",
            "encode_thread_wait_us=50", "encode_thread_full_waits=1", "encode_thread_depth_max=4",
        ] {
            assert!(line.split_whitespace().any(|word| word == field), "missing {field}: {line}");
        }
        let next = profile.finish(|| at(t, 1500), 1, || None).unwrap();
        assert_eq!(next.stages_ns, [0; STAGES]);
        assert_eq!(next.counters, [0; COUNTERS]);
    }

    #[test]
    fn deferred_phases_and_slot_counts_reconcile_across_batches() {
        let profile = Profile::new();
        let t = Instant::now();
        profile.record_deferred(DeferredRefreshBatch::new(0, t));
        assert_eq!(profile.finish(|| t, 2, || None), None);

        let mut lap = Lap::IDLE;
        let deferred = profile.enter(&mut lap, Stage::SubmitDeferredRefresh, || at(t, 100));
        let mut first = DeferredRefreshBatch::new(4, at(t, 100));
        first.hit(DeferredKind::Ordinary);
        first.miss(DeferredKind::Ordinary, DeferredMiss::Buffer, true, true);
        first.lap(DeferredPhase::Ordinary, at(t, 300));
        first.hit(DeferredKind::Twin);
        first.miss(DeferredKind::Twin, DeferredMiss::Contended, false, false);
        first.lap(DeferredPhase::Twin, at(t, 400));
        let upload = profile.enter(&mut lap, Stage::Upload, || at(t, 420));
        profile.exit(&mut lap, upload, || at(t, 500));
        first.lap(DeferredPhase::UploadFinish, at(t, 520));
        first.lap(DeferredPhase::Publish, at(t, 550));
        profile.exit(&mut lap, deferred, || at(t, 550));
        profile.record_deferred(first);
        assert_eq!(profile.finish(|| at(t, 600), 2, || None), None);

        let deferred = profile.enter(&mut lap, Stage::SubmitDeferredRefresh, || at(t, 700));
        let mut second = DeferredRefreshBatch::new(2, at(t, 700));
        second.miss(DeferredKind::Ordinary, DeferredMiss::NoRecord, true, false);
        second.miss(DeferredKind::Ordinary, DeferredMiss::InvalidDestination, false, false);
        second.lap(DeferredPhase::Ordinary, at(t, 800));
        second.lap(DeferredPhase::Twin, at(t, 800));
        second.lap(DeferredPhase::UploadFinish, at(t, 800));
        second.lap(DeferredPhase::Publish, at(t, 800));
        profile.exit(&mut lap, deferred, || at(t, 800));
        profile.record_deferred(second);

        let window = profile.finish(|| at(t, 900), 2, || None).unwrap();
        let totals = &window.deferred;
        assert_eq!(totals.destinations, totals.hits.iter().sum::<u64>() + totals.misses.iter().sum::<u64>());
        assert_eq!(totals.misses.iter().sum::<u64>(), totals.miss_reasons.iter().sum::<u64>());
        assert_eq!(totals.phase_ns.iter().sum::<u64>(), window.submit_total_ns());
        assert_eq!(window.unaccounted_ns(), 0);
        let line = window.line(2);
        for field in [
            "deferred_boundary_ms=0.550", "deferred_ordinary_ms=0.300", "deferred_twin_ms=0.100",
            "deferred_upload_finish_ms=0.120", "deferred_publish_ms=0.030",
            "submit_deferred_refresh_ms=0.470", "upload_ms=0.080",
            "deferred_batches=2", "deferred_destinations=6", "deferred_entry_writes=2", "deferred_publications=1",
            "deferred_ordinary_hits=1", "deferred_ordinary_misses=3",
            "deferred_twin_hits=1", "deferred_twin_misses=1",
            "deferred_miss_contended=1", "deferred_miss_buffer=1",
            "deferred_miss_no_record=1", "deferred_miss_invalid_destination=1",
        ] {
            assert!(line.split_whitespace().any(|word| word == field), "missing {field}: {line}");
        }
        let next = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        assert_eq!(next.deferred, DeferredTotals::default());
    }

    #[test]
    fn sub_phases_time_one_slot_in_the_rate_and_count_every_scope() {
        assert_eq!([sub_sample_for(None), sub_sample_for(Some("1")), sub_sample_for(Some("0")), sub_sample_for(Some("x"))], [16, 1, 0, 16]);
        let mut laps = SubLaps::IDLE;
        laps.start();
        for _ in 0..8 {
            let slot = laps.enter_sampled(DeferredSub::Slot, 4);
            let encode = laps.enter_sampled(DeferredSub::Encode, 4);
            laps.exit_sampled(&encode);
            std::mem::forget(encode);
            laps.exit_sampled(&slot);
            std::mem::forget(slot);
        }
        // A scope outside any slot is always timed.
        let publish = laps.enter_sampled(DeferredSub::Publish, 4);
        assert!(publish.timed && !publish.opens_slot);
        laps.exit_sampled(&publish);
        std::mem::forget(publish);
        let totals = laps.finish();
        assert_eq!((totals.slots, totals.timed_slots), (8, 2));
        assert_eq!(totals.counts[DeferredSub::Slot as usize], 8);
        assert_eq!(totals.counts[DeferredSub::Encode as usize], 8);
        assert_eq!(totals.counts[DeferredSub::Publish as usize], 1);
        // Rate 1: every slot timed (the exact timers).
        let mut exact = SubLaps::IDLE;
        exact.start();
        for _ in 0..3 {
            let slot = exact.enter_sampled(DeferredSub::Slot, 1);
            assert!(slot.timed);
            exact.exit_sampled(&slot);
            std::mem::forget(slot);
        }
        assert_eq!(exact.finish().timed_slots, 3);
    }

    #[test]
    fn the_clock_diet_counts_every_sub_phase_and_times_none() {
        let mut laps = SubLaps::IDLE;
        laps.start();
        for _ in 0..8 {
            let slot = laps.enter_dieted(DeferredSub::Slot, 1, true);
            let encode = laps.enter_dieted(DeferredSub::Encode, 1, true);
            assert!(!slot.timed && !encode.timed);
            laps.exit_sampled(&encode);
            std::mem::forget(encode);
            laps.exit_sampled(&slot);
            std::mem::forget(slot);
        }
        // Outside a slot too: no clock.
        let publish = laps.enter_dieted(DeferredSub::Publish, 1, true);
        assert!(!publish.timed);
        laps.exit_sampled(&publish);
        std::mem::forget(publish);
        assert_eq!(laps.since, None, "no clock was read");
        let totals = laps.finish();
        assert_eq!((totals.slots, totals.timed_slots), (8, 0));
        assert_eq!(totals.counts[DeferredSub::Slot as usize], 8);
        assert_eq!(totals.counts[DeferredSub::Encode as usize], 8);
        assert_eq!(totals.counts[DeferredSub::Publish as usize], 1);
        assert!(totals.ns.iter().all(|&ns| ns == 0));
        // Off, the same scopes time as before.
        let mut fed = SubLaps::IDLE;
        fed.start();
        let slot = fed.enter_dieted(DeferredSub::Slot, 1, false);
        assert!(slot.timed);
        fed.exit_sampled(&slot);
        std::mem::forget(slot);
        assert_eq!(fed.finish().timed_slots, 1);
    }

    #[test]
    fn slot_miss_sub_phases_are_exclusive_laps_of_the_batch_thread() {
        // A positive rate, not VICTORY_METAL_PROFILE_SUB_SAMPLE: tick 0 is timed.
        const RATE: u32 = 16;
        let laps = |f: &dyn Fn()| {
            let profile = Profile::new();
            let t = Instant::now();
            profile.finish(|| t, 1, || None);
            let mut batch = DeferredRefreshBatch::new(1, t);
            f();
            batch.buffer_miss(Some(5_000));
            profile.record_deferred(batch);
            profile.finish(Instant::now, 1, || None).unwrap().deferred
        };
        // Outside a batch the guards are inert.
        drop(sub_at(DeferredSub::Slot, RATE));
        let totals = laps(&|| {
            let slot = sub_at(DeferredSub::Slot, RATE);
            {
                let _encode = sub_at(DeferredSub::Encode, RATE);
                let _bind = sub_at(DeferredSub::WindowBind, RATE);
                std::thread::sleep(Duration::from_millis(2));
            }
            fast_event(FastEvent::Hit);
            fast_event(FastEvent::Fill);
            fast_event(FastEvent::Hit);
            drop(slot);
            drop(sub_at(DeferredSub::Publish, RATE));
        });
        let subs = totals.subs;
        let count = |s: DeferredSub| subs.counts[s as usize];
        assert_eq!([count(DeferredSub::Slot), count(DeferredSub::Encode), count(DeferredSub::WindowBind),
            count(DeferredSub::Publish), count(DeferredSub::Record)], [1, 1, 1, 1, 0]);
        // The sleep is charged to the innermost phase only (the first slot is timed).
        let ns = |s: DeferredSub| subs.ns[s as usize] + subs.sampled_ns[s as usize];
        assert_eq!((subs.slots, subs.timed_slots), (1, 1));
        assert!(ns(DeferredSub::WindowBind) >= 2_000_000, "{subs:?}");
        assert!(ns(DeferredSub::Encode) < 1_000_000, "{subs:?}");
        assert_eq!(subs.fast, [2, 1, 0]);
        assert_eq!((totals.buffer_misses, totals.buffer_miss_ns), (1, 5_000));
        // The batch ended: the thread's laps start again empty.
        assert!(!SUBS.with_borrow(|laps| laps.active));
        assert_eq!(laps(&|| ()).subs, SubTotals::default());
        let window = Window {
            frames: 1, wall_ns: 1, guest_ns: 0, stages_ns: [0; STAGES], background_ns: [0; STAGES],
            counters: [0; COUNTERS], deferred: totals, native: None, census: false, stale_slots: false,
            fast_plan: None, rescued: None, as_async: None,
            stage_fence: false,
            record_max_thread_ns: 0,
            ordinary_view_same: false,
        };
        let line = window.line(1);
        for field in ["deferred_buffer_misses=1", "deferred_buffer_miss_ms=0.005", "deferred_sub_slot_n=1",
            "deferred_sub_window_bind_n=1", "deferred_fast_hits=2", "deferred_fast_fills=1", "deferred_fast_stale=0",
            "deferred_vm_queries=0"] {
            assert!(line.split_whitespace().any(|word| word == field), "missing {field}: {line}");
        }
    }

    #[test]
    fn overlapping_threads_show_as_negative_unaccounted() {
        let profile = Profile::new();
        let t = Instant::now();
        let (mut a, mut b) = (Lap::IDLE, Lap::IDLE);
        profile.finish(|| t, 1, || None);
        let pa = profile.enter(&mut a, Stage::EncodeCompute, || at(t, 0));
        let pb = profile.enter(&mut b, Stage::PsoLookup, || at(t, 200));
        profile.exit(&mut b, pb, || at(t, 600));
        profile.exit(&mut a, pa, || at(t, 800));
        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        assert_eq!(window.guest_ns, 200_000);
        assert_eq!(window.submit_total_ns(), 1_200_000);
        assert_eq!(window.unaccounted_ns(), -400_000);
    }

    #[test]
    fn windows_of_several_frames_carry_totals_and_reset() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        let takes = Cell::new(0);
        let take = || {
            takes.set(takes.get() + 1);
            Some(NativeStats {
                unix_calls: 42,
                ..Default::default()
            })
        };
        // Starting the first window discards whatever victorymetal gathered before it.
        assert_eq!(profile.finish(|| t, 3, take), None);
        assert_eq!(takes.get(), 1);
        for frame in 0..3 {
            let start = frame * 1000;
            let p = profile.enter(&mut lap, Stage::EncodeDraw, || at(t, start + 100));
            profile.exit(&mut lap, p, || at(t, start + 600));
            profile.count(Counter::Draws, 10);
            let finished = profile.finish(|| at(t, start + 1000), 3, take);
            assert_eq!(finished.is_some(), frame == 2);
            assert_eq!(takes.get(), if frame == 2 { 2 } else { 1 });
            if let Some(window) = finished {
                assert_eq!(window.frames, 3);
                assert_eq!(window.wall_ns, 3_000_000);
                assert_eq!(window.guest_ns, 1_500_000);
                assert_eq!(window.stages_ns[Stage::EncodeDraw as usize], 1_500_000);
                assert_eq!(window.counters[Counter::Draws as usize], 30);
                assert_eq!(window.native.unwrap().unix_calls, 42);
            }
        }
        let p = profile.enter(&mut lap, Stage::Commit, || at(t, 3100));
        profile.exit(&mut lap, p, || at(t, 3200));
        let next = profile.finish(|| at(t, 4000), 1, || None).unwrap();
        assert_eq!(next.counters[Counter::Draws as usize], 0);
        assert_eq!(next.stages_ns[Stage::Commit as usize], 100_000);
        assert_eq!(next.unaccounted_ns(), 0);
    }

    /// W12-134b: a census lap around a commit (the reclaim `flush_open`)
    /// counts the setup stage's own time, not the commit's.
    #[test]
    fn own_time_leaves_out_nested_commits() {
        let profile = Profile::new();
        profile.census.store(true, Ordering::Relaxed);
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        let outer = profile.enter(&mut lap, Stage::SubmitSetup, || at(t, 0));
        let start = own_ns(&lap, Stage::SubmitSetup, at(t, 100));
        let p = profile.enter(&mut lap, Stage::Commit, || at(t, 150));
        profile.exit(&mut lap, p, || at(t, 950));
        let end = own_ns(&lap, Stage::SubmitSetup, at(t, 1000));
        // 1000 us of wall, 800 of them committing.
        assert_eq!(end - start, 100_000);
        profile.exit(&mut lap, outer, || at(t, 1100));
    }

    /// W12-134b: with the census off a charge leaves `OWN` alone.
    #[test]
    fn census_off_charges_skip_own() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        let before = OWN.with(|own| own[Stage::SubmitSetup as usize].get());
        let outer = profile.enter(&mut lap, Stage::SubmitSetup, || at(t, 0));
        let p = profile.enter(&mut lap, Stage::Commit, || at(t, 100));
        profile.exit(&mut lap, p, || at(t, 200));
        profile.exit(&mut lap, outer, || at(t, 300));
        assert_eq!(OWN.with(|own| own[Stage::SubmitSetup as usize].get()), before);
        assert_eq!(profile.stages[Stage::SubmitSetup as usize].load(Ordering::Relaxed), 200_000);
    }

    /// W12-134b: with the census off its 21 counters are neither taken
    /// from the profile nor written as zeros it never measured.
    #[test]
    fn census_off_emits_no_census_fields() {
        let census: Vec<Counter> = Counter::ALL.into_iter().filter(|c| c.is_census()).collect();
        assert_eq!(census.len(), 21);
        assert!(census.iter().all(|c| c.key().starts_with("plan_census_") || c.key().starts_with("view_snapshot_")));
        let t = Instant::now();
        let profile = Profile::new();
        profile.finish(|| t, 1, || None);
        profile.count(Counter::PlanCensusMergeNs, 5);
        profile.count(Counter::Draws, 2);
        let off = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        assert!(!off.census);
        assert_eq!(off.counters[Counter::PlanCensusMergeNs as usize], 0);
        assert_eq!(off.counters[Counter::Draws as usize], 2);
        let line = off.line(1);
        for counter in &census {
            assert!(!line.contains(&format!(" {}=", counter.key())), "{line}");
        }
        assert!(line.contains(" draws=2 "), "{line}");
        profile.census.store(true, Ordering::Relaxed);
        profile.count(Counter::PlanCensusMergeNs, 7);
        let on = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        // Off, the stray 5 stayed untaken in its slot (the census flag never
        // changes in a run, and nothing counts into it while off).
        assert_eq!(on.counters[Counter::PlanCensusMergeNs as usize], 12);
        assert!(on.line(2).contains(" plan_census_merge_ns=12 "));
    }

    /// #5918: the `stale_slots_*` fields go on the line only with the lever on.
    #[test]
    fn stale_slots_fields_only_with_the_lever() {
        let t = Instant::now();
        let profile = Profile::new();
        profile.finish(|| t, 1, || None);
        profile.count(Counter::StaleSlotsSkipped, 3);
        let mut window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        window.stale_slots = false;
        assert!(!window.line(1).contains("stale_slots_"));
        window.stale_slots = true;
        let line = window.line(1);
        assert!(line.contains(" stale_slots_named=0 stale_slots_stale=0 stale_slots_skipped=3 "), "{line}");
    }

    #[test]
    fn line_has_every_bucket_and_counter_in_a_fixed_order() {
        let mut stages_ns = [0; STAGES];
        stages_ns[Stage::SyncHeap as usize] = 1_500_000;
        stages_ns[Stage::EncodeDraw as usize] = 4_250_000;
        stages_ns[Stage::Present as usize] = 250_000;
        let mut background_ns = [0; STAGES];
        background_ns[Stage::Writeback as usize] = 2_000_000;
        let mut counters = [0; COUNTERS];
        counters[Counter::Draws as usize] = 120;
        counters[Counter::RectDraws as usize] = 3;
        counters[Counter::DepthToNativeCopies as usize] = 2;
        counters[Counter::DepthToNativeBlitBytes as usize] = 32_768;
        counters[Counter::DepthNonzeroMipBlitBytes as usize] = 8_192;
        counters[Counter::DepthMarksFallback as usize] = 40;
        counters[Counter::DepthMarksDeferred as usize] = 9;
        counters[Counter::DepthFallbackCopies as usize] = 1;
        counters[Counter::DepthFallbackBytes as usize] = 16_384;
        counters[Counter::CsMultiEncoders as usize] = 7;
        counters[Counter::CsConcurrentEncoders as usize] = 5;
        counters[Counter::CsConcurrentUnbarriered as usize] = 12;
        counters[Counter::CcsHazardDispatches as usize] = 16;
        counters[Counter::CcsHazardConcurrent as usize] = 7;
        counters[Counter::CcsHazardBarriers as usize] = 4;
        counters[Counter::CcsHazardUnknown as usize] = 3;
        counters[Counter::ParticleBatchElided as usize] = 2;
        counters[Counter::CsSerialSkipped as usize] = 2;
        counters[Counter::CsListBoundaryBarriers as usize] = 3;
        counters[Counter::GuestSubmitDraws as usize] = 125;
        counters[Counter::GuestSubmitMeshDraws as usize] = 11;
        let window = Window {
            frames: 1,
            wall_ns: 16_667_000,
            guest_ns: 10_000_000,
            stages_ns,
            background_ns,
            counters,
            deferred: DeferredTotals::default(),
            native: Some(NativeStats {
                completed_cbs: 4,
                committed_cbs: 5,
                gpu_exec_ns: 9_000_000,
                gpu_exec_max_ns: 6_000_000,
                gpu_span_ns: 12_000_000,
                gpu_queue_delay_ns: 300_000,
                render_encoders: 7,
                textures: 2,
                unix_calls: 1234,
                encode_native_cpu_ns: 1_250_000,
                encode_native_wall_ns: 1_500_000,
                encode_cross_ns: 2_000_000,
                ..Default::default()
            }),
            census: true,
            stale_slots: false,
            fast_plan: None, rescued: None, as_async: None,
            stage_fence: false,
            record_max_thread_ns: 0,
            ordinary_view_same: false,
        };
        assert_eq!(
            window.line(77),
            concat!(
                "MetalFrameProfile frame=77 frames=1 wall_ms=16.667 guest_between_submits_ms=10.000 ",
                "submit_total_ms=6.000 sync_heap_ms=1.500 depth_sync_ms=0.000 writeback_ms=0.000 ",
                "resolve_clear_ms=0.000 encode_draw_ms=4.250 encode_compute_ms=0.000 encode_rt_ms=0.000 encode_copy_ms=0.000 ",
                "pso_lookup_ms=0.000 metalfx_ms=0.000 commit_ms=0.000 present_ms=0.250 fence_wait_ms=0.000 ",
                "record_ms=0.000 submit_setup_ms=0.000 heap_drain_ms=0.000 texture_for_ms=0.000 upload_ms=0.000 ",
                "native_lock_wait_ms=0.000 releasing_wait_ms=0.000 drawable_wait_ms=0.000 ",
                "submit_texture_refresh_ms=0.000 submit_heap_use_ms=0.000 submit_reclaim_ms=0.000 submit_heap_sync_ms=0.000 ",
                "submit_deferred_plan_ms=0.000 submit_deferred_refresh_ms=0.000 submit_guest_remap_ms=0.000 ",
                "submit_guest_rebind_ms=0.000 submit_op_plan_ms=0.000 submit_staging_ms=0.000 submit_residency_ms=0.000 ",
                "present_gpu_profile_ms=0.000 ",
                "submit_setup_other_ms=0.000 ",
                "sync_heap_other_ms=1.500 present_other_ms=0.250 ",
                "unaccounted_ms=0.667 draws=120 rect_draws=3 mesh_draws=0 dispatches=0 cb_splits=0 ",
                "framegen_presents=0 staging_waits=0 present_drains=0 cpu_copy_drains=0 vram_drains=0 ",
                "wrapped_evictions=0 guest_wraps=0 guest_wrap_bytes=0 guest_rewraps=0 guest_hole_fallback=0 guest_submit_nulls=0 guest_remap_defers=0 guest_submit_kept=0 guest_contended_fallback=0 ",
                "depth_to_native_copies=2 depth_to_shadow_copies=0 depth_to_native_blit_bytes=32768 depth_to_shadow_blit_bytes=0 ",
                "depth_stencil_blit_bytes=0 depth_nonzero_mip_blit_bytes=8192 ",
                "depth_marks_resolved=0 depth_marks_fallback=40 depth_marks_deferred=9 ",
                "depth_fallback_copies=1 depth_fallback_bytes=16384 depth_uav_exits=0 ",
                "cs_multi_encoders=7 cs_concurrent_encoders=5 cs_concurrent_unbarriered=12 ",
                "ccs_hazard_dispatches=16 ccs_hazard_concurrent=7 ccs_hazard_barriers=4 ccs_hazard_unknown=3 particle_batch_elided=2 ",
                "cs_serial_not_only=0 cs_serial_skipped=2 cs_list_boundary_barriers=3 ",
                "guest_submit_draws=125 guest_submit_mesh_draws=11 ",
                "texture_retry_queued=0 texture_retry_filled=0 texture_retry_dropped=0 ",
                "submit_wake_push=0 submit_wake_nudge=0 submit_wake_completion=0 submit_wake_deadline=0 ",
                "submit_wake_poll=0 submit_wake_safety=0 submit_wake_safety_moved=0 ",
                "submit_blocked_sleeps=0 submit_blocked_us=0 submit_block_value_recorded=0 ",
                "submit_block_value_recorded_us=0 submit_block_value_unrecorded=0 ",
                "submit_block_value_unrecorded_us=0 submit_block_write_timestamp=0 ",
                "submit_block_write_timestamp_us=0 submit_block_write_value=0 ",
                "submit_block_write_value_us=0 submit_block_copy=0 submit_block_copy_us=0 ",
                "submit_block_fence=0 submit_block_fence_us=0 submit_pass_fence=0 submit_pass_timestamp=0 ",
                "completion_wakes=0 completion_wake_us=0 submit_wake_latency_us=0 ",
                "host_values_deferred=0 host_value_waits=0 host_value_wait_us=0 ",
                "indirect_helpers=0 indirect_calls=0 indirect_records=0 indirect_batched_runs=0 ",
                "indirect_batched_calls=0 indirect_break_dispatch=0 indirect_break_chunk=0 ",
                "indirect_break_table=0 indirect_break_address=0 ",
                "indirect_interval_hoisted=0 indirect_interval_sites=0 indirect_interval_overlap=0 ",
                "indirect_interval_unknown=0 indirect_access_hoisted=0 ",
                "xlate_rolling_sites=0 xlate_rolling_joined=0 xlate_rolling_saved_sites=0 xlate_rolling_saved_barriers=0 ",
                "xlate_passes=0 xlate_barriers=0 xlate_batches=0 xlate_batch_calls=0 xlate_would_merge=0 ",
                "xlate_split_boundary=0 xlate_split_unknown=0 xlate_split_writer=0 xlate_shadow_conflicts=0 ",
                "rt_xlate_would_merge=0 rt_xlate_batched=0 rt_xlate_saved_passes=0 ",
                "cb_commits=0 cb_commit_age=0 cb_commit_full=0 cb_commit_forced=0 cb_commit_other=0 ",
                "cb_encoders=0 cb_encoders_max=0 cb_wait_boundary=0 cb_wait_cpu_writes=0 cb_wait_elided=0 ",
                "encode_thread_batches=0 encode_thread_busy_us=0 encode_thread_waits=0 encode_thread_wait_us=0 ",
                "encode_thread_full_waits=0 encode_thread_depth_max=0 ",
                "hs_evict_idle_us=0 hs_evict_remapped_us=0 hs_lock_us=0 hs_pin_us=0 hs_pending_us=0 ",
                "hs_pending_slots=0 hs_aliases_us=0 hs_evicted_us=0 hs_drains_us=0 ",
                "hs_calls=0 hs_heaps=0 hs_recorded_us=0 hs_recorded_textures=0 hs_pending_held=0 hs_pending_same=0 ",
                "hs_alias_cells=0 hs_alias_same=0 hs_provisional_cells=0 hs_provisional_same=0 hs_evicted_cells=0 ",
                "hs_evicted_same=0 tex_stage_calls=0 tex_stage_us=0 tex_stage_unchanged=0 tex_stage_hashed_kib=0 ",
                "tex_stage_hash_us=0 tex_stage_hashed_kib_comparable=0 ",
                "hs_pend_invalidated=0 hs_pend_invalidated_same=0 hs_pend_other_key=0 hs_pend_other_key_same=0 ",
                "hs_pend_global=0 hs_pend_global_same=0 hs_pend_scoped=0 hs_pend_scoped_same=0 hs_epoch_moves=0 ",
                "hs_prov_tokens=0 hs_prov_skip=0 hs_prov_mismatch=0 hs_prov_skip_null=0 hs_prov_staged=0 ",
                "pend_stamp_published=0 pend_stamp_refused_global=0 pend_stamp_refused_range=0 pend_stamp_refused_unfit=0 pend_stamp_shadow_holds=0 ",
                "pend_stamp_mismatch_texture=0 pend_stamp_mismatch_static=0 pend_stamp_mismatch_range=0 ",
                "pend_stamp_mismatch_pool=0 pend_stamp_refresh_holds=0 pend_stamp_refresh_mismatch=0 ",
                "pend_stamp_refused_pure=0 pend_stamp_pure_holds=0 pend_stamp_pure_mismatch=0 hs_pend_pure=0 hs_pend_pure_same=0 ",
                "hs_pend_inv_tex=0 hs_pend_inv_tex_same=0 hs_pend_inv_static=0 hs_pend_inv_static_same=0 ",
                "hs_pend_inv_range=0 hs_pend_inv_range_same=0 hs_pend_inv_pool=0 hs_pend_inv_pool_same=0 ",
                "indirect_mesh_records=0 indirect_mesh_groups=0 indirect_dispatch_groups=0 indirect_draw_records=0 ",
                "indirect_draw_instances=0 indirect_dispatch_records=0 indirect_dispatch_empty=0 ",
                "rt_resolve_records=0 rt_resolve_empty=0 rt_resolve_groups=0 rt_resolve_clamped=0 rt_blas_bad_refs=0 ",
                "rt_gpu_bad_tris=0 rt_gpu_bad_geoms=0 ",
                "rt_blas_builds=0 rt_blas_build_tris=0 rt_blas_static_builds=0 rt_blas_static_build_tris=0 ",
                "rt_blas_refits=0 rt_blas_refit_tris=0 rt_tlas_builds=0 ",
                "rt_tlas_refits=0 rt_tlas_refit_inst=0 rt_upd_built_nosrc=0 rt_upd_built_norefit=0 ",
                "rt_upd_built_shape=0 rt_upd_built_policy=0 rt_refit_src_flat=0 rt_refit_src_poison=0 ",
                "rt_refit_src_pre3d=0 rt_refit_blown=0 rt_refit_ratio_max=0 rt_refit_chain_max=0 ",
                "rt_refit_chain_ge64=0 ",
                "cw_attach_timestamp=0 cw_attach_timestamp_bytes=0 cw_attach_host_value=0 cw_attach_host_value_bytes=0 ",
                "cw_attach_value=0 cw_attach_value_bytes=0 cw_attach_copy=0 cw_attach_copy_bytes=0 cw_target_host=0 ",
                "cw_target_direct=0 cw_target_alias=0 cw_target_guest=0 cw_target_remappable=0 cw_wait_host_only=0 ",
                "cw_wait_reachable=0 ",
                "cb_forced_memory_wait=0 cb_forced_held_write=0 cb_forced_held_copy=0 cb_forced_held_signal=0 ",
                "cb_forced_settle=0 cb_forced_present=0 cb_forced_wait_serial=0 cb_forced_retire=0 ",
                "cb_forced_title_release=0 cb_forced_reclaim=0 cb_forced_other=0 ",
                "cb_forced_line_needed=0 cb_forced_line_needless=0 cb_forced_value_needless=0 cb_forced_value_unblocked=0 ",
                "cb_forced_value_blocked_recorded=0 cb_forced_value_blocked_unrecorded=0 cb_forced_value_cleared_after=0 ",
                "cb_forced_value_cleared_before=0 ",
                "cb_wait_boundary_gpu=0 order_signal_recovered=0 chain_probe_checked=0 chain_probe_bad=0 order_unproven=0 ",
                "fewer_cuts_value=0 ",
                "submit_scratch_fresh_buffers=0 submit_scratch_reused_buffers=0 submit_scratch_grown_buffers=0 ",
                "hs_pend_fast_safe=0 hs_pend_fast_fallback=0 hs_pend_fast_mismatch=0 hs_pend_tables_skipped=0 ",
                "guest_over_alias=0 ",
                "view_same_hits=0 view_same_key_hits=0 view_same_misses=0 view_same_mismatch=0 ",
                "vs_hits_static=0 vs_hits_tex=0 vs_hits_buf=0 vs_hits_pool=0 vs_hits_buf_alt_span=0 ",
                "vs_mismatch_static=0 vs_mismatch_tex=0 vs_mismatch_buf=0 vs_mismatch_pool=0 ",
                "vs_miss_uncached=0 vs_miss_entry=0 vs_miss_view=0 vs_miss_pool_excl=0 ",
                "vs_miss_aliases_clean=0 vs_miss_tex_epoch=0 vs_miss_buf_memory=0 vs_miss_buf_snapshot=0 ",
                "vs_miss_classify=0 vs_pages_alloc=0 ",
                "pure_pc_hits=0 pure_pc_neg_hits=0 pure_pc_fills=0 pure_pc_mem_hits=0 ",
                "pure_pc_rest_reused=0 pure_pc_mismatch=0 pure_pc_raced=0 ",
                "pure_reg_reads=0 pure_pc_reg_reads=0 pure_epoch_scans=0 pure_pc_epoch_scans=0 ",
                "title_heaps_wait_us=0 title_heaps_waits=0 title_heaps_wait_us_record_heap=0 ",
                "title_heaps_wait_us_view_tables=0 title_heaps_wait_us_half_twin=0 title_heaps_wait_us_memory_run=0 ",
                "title_heaps_wait_us_refresh_slots=0 title_heaps_wait_us_retire_backing=0 ",
                "title_heaps_wait_us_refresh_ahead=0 title_heaps_wait_us_other=0 ",
                "submit_heaps_wait_us=0 submit_heaps_waits=0 submit_heaps_hold_us=0 submit_heaps_holds=0 ",
                "submit_heaps_hold_us_boundary=0 submit_heaps_hold_us_sync_heap=0 submit_heaps_hold_us_other=0 ",
                "submit_heaps_wait_us_boundary=0 submit_heaps_wait_us_sync_heap=0 submit_heaps_wait_us_other=0 ",
                "submit_heaps_wait_max_us=0 submit_heaps_wait_us_held_record_heap=0 submit_heaps_wait_us_held_view_tables=0 ",
                "submit_heaps_wait_us_held_half_twin=0 submit_heaps_wait_us_held_memory_run=0 submit_heaps_wait_us_held_refresh_slots=0 ",
                "submit_heaps_wait_us_held_retire_backing=0 submit_heaps_wait_us_held_refresh_ahead=0 submit_heaps_wait_us_held_other=0 ",
                "title_heaps_hold_us=0 title_heaps_holds=0 title_heaps_hold_max_us=0 title_heaps_hold_us_record_heap=0 ",
                "title_heaps_hold_us_view_tables=0 title_heaps_hold_us_half_twin=0 title_heaps_hold_us_memory_run=0 ",
                "title_heaps_hold_us_refresh_slots=0 title_heaps_hold_us_retire_backing=0 title_heaps_hold_us_other=0 ",
                "ahead_heaps_hold_us=0 ahead_heaps_hold_max_us=0 ",
                "snapshot_hits=0 snapshot_fallback=0 ",
                "hsu_carried=0 hsu_skipped=0 hsu_warmed=0 hsu_compared=0 hsu_mismatch=0 hsu_entry_diff=0 hsu_prepass_us=0 ",
                "remap_keep_kept=0 remap_keep_expired=0 remap_keep_checked=0 remap_keep_hits=0 remap_keep_whole=0 ",
                "remap_keep_bands_skipped=0 remap_keep_skipped_kib=0 remap_keep_bands_uploaded=0 remap_keep_mismatch=0 ",
                "remap_keep_check_us=0 remap_keep_saved_us=0 remap_keep_parked_kib=0 ",
                "cb_forced_name_switch=0 name_switches=0 name_switch_live=0 name_switch_chained=0 ",
                "name_switch_waited=0 name_switch_rebound=0 name_switch_unbound=0 ",
                "plan_census_merge_ns=0 plan_census_draws_ns=0 plan_census_enclose_ns=0 plan_census_barriers_ns=0 ",
                "plan_census_refs_ns=0 plan_census_deferred_slots=0 plan_census_deferred_groups=0 ",
                "plan_census_flush_open_ns=0 plan_census_late_upgrades_ns=0 plan_census_sampled_cpu_ns=0 ",
                "plan_census_view_heaps_ns=0 plan_census_new_cb_ns=0 plan_census_pool_ns=0 plan_census_ring_lock_ns=0 ",
                "view_snapshot_rebuilds=0 view_snapshot_prebuilt=0 plan_census_clear_order_ns=0 plan_census_defer_ns=0 ",
                "plan_census_hoist_ns=0 plan_census_writer_gaps_ns=0 plan_census_collect_ns=0 ",
                "xlate_avg_batch_size=0.00 deferred_boundary_ms=0.000 deferred_ordinary_ms=0.000 deferred_twin_ms=0.000 ",
                "deferred_upload_finish_ms=0.000 deferred_publish_ms=0.000 ",
                "deferred_batches=0 deferred_destinations=0 deferred_ordinary_hits=0 deferred_ordinary_misses=0 ",
                "deferred_twin_hits=0 deferred_twin_misses=0 deferred_entry_writes=0 deferred_publications=0 ",
                "deferred_miss_invalid_destination=0 deferred_miss_no_record=0 deferred_miss_contended=0 ",
                "deferred_miss_denied=0 deferred_miss_awaits_remap=0 deferred_miss_unavailable=0 ",
                "deferred_miss_empty=0 deferred_miss_buffer=0 deferred_miss_typed_buffer=0 deferred_miss_other=0 ",
                "deferred_buffer_miss_ms=0.000 deferred_buffer_misses=0 deferred_buffer_misses_timed=0 ",
                "deferred_sub_slot_ms=0.000 deferred_sub_slot_n=0 ",
                "deferred_sub_record_ms=0.000 deferred_sub_record_n=0 ",
                "deferred_sub_encode_ms=0.000 deferred_sub_encode_n=0 ",
                "deferred_sub_window_resolve_ms=0.000 deferred_sub_window_resolve_n=0 ",
                "deferred_sub_window_bind_ms=0.000 deferred_sub_window_bind_n=0 ",
                "deferred_sub_fast_window_ms=0.000 deferred_sub_fast_window_n=0 ",
                "deferred_sub_bookkeeping_ms=0.000 deferred_sub_bookkeeping_n=0 ",
                "deferred_sub_entry_write_ms=0.000 deferred_sub_entry_write_n=0 ",
                "deferred_sub_publish_ms=0.000 deferred_sub_publish_n=0 ",
                "deferred_sub_slots=0 deferred_sub_slots_timed=0 deferred_sub_sample=16 ",
                "deferred_vm_queries=0 deferred_vm_query_ms=0.000 deferred_fast_hits=0 deferred_fast_fills=0 deferred_fast_stale=0 ",
                "render_encoders=7 compute_encoders=0 blit_encoders=0 tex_allocs=2 ",
                "buf_allocs=0 unix_calls=1234 gpu_stats=1 gpu_cb_count=4 gpu_committed_cbs=5 gpu_failed_cbs=0 ",
                "gpu_exec_ms=9.000 gpu_exec_max_ms=6.000 gpu_span_ms=12.000 gpu_queue_delay_ms=0.300 ",
                "encode_native_cpu_ms=1.250 encode_native_wall_ms=1.500 encode_cross_ms=2.000 ",
                "bg_writeback_ms=2.000 record_max_thread_ms=0.000 depth_uav_planes_made=0 depth_uav_planes_dropped=0 depth_uav_reuse_blocked=0 ",
                "submit_heaps_wait_us_other_record_heap=0 submit_heaps_wait_us_other_view_tables=0 submit_heaps_wait_us_other_half_twin=0 submit_heaps_wait_us_other_memory_run=0 submit_heaps_wait_us_other_refresh_slots=0 submit_heaps_wait_us_other_retire_backing=0 submit_heaps_wait_us_other_other=0 submit_heaps_wait_us_other_in_intent=0 submit_heaps_wait_us_other_after_intent=0 submit_heaps_waits_other_record_heap=0 submit_heaps_waits_other_view_tables=0 submit_heaps_waits_other_half_twin=0 submit_heaps_waits_other_memory_run=0 submit_heaps_waits_other_refresh_slots=0 submit_heaps_waits_other_retire_backing=0 submit_heaps_waits_other_other=0 submit_heaps_waits_other_in_intent=0 submit_heaps_waits_other_after_intent=0 indirect_mesh_zero_axis=0 indirect_mesh_3d=0 indirect_inst_max=0 indirect_verts_inst_max=0 indirect_inst_dropped=0 indirect_draw_untranslated=0",
            )
        );
        let off = window.line(77);
        assert!(!off.contains("fast_compute_plan_"));
        let on = Window { fast_plan: Some([3, 1, 2]), ..window.clone() }.line(77);
        let hits = " fast_compute_plan_f1_waves=3 fast_compute_plan_f2_memo_hits=1 fast_compute_plan_f3_probes=2";
        assert_eq!(on, off.replacen(" xlate_avg_batch_size=", &format!("{hits} xlate_avg_batch_size="), 1));
        // `VICTORY_METAL_INDIRECT_BATCH_RESCUED` set: its census for gpuq coverage; unset, none.
        assert!(!off.contains("indirect_rescued_"));
        let rescued = Window { rescued: Some([5, 4, 3, 2]), ..window.clone() }.line(77);
        let counts = " indirect_rescued_listed=5 indirect_rescued_fence_unknown=4 indirect_rescued_fence_counter=3 indirect_rescued_fence_backing=2";
        assert_eq!(rescued, off.replacen(" xlate_avg_batch_size=", &format!("{counts} xlate_avg_batch_size="), 1));
        assert!(!off.contains("as_async_"), "#5981: unset, the line is the base's");
        let census = Window { as_async: Some([4, 4, 1, 1, 1, 2, 30, 5, 0]), ..window }.line(77);
        let keys = " as_async_submitted=4 as_async_completed=4 as_async_failed=1 as_async_standins=1 as_async_missed=1 as_async_withdrawn=2 as_async_seal_wait_us=30 as_async_run_wait_us=5 as_async_mismatch=0";
        assert_eq!(census, off.replacen(" xlate_avg_batch_size=", &format!("{keys} xlate_avg_batch_size="), 1));
    }

    #[test]
    fn top_unix_callers_close_the_line_most_called_first() {
        let window = Window {
            frames: 1,
            wall_ns: 1_000_000,
            guest_ns: 0,
            stages_ns: [0; STAGES],
            background_ns: [0; STAGES],
            counters: [0; COUNTERS],
            deferred: DeferredTotals::default(),
            native: Some(NativeStats {
                unix_calls: 96_000,
                unix_top: vec![("NSObject_retain", 60_000), ("VM_EncodeComputePass", 2_400)],
                ..Default::default()
            }),
            census: false,
            stale_slots: false,
            fast_plan: None, rescued: None, as_async: None,
            stage_fence: false,
            record_max_thread_ns: 0,
            ordinary_view_same: false,
        };
        let line = window.line(5);
        assert!(line.ends_with(&format!(" encode_cross_ms=0.000 unix_top=NSObject_retain:60000,VM_EncodeComputePass:2400 record_max_thread_ms=0.000 depth_uav_planes_made=0 depth_uav_planes_dropped=0 depth_uav_reuse_blocked=0{O1_ZEROS}")), "{line}");
        // One key in the list: the analyzer's key=number pairs see none of the names.
        let top = line[line.find(" unix_top=").unwrap()..].split(' ').nth(1).unwrap();
        assert_eq!(top.matches('=').count(), 1, "{top}");
        let plain = Window { native: Some(NativeStats::default()), ..window };
        assert!(!plain.line(5).contains("unix_top"));
        assert!(Window { record_max_thread_ns: 7_250_000, ..plain }.line(5).ends_with(&format!(" encode_cross_ms=0.000 record_max_thread_ms=7.250 depth_uav_planes_made=0 depth_uav_planes_dropped=0 depth_uav_reuse_blocked=0{O1_ZEROS}")));
    }

    /// #5924 L4-2: the switch unset, the line has no stage-fence columns
    /// (the base's line); set, all eight, after the census columns.
    #[test]
    fn stage_fence_columns_only_with_the_switch_set() {
        let mut counters = [0; COUNTERS];
        counters[Counter::StageFenceFencedPasses as usize] = 9;
        counters[Counter::StageFenceRefusedIndirect as usize] = 2;
        let off = Window {
            frames: 1, wall_ns: 0, guest_ns: 0, stages_ns: [0; STAGES], background_ns: [0; STAGES],
            counters, deferred: DeferredTotals::default(), native: None, census: false, stage_fence: false, record_max_thread_ns: 0,
            stale_slots: false, fast_plan: None, rescued: None, as_async: None, ordinary_view_same: false,
        };
        assert!(!off.line(1).contains("stage_fence_"));
        let on = Window { stage_fence: true, ..off };
        let line = on.line(1);
        assert!(line.contains(concat!(
            " stage_fence_fenced_passes=9 stage_fence_eligible=0 stage_fence_narrowed=0 stage_fence_refused_indirect=2",
            " stage_fence_refused_alias=0 stage_fence_refused_merge=0 stage_fence_refused_vertex_read=0",
            " stage_fence_mismatch=0 ")), "{line}");
        assert_eq!(Counter::ALL.into_iter().filter(|c| c.is_stage_fence()).count(), 8);
    }

    /// L1c: the switch unset, the line has no `ordinary_view_same_*` columns
    /// (the base's line); set, all seventeen, in their order.
    #[test]
    fn ordinary_view_same_columns_only_with_the_switch_set() {
        let mut counters = [0; COUNTERS];
        counters[Counter::OrdinaryViewSameHits as usize] = 5;
        counters[Counter::OrdinaryViewSameMissClassify as usize] = 2;
        let off = Window {
            frames: 1, wall_ns: 0, guest_ns: 0, stages_ns: [0; STAGES], background_ns: [0; STAGES],
            counters, deferred: DeferredTotals::default(), native: None, census: false, stage_fence: false, record_max_thread_ns: 0,
            stale_slots: false, fast_plan: None, rescued: None, as_async: None, ordinary_view_same: false,
        };
        assert!(!off.line(1).contains("ordinary_view_same_"));
        let line = Window { ordinary_view_same: true, ..off }.line(1);
        assert!(line.contains(concat!(
            " ordinary_view_same_checked=0 ordinary_view_same_hits=5 ordinary_view_same_hits_rekey=0",
            " ordinary_view_same_pool_hits=0 ordinary_view_same_hits_texture=0 ordinary_view_same_hits_buffer=0",
            " ordinary_view_same_mismatch=0 ordinary_view_same_miss_uncached=0",
            " ordinary_view_same_miss_entry=0 ordinary_view_same_miss_view=0 ordinary_view_same_miss_pool_excluded=0",
            " ordinary_view_same_miss_aliases_clean=0 ordinary_view_same_miss_tex_epoch=0 ordinary_view_same_miss_buf_memory=0",
            " ordinary_view_same_miss_buf_snapshot=0 ordinary_view_same_miss_classify=2 ordinary_view_same_after_pending=0 ",
        )), "{line}");
        assert_eq!(Counter::ALL.into_iter().filter(|c| c.is_ordinary_view_same()).count(), 17);
    }

    #[test]
    fn negative_unaccounted_prints_with_its_sign() {
        let mut stages_ns = [0; STAGES];
        stages_ns[Stage::EncodeCompute as usize] = 3_000_000;
        let window = Window {
            frames: 1,
            wall_ns: 2_000_000,
            guest_ns: 0,
            stages_ns,
            background_ns: [0; STAGES],
            counters: [0; COUNTERS],
            deferred: DeferredTotals::default(),
            native: None,
            census: false,
            stale_slots: false,
            fast_plan: None, rescued: None, as_async: None,
            stage_fence: false,
            record_max_thread_ns: 0,
            ordinary_view_same: false,
        };
        let line = window.line(1);
        assert!(line.contains(" unaccounted_ms=-1.000 "), "{line}");
        assert!(line.contains(" gpu_stats=0 "), "{line}");
    }

    #[test]
    fn encoder_break_histogram_names_the_next_op_and_resets() {
        let breaks = BreakCounts::new();
        breaks.add(EncoderBreak::Reason(Split::BudgetSplit), 2);
        breaks.add(EncoderBreak::RenderNext(OpTag::Compute), 3);
        breaks.add(EncoderBreak::ComputeNext(OpTag::Draw), 4);
        breaks.add(EncoderBreak::Helper(OpTag::CopyTexture), 1);
        assert_eq!(breaks.take(), "BudgetSplit:2,RenderNext.Compute:3,ComputeNext.Draw:4,Helper.CopyTexture:1");
        assert_eq!(breaks.take(), "-");
    }

    #[test]
    fn stage_and_counter_tables_match_their_enums() {
        for (i, stage) in Stage::ALL.into_iter().enumerate() {
            assert_eq!(stage as usize, i);
            if i >= TOP_LEVEL_STAGES {
                assert!((stage.parent() as usize) < i);
            }
        }
        for (i, counter) in Counter::ALL.into_iter().enumerate() {
            assert_eq!(counter as usize, i);
        }
    }

    /// The busy count and the idle clock, read under one lock.
    fn idle_state(profile: &Profile) -> (u32, Option<Instant>, u64) {
        let idle = profile.idle();
        (profile.busy.load(Ordering::Relaxed), idle.idle_since, idle.guest_ns)
    }

    /// `record_max_thread_ms`: the busiest thread's `Record` time in the
    /// window, beside the sum over threads in `record_ms`.
    #[test]
    fn line_has_record_max_thread_ms_per_window() {
        let profile = Profile::new();
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        let record = |profile: &Profile, from: u64, to: u64| {
            let mut lap = Lap::IDLE;
            let r = profile.enter(&mut lap, Stage::Record, || at(t, from));
            profile.exit(&mut lap, r, || at(t, to));
        };
        // One thread at a time: the fake clock never runs backwards.
        record(&profile, 100, 400);
        record(&profile, 500, 900);
        std::thread::scope(|scope| { scope.spawn(|| record(&profile, 1000, 1500)); });
        let window = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!(window.stages_ns[Stage::Record as usize], 1_200_000);
        assert_eq!(window.record_max_thread_ns, 700_000);
        assert!(window.line(1).ends_with(&format!(" record_max_thread_ms=0.700 depth_uav_planes_made=0 depth_uav_planes_dropped=0 depth_uav_reuse_blocked=0{O1_ZEROS}")), "{}", window.line(1));
        // A new window starts every thread's sum again (this one's 700 too).
        record(&profile, 2100, 2150);
        std::thread::scope(|scope| { scope.spawn(|| record(&profile, 2200, 2300)); });
        record(&profile, 2400, 2420);
        assert_eq!(profile.finish(|| at(t, 3000), 1, || None).unwrap().record_max_thread_ns, 100_000);
    }

    /// Depth UAV plane churn (macbox delta §3): made, dropped and reuse
    /// refusals are per window, reset at its end, and close the line after
    /// `record_max_thread_ms`, every older column in its place.
    /// E1: the instance columns are maxima over the window's command
    /// buffers, the rest sums, all at the very end of the line.
    #[test]
    fn indirect_e1_columns_close_the_line_with_maxima_and_sums() {
        let profile = Profile::new();
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        for (zero, three, inst, drawn, dropped) in [(3, 0, 180, 7_000, 0), (1, 2, 1 << 20, 900, 1)] {
            profile.count(Counter::IndirectMeshZeroAxis, zero);
            profile.count(Counter::IndirectMesh3d, three);
            profile.count(Counter::IndirectInstMax, inst);
            profile.count(Counter::IndirectVertsInstMax, drawn);
            profile.count(Counter::IndirectInstDropped, dropped);
        }
        profile.count(Counter::IndirectDrawUntranslated, 1);
        profile.count(Counter::IndirectDrawUntranslated, 1);
        let line = profile.finish(|| at(t, 1000), 1, || None).unwrap().line(3);
        assert!(line.ends_with(" submit_heaps_waits_other_after_intent=0 indirect_mesh_zero_axis=4 indirect_mesh_3d=2 \
            indirect_inst_max=1048576 indirect_verts_inst_max=7000 indirect_inst_dropped=1 indirect_draw_untranslated=2"), "{line}");
        let next = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!(next.counters[Counter::IndirectInstMax as usize], 0, "a new window starts at zero");
    }

    #[test]
    fn depth_uav_plane_counts_are_per_window_and_close_the_line() {
        let profile = Profile::new();
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        profile.count(Counter::DepthUavPlanesMade, 1);
        profile.count(Counter::DepthUavPlanesMade, 1);
        profile.count(Counter::DepthUavPlanesMade, 1);
        // Two counts of each: a sum, not a maximum.
        profile.count(Counter::DepthUavPlanesDropped, 2);
        profile.count(Counter::DepthUavPlanesDropped, 1);
        profile.count(Counter::DepthUavReuseBlocked, 1);
        profile.count(Counter::DepthUavReuseBlocked, 1);
        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        let line = window.line(9);
        assert!(line.ends_with(&format!(" record_max_thread_ms=0.000 depth_uav_planes_made=3 depth_uav_planes_dropped=3 depth_uav_reuse_blocked=2{O1_ZEROS}")), "{line}");
        assert_eq!(line.matches("depth_uav_planes_made=").count(), 1, "{line}");
        let base: String = line.split(' ').filter(|pair| !pair.starts_with("depth_uav_planes_") && !pair.starts_with("depth_uav_reuse_")).collect::<Vec<_>>().join(" ");
        let zero = Window { counters: [0; COUNTERS], ..window.clone() };
        assert_eq!(base, zero.line(9).replace(" depth_uav_planes_made=0 depth_uav_planes_dropped=0 depth_uav_reuse_blocked=0", ""));
        profile.count(Counter::DepthUavPlanesDropped, 1);
        let next = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!(
            [Counter::DepthUavPlanesMade, Counter::DepthUavPlanesDropped, Counter::DepthUavReuseBlocked].map(|c| next.counters[c as usize]),
            [0, 1, 0],
        );
    }

    /// O1: every `other` wait is charged once by its site and once by the
    /// intent window (one wait each), so each split sums to
    /// `submit_heaps_wait_us_other`; per window, reset at its end, and at the
    /// end of the line after the depth UAV counters.
    #[test]
    fn heaps_other_waits_split_by_site_and_intent_window_sum_to_other() {
        use OtherWaitSite as O;
        const SITES: [O; 7] = [O::RecordHeap, O::ViewTables, O::HalfTwin, O::MemoryRun, O::RefreshSlots, O::RetireBacking, O::Other];
        let profile = Profile::new();
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        let (mut in_us, mut after_us, mut in_waits) = (0, 0, 0);
        for (i, site) in SITES.into_iter().enumerate() {
            for in_intent in [false, true] {
                let us = 10 * i as u64 + u64::from(in_intent) + 3;
                let mut charged = Vec::new();
                charge_other_wait(site, in_intent, us, |c, n| { charged.push(c); profile.count(c, n) });
                assert_eq!(charged.len(), 5, "{site:?} {in_intent}: {charged:?}");
                charged.sort_by_key(|&c| c as usize);
                charged.dedup();
                assert_eq!(charged.len(), 5, "each column once per wait");
                if in_intent { in_us += us; in_waits += 1 } else { after_us += us }
            }
        }
        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        let n = |c: Counter| window.counters[c as usize];
        use Counter as C;
        let us_by_site = [C::SubmitHeapsWaitUsOtherRecordHeap, C::SubmitHeapsWaitUsOtherViewTables, C::SubmitHeapsWaitUsOtherHalfTwin,
            C::SubmitHeapsWaitUsOtherMemoryRun, C::SubmitHeapsWaitUsOtherRefreshSlots, C::SubmitHeapsWaitUsOtherRetireBacking, C::SubmitHeapsWaitUsOtherOther];
        let waits_by_site = [C::SubmitHeapsWaitsOtherRecordHeap, C::SubmitHeapsWaitsOtherViewTables, C::SubmitHeapsWaitsOtherHalfTwin,
            C::SubmitHeapsWaitsOtherMemoryRun, C::SubmitHeapsWaitsOtherRefreshSlots, C::SubmitHeapsWaitsOtherRetireBacking, C::SubmitHeapsWaitsOtherOther];
        let other = n(C::SubmitHeapsWaitUsOther);
        assert_eq!(other, in_us + after_us);
        assert_eq!(us_by_site.map(n), [7, 27, 47, 67, 87, 107, 127], "both waits of a site, in its own column");
        assert_eq!(us_by_site.map(n).iter().sum::<u64>(), other);
        assert_eq!(waits_by_site.map(n), [2; 7]);
        assert_eq!((n(C::SubmitHeapsWaitUsOtherInIntent), n(C::SubmitHeapsWaitUsOtherAfterIntent)), (in_us, after_us));
        assert_eq!((n(C::SubmitHeapsWaitsOtherInIntent), n(C::SubmitHeapsWaitsOtherAfterIntent)), (in_waits, 7));
        let line = window.line(4);
        let tail = format!(
            " depth_uav_reuse_blocked=0 submit_heaps_wait_us_other_record_heap=7 submit_heaps_wait_us_other_view_tables=27 \
             submit_heaps_wait_us_other_half_twin=47 submit_heaps_wait_us_other_memory_run=67 submit_heaps_wait_us_other_refresh_slots=87 \
             submit_heaps_wait_us_other_retire_backing=107 submit_heaps_wait_us_other_other=127 submit_heaps_wait_us_other_in_intent={in_us} \
             submit_heaps_wait_us_other_after_intent={after_us} submit_heaps_waits_other_record_heap=2 submit_heaps_waits_other_view_tables=2 \
             submit_heaps_waits_other_half_twin=2 submit_heaps_waits_other_memory_run=2 submit_heaps_waits_other_refresh_slots=2 \
             submit_heaps_waits_other_retire_backing=2 submit_heaps_waits_other_other=2 submit_heaps_waits_other_in_intent=7 \
             submit_heaps_waits_other_after_intent=7 indirect_mesh_zero_axis=0 indirect_mesh_3d=0 indirect_inst_max=0 indirect_verts_inst_max=0 indirect_inst_dropped=0 indirect_draw_untranslated=0"
        );
        assert!(line.ends_with(&tail), "{line}");
        assert!(line.contains(&format!(" submit_heaps_wait_us_other={other} ")), "the old column keeps its value and place: {line}");
        assert_eq!(line.matches("submit_heaps_wait_us_other_in_intent=").count(), 1, "{line}");
        charge_other_wait(O::HalfTwin, true, 5, |c, n| profile.count(c, n));
        let next = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!(us_by_site.map(|c| next.counters[c as usize]), [0, 0, 5, 0, 0, 0, 0], "a new window starts at zero");
        assert_eq!([C::SubmitHeapsWaitsOtherInIntent, C::SubmitHeapsWaitsOtherAfterIntent].map(|c| next.counters[c as usize]), [1, 0]);
    }

    /// The Windows-only call site of the O1 split (`heaps_lock` does not
    /// build on the host): only metal-submit's `other` column takes it, with
    /// the live intent window.
    #[test]
    fn heaps_other_split_is_charged_where_submit_waits_land_in_other() {
        let source = include_str!("metal/heaps_lock.rs");
        let production = source.split("#[cfg(test)]").next().unwrap();
        assert!(production.contains(concat!(
            "                match submit_columns(site).1 {\n",
            "                    Counter::SubmitHeapsWaitUsOther => frame_profile::charge_other_wait(\n",
            "                        site.other_wait(),\n",
            "                        super::super::metal_deferred_ordinary_v3::intent_window(),\n",
            "                        us,\n",
            "                        &mut count,\n",
            "                    ),\n",
            "                    wait => count(wait, us),\n",
            "                }\n",
        )));
        assert_eq!(production.matches("charge_other_wait(").count(), 1);
        for site in ["RecordHeap", "ViewTables", "HalfTwin", "MemoryRun", "RefreshSlots", "RetireBacking"] {
            assert!(production.contains(&format!("            Self::{site} => O::{site},\n")), "{site}");
        }
        assert!(production.contains("            Self::Boundary | Self::RefreshAhead | Self::Other => O::Other,\n"));
    }

    /// The Windows-only sites of the depth UAV counters (`metal_texture`
    /// and `metal_retire::glue` do not build on the host): each counts in
    /// the function that does the work.
    #[test]
    fn depth_uav_counters_sit_where_planes_are_made_dropped_and_refused() {
        fn body<'s>(source: &'s str, from: &str, to: &str) -> &'s str {
            let start = source.find(from).unwrap_or_else(|| panic!("{from}"));
            let len = source[start..].find(to).unwrap_or_else(|| panic!("{to}"));
            &source[start..start + len]
        }
        let texture = include_str!("metal_texture.rs");
        let made = body(texture, "impl DepthUavPlane {\n    fn new(", "\n    fn copy(");
        // Unconditional, between the residency commit and the plane's return.
        assert!(made.contains(concat!(
            "        backend.add_texture_residency(&texture, true);\n",
            "        super::metal_frame_profile::count(super::metal_frame_profile::Counter::DepthUavPlanesMade, 1);\n",
            "        Some(Self {\n",
        )), "made");
        let made_at = made.find("Counter::DepthUavPlanesMade").unwrap();
        assert!(made.find("add_texture_residency").is_some_and(|r| r < made_at), "made after the residency commit");
        let dropped = body(texture, "impl Drop for MetalTexture {", "\nfn next_resolve_generation");
        let dropped_at = dropped.find("count(super::metal_frame_profile::Counter::DepthUavPlanesDropped, allocations.len() as u64 - 1);").expect("dropped");
        assert_eq!(dropped.matches("Counter::DepthUavPlanesDropped").count(), 1, "dropped once");
        // After the planes join `allocations`: before, it would count none.
        assert!(dropped.find("allocations.extend(planes.iter().flatten()").is_some_and(|e| e < dropped_at), "dropped after the planes join");
        assert_eq!(texture.matches("Counter::DepthUavPlanesMade").count(), 1, "made once");
        let retire = include_str!("metal_retire.rs");
        let due = body(retire, "    pub(crate) fn due(", "\n    pub(crate) fn waiting_fence(");
        // The whole predicate: its pool verdict is `ReuseIntake::candidate`
        // (host-tested in `metal_retire`), the count only on `DepthPlanes`.
        assert!(due.contains(concat!(
            "            let intake = super::reuse_intake(item.key.as_ref().is_some_and(TextureReuseKey::poolable), item.allocations.len());\n",
            "            if intake == super::ReuseIntake::DepthPlanes {\n",
            "                super::super::metal_frame_profile::count(super::super::metal_frame_profile::Counter::DepthUavReuseBlocked, 1);\n",
            "            }\n",
            "            intake.candidate()\n",
            "        }, invalidate_cached);",
        )), "blocked");
        assert_eq!(retire.matches("Counter::DepthUavReuseBlocked").count(), 1, "blocked once");
    }

    #[test]
    fn overlapping_threads_leave_only_the_union_idle() {
        let profile = Profile::new();
        let t = Instant::now();
        let (mut a, mut b) = (Lap::IDLE, Lap::IDLE);
        profile.finish(|| t, 1, || None);
        // Idle 0..100, A 100..300, B 200..500, idle 500..1000.
        let ra = profile.enter(&mut a, Stage::Record, || at(t, 100));
        let rb = profile.enter(&mut b, Stage::Record, || at(t, 200));
        assert_eq!(idle_state(&profile), (2, None, 100_000));
        profile.exit(&mut a, ra, || at(t, 300));
        assert_eq!(idle_state(&profile), (1, None, 100_000));
        profile.exit(&mut b, rb, || at(t, 500));
        assert_eq!(idle_state(&profile), (0, Some(at(t, 500)), 100_000));
        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        assert_eq!(window.guest_ns, 600_000);
        assert_eq!(window.stages_ns[Stage::Record as usize], 500_000);
        assert_eq!(window.unaccounted_ns(), -100_000);
        // The idle stretch that spans the window end is split at it.
        let r = profile.enter(&mut a, Stage::Record, || at(t, 1300));
        profile.exit(&mut a, r, || at(t, 1400));
        let next = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!((next.guest_ns, next.wall_ns), (900_000, 1_000_000));
    }

    #[test]
    fn busy_count_crosses_zero_only_under_the_idle_lock() {
        let profile = std::sync::Arc::new(Profile::new());
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        assert_eq!(*profile.idle(), IdleClock { last: Some(t), idle_since: Some(t), guest_ns: 0 });
        profile.enter_busy(|| at(t, 100));
        assert_eq!(idle_state(&profile), (1, None, 100_000));
        // While the backend stays busy, enters and exits never lock: they
        // finish with the idle lock held elsewhere. Enters read no clock; a
        // non-last exit reads one, its lap end.
        let held = profile.idle();
        let worker = {
            let profile = profile.clone();
            std::thread::spawn(move || {
                let never = || -> Instant { panic!("an enter read a clock while the backend stayed busy") };
                let reads = Cell::new(0);
                let lap_end = || {
                    reads.set(reads.get() + 1);
                    at(t, 200)
                };
                for _ in 0..1000 {
                    profile.enter_busy(never);
                    profile.enter_busy(never);
                    profile.exit_busy(&Lap::IDLE, lap_end);
                    profile.exit_busy(&Lap::IDLE, lap_end);
                }
                assert_eq!(reads.get(), 2000);
            })
        };
        let deadline = Instant::now() + Duration::from_secs(60);
        while !worker.is_finished() {
            assert!(Instant::now() < deadline, "a busy enter or exit waited on the idle lock");
            std::thread::yield_now();
        }
        worker.join().unwrap();
        drop(held);
        profile.exit_busy(&Lap::IDLE, || at(t, 300));
        assert_eq!(idle_state(&profile), (0, Some(at(t, 300)), 100_000));
        // An unbalanced exit changes nothing.
        profile.exit_busy(&Lap::IDLE, || at(t, 400));
        assert_eq!(idle_state(&profile), (0, Some(at(t, 300)), 100_000));
    }

    #[test]
    fn boundary_clocks_are_read_under_the_idle_lock() {
        let profile = Profile::new();
        let t = Instant::now();
        let locked = || {
            assert!(matches!(profile.idle.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
            t
        };
        profile.rotate_idle(locked);
        profile.enter_busy(locked);
        profile.exit_busy(&Lap::IDLE, locked);
        profile.rotate_idle(locked);
    }

    #[test]
    fn a_stale_exit_after_two_busy_rotations_credits_no_idle_before_the_window() {
        // A thread busy from 1 ms; the window rotates at 10 ms and 20 ms.
        let setup = |t: Instant| {
            let profile = Profile::new();
            let mut lap = Lap::IDLE;
            profile.finish(|| t, 1, || None);
            profile.enter(&mut lap, Stage::Record, || at(t, 1000));
            assert_eq!(profile.finish(|| at(t, 10_000), 1, || None).unwrap().guest_ns, 1_000_000);
            assert_eq!(profile.finish(|| at(t, 20_000), 1, || None).unwrap().guest_ns, 0);
            (profile, lap)
        };
        let t = Instant::now();

        // Its exit stamped 9 ms idles from the last boundary, the window start.
        let (profile, mut lap) = setup(t);
        profile.exit(&mut lap, Stage::Record, || at(t, 9000));
        assert_eq!(idle_state(&profile), (0, Some(at(t, 20_000)), 0));
        let window = profile.finish(|| at(t, 21_000), 1, || None).unwrap();
        assert_eq!((window.guest_ns, window.wall_ns), (1_000_000, 1_000_000));

        // Then another thread runs 20.5..20.8 on its own lap.
        let (profile, mut a) = setup(t);
        profile.exit(&mut a, Stage::Record, || at(t, 9000));
        let mut b = Lap::IDLE;
        let r = profile.enter(&mut b, Stage::Record, || at(t, 20_500));
        profile.exit(&mut b, r, || at(t, 20_800));
        let window = profile.finish(|| at(t, 21_000), 1, || None).unwrap();
        assert_eq!((window.guest_ns, window.wall_ns), (700_000, 1_000_000));
    }

    #[test]
    fn a_last_exit_reads_one_clock_for_its_lap_and_the_idle_start() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut a = Lap::IDLE;
        profile.finish(|| t, 1, || None);
        let ra = profile.enter(&mut a, Stage::Record, || at(t, 1000));
        profile.finish(|| at(t, 10_000), 1, || None);
        profile.finish(|| at(t, 20_000), 1, || None);
        // B runs 20.2..20.8 while A is still inside; A's exit then reads one
        // clock, 20.9, under the idle lock: its lap end and the idle start.
        let mut b = Lap::IDLE;
        let rb = profile.enter(&mut b, Stage::Record, || at(t, 20_200));
        profile.exit(&mut b, rb, || at(t, 20_800));
        let reads = Cell::new(0);
        profile.exit(&mut a, ra, || {
            assert!(matches!(profile.idle.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
            reads.set(reads.get() + 1);
            at(t, 20_900)
        });
        assert_eq!(reads.get(), 1);
        assert_eq!(idle_state(&profile), (0, Some(at(t, 20_900)), 0));
        let window = profile.finish(|| at(t, 21_000), 1, || None).unwrap();
        assert_eq!((window.guest_ns, window.wall_ns), (100_000, 1_000_000));
        assert_eq!(window.stages_ns[Stage::Record as usize], 19_900_000 + 600_000);
    }

    #[test]
    fn a_non_last_exit_stamps_and_charges_its_lap_before_it_leaves() {
        use std::sync::{mpsc, Arc};
        let profile = Arc::new(Profile::new());
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        let mut a = Lap::IDLE;
        let ra = profile.enter(&mut a, Stage::Record, || at(t, 1000));
        let mut b = Lap::IDLE;
        let rb = profile.enter(&mut b, Stage::Record, || at(t, 2000));
        // A leaves first: it stamps its lap end at 3 ms while still counted,
        // then pauses before the count drops.
        let (paused, a_paused) = mpsc::channel();
        let (resume, a_resume) = mpsc::channel::<()>();
        let a = {
            let profile = profile.clone();
            std::thread::spawn(move || {
                let reads = Cell::new(0);
                profile.exit(&mut a, ra, || {
                    reads.set(reads.get() + 1);
                    match reads.get() {
                        1 => {
                            assert_eq!(profile.busy.load(Ordering::Acquire), 2, "A left before stamping its lap");
                            paused.send(()).unwrap();
                            a_resume.recv().unwrap();
                            at(t, 3000)
                        }
                        // B left meanwhile, so A is last: the idle start.
                        2 => {
                            assert!(matches!(profile.idle.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
                            at(t, 5000)
                        }
                        _ => panic!("A read a third clock"),
                    }
                });
            })
        };
        a_paused.recv_timeout(Duration::from_secs(60)).unwrap();
        // B leaves at 4 ms. A is still counted, so B is not last and starts
        // no idle stretch inside A's lap.
        profile.exit(&mut b, rb, || at(t, 4000));
        assert_eq!(idle_state(&profile), (1, None, 1_000_000));
        resume.send(()).unwrap();
        a.join().unwrap();
        // The idle stretch starts at A's final stamp, after both laps.
        assert_eq!(idle_state(&profile), (0, Some(at(t, 5000)), 1_000_000));
        let window = profile.finish(|| at(t, 10_000), 1, || None).unwrap();
        assert_eq!((window.wall_ns, window.guest_ns), (10_000_000, 6_000_000));
        // A: 1..3 charged before leaving, 3..5 at the idle start; B: 2..4.
        assert_eq!(window.stages_ns[Stage::Record as usize], 4_000_000 + 2_000_000);
    }

    #[test]
    fn a_last_exit_charges_its_lap_before_a_rotation_sees_the_idle_stretch() {
        use std::sync::{mpsc, Arc};
        let profile = Arc::new(Profile::new());
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        let mut a = Lap::IDLE;
        let ra = profile.enter(&mut a, Stage::Record, || at(t, 1000));
        // A is last out: it stamps the idle start under the lock and pauses.
        let (paused, a_paused) = mpsc::channel();
        let (resume, a_resume) = mpsc::channel::<()>();
        let a = {
            let profile = profile.clone();
            std::thread::spawn(move || {
                profile.exit(&mut a, ra, || {
                    paused.send(()).unwrap();
                    a_resume.recv().unwrap();
                    at(t, 3000)
                });
            })
        };
        a_paused.recv_timeout(Duration::from_secs(60)).unwrap();
        // The window ends meanwhile: its rotation waits for A's exit, and
        // when it stamps, A's lap is already charged.
        let finisher = {
            let profile = profile.clone();
            std::thread::spawn(move || {
                let window = profile
                    .finish(
                        || {
                            assert_eq!(profile.stages[Stage::Record as usize].load(Ordering::Relaxed), 2_000_000);
                            at(t, 10_000)
                        },
                        1,
                        || None,
                    )
                    .unwrap();
                (window.wall_ns, window.guest_ns, window.stages_ns[Stage::Record as usize])
            })
        };
        std::thread::sleep(Duration::from_millis(50));
        assert!(!finisher.is_finished(), "the window ended while A was stamping its idle start");
        resume.send(()).unwrap();
        a.join().unwrap();
        // Idle 0..1 and 3..10; A's lap 1..3 in the same window.
        assert_eq!(finisher.join().unwrap(), (10_000_000, 8_000_000, 2_000_000));
    }

    #[test]
    fn a_first_enter_stamps_the_idle_end_before_another_thread_can_join() {
        use std::sync::{mpsc, Arc};
        let profile = Arc::new(Profile::new());
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        // A ends the idle stretch: it reads its boundary clock under the idle
        // lock and pauses right there, before the count leaves 0.
        let (paused, a_paused) = mpsc::channel();
        let (resume, a_resume) = mpsc::channel::<()>();
        let a = {
            let profile = profile.clone();
            std::thread::spawn(move || {
                profile.enter_busy(|| {
                    paused.send(()).unwrap();
                    a_resume.recv().unwrap();
                    at(t, 100)
                })
            })
        };
        a_paused.recv_timeout(Duration::from_secs(60)).unwrap();
        // B sees 0, so it cannot join lock-free (no `1 -> 2`): it waits on
        // the lock and must not end the stretch A already ended.
        let b = {
            let profile = profile.clone();
            std::thread::spawn(move || {
                profile.enter_busy(|| -> Instant { panic!("B ended an idle stretch A had already stamped") })
            })
        };
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(profile.busy.load(Ordering::Acquire), 0, "B joined before A published its entry");
        assert!(!b.is_finished(), "B entered while A was stamping its boundary");
        resume.send(()).unwrap();
        assert_eq!(a.join().unwrap(), Some(at(t, 100)));
        assert_eq!(b.join().unwrap(), None);
        // The idle credit ends exactly at A's entry stamp.
        assert_eq!(idle_state(&profile), (2, None, 100_000));
    }

    #[test]
    fn a_serial_scope_leaves_no_unaccounted_gap_on_a_clock_that_moves_every_read() {
        let profile = Profile::new();
        let t = Instant::now();
        let reads = Cell::new(0u64);
        // Every read is 1 ms after the one before.
        let clock = || {
            reads.set(reads.get() + 1);
            at(t, reads.get() * 1000)
        };
        let mut lap = Lap::IDLE;
        profile.finish(clock, 1, || None);
        for _ in 0..3 {
            let outer = profile.enter(&mut lap, Stage::Record, clock);
            let inner = profile.enter(&mut lap, Stage::EncodeDraw, clock);
            profile.exit(&mut lap, inner, clock);
            profile.exit(&mut lap, outer, clock);
        }
        let window = profile.finish(clock, 1, || None).unwrap();
        // One read per boundary: the window ends, then four per scope.
        assert_eq!(reads.get(), 2 + 3 * 4);
        assert_eq!((window.wall_ns, window.guest_ns), (13_000_000, 4_000_000));
        assert_eq!(window.unaccounted_ns(), 0);
    }

    #[test]
    fn an_exit_stamped_before_a_busy_rotation_idles_from_the_window_start() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 100));
        // Busy at the window end: the idle before it is 0..100.
        assert_eq!(profile.finish(|| at(t, 1000), 1, || None).unwrap().guest_ns, 100_000);
        // The exit read its clock before the rotation but stamps after it.
        profile.exit(&mut lap, r, || at(t, 900));
        assert_eq!(idle_state(&profile), (0, Some(at(t, 1000)), 0));
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 1300));
        profile.exit(&mut lap, r, || at(t, 1400));
        let next = profile.finish(|| at(t, 2000), 1, || None).unwrap();
        assert_eq!((next.guest_ns, next.wall_ns), (900_000, 1_000_000));
    }

    #[test]
    fn a_rotation_waits_for_an_enter_crediting_under_the_lock() {
        let profile = std::sync::Arc::new(Profile::new());
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        // An enter took the lock with the count at 0 but has not credited
        // the idle stretch 0..100 nor published its entry yet.
        let mut idle = profile.idle();
        assert_eq!(profile.busy.load(Ordering::Acquire), 0);
        let rotation = {
            let profile = profile.clone();
            std::thread::spawn(move || profile.finish(|| at(t, 1000), 1, || None).unwrap())
        };
        std::thread::sleep(Duration::from_millis(50));
        assert!(!rotation.is_finished(), "the window closed before the stretch was credited");
        assert_eq!(idle.end_idle(|| at(t, 100)), at(t, 100));
        profile.busy.store(1, Ordering::Release);
        drop(idle);
        assert_eq!(rotation.join().unwrap().guest_ns, 100_000);
        // The next window is still busy from that enter: no idle in it.
        assert_eq!(idle_state(&profile), (1, None, 0));
    }

    #[test]
    fn a_rotation_does_not_wait_for_threads_inside_a_stage() {
        let profile = std::sync::Arc::new(Profile::new());
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 100));
        let (done, finished) = std::sync::mpsc::channel();
        {
            let profile = profile.clone();
            std::thread::spawn(move || done.send(profile.finish(|| at(t, 1000), 1, || None).unwrap().guest_ns));
        }
        assert_eq!(finished.recv_timeout(Duration::from_secs(60)), Ok(100_000), "the rotation waited on a busy thread");
        profile.exit(&mut lap, r, || at(t, 1100));
        assert_eq!(idle_state(&profile), (0, Some(at(t, 1100)), 0));
    }

    #[test]
    fn a_credit_stamped_after_the_boundary_moves_the_window_end() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 1000));
        profile.exit(&mut lap, r, || at(t, 9000));
        // Idle from 9 ms; an enter stamped 12 ms takes the lock before a
        // rotation whose clock says 10 ms.
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 12_000));
        let window = profile.finish(|| at(t, 10_000), 1, || None).unwrap();
        // The window ends at 12 ms: idle 0..1 and 9..12 all lie inside it.
        assert_eq!((window.guest_ns, window.wall_ns), (4_000_000, 12_000_000));
        assert_eq!(profile.idle().last, Some(at(t, 12_000)));
        profile.exit(&mut lap, r, || at(t, 13_000));
        let next = profile.finish(|| at(t, 20_000), 1, || None).unwrap();
        // The next window starts at 12 ms and loses nothing: idle 13..20.
        assert_eq!((next.guest_ns, next.wall_ns), (7_000_000, 8_000_000));
    }

    #[test]
    fn the_window_start_never_moves_back_on_an_earlier_stamp() {
        let profile = Profile::new();
        let t = Instant::now();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 1000));
        profile.exit(&mut lap, r, || at(t, 2000));
        assert_eq!(profile.finish(|| at(t, 12_000), 1, || None).unwrap().guest_ns, 11_000_000);
        // A rotation stamped 11 ms after the one at 12 ms: an empty window, still at 12 ms.
        let window = profile.finish(|| at(t, 11_000), 1, || None).unwrap();
        assert_eq!((window.guest_ns, window.wall_ns), (0, 0));
        assert_eq!(profile.window.lock().unwrap().window_start, Some(at(t, 12_000)));
        // Scopes stamped before it count from 12 ms too.
        let r = profile.enter(&mut lap, Stage::Record, || at(t, 10_000));
        profile.exit(&mut lap, r, || at(t, 12_500));
        let window = profile.finish(|| at(t, 13_000), 1, || None).unwrap();
        assert_eq!((window.guest_ns, window.wall_ns), (500_000, 1_000_000));
    }

    #[test]
    fn guest_never_exceeds_wall_across_rotations_and_concurrent_scopes() {
        const THREADS: u64 = 4;
        let profile = std::sync::Arc::new(Profile::new());
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        let workers: Vec<_> = (0..THREADS)
            .map(|thread| {
                let (profile, stop) = (profile.clone(), stop.clone());
                std::thread::spawn(move || {
                    // Each thread's clock lags by its own skew, so stamps arrive out of order.
                    let skew = Duration::from_micros(thread * 50);
                    let clock = move || Instant::now().checked_sub(skew).unwrap_or(t);
                    let mut lap = Lap::IDLE;
                    while !stop.load(Ordering::Relaxed) {
                        let outer = profile.enter(&mut lap, Stage::Record, clock);
                        let inner = profile.enter(&mut lap, Stage::EncodeDraw, clock);
                        profile.exit(&mut lap, inner, clock);
                        profile.exit(&mut lap, outer, clock);
                        std::thread::yield_now();
                    }
                })
            })
            .collect();
        for _ in 0..2000 {
            let window = profile.finish(Instant::now, 1, || None).unwrap();
            assert!(window.guest_ns <= window.wall_ns, "{} ns idle in {} ns", window.guest_ns, window.wall_ns);
            std::thread::yield_now();
        }
        stop.store(true, Ordering::Relaxed);
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(idle_state(&profile).0, 0);
        let window = profile.finish(Instant::now, 1, || None).unwrap();
        assert!(window.guest_ns <= window.wall_ns, "{} ns idle in {} ns", window.guest_ns, window.wall_ns);
    }

    #[test]
    fn concurrent_scopes_never_take_the_window_lock() {
        const THREADS: u64 = 6;
        const SCOPES: u64 = 20_000;
        let profile = std::sync::Arc::new(Profile::new());
        let t = Instant::now();
        profile.finish(|| t, 1, || None);
        // Holding the window lock, every thread must still finish its scopes.
        let held = profile.window.lock().unwrap();
        // This thread keeps the backend busy around theirs: a thread that ended
        // an idle stretch would stamp its boundary no earlier than another's
        // last exit (200), and with fixed instants its first 10 us would depend
        // on the interleaving. It leaves (1 -> 0, under the idle lock) with the
        // window lock still held.
        let mut main = Lap::IDLE;
        let outer = profile.enter(&mut main, Stage::Present, || at(t, 100));
        let (done, finished) = std::sync::mpsc::channel();
        for _ in 0..THREADS {
            let (profile, done) = (profile.clone(), done.clone());
            std::thread::spawn(move || {
                let mut lap = Lap::IDLE;
                // Fixed instants: the totals do not depend on the interleaving.
                for _ in 0..SCOPES {
                    let record = profile.enter(&mut lap, Stage::Record, || at(t, 100));
                    let inner = profile.enter(&mut lap, Stage::EncodeDraw, || at(t, 110));
                    profile.exit(&mut lap, inner, || at(t, 190));
                    profile.exit(&mut lap, record, || at(t, 200));
                }
                done.send(lap.depth).unwrap();
            });
        }
        for _ in 0..THREADS {
            assert_eq!(finished.recv_timeout(Duration::from_secs(60)), Ok(0), "a scope waited on the window lock");
        }
        profile.exit(&mut main, outer, || at(t, 200));
        drop(held);
        assert_eq!(idle_state(&profile), (0, Some(at(t, 200)), 100_000));
        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        // Idle 0..100 and 200..1000, whatever the threads' order.
        assert_eq!((window.guest_ns, window.wall_ns), (900_000, 1_000_000));
        assert_eq!(window.stages_ns[Stage::Record as usize], THREADS * SCOPES * 20_000);
        assert_eq!(window.stages_ns[Stage::EncodeDraw as usize], THREADS * SCOPES * 80_000);
    }

    #[test]
    fn sub_sample_zero_reads_no_clock_and_times_no_slot() {
        let t = Instant::now();
        let mut batch = DeferredRefreshBatch::new(1, t);
        for _ in 0..4 {
            let slot = sub_at(DeferredSub::Slot, 0);
            assert!(slot.previous.is_none());
            assert!(SUBS.with_borrow(|laps| !slot_timed_at(0, laps) && laps.since.is_none()));
            let encode = sub_at(DeferredSub::Encode, 0);
            assert!(encode.previous.is_none());
            batch.buffer_miss(None);
        }
        // Outside a slot too: rate 0 times nothing.
        assert!(SUBS.with_borrow(|laps| !slot_timed_at(0, laps) && slot_timed_at(16, laps)));
        let profile = Profile::new();
        profile.finish(|| t, 1, || None);
        profile.record_deferred(batch);
        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        assert_eq!(window.deferred.subs, SubTotals::default());
        assert_eq!((window.deferred.buffer_misses, window.deferred.buffer_misses_timed), (4, 0));
        let line = window.line(1);
        for field in ["deferred_buffer_miss_ms=0.000", "deferred_buffer_misses=4", "deferred_buffer_misses_timed=0",
            "deferred_sub_slots=0", "deferred_sub_slots_timed=0", "deferred_sub_slot_ms=0.000"] {
            assert!(line.split_whitespace().any(|word| word == field), "missing {field}: {line}");
        }
    }

    #[test]
    fn encode_rt_stage_reports_separately_from_encode_compute() {
        let t = Instant::now();
        let profile = Profile::new();
        let mut lap = Lap::IDLE;
        profile.finish(|| t, 1, || None);

        let compute = profile.enter(&mut lap, Stage::EncodeCompute, || at(t, 100));
        profile.exit(&mut lap, compute, || at(t, 350)); // 0.250 ms compute
        let rt = profile.enter(&mut lap, Stage::EncodeRt, || at(t, 400));
        profile.exit(&mut lap, rt, || at(t, 800)); // 0.400 ms RT

        let window = profile.finish(|| at(t, 1000), 1, || None).unwrap();
        assert_eq!(window.stages_ns[Stage::EncodeCompute as usize], 250_000);
        assert_eq!(window.stages_ns[Stage::EncodeRt as usize], 400_000);
        let line = window.line(1);
        assert!(line.contains(" encode_compute_ms=0.250 encode_rt_ms=0.400 "), "{line}");
    }
}
