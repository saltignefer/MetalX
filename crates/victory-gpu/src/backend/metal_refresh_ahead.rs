//! Refresh-ahead of descriptor slots (`VICTORY_METAL_REFRESH_AHEAD`, off by
//! default) and the counters that say why submit-time slot stamps miss
//! (`submit-parallel/DESIGN.md`, steps R1-min and O1; `ergo-wave/d-parrec.md`, C1).
//!
//! Modes ([`Mode`]): `1` (R1) resolves buffer slots of the general path;
//! `pool` (C1) writes pool slots through the pure pass and publishes their
//! `SlotScope::Pool` stamps, and nothing else: Direct and guest windows
//! stay on the submit thread, so the same bytes never get a second GPU
//! name; `pool-verify` is `pool`, and the submit thread recomputes every
//! [`VERIFY_EVERY`]th slot it finds written ahead and compares the entry.
//!
//! `VICTORY_METAL_PARREC` (parallel frame recording, slice 1,
//! `ergo-wave/d-parrec-2.md`) takes precedence when set to `1` or
//! `shadow`: `1` is `pool`; `shadow` ([`Mode::PoolShadow`]) runs the same
//! helper and batches, but its pure pass only computes the pool entries
//! ([`predict`]), and the submit thread compares every pool slot it
//! writes at a boundary with that answer ([`ShadowCheck`]). Nothing the
//! helper computes reaches a heap.
//!
//! The title thread that queues Metal packets for the submit thread also
//! hands their deferred buffer slots to the `metal-refresh-ahead` thread.
//! That thread resolves the slots under the heaps lock in batches of
//! [`BATCH`], as a recording thread's `refresh_slots` would, and publishes
//! their stamps. The submit thread's boundary refresh then finds them
//! fresh and only checks the stamps. Pressure reclaim, texture uploads,
//! pending heap drains and residency stay on the submit thread.
//!
//! Invariants this relies on:
//! - D3D12 ordering: the title does not rewrite a descriptor that queued or
//!   executing work uses until that work completes, and its fences signal
//!   only after Metal completion. So a slot resolved for packet `k + n`
//!   while packet `k` is queued or running names what `k` names too, as the
//!   submit thread's refresh for `k + 1` does today while `k` is still in
//!   the open command buffer. A title that breaks this gets a new record
//!   key, which misses at submit and resolves again.
//! - Late memory changes: every remap, wrapper eviction and retirement
//!   bumps [`crate::descriptor::slot_memory_changed_range`]. A title memory
//!   copy (GPU byte copy or worker memmove) changes bytes, not which buffer
//!   a slot names: with the helper on it bumps nothing and is only counted
//!   ([`note_copy_kept`]). A
//!   buffer stamp holds by the range of the window it bound (`SlotScope::Range`,
//!   set by `descriptor_window`) or by the global slot memory generation, so
//!   any change after the helper resolved it makes the submit thread
//!   resolve it again. Retirement and pressure also null entries that name
//!   a released wrapper through `gpu_slots`, which the helper's writes index
//!   like any other (`write_record_reporting`).
//! - Heap lifetime: a descriptor heap lives at least until the packets
//!   that use it complete. The helper drops a job, or the rest of it, as
//!   soon as the submit thread has taken its packets from the mailbox
//!   ([`taken`]), and resolves under the heaps lock, which the submit
//!   thread needs before it can encode those packets. So it never reads a
//!   heap of completed work.
//! - One writer at a time: the helper writes Metal heap entries only under
//!   the heaps lock, through the same `refresh_slots_locked` as the submit
//!   thread. It yields that lock between batches while the submit thread
//!   waits for it ([`submit_wants`]). With
//!   `VICTORY_METAL_HEAPS_SUBMIT_PRIORITY=1` ([`submit_priority`], C1′)
//!   the submit thread says so at every site it blocks on that lock, and
//!   the helper only ever `try_lock`s it ([`lock_for_batch`]): a thread
//!   that never blocks on a mutex is on no wait-for cycle, so this adds no
//!   lock-order edge.
//!
//! `VICTORY_METAL_AHEAD_REST_WRITE` (C2, on unless `0`; [`rest_write`]):
//! in the live pool modes, the slots the helper's pure pass leaves because
//! they are Direct windows or typed buffer views ([`rest_eligible`]) are
//! candidates the helper may write too, buffer entries only, and publishes
//! with the general path's stamps, so the boundary finds them holding.
//! Under the heaps lock each candidate is checked again and written only if
//! it is still the record the pool pass read ([`rest_key`]), a buffer or
//! typed buffer view read under the views lock ([`rest_buffer_view`]), over
//! a Direct window ([`rest_backing`]) through a stable wrapper that is
//! neither a guest wrapper nor a pool section's ([`rest_wrapper`]); anything
//! else ([`RestSkip`]) stays the boundary's, never the general encoder's
//! here. It reads no title resource (the views lock's facts only), never
//! takes the texture upload batch and never drains texture regrows. R1's
//! ordering holds as written: under the heaps lock, only before the submit
//! thread takes the list, and a slot whose stamp is pool scope or whose
//! view a pool buffer answers stays the pure pass's. Their holds are
//! separate from the pool batches', sized as [`Holds`] sizes them, and a
//! hold ends at the first slot before which the submit thread waits for the
//! lock ([`RestChunk`]); the slots left are retried in the next hold.
//! Not with Direct pins (one page, one GPU name), `pool` only.
//!
//! `VICTORY_METAL_REFRESH_YIELD=1` (off by default; [`refresh_yield`]):
//! every helper hold is at most [`YIELD_MAX_SLOTS`] slots and sized from
//! the measured cost per slot for ≈ [`YIELD_BUDGET`]; while the submit
//! thread waits, or waited in the last holds, a hold is at most
//! [`YIELD_QUANTUM`], sized once the lock is held (a wait seen while
//! yielding counts, for that hold and the next ones: [`contended`]); the
//! helper never drains the texture alias rebinds, the submit thread does
//! ([`helper_drains_aliases`]). Nothing about the order or the lock
//! changes: smaller holds; a job still reaches the helper only once the
//! mailbox took its list ([`admit`]).
//!
//! `VICTORY_METAL_AHEAD_WAIT` (E7; unset or `yield` by default, `park`,
//! `count`; [`ahead_wait`]): in `park` mode, [`yield_to_submit`] spins in
//! `yield_now()` for at most [`PARK_SPIN_LIMIT`] (16) iterations and then
//! sleeps in `std::thread::park_timeout` chunks of at most [`PARK_CHUNK`]
//! up to [`YIELD_LIMIT`], woken via `Thread::unpark()` only when
//! the helper has published `HELPER_PARKING` and `SUBMIT_WAITING` or
//! `metal_deferred_ordinary_v3::INTENT` transitions to 0. [`back_off`]
//! keeps its `yield_now()` loop: it has no wake source, and on Windows
//! `park_timeout` sleeps whole milliseconds (std's `WaitOnAddress` timeout,
//! rounded up), 20 to 60 times its 16–50 µs pauses.
//! The helper still acquires the heaps lock only via `try_lock` and never
//! blocks on a mutex: a bounded `park_timeout` is not a lock and adds no
//! lock-order edge, and any lost wakeup is bounded by one [`PARK_CHUNK`].
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::metal_submit_plan::DeferredSlot;

/// Slots resolved per hold of the heaps lock.
pub(crate) const BATCH: usize = 32;
/// Jobs (one per queued packet list) waiting for the helper.
const QUEUE: usize = 32;
/// How long the helper lets a waiting submit thread go first.
const YIELD_LIMIT: Duration = Duration::from_millis(2);
/// C1′: slots per hold while the submit thread was seen waiting lately.
pub(crate) const SMALL_BATCH: usize = 8;
/// C1′: batches that stay small after the helper last saw the submit thread wait.
const SMALL_FOR: u32 = 16;
/// C1′: the helper's non-blocking tries for one batch's heaps lock before
/// it leaves the batch to the submit thread, and its pause between tries
/// (doubling from the first, at most the last: ~3 ms in all).
const ACQUIRE_TRIES: u32 = 64;
const BACKOFF_FIRST: Duration = Duration::from_micros(2);
const BACKOFF_MAX: Duration = Duration::from_micros(50);
/// E7 (`VICTORY_METAL_AHEAD_WAIT=park`): `yield_now()` spins before parking
/// in [`yield_to_submit`], and the longest `park_timeout` chunk (bounding any
/// lost wakeup). Windows' `WaitOnAddress` (std's parker there) takes whole
/// milliseconds and std rounds up, so any shorter chunk sleeps 1 ms anyway.
const PARK_SPIN_LIMIT: u64 = 16;
#[cfg(windows)]
const PARK_CHUNK: Duration = Duration::from_millis(1);
#[cfg(not(windows))]
const PARK_CHUNK: Duration = Duration::from_micros(200);

/// E7 (`VICTORY_METAL_AHEAD_WAIT`): how the helper waits for the submit thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AheadWait {
    /// Unset or `yield`: exact baseline `yield_now()` spin, no E7 counters.
    Yield,
    /// `park`: bounded `park_timeout` woken by `unpark` + E7 counters.
    Park,
    /// `count`: baseline `yield_now()` spin + E7 counters.
    Count,
}

impl AheadWait {
    pub(crate) fn parse(value: Option<&str>) -> Option<Self> {
        match value.map(str::trim) {
            None | Some("" | "yield") => Some(Self::Yield),
            Some("park") => Some(Self::Park),
            Some("count") => Some(Self::Count),
            Some(_) => None,
        }
    }

    pub(crate) fn counts(self) -> bool {
        matches!(self, Self::Park | Self::Count)
    }
}

/// `VICTORY_METAL_AHEAD_WAIT` (E7, unset/`yield` by default), read once.
pub(crate) fn ahead_wait() -> AheadWait {
    static MODE: OnceLock<AheadWait> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = victory_flags::flag_var!("VICTORY_METAL_AHEAD_WAIT");
        let mode = AheadWait::parse(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = value.as_deref().unwrap_or_default(),
                "VICTORY_METAL_AHEAD_WAIT not understood (yield, park, count): using yield");
            AheadWait::Yield
        });
        match mode {
            AheadWait::Yield => {}
            AheadWait::Park => tracing::info!(
                spin_limit = PARK_SPIN_LIMIT,
                chunk_us = PARK_CHUNK.as_micros() as u64,
                "Metal: refresh-ahead waits with bounded park_timeout + unpark (VICTORY_METAL_AHEAD_WAIT=park)"
            ),
            AheadWait::Count => tracing::info!(
                "Metal: refresh-ahead yields as before with wait/backoff counters (VICTORY_METAL_AHEAD_WAIT=count)"
            ),
        }
        mode
    })
}

/// Refresh CPU reductions (`VICTORY_METAL_REFRESH_FAST`): on by default,
/// `0` or `off` turns them off. Read once, including on the submit thread.
pub(crate) fn refresh_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_refresh_fast(std::env::var("VICTORY_METAL_REFRESH_FAST").ok().as_deref());
        if on {
            tracing::info!("Metal: coalesced refresh-ahead batches and prepared buffer recipes (VICTORY_METAL_REFRESH_FAST)");
        }
        on
    })
}

/// `VICTORY_METAL_REFRESH_FAST`: unset, empty and `1` are on; `0`, `off`
/// and any other value are off (before the default flip only `1` was on).
pub(crate) fn parse_refresh_fast(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1"))
}

/// The submit thread recomputes one in this many slots written ahead (`pool-verify`).
pub(crate) const VERIFY_EVERY: u64 = 16;

/// What `VICTORY_METAL_REFRESH_AHEAD` asks of the helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset or `0`: no helper, no jobs.
    Off,
    /// `1` (R1): buffer slots of the general path.
    Buffers,
    /// `pool` (C1): pool slots, through the pure pass.
    Pool,
    /// `pool-verify`: `pool`, and the submit thread checks a sample.
    PoolVerify,
    /// `VICTORY_METAL_PARREC=shadow`: the helper computes pool entries
    /// without writing them; the submit thread compares what it writes.
    PoolShadow,
}

impl Mode {
    /// A value of the switch; `None` if not understood.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        Some(match value.trim() {
            "" | "0" => Self::Off,
            "1" => Self::Buffers,
            "pool" => Self::Pool,
            "pool-verify" => Self::PoolVerify,
            _ => return None,
        })
    }

    /// A value of `VICTORY_METAL_PARREC`: `Some(None)` leaves the choice
    /// to `VICTORY_METAL_REFRESH_AHEAD`; `None` if not understood.
    pub(crate) fn parse_parrec(value: &str) -> Option<Option<Self>> {
        Some(match value.trim() {
            "" | "0" => None,
            "1" => Some(Self::Pool),
            "shadow" => Some(Self::PoolShadow),
            _ => return None,
        })
    }

    /// Whether the helper runs the pure pass over pool slots.
    pub(crate) fn pool(self) -> bool {
        matches!(self, Self::Pool | Self::PoolVerify | Self::PoolShadow)
    }

    /// Whether the helper's answers may reach a heap, so a queued list gets a
    /// prepared cell (`VICTORY_METAL_PREPARE_ORDINARY`): live pool modes only.
    /// [`Self::PoolShadow`] stays comparison-only: no cell, nothing described,
    /// no write at the boundary from its recipe.
    pub(crate) fn prepares(self) -> bool {
        matches!(self, Self::Pool | Self::PoolVerify)
    }
}

/// `VICTORY_METAL_PARREC` when it names a mode, else
/// `VICTORY_METAL_REFRESH_AHEAD`; with neither set, `PARREC=1` (default
/// since Stage 1; `PARREC=0` is the earlier default, no refresh-ahead).
/// Read once.
fn env_mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let parrec = std::env::var("VICTORY_METAL_PARREC").ok().or_else(|| {
            std::env::var_os("VICTORY_METAL_REFRESH_AHEAD").is_none().then(|| "1".to_owned())
        });
        if let Some(value) = parrec {
            match Mode::parse_parrec(&value) {
                Some(Some(mode)) => {
                    tracing::info!(batch = BATCH, queue = QUEUE, shadow = mode == Mode::PoolShadow,
                        "Metal: pool slots of queued packets go to the refresh-ahead helper (VICTORY_METAL_PARREC)");
                    return mode;
                }
                Some(None) => {}
                None => tracing::warn!(value = value.as_str(),
                    "VICTORY_METAL_PARREC not understood (0, 1, shadow): VICTORY_METAL_REFRESH_AHEAD decides"),
            }
        }
        let value = std::env::var("VICTORY_METAL_REFRESH_AHEAD").ok();
        let mode = value.as_deref().map_or(Some(Mode::Off), Mode::parse).unwrap_or_else(|| {
            tracing::warn!(value = value.as_deref().unwrap_or_default(),
                "VICTORY_METAL_REFRESH_AHEAD not understood (0, 1, pool, pool-verify): no refresh-ahead");
            Mode::Off
        });
        match mode {
            Mode::Off => {}
            Mode::Buffers => tracing::info!(batch = BATCH, queue = QUEUE, "Metal: buffer slots refresh ahead of submission"),
            Mode::Pool | Mode::PoolVerify | Mode::PoolShadow => tracing::info!(batch = BATCH, queue = QUEUE, verify = mode == Mode::PoolVerify,
                "Metal: pool slots are written ahead of submission (VICTORY_METAL_REFRESH_AHEAD=pool)"),
        }
        mode
    })
}

/// The mode for the packets queued now.
pub(crate) fn mode() -> Mode {
    env_mode()
}

/// Whether the helper is part of this run: job numbering, submit waits
/// and the counters. Off: nothing here runs and no thread starts.
pub(crate) fn enabled() -> bool {
    env_mode() != Mode::Off
}

/// Whether to recompute this slot written ahead (`pool-verify`, one in [`VERIFY_EVERY`]).
pub(crate) fn verify_due() -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::Relaxed).is_multiple_of(VERIFY_EVERY)
}

/// How `pool-verify` counts a slot written ahead that did not resolve
/// again: raced if the registry moved while it resolved (`moved`) or its
/// stamp no longer holds; else the heap's entry is stale (the range no
/// longer pool memory, its section retiring, no record or heap) while the
/// boundary would still use it: a mismatch.
pub(crate) fn verify_unresolved(moved: bool, holds: bool) -> Count {
    if moved || !holds { Count::VerifyRaced } else { Count::VerifyMismatch }
}

/// Whether the O1 counters run: with the frame profile or the helper.
pub(crate) fn counting() -> bool {
    static PROFILE: OnceLock<bool> = OnceLock::new();
    enabled() || *PROFILE.get_or_init(profile_env)
}

fn profile_env() -> bool {
    std::env::var_os("VICTORY_METAL_FRAME_PROFILE").is_some_and(|v| v == "1")
}

/// What bumped slot memory ([`crate::descriptor::slot_memory_changed_range`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BumpSource {
    /// A GPU byte copy or worker memmove wrote title memory (`queue::deferred::copy_written`).
    Copy,
    /// The title remapped memory (`metal::title_memory_changed`).
    Remap,
    /// Title backing was retired (`retire_title_backing`).
    Retire,
    /// A wrapper was evicted under pressure.
    Pressure,
}

impl BumpSource {
    const ALL: [Self; 4] = [Self::Copy, Self::Remap, Self::Retire, Self::Pressure];
    const KEYS: [&str; 4] = ["copy", "remap", "retire", "pressure"];

    fn from_tag(tag: u8) -> Option<Self> {
        Self::ALL.get(usize::from(tag)).copied()
    }
}

/// Why a slot stamp did not hold, read before the slot is written again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StampMiss {
    /// No stamp was ever published for the slot.
    Unpublished,
    /// The title's descriptor now holds another record: a new or changed key.
    NewKey,
    /// Same record, stamp withdrawn: its last resolution was not cacheable,
    /// or the backend invalidated the slot.
    Withdrawn,
    /// The record's view was released.
    Dead,
    /// Global scope: the heap epoch moved.
    Epoch,
    /// The title memory registry or its mapping epochs moved.
    Title,
    /// Global scope: slot memory moved somewhere, by the latest bump's source.
    Global(Option<BumpSource>),
    /// Range scope: slot memory moved inside the stamp's range, by its latest source.
    Range(Option<BumpSource>),
    /// A texture the slot names changed.
    Texture,
    /// The stamp holds when looked at again: a concurrent change.
    Raced,
    /// Pool scope (`metal_pure_slots`): its range was remapped.
    PoolRemap,
}

const MISS_KEYS: [&str; 19] = [
    "unpublished", "new_key", "withdrawn", "dead", "epoch", "title",
    "global_copy", "global_remap", "global_retire", "global_pressure", "global_other",
    "range_copy", "range_remap", "range_retire", "range_pressure", "range_other",
    "texture", "raced", "pool_remap",
];

impl StampMiss {
    fn index(self) -> usize {
        let bump = |source: Option<BumpSource>| source.map_or(4, |s| s as usize);
        match self {
            Self::Unpublished => 0,
            Self::NewKey => 1,
            Self::Withdrawn => 2,
            Self::Dead => 3,
            Self::Epoch => 4,
            Self::Title => 5,
            Self::Global(source) => 6 + bump(source),
            Self::Range(source) => 11 + bump(source),
            Self::Texture => 16,
            Self::Raced => 17,
            Self::PoolRemap => 18,
        }
    }
}

/// Who resolved a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The submit thread's boundary refresh.
    Submit,
    /// The `metal-refresh-ahead` helper.
    Ahead,
    /// A recording thread (`refresh_slots`): not counted.
    Record,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Count {
    /// Jobs queued for the helper, and jobs refused because its queue was full.
    Jobs,
    Dropped,
    /// Jobs cut short because the submit thread had taken their packets.
    Late,
    /// Slots offered (before deduplication), kept as buffer views, already
    /// fresh when the helper looked, and resolved by it.
    Slots,
    Buffer,
    Fresh,
    Resolved,
    /// Stamps the helper published, by scope, and entries it changed.
    Published,
    PublishedRange,
    PublishedGlobal,
    EntriesChanged,
    /// Helper stamps the submit thread found holding, or stale.
    HitsAtSubmit,
    StaleAtSubmit,
    /// Heaps lock holds by the helper, its yields to the submit thread,
    /// its wait for the lock and its time per job.
    Batches,
    Yields,
    AheadWaitNs,
    AheadBusyNs,
    /// The submit thread's boundary waits for the heaps lock.
    SubmitLocks,
    SubmitWaitNs,
    /// Every 64th submit stamp check, timed.
    HitChecks,
    HitCheckNs,
    /// Title memory copies that left slot stamps alone (helper on), and their bytes.
    CopiesKept,
    CopyKeptBytes,
    /// Slots the helper left to the pure pass (the pure slot pass):
    /// a pool-scope stamp, or a pool alias buffer view (`metal_pure_slots::owner`).
    SkippedPoolScope,
    /// `pool`: buffer slots handed to the helper's pure pass, slots it
    /// wrote, stamps it published, slots it left to the submit thread (not
    /// pool alias memory, pinned Direct, ...), and publications dropped
    /// because the heap epoch moved during the batch.
    PoolOffered,
    PoolWritten,
    PoolPublished,
    PoolRest,
    PoolEpochDropped,
    /// The helper's time holding the heaps lock.
    HeldNs,
    /// `pool-verify`: slots written ahead recomputed at submission, entries
    /// that differed or no longer resolve while their stamp holds, and slots
    /// that could not be recomputed because they moved since ([`verify_unresolved`]).
    VerifyChecked,
    VerifyMismatch,
    VerifyRaced,
    /// The submit thread's longest heaps lock wait at a boundary in the
    /// window ([`count_max`]): the tail [`Self::SubmitWaitNs`] sums away.
    SubmitWaitMaxNs,
    /// `VICTORY_METAL_PARREC=shadow`: pool entries the helper computed
    /// ([`predict`]); pool slots the submit thread wrote at a boundary
    /// ([`ShadowCheck::wrote`]), and of those, the ones with an answer of
    /// this list for the same record: equal, different while title memory
    /// stood still (a mismatch), different after it moved; answers for
    /// another record; answers dropped unused once their list was past.
    ParrecPredicted,
    ParrecChecked,
    ParrecMatch,
    ParrecMismatch,
    ParrecMoved,
    ParrecOtherKey,
    ParrecExpired,
    /// `VICTORY_METAL_HEAPS_SUBMIT_PRIORITY=1` (C1′): the helper's
    /// non-blocking tries for the heaps lock, batches it gave up after
    /// [`ACQUIRE_TRIES`] (left to the submit thread), and batches cut to
    /// [`SMALL_BATCH`] after it saw the submit thread wait.
    PriorityTries,
    PriorityAbandoned,
    SmallBatches,
    /// `VICTORY_METAL_AHEAD_REST_WRITE=1` ([`rest_write`]): rest slots the
    /// pure pass left that the helper may write ([`rest_eligible`]); its
    /// heaps lock holds for them; slots whose entry bytes it changed (a
    /// stale stamp over identical bytes is published, not counted), and stamps it
    /// published; under the lock, slots whose stamp held already
    /// ([`RestSkip::Fresh`]), slots it left as the pure pass's (pool stamp,
    /// pool view, typed alias of pool memory: [`RestSkip::Pool`]), and
    /// slots it refused (another record, not a buffer view, not a Direct
    /// window, no wrapper: the other [`RestSkip`]s); holds a submit thread
    /// waiting for the lock cut short ([`RestChunk`]); slots left to the
    /// boundary when the helper stopped (the lock given up, a submit thread
    /// waiting before a hold's first slot, the list taken); publications
    /// dropped because the heap epoch moved during the hold. At the
    /// boundary: the helper's rest stamps found holding, or stale (also
    /// counted in the `ahead_*_at_submit` pair).
    RestOffered,
    RestBatches,
    RestWritten,
    RestPublished,
    RestFresh,
    RestSkippedPool,
    RestRefused,
    RestYielded,
    RestLeft,
    RestEpochDropped,
    RestHitsAtSubmit,
    RestStaleAtSubmit,
    /// E7 (`VICTORY_METAL_AHEAD_WAIT=park|count`): `park_timeout` calls and
    /// their time, `unpark` wakes delivered to the helper, and `back_off`
    /// `yield_now()` spins and total time.
    AheadParks,
    AheadParkNs,
    AheadUnparks,
    AheadBackoffYields,
    AheadBackoffNs,
}

const COUNTS: usize = 61;
/// The first count of `VICTORY_METAL_AHEAD_REST_WRITE`: printed only with it on.
const FIRST_REST: Count = Count::RestOffered;
/// The first count of `VICTORY_METAL_AHEAD_WAIT=park|count`: printed only then.
const FIRST_WAIT: Count = Count::AheadParks;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CountUnit {
    Raw,
    MsFromNs,
    UsFromNs,
}

impl Count {
    const ALL: [Self; COUNTS] = [
        Self::Jobs, Self::Dropped, Self::Late, Self::Slots, Self::Buffer, Self::Fresh, Self::Resolved,
        Self::Published, Self::PublishedRange, Self::PublishedGlobal, Self::EntriesChanged,
        Self::HitsAtSubmit, Self::StaleAtSubmit, Self::Batches, Self::Yields, Self::AheadWaitNs,
        Self::AheadBusyNs, Self::SubmitLocks, Self::SubmitWaitNs, Self::HitChecks, Self::HitCheckNs,
        Self::CopiesKept, Self::CopyKeptBytes, Self::SkippedPoolScope, Self::PoolOffered, Self::PoolWritten,
        Self::PoolPublished, Self::PoolRest, Self::PoolEpochDropped, Self::HeldNs, Self::VerifyChecked,
        Self::VerifyMismatch, Self::VerifyRaced, Self::SubmitWaitMaxNs, Self::ParrecPredicted, Self::ParrecChecked,
        Self::ParrecMatch, Self::ParrecMismatch, Self::ParrecMoved, Self::ParrecOtherKey, Self::ParrecExpired,
        Self::PriorityTries, Self::PriorityAbandoned, Self::SmallBatches,
        Self::RestOffered, Self::RestBatches, Self::RestWritten, Self::RestPublished, Self::RestFresh,
        Self::RestSkippedPool, Self::RestRefused, Self::RestYielded, Self::RestLeft, Self::RestEpochDropped,
        Self::RestHitsAtSubmit, Self::RestStaleAtSubmit,
        Self::AheadParks, Self::AheadParkNs, Self::AheadUnparks, Self::AheadBackoffYields, Self::AheadBackoffNs,
    ];

    /// The key on the line and how its raw value is formatted.
    fn key(self) -> (&'static str, CountUnit) {
        use CountUnit::{MsFromNs, Raw, UsFromNs};
        match self {
            Self::Jobs => ("ahead_jobs", Raw),
            Self::Dropped => ("ahead_dropped", Raw),
            Self::Late => ("ahead_late", Raw),
            Self::Slots => ("ahead_slots", Raw),
            Self::Buffer => ("ahead_buffer_slots", Raw),
            Self::Fresh => ("ahead_fresh", Raw),
            Self::Resolved => ("ahead_resolved", Raw),
            Self::Published => ("ahead_published", Raw),
            Self::PublishedRange => ("ahead_published_range", Raw),
            Self::PublishedGlobal => ("ahead_published_global", Raw),
            Self::EntriesChanged => ("ahead_entries_changed", Raw),
            Self::HitsAtSubmit => ("ahead_hits_at_submit", Raw),
            Self::StaleAtSubmit => ("ahead_stale_at_submit", Raw),
            Self::Batches => ("ahead_batches", Raw),
            Self::Yields => ("ahead_yields", Raw),
            Self::AheadWaitNs => ("heaps_wait_ahead_ms", MsFromNs),
            Self::AheadBusyNs => ("ahead_busy_ms", MsFromNs),
            Self::SubmitLocks => ("heaps_locks_submit", Raw),
            Self::SubmitWaitNs => ("heaps_wait_submit_ms", MsFromNs),
            Self::HitChecks => ("hit_checks_sampled", Raw),
            Self::HitCheckNs => ("hit_check_sampled_ms", MsFromNs),
            Self::CopiesKept => ("slot_copies_kept", Raw),
            Self::CopyKeptBytes => ("slot_copy_kept_bytes", Raw),
            Self::SkippedPoolScope => ("ahead_skipped_pool_scope", Raw),
            Self::PoolOffered => ("ahead_pool_offered", Raw),
            Self::PoolWritten => ("ahead_pool_written", Raw),
            Self::PoolPublished => ("ahead_pool_published", Raw),
            Self::PoolRest => ("ahead_pool_rest", Raw),
            Self::PoolEpochDropped => ("ahead_pool_epoch_dropped", Raw),
            Self::HeldNs => ("ahead_held_ms", MsFromNs),
            Self::VerifyChecked => ("ahead_pool_verify_checked", Raw),
            Self::VerifyMismatch => ("ahead_pool_verify_mismatch", Raw),
            Self::VerifyRaced => ("ahead_pool_verify_raced", Raw),
            Self::SubmitWaitMaxNs => ("heaps_wait_submit_max_ms", MsFromNs),
            Self::ParrecPredicted => ("parrec_predicted", Raw),
            Self::ParrecChecked => ("parrec_checked", Raw),
            Self::ParrecMatch => ("parrec_match", Raw),
            Self::ParrecMismatch => ("parrec_mismatch", Raw),
            Self::ParrecMoved => ("parrec_moved", Raw),
            Self::ParrecOtherKey => ("parrec_other_key", Raw),
            Self::ParrecExpired => ("parrec_expired", Raw),
            Self::PriorityTries => ("ahead_priority_tries", Raw),
            Self::PriorityAbandoned => ("ahead_priority_abandoned", Raw),
            Self::SmallBatches => ("ahead_small_batches", Raw),
            Self::RestOffered => ("ahead_rest_offered", Raw),
            Self::RestBatches => ("ahead_rest_batches", Raw),
            Self::RestWritten => ("ahead_rest_written", Raw),
            Self::RestPublished => ("ahead_rest_published", Raw),
            Self::RestFresh => ("ahead_rest_fresh", Raw),
            Self::RestSkippedPool => ("ahead_rest_skipped_pool", Raw),
            Self::RestRefused => ("ahead_rest_refused", Raw),
            Self::RestYielded => ("ahead_rest_yielded", Raw),
            Self::RestLeft => ("ahead_rest_left", Raw),
            Self::RestEpochDropped => ("ahead_rest_epoch_dropped", Raw),
            Self::RestHitsAtSubmit => ("ahead_rest_hits_at_submit", Raw),
            Self::RestStaleAtSubmit => ("ahead_rest_stale_at_submit", Raw),
            Self::AheadParks => ("ahead_parks", Raw),
            Self::AheadParkNs => ("ahead_park_us", UsFromNs),
            Self::AheadUnparks => ("ahead_unparks", Raw),
            Self::AheadBackoffYields => ("ahead_backoff_yields", Raw),
            Self::AheadBackoffNs => ("ahead_backoff_us", UsFromNs),
        }
    }
}

struct Counters {
    misses: [[AtomicU64; MISS_KEYS.len()]; 2],
    bumps: [AtomicU64; 4],
    bump_bytes: [AtomicU64; 4],
    counts: [AtomicU64; COUNTS],
}

impl Counters {
    const fn new() -> Self {
        Self {
            misses: [const { [const { AtomicU64::new(0) }; MISS_KEYS.len()] }; 2],
            bumps: [const { AtomicU64::new(0) }; 4],
            bump_bytes: [const { AtomicU64::new(0) }; 4],
            counts: [const { AtomicU64::new(0) }; COUNTS],
        }
    }

    /// The counters since the last call, as one line; the
    /// `VICTORY_METAL_AHEAD_REST_WRITE` counts only with `rest`, and the
    /// `VICTORY_METAL_AHEAD_WAIT=park|count` counts only with `wait_counts`
    /// (at the end). Without them they are neither printed nor taken, so the
    /// off path costs no more than before.
    fn take_line(&self, head: std::fmt::Arguments<'_>, ahead: bool, rest: bool, wait_counts: bool) -> String {
        let take = |slot: &AtomicU64| slot.swap(0, Ordering::Relaxed);
        let mut out = String::with_capacity(1024);
        let _ = write!(out, "MetalRefreshAhead {head} ahead={}", u8::from(ahead));
        for (i, key) in BumpSource::KEYS.into_iter().enumerate() {
            let _ = write!(out, " slot_bumps_{key}={} slot_bump_{key}_mib={:.1}",
                take(&self.bumps[i]), take(&self.bump_bytes[i]) as f64 / f64::from(1u32 << 20));
        }
        for (role, name) in [(0, "submit"), (1, "ahead")] {
            for (i, key) in MISS_KEYS.into_iter().enumerate() {
                let _ = write!(out, " pre_{name}_{key}={}", take(&self.misses[role][i]));
            }
        }
        let mut write_slice = |slice: &[Count]| {
            for count in slice {
                let (key, unit) = count.key();
                let n = take(&self.counts[*count as usize]);
                match unit {
                    CountUnit::Raw => { let _ = write!(out, " {key}={n}"); }
                    CountUnit::MsFromNs => { let _ = write!(out, " {key}={:.3}", n as f64 / 1e6); }
                    CountUnit::UsFromNs => { let _ = write!(out, " {key}={}", n / 1_000); }
                }
            }
        };
        write_slice(&Count::ALL[..FIRST_REST as usize]);
        if rest { write_slice(&Count::ALL[FIRST_REST as usize..FIRST_WAIT as usize]); }
        if wait_counts { write_slice(&Count::ALL[FIRST_WAIT as usize..]); }
        out
    }
}

static COUNTERS: Counters = Counters::new();
static BUMP_TAGS: crate::remap_epoch::Tags = crate::remap_epoch::Tags::new();

pub(crate) fn count(count: Count, n: u64) {
    if n != 0 { COUNTERS.counts[count as usize].fetch_add(n, Ordering::Relaxed); }
}

/// Raises a maximum count (`SubmitWaitMaxNs`) to `n`.
pub(crate) fn count_max(count: Count, n: u64) {
    COUNTERS.counts[count as usize].fetch_max(n, Ordering::Relaxed);
}

pub(crate) fn count_since(count: Count, since: impl Into<Option<Instant>>) {
    // None: a timer `VICTORY_METAL_CLOCK_DIET=1` left unread.
    if let Some(since) = since.into() { self::count(count, since.elapsed().as_nanos() as u64); }
}

/// A slot stamp missed at `role` for `why`.
pub(crate) fn note_miss(role: Role, why: StampMiss) {
    let role = match role { Role::Submit => 0, Role::Ahead => 1, Role::Record => return };
    COUNTERS.misses[role][why.index()].fetch_add(1, Ordering::Relaxed);
}

/// Slot memory over `[at, at + len)` moved because of `source`.
pub(crate) fn note_bump(source: BumpSource, at: u64, len: u64) {
    if !counting() { return; }
    COUNTERS.bumps[source as usize].fetch_add(1, Ordering::Relaxed);
    COUNTERS.bump_bytes[source as usize].fetch_add(len, Ordering::Relaxed);
    BUMP_TAGS.note(at as usize, len as usize, source as u8);
}

/// A title memory copy of `len` bytes that, with the helper on, does not
/// bump slot memory (`queue::deferred::copy_written`).
pub(crate) fn note_copy_kept(len: u64) {
    count(Count::CopiesKept, 1);
    count(Count::CopyKeptBytes, len);
}

/// The source of the latest bump over `[at, at + len)`.
pub(crate) fn latest_bump(at: u64, len: u64) -> Option<BumpSource> {
    BUMP_TAGS.latest(at as usize, len as usize).and_then(BumpSource::from_tag)
}

/// The source of the latest bump anywhere.
pub(crate) fn last_bump() -> Option<BumpSource> {
    BUMP_TAGS.last().and_then(BumpSource::from_tag)
}

/// Whether to time this submit stamp check (every 64th).
pub(crate) fn sample_check() -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::Relaxed).is_multiple_of(64)
}

/// The line for one frame profile window, or `None` without the counters.
pub(crate) fn take_line(frame: u64, frames: u64) -> Option<String> {
    counting().then(|| COUNTERS.take_line(format_args!("frame={frame} frames={frames}"), enabled(), rest_write(), ahead_wait().counts()))
}

/// Without the frame profile the helper logs its counters itself, every few seconds.
fn log_unprofiled(last: &mut Instant) {
    const EVERY: Duration = Duration::from_secs(2);
    if profile_env() || last.elapsed() < EVERY { return; }
    let secs = last.elapsed().as_secs_f64();
    *last = Instant::now();
    let frame = crate::frame::current();
    tracing::info!("{}", COUNTERS.take_line(format_args!("frame={frame} window_s={secs:.2}"), true, rest_write(), ahead_wait().counts()));
}

/// A slot a queued draw or dispatch reads: heap, index, descriptor handle.
pub(crate) type AheadSlot = (usize, u32, u64);

/// The ordinary deferred slots of the queued packets' commands, as recorded.
/// Twins stay with the submit thread. Runs on the title thread: no lookups.
pub(crate) fn collect<'a>(uses: impl IntoIterator<Item = &'a [DeferredSlot]>) -> Vec<AheadSlot> {
    uses.into_iter().flatten().filter(|slot| slot.twin.is_none())
        .map(|slot| (slot.heap, slot.index, slot.handle)).collect()
}

/// One request per slot, at its first position with its last handle, as
/// the submit thread's plan (`metal_submit_plan::unique_deferred`) has it.
pub(crate) fn unique(slots: &[AheadSlot]) -> Vec<AheadSlot> {
    let mut positions = crate::fx::Map::default();
    let mut out: Vec<AheadSlot> = Vec::with_capacity(slots.len());
    for &slot in slots {
        let at = *positions.entry((slot.0, slot.1)).or_insert(out.len());
        if at == out.len() { out.push(slot); } else { out[at] = slot; }
    }
    out
}

/// Whether a view reads buffer memory through a window: the helper's share.
/// Texture views keep their uploads and residency on the submit thread.
pub(crate) fn is_buffer_view(view: &crate::descriptor::View, buffer_resource: impl Fn(usize) -> bool) -> bool {
    use crate::descriptor::View;
    match view {
        View::Constant(..) => true,
        View::Placed(_, _, desc) => desc[1] == 1,
        View::Shader(resource, _) | View::Unordered(resource, _, _) => buffer_resource(*resource),
        View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

// Packet lists the title queued (under `ORDER`) and the submit thread took.
static ORDER: std::sync::Mutex<()> = std::sync::Mutex::new(());
static QUEUED: AtomicU64 = AtomicU64::new(0);
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// Queues one packet list in order: under the order lock the list gets
/// its sequence (every list once, pushed or not) and `push` hands it to the
/// mailbox; a list the mailbox refuses counts as taken ([`note_taken`]). Only after the order
/// lock is let go is `work` (the helper's job, holding heaps) given to
/// `offer`, and only for a list the mailbox took: a refused list's job
/// never reaches the helper, and its heap holds drop with no lock held.
/// Whether the mailbox took the list.
pub(crate) fn admit<W>(push: impl FnOnce() -> bool, work: Option<W>, offer: impl FnOnce(u64, W)) -> bool {
    admit_in(&ORDER, &QUEUED, &TAKEN, push, work, offer)
}

/// [`admit`] over the given order lock and sequences (tests have their own).
fn admit_in<W>(order: &std::sync::Mutex<()>, queued: &AtomicU64, taken: &AtomicU64,
    push: impl FnOnce() -> bool, work: Option<W>, offer: impl FnOnce(u64, W)) -> bool {
    let guard = order.lock().unwrap_or_else(|e| e.into_inner());
    let job = queued.fetch_add(1, Ordering::AcqRel) + 1;
    let admitted = push();
    if !admitted { taken.fetch_add(1, Ordering::AcqRel); }
    drop(guard);
    match work {
        Some(work) if admitted => offer(job, work),
        work => drop(work),
    }
    admitted
}

/// The submit thread took a packet list from the mailbox.
pub(crate) fn note_taken() {
    TAKEN.fetch_add(1, Ordering::AcqRel);
}

/// Whether the submit thread has taken packet list `job`: its heaps may be
/// in use, and after its completion may be released.
pub(crate) fn taken(job: u64) -> bool {
    TAKEN.load(Ordering::Acquire) >= job
}

/// Sequences as [`taken`] sees them, for tests.
#[cfg(test)]
fn job_taken(taken: u64, job: u64) -> bool { taken >= job }

/// A heap entry as its words: GPU address, texture view, metadata
/// (`victory_metal::ir::DescriptorEntry`).
pub(crate) type Entry = [u64; 3];

/// `VICTORY_METAL_PARREC=shadow`: the pool entry the helper computed for a
/// slot of queued packet list `job`, for record `key`, while title memory
/// stood at `generation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Predicted {
    pub(crate) key: [u32; 2],
    pub(crate) entry: Entry,
    pub(crate) generation: u64,
    pub(crate) job: u64,
}

/// The helper's answers by (heap, slot), the latest list's last.
#[derive(Default)]
struct Predictions(HashMap<(usize, u32), Predicted>);

impl Predictions {
    fn insert(&mut self, heap: usize, index: u32, answer: Predicted) {
        self.0.insert((heap, index), answer);
    }

    /// The submit thread, at a boundary of list `current`, wrote `entry`
    /// for `key` into slot `index` of `heap`, with title memory at
    /// `generation`. An answer of a later list stays for its own boundary
    /// (`None`); an answer of an earlier one is dropped (`Some(ParrecExpired)`).
    fn check(&mut self, heap: usize, index: u32, key: [u32; 2], entry: Entry, generation: u64,
        current: u64) -> Option<Count> {
        let answer = *self.0.get(&(heap, index))?;
        if answer.job > current { return None; }
        self.0.remove(&(heap, index));
        Some(if answer.job < current {
            Count::ParrecExpired
        } else if answer.key != key {
            Count::ParrecOtherKey
        } else if answer.entry == entry {
            Count::ParrecMatch
        } else if answer.generation == generation {
            Count::ParrecMismatch
        } else {
            Count::ParrecMoved
        })
    }

    /// Drops the answers of lists before `current`: their boundaries are
    /// past (the submit thread takes lists in order). Returns how many.
    fn expire(&mut self, current: u64) -> u64 {
        let before = self.0.len();
        self.0.retain(|_, answer| answer.job >= current);
        (before - self.0.len()) as u64
    }
}

static PREDICTIONS: Mutex<Option<Predictions>> = Mutex::new(None);

fn predictions() -> MutexGuard<'static, Option<Predictions>> {
    PREDICTIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// `VICTORY_METAL_PARREC=shadow`: the helper's answers (heap, slot,
/// answer). Called without the heaps lock.
pub(crate) fn predict(answers: impl IntoIterator<Item = (usize, u32, Predicted)>) {
    let mut store = predictions();
    let store = store.get_or_insert_with(Predictions::default);
    let mut n = 0u64;
    for (heap, index, answer) in answers {
        store.insert(heap, index, answer);
        n += 1;
    }
    count(Count::ParrecPredicted, n);
}

/// The submit thread's comparison over one boundary pure pass, holding
/// the answers ([`shadow_check`]); lock order: heaps, then answers.
pub(crate) struct ShadowCheck {
    store: MutexGuard<'static, Option<Predictions>>,
    current: u64,
}

/// At a boundary, with `VICTORY_METAL_PARREC=shadow`: the comparison for
/// the list the submit thread took last.
pub(crate) fn shadow_check() -> Option<ShadowCheck> {
    (env_mode() == Mode::PoolShadow).then(|| ShadowCheck { store: predictions(), current: TAKEN.load(Ordering::Acquire) })
}

impl ShadowCheck {
    /// The submit thread wrote `entry` for record `key` into pool slot
    /// `index` of heap `heap`; title memory is at `generation`.
    pub(crate) fn wrote(&mut self, heap: usize, index: u32, key: [u32; 2], entry: Entry, generation: u64) {
        count(Count::ParrecChecked, 1);
        let Some(store) = self.store.as_mut() else { return };
        let Some(outcome) = store.check(heap, index, key, entry, generation, self.current) else { return };
        count(outcome, 1);
        if outcome == Count::ParrecMismatch {
            static SAID: std::sync::Once = std::sync::Once::new();
            let [gpu, view, meta] = entry;
            SAID.call_once(|| tracing::warn!(heap = format_args!("{heap:#x}"), slot = index,
                gpu = format_args!("{gpu:#x}"), view, meta,
                "Metal: the refresh-ahead helper computed another pool entry than the boundary wrote \
                 (first; VICTORY_METAL_PARREC=shadow, counted as parrec_mismatch)"));
        }
    }
}

impl Drop for ShadowCheck {
    fn drop(&mut self) {
        if let Some(store) = self.store.as_mut() {
            count(Count::ParrecExpired, store.expire(self.current));
        }
    }
}

static SUBMIT_WAITING: AtomicU32 = AtomicU32::new(0);
/// E7 (`VICTORY_METAL_AHEAD_WAIT=park`): `metal-refresh-ahead`'s thread handle,
/// stored once on thread start, and whether it is currently parked/about to park.
static HELPER_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
static HELPER_PARKING: AtomicBool = AtomicBool::new(false);

/// Wakes the helper thread if it published `HELPER_PARKING` before parking.
/// Outside `park` mode nothing publishes it: no fence, one byte load. In
/// `park` mode a release while the helper is not parking pays the fence and
/// one load, no syscall. Callers must have decremented their wait flag with
/// `Release` before calling this; the `SeqCst` fence pairs with the helper's
/// `SeqCst` fence after storing `HELPER_PARKING`.
pub(crate) fn wake_helper() {
    if ahead_wait() != AheadWait::Park { return; }
    std::sync::atomic::fence(Ordering::SeqCst);
    if HELPER_PARKING.load(Ordering::Acquire)
        && let Some(thread) = HELPER_THREAD.get()
    {
        thread.unpark();
        count(Count::AheadUnparks, 1);
    }
}

/// While held, the helper leaves the heaps lock to the submit thread.
/// Raising is a count, so guards nest (the boundary's inside a waiting
/// `heaps_lock::lock`), and the drop lowers it on unwinding too.
pub(crate) struct SubmitWants(());

impl Drop for SubmitWants {
    fn drop(&mut self) {
        if SUBMIT_WAITING.fetch_sub(1, Ordering::AcqRel) == 1 {
            wake_helper();
        }
    }
}

fn raise() -> SubmitWants {
    SUBMIT_WAITING.fetch_add(1, Ordering::AcqRel);
    SubmitWants(())
}

/// The submit thread is about to lock the heaps (only with the helper on).
pub(crate) fn submit_wants() -> Option<SubmitWants> {
    enabled().then(raise)
}

struct ParkingGuard<'a>(&'a AtomicBool);

impl Drop for ParkingGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// Outcome of one [`yield_to_submit_park_in`] wait.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ParkWaitStats {
    saw: bool,
    yields: u64,
    parks: u64,
    park_ns: u64,
}

/// E7 `park` path of [`yield_to_submit`], parameterized for unit tests.
/// Spins in `yield_now()` up to [`PARK_SPIN_LIMIT`] times, then parks in
/// [`PARK_CHUNK`] slices up to `limit`, using a `SeqCst` publish-then-recheck
/// against `submit_waiting` and `intent` so a concurrent clear on the submit
/// thread cannot miss `helper_parking` without the helper seeing the clear.
fn yield_to_submit_park_in(
    submit_waiting: &AtomicU32,
    intent: &AtomicU32,
    helper_parking: &AtomicBool,
    cancelled: impl Fn() -> bool,
    start: Instant,
    limit: Duration,
) -> ParkWaitStats {
    let mut stats = ParkWaitStats::default();
    loop {
        let waiting = submit_waiting.load(Ordering::Acquire) != 0;
        let has_intent = intent.load(Ordering::Relaxed) != 0;
        if !(waiting || has_intent) { break; }
        let elapsed = start.elapsed();
        if elapsed >= limit { break; }
        stats.saw |= waiting;
        if cancelled() { break; }
        if stats.yields < PARK_SPIN_LIMIT {
            std::thread::yield_now();
            stats.yields += 1;
        } else {
            let chunk = (limit - elapsed).min(PARK_CHUNK);
            helper_parking.store(true, Ordering::Release);
            let _clear = ParkingGuard(helper_parking);
            std::sync::atomic::fence(Ordering::SeqCst);
            let still_waiting = submit_waiting.load(Ordering::Acquire) != 0;
            let still_intent = intent.load(Ordering::Acquire) != 0;
            stats.saw |= still_waiting;
            if !(still_waiting || still_intent) || cancelled() { break; }
            std::thread::park_timeout(chunk);
            stats.parks += 1;
            stats.park_ns += start.elapsed().saturating_sub(elapsed).as_nanos() as u64;
        }
    }
    stats
}

/// Before the helper locks the heaps: let a waiting submit thread go
/// first, for at most [`YIELD_LIMIT`]. Whether it was seen waiting.
/// W12-243 `VICTORY_METAL_DEFERRED_ORDINARY_V3=1`: a submit thread's
/// intent ([`super::metal_deferred_ordinary_v3::intent`]) is let go first
/// too, for as long, without counting as seen waiting (the pace of the
/// next holds stays as the waits alone set it).
pub(crate) fn yield_to_submit(job: u64) -> bool {
    use super::metal_deferred_ordinary_v3::intent_now;
    let fast = refresh_fast() || refresh_yield();
    let start = Instant::now();
    if ahead_wait() == AheadWait::Park {
        let stats = yield_to_submit_park_in(
            &SUBMIT_WAITING,
            super::metal_deferred_ordinary_v3::intent_atomic(),
            &HELPER_PARKING,
            || fast && taken(job),
            start,
            YIELD_LIMIT,
        );
        count(Count::Yields, stats.yields);
        count(Count::AheadParks, stats.parks);
        count(Count::AheadParkNs, stats.park_ns);
        return stats.saw;
    }
    let mut yields = 0;
    let mut saw = false;
    loop {
        let waiting = SUBMIT_WAITING.load(Ordering::Acquire) != 0;
        if !(waiting || intent_now()) || start.elapsed() >= YIELD_LIMIT { break; }
        saw |= waiting;
        if fast && taken(job) { break; }
        std::thread::yield_now();
        yields += 1;
    }
    count(Count::Yields, yields);
    saw
}

/// A value of `VICTORY_METAL_HEAPS_SUBMIT_PRIORITY`: on by default (Wave 4
/// ABBA); `0`, `off` or `false` turns it off ([`super::metal_switch::default_on`]).
pub(crate) fn parse_priority(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// `VICTORY_METAL_HEAPS_SUBMIT_PRIORITY` (C1′ of the M6 design, on unless
/// `0`), read once, and only with the helper on: metal-submit raises
/// [`submit_wants`] whenever it blocks on the heaps lock, at every site
/// (`heaps_lock::lock`), not only at the boundary; the helper never blocks
/// on that lock ([`lock_for_batch`]) and shortens its holds while the
/// submit thread waits ([`Holds`]). No lock is added or reordered.
pub(crate) fn submit_priority() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled() && parse_priority(std::env::var("VICTORY_METAL_HEAPS_SUBMIT_PRIORITY").ok().as_deref());
        if on {
            tracing::info!(small_batch = SMALL_BATCH, tries = ACQUIRE_TRIES,
                "Metal: the submit thread goes first on the heaps lock (VICTORY_METAL_HEAPS_SUBMIT_PRIORITY)");
        }
        on
    })
}

/// Whether the submit thread waits for the heaps lock now.
fn submit_waiting() -> bool {
    SUBMIT_WAITING.load(Ordering::Acquire) != 0
}

/// A value of `VICTORY_METAL_AHEAD_DEMAND_YIELD`: only `1` turns it on.
pub(crate) fn parse_demand_yield(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// `VICTORY_METAL_AHEAD_DEMAND_YIELD=1` (off by default), read once, only
/// with the helper and [`submit_priority`] on (which raise
/// [`SUBMIT_WAITING`] at every site the submit thread blocks on the heaps
/// lock): a helper hold ends before its next slot once the submit thread
/// waits ([`DemandCut`]), the slots not served go back to the hold's queue
/// ([`Holds::give_back`]) for the next hold (after [`yield_to_submit`]), and
/// a hold the submit thread waits on leaves the texture alias drain to it.
/// One relaxed load per slot; while nobody waits the holds are as before:
/// no lock let go or taken that was not.
pub(crate) fn demand_yield() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = submit_priority() && parse_demand_yield(std::env::var("VICTORY_METAL_AHEAD_DEMAND_YIELD").ok().as_deref());
        if on {
            tracing::info!("Metal: refresh-ahead heaps lock holds end once the submit thread waits (VICTORY_METAL_AHEAD_DEMAND_YIELD)");
            super::metal_lever_telemetry::activate(super::metal_lever_telemetry::Lever::AheadDemandYield);
        }
        on
    })
}

/// [`demand_yield`]: whether the submit thread waits now, read relaxed
/// (a stale answer only ends a hold one slot later or sooner). With
/// `VICTORY_METAL_DEFERRED_ORDINARY_V3=1` also while it says it is about
/// to ([`super::metal_deferred_ordinary_v3::intent_now`]).
pub(crate) fn submit_waiting_now() -> bool {
    SUBMIT_WAITING.load(Ordering::Relaxed) != 0 || super::metal_deferred_ordinary_v3::intent_now()
}

/// Whether a helper hold ends before its next slot once the submit thread
/// waits ([`DemandCut`]): [`demand_yield`], or
/// `VICTORY_METAL_DEFERRED_ORDINARY_V3=1`.
pub(crate) fn hold_cuts() -> bool {
    demand_yield() || super::metal_deferred_ordinary_v3::on()
}

/// One helper hold's slots, served while [`hold_cuts`] lets it: before
/// each slot after the first, `waiting` is asked, and once it says the
/// submit thread waits no further slot is given. [`Self::served`] counts
/// those given; the rest go back ([`Holds::give_back`]). Off (`on`
/// false), every slot is given, as before. W12-243 (`first`, with
/// `VICTORY_METAL_DEFERRED_ORDINARY_V3=1`): asked before the first slot
/// too, so a hold taken while the submit thread said it is about to lock
/// serves none.
pub(crate) struct DemandCut<'a, T, W> {
    slots: std::slice::Iter<'a, T>,
    served: &'a std::cell::Cell<usize>,
    on: bool,
    first: bool,
    waiting: W,
}

impl<'a, T: Copy, W: Fn() -> bool> DemandCut<'a, T, W> {
    pub(crate) fn new(slots: &'a [T], served: &'a std::cell::Cell<usize>, on: bool, waiting: W) -> Self {
        Self::with_first(slots, served, on, on && super::metal_deferred_ordinary_v3::on(), waiting)
    }

    pub(crate) fn with_first(slots: &'a [T], served: &'a std::cell::Cell<usize>, on: bool, first: bool, waiting: W) -> Self {
        served.set(0);
        Self { slots: slots.iter(), served, on, first, waiting }
    }
}

impl<T: Copy, W: Fn() -> bool> Iterator for DemandCut<'_, T, W> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        if self.on && (self.first || self.served.get() > 0) && !self.slots.as_slice().is_empty() && (self.waiting)() { return None; }
        let slot = *self.slots.next()?;
        self.served.set(self.served.get() + 1);
        Some(slot)
    }
}

/// [`demand_yield`]: after a hold of `batch` slots that served `served`,
/// the ones it did not serve go back to `holds`; counted when cut.
pub(crate) fn give_back_unserved<T>(holds: &mut Holds<'_, T>, batch: usize, served: usize) {
    let left = batch.saturating_sub(served);
    if left == 0 { return; }
    holds.give_back(left);
    if super::metal_deferred_ordinary_v3::intent_now() { super::metal_deferred_ordinary_v3::note_cut(left); }
    use super::metal_lever_telemetry::{Count, add};
    add(Count::DemandCuts, 1);
    add(Count::DemandSlotsLeft, left as u64);
}

/// How the helper's tries for one batch went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tries {
    pub(crate) tries: u32,
    /// The submit thread was waiting at some try.
    pub(crate) saw_submit: bool,
}

/// C1′b: takes a lock only through `try_acquire`, never blocking. While
/// `waiting` (the submit thread wants the lock) or the lock is held, it
/// pauses (`backoff`, doubling from [`BACKOFF_FIRST`] to at most
/// [`BACKOFF_MAX`]) and tries again, at most [`ACQUIRE_TRIES`] times;
/// `None` then, or when `cancelled` says the job has already been taken:
/// the caller leaves the batch to the submit thread.
pub(crate) fn acquire_politely<G>(waiting: impl Fn() -> bool, cancelled: impl Fn() -> bool, mut try_acquire: impl FnMut() -> Option<G>,
    mut backoff: impl FnMut(Duration)) -> (Option<G>, Tries) {
    let mut seen = Tries::default();
    let mut pause = BACKOFF_FIRST;
    while seen.tries < ACQUIRE_TRIES && !cancelled() {
        seen.tries += 1;
        if waiting() {
            seen.saw_submit = true;
        } else if let Some(guard) = try_acquire() {
            return (Some(guard), seen);
        }
        backoff(pause);
        pause = (pause * 2).min(BACKOFF_MAX);
    }
    (None, seen)
}

/// Lets other threads run for about `pause` (at most [`BACKOFF_MAX`]):
/// short sleeps are coarse on Windows (a `park_timeout` there sleeps whole
/// milliseconds), so this yields in a loop in every mode; `park` and
/// `count` count the yields and the time.
fn back_off(pause: Duration) {
    back_off_for(ahead_wait(), pause);
}

fn back_off_for(wait: AheadWait, pause: Duration) {
    let start = Instant::now();
    let mut yields = 0u64;
    while start.elapsed() < pause {
        std::thread::yield_now();
        yields += 1;
    }
    if wait.counts() {
        count(Count::AheadBackoffYields, yields);
        count(Count::AheadBackoffNs, start.elapsed().as_nanos() as u64);
    }
}

/// The helper's heaps lock for one batch: `blocking` as before, or with
/// [`submit_priority`] only `try_acquire` ([`acquire_politely`]): `None`
/// leaves the batch to the submit thread, and a submit thread seen waiting
/// at a try, or with [`refresh_yield`] while the helper yielded before it
/// (`yielded`, [`contended`]), still keeps the next batches small
/// ([`pace_abandoned`]). Also whether the submit thread was seen waiting
/// at a try (for [`release`]).
pub(crate) fn lock_for_batch<G>(job: u64, yielded: bool, try_acquire: impl FnMut() -> Option<G>, blocking: impl FnOnce() -> G) -> (Option<G>, bool) {
    let yielding = refresh_yield();
    let fast = refresh_fast() || yielding;
    let cancelled = || fast && taken(job);
    lock_for_batch_in(submit_priority(), yielding, yielded, submit_waiting, cancelled, try_acquire, blocking, back_off, &SMALL_LEFT)
}

/// [`lock_for_batch`] with its switches (`priority`: [`submit_priority`],
/// `yielding`: [`refresh_yield`]), probes and pace (`small_left`) given.
#[allow(clippy::too_many_arguments)]
fn lock_for_batch_in<G>(priority: bool, yielding: bool, yielded: bool, waiting: impl Fn() -> bool, cancelled: impl Fn() -> bool,
    try_acquire: impl FnMut() -> Option<G>, blocking: impl FnOnce() -> G, backoff: impl FnMut(Duration),
    small_left: &AtomicU32) -> (Option<G>, bool) {
    if !priority {
        if cancelled() { return (None, false); }
        return (Some(blocking()), false);
    }
    let (guard, seen) = acquire_politely(waiting, cancelled, try_acquire, backoff);
    count(Count::PriorityTries, u64::from(seen.tries));
    if guard.is_none() {
        count(Count::PriorityAbandoned, 1);
        let contended = contended_in(yielding, yielded, seen.saw_submit);
        small_left.store(pace_abandoned(small_left.load(Ordering::Relaxed), contended), Ordering::Relaxed);
    }
    (guard, seen.saw_submit)
}

/// C1′c: batches left that stay [`SMALL_BATCH`] (the helper thread's
/// alone; an atomic only to be a plain static).
static SMALL_LEFT: AtomicU32 = AtomicU32::new(0);

/// The small batches left after one more batch, given whether the submit
/// thread was seen waiting during it.
pub(crate) fn pace(small_left: u32, saw_submit: bool) -> u32 {
    if saw_submit { SMALL_FOR } else { small_left.saturating_sub(1) }
}

/// The small batches left after a batch the helper gave up on: no batch
/// ran, so none is used up, but contention seen at a try counts as in
/// [`pace`].
pub(crate) fn pace_abandoned(small_left: u32, saw_submit: bool) -> u32 {
    if saw_submit { SMALL_FOR } else { small_left }
}

/// The batch size for `small_left`.
pub(crate) fn batch_size(small_left: u32) -> usize {
    if small_left > 0 { SMALL_BATCH } else { BATCH }
}

/// With refresh-fast, keep the first hold after observed contention small.
/// Once that hold completes without contention, restore the ordinary bound.
/// A currently waiting submit thread still gets the small batch.
fn batch_size_for(small_left: u32, waiting: bool, fast: bool) -> usize {
    if fast {
        if waiting || small_left == SMALL_FOR { SMALL_BATCH } else { BATCH }
    } else {
        batch_size(small_left)
    }
}

/// Lets the helper's heaps lock `guard` go: its hold time; with
/// [`submit_priority`], the pace of its next batches (small while the
/// submit thread was seen waiting, at a try or during the hold).
pub(crate) fn release<G>(guard: G, held: Option<Instant>, saw_submit: bool) {
    super::metal_deferred_ordinary_v3::would_cut();
    let saw_submit = saw_while_held(guard, submit_waiting, saw_submit);
    count_since(Count::HeldNs, held.filter(|_| crate::clock_diet::keeps(true)));
    let yielding = refresh_yield();
    if yielding {
        // The slots this hold served ([`note_held_slots`]); none: not measured.
        let slots = LAST_SLOTS.swap(0, Ordering::Relaxed);
        if slots != 0 && let Some(held) = held {
            let ns = u64::try_from(held.elapsed().as_nanos()).unwrap_or(u64::MAX);
            SLOT_NS.store(slot_ns_after(SLOT_NS.load(Ordering::Relaxed), ns, slots), Ordering::Relaxed);
        }
    }
    if submit_priority() || yielding {
        let left = pace(SMALL_LEFT.load(Ordering::Relaxed), saw_submit);
        SMALL_LEFT.store(left, Ordering::Relaxed);
    }
}

/// When a batch's heaps hold began, for [`release`]: read unless
/// `VICTORY_METAL_CLOCK_DIET=1` leaves the hold untimed, and always with
/// `VICTORY_METAL_REFRESH_YIELD`, which paces the next holds by it.
pub(crate) fn hold_start() -> Option<Instant> {
    (crate::clock_diet::keeps(true) || refresh_yield()).then(Instant::now)
}

/// Drops `guard` after sampling `waiting`: a submit thread blocked on the
/// lock during the hold is seen before the unlock hands it the lock.
fn saw_while_held<G>(guard: G, waiting: impl Fn() -> bool, saw_submit: bool) -> bool {
    let saw = saw_submit || waiting();
    drop(guard);
    saw
}

/// The next batch of `slots` from `*at`, sized by `size` now, and `*at`
/// moved past it (at least one slot while any is left).
fn take_sized<'a, T>(slots: &'a [T], at: &mut usize, size: impl FnOnce() -> usize) -> &'a [T] {
    let start = (*at).min(slots.len());
    let end = slots.len().min(start.saturating_add(size().max(1)));
    *at = end;
    &slots[start..end]
}

/// `slots` cut into consecutive batches, each sized by `size` as it is
/// taken (after the previous batch's hold ended).
#[cfg(test)]
fn batches_sized<'a, T>(slots: &'a [T], mut size: impl FnMut() -> usize + 'a) -> impl Iterator<Item = &'a [T]> + 'a {
    let mut at = 0;
    std::iter::from_fn(move || (at < slots.len()).then(|| take_sized(slots, &mut at, &mut size)))
}

/// The helper's slots of one job, cut into holds as it goes. [`BATCH`]
/// slots each, or with [`submit_priority`] [`SMALL_BATCH`] while the
/// submit thread was seen waiting in the last [`SMALL_FOR`] batches,
/// sized before the helper yields ([`Self::before_yield`]), as before the
/// switch. With [`refresh_yield`], [`yield_batch_size`], sized when the
/// hold is taken ([`Self::take`]) with the heaps lock held, so a submit
/// thread seen waiting while the helper yielded or locked shrinks that
/// very hold.
pub(crate) struct Holds<'a, T> {
    slots: &'a [T],
    at: usize,
    priority: bool,
    yielding: bool,
    /// Sized before the yield, not yet taken.
    early: Option<&'a [T]>,
    /// [`refresh_yield`]: the holds taken under the lock, given to the
    /// lever line when dropped.
    tally: YieldTally,
}

/// [`refresh_yield`]: holds taken with the heaps lock held, of those cut
/// to the quantum, and the slots they took (as clipped to what was left).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct YieldTally {
    holds: u64,
    quantum_holds: u64,
    slots: u64,
}

impl YieldTally {
    fn hold(&mut self, quantum: bool, slots: usize) {
        self.holds += 1;
        self.quantum_holds += u64::from(quantum);
        self.slots += slots as u64;
    }

    fn give(self) {
        use super::metal_lever_telemetry::{Count, add};
        add(Count::YieldHolds, self.holds);
        add(Count::YieldQuantumHolds, self.quantum_holds);
        add(Count::YieldSlots, self.slots);
    }
}

/// [`refresh_yield`]: one hold taken with the heaps lock held, of `slots`
/// slots, `quantum` as [`next_batch`] sized it.
pub(crate) fn note_yield_hold(quantum: bool, slots: usize) {
    let mut tally = YieldTally::default();
    tally.hold(quantum, slots);
    tally.give();
}

impl<'a, T> Holds<'a, T> {
    pub(crate) fn new(slots: &'a [T]) -> Self {
        Self::with(slots, submit_priority(), refresh_yield())
    }

    fn with(slots: &'a [T], priority: bool, yielding: bool) -> Self {
        Self { slots, at: 0, priority, yielding, early: None, tally: YieldTally::default() }
    }

    /// Whether every slot has been taken.
    pub(crate) fn done(&self) -> bool {
        self.early.is_none() && self.at >= self.slots.len()
    }

    /// Before the helper yields ([`yield_to_submit`]): without
    /// [`refresh_yield`] the next hold is sized here.
    pub(crate) fn before_yield(&mut self) {
        let priority = self.priority;
        self.before_yield_sized(|| next_batch_size(priority, false));
    }

    fn before_yield_sized(&mut self, size: impl FnOnce() -> usize) {
        if !self.yielding && self.early.is_none() && self.at < self.slots.len() {
            self.early = Some(take_sized(self.slots, &mut self.at, size));
        }
    }

    /// The next hold's slots, with the heaps lock held: the ones sized
    /// before the yield, or else ([`refresh_yield`]) sized now
    /// ([`next_batch`]) and tallied; `contended`: the submit thread was
    /// seen waiting before this hold's lock was taken ([`contended`]).
    pub(crate) fn take(&mut self, contended: bool) -> &'a [T] {
        let priority = self.priority;
        let mut quantum = None;
        let batch = self.take_sized(|| {
            let (size, q) = next_batch(priority, contended);
            quantum = q;
            size
        });
        if self.yielding { self.tally.hold(quantum.unwrap_or(false), batch.len()); }
        batch
    }

    /// The next hold's slots given up with the lock: the submit thread's,
    /// not tallied.
    pub(crate) fn skip(&mut self, contended: bool) {
        let priority = self.priority;
        self.take_sized(|| next_batch_size(priority, contended));
    }

    /// W12-189 `VICTORY_METAL_HEAPS_LOCK_DIET`: the slots the next hold
    /// takes from, read without taking them: those sized before the yield,
    /// or else the next `most` untaken (a hold sized under the lock takes
    /// at most [`YIELD_MAX_SLOTS`]).
    pub(crate) fn upcoming(&self, most: usize) -> &'a [T] {
        self.early.unwrap_or_else(|| {
            let at = self.at.min(self.slots.len());
            &self.slots[at..(at + most).min(self.slots.len())]
        })
    }

    fn take_sized(&mut self, size: impl FnOnce() -> usize) -> &'a [T] {
        match self.early.take() {
            Some(early) => early,
            None => take_sized(self.slots, &mut self.at, size),
        }
    }

    /// The last `left` slots of the hold just taken ([`Self::take`]) were
    /// not served: the next hold starts with them. A hold's slots always
    /// end where the next untaken one begins (nothing is sized early while
    /// a hold is held), so this only moves that point back.
    pub(crate) fn give_back(&mut self, left: usize) {
        debug_assert!(self.early.is_none(), "given back while a hold is sized early");
        self.at = self.at.saturating_sub(left);
    }
}

impl<T> Drop for Holds<'_, T> {
    fn drop(&mut self) {
        if self.tally.holds != 0 { self.tally.give(); }
    }
}

/// Whether the submit thread counts as seen waiting for the hold just
/// locked, for its size and the pace after it ([`release`]): seen at a
/// try or in the hold (`saw_submit`), or with [`refresh_yield`] also while
/// the helper yielded (`yielded`), though it was gone by the lock.
pub(crate) fn contended(yielded: bool, saw_submit: bool) -> bool {
    contended_in(refresh_yield(), yielded, saw_submit)
}

fn contended_in(yielding: bool, yielded: bool, saw_submit: bool) -> bool {
    saw_submit || (yielding && yielded)
}

/// The size of the helper's next batch, as [`Holds`] takes it, with
/// `priority` the caller's [`submit_priority`], read once per job. With
/// [`refresh_yield`] the hold is capped by [`yield_batch_size`] instead,
/// [`YIELD_QUANTUM`] when the submit thread waits, waited in the last
/// holds, or was seen waiting before this hold (`contended`; read only
/// then, so the earlier rule stands without the switch).
pub(crate) fn next_batch_size(priority: bool, contended: bool) -> usize {
    next_batch(priority, contended).0
}

/// [`next_batch_size`], and with [`refresh_yield`] whether the hold was
/// cut to the quantum (`None` without the switch).
pub(crate) fn next_batch(priority: bool, contended: bool) -> (usize, Option<bool>) {
    let yielding = refresh_yield();
    if !priority && !yielding { return (BATCH, None); }
    let fast = refresh_fast();
    let small_left = SMALL_LEFT.load(Ordering::Relaxed);
    let (size, quantum) = if yielding {
        let quantum = contended || small_left > 0 || submit_waiting();
        (yield_batch_size(SLOT_NS.load(Ordering::Relaxed), quantum), Some(quantum))
    } else {
        (batch_size_for(small_left, fast && submit_waiting(), fast), None)
    };
    if size < BATCH { count(Count::SmallBatches, 1); }
    (size, quantum)
}

/// [`refresh_yield`]: the hold under way serves `slots` slots, the count
/// its cost per slot is measured over in [`release`]. A hold that notes
/// none (it served nothing) is not measured.
pub(crate) fn note_held_slots(slots: usize) {
    if refresh_yield() { LAST_SLOTS.store(u32::try_from(slots).unwrap_or(u32::MAX), Ordering::Relaxed); }
}

/// `VICTORY_METAL_REFRESH_YIELD`: at most this many slots per heaps lock hold.
pub(crate) const YIELD_MAX_SLOTS: usize = 64;
/// `VICTORY_METAL_REFRESH_YIELD`: the hold the helper sizes its batches for.
pub(crate) const YIELD_BUDGET: Duration = Duration::from_micros(50);
/// `VICTORY_METAL_REFRESH_YIELD`: slots per hold while the submit thread
/// waits or was seen waiting in the last [`SMALL_FOR`] holds.
pub(crate) const YIELD_QUANTUM: usize = 16;

/// A value of `VICTORY_METAL_REFRESH_YIELD`: only `1` turns it on.
pub(crate) fn parse_yield(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// `VICTORY_METAL_REFRESH_YIELD=1` (off by default), read once, only with
/// the helper on: the helper's heaps lock holds are cut to
/// [`yield_batch_size`] (≤ [`YIELD_MAX_SLOTS`] slots, sized from the
/// measured cost per slot for ≈ [`YIELD_BUDGET`], [`YIELD_QUANTUM`] while
/// the submit thread waits or waited lately, or was seen waiting before
/// the hold) whatever `REFRESH_FAST` does, a job the submit thread took is
/// dropped before its next lock, and the texture alias drain is left to
/// the submit thread ([`helper_drains_aliases`]). Off: as before.
pub(crate) fn refresh_yield() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled() && parse_yield(std::env::var("VICTORY_METAL_REFRESH_YIELD").ok().as_deref());
        if on {
            tracing::info!(max_slots = YIELD_MAX_SLOTS, budget_us = YIELD_BUDGET.as_micros() as u64, quantum = YIELD_QUANTUM,
                "Metal: refresh-ahead heaps lock holds capped, the submit thread goes first (VICTORY_METAL_REFRESH_YIELD)");
            super::metal_lever_telemetry::activate(super::metal_lever_telemetry::Lever::RefreshYield);
        }
        on
    })
}

/// [`refresh_yield`]: slots in the next hold, given the helper's measured
/// nanoseconds per slot held (`0`: none measured yet) and whether the
/// submit thread waits or waited lately (`contended`). At most
/// [`YIELD_MAX_SLOTS`], at most what fits [`YIELD_BUDGET`], at most
/// [`YIELD_QUANTUM`] when contended, at least one.
pub(crate) fn yield_batch_size(slot_ns: u64, contended: bool) -> usize {
    let by_time = (YIELD_BUDGET.as_nanos() as u64).checked_div(slot_ns).map_or(BATCH, |n| n as usize);
    let cap = if contended { YIELD_QUANTUM } else { YIELD_MAX_SLOTS };
    by_time.clamp(1, cap)
}

/// Whether the helper's hold also drains the pending texture alias
/// rebinds (`metal.rs` `refresh_texture_aliases_locked`): not with
/// [`refresh_yield`], whose holds stay small; they stay pending for the
/// submit thread's next hold, which drains them as before.
pub(crate) fn helper_drains_aliases() -> bool {
    !refresh_yield()
}

/// [`refresh_yield`]: the helper's nanoseconds per slot held (an average
/// over its recent holds, `0` before the first), and the slots the hold
/// under way served ([`note_held_slots`]; the helper thread's alone, as
/// [`SMALL_LEFT`]).
static SLOT_NS: AtomicU64 = AtomicU64::new(0);
static LAST_SLOTS: AtomicU32 = AtomicU32::new(0);

/// The average cost per slot after a hold of `slots` slots that took
/// `held_ns`: a quarter of the new hold's cost per slot, three quarters of
/// the old average (`0`: the new hold's alone). A hold of no slots leaves
/// the average. Computed wide: no input overflows.
pub(crate) fn slot_ns_after(average: u64, held_ns: u64, slots: u32) -> u64 {
    if slots == 0 { return average; }
    let now = held_ns / u64::from(slots);
    if average == 0 { return now.max(1); }
    let mixed = (u128::from(average) * 3 + u128::from(now)) / 4;
    u64::try_from(mixed).unwrap_or(u64::MAX).max(1)
}

/// A value of `VICTORY_METAL_AHEAD_REST_WRITE`: on by default (Wave 7.3a/7.3b
/// ABBA); `0`, `off` or `false` turns it off ([`super::metal_switch::default_on`]).
pub(crate) fn parse_rest_write(value: Option<&str>) -> bool {
    super::metal_switch::default_on(value)
}

/// Whether the helper writes the rest's eligible slots: the switch, in a
/// live pool mode (not `shadow`, which writes nothing, nor `1`, which
/// writes every buffer slot through the general path already), and without
/// Direct pins (a pinned window is the submit thread's: one page, one GPU name).
pub(crate) fn rest_write_for(switch: bool, mode: Mode, pins_off: bool) -> bool {
    switch && mode.prepares() && pins_off
}

/// `VICTORY_METAL_AHEAD_REST_WRITE` ([`rest_write_for`]), read once. On by
/// default, it stays off quietly where it cannot apply; asked for there, it
/// warns.
pub(crate) fn rest_write() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_METAL_AHEAD_REST_WRITE").ok();
        if !parse_rest_write(value.as_deref()) { return false; }
        let mode = env_mode();
        let pins_off = super::metal_direct_pin::setting() == super::metal_direct_pin::Pin::Off;
        let on = rest_write_for(true, mode, pins_off);
        if on {
            tracing::info!(?mode, "Metal: the refresh-ahead helper writes the Direct and typed slots its pool pass leaves \
                (VICTORY_METAL_AHEAD_REST_WRITE)");
        } else if value.is_some() {
            tracing::warn!(?mode, pins_off, "VICTORY_METAL_AHEAD_REST_WRITE needs PARREC=1 or REFRESH_AHEAD=pool|pool-verify \
                and no Direct pins: off");
        }
        on
    })
}

/// Whether a slot the helper's pool pass left for `why` is a candidate the
/// helper may write ([`rest_write`]): a Direct window (title memory outside
/// the pool, not pinned: pins are off) or a typed buffer view (classified
/// before its memory is asked: [`rest_backing`] decides under the heaps
/// lock). Everything else stays the boundary's: no Metal heap yet,
/// textures and samplers (uploads, residency), guest, remappable and host
/// windows, anonymous sections, ranges past or retiring with their
/// section, empty views, and slots whose memory moved while they resolved.
pub(crate) fn rest_eligible(why: super::metal_pure_slots::Fallback) -> bool {
    use super::metal_pure_slots::Fallback;
    matches!(why, Fallback::Direct | Fallback::Typed)
}

/// Why the helper leaves a rest candidate to the boundary under the heaps
/// lock ([`rest_write`]). It never hands one to the general encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestSkip {
    /// The slot's stamp holds for its record already: nothing to write.
    Fresh,
    /// The pure pass's (or C1's): a pool stamp, a view a pool buffer
    /// answers, or a (typed) view of pool alias memory.
    Pool,
    /// The title named another record in the slot since the pool pass read
    /// it, or the record is gone.
    KeyChanged,
    /// Not a buffer or typed buffer view: a texture, a sampler, a view
    /// that cannot be read or names nothing.
    Kind,
    /// Title memory outside Direct windows (guest, remappable, host), or a
    /// wrapper that is a guest wrapper or a pool section's.
    Backing,
    /// No wrapper or typed view (a hole, a busy or refused mapping), or
    /// the title memory registry moved while the slot resolved.
    Unresolved,
}

impl RestSkip {
    /// The count the skip goes to.
    pub(crate) fn count(self) -> Count {
        match self {
            Self::Fresh => Count::RestFresh,
            Self::Pool => Count::RestSkippedPool,
            Self::KeyChanged | Self::Kind | Self::Backing | Self::Unresolved => Count::RestRefused,
        }
    }
}

/// The record a rest candidate is written for: the one the pool pass read
/// (`captured`), if the slot's handle still names it (`now`) and it is live.
pub(crate) fn rest_key(captured: [u32; 2], now: Option<[u32; 2]>, live: impl FnOnce([u32; 2]) -> bool) -> Result<[u32; 2], RestSkip> {
    if now != Some(captured) || !live(captured) { return Err(RestSkip::KeyChanged); }
    Ok(captured)
}

/// Whether a rest candidate's view, as read under the views lock (its
/// sampled alias address and the buffer it names, `named`), is a buffer
/// view the helper may encode without reading its resource: a constant
/// buffer, a buffer view of a resource (`named`) or of placed memory. A
/// texture (sampled, a resource of no buffer, placed texture memory) or a
/// sampler is the boundary's.
pub(crate) fn rest_buffer_view(view: &crate::descriptor::View, sampled: Option<u64>, named: Option<(u64, u64)>) -> Result<(), RestSkip> {
    if sampled.is_some() || !is_buffer_view(view, |_| named.is_some()) { return Err(RestSkip::Kind); }
    Ok(())
}

/// Whether the title range a rest candidate names (raw or typed) is the
/// helper's: a Direct window only. Pool alias memory is the pure pass's
/// (`PURE_TYPED`, C1); guest, remappable and host memory (guest wrapping,
/// holes, remaps) is the boundary's.
pub(crate) fn rest_backing(range: super::metal_memory::TitleRange) -> Result<(), RestSkip> {
    use super::metal_memory::TitleRange;
    match range {
        TitleRange::Direct { .. } => Ok(()),
        TitleRange::Alias { .. } => Err(RestSkip::Pool),
        TitleRange::Guest { .. } | TitleRange::Remappable | TitleRange::Host => Err(RestSkip::Backing),
    }
}

/// Whether the wrapper a Direct window resolved to may name the slot: not
/// a pool section's buffer (the pure pass's), not a guest wrapper (the
/// memory moved under the range since [`rest_backing`]), and resolved with
/// no mapping refusal (`refused`: busy, denied, a hole).
pub(crate) fn rest_wrapper(guest: bool, in_pool: bool, refused: bool) -> Result<(), RestSkip> {
    if in_pool { return Err(RestSkip::Pool); }
    if guest { return Err(RestSkip::Backing); }
    if refused { return Err(RestSkip::Unresolved); }
    Ok(())
}

/// What the boundary counts for a stamp the helper published, seen first
/// there (`SlotStamp::take_ahead`): the hit or the stale count; with
/// `rest` ([`rest_write`]) and a stamp not of pool scope, the same for the
/// rest; and whether `pool-verify` may recompute the slot (not a rest
/// slot: it has no pool entry to compare). `rest` off: as before C2.
pub(crate) fn ahead_mark(holds: bool, pool: bool, rest: bool) -> (Count, Option<Count>, bool) {
    let rest = rest && !pool;
    let count = if holds { Count::HitsAtSubmit } else { Count::StaleAtSubmit };
    let rest_count = rest.then_some(if holds { Count::RestHitsAtSubmit } else { Count::RestStaleAtSubmit });
    (count, rest_count, !rest)
}

/// One heaps lock hold's rest slots ([`rest_write`]): served in order up to
/// the first slot before which the submit thread waits for the lock; the
/// slots after it wait for the next hold.
#[derive(Default)]
pub(crate) struct RestChunk {
    served: std::cell::Cell<u64>,
    cut: std::cell::Cell<bool>,
}

impl RestChunk {
    /// `items` while `waiting` says no, checked before each.
    pub(crate) fn feed<'a, T: 'a>(&'a self, items: impl Iterator<Item = T> + 'a, waiting: impl Fn() -> bool + 'a)
        -> impl Iterator<Item = T> + 'a {
        items.take_while(move |_| {
            if self.cut.get() || waiting() {
                self.cut.set(true);
                return false;
            }
            self.served.set(self.served.get() + 1);
            true
        })
    }

    /// Slots served.
    pub(crate) fn served(&self) -> u64 { self.served.get() }

    /// Whether the submit thread cut the hold short.
    pub(crate) fn cut(&self) -> bool { self.cut.get() }
}

/// Whether the submit thread waits for the heaps lock now ([`RestChunk::feed`]).
pub(crate) fn submit_waits() -> bool {
    submit_waiting()
}

/// What one heaps lock hold over rest candidates did ([`rest_hold`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RestHold {
    /// Candidates looked at, in order, before a submit thread waited.
    pub(crate) served: usize,
    /// Whether a submit thread waiting for the lock cut the hold short.
    pub(crate) cut: bool,
    /// Candidates whose entry bytes the helper changed (a stale stamp over
    /// identical bytes is published, not counted); those it left, by why
    /// ([`RestSkip::count`]): stamp held already, the pure pass's, refused.
    pub(crate) written: u64,
    pub(crate) fresh: u64,
    pub(crate) pool: u64,
    pub(crate) refused: u64,
}

/// One hold over `slots`: `write` each, in order, until a submit thread
/// waits for the lock (`waiting`, checked before each: [`RestChunk`]).
/// `write` gives whether the entry's bytes changed: `Ok(false)` (a stale
/// stamp over identical bytes) is published by the caller but not written.
pub(crate) fn rest_hold<T: Copy>(slots: &[T], waiting: impl Fn() -> bool, mut write: impl FnMut(T) -> Result<bool, RestSkip>) -> RestHold {
    let chunk = RestChunk::default();
    let mut hold = RestHold::default();
    for &slot in chunk.feed(slots.iter(), waiting) {
        match write(slot).map_err(RestSkip::count) {
            Ok(entry_written) => hold.written += u64::from(entry_written),
            Err(Count::RestFresh) => hold.fresh += 1,
            Err(Count::RestSkippedPool) => hold.pool += 1,
            Err(_) => hold.refused += 1,
        }
    }
    hold.served = chunk.served() as usize;
    hold.cut = chunk.cut();
    // VICTORY_METAL_REFRESH_YIELD: the hold's cost per slot is over the slots served.
    note_held_slots(hold.served);
    hold
}

impl RestHold {
    /// The hold's counts: `rest_written` only for entries written (not
    /// stamps that held already), `rest_yielded` once for a hold a submit
    /// thread cut short, whether or not its tail is retried.
    pub(crate) fn counts(&self) -> [(Count, u64); 5] {
        [
            (Count::RestWritten, self.written), (Count::RestFresh, self.fresh), (Count::RestSkippedPool, self.pool),
            (Count::RestRefused, self.refused), (Count::RestYielded, u64::from(self.cut)),
        ]
    }

    /// Where the next hold starts in candidates `[at, len)` this hold began
    /// at, or `Err` with the candidates left to the boundary: a submit
    /// thread waited before the first one, so the helper stops. A tail cut
    /// after some candidates is the next hold's, not left.
    pub(crate) fn next(&self, at: usize, len: usize) -> Result<usize, usize> {
        if self.served == 0 { return Err(len - at); }
        Ok(at + self.served)
    }

    /// Counts the hold ([`Self::counts`]) and gives [`Self::next`], the
    /// candidates left counted as such.
    pub(crate) fn finish(&self, at: usize, len: usize) -> Option<usize> {
        for (what, n) in self.counts() { count(what, n); }
        self.next(at, len).inspect_err(|&left| count(Count::RestLeft, left as u64)).ok()
    }
}

/// The outcome of offering a job to a bounded queue.
#[derive(Debug, PartialEq, Eq)]
enum Offer { Queued, Full, Closed }

fn offer_to<T>(tx: &std::sync::mpsc::SyncSender<T>, job: T) -> Offer {
    match tx.try_send(job) {
        Ok(()) => Offer::Queued,
        Err(std::sync::mpsc::TrySendError::Full(_)) => Offer::Full,
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => Offer::Closed,
    }
}

/// A packet list's slots for the helper, with a hold on every title heap
/// they name ([`hold_heaps`]) and the cell its Metal segments carry for
/// the descriptions of their ordinary slots (`VICTORY_METAL_PREPARE_ORDINARY`).
type Job = (u64, Mode, Vec<AheadSlot>, Vec<crate::descriptor::HeapHold>, Option<Prepared>);

/// The cell a packet list's prepared descriptions go to ([`super::metal_prepare_ordinary`]).
pub(crate) type Prepared = super::metal_prepare_ordinary::Cell;

/// The helper's body for one job: list, mode, slots, and the list's cell.
pub(crate) type Run = fn(u64, Mode, &[AheadSlot], Option<&Prepared>);

/// Holds each title descriptor heap `slots` name, once, for the life of
/// the helper's job. Taken on the title thread before the packets are
/// queued, while the heaps are certainly alive: the title may release a
/// heap as soon as the submit thread has run its packets, and a delayed
/// helper would otherwise read it freed.
pub(crate) fn hold_heaps(slots: &[AheadSlot]) -> Vec<crate::descriptor::HeapHold> {
    let mut heaps: Vec<usize> = slots.iter().map(|slot| slot.0).collect();
    heaps.sort_unstable();
    heaps.dedup();
    heaps.into_iter().map(crate::descriptor::HeapHold::new).collect()
}

/// The helper's turn for one job: `run` unless the submit thread has taken
/// its list already. Its heap holds go after `run`, outside every lock.
fn serve(job: Job, run: Run) {
    let (job, mode, slots, holds, prepared) = job;
    if !taken(job) { run(job, mode, &slots, prepared.as_ref()); } else { count(Count::Late, 1); }
    drop(holds);
}

/// Hands the slots of packet list `job`, queued under `mode`, to the
/// helper, started on first use with `run` as its body, with `holds` on
/// the heaps they name ([`hold_heaps`]) and the list's `prepared` cell. A
/// full queue drops the job: the submit thread resolves those slots as
/// before, and finds the cell empty. A dropped job releases its heap holds
/// here: call it holding no lock ([`admit`]).
pub(crate) fn offer(job: u64, mode: Mode, slots: Vec<AheadSlot>, holds: Vec<crate::descriptor::HeapHold>,
    prepared: Option<Prepared>, run: Run) {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<Job>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(QUEUE);
        std::thread::Builder::new().name("metal-refresh-ahead".into()).spawn(move || {
            let _ = HELPER_THREAD.set(std::thread::current());
            // VICTORY_THREAD_PRECEDENCE=1|2: HIGHEST, otherwise unchanged; then the
            // QoS class VICTORY_METAL_THREAD_QOS asks for, as on every backend thread.
            use crate::backend::metal_submit_threads::{Live, OwnThread, own_thread_started};
            own_thread_started(OwnThread::RefreshAhead, &mut Live);
            let mut logged = Instant::now();
            for job in rx {
                serve(job, run);
                log_unprofiled(&mut logged);
            }
        }).inspect_err(|error| tracing::warn!(%error, "Metal: refresh-ahead thread did not start")).ok().map(|_| tx)
    });
    let Some(tx) = tx else { return };
    count(Count::Slots, slots.len() as u64);
    match offer_to(tx, (job, mode, slots, holds, prepared)) {
        Offer::Queued => count(Count::Jobs, 1),
        Offer::Full => count(Count::Dropped, 1),
        Offer::Closed => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_fast_is_on_unset_empty_or_one() {
        for on in [None, Some(""), Some("1"), Some(" 1 ")] {
            assert!(parse_refresh_fast(on), "{on:?}");
        }
        for off in [Some("0"), Some("off"), Some(" 0 "), Some("OFF"), Some("false"), Some("shadow"), Some("2"), Some("on")] {
            assert!(!parse_refresh_fast(off), "{off:?}");
        }
    }

    fn slot(heap: usize, index: u32, handle: u64, twin: Option<u32>) -> DeferredSlot {
        DeferredSlot { heap, index, handle, twin }
    }

    #[test]
    fn collect_keeps_ordinary_slots_of_every_command_in_order() {
        let draw = [slot(1, 4, 40, None), slot(1, 5, 50, Some(900))];
        let dispatch = [slot(2, 4, 41, None), slot(1, 4, 42, None)];
        let slots = collect([&draw[..], &[][..], &dispatch[..]]);
        assert_eq!(slots, [(1, 4, 40), (2, 4, 41), (1, 4, 42)]);
    }

    #[test]
    fn unique_keeps_first_position_and_last_handle_per_slot() {
        let slots = [(1, 4, 40), (2, 4, 41), (1, 4, 42), (1, 5, 50)];
        assert_eq!(unique(&slots), [(1, 4, 42), (2, 4, 41), (1, 5, 50)]);
        assert!(unique(&[]).is_empty());
    }

    #[test]
    fn unique_matches_the_submit_plan_for_ordinary_slots() {
        let uses = [slot(1, 4, 40, None), slot(2, 4, 41, None), slot(1, 4, 42, None), slot(1, 9, 90, None)];
        let plan = super::super::metal_submit_plan::unique_deferred(uses);
        let planned: Vec<_> = plan.ordinary().map(|s| (s.heap, s.index, s.handle)).collect();
        assert_eq!(unique(&collect([&uses[..]])), planned);
    }

    #[test]
    fn a_delayed_job_holds_its_heaps_past_the_titles_release() {
        use crate::descriptor::{heap, test_heap, test_release_heap};
        use crate::object::{This, add_ref};
        static READ: AtomicU64 = AtomicU64::new(0);
        fn read(_: u64, _: Mode, slots: &[AheadSlot], _: Option<&Prepared>) {
            for &(at, _, _) in slots {
                assert_eq!(heap(at as This).count(), 8);
                READ.fetch_add(1, Ordering::Relaxed);
            }
        }
        for (job, runs) in [(u64::MAX, true), (0, false)] {
            let (a, b) = (test_heap(8), test_heap(8));
            let slots = vec![(a as usize, 1, 10), (b as usize, 2, 20), (a as usize, 3, 30)];
            let holds = hold_heaps(&slots);
            assert_eq!(holds.len(), 2, "one hold per heap");
            // The test's own reference shows when the job lets go.
            add_ref(a);
            add_ref(b);
            // The title's final release, before the helper got to the job.
            assert_eq!(test_release_heap(a), 2);
            assert_eq!(test_release_heap(b), 2);
            let before = READ.load(Ordering::Relaxed);
            // Not taken yet: the helper reads both heaps. Taken: it skips.
            serve((job, Mode::Pool, slots, holds, None), read);
            assert_eq!(READ.load(Ordering::Relaxed) - before, if runs { 3 } else { 0 });
            // The job released its holds: the test's reference frees each heap.
            assert_eq!(test_release_heap(a), 0);
            assert_eq!(test_release_heap(b), 0);
        }
    }

    /// The one test that raises the process-wide count.
    #[test]
    fn submit_wants_nests_and_is_lowered_on_drop_and_unwind() {
        let base = SUBMIT_WAITING.load(Ordering::Acquire);
        {
            let _outer = raise();
            assert!(submit_waiting());
            {
                let _inner = raise();
                assert_eq!(SUBMIT_WAITING.load(Ordering::Acquire), base + 2);
            }
            assert_eq!(SUBMIT_WAITING.load(Ordering::Acquire), base + 1);
        }
        assert_eq!(SUBMIT_WAITING.load(Ordering::Acquire), base);
        let unwound = std::panic::catch_unwind(|| {
            let _wants = raise();
            let _nested = raise();
            panic!("a waiting submit site unwinds");
        });
        assert!(unwound.is_err());
        assert_eq!(SUBMIT_WAITING.load(Ordering::Acquire), base, "the guards lowered the count while unwinding");
    }

    #[test]
    fn priority_parses_from_the_switch() {
        assert!(parse_priority(None), "on by default");
        for off in ["0", "off", " Off ", "false"] {
            assert!(!parse_priority(Some(off)), "{off:?}");
        }
        for on in ["1", "on", " 1 ", ""] {
            assert!(parse_priority(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn a_free_lock_is_taken_at_the_first_try_without_pausing() {
        let mut pauses = Vec::new();
        let (guard, seen) = acquire_politely(|| false, || false, || Some(7), |pause| pauses.push(pause));
        assert_eq!(guard, Some(7));
        assert_eq!(seen, Tries { tries: 1, saw_submit: false });
        assert!(pauses.is_empty());
    }

    /// While the submit thread waits, the helper does not even try the
    /// lock; it backs off with doubling pauses and takes it once the
    /// submit thread is through.
    #[test]
    fn the_helper_stays_off_the_lock_while_the_submit_thread_waits() {
        let waiting = std::cell::Cell::new(3u32);
        let mut tried = 0;
        let mut pauses = Vec::new();
        let (guard, seen) = acquire_politely(
            || { let left = waiting.get(); waiting.set(left.saturating_sub(1)); left > 0 },
            || false,
            || { tried += 1; Some(()) },
            |pause| pauses.push(pause));
        assert_eq!(guard, Some(()));
        assert_eq!(tried, 1, "no try while the submit thread waits");
        assert_eq!(seen, Tries { tries: 4, saw_submit: true });
        assert_eq!(pauses, [BACKOFF_FIRST, BACKOFF_FIRST * 2, BACKOFF_FIRST * 4]);
    }

    /// A lock held for good (here by this very thread, which a blocking
    /// lock would deadlock on) is given up after a bounded number of tries
    /// and bounded pauses: the non-blocking acquirer never waits on the
    /// mutex, so it is on no wait-for cycle.
    #[test]
    fn a_held_lock_is_given_up_after_bounded_tries() {
        let heaps = std::sync::Mutex::new(());
        let _held = heaps.lock().unwrap();
        let mut pauses = Vec::new();
        let (guard, seen) = acquire_politely(|| false, || false, || heaps.try_lock().ok(), |pause| pauses.push(pause));
        assert!(guard.is_none());
        assert_eq!(seen, Tries { tries: ACQUIRE_TRIES, saw_submit: false });
        assert_eq!(pauses.len(), ACQUIRE_TRIES as usize);
        assert!(pauses.iter().all(|&pause| pause <= BACKOFF_MAX));
        let total: Duration = pauses.iter().sum();
        assert!(total <= BACKOFF_MAX * ACQUIRE_TRIES, "{total:?}");
        // The real pause is bounded too.
        let started = Instant::now();
        back_off(BACKOFF_MAX);
        assert!(started.elapsed() >= BACKOFF_MAX);
    }

    /// Another thread holding the lock: the helper's tries fail without
    /// blocking until it lets go, then succeed.
    #[test]
    fn the_helper_takes_the_lock_once_the_holder_lets_go() {
        let heaps = std::sync::Arc::new(std::sync::Mutex::new(0u32));
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let heaps = std::sync::Arc::clone(&heaps);
            std::thread::spawn(move || {
                let mut guard = heaps.lock().unwrap();
                *guard = 1;
                held_tx.send(()).unwrap();
                go_rx.recv().unwrap();
            })
        };
        held_rx.recv().unwrap();
        let mut go = Some(go_tx);
        let (guard, seen) = acquire_politely(|| false, || false, || heaps.try_lock().ok(), |_| {
            // Let the holder go after the first refusal; later refusals
            // give it time to finish.
            match go.take() {
                Some(go) => go.send(()).unwrap(),
                None => std::thread::sleep(Duration::from_millis(1)),
            }
        });
        assert_eq!(guard.as_deref(), Some(&1));
        assert!(seen.tries >= 2);
        drop(guard);
        holder.join().unwrap();
    }

    #[test]
    fn batches_shrink_while_the_submit_thread_was_seen_waiting() {
        assert_eq!(batch_size(0), BATCH);
        let mut left = pace(0, true);
        assert_eq!(left, SMALL_FOR);
        assert_eq!(batch_size(left), SMALL_BATCH);
        for _ in 1..SMALL_FOR {
            left = pace(left, false);
            assert_eq!(batch_size(left), SMALL_BATCH);
        }
        left = pace(left, false);
        assert_eq!((left, batch_size(left)), (0, BATCH));
        // Seen again: small again, for the full count.
        assert_eq!(pace(3, true), SMALL_FOR);
        assert_eq!(pace(0, false), 0);
    }

    #[test]
    fn fast_batches_coalesce_after_one_uncontended_hold() {
        let slots: Vec<_> = (0..97).collect();
        let mut left = pace(0, true);
        let mut sizes = Vec::new();
        let joined: Vec<_> = batches_sized(&slots, || {
            let size = batch_size_for(left, false, true);
            sizes.push(size);
            left = pace(left, false);
            size
        }).flatten().copied().collect();
        assert_eq!(joined, slots);
        assert_eq!(sizes, [8, 32, 32, 32]);
        // Renewed or current contention always keeps the next hold small.
        assert_eq!(batch_size_for(pace(left, true), false, true), SMALL_BATCH);
        assert_eq!(batch_size_for(0, true, true), SMALL_BATCH);
        assert_eq!(batch_size_for(SMALL_FOR - 1, false, false), SMALL_BATCH);
        assert_eq!(batch_size_for(0, false, false), BATCH);
    }

    #[test]
    fn a_taken_job_stops_retrying_without_acquiring_the_lock() {
        let taken = std::cell::Cell::new(false);
        let (guard, seen) = acquire_politely(|| true, || taken.get(), || panic!("submit waiter has priority"), |_| {
            taken.set(true);
        });
        assert_eq!(guard, None::<()>);
        assert_eq!(seen, Tries { tries: 1, saw_submit: true });
        // A list already taken never tries or waits.
        let (guard, seen) = acquire_politely(|| false, || true, || Some(()), |_| panic!("already taken"));
        assert_eq!((guard, seen), (None, Tries::default()));
    }

    #[test]
    fn an_abandoned_batch_keeps_the_contention_it_saw() {
        // Every try saw the submit thread waiting, then the helper gave up.
        let (guard, seen) = acquire_politely(|| true, || false, || Some(()), |_| {});
        assert_eq!((guard, seen.saw_submit), (None, true));
        assert_eq!(pace_abandoned(0, seen.saw_submit), SMALL_FOR);
        assert_eq!(batch_size(pace_abandoned(0, seen.saw_submit)), SMALL_BATCH);
        // Only a held lock: no batch ran, so none is used up.
        assert_eq!(pace_abandoned(2, false), 2);
        assert_eq!(pace_abandoned(0, false), 0);
    }

    /// The submit thread held the lock through every try and had cleared
    /// its wait flag by then, but the helper saw it wait while it yielded:
    /// with [`refresh_yield`] the abandoned batch still keeps the next holds
    /// a quantum; without the switch the pace is as before.
    #[test]
    fn an_abandoned_batch_keeps_the_contention_seen_while_yielding() {
        for (yielding, left) in [(true, SMALL_FOR), (false, 0)] {
            let small_left = AtomicU32::new(0);
            let tries = std::cell::Cell::new(0u32);
            let (guard, saw_submit) = lock_for_batch_in(true, yielding, true, || false, || false,
                || { tries.set(tries.get() + 1); None::<()> }, || panic!("never blocks with the priority"), |_| {}, &small_left);
            assert_eq!((guard, saw_submit, tries.get()), (None, false, ACQUIRE_TRIES), "abandoned, no wait seen at a try");
            assert_eq!(small_left.load(Ordering::Relaxed), left, "yielding {yielding}");
            if yielding {
                // The next hold ([`next_batch_size`]): not contended at its own lock, no waiter now.
                let next = yield_batch_size(1, contended_in(yielding, false, false) || small_left.load(Ordering::Relaxed) > 0);
                assert_eq!(next, YIELD_QUANTUM);
                assert_eq!(next, 16);
            }
        }
        // Without the priority nothing is tried or paced.
        let small_left = AtomicU32::new(0);
        let (guard, saw_submit) = lock_for_batch_in(false, true, true, || true, || false, || panic!("blocks"), || (), |_| {}, &small_left);
        assert_eq!((guard, saw_submit, small_left.load(Ordering::Relaxed)), (Some(()), false, 0));
    }

    #[test]
    fn a_submit_waiter_during_the_hold_is_seen_before_the_unlock() {
        // The waiter gets the lock (and stops waiting) once the guard drops.
        struct Guard<'a>(&'a std::cell::Cell<bool>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) { self.0.set(false); }
        }
        let waiting = std::cell::Cell::new(true);
        assert!(saw_while_held(Guard(&waiting), || waiting.get(), false));
        assert!(!waiting.get(), "the guard was dropped");
        let waiting = std::cell::Cell::new(false);
        assert!(!saw_while_held(Guard(&waiting), || waiting.get(), false));
        assert!(saw_while_held(Guard(&waiting), || waiting.get(), true));
    }

    #[test]
    fn batches_are_cut_by_the_size_at_each_start() {
        let slots: Vec<u32> = (0..70).collect();
        let mut sizes = [BATCH, SMALL_BATCH, SMALL_BATCH, BATCH, BATCH].into_iter();
        let cut: Vec<_> = batches_sized(&slots, || sizes.next().unwrap()).map(<[_]>::len).collect();
        assert_eq!(cut, [32, 8, 8, 22]);
        let joined: Vec<u32> = batches_sized(&slots, || SMALL_BATCH).flatten().copied().collect();
        assert_eq!(joined, slots, "every slot once, in order");
        // A zero size still moves on.
        assert_eq!(batches_sized(&slots[..3], || 0).count(), 3);
        assert_eq!(batches_sized(&[] as &[u32], || BATCH).count(), 0);
        // Without the switch the helper's holds are BATCH.
        if !submit_priority() {
            let mut holds = Holds::new(&slots);
            let mut cut = Vec::new();
            while !holds.done() { cut.push(holds.take(true).len()); }
            assert_eq!(cut, [32, 32, 6]);
        }
    }

    #[test]
    fn batches_hold_at_most_the_batch_size() {
        let slots: Vec<AheadSlot> = (0..70).map(|i| (1, i, u64::from(i))).collect();
        let sizes: Vec<_> = slots.chunks(BATCH).map(<[_]>::len).collect();
        assert_eq!(sizes, [32, 32, 6]);
    }

    #[test]
    fn only_buffer_views_go_ahead() {
        use crate::descriptor::View;
        let buffers = |resource: usize| resource == 7;
        assert!(is_buffer_view(&View::Constant(0x1000, 256), buffers));
        assert!(is_buffer_view(&View::Shader(7, None), buffers));
        assert!(is_buffer_view(&View::Unordered(7, 0, None), buffers));
        assert!(!is_buffer_view(&View::Shader(8, None), buffers));
        let mut raw = [0; 16];
        raw[1] = 1;
        assert!(is_buffer_view(&View::Placed(false, [0; 14], raw), buffers));
        raw[1] = 4;
        assert!(!is_buffer_view(&View::Placed(true, [0; 14], raw), buffers));
        assert!(!is_buffer_view(&View::Sampler([0; 13]), buffers));
    }

    #[test]
    fn a_job_counts_as_taken_once_the_submit_thread_took_its_list() {
        assert!(!job_taken(0, 1));
        assert!(!job_taken(4, 5));
        assert!(job_taken(5, 5));
        assert!(job_taken(6, 5));
    }

    #[test]
    fn a_full_queue_refuses_jobs_instead_of_blocking() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        assert_eq!(offer_to(&tx, 1), Offer::Queued);
        assert_eq!(offer_to(&tx, 2), Offer::Full);
        assert_eq!(rx.recv().unwrap(), 1);
        assert_eq!(offer_to(&tx, 3), Offer::Queued);
        drop(rx);
        assert_eq!(offer_to(&tx, 4), Offer::Closed);
    }

    #[test]
    fn miss_reasons_have_one_key_each() {
        let all = [
            StampMiss::Unpublished, StampMiss::NewKey, StampMiss::Withdrawn, StampMiss::Dead, StampMiss::Epoch,
            StampMiss::Title, StampMiss::Global(Some(BumpSource::Copy)), StampMiss::Global(Some(BumpSource::Remap)),
            StampMiss::Global(Some(BumpSource::Retire)), StampMiss::Global(Some(BumpSource::Pressure)),
            StampMiss::Global(None), StampMiss::Range(Some(BumpSource::Copy)), StampMiss::Range(Some(BumpSource::Remap)),
            StampMiss::Range(Some(BumpSource::Retire)), StampMiss::Range(Some(BumpSource::Pressure)),
            StampMiss::Range(None), StampMiss::Texture, StampMiss::Raced, StampMiss::PoolRemap,
        ];
        let indices: Vec<_> = all.iter().map(|why| why.index()).collect();
        assert_eq!(indices, (0..MISS_KEYS.len()).collect::<Vec<_>>());
        assert_eq!(MISS_KEYS[StampMiss::Range(Some(BumpSource::Copy)).index()], "range_copy");
        assert_eq!(MISS_KEYS[StampMiss::Global(None).index()], "global_other");
        assert_eq!(MISS_KEYS[StampMiss::PoolRemap.index()], "pool_remap");
        for (i, count) in Count::ALL.into_iter().enumerate() {
            assert_eq!(count as usize, i);
        }
    }

    #[test]
    fn the_line_has_number_values_and_resets() {
        let counters = Counters::new();
        counters.counts[Count::AheadBusyNs as usize].store(2_500_000, Ordering::Relaxed);
        counters.counts[Count::HitsAtSubmit as usize].store(7, Ordering::Relaxed);
        counters.misses[0][StampMiss::Range(Some(BumpSource::Copy)).index()].store(3, Ordering::Relaxed);
        counters.bumps[BumpSource::Copy as usize].store(2, Ordering::Relaxed);
        counters.bump_bytes[BumpSource::Copy as usize].store(3 << 20, Ordering::Relaxed);
        let line = counters.take_line(format_args!("frame=9 frames=1"), true, false, false);
        assert!(line.starts_with("MetalRefreshAhead frame=9 frames=1 ahead=1 slot_bumps_copy=2 slot_bump_copy_mib=3.0 "), "{line}");
        for field in [" pre_submit_range_copy=3 ", " pre_ahead_range_copy=0 ", " ahead_hits_at_submit=7 ", " ahead_busy_ms=2.500 "] {
            assert!(line.contains(field), "{field} in {line}");
        }
        // Fields added later go at the end of the line.
        assert!(line.contains(" slot_copies_kept=0 slot_copy_kept_bytes=0 ahead_skipped_pool_scope=0 "), "{line}");
        assert!(line.ends_with(" ahead_pool_offered=0 ahead_pool_written=0 ahead_pool_published=0 ahead_pool_rest=0 \
            ahead_pool_epoch_dropped=0 ahead_held_ms=0.000 ahead_pool_verify_checked=0 ahead_pool_verify_mismatch=0 \
            ahead_pool_verify_raced=0 heaps_wait_submit_max_ms=0.000 parrec_predicted=0 parrec_checked=0 parrec_match=0 \
            parrec_mismatch=0 parrec_moved=0 parrec_other_key=0 parrec_expired=0 ahead_priority_tries=0 \
            ahead_priority_abandoned=0 ahead_small_batches=0"), "{line}");
        // The analyzer reads key=number pairs.
        for pair in line.split(' ').skip(1) {
            let (_, value) = pair.split_once('=').expect(pair);
            assert!(value.parse::<f64>().is_ok(), "{pair}");
        }
        let again = counters.take_line(format_args!("frame=10 frames=1"), false, false, false);
        assert!(again.contains(" ahead=0 ") && again.contains(" ahead_hits_at_submit=0 "), "{again}");
    }

    #[test]
    fn an_unresolved_slot_whose_stamp_holds_is_a_mismatch() {
        assert_eq!(verify_unresolved(false, true), Count::VerifyMismatch);
        assert_eq!(verify_unresolved(true, true), Count::VerifyRaced);
        assert_eq!(verify_unresolved(false, false), Count::VerifyRaced);
        assert_eq!(verify_unresolved(true, false), Count::VerifyRaced);
    }

    #[test]
    fn modes_parse_from_the_switch() {
        for (value, mode) in [("", Mode::Off), ("0", Mode::Off), ("1", Mode::Buffers), ("pool", Mode::Pool),
            ("pool-verify", Mode::PoolVerify), (" pool ", Mode::Pool)] {
            assert_eq!(Mode::parse(value), Some(mode), "{value:?}");
        }
        for value in ["2", "on", "Pool", "pool_verify", "verify"] {
            assert_eq!(Mode::parse(value), None, "{value:?}");
        }
        assert!(Mode::Pool.pool() && Mode::PoolVerify.pool() && Mode::PoolShadow.pool());
        assert!(!Mode::Off.pool() && !Mode::Buffers.pool());
    }

    #[test]
    fn only_live_pool_modes_prepare_ordinary_writes() {
        assert!(Mode::Pool.prepares() && Mode::PoolVerify.prepares());
        // PARREC=shadow computes and compares; it never hands the boundary a write
        assert!(!Mode::PoolShadow.prepares());
        assert!(!Mode::Off.prepares() && !Mode::Buffers.prepares());
        for value in ["shadow", " shadow "] {
            let mode = Mode::parse_parrec(value).flatten().unwrap();
            assert!(mode.pool() && !mode.prepares(), "{value:?}");
        }
    }

    #[test]
    fn parrec_names_pool_or_shadow_and_otherwise_defers() {
        for (value, mode) in [("", None), ("0", None), ("1", Some(Mode::Pool)), ("shadow", Some(Mode::PoolShadow)),
            (" shadow ", Some(Mode::PoolShadow))] {
            assert_eq!(Mode::parse_parrec(value), Some(mode), "{value:?}");
        }
        for value in ["2", "pool", "Shadow", "on"] {
            assert_eq!(Mode::parse_parrec(value), None, "{value:?}");
        }
    }

    fn answer(key: [u32; 2], gpu_va: u64, generation: u64, job: u64) -> Predicted {
        Predicted { key, entry: [gpu_va, 0, 256], generation, job }
    }

    #[test]
    fn a_boundary_compares_only_answers_of_its_own_list() {
        let mut store = Predictions::default();
        store.insert(1, 4, answer([7, 1], 0x1000, 3, 5));
        store.insert(1, 5, answer([7, 2], 0x2000, 3, 5));
        store.insert(1, 6, answer([7, 3], 0x3000, 3, 5));
        store.insert(1, 7, answer([7, 4], 0x4000, 3, 5));
        store.insert(1, 8, answer([7, 5], 0x5000, 3, 6));
        store.insert(1, 9, answer([7, 6], 0x6000, 3, 4));
        let entry = |va| [va, 0, 256];
        assert_eq!(store.check(1, 4, [7, 1], entry(0x1000), 3, 5), Some(Count::ParrecMatch));
        assert_eq!(store.check(1, 5, [7, 2], entry(0x2100), 3, 5), Some(Count::ParrecMismatch));
        assert_eq!(store.check(1, 6, [7, 3], entry(0x3100), 4, 5), Some(Count::ParrecMoved));
        assert_eq!(store.check(1, 7, [8, 4], entry(0x4000), 3, 5), Some(Count::ParrecOtherKey));
        // A later list's answer waits for its own boundary; an earlier list's is dropped.
        assert_eq!(store.check(1, 8, [7, 5], entry(0x5000), 3, 5), None);
        assert_eq!(store.check(1, 9, [7, 6], entry(0x6000), 3, 5), Some(Count::ParrecExpired));
        // Each answer is used once; slots without one are not counted.
        assert_eq!(store.check(1, 4, [7, 1], entry(0x1000), 3, 5), None);
        assert_eq!(store.check(2, 4, [7, 1], entry(0x1000), 3, 5), None);
        assert_eq!(store.check(1, 8, [7, 5], entry(0x5000), 3, 6), Some(Count::ParrecMatch));
    }

    #[test]
    fn answers_of_past_lists_expire() {
        let mut store = Predictions::default();
        store.insert(1, 1, answer([1, 1], 0x1000, 0, 3));
        store.insert(1, 2, answer([1, 2], 0x2000, 0, 4));
        store.insert(1, 3, answer([1, 3], 0x3000, 0, 5));
        assert_eq!(store.expire(4), 1);
        assert_eq!(store.expire(4), 0);
        assert_eq!(store.0.len(), 2);
        assert_eq!(store.expire(6), 2);
        assert!(store.0.is_empty());
    }

    #[test]
    fn rest_write_is_on_by_default_in_a_live_pool_mode_without_pins() {
        for off in ["0", " 0 ", "off", "OFF", "false"] {
            assert!(!parse_rest_write(Some(off)), "{off:?}");
        }
        for on in [None, Some(""), Some("1"), Some("on"), Some(" 1 ")] {
            assert!(parse_rest_write(on), "{on:?}");
        }
        for mode in [Mode::Off, Mode::Buffers, Mode::Pool, Mode::PoolVerify, Mode::PoolShadow] {
            assert!(!rest_write_for(false, mode, true), "{mode:?}: the switch off");
            assert!(!rest_write_for(true, mode, false), "{mode:?}: Direct pins");
        }
        for (mode, on) in [(Mode::Off, false), (Mode::Buffers, false), (Mode::PoolShadow, false), (Mode::Pool, true),
            (Mode::PoolVerify, true)] {
            assert_eq!(rest_write_for(true, mode, true), on, "{mode:?}");
        }
        if std::env::var_os("VICTORY_METAL_AHEAD_REST_WRITE").is_none() {
            let pins_off = super::super::metal_direct_pin::setting() == super::super::metal_direct_pin::Pin::Off;
            assert_eq!(rest_write(), rest_write_for(true, env_mode(), pins_off), "unset: on where it applies");
        }
    }

    /// Only Direct windows and typed buffer views are the helper's to write;
    /// every other reason the pool pass left a slot keeps it the boundary's.
    #[test]
    fn only_direct_and_typed_rest_slots_are_written_ahead() {
        use super::super::metal_pure_slots::Fallback;
        let eligible: Vec<_> = Fallback::ALL.into_iter().filter(|&why| rest_eligible(why)).collect();
        assert_eq!(eligible, [Fallback::Typed, Fallback::Direct]);
    }

    /// Switch off: a stamp written ahead counts at the boundary as before
    /// C2, and `pool-verify` may recompute it.
    #[test]
    fn rest_off_counts_ahead_marks_as_before() {
        for holds in [false, true] {
            for pool in [false, true] {
                let base = if holds { Count::HitsAtSubmit } else { Count::StaleAtSubmit };
                assert_eq!(ahead_mark(holds, pool, false), (base, None, true), "holds={holds} pool={pool}");
            }
        }
        // A pool stamp with the switch on counts as before too.
        assert_eq!(ahead_mark(true, true, true), (Count::HitsAtSubmit, None, true));
    }

    /// Switch off, the line is the base line even with rest counts raised,
    /// and those are not even taken (no swap of theirs on the off path);
    /// on, the rest counts go at its end, and are taken.
    #[test]
    fn rest_counts_print_only_with_the_switch() {
        let counters = Counters::new();
        for (i, count) in Count::ALL[FIRST_REST as usize..FIRST_WAIT as usize].iter().enumerate() {
            counters.counts[*count as usize].store(100 + i as u64, Ordering::Relaxed);
        }
        let off = counters.take_line(format_args!("frame=1 frames=1"), true, false, false);
        assert!(!off.contains("ahead_rest_"), "{off}");
        assert!(off.ends_with(" ahead_small_batches=0"), "{off}");
        for (i, count) in Count::ALL[FIRST_REST as usize..FIRST_WAIT as usize].iter().enumerate() {
            assert_eq!(counters.counts[*count as usize].load(Ordering::Relaxed), 100 + i as u64, "{count:?} untouched while off");
        }
        for count in &Count::ALL[FIRST_REST as usize..FIRST_WAIT as usize] {
            counters.counts[*count as usize].store(0, Ordering::Relaxed);
        }
        counters.counts[Count::RestWritten as usize].store(5, Ordering::Relaxed);
        counters.counts[Count::RestHitsAtSubmit as usize].store(4, Ordering::Relaxed);
        let on = counters.take_line(format_args!("frame=2 frames=1"), true, true, false);
        assert!(on.ends_with(" ahead_small_batches=0 ahead_rest_offered=0 ahead_rest_batches=0 ahead_rest_written=5 \
            ahead_rest_published=0 ahead_rest_fresh=0 ahead_rest_skipped_pool=0 ahead_rest_refused=0 ahead_rest_yielded=0 \
            ahead_rest_left=0 ahead_rest_epoch_dropped=0 ahead_rest_hits_at_submit=4 ahead_rest_stale_at_submit=0"), "{on}");
        assert_eq!(counters.counts[Count::RestWritten as usize].load(Ordering::Relaxed), 0, "taken while on");
        assert_eq!(&off[..off.find(" ahead_small_batches").unwrap()].replace("frame=1", "frame=2"),
            &on[..on.find(" ahead_small_batches").unwrap()], "the same keys before the rest counts");
    }

    /// The batch size with the submit priority off is the full batch, read
    /// from the caller's flag (no `submit_priority` per batch).
    #[test]
    fn batches_without_priority_are_full() {
        assert_eq!(next_batch_size(false, false), BATCH);
        assert_eq!(next_batch_size(false, true), BATCH, "a wait seen changes nothing without the switches");
        let slots: Vec<u32> = (0..(BATCH as u32 * 2 + 3)).collect();
        let sizes: Vec<usize> = batches_sized(&slots, || next_batch_size(false, false)).map(<[u32]>::len).collect();
        assert_eq!(sizes, [BATCH, BATCH, 3]);
    }

    /// A rest candidate is written only for the record the pool pass read,
    /// still named by the slot's handle and live.
    #[test]
    fn a_rest_candidate_whose_key_changed_is_left() {
        let (key, other) = ([7, 1], [7, 2]);
        assert_eq!(rest_key(key, Some(key), |_| true), Ok(key));
        assert_eq!(rest_key(key, Some(other), |_| true), Err(RestSkip::KeyChanged), "the title named another record");
        assert_eq!(rest_key(key, None, |_| true), Err(RestSkip::KeyChanged), "no record now");
        assert_eq!(rest_key(key, Some(key), |_| false), Err(RestSkip::KeyChanged), "the record died");
        assert_eq!(RestSkip::KeyChanged.count(), Count::RestRefused);
    }

    /// Only buffer views (as read under the views lock) are the helper's:
    /// textures, placed texture memory, samplers and sampled aliases are refused.
    #[test]
    fn only_buffer_views_are_rest_written() {
        use crate::descriptor::View;
        let named = Some((0x10_0000, 0x1000));
        let mut placed_buffer = [0u32; 16];
        placed_buffer[1] = 1;
        let mut placed_texture = [0u32; 16];
        placed_texture[1] = 3;
        for (view, sampled, named, ok) in [
            (View::Constant(0x10_0000, 256), None, None, true),
            (View::Shader(0x5000, None), None, named, true),
            (View::Unordered(0x5000, 0, None), None, named, true),
            (View::Placed(false, [0; 14], placed_buffer), None, None, true),
            (View::Shader(0x5000, None), None, None, false),
            (View::Unordered(0x5000, 0, None), None, None, false),
            (View::Placed(true, [0; 14], placed_texture), None, None, false),
            (View::Sampler([0; 13]), None, None, false),
            (View::ConsoleSampler([0; 27]), None, None, false),
            (View::Shader(0x5000, None), Some(0x9000), named, false),
        ] {
            let want = if ok { Ok(()) } else { Err(RestSkip::Kind) };
            assert_eq!(rest_buffer_view(&view, sampled, named), want, "{view:?} sampled={sampled:?} named={named:?}");
        }
        assert_eq!(RestSkip::Kind.count(), Count::RestRefused);
    }

    /// Direct windows only: a (typed) alias of pool memory stays the pure
    /// pass's (PURE_TYPED, C1), guest, remappable and host memory the boundary's.
    #[test]
    fn only_direct_windows_are_rest_written() {
        use super::super::metal_memory::TitleRange;
        assert_eq!(rest_backing(TitleRange::Direct { start: 0, end: 0x1000 }), Ok(()));
        assert_eq!(rest_backing(TitleRange::Alias { address: 0x8000, start: 0, end: 0x1000 }), Err(RestSkip::Pool));
        assert_eq!(RestSkip::Pool.count(), Count::RestSkippedPool);
        for range in [TitleRange::Guest { start: 0, end: 0x1000 }, TitleRange::Remappable, TitleRange::Host] {
            assert_eq!(rest_backing(range), Err(RestSkip::Backing), "{range:?}");
        }
        assert_eq!(RestSkip::Backing.count(), Count::RestRefused);
    }

    /// The wrapper a Direct window bound: a pool section's is the pure
    /// pass's, a guest wrapper or a refused mapping the boundary's.
    #[test]
    fn only_stable_wrappers_name_rest_slots() {
        assert_eq!(rest_wrapper(false, false, false), Ok(()));
        assert_eq!(rest_wrapper(false, true, false), Err(RestSkip::Pool));
        assert_eq!(rest_wrapper(true, false, false), Err(RestSkip::Backing));
        assert_eq!(rest_wrapper(true, true, false), Err(RestSkip::Pool));
        assert_eq!(rest_wrapper(false, false, true), Err(RestSkip::Unresolved));
        assert_eq!(RestSkip::Unresolved.count(), Count::RestRefused);
    }

    /// `rest_written` counts entries whose bytes changed, never stale
    /// stamps over identical bytes (published all the same), stamps that
    /// held already or slots left; each skip goes to its own count.
    #[test]
    fn rest_written_counts_only_entries_written() {
        let outcomes = [Ok(true), Err(RestSkip::Fresh), Ok(true), Err(RestSkip::Pool), Err(RestSkip::KeyChanged),
            Err(RestSkip::Fresh), Err(RestSkip::Kind), Err(RestSkip::Backing), Err(RestSkip::Unresolved), Ok(false)];
        let mut published = Vec::new();
        let hold = rest_hold(&[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9], || false, |i| {
            let written = outcomes[i]?;
            published.push(i);
            Ok(written)
        });
        assert_eq!(published, [0, 2, 9], "unchanged bytes are published too");
        assert_eq!(hold, RestHold { served: 10, cut: false, written: 2, fresh: 2, pool: 1, refused: 4 });
        assert_eq!(hold.counts(), [(Count::RestWritten, 2), (Count::RestFresh, 2), (Count::RestSkippedPool, 1),
            (Count::RestRefused, 4), (Count::RestYielded, 0)]);
        assert_eq!(hold.next(10, 20), Ok(20));
    }

    /// `rest_yielded` counts a hold a submit thread cut short, once; the
    /// tail it cut is the next hold's, not left. Only a submit thread
    /// waiting before the first slot leaves the rest to the boundary.
    #[test]
    fn rest_yielded_counts_only_holds_a_waiter_cut() {
        // A whole hold: nothing yielded, the next hold goes on after it.
        let hold = rest_hold(&[0u32; 4], || false, |_| Ok(true));
        assert_eq!((hold.served, hold.cut, hold.counts()[4]), (4, false, (Count::RestYielded, 0)));
        assert_eq!(hold.next(0, 10), Ok(4), "a normal tail is the next hold's");

        // Cut after two slots: one yield, the tail retried from slot 2.
        let arrived = std::cell::Cell::new(false);
        let hold = rest_hold(&[0u32, 1, 2, 3], || arrived.get(), |slot| {
            if slot == 1 { arrived.set(true); }
            Ok(true)
        });
        assert_eq!((hold.served, hold.cut, hold.written), (2, true, 2));
        assert_eq!(hold.counts()[4], (Count::RestYielded, 1));
        assert_eq!(hold.next(0, 4), Ok(2), "the cut tail is retried, not left");

        // Waiting before the first slot: one yield, the rest left.
        let hold = rest_hold(&[0u32; 4], || true, |_| unreachable!("nothing is written"));
        assert_eq!((hold.served, hold.cut, hold.written), (0, true, 0));
        assert_eq!(hold.counts()[4], (Count::RestYielded, 1));
        assert_eq!(hold.next(6, 10), Err(4));
    }

    /// A title range at `va` the stamp tests resolve against (each test its
    /// own 4 MiB bucket, so one test's bump leaves another's stamp), and a
    /// record over it.
    fn rest_range(va: u64) -> (u64, u64, [u32; 2]) {
        let len = 64u64 << 10;
        (va, len, crate::descriptor::test_constant_record(va, len as u32))
    }

    /// The helper's rest publication, as `write_rest_ahead` makes it: the
    /// general path's range stamp of the record it wrote, then the mark.
    fn publish_rest_ahead(stamp: &crate::descriptor::SlotStamp, va: u64, len: u64, key: [u32; 2]) {
        use crate::descriptor::{SlotMemory, SlotScope};
        stamp.publish_scoped(key, 1, None, SlotScope::Range(va, len, SlotMemory::for_range(va, len)));
        stamp.mark_ahead();
    }

    /// The boundary finds a rest slot written ahead holding for its record:
    /// a hit, counted as the helper's rest hit, seen once, not recomputed.
    #[test]
    fn a_rest_slot_written_ahead_is_a_hit_at_the_boundary() {
        let (va, len, key) = rest_range(0x7_7d40_0000);
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let stamp = crate::descriptor::SlotStamp::default();
        publish_rest_ahead(&stamp, va, len, key);
        let holds = stamp.holds_scoped(key, || 1);
        assert!(holds, "the boundary skips the slot");
        assert!(!stamp.is_pool(), "the general path's scope, not the pure pass's");
        assert!(stamp.take_ahead());
        assert_eq!(ahead_mark(holds, stamp.is_pool(), true), (Count::HitsAtSubmit, Some(Count::RestHitsAtSubmit), false));
        assert!(!stamp.take_ahead(), "the first boundary to look takes the mark");
        assert!(stamp.holds_scoped(key, || 2), "a range stamp ignores the heap epoch, as the boundary's own");
    }

    /// The title names another record in the slot between the helper's
    /// write and the boundary: the stamp no longer holds for the slot's
    /// record, so the boundary resolves it again, counted stale.
    #[test]
    fn a_new_key_after_the_helper_wrote_is_refreshed_at_the_boundary() {
        let (va, len, key) = rest_range(0x7_7dc0_0000);
        #[cfg(windows)]
        let _reading = crate::watch::title_memory_reading_range(va as usize, len as usize);
        let other = crate::descriptor::test_constant_record(va + 256, len as u32);
        assert_ne!(key, other);
        // The title's write is seen (`note_title_write`) or only read back.
        for seen in [true, false] {
            let stamp = crate::descriptor::SlotStamp::default();
            publish_rest_ahead(&stamp, va, len, key);
            if seen { stamp.note_title_write(Some(other)); }
            let holds = stamp.holds_scoped(other, || 1);
            assert!(!holds, "seen={seen}");
            assert_eq!(stamp.miss_reason(other, || 1), StampMiss::NewKey, "seen={seen}");
            assert!(stamp.take_ahead());
            assert_eq!(ahead_mark(holds, stamp.is_pool(), true), (Count::StaleAtSubmit, Some(Count::RestStaleAtSubmit), false));
        }
        // Title memory moving under the range after the write: stale too.
        let stamp = crate::descriptor::SlotStamp::default();
        publish_rest_ahead(&stamp, va, len, key);
        crate::descriptor::slot_memory_changed_range(va, len, BumpSource::Remap);
        assert!(!stamp.holds_scoped(key, || 1));
    }

    /// A hold over rest slots ends before the first slot the submit thread
    /// waits for the heaps lock at; the slots after it wait for the next hold.
    #[test]
    fn a_submit_waiter_cuts_the_rest_hold_short() {
        let arrived = std::cell::Cell::new(false);
        let chunk = RestChunk::default();
        let served: Vec<u32> = chunk.feed(0..8u32, || arrived.get())
            .inspect(|&slot| if slot == 2 { arrived.set(true) }).collect();
        assert_eq!(served, [0, 1, 2]);
        assert_eq!((chunk.served(), chunk.cut()), (3, true));

        // Waiting already when the hold starts: nothing is written.
        let chunk = RestChunk::default();
        assert_eq!(chunk.feed(0..8u32, || true).count(), 0);
        assert_eq!((chunk.served(), chunk.cut()), (0, true));

        // No waiter: the whole hold.
        let chunk = RestChunk::default();
        assert_eq!(chunk.feed(0..8u32, || false).count(), 8);
        assert_eq!((chunk.served(), chunk.cut()), (8, false));

        // The check is made once per slot, before it.
        let checks = std::cell::Cell::new(0u32);
        let chunk = RestChunk::default();
        let _ = chunk.feed(0..5u32, || { checks.set(checks.get() + 1); false }).count();
        assert_eq!(checks.get(), 5);
    }

    #[test]
    fn refresh_yield_parses_from_the_switch_and_is_off_by_default() {
        assert!(!parse_yield(None), "off by default");
        for off in ["0", "", "on", "true", "2"] {
            assert!(!parse_yield(Some(off)), "{off:?}");
        }
        assert!(parse_yield(Some("1")));
        assert!(parse_yield(Some(" 1 ")));
        // The test process sets no switch: the helper sizes as before.
        assert!(!refresh_yield());
    }

    /// `VICTORY_METAL_REFRESH_YIELD` off: [`next_batch_size`] is exactly
    /// the earlier rule, with and without the submit priority.
    #[test]
    fn refresh_yield_off_keeps_the_baseline_batch_size() {
        assert!(!refresh_yield());
        assert_eq!(next_batch_size(false, false), BATCH);
        assert_eq!(next_batch_size(false, true), BATCH);
        for fast in [false, true] {
            for waiting in [false, true] {
                for small_left in [0, 1, SMALL_FOR - 1, SMALL_FOR] {
                    let earlier = if fast {
                        if waiting || small_left == SMALL_FOR { SMALL_BATCH } else { BATCH }
                    } else if small_left > 0 { SMALL_BATCH } else { BATCH };
                    assert_eq!(batch_size_for(small_left, fast && waiting, fast), earlier, "{fast} {waiting} {small_left}");
                }
            }
        }
    }

    /// Each hold is at most [`YIELD_MAX_SLOTS`] slots and at most what fits
    /// [`YIELD_BUDGET`] at the measured cost per slot, never zero.
    #[test]
    fn yield_caps_each_hold_by_slots_and_time() {
        assert_eq!(yield_batch_size(0, false), BATCH, "nothing measured yet");
        assert_eq!(yield_batch_size(1, false), YIELD_MAX_SLOTS, "cheap slots: the slot cap");
        assert_eq!(yield_batch_size(1_000, false), 50, "1 us a slot: 50 us");
        assert_eq!(yield_batch_size(5_000, false), 10);
        assert_eq!(yield_batch_size(1_000_000, false), 1, "one slot at least");
        assert_eq!(yield_batch_size(1, true), YIELD_QUANTUM, "the submit thread waits: a quantum");
        assert_eq!(yield_batch_size(10_000, true), 5, "the time cap still holds");
        for ns in [0, 1, 100, 781, 782, 3_125, 50_000, u64::MAX] {
            for contended in [false, true] {
                let size = yield_batch_size(ns, contended);
                assert!((1..=YIELD_MAX_SLOTS).contains(&size), "{ns} {contended}: {size}");
                assert!(!contended || size <= YIELD_QUANTUM);
            }
        }
    }

    /// A large batch is cut into slices of at most [`YIELD_MAX_SLOTS`]
    /// slots, in order, losing and repeating none.
    #[test]
    fn yield_splits_large_batches_into_capped_slices() {
        let slots: Vec<u32> = (0..1_000).collect();
        let sizes: Vec<usize> = batches_sized(&slots, || yield_batch_size(1, false)).map(<[u32]>::len).collect();
        assert!(sizes.iter().all(|&n| (1..=YIELD_MAX_SLOTS).contains(&n)), "{sizes:?}");
        assert_eq!(sizes.len(), 1_000_usize.div_ceil(YIELD_MAX_SLOTS));
        let joined: Vec<u32> = batches_sized(&slots, || yield_batch_size(2_000, false)).flatten().copied().collect();
        assert_eq!(joined, slots);
    }

    /// The cost per slot follows the holds, a quarter at a time.
    #[test]
    fn slot_cost_average_follows_the_holds() {
        assert_eq!(slot_ns_after(0, 64_000, 64), 1_000, "the first hold alone");
        assert_eq!(slot_ns_after(1_000, 32_000, 8), 1_750);
        assert_eq!(slot_ns_after(0, 0, 1), 1, "never zero once measured");
        // A hold that served nothing is no sample.
        assert_eq!(slot_ns_after(0, 5_000, 0), 0);
        assert_eq!(slot_ns_after(1_000, 5_000, 0), 1_000);
        // No input overflows.
        assert_eq!(slot_ns_after(u64::MAX, u64::MAX, 1), u64::MAX);
        assert_eq!(slot_ns_after(u64::MAX, 0, 1), u64::MAX / 4 * 3 + 2);
        assert_eq!(slot_ns_after(1, u64::MAX, 1), u64::MAX / 4 + 1);
        // The last hold of a job is what is left, not the size asked for.
        let slots: Vec<u32> = (0..70).collect();
        let mut at = 64;
        assert_eq!(take_sized(&slots, &mut at, || YIELD_MAX_SLOTS).len(), 6);
        assert_eq!(at, 70);
        // A hold twice as costly per slot halves the next hold.
        let ns = (0..32).fold(1_000, |avg, _| slot_ns_after(avg, 2_000 * 16, 16));
        assert_eq!(yield_batch_size(ns, false), 25);
    }

    /// While the submit thread waits, the helper takes no lock (it backs
    /// off; the holds after are a quantum) and then resumes where it
    /// stopped: every slot is served once, in order, after the submit
    /// thread let go.
    #[test]
    fn a_waiting_submit_thread_gets_the_lock_and_the_helper_resumes() {
        let slots: Vec<u32> = (0..200).collect();
        let waiting = std::cell::Cell::new(0u32);
        let small_left = std::cell::Cell::new(0u32);
        let mut served = Vec::new();
        let mut holds = Vec::new();
        let submit_turns = std::cell::Cell::new(0u32);
        let mut at = 0;
        while at < slots.len() {
            // The submit thread starts waiting for the lock before the 3rd hold, for three tries.
            if holds.len() == 2 { waiting.set(3); }
            let (guard, seen) = acquire_politely(
                || { let left = waiting.get(); if left > 0 { waiting.set(left - 1); submit_turns.set(submit_turns.get() + 1); } left > 0 },
                || false, || Some(()), |_| {});
            assert!(guard.is_some(), "the helper gets the lock back once the submit thread is through");
            // Sized with the lock held ([`Holds::take`]): the wait seen while locking counts at once.
            let batch = take_sized(&slots, &mut at,
                || yield_batch_size(1, seen.saw_submit || small_left.get() > 0 || waiting.get() > 0));
            small_left.set(pace(small_left.get(), seen.saw_submit));
            served.extend_from_slice(batch);
            holds.push(batch.len());
        }
        assert_eq!(submit_turns.get(), 3, "the helper stayed off the lock while the submit thread waited");
        assert_eq!(served, slots, "no slot lost or repeated");
        assert_eq!(holds[..2], [YIELD_MAX_SLOTS; 2], "{holds:?}");
        assert_eq!(holds[2], YIELD_QUANTUM, "the hold the submit thread waited before is a quantum: {holds:?}");
        assert!(holds[2..].iter().all(|&n| n <= YIELD_QUANTUM), "a quantum after contention: {holds:?}");

        // Within a rest hold the check is per slot: the hold ends at once and
        // the next hold starts at the first slot not served.
        let arrived = std::cell::Cell::new(false);
        let mut wrote = Vec::new();
        let hold = rest_hold(&slots[..40], || arrived.get(), |slot| {
            wrote.push(slot);
            if slot == 16 { arrived.set(true); }
            Ok(true)
        });
        assert_eq!((hold.served, hold.cut), (17, true));
        assert_eq!(hold.next(0, 40), Ok(17), "the rest resumes after the submit thread");
        arrived.set(false);
        let rest = rest_hold(&slots[17..40], || arrived.get(), |slot| { wrote.push(slot); Ok(true) });
        assert_eq!((rest.served, rest.cut), (23, false));
        assert_eq!(wrote, slots[..40]);
    }

    /// A list the mailbox refuses never reaches the helper, even with an
    /// earlier list still queued: the refusal counts as taken, the refused
    /// list's job is dropped and the queued one stays the helper's. Every
    /// job is given out, or dropped, with the order lock let go.
    #[test]
    fn a_closed_mailbox_never_offers_the_refused_list() {
        let order = std::sync::Mutex::new(());
        let (queued, taken) = (AtomicU64::new(0), AtomicU64::new(0));
        let offered = std::cell::RefCell::new(Vec::new());
        let dropped = std::cell::RefCell::new(Vec::new());
        struct Work<'a>(u32, &'a std::sync::Mutex<()>, &'a std::cell::RefCell<Vec<(u32, bool)>>);
        impl Drop for Work<'_> {
            fn drop(&mut self) { self.2.borrow_mut().push((self.0, self.1.try_lock().is_ok())); }
        }
        let offer = |job: u64, work: Work<'_>| { offered.borrow_mut().push((job, work.0, order.try_lock().is_ok())); };
        // Job 1 is admitted and stays queued (the submit thread has not taken it).
        assert!(admit_in(&order, &queued, &taken, || true, Some(Work(1, &order, &dropped)), offer));
        // The mailbox closes: job 2 is refused.
        assert!(!admit_in(&order, &queued, &taken, || false, Some(Work(2, &order, &dropped)), offer));
        assert_eq!(*offered.borrow(), [(1, 1, true)], "only the admitted list, outside the order lock");
        assert_eq!(*dropped.borrow(), [(1, true), (2, true)], "the refused job dropped outside the order lock");
        assert_eq!((queued.load(Ordering::Relaxed), taken.load(Ordering::Relaxed)), (2, 1));
        // A refused list without slots offers nothing either.
        assert!(!admit_in(&order, &queued, &taken, || false, None::<Work>, offer));
        assert_eq!(offered.borrow().len(), 1);
        assert_eq!(taken.load(Ordering::Relaxed), 2);
    }

    /// Without `REFRESH_YIELD` the helper drains the alias rebinds as
    /// before; with it never (`helper_drains_aliases` is `!refresh_yield`).
    #[test]
    fn the_helper_drains_aliases_only_without_yield() {
        assert!(!refresh_yield(), "the test process sets no switch");
        assert!(helper_drains_aliases());
    }

    /// `REFRESH_YIELD` off: the hold is sized before the yield, as before
    /// the switch. A submit thread waiting then makes it [`SMALL_BATCH`]
    /// even though it is gone by the time the lock is held; with the
    /// switch the size is read only then.
    #[test]
    fn without_yield_a_hold_is_sized_before_the_yield() {
        let slots: Vec<u32> = (0..100).collect();
        let waiting = std::cell::Cell::new(true);
        // REFRESH_FAST with the priority: a waiting submit thread means SMALL_BATCH.
        let size = || batch_size_for(0, waiting.get(), true);
        let mut off = Holds::with(&slots, true, false);
        off.before_yield_sized(size);
        waiting.set(false); // the wait clears during the yield
        assert!(!off.done());
        assert_eq!(off.take_sized(|| unreachable!("sized before the yield")), &slots[..SMALL_BATCH]);
        off.before_yield_sized(size);
        assert_eq!(off.take_sized(size).len(), BATCH, "the next hold: no wait seen");

        waiting.set(true);
        let mut on = Holds::with(&slots, true, true);
        on.before_yield_sized(|| unreachable!("sized under the lock"));
        waiting.set(false);
        assert_eq!(on.take_sized(size).len(), BATCH, "sized once the lock is held");
        // Every slot once, in order, either way.
        let mut all = Vec::new();
        let mut holds = Holds::with(&slots, true, false);
        while !holds.done() { holds.before_yield_sized(|| 7); all.extend_from_slice(holds.take_sized(|| 3)); }
        assert_eq!(all, slots);
    }

    /// `REFRESH_YIELD` lever line: only holds taken with the lock count, with
    /// the slots they took as clipped to what was left, not the size asked.
    #[test]
    fn yield_tally_counts_taken_holds_with_their_clipped_slots() {
        let slots: Vec<u32> = (0..BATCH as u32 + 1).collect();
        let mut holds = Holds::with(&slots, false, true);
        holds.skip(false);
        assert_eq!(holds.tally, YieldTally::default(), "a lock given up takes no hold");
        assert!(!holds.done());
        assert_eq!(holds.take(false).len(), 1, "the tail left after the skipped batch");
        assert!(holds.done());
        assert_eq!(holds.tally, YieldTally { holds: 1, quantum_holds: 0, slots: 1 }, "one hold of the one slot left");
        // Without the switch nothing is tallied.
        let mut off = Holds::with(&slots, false, false);
        while !off.done() { off.take(false); }
        assert_eq!(off.tally, YieldTally::default());
    }

    /// `REFRESH_YIELD`: a submit wait seen only while yielding (gone by the
    /// lock) still counts for the pace, so the next hold stays a
    /// [`YIELD_QUANTUM`]; without the switch only the lock's view counts.
    #[test]
    fn a_wait_seen_only_while_yielding_keeps_the_next_hold_small() {
        assert!(contended_in(true, true, false));
        assert!(!contended_in(false, true, false), "off: as before");
        assert!(contended_in(false, false, true));
        let left = pace(0, contended_in(true, true, false));
        assert_eq!(left, SMALL_FOR);
        assert_eq!(yield_batch_size(1, left > 0), YIELD_QUANTUM);
        assert_eq!(yield_batch_size(1, pace(0, contended_in(true, false, false)) > 0), YIELD_MAX_SLOTS);
        assert!(!contended(true, false), "the test process sets no switch");
    }

    #[test]
    fn bump_tags_name_their_source() {
        for source in BumpSource::ALL {
            assert_eq!(BumpSource::from_tag(source as u8), Some(source));
        }
        assert_eq!(BumpSource::from_tag(9), None);
    }

    fn cut(slots: &[u32], on: bool, waits_after: usize) -> (Vec<u32>, usize) {
        let served = std::cell::Cell::new(0);
        let asked = std::cell::Cell::new(0);
        let got: Vec<u32> = DemandCut::new(slots, &served, on, || {
            asked.set(asked.get() + 1);
            served.get() >= waits_after
        }).collect();
        assert_eq!(served.get(), got.len());
        (got, asked.get())
    }

    #[test]
    fn a_demand_cut_ends_the_hold_before_the_next_slot_once_submit_waits() {
        let slots: Vec<u32> = (0..10).collect();
        // Nobody waits: every slot, asked before each one after the first.
        assert_eq!(cut(&slots, true, usize::MAX), (slots.clone(), 9));
        // Waits after 3: three served, none after.
        assert_eq!(cut(&slots, true, 3).0, [0, 1, 2]);
        // Already waiting: the first slot is still served (progress).
        assert_eq!(cut(&slots, true, 0).0, [0]);
        // Off: as before, never asked.
        assert_eq!(cut(&slots, false, 0), (slots.clone(), 0));
        // The last slot served: not asked again, nothing to cut.
        assert_eq!(cut(&slots[..1], true, 0), (vec![0], 0));
    }

    #[test]
    fn unserved_slots_go_back_and_lead_the_next_hold() {
        let slots: Vec<u32> = (0..20).collect();
        let mut holds = Holds::with(&slots, true, false);
        let mut seen = Vec::new();
        let mut round = 0;
        while !holds.done() {
            holds.before_yield_sized(|| 8);
            let batch = holds.take(false);
            // The submit thread waits after 3 slots in every other hold.
            let waits_after = if round % 2 == 0 { 3 } else { usize::MAX };
            let served = std::cell::Cell::new(0);
            seen.extend(DemandCut::new(batch, &served, true, || served.get() >= waits_after));
            give_back_unserved(&mut holds, batch.len(), served.get());
            round += 1;
        }
        assert_eq!(seen, slots, "every slot served once, in order");
    }

    /// E7: `VICTORY_METAL_AHEAD_WAIT` parsing and default.
    #[test]
    fn ahead_wait_parses_from_the_switch_and_defaults_to_yield() {
        for value in [None, Some(""), Some("yield"), Some(" yield ")] {
            assert_eq!(AheadWait::parse(value), Some(AheadWait::Yield), "{value:?}");
        }
        assert_eq!(AheadWait::parse(Some("park")), Some(AheadWait::Park));
        assert_eq!(AheadWait::parse(Some(" park ")), Some(AheadWait::Park));
        assert_eq!(AheadWait::parse(Some("count")), Some(AheadWait::Count));
        assert_eq!(AheadWait::parse(Some(" count ")), Some(AheadWait::Count));
        for bad in ["0", "1", "on", "off", "PARK", "spin"] {
            assert_eq!(AheadWait::parse(Some(bad)), None, "{bad:?}");
        }
        assert!(!AheadWait::Yield.counts());
        assert!(AheadWait::Park.counts() && AheadWait::Count.counts());
        if victory_flags::flag_var_os!("VICTORY_METAL_AHEAD_WAIT").is_none() {
            assert_eq!(ahead_wait(), AheadWait::Yield);
        }
    }

    /// E7: the five wait/backoff counters print only with `park`/`count` and
    /// format `_us` as integer microseconds from accumulated nanoseconds.
    #[test]
    fn wait_counts_print_only_in_park_and_count_modes() {
        let counters = Counters::new();
        counters.counts[Count::AheadParks as usize].store(3, Ordering::Relaxed);
        counters.counts[Count::AheadParkNs as usize].store(450_500, Ordering::Relaxed);
        counters.counts[Count::AheadUnparks as usize].store(2, Ordering::Relaxed);
        counters.counts[Count::AheadBackoffYields as usize].store(11, Ordering::Relaxed);
        counters.counts[Count::AheadBackoffNs as usize].store(82_900, Ordering::Relaxed);

        let off = counters.take_line(format_args!("frame=1 frames=1"), true, false, false);
        assert!(!off.contains("ahead_parks="), "{off}");
        assert_eq!(counters.counts[Count::AheadParks as usize].load(Ordering::Relaxed), 3, "untouched while off");

        let on = counters.take_line(format_args!("frame=2 frames=1"), true, false, true);
        assert!(
            on.ends_with(" ahead_small_batches=0 ahead_parks=3 ahead_park_us=450 ahead_unparks=2 ahead_backoff_yields=11 ahead_backoff_us=82"),
            "{on}"
        );
        for pair in on.split(' ').skip(1) {
            let (_, value) = pair.split_once('=').expect(pair);
            assert!(value.parse::<f64>().is_ok(), "{pair}");
        }
        for count in &Count::ALL[FIRST_WAIT as usize..] {
            assert_eq!(counters.counts[*count as usize].load(Ordering::Relaxed), 0, "{count:?} reset");
        }

        let both = counters.take_line(format_args!("frame=3 frames=1"), true, true, true);
        assert!(both.contains(" ahead_rest_stale_at_submit=0 ahead_parks=0 ahead_park_us=0 ahead_unparks=0 ahead_backoff_yields=0 ahead_backoff_us=0"), "{both}");
    }

    /// E7: helper in `park` mode exits promptly (within one chunk) when
    /// `SUBMIT_WAITING` or `INTENT` clears and wakes it, and even without an
    /// `unpark` (simulated lost wakeup) exits after at most one `PARK_CHUNK`.
    #[test]
    fn park_wait_exits_within_one_chunk_after_flag_clears() {
        for (use_intent, send_unpark) in [(false, true), (true, true), (false, false)] {
            let waiting = std::sync::Arc::new(AtomicU32::new(u32::from(!use_intent)));
            let intent = std::sync::Arc::new(AtomicU32::new(u32::from(use_intent)));
            let parking = std::sync::Arc::new(AtomicBool::new(false));
            // Large limit so a missed wake would clearly stand out even on a loaded host.
            let limit = Duration::from_secs(2);

            let (w, i, p) = (std::sync::Arc::clone(&waiting), std::sync::Arc::clone(&intent), std::sync::Arc::clone(&parking));
            let helper = std::thread::spawn(move || {
                let stats = yield_to_submit_park_in(&w, &i, &p, || false, Instant::now(), limit);
                (stats, Instant::now())
            });

            // Wait until the helper finishes its 16 yield_now spins and publishes parking.
            let spin_wait = Instant::now();
            while !parking.load(Ordering::SeqCst) {
                assert!(spin_wait.elapsed() < Duration::from_secs(1), "helper never entered park phase");
                std::thread::sleep(Duration::from_micros(50));
            }

            let cleared_at = Instant::now();
            let flag = if use_intent { &intent } else { &waiting };
            if flag.fetch_sub(1, Ordering::SeqCst) == 1 && send_unpark && parking.load(Ordering::SeqCst) {
                helper.thread().unpark();
            }

            let (stats, exited_at) = helper.join().unwrap();
            let wake_delay = exited_at.saturating_duration_since(cleared_at);
            assert_eq!(stats.saw, !use_intent, "intent alone must not count as saw_submit");
            assert_eq!(stats.yields, PARK_SPIN_LIMIT);
            assert!(stats.parks >= 1, "expected at least one park call: {stats:?}");
            // Must exit far before the 2 s limit (proving unpark or 1-chunk bound worked).
            assert!(
                wake_delay < Duration::from_millis(50),
                "use_intent={use_intent} send_unpark={send_unpark}: wake_delay={wake_delay:?} stats={stats:?}"
            );
            assert!(!parking.load(Ordering::SeqCst), "parking flag must be cleared on exit");
        }
    }

    /// E7: with the flag held, `park` mode spins at most `PARK_SPIN_LIMIT`
    /// times, parks in bounded chunks, and exits once `YIELD_LIMIT` elapses.
    #[test]
    fn park_wait_with_flag_held_stops_at_yield_limit() {
        let waiting = AtomicU32::new(1);
        let intent = AtomicU32::new(0);
        let parking = AtomicBool::new(false);

        let started = Instant::now();
        let stats = yield_to_submit_park_in(&waiting, &intent, &parking, || false, started, YIELD_LIMIT);
        let elapsed = started.elapsed();

        assert!(stats.saw);
        assert!(stats.yields <= PARK_SPIN_LIMIT, "at most 16 yield_now spins, got {}", stats.yields);
        assert!(elapsed >= YIELD_LIMIT, "exited early: {elapsed:?}");
        // On a shared host, OS timer slack can add a few milliseconds; never hang.
        assert!(elapsed < YIELD_LIMIT + Duration::from_millis(50), "waited too long: {elapsed:?}");
        assert!(!parking.load(Ordering::SeqCst));
    }

    /// E7: `cancelled` (`fast && taken(job)`) stops `park` mode immediately.
    #[test]
    fn park_wait_exits_when_cancelled() {
        let waiting = AtomicU32::new(1);
        let intent = AtomicU32::new(0);
        let parking = AtomicBool::new(false);
        let stats = yield_to_submit_park_in(&waiting, &intent, &parking, || true, Instant::now(), YIELD_LIMIT);
        assert_eq!(stats, ParkWaitStats { saw: true, yields: 0, parks: 0, park_ns: 0 });
    }

    /// E7: `back_off_for` never parks; only `park`/`count` count its yields.
    #[test]
    fn back_off_for_yields_and_counts_only_with_the_counters() {
        let take_wait = || {
            (
                COUNTERS.counts[Count::AheadParks as usize].swap(0, Ordering::Relaxed),
                COUNTERS.counts[Count::AheadParkNs as usize].swap(0, Ordering::Relaxed),
                COUNTERS.counts[Count::AheadBackoffYields as usize].swap(0, Ordering::Relaxed),
                COUNTERS.counts[Count::AheadBackoffNs as usize].swap(0, Ordering::Relaxed),
            )
        };
        let _ = take_wait();

        back_off_for(AheadWait::Yield, Duration::from_micros(20));
        assert_eq!(take_wait(), (0, 0, 0, 0), "yield mode touches no E7 counters");

        for wait in [AheadWait::Count, AheadWait::Park] {
            back_off_for(wait, BACKOFF_MAX);
            let (parks, park_ns, yields, backoff_ns) = take_wait();
            assert_eq!((parks, park_ns), (0, 0), "{wait:?}: back_off never parks");
            assert!(yields > 0 && backoff_ns >= BACKOFF_MAX.as_nanos() as u64, "{wait:?}: yields={yields} backoff_ns={backoff_ns}");
        }
    }

    /// W12-159 / E7 micro-benchmark (`--ignored`, release): the helper serves
    /// jobs of 64 slots in holds of 32 (`BATCH`), each slot ~18 µs (a 581 µs
    /// hold, the M3 Max `ahead_heaps_hold_max_us`), taking the lock only by
    /// try_lock while the submit thread does not wait; the submit thread
    /// raises its flag, blocks on the lock and holds it 50 µs, every 300 µs.
    /// Compares demand_yield off/on and E7 yield vs park wait.
    #[test]
    #[ignore]
    fn bench_demand_yield_submit_wait() {
        fn spin(d: Duration) { let t = Instant::now(); while t.elapsed() < d { std::hint::spin_loop(); } }
        fn one(on: bool, park: bool) -> (usize, u64, u64, u64, u64) {
            let lock = Mutex::new(());
            let waiting = AtomicU32::new(0);
            let intent = AtomicU32::new(0);
            let parking = AtomicBool::new(false);
            let helper_thread: OnceLock<std::thread::Thread> = OnceLock::new();
            let stop = AtomicBool::new(false);
            let slots: Vec<u32> = (0..64).collect();
            let mut waits = Vec::new();
            let mut lock_ops = 0u64;
            std::thread::scope(|scope| {
                let helper = scope.spawn(|| {
                    let _ = helper_thread.set(std::thread::current());
                    let mut ops = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        let mut holds = Holds::with(&slots, true, false);
                        while !holds.done() && !stop.load(Ordering::Relaxed) {
                            holds.before_yield_sized(|| BATCH);
                            let guard = loop {
                                if park && waiting.load(Ordering::Acquire) != 0 {
                                    let _ = yield_to_submit_park_in(&waiting, &intent, &parking, || stop.load(Ordering::Relaxed), Instant::now(), YIELD_LIMIT);
                                }
                                if waiting.load(Ordering::Acquire) == 0 && let Ok(g) = lock.try_lock() { break g; }
                                if stop.load(Ordering::Relaxed) { return ops; }
                                std::thread::yield_now();
                            };
                            ops += 1;
                            let batch = holds.take(false);
                            let served = std::cell::Cell::new(0);
                            for _ in DemandCut::new(batch, &served, on, || waiting.load(Ordering::Relaxed) != 0) {
                                spin(Duration::from_micros(18));
                            }
                            if on { holds.give_back(batch.len() - served.get()); }
                            drop(guard);
                        }
                    }
                    ops
                });
                let end = Instant::now() + Duration::from_secs(2);
                while Instant::now() < end {
                    spin(Duration::from_micros(300));
                    waiting.fetch_add(1, Ordering::AcqRel);
                    let t = Instant::now();
                    let guard = lock.lock().unwrap();
                    waits.push(t.elapsed().as_micros() as u64);
                    if waiting.fetch_sub(1, Ordering::SeqCst) == 1 && park && parking.load(Ordering::SeqCst)
                        && let Some(th) = helper_thread.get()
                    {
                        th.unpark();
                    }
                    spin(Duration::from_micros(50));
                    drop(guard);
                }
                stop.store(true, Ordering::Relaxed);
                if let Some(th) = helper_thread.get() { th.unpark(); }
                lock_ops = helper.join().unwrap();
            });
            waits.sort_unstable();
            let n = waits.len();
            println!("  helper holds: {lock_ops}");
            (n, waits.iter().sum::<u64>() / n as u64, waits[n / 2], waits[n * 99 / 100], *waits.last().unwrap())
        }
        for (on, park) in [(true, false), (true, true), (true, false), (true, true)] {
            let mode = if park { "park" } else { "yield" };
            let (n, mean, p50, p99, max) = one(on, park);
            println!("E7 bench demand_yield={on} wait={mode}: submit waits {n}, mean {mean} us, p50 {p50} us, p99 {p99} us, max {max} us");
        }
    }
}

#[cfg(all(test, loom))]
#[path = "metal_refresh_ahead_loom.rs"]
mod loom_tests;
