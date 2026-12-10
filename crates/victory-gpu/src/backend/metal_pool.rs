//! xmem's physical page pool on Metal memory (`victory_metal::pool`): the device, the pool's residency set, and the
//! life of each section's heap.
//!
//! Order. xmem allocates the pool before the title's first GPU use, so the
//! first section can come before the Metal device exists. [`decide`] brings
//! the backend up then (the same `backend()` the first GPU use would call),
//! once, from the thread allocating the section and before xmem takes its
//! page records. Whether the pool is on Metal is settled there for the whole
//! run; each section's memory is then settled whole before any of its pages
//! is published (`victory_metal::pool::back_section`), so a section is never
//! part heap, part anonymous memory.
//!
//! Lifetime. A section's heap lives in its [`PoolMemory`], owned by the
//! section's alias (xmem's `View`). xmem drops that only when the section
//! dies: its last page, view and DirectStorage window gone (each holds the
//! section). The drop goes through `title_memory_alias_release`: wrappers
//! over the alias are retired, and the alias, then the heap, are released
//! only after the last submission made before then has completed
//! (`metal.rs`, the title retirement worker). The alias's drop takes the
//! section out of the registry ([`PoolMemory::unregister`]) before it frees
//! the address. The heap then leaves the residency set and is released at
//! once if nothing else holds its buffer ([`release`]); otherwise (clones in
//! the recorders' window caches or in recorded commands) it lingers until
//! the last clone is gone and the GPU work submitted by then has completed
//! (`metal.rs` `seal_title_releases`, [`take_unreferenced`]), so a binding
//! such a clone still makes reads live memory, and `HEAP_BYTES` and the
//! census drop with the actual release.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use victory_metal::pool::{self, Backing, Fallback, Mode, PoolHeap};
use victory_metal::{ResidencySet, host_remap};

/// The pool's own residency set, on the backend's queue: each heap and its
/// buffer are added and committed once, when made, and removed when released.
struct Pool {
    residency: ResidencySet,
}

static POOL: OnceLock<Result<Pool, Fallback>> = OnceLock::new();

/// Brought up at most once: the backend (made here if it was not yet) and
/// the pool's residency set.
fn pool_state() -> Result<&'static Pool, Fallback> {
    POOL.get_or_init(|| {
        let backend = super::metal::backend().ok_or(Fallback::NoBackend)?;
        if !pool::available() {
            return Err(Fallback::NoBridgeCall);
        }
        let residency = ResidencySet::new(&backend.device).map_err(|error| {
            tracing::warn!(%error, "xmem: no residency set for the Metal page pool");
            Fallback::NoResidencySet
        })?;
        crate::backend::metal_async_queue::add_residency_set(&backend.queue, &residency);
        Ok(Pool { residency })
    })
    .as_ref()
    .map_err(|&why| why)
}

/// Whether the pool's sections are Metal heaps: `anon_pool` granted and a
/// Metal backend with `VM_PoolHeapNew`. Call once (xmem keeps the answer).
/// A refusal leaves the pool as `anon_pool` makes it (anonymous
/// by default on this line).
/// Settles U2 too ([`pool::alias_on`]).
pub fn decide(anon_pool: impl FnOnce() -> bool) -> bool {
    let mode = pool::decide(anon_pool, || pool_state().map(|_| ()));
    match mode {
        Mode::Off => {}
        Mode::Refused(why) => {
            let fallbacks = pool::count_fallback(why);
            tracing::warn!(reason = why.name(), fallbacks,
                "xmem: Metal page pool refused (the pool needs the anonymous pool and host remap, and a Metal backend); the pool is as before");
        }
        Mode::Metal => {
            tracing::info!("xmem: physical page pool sections are Shared Metal placement heaps");
        }
    }
    let alias_on = pool::alias_on(mode);
    pool::set_alias_active(alias_on);
    if alias_on {
        tracing::info!("Metal: alias ranges in pool sections bind the section's heap buffer");
    } else {
        tracing::warn!("Metal: pool alias ranges need the Metal page pool, which was refused; alias ranges are wrapped as before");
    }
    // U3 needs U2 active.
    super::metal_pure_slots::decide(alias_on);
    mode == Mode::Metal
}

/// Empties the pool's residency set at shutdown, once the GPU is idle, as
/// the chunks' sets are (`metal_shutdown`); nothing if the pool never came up.
pub(crate) fn clear_for_shutdown() {
    if let Some(Ok(state)) = POOL.get() {
        state.residency.clear_all_for_shutdown();
    }
}

/// A section's heap, shown at its alias. Dropped after the alias is
/// released (xmem's `View` drops it last), on the title retirement worker.
pub struct PoolMemory {
    alias: u64,
    heap: PoolHeap,
}

impl PoolMemory {
    /// Takes the section out of the registry: call before its alias is
    /// freed, while no other section can be made at that address.
    pub fn unregister(&self) {
        pool::unregister(self.alias, self.heap.buffer());
        victory_core::host_pages::disown(self.alias as usize);
    }

    /// Whether a clone of the heap's buffer is held elsewhere: in a
    /// recorder's window cache, a recorded command, a descriptor root.
    fn referenced(&self) -> bool {
        self.heap.buffer().has_other_references()
    }
}

impl Drop for PoolMemory {
    fn drop(&mut self) {
        if let Ok(state) = pool_state() {
            // Commits the removal before the heap is released below.
            state.residency.remove(&self.heap.residency_allocations());
        }
        pool::note_released(self.heap.len);
        let totals = pool::totals();
        tracing::info!(alias = format_args!("{:#x}", self.alias), bytes = self.heap.len,
            made = totals.made, live_sections = totals.live_sections, released = totals.released,
            lingering = totals.lingering, lingered = totals.lingered, "xmem: Metal pool section released");
    }
}

/// Sections whose alias is gone and whose heap waits for the last clone of its buffer.
static LINGERING: Mutex<pool::Lingering<PoolMemory>> = Mutex::new(pool::Lingering::new());

/// Releases a section's heap once its alias is freed (xmem's `View`, after
/// `VirtualFree`, on the title retirement worker once the GPU passed the
/// alias's release): now if nothing else holds its buffer, as before;
/// else it lingers until [`take_unreferenced`] finds it free.
pub fn release(memory: PoolMemory) {
    let now = pool::linger_or_release(&mut LINGERING.lock().unwrap_or_else(|e| e.into_inner()), memory, PoolMemory::referenced);
    match now {
        Some(memory) => drop(memory),
        None => {
            let totals = pool::totals();
            tracing::info!(made = totals.made, live_sections = totals.live_sections, lingering = totals.lingering,
                lingered = totals.lingered, "xmem: Metal pool section outlives its alias: a clone of its buffer is still held");
        }
    }
}

/// The lingering sections whose buffer nothing else holds any more, taken
/// out: the caller releases each once the GPU completed what was submitted
/// before now (`seal_title_releases`).
pub(crate) fn take_unreferenced() -> Vec<PoolMemory> {
    pool::take_unreferenced(&mut LINGERING.lock().unwrap_or_else(|e| e.into_inner()), PoolMemory::referenced)
}

/// The memory of a pool section of `len` bytes, once [`decide`] said yes:
/// the alias `reserve` makes (committed anonymous memory at `at(alias)`),
/// shown whole from a new heap, or left anonymous if the heap cannot be
/// made or shown (counted, logged). `release` gives an alias back. `None`
/// only if no alias could be made.
pub fn section<V>(
    len: usize,
    reserve: impl FnMut() -> Option<V>,
    release: impl FnOnce(V),
    at: impl Fn(&V) -> usize,
) -> Option<(V, Option<PoolMemory>)> {
    let len = len as u64;
    let mut remap_us = 0;
    let (alias, backing) = pool::back_section(
        Mode::Metal,
        len,
        reserve,
        release,
        |len| {
            pool_state()?;
            let backend = super::metal::backend().ok_or(Fallback::NoBackend)?;
            backend.device.new_pool_heap(len)
        },
        |alias, heap| {
            let start = Instant::now();
            let range = host_remap::Range { dst: at(alias) as u64, src: heap.contents, len };
            // Ours to remap until `PoolMemory::unregister`, before the alias is freed.
            victory_core::host_pages::own(at(alias), len as usize);
            // SAFETY: the alias is a new committed allocation of xmem's that
            // nothing uses yet; the heap's contents are mapped for `len`
            // bytes while `heap` lives, which the caller keeps.
            let shown = unsafe { host_remap::remap(&[range]) };
            remap_us = start.elapsed().as_micros() as u64;
            if let Err(failed) = shown {
                victory_core::host_pages::disown(at(alias));
                tracing::warn!(alias = format_args!("{:#x}", range.dst), contents = format_args!("{:#x}", range.src), len, ?failed,
                    "xmem: Metal pool heap could not be shown at its alias");
            }
            shown.is_ok()
        },
    )?;
    let heap = match backing {
        Backing::Heap(heap) => heap,
        Backing::Anonymous(why) => {
            let why = why.expect("a section refused a heap says why");
            let fallbacks = pool::count_fallback(why);
            tracing::warn!(reason = why.name(), fallbacks, len, alias = format_args!("{:#x}", at(&alias)),
                "xmem: Metal pool section is anonymous memory instead");
            return Some((alias, None));
        }
    };
    let start = at(&alias) as u64;
    let state = pool_state().expect("a heap was made, so the pool is up");
    let commit = Instant::now();
    #[cfg(windows)]
    let _cause = victory_metal::add_cause(victory_metal::AddCause::Pool);
    state.residency.add_removable(&heap.residency_allocations());
    state.residency.flush();
    let commit_us = commit.elapsed().as_micros() as u64;
    let registered = pool::register(start, len, heap.buffer());
    debug_assert!(registered, "pool sections never overlap");
    pool::note_made(len, heap.create_us, commit_us);
    let totals = pool::totals();
    tracing::info!(
        section = totals.made, bytes = len, heap_size = heap.heap_size, max_buffer_length = heap.max_buffer_length,
        create_us = heap.create_us, backing_us = heap.backing_us, remap_us, commit_us,
        contents = format_args!("{:#x}", heap.contents), gpu = format_args!("{:#x}", heap.gpu_address),
        alias = format_args!("{start:#x}"), live_sections = totals.live_sections, live_bytes = totals.live_bytes,
        "xmem: Metal pool section"
    );
    Some((alias, Some(PoolMemory { alias: start, heap })))
}

/// For xmem's view census: sections on heaps (live, their bytes, made in
/// all, creation and commit microseconds in all) and fallbacks by reason.
pub fn census() -> (pool::Totals, String) {
    (pool::totals(), pool::fallback_summary(&pool::fallbacks()))
}

/// The guest memory line of each present while the pool or U2 is on
/// ("Metal guest memory allocation totals"; nothing with both switches
/// unset): per frame U2's alias answers and fallbacks, typed views Metal
/// made (by format class: `typed_view_uint`, `_sint`, `_float`, `_other`)
/// and refused, the pool's sections, and U3's pure slots
/// (`metal_pure_slots`: written or computed, changed, microseconds,
/// fallbacks by reason, shadow mismatches), then W1's slots written ahead
/// (written, changed, met valid, rewritten at submission, unused,
/// microseconds on the title's threads, fallbacks by reason). The older line printed it under
/// `VICTORY_GUEST_MEMORY_CENSUS=1`, which this line does not have; its
/// wrapped bytes by mode are the present line's `wrapped_mib` here.
pub(crate) fn log_present(frame: u64) {
    let sections = pool::totals();
    if sections.made == 0 && !pool::alias_active() {
        return;
    }
    let Some(backend) = super::metal::BACKEND.get().and_then(Option::as_ref) else {
        return;
    };
    let (wrapped, pool_alias) = {
        let chunks = backend.chunks();
        (chunks.stats.span_bytes, chunks.stats.pool_alias)
    };
    let pool_alias = pool::with_fast_hits(pool_alias);
    static LAST_POOL_ALIAS: Mutex<pool::AliasCounts> = Mutex::new(pool::AliasCounts::ZERO);
    let frame_alias = pool_alias.since(std::mem::replace(&mut *LAST_POOL_ALIAS.lock().unwrap_or_else(|e| e.into_inner()), pool_alias));
    let typed = super::metal_retire::TYPED_REFUSALS.counts();
    static LAST_TYPED: Mutex<[u64; 2]> = Mutex::new([0; 2]);
    let last = std::mem::replace(&mut *LAST_TYPED.lock().unwrap_or_else(|e| e.into_inner()), typed);
    let made = super::metal_retire::TYPED_MADE.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
    static LAST_MADE: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let last_made = std::mem::replace(&mut *LAST_MADE.lock().unwrap_or_else(|e| e.into_inner()), made);
    let frame_made: [u64; 4] = std::array::from_fn(|k| made[k].saturating_sub(last_made[k]));
    let pure = super::metal_pure_slots::COUNTS.totals();
    static LAST_PURE: Mutex<super::metal_pure_slots::Totals> = Mutex::new(super::metal_pure_slots::Totals::ZERO);
    let frame_pure = pure.since(std::mem::replace(&mut *LAST_PURE.lock().unwrap_or_else(|e| e.into_inner()), pure));
    let ahead = super::metal_pure_slots::AHEAD_COUNTS.totals();
    static LAST_AHEAD: Mutex<super::metal_pure_slots::AheadTotals> = Mutex::new(super::metal_pure_slots::AheadTotals::ZERO);
    let frame_ahead = ahead.since(std::mem::replace(&mut *LAST_AHEAD.lock().unwrap_or_else(|e| e.into_inner()), ahead));
    tracing::info!(frame, wrapped_mib = wrapped >> 20,
        alias_pool_hits = frame_alias.all_hits(), alias_pool_fast_hits = frame_alias.fast_hits,
        alias_pool_fallbacks = %frame_alias.fallback_summary(),
        typed_view_refused = typed[0].saturating_sub(last[0]), typed_view_refused_pool = typed[1].saturating_sub(last[1]),
        typed_view_uint = frame_made[0], typed_view_sint = frame_made[1],
        typed_view_float = frame_made[2], typed_view_other = frame_made[3],
        metal_pool_mib = pool::live_heap_bytes() >> 20,
        metal_pool_made = sections.made, metal_pool_live_sections = sections.live_sections,
        metal_pool_released = sections.released, metal_pool_lingering = sections.lingering,
        pure_slots = frame_pure.slots, pure_written = frame_pure.written, pure_hits = frame_pure.hits,
        pure_saved = frame_pure.saved, pure_us = frame_pure.ns / 1000,
        pure_fallbacks = %frame_pure.fallback_summary(),
        pure_mismatch = frame_pure.mismatch, pure_mismatch_moved = frame_pure.mismatch_moved,
        ahead_written = frame_ahead.written, ahead_changed = frame_ahead.changed, ahead_valid = frame_ahead.valid,
        ahead_rewritten = frame_ahead.rewritten, ahead_unused = frame_ahead.unused, ahead_us = frame_ahead.ns / 1000,
        ahead_fallbacks = %frame_ahead.fallback_summary(),
        "Metal guest memory allocation totals");
    if super::metal_direct_census::on() {
        super::metal_direct_census::log_present(frame);
    }
    if super::metal_pure_typed::setting() != super::metal_pure_typed::Typed::Off {
        super::metal_pure_typed::log_present(frame);
    }
    if super::metal_pure_texture::setting() != super::metal_pure_texture::Texture::Off {
        super::metal_pure_texture::log_present(frame);
    }
    if super::metal_direct_pin::setting() != super::metal_direct_pin::Pin::Off {
        super::metal_direct_pin::log_present(frame);
    }
    if super::metal_decommit::setting() != super::metal_decommit::Decommit::Off {
        super::metal_decommit::log_present(frame);
    }
    let lean = super::metal_pure_slots::lean();
    if lean != super::metal_pure_slots::Lean::Off {
        let mode = if lean == super::metal_pure_slots::Lean::On { "on" } else { "shadow" };
        tracing::info!("MetalPureLean frame={frame} mode={mode} {}{}", super::metal_pure_slots::take_lean().fields(),
            super::metal_pure_slots::take_batch_fields());
    }
    if super::metal_pure_write_fast::mode() != super::metal_pure_write_fast::Mode::Off {
        tracing::info!("MetalPureWriteFast frame={frame} {}", super::metal_pure_write_fast::take_fields());
    }
    // Under VICTORY_AB a side-A present still prints what side B's lists left.
    // VICTORY_METAL_CBV_WRITE_THROUGH: the boundary takes its answers as
    // RECORD_PREP2's (counted on that line), its title threads count on its own.
    let cbv_write_through = super::metal_cbv_wt::enabled();
    if super::metal_record_prep2::mode() != super::metal_record_prep2::Mode::Off
        || crate::ab::value(crate::ab::Lever::RecordPrep2).is_some()
        || cbv_write_through
    {
        super::metal_record_prep2::log_present(frame);
    }
    if cbv_write_through {
        super::metal_cbv_wt::log_present(frame);
        super::metal_hs_pending_fast::log_present(frame);
    }
    if super::metal_pool_write_resolve::mode() != super::metal_pool_write_resolve::Mode::Off {
        super::metal_pool_write_resolve::log_present(frame);
    }
    super::metal_hs_pending_v2::log_present(frame);
    super::metal_pending_offlock_v2::log_present(frame);
}
