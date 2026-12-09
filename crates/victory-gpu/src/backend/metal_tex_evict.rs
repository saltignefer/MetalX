//! Idle title texture eviction under memory pressure, with hysteresis
//! (the Metal take on VIctory-NVIDIA's `VICTORY_SLOT_EVICT` memory stack).
//!
//! A title-filled texture can always be made again from guest memory, the
//! source of truth: under pressure, the Metal copies of such textures that
//! nothing used for a while are let go of, and made again (and uploaded
//! again) on their next use. This module holds the policy, which is plain
//! data and tested here; `metal/tex_evict.rs` applies it to the backend.
//!
//! - Always on. Nothing is ever
//!   evicted without pressure: a sweep starts once the non-wrapped bytes
//!   reach `VICTORY_METAL_TEX_EVICT_HIGH_PCT` (85) of the VRAM budget
//!   (`VICTORY_METAL_VRAM_BUDGET_MIB`), or the total reaches that share of
//!   the total ceiling. It then goes on, at most
//!   `VICTORY_METAL_TEX_EVICT_SWEEP_MIB` (256) a sweep, until both are
//!   under `VICTORY_METAL_TEX_EVICT_LOW_PCT` (75), and stops: memory does
//!   not sit on one line, freeing and making copies again every frame.
//! - Victims: title-filled textures only (no render target, depth or
//!   unordered access, no writeback, not refreshed from the CPU, never the
//!   destination of a GPU resolve or copy) that only the texture cache
//!   holds (`Arc::strong_count == 1`: no recorded list, upload or view
//!   holds them), oldest use first.
//! - Idle: a texture whose slots shaders read through cached heap entries
//!   never asks for itself again, so its last lookup says nothing. A
//!   candidate idle for `VICTORY_METAL_TEX_EVICT_IDLE_MS` (3000) is first
//!   *probed*: its heap slots and cached descriptor entries are made stale
//!   (the entries stay valid), so any use re-resolves it and stamps it. It
//!   is evicted only if the probe is `idle_ms` old, nothing stamped it
//!   since, and the GPU completed every submission made before the probe.
//! - Thrash: a texture made again within [`FAST_BACK_MS`] of its eviction
//!   was a bad victim; it is not evicted again for [`PROTECT_MS`].
//! - Warm-up: nothing is swept until the 3D scene has presented
//!   `VICTORY_METAL_TEX_EVICT_WARMUP_3D` (30; `0`: no warm-up) frames. The
//!   scene's textures are made at load, before it draws them: idle by the
//!   clock, they are what its first frames need (run 2d0fabe1 evicted 2 493
//!   of them, 210 MiB, inside its first 3D frame, and made 1 486 again in
//!   the next, which drew a facade without its textures).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::fx::Map;

/// D3D12 resource flags that make a texture GPU-written.
pub(crate) const RENDER_TARGET: u32 = 1;
pub(crate) const DEPTH_STENCIL: u32 = 2;
pub(crate) const UNORDERED_ACCESS: u32 = 4;

/// A texture made again within this time of its eviction was a bad
/// victim; it is protected for [`PROTECT_MS`].
pub(crate) const FAST_BACK_MS: u64 = 2_000;
pub(crate) const PROTECT_MS: u64 = 60_000;
/// At most one sweep (memory check, candidate walk, heap slot scan) in
/// this time.
pub(crate) const SWEEP_INTERVAL_MS: u64 = 500;
/// Probes kept in flight, as a multiple of what one sweep needs: some
/// probed textures turn out to be in use.
const PROBE_FACTOR: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub(crate) high_pct: u64,
    pub(crate) low_pct: u64,
    pub(crate) sweep_bytes: u64,
    pub(crate) idle_ms: u64,
    /// 3D frames presented before any sweep ([`warming_up`]).
    pub(crate) warmup_3d: u64,
}

impl Settings {
    pub(crate) const DEFAULT: Self = Self { high_pct: 85, low_pct: 75, sweep_bytes: 256 << 20, idle_ms: 3_000, warmup_3d: 30 };

    /// The settings `var` gives.
    pub(crate) fn parse(var: impl Fn(&str) -> Option<String>) -> Self {
        let num = |k: &str| var(k).and_then(|v| v.trim().parse::<u64>().ok());
        let high_pct = num("VICTORY_METAL_TEX_EVICT_HIGH_PCT").unwrap_or(Self::DEFAULT.high_pct).clamp(50, 97);
        let low_pct = num("VICTORY_METAL_TEX_EVICT_LOW_PCT")
            .unwrap_or(Self::DEFAULT.low_pct.min(high_pct - 1))
            .clamp(40, high_pct - 1);
        let sweep_mib = num("VICTORY_METAL_TEX_EVICT_SWEEP_MIB").unwrap_or(Self::DEFAULT.sweep_bytes >> 20).clamp(16, 2048);
        let idle_ms = num("VICTORY_METAL_TEX_EVICT_IDLE_MS").unwrap_or(Self::DEFAULT.idle_ms).clamp(500, 600_000);
        let warmup_3d = num("VICTORY_METAL_TEX_EVICT_WARMUP_3D").unwrap_or(Self::DEFAULT.warmup_3d).min(100_000);
        Self { high_pct, low_pct, sweep_bytes: sweep_mib << 20, idle_ms, warmup_3d }
    }

    pub(crate) fn from_env() -> Self {
        static S: OnceLock<Settings> = OnceLock::new();
        *S.get_or_init(|| {
            let s = Self::parse(|k| std::env::var(k).ok());
            tracing::info!(high_pct = s.high_pct, low_pct = s.low_pct, sweep_mib = s.sweep_bytes >> 20,
                idle_ms = s.idle_ms, warmup_3d = s.warmup_3d, "Metal: idle texture eviction under memory pressure on");
            s
        })
    }
}

/// Whether sweeps wait with `frames_3d` 3D frames presented so far: until
/// [`Settings::warmup_3d`] of them, the scene is still making and first
/// drawing its textures (before the first one, it has drawn none).
pub(crate) fn warming_up(frames_3d: u64, s: &Settings) -> bool {
    frames_3d < s.warmup_3d
}

/// Milliseconds since the first call, from 1 (0: never).
pub(crate) fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// When a texture was last looked up (texture cache hits and makes).
#[derive(Debug)]
pub(crate) struct Usage(AtomicU64);

impl Usage {
    pub(crate) fn new() -> Self {
        Self(AtomicU64::new(now_ms()))
    }

    pub(crate) fn touch(&self) {
        let now = now_ms();
        if self.0.load(Ordering::Relaxed) < now {
            self.0.store(now, Ordering::Relaxed);
        }
    }

    pub(crate) fn last_ms(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// One of the measures pressure is read from: `used` bytes of `budget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Measure {
    pub(crate) budget: u64,
    pub(crate) used: u64,
}

fn share(budget: u64, pct: u64) -> u64 {
    (u128::from(budget) * u128::from(pct) / 100) as u64
}

/// The hysteresis: whether eviction is on after this check (`evicting`:
/// it was on before) and how many bytes to let go of now. It starts once
/// any measure reaches `high_pct` of its budget, then lets go of the
/// largest excess over `low_pct`, at most `sweep_bytes` a sweep, until
/// every measure is at or under `low_pct`.
pub(crate) fn plan(evicting: bool, measures: &[Measure], s: &Settings) -> (bool, u64) {
    let live = measures.iter().filter(|m| m.budget != 0);
    if !evicting && !live.clone().any(|m| m.used >= share(m.budget, s.high_pct)) {
        return (false, 0);
    }
    match live.map(|m| m.used.saturating_sub(share(m.budget, s.low_pct))).max().unwrap_or(0) {
        0 => (false, 0),
        need => (true, need.min(s.sweep_bytes)),
    }
}

/// What eligibility is decided from, read from a cached texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    /// D3D12 resource flags.
    pub(crate) flags: u32,
    /// The texture is filled from guest memory (it can be made again).
    pub(crate) title_filled: bool,
    /// GPU writes are read back to guest memory.
    pub(crate) writeback: bool,
    /// The CPU refresh queue tracks it (glyph atlases, movie planes).
    pub(crate) cpu_refreshed: bool,
    /// A GPU resolve or copy wrote it: guest memory no longer holds what
    /// it holds, so it cannot be made again.
    pub(crate) gpu_written: bool,
    /// `Arc::strong_count`: 1 when only the texture cache holds it.
    pub(crate) holders: usize,
    pub(crate) bytes: u64,
    pub(crate) last_used_ms: u64,
}

/// Whether a texture may ever be a victim: title-filled and immutable to
/// the GPU, and held by nothing but the cache (no list recorded or in
/// flight, upload, view or refresh queue).
pub(crate) fn eligible(f: &Facts) -> bool {
    eligible_source(f.flags, f.title_filled, f.writeback, f.holders)
        && !f.cpu_refreshed
        && !f.gpu_written
        && f.bytes != 0
}

/// Cheap checks that do not require locking a texture's content or estimating its size.
pub(crate) fn eligible_source(flags: u32, title_filled: bool, writeback: bool, holders: usize) -> bool {
    holders == 1 && title_filled && !writeback && flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    /// The title resource (the texture cache key).
    pub(crate) key: usize,
    pub(crate) last_used_ms: u64,
    pub(crate) bytes: u64,
}

/// Oldest use first, the candidates `accept` takes until their bytes cover
/// `need`; what was taken and its bytes.
pub(crate) fn take_oldest(mut candidates: Vec<Candidate>, need: u64, mut accept: impl FnMut(&Candidate) -> bool) -> (Vec<Candidate>, u64) {
    if need == 0 {
        return (Vec::new(), 0);
    }
    candidates.sort_unstable_by_key(|c| (c.last_used_ms, c.key));
    let mut taken = Vec::new();
    let mut bytes = 0u64;
    for c in candidates {
        if bytes >= need {
            break;
        }
        if accept(&c) {
            bytes = bytes.saturating_add(c.bytes);
            taken.push(c);
        }
    }
    (taken, bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Probe {
    at_ms: u64,
    /// The newest submission when the probe was made.
    serial: u64,
}

/// What a sweep does: evict from `evict` (matured probes) and probe from
/// `probe`, both oldest use first, up to the bytes given.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct SweepPlan {
    pub(crate) evict: Vec<Candidate>,
    pub(crate) evict_bytes: u64,
    pub(crate) probe: Vec<Candidate>,
    pub(crate) probe_bytes: u64,
}

impl SweepPlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.evict.is_empty() && self.probe.is_empty()
    }
}

/// The eviction state: hysteresis, probes, recent evictions, protection.
#[derive(Debug, Default)]
pub(crate) struct Evictor {
    evicting: bool,
    probes: Map<usize, Probe>,
    /// Evicted keys and when, while a fast return is still possible.
    evicted: BTreeMap<usize, u64>,
    /// Keys that came back fast, and until when they are protected.
    protected: BTreeMap<usize, u64>,
    /// Keys a sweep could not take (a slot the submission being encoded
    /// names, or one without a record), and until when they wait.
    deferred: BTreeMap<usize, u64>,
    /// Every evicted key not made again yet, with its bytes, for the
    /// re-made counters (bounded: [`GONE_CAP`]).
    gone: BTreeMap<usize, u64>,
}

/// Evicted keys remembered for the re-made counters before they start over.
const GONE_CAP: usize = 1 << 16;

impl Evictor {
    pub(crate) const fn new() -> Self {
        Self { evicting: false, probes: Map::with_hasher(std::hash::BuildHasherDefault::new()), evicted: BTreeMap::new(), protected: BTreeMap::new(), deferred: BTreeMap::new(), gone: BTreeMap::new() }
    }

    #[cfg(test)]
    pub(crate) fn evicting(&self) -> bool {
        self.evicting
    }

    /// The hysteresis step ([`plan`]): the bytes to let go of now (0: no
    /// pressure, and the probes are dropped).
    pub(crate) fn pressure(&mut self, s: &Settings, measures: &[Measure]) -> u64 {
        let (on, need) = plan(self.evicting, measures, s);
        self.evicting = on;
        if !on {
            self.probes.clear();
            self.deferred.clear();
        }
        need
    }

    fn prune(&mut self, now: u64) {
        self.evicted.retain(|_, &mut at| now.saturating_sub(at) <= FAST_BACK_MS);
        self.protected.retain(|_, &mut until| until > now);
        self.deferred.retain(|_, &mut until| until > now);
    }

    pub(crate) fn protected(&self, key: usize, now: u64) -> bool {
        self.protected.get(&key).is_some_and(|&until| until > now)
    }

    /// A young texture only needs its full eligibility checked if it could
    /// clear a probe or contribute to the protected-skip counter.
    pub(crate) fn needs_facts(&self, s: &Settings, now: u64, key: usize, last_used_ms: u64) -> bool {
        now.saturating_sub(last_used_ms) >= s.idle_ms
            || self.protected(key, now)
            || self.probes.get(&key).is_some_and(|p| last_used_ms >= p.at_ms)
    }

    /// Sorts `candidates` (eligible textures) for a sweep that must let go
    /// of `need` bytes, at `now` with submission `completed` done.
    pub(crate) fn plan(&mut self, s: &Settings, now: u64, completed: u64, need: u64, candidates: Vec<Candidate>) -> SweepPlan {
        self.prune(now);
        let mut matured = Vec::new();
        let mut fresh = Vec::new();
        let mut waiting = 0u64;
        for c in candidates {
            if self.protected(c.key, now) {
                STATS.protected_skips.fetch_add(1, Ordering::Relaxed);
                self.probes.remove(&c.key);
                continue;
            }
            if self.deferred.contains_key(&c.key) {
                continue;
            }
            // Used since its probe: in use (through a re-resolved slot).
            let probe = match self.probes.get(&c.key).copied() {
                Some(p) if c.last_used_ms >= p.at_ms => {
                    self.probes.remove(&c.key);
                    None
                }
                probe => probe,
            };
            if now.saturating_sub(c.last_used_ms) < s.idle_ms {
                continue;
            }
            match probe {
                Some(p) if now.saturating_sub(p.at_ms) >= s.idle_ms && completed >= p.serial => matured.push(c),
                Some(_) => waiting = waiting.saturating_add(c.bytes),
                None => fresh.push(c),
            }
        }
        let (evict, evict_bytes) = sorted(matured);
        let pending = waiting.saturating_add(evict_bytes);
        let (probe, probe_bytes) = take_oldest(fresh, need.saturating_mul(PROBE_FACTOR).saturating_sub(pending), |_| true);
        SweepPlan { evict, evict_bytes, probe, probe_bytes }
    }

    /// `key` was probed at `now`, with `serial` the newest submission.
    pub(crate) fn probed(&mut self, key: usize, now: u64, serial: u64) {
        self.probes.insert(key, Probe { at_ms: now, serial });
    }

    /// `key` was not taken: looked up or held since the plan.
    pub(crate) fn unprobe(&mut self, key: usize) {
        self.probes.remove(&key);
    }

    /// `key` cannot be taken now (the submission being encoded names a
    /// slot of it, or a slot has no record): it waits `idle_ms` before it
    /// is a candidate again, so it does not crowd out the probes.
    pub(crate) fn defer(&mut self, key: usize, now: u64, s: &Settings) {
        self.probes.remove(&key);
        self.deferred.insert(key, now.saturating_add(s.idle_ms));
    }

    pub(crate) fn evicted(&mut self, key: usize, now: u64) {
        self.probes.remove(&key);
        self.evicted.insert(key, now);
    }

    /// Texture `key` was made (again) at `now`: whether it came back fast
    /// after an eviction, which protects it.
    pub(crate) fn made(&mut self, key: usize, now: u64) -> bool {
        if let Some(bytes) = self.gone.remove(&key) {
            STATS.remade.fetch_add(1, Ordering::Relaxed);
            STATS.remade_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        let Some(at) = self.evicted.remove(&key) else { return false };
        let fast = now.saturating_sub(at) <= FAST_BACK_MS;
        if fast {
            self.protected.insert(key, now.saturating_add(PROTECT_MS));
        }
        fast
    }

    /// Evicted texture `key` of `bytes`: counted when it is made again.
    pub(crate) fn gone(&mut self, key: usize, bytes: u64) {
        if self.gone.len() >= GONE_CAP { self.gone.clear(); }
        self.gone.insert(key, bytes);
    }

    /// The title released resource `key`.
    pub(crate) fn forget(&mut self, key: usize) {
        self.gone.remove(&key);
        self.probes.remove(&key);
        self.evicted.remove(&key);
        self.protected.remove(&key);
        self.deferred.remove(&key);
    }

    pub(crate) fn has_history(&self) -> bool {
        !self.evicted.is_empty() || !self.protected.is_empty() || !self.probes.is_empty() || !self.deferred.is_empty()
            || !self.gone.is_empty()
    }
}

fn sorted(mut v: Vec<Candidate>) -> (Vec<Candidate>, u64) {
    v.sort_unstable_by_key(|c| (c.last_used_ms, c.key));
    let bytes = v.iter().map(|c| c.bytes).fold(0u64, u64::saturating_add);
    (v, bytes)
}

/// A sweep's two lock phases. `scan` walks every cached texture under the
/// evictor and texture locks and never `heaps`: metal-submit's `sync_heap`
/// waits on `heaps`, and a whole-cache scan under it convoyed submission
/// (`sync_heap` 12 -> 63 ms). Only a planned sweep takes `heaps` (`lock_heaps`), and
/// `apply` takes the evictor under it again: `heaps -> evictor -> textures
/// -> views`, the order slot writes use, so no new lock edge.
pub(crate) fn run_sweep<P, H>(scan: impl FnOnce() -> Option<P>, lock_heaps: impl FnOnce() -> H, apply: impl FnOnce(H, P)) {
    if let Some(planned) = scan() {
        apply(lock_heaps(), planned);
    }
}

/// The backend's eviction state.
pub(crate) static EVICTOR: Mutex<Evictor> = Mutex::new(Evictor::new());
static HISTORY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_SWEEP: AtomicU64 = AtomicU64::new(0);

pub(crate) fn evictor() -> std::sync::MutexGuard<'static, Evictor> {
    EVICTOR.lock().unwrap_or_else(|e| e.into_inner())
}

/// Claims the sweep at `now` if the last one is [`SWEEP_INTERVAL_MS`] old.
pub(crate) fn sweep_due(now: u64) -> bool {
    let last = LAST_SWEEP.load(Ordering::Relaxed);
    (last == 0 || now.saturating_sub(last) >= SWEEP_INTERVAL_MS)
        && LAST_SWEEP.compare_exchange(last, now, Ordering::AcqRel, Ordering::Relaxed).is_ok()
}

/// Whether [`sweep_due`] could claim a sweep at `now`, without claiming it
/// (`VICTORY_METAL_DIRTY_HEAP_BOUNDARY`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn sweep_may_be_due(now: u64) -> bool {
    crate::backend::metal_boundary_dirty::interval_elapsed(LAST_SWEEP.load(Ordering::Relaxed), now, SWEEP_INTERVAL_MS)
}

/// After a sweep: whether made/forget need to take the lock at all.
pub(crate) fn publish_history(e: &Evictor) {
    HISTORY.store(e.has_history(), Ordering::Release);
}

/// The texture cache made texture `key`.
pub(crate) fn note_made(key: usize) {
    if !HISTORY.load(Ordering::Acquire) {
        return;
    }
    let mut e = evictor();
    if e.made(key, now_ms()) {
        STATS.fast_backs.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(key = format_args!("{key:#x}"), "Metal: evicted texture came back fast; protected");
    }
    publish_history(&e);
}

/// The title released texture resource `key`.
pub(crate) fn note_forgotten(key: usize) {
    if !HISTORY.load(Ordering::Acquire) {
        return;
    }
    let mut e = evictor();
    e.forget(key);
    publish_history(&e);
}

/// Running totals.
#[derive(Debug)]
pub(crate) struct Stats {
    pub(crate) evicted_count: AtomicU64,
    pub(crate) evicted_bytes: AtomicU64,
    pub(crate) protected_skips: AtomicU64,
    pub(crate) sweeps: AtomicU64,
    pub(crate) probes: AtomicU64,
    pub(crate) fast_backs: AtomicU64,
    /// Sweeps passed over during the 3D warm-up ([`warming_up`]).
    pub(crate) warmup_skips: AtomicU64,
    /// Sweeps passed over while the slow commit breaker was latched.
    pub(crate) breaker_skips: AtomicU64,
    /// Candidates kept because a slot of theirs could not be re-resolved
    /// or the submission being encoded names it.
    pub(crate) blocked: AtomicU64,
    /// Evicted textures made again (any time later), and their bytes.
    pub(crate) remade: AtomicU64,
    pub(crate) remade_bytes: AtomicU64,
    /// Sweeps run without pressure, for `VICTORY_METAL_TEX_EVICT_IDLE_S`.
    pub(crate) idle_sweeps: AtomicU64,
}

pub(crate) static STATS: Stats = Stats {
    evicted_count: AtomicU64::new(0),
    evicted_bytes: AtomicU64::new(0),
    protected_skips: AtomicU64::new(0),
    sweeps: AtomicU64::new(0),
    probes: AtomicU64::new(0),
    fast_backs: AtomicU64::new(0),
    warmup_skips: AtomicU64::new(0),
    breaker_skips: AtomicU64::new(0),
    blocked: AtomicU64::new(0),
    remade: AtomicU64::new(0),
    remade_bytes: AtomicU64::new(0),
    idle_sweeps: AtomicU64::new(0),
};

/// The record key of each heap slot holding a texture entry, written with
/// the entry (`write_record`): what re-resolves the slot after eviction.
/// `VICTORY_METAL_TEX_INDEX_LEAN`: Fx-hashed ([`super::metal_tex_index`]).
#[derive(Debug, Default)]
pub(crate) struct SlotKeys(super::metal_tex_index::TexMap<u32, [u32; 2]>, super::metal_lockfree_facts::FactsSink);

impl SlotKeys {
    /// With the heap's slot facts sink (`VICTORY_METAL_LOCKFREE_FACTS`):
    /// each slot whose texture record changes is marked there.
    pub(crate) fn with_facts(facts: super::metal_lockfree_facts::FactsSink) -> Self {
        Self(Default::default(), facts)
    }

    pub(crate) fn take_flat_dirty(&mut self) -> Vec<u32> {
        self.1.take_flat_dirty()
    }

    pub(crate) fn restore_flat_dirty(&mut self, buf: Vec<u32>) {
        self.1.restore_flat_dirty(buf);
    }

    pub(crate) fn record(&mut self, slot: u32, key: Option<[u32; 2]>, texture: bool) {
        self.1.mark(slot);
        match key.filter(|_| texture) {
            Some(key) => {
                self.0.insert(slot, key);
            }
            None => {
                self.0.remove(&slot);
            }
        }
    }

    pub(crate) fn get(&self, slot: u32) -> Option<[u32; 2]> {
        self.0.get(&slot).copied()
    }

    /// Replaces `slot`'s record key in place if `slot` is already recorded as a
    /// texture slot. Returns `true` if updated.
    pub(crate) fn replace_key(&mut self, slot: u32, key: [u32; 2]) -> bool {
        if let Some(current) = self.0.get_mut(&slot) {
            self.1.mark(slot);
            *current = key;
            return true;
        }
        false
    }

    /// As [`Self::record`], for a write replacing an entry that was a
    /// texture's (`was_texture`) or not. A slot is held only while its
    /// entry is a texture's: whoever writes a texture entry records it, and
    /// whoever replaces one (`write_record`, idle eviction) clears it, so a
    /// write between two other entries has nothing to change.
    pub(crate) fn rewrite(&mut self, slot: u32, key: Option<[u32; 2]>, was_texture: bool, texture: bool) {
        if was_texture || texture {
            self.record(slot, key, texture);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn a_texture_slot_rewritten_as_a_buffer_loses_its_record() {
        let mut keys = SlotKeys::default();
        keys.rewrite(4, Some([4, 1]), false, true);
        keys.rewrite(5, Some([5, 1]), false, true);
        assert_eq!((keys.get(4), keys.get(5)), (Some([4, 1]), Some([5, 1])));
        // Texture to buffer: the slot no longer re-resolves after eviction.
        keys.rewrite(4, Some([4, 2]), true, false);
        assert_eq!(keys.get(4), None);
        // Buffer to buffer, buffer to null: nothing held, nothing written.
        keys.rewrite(4, Some([4, 3]), false, false);
        keys.rewrite(4, None, false, false);
        assert_eq!(keys.get(4), None);
        // Texture to texture under a new record follows the record.
        keys.rewrite(5, Some([5, 2]), true, true);
        assert_eq!(keys.get(5), Some([5, 2]));
        assert_eq!(keys.0.len(), 1);
    }

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs.iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect();
        move |k| map.get(k).cloned()
    }

    fn budget(used: u64) -> [Measure; 1] {
        [Measure { budget: 100 * GIB, used }]
    }

    fn facts() -> Facts {
        Facts { flags: 0, title_filled: true, writeback: false, cpu_refreshed: false, gpu_written: false, holders: 1, bytes: 64 * MIB, last_used_ms: 1 }
    }

    fn c(key: usize, last_used_ms: u64, bytes: u64) -> Candidate {
        Candidate { key, last_used_ms, bytes }
    }

    // Recorded joint-evict-c7827665-diagnostic: ~35k cached textures, 256 MiB
    // need, median 3,665 and max 7,656 probes, median 8 evictions. Texture
    // attributes and probe ages are synthetic; the log has no per-object data.
    struct SweepTexture {
        flags: u32,
        title_filled: bool,
        writeback: bool,
        cpu_refreshed: bool,
        gpu_written: Mutex<bool>,
        last: u64,
        width: u64,
        height: u64,
    }

    impl SweepTexture {
        fn facts(&self, holders: usize) -> Facts {
            Facts {
                flags: self.flags, title_filled: self.title_filled, writeback: self.writeback,
                cpu_refreshed: self.cpu_refreshed,
                gpu_written: *self.gpu_written.lock().unwrap(), holders,
                bytes: crate::backend::metal_retire::approx_bytes(self.width, self.height, 1, 1, 1, Some((4, 1))),
                last_used_ms: self.last,
            }
        }
    }

    const SWEEP_NOW: u64 = 12_000;
    const SWEEP_NEED: u64 = 256 * MIB;
    const SWEEP_COMPLETED: u64 = 40;

    struct SweepFixture {
        textures: HashMap<usize, std::sync::Arc<SweepTexture>>,
        _holds: Vec<std::sync::Arc<SweepTexture>>,
        scenario: usize,
    }

    impl SweepFixture {
        fn new(scenario: usize) -> Self {
            let mut textures = HashMap::new();
            let mut holds = Vec::new();
            for i in 0..35_000usize {
                let key = (i + 1) * 256;
                let mixed = scenario != 3;
                let texture = std::sync::Arc::new(SweepTexture {
                    flags: if mixed && i % 17 == 0 { RENDER_TARGET } else { 0 },
                    title_filled: !mixed || i % 19 != 0,
                    writeback: mixed && i % 23 == 0,
                    cpu_refreshed: mixed && i % 47 == 0,
                    gpu_written: Mutex::new(mixed && i % 53 == 0),
                    last: if mixed && i % 3 == 0 { 10_000 + (i % 1000) as u64 } else { 1 + (i * 37 % 8000) as u64 },
                    width: 256,
                    height: if scenario == 1 { 128 + (i % 8 == 0) as u64 * 64 } else { 256 + (i % 4 == 0) as u64 * 128 },
                });
                if mixed && i % 7 == 0 {
                    holds.push(texture.clone());
                }
                textures.insert(key, texture);
            }
            Self { textures, _holds: holds, scenario }
        }

        fn history(&self) -> Evictor {
            let mut e = Evictor::new();
            for i in 0..35_000usize {
                let key = (i + 1) * 256;
                if i % 907 == 0 { e.protected.insert(key, SWEEP_NOW + 1); }
                if i % 761 == 0 { e.defer(key, SWEEP_NOW - 1, &Settings::DEFAULT); }
                if i % 899 == 1 { e.probed(key, 8_000, 40); }
                if self.scenario == 2 && i % 3 != 0 && i % 4 != 0 {
                    e.probed(key, 9_500, 41);
                } else if self.scenario < 2 && i % 3 == 0 {
                    e.probed(key, 8_000, 41);
                }
            }
            e
        }

        fn candidates(&self, e: &Evictor, filtered: bool) -> (Vec<Candidate>, usize) {
            let mut full_checks = 0;
            let candidates = self.textures.iter().filter_map(|(&key, t)| {
                let holders = std::sync::Arc::strong_count(t);
                if filtered && (!eligible_source(t.flags, t.title_filled, t.writeback, holders)
                    || !e.needs_facts(&Settings::DEFAULT, SWEEP_NOW, key, t.last))
                {
                    return None;
                }
                full_checks += 1;
                let f = t.facts(holders);
                let allowed = if filtered {
                    eligible(&f)
                } else {
                    f.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) == 0
                        && f.title_filled && !f.writeback && !f.cpu_refreshed && !f.gpu_written
                        && f.holders == 1 && f.bytes != 0
                };
                allowed.then_some(c(key, f.last_used_ms, f.bytes))
            }).collect();
            (candidates, full_checks)
        }
    }

    // Keep the original planner for a same-process comparison of decision
    // order, byte totals, probe cleanup and release-mode timings.
    fn original_plan(e: &mut Evictor, probes: &mut BTreeMap<usize, Probe>, candidates: Vec<Candidate>) -> SweepPlan {
        let s = Settings::DEFAULT;
        e.prune(SWEEP_NOW);
        let mut matured = Vec::new();
        let mut fresh = Vec::new();
        let mut waiting = 0u64;
        for c in candidates {
            if e.protected(c.key, SWEEP_NOW) {
                STATS.protected_skips.fetch_add(1, Ordering::Relaxed);
                probes.remove(&c.key);
                continue;
            }
            if e.deferred.contains_key(&c.key) { continue; }
            if let Some(p) = probes.get(&c.key).copied() && c.last_used_ms >= p.at_ms {
                probes.remove(&c.key);
            }
            if SWEEP_NOW.saturating_sub(c.last_used_ms) < s.idle_ms { continue; }
            match probes.get(&c.key) {
                Some(p) if SWEEP_NOW.saturating_sub(p.at_ms) >= s.idle_ms && SWEEP_COMPLETED >= p.serial => matured.push(c),
                Some(_) => waiting = waiting.saturating_add(c.bytes),
                None => fresh.push(c),
            }
        }
        matured.sort_by_key(|c| (c.last_used_ms, c.key));
        let evict_bytes = matured.iter().map(|c| c.bytes).fold(0, u64::saturating_add);
        let pending = waiting.saturating_add(evict_bytes);
        let target = SWEEP_NEED.saturating_mul(PROBE_FACTOR).saturating_sub(pending);
        fresh.sort_by_key(|c| (c.last_used_ms, c.key));
        let mut probe = Vec::new();
        let mut probe_bytes = 0u64;
        for c in fresh {
            if probe_bytes >= target { break; }
            probe_bytes = probe_bytes.saturating_add(c.bytes);
            probe.push(c);
        }
        SweepPlan { evict: matured, evict_bytes, probe, probe_bytes }
    }

    fn compare_sweep(fixture: &SweepFixture, rounds: usize) {
        let mut before_ns = Vec::new();
        let mut after_ns = Vec::new();
        for round in 0..rounds {
            let mut before = fixture.history();
            let mut after = fixture.history();
            let mut probes = before.probes.iter().map(|(&key, &p)| (key, p)).collect();
            let mut run_before = || {
                let start = Instant::now();
                let (candidates, checks) = fixture.candidates(&before, false);
                let plan = original_plan(&mut before, &mut probes, candidates);
                (std::hint::black_box(plan), checks, start.elapsed().as_nanos())
            };
            let mut run_after = || {
                let start = Instant::now();
                let (candidates, checks) = fixture.candidates(&after, true);
                let plan = after.plan(&Settings::DEFAULT, SWEEP_NOW, SWEEP_COMPLETED, SWEEP_NEED, candidates);
                (std::hint::black_box(plan), checks, start.elapsed().as_nanos())
            };
            let ((old, old_checks, old_ns), (new, new_checks, new_ns)) = if round % 2 == 0 {
                (run_before(), run_after())
            } else {
                let new = run_after();
                (run_before(), new)
            };
            assert_eq!(old, new);
            assert_eq!(probes.len(), after.probes.len());
            assert!(probes.iter().all(|(key, p)| after.probes.get(key) == Some(p)));
            assert_eq!(before.protected, after.protected);
            assert_eq!(before.deferred, after.deferred);
            assert!(new_checks <= old_checks);
            if round == 0 {
                println!("scenario {}: {} -> {} full fact checks, {} probes ({} MiB), {} matured ({} MiB)",
                    fixture.scenario, old_checks, new_checks, new.probe.len(), new.probe_bytes / MIB,
                    new.evict.len(), new.evict_bytes / MIB);
            } else {
                before_ns.push(old_ns);
                after_ns.push(new_ns);
            }
        }
        if rounds > 1 {
            for (label, mut times) in [("before", before_ns), ("after", after_ns)] {
                times.sort_unstable();
                println!("{label}: median {:.3} ms, range {:.3}..{:.3} ms ({} rounds)",
                    times[times.len() / 2] as f64 / 1e6, times[0] as f64 / 1e6,
                    times[times.len() - 1] as f64 / 1e6, times.len());
            }
        }
    }

    #[test]
    fn recorded_shape_sweep_matches_original() {
        for scenario in 0..5 { compare_sweep(&SweepFixture::new(scenario), 1); }
    }

    #[test]
    #[ignore = "CPU timing comparison: run this test in release mode with --ignored --nocapture"]
    fn recorded_shape_sweep_timing() {
        for scenario in 0..5 { compare_sweep(&SweepFixture::new(scenario), 32); }
    }

    #[test]
    fn settings_default() {
        assert_eq!(Settings::parse(env(&[])), Settings::DEFAULT);
    }

    #[test]
    fn settings_are_clamped_and_low_stays_under_high() {
        let s = Settings::parse(env(&[
            ("VICTORY_METAL_TEX_EVICT_HIGH_PCT", "99"),
            ("VICTORY_METAL_TEX_EVICT_LOW_PCT", "99"),
            ("VICTORY_METAL_TEX_EVICT_SWEEP_MIB", "1"),
            ("VICTORY_METAL_TEX_EVICT_IDLE_MS", "5"),
        ]));
        assert_eq!((s.high_pct, s.low_pct, s.sweep_bytes, s.idle_ms), (97, 96, 16 * MIB, 500));
        // A high mark under the default low one pulls the low one down.
        let s = Settings::parse(env(&[("VICTORY_METAL_TEX_EVICT_HIGH_PCT", "60")]));
        assert_eq!((s.high_pct, s.low_pct), (60, 59));
        let s = Settings::parse(env(&[("VICTORY_METAL_TEX_EVICT_HIGH_PCT", "junk")]));
        assert_eq!(s, Settings::DEFAULT);
    }

    #[test]
    fn the_warmup_defaults_to_30_3d_frames_and_zero_turns_it_off() {
        let s = Settings::parse(env(&[]));
        assert_eq!(s.warmup_3d, 30);
        // Before the first 3D frame (load, menus) and through the 30th: no sweep.
        for frames in [0, 1, 2, 29] {
            assert!(warming_up(frames, &s), "{frames} 3D frames");
        }
        assert!(!warming_up(30, &s));
        assert!(!warming_up(10_000, &s));
        let off = Settings::parse(env(&[("VICTORY_METAL_TEX_EVICT_WARMUP_3D", "0")]));
        assert!(!warming_up(0, &off));
        let long = Settings::parse(env(&[("VICTORY_METAL_TEX_EVICT_WARMUP_3D", " 600 ")]));
        assert!(warming_up(599, &long) && !warming_up(600, &long));
        let junk = Settings::parse(env(&[("VICTORY_METAL_TEX_EVICT_WARMUP_3D", "junk")]));
        assert_eq!(junk.warmup_3d, 30);
    }

    #[test]
    fn the_first_3d_frame_of_run_2d0fabe1_evicts_nothing() {
        // 09:52:21.611, inside frame 8867, the first 3D one: 19 732 MiB of
        // a 22 428 MiB total (88%), 13 015 of a 17 408 MiB budget, and
        // textures made at load idle by the clock. The pressure is real;
        // the warm-up holds the sweep until the scene has drawn 30 frames.
        let s = Settings::DEFAULT;
        let measures = [Measure { budget: 17_408 * MIB, used: 13_015 * MIB }, Measure { budget: 22_428 * MIB, used: 19_732 * MIB }];
        assert!(plan(false, &measures, &s).1 > 0, "over the high mark");
        assert!(warming_up(0, &s));
        // Frame 8869, the last of that run before the wedge, still warms up.
        assert!(warming_up(2, &s));
    }

    #[test]
    fn no_eviction_below_the_high_mark() {
        let s = Settings::DEFAULT;
        assert_eq!(plan(false, &budget(84 * GIB), &s), (false, 0));
        assert_eq!(plan(false, &budget(85 * GIB - 1), &s), (false, 0));
        // Between the marks, eviction does not start.
        assert_eq!(plan(false, &budget(80 * GIB), &s), (false, 0));
        let mut e = Evictor::new();
        assert_eq!(e.pressure(&s, &budget(84 * GIB)), 0);
        assert!(!e.evicting());
    }

    #[test]
    fn starts_at_the_high_mark_and_caps_each_sweep() {
        let s = Settings::DEFAULT;
        // 85% of 100 GiB: 10 GiB over the low mark, capped at 256 MiB.
        assert_eq!(plan(false, &budget(85 * GIB), &s), (true, 256 * MIB));
        assert_eq!(plan(false, &budget(99 * GIB), &s), (true, 256 * MIB));
        let small = Settings { sweep_bytes: 2 * GIB, ..s };
        assert_eq!(plan(false, &budget(85 * GIB), &small), (true, 2 * GIB));
    }

    #[test]
    fn goes_on_between_the_marks_and_stops_at_the_low_one() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        assert_eq!(e.pressure(&s, &budget(86 * GIB)), 256 * MIB);
        // Under the high mark, still over the low one: on.
        assert_eq!(e.pressure(&s, &budget(80 * GIB)), 256 * MIB);
        assert_eq!(e.pressure(&s, &budget(75 * GIB + 100 * MIB)), 100 * MIB);
        assert!(e.evicting());
        // At the low mark: off, and it stays off until the high one.
        assert_eq!(e.pressure(&s, &budget(75 * GIB)), 0);
        assert!(!e.evicting());
        assert_eq!(e.pressure(&s, &budget(80 * GIB)), 0);
        assert_eq!(e.pressure(&s, &budget(85 * GIB)), 256 * MIB);
    }

    #[test]
    fn any_measure_starts_it_and_the_largest_excess_counts() {
        let s = Settings::DEFAULT;
        let measures = [Measure { budget: 100 * GIB, used: 10 * GIB }, Measure { budget: 10 * GIB, used: 9 * GIB }];
        // The second is at 90%: 1.5 GiB over its low mark.
        assert_eq!(plan(false, &measures, &Settings { sweep_bytes: 8 * GIB, ..s }), (true, 3 * GIB / 2));
        // A measure without a budget never counts.
        assert_eq!(plan(false, &[Measure { budget: 0, used: u64::MAX }], &s), (false, 0));
    }

    #[test]
    fn only_title_filled_textures_only_the_cache_holds_are_eligible() {
        assert!(eligible(&facts()));
        for flags in [RENDER_TARGET, DEPTH_STENCIL, UNORDERED_ACCESS, RENDER_TARGET | UNORDERED_ACCESS] {
            assert!(!eligible(&Facts { flags, ..facts() }), "flags {flags}");
        }
        // Other D3D12 flags (deny shader resource, simultaneous access) do not matter.
        assert!(eligible(&Facts { flags: 8 | 32, ..facts() }));
        assert!(!eligible(&Facts { title_filled: false, ..facts() }));
        assert!(!eligible(&Facts { writeback: true, ..facts() }));
        assert!(!eligible(&Facts { cpu_refreshed: true, ..facts() }));
        // A recorded or in-flight list, an upload or a view holds it.
        assert!(!eligible(&Facts { holders: 2, ..facts() }));
        assert!(!eligible(&Facts { bytes: 0, ..facts() }));
    }

    #[test]
    fn gpu_written_textures_are_never_eligible() {
        // A resolve or copy destination holds what guest memory does not:
        // nothing else about it makes it a victim.
        let written = Facts { gpu_written: true, ..facts() };
        assert!(eligible(&facts()));
        assert!(!eligible(&written));
        for holders in [0, 1, 2] {
            for flags in [0, 8 | 32] {
                assert!(!eligible(&Facts { holders, flags, ..written }), "holders {holders} flags {flags}");
            }
        }
    }

    #[test]
    fn oldest_first_until_need_is_covered() {
        let candidates = vec![c(1, 300, 100), c(2, 100, 100), c(3, 200, 100), c(4, 50, 100)];
        let (taken, bytes) = take_oldest(candidates.clone(), 150, |_| true);
        assert_eq!(taken.iter().map(|c| c.key).collect::<Vec<_>>(), [4, 2]);
        assert_eq!(bytes, 200);
        // Refused ones are passed over.
        let (taken, _) = take_oldest(candidates.clone(), 150, |c| c.key != 2);
        assert_eq!(taken.iter().map(|c| c.key).collect::<Vec<_>>(), [4, 3]);
        assert!(take_oldest(candidates, 0, |_| true).0.is_empty());
    }

    #[test]
    fn idle_window_probe_then_evict() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        let need = 256 * MIB;
        // Used 1 s ago: not even probed.
        let plan = e.plan(&s, 10_000, 0, need, vec![c(1, 9_000, 64 * MIB)]);
        assert!(plan.is_empty());
        // Idle for 3 s: probed, not evicted.
        let plan = e.plan(&s, 12_000, 0, need, vec![c(1, 9_000, 64 * MIB)]);
        assert_eq!(plan.probe, [c(1, 9_000, 64 * MIB)]);
        assert!(plan.evict.is_empty());
        e.probed(1, 12_000, 40);
        // The probe is younger than the idle time: waiting.
        let plan = e.plan(&s, 14_000, 40, need, vec![c(1, 9_000, 64 * MIB)]);
        assert!(plan.is_empty());
        // Old enough, but submissions made before the probe are in flight.
        let plan = e.plan(&s, 15_000, 39, need, vec![c(1, 9_000, 64 * MIB)]);
        assert!(plan.is_empty());
        let plan = e.plan(&s, 15_000, 40, need, vec![c(1, 9_000, 64 * MIB)]);
        assert_eq!(plan.evict, [c(1, 9_000, 64 * MIB)]);
        assert_eq!(plan.evict_bytes, 64 * MIB);
    }

    #[test]
    fn idle_eviction_waits_for_open_readers_and_rebinds_the_published_generation() {
        use crate::backend::metal_native_slot::NativeSlot;
        use crate::backend::metal_submit_plan::{RetryBudget, RetrySlots, ViewReferences};
        use std::sync::Arc;
        use victory_metal::retire::Retirement;

        let native = NativeSlot::<()>::new();
        let _encoding = native.take();
        let settings = Settings::DEFAULT;
        let bytes = 64 * MIB;
        let candidate = c(1, 1, bytes);
        let mut evictor = Evictor::new();
        let mut probe = |latest| {
            let plan = evictor.plan(&settings, 12_000, 6, bytes, vec![candidate]);
            assert_eq!(plan.probe, [candidate]);
            evictor.probed(candidate.key, 12_000, latest);
        };

        // The open buffer reads the heap by ID and owns no Rust texture Arc.
        // Its reserved serial is 7, while latest_submission still returns 6.
        let resident = Arc::new(91u64);
        let upload = Arc::clone(&resident);
        assert!(!eligible(&Facts { holders: Arc::strong_count(&resident), ..facts() }));
        drop(upload);
        assert!(eligible(&Facts { holders: Arc::strong_count(&resident), ..facts() }));
        native.set_uncommitted(true);
        assert_eq!(native.try_committed(|| probe(6)), None);
        native.set_uncommitted(false);
        assert_eq!(native.try_committed(|| probe(7)), Some(()));
        assert!(evictor.plan(&settings, 15_000, 6, bytes, vec![candidate]).is_empty());
        assert_eq!(evictor.plan(&settings, 15_000, 7, bytes, vec![candidate]).evict, [candidate]);

        let mut cells = ViewReferences::default();
        let mut keys = SlotKeys::default();
        let original = [12, 1];
        let replacement = [12, 2];
        for slot in [1, 2, 16] {
            cells.replace(slot, None, Some(*resident));
            keys.record(slot, Some(original), true);
        }
        // Slot 2 was copied from slot 1, then overwritten by a new generation.
        cells.replace(2, Some(*resident), Some(92));
        keys.record(2, Some(replacement), true);
        let mut retries = RetrySlots::default();
        for slot in cells.cells(*resident).collect::<Vec<_>>() {
            retries.insert(slot, keys.get(slot).unwrap());
            keys.record(slot, None, false);
            cells.replace(slot, Some(*resident), None);
        }
        assert!(cells.cells(*resident).next().is_none());
        assert_eq!(keys.get(2), Some(replacement));

        let mut retirement = Retirement::new();
        retirement.retire(resident, bytes);
        // Retirement conservatively uses the newest commit, even when it
        // is later than the probe's last possible reader.
        retirement.seal(8);
        assert!(retirement.take(7).is_empty());
        assert_eq!(*retirement.take(8).pop().unwrap(), 91);

        let budget = RetryBudget { frame: 1, released: 1, limit: bytes, wrapped: 0, breaker: false };
        let mut rebound = retries.take(None, budget);
        rebound.sort_unstable();
        assert_eq!(rebound, [(1, original), (16, original)]);
        for (slot, key) in rebound {
            cells.replace(slot, None, Some(93));
            keys.record(slot, Some(key), true);
        }
        assert_eq!(cells.cells(93).count(), 2);
        assert_eq!(cells.cells(92).collect::<Vec<_>>(), [2]);
    }

    #[test]
    fn a_use_after_the_probe_keeps_the_texture() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        e.probed(1, 12_000, 40);
        // A slot re-resolved it at 13 s: in use, the probe goes.
        let plan = e.plan(&s, 15_000, 100, 256 * MIB, vec![c(1, 13_000, 64 * MIB)]);
        assert!(plan.is_empty());
        // Idle again later: probed again, from scratch.
        let plan = e.plan(&s, 16_000, 100, 256 * MIB, vec![c(1, 13_000, 64 * MIB)]);
        assert_eq!(plan.probe.len(), 1);
        assert!(plan.evict.is_empty());
    }

    #[test]
    fn matured_victims_are_oldest_first_and_probes_are_bounded() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        for key in 1..=3 {
            e.probed(key, 1_000, 0);
        }
        let candidates = vec![c(1, 500, 100 * MIB), c(2, 100, 100 * MIB), c(3, 300, 100 * MIB), c(4, 200, 300 * MIB), c(5, 400, 300 * MIB)];
        let plan = e.plan(&s, 5_000, 0, 100 * MIB, candidates);
        assert_eq!(plan.evict.iter().map(|c| c.key).collect::<Vec<_>>(), [2, 3, 1]);
        // 4x the need (400 MiB) less the 300 MiB matured: one more probe.
        assert_eq!(plan.probe.iter().map(|c| c.key).collect::<Vec<_>>(), [4]);
    }

    #[test]
    fn a_deferred_candidate_waits_and_does_not_take_probe_budget() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        e.defer(1, 10_000, &s);
        let plan = e.plan(&s, 11_000, 0, 100 * MIB, vec![c(1, 1, 400 * MIB), c(2, 2, 100 * MIB)]);
        assert_eq!(plan.probe.iter().map(|c| c.key).collect::<Vec<_>>(), [2]);
        let plan = e.plan(&s, 10_000 + s.idle_ms + 1, 0, 100 * MIB, vec![c(1, 1, 400 * MIB)]);
        assert_eq!(plan.probe.iter().map(|c| c.key).collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn fast_return_protects_for_a_minute() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        e.evicted(7, 10_000);
        assert!(e.made(7, 10_000 + FAST_BACK_MS));
        assert!(e.protected(7, 10_000 + FAST_BACK_MS + 1));
        // Protected: skipped even when old and probed.
        e.probed(7, 0, 0);
        let skips = STATS.protected_skips.load(Ordering::Relaxed);
        let plan = e.plan(&s, 30_000, 100, 256 * MIB, vec![c(7, 1, 64 * MIB)]);
        assert!(plan.is_empty());
        assert!(STATS.protected_skips.load(Ordering::Relaxed) > skips);
        // After a minute, a candidate again (probed first).
        let later = 10_000 + FAST_BACK_MS + PROTECT_MS + 1;
        assert!(!e.protected(7, later));
        let plan = e.plan(&s, later, 100, 256 * MIB, vec![c(7, 1, 64 * MIB)]);
        assert_eq!(plan.probe.len(), 1);
    }

    #[test]
    fn a_slow_return_is_not_protected() {
        let mut e = Evictor::new();
        e.evicted(7, 10_000);
        assert!(!e.made(7, 10_000 + FAST_BACK_MS + 1));
        assert!(!e.protected(7, 10_000 + FAST_BACK_MS + 2));
        // Made without an eviction before: nothing.
        assert!(!e.made(8, 0));
        // An eviction record expires once a fast return is impossible.
        e.evicted(9, 0);
        e.plan(&Settings::DEFAULT, FAST_BACK_MS + 1, 0, 0, Vec::new());
        assert!(!e.made(9, FAST_BACK_MS + 1));
    }

    #[test]
    fn pressure_gone_drops_probes_and_forget_drops_everything() {
        let s = Settings::DEFAULT;
        let mut e = Evictor::new();
        e.pressure(&s, &budget(90 * GIB));
        e.probed(1, 0, 0);
        e.pressure(&s, &budget(70 * GIB));
        let plan = e.plan(&s, 10_000, 100, 256 * MIB, vec![c(1, 1, 64 * MIB)]);
        assert!(plan.evict.is_empty(), "a probe from an earlier pressure episode never evicts");
        e.evicted(2, 0);
        e.made(2, 1);
        e.forget(2);
        assert!(!e.protected(2, 2));
        assert!(!e.has_history());
    }

    #[test]
    fn slot_keys_follow_texture_entries() {
        let mut keys = SlotKeys::default();
        keys.record(3, Some([1, 2]), true);
        assert_eq!(keys.get(3), Some([1, 2]));
        // A buffer or null entry, or no record: forgotten.
        keys.record(3, Some([1, 2]), false);
        assert_eq!(keys.get(3), None);
        keys.record(4, Some([5, 6]), true);
        keys.record(4, None, true);
        assert_eq!(keys.get(4), None);
    }

    #[test]
    fn usage_moves_forward_only() {
        let u = Usage::new();
        let first = u.last_ms();
        assert!(first >= 1);
        u.touch();
        assert!(u.last_ms() >= first);
    }
}

#[cfg(test)]
mod sweep_lock_tests {
    use std::sync::Mutex;

    use super::run_sweep;
    use super::{Candidate, Evictor, Settings};

    /// Stand-ins for `heaps` and the evictor, in their lock order.
    struct Locks {
        heaps: Mutex<Vec<&'static str>>,
        evictor: Mutex<Evictor>,
    }

    fn sweep(locks: &Locks, need: u64, candidates: Vec<Candidate>) -> bool {
        let mut applied = false;
        run_sweep(
            || {
                // The whole-cache scan: metal-submit can take `heaps` meanwhile.
                assert!(locks.heaps.try_lock().is_ok(), "the scan must not hold heaps");
                let mut evictor = locks.evictor.lock().unwrap();
                let plan = evictor.plan(&Settings::DEFAULT, 10_000, 0, need, candidates);
                (!plan.is_empty()).then_some(plan)
            },
            || locks.heaps.lock().unwrap(),
            |mut heaps, plan| {
                // heaps -> evictor, as slot writes take them.
                let mut evictor = locks.evictor.lock().unwrap();
                for c in &plan.probe {
                    evictor.probed(c.key, 10_000, 1);
                }
                heaps.push("applied");
                applied = true;
            },
        );
        applied
    }

    #[test]
    fn the_scan_runs_without_heaps_and_only_a_plan_takes_them() {
        let locks = Locks { heaps: Mutex::new(Vec::new()), evictor: Mutex::new(Evictor::new()) };
        let idle = Candidate { key: 0x100, last_used_ms: 1, bytes: 4096 };
        let busy = Candidate { key: 0x200, last_used_ms: 9_999, bytes: 4096 };
        // Nothing idle enough: the plan is empty and `heaps` is never taken.
        assert!(!sweep(&locks, 4096, vec![busy]));
        assert!(locks.heaps.lock().unwrap().is_empty());
        // An idle texture is probed under `heaps`, after the scan let go.
        assert!(sweep(&locks, 4096, vec![idle, busy]));
        assert_eq!(*locks.heaps.lock().unwrap(), ["applied"]);
        // Probed, not yet matured: the next scan plans nothing new for it.
        assert!(!sweep(&locks, 4096, vec![idle]));
    }

    #[test]
    fn a_held_heaps_lock_does_not_block_the_scan() {
        let locks = Locks { heaps: Mutex::new(Vec::new()), evictor: Mutex::new(Evictor::new()) };
        let held = locks.heaps.lock().unwrap();
        let mut scanned = false;
        run_sweep(
            || {
                let _evictor = locks.evictor.lock().unwrap();
                scanned = true;
                None::<()>
            },
            || unreachable!("an empty plan takes no heaps"),
            |_: (), ()| unreachable!(),
        );
        drop(held);
        assert!(scanned);
    }
}
