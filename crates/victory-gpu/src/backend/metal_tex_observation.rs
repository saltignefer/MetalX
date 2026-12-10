//! One opt-in, bounded observation of the idle texture eviction policy.
//! IDs name a title resource lifetime and a particular Metal copy of it.
//! The outcome is a lookup/make in a wall-clock window, not GPU execution.
//!
//! Set VICTORY_METAL_TEX_EVICT_OBSERVE to a new JSON file outside the repo.
//! OBSERVE_SWEEP (same prefix) selects the 1-based pressure sweep number;
//! absent or zero selects the first sweep with matured probes. The horizon
//! defaults to FAST_BACK_MS (OBSERVE_HORIZON_MS, 1..=60000) and rows are
//! capped by OBSERVE_MAX_CANDIDATES (default/max 65536). A capped or missing
//! row sets candidates_complete=false. No candidates are sampled randomly.
//!
//! The candidate universe is exactly the policy's matured list, including
//! entries after the byte target. Eligibility describes the read-only
//! admission check at the sweep; concurrent changes can leave it unknown.
//! Incoming dependencies refer to published cells named by a submission,
//! with a wildcard heap reference reported as unknown. Subsequent possible
//! dependencies without a lookup censor a negative reuse label. Release,
//! remap, races and shutdown before the full horizon also censor negatives.
//! A hard stop or failure before writing the file yields no observation.
//! This supports a pointwise capacity bound, not a whole-run policy gain.

use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Identity {
    pub(super) resource: u64,
    pub(super) revision: u64,
}

#[derive(Debug)]
pub(super) struct Row {
    pub(super) id: Identity,
    pub(super) bytes: u64,
    pub(super) eligible: Option<bool>,
    pub(super) incoming_dependency: Option<bool>,
    pub(super) evicted: bool,
    pub(super) uncertain: bool,
    pub(super) key: usize,
    dependency_after_sweep: Option<bool>,
    reuse: Option<(u64, Option<u64>)>,
    released: bool,
    remapped: bool,
}

impl Row {
    pub(super) fn new(id: Identity, key: usize, bytes: u64) -> Self {
        Self { id, bytes, eligible: None, incoming_dependency: None, evicted: false, uncertain: false, key, dependency_after_sweep: Some(false), reuse: None, released: false, remapped: false }
    }

    pub(super) fn needs_dependency_check(&self) -> bool {
        !self.evicted && self.reuse.is_none() && !self.released && !self.remapped
            && !self.uncertain && self.dependency_after_sweep == Some(false)
    }

    pub(super) fn note_dependency(&mut self, explicit: bool) {
        self.dependency_after_sweep = if explicit { Some(true) } else { None };
    }

    fn reused(&self, complete: bool) -> Option<bool> {
        if self.reuse.is_some() {
            Some(true)
        } else if complete && !self.released && !self.remapped && !self.uncertain && self.dependency_after_sweep == Some(false) {
            Some(false)
        } else {
            None
        }
    }
}

pub(super) struct Observation {
    pub(super) sweep: u64,
    pub(super) start_ms: u64,
    pub(super) horizon_ms: u64,
    pub(super) need: u64,
    pub(super) matured_count: usize,
    pub(super) matured_bytes: u64,
    actual_evicted_count: usize,
    actual_evicted_bytes: u64,
    pub(super) candidates_complete: bool,
    pub(super) sweep_complete: bool,
    pub(super) rows: BTreeMap<u64, Row>,
}

impl Observation {
    pub(super) fn in_window(&self, now: u64) -> bool {
        now >= self.start_ms && now - self.start_ms <= self.horizon_ms
    }

    pub(super) fn lookup(&mut self, id: Identity, now: u64, made: bool) {
        if !self.in_window(now) { return; }
        if let Some(row) = self.rows.get_mut(&id.resource)
            && !row.released
            && (row.id == id || made)
        {
            row.reuse.get_or_insert((now, Some(id.revision)));
        }
    }

    fn lookup_miss(&mut self, resource: u64, now: u64) {
        if !self.in_window(now) { return; }
        if let Some(row) = self.rows.get_mut(&resource) && !row.released {
            row.reuse.get_or_insert((now, None));
        }
    }

    fn invalidate(&mut self, id: Identity, now: u64, released: bool) {
        if !self.in_window(now) { return; }
        if let Some(row) = self.rows.get_mut(&id.resource) {
            if released {
                row.released = true;
            } else if row.id == id {
                row.remapped = true;
            }
        }
    }

    fn json(&self, complete: bool) -> String {
        fn boolean(value: Option<bool>) -> &'static str {
            match value { Some(true) => "true", Some(false) => "false", None => "null" }
        }
        let mut out = format!(
            "{{\"sweep\":{},\"horizon_complete\":{},\"candidates_complete\":{},\"start_ms\":{},\"horizon_ms\":{},\"need_bytes\":{},\"matured_count\":{},\"matured_bytes\":{},\"actual_evicted_count\":{},\"actual_evicted_bytes\":{},\"reuse_metric\":\"lookup_or_make\",\"candidates\":[",
            self.sweep, complete, self.candidates_complete, self.start_ms, self.horizon_ms, self.need, self.matured_count,
            self.matured_bytes, self.actual_evicted_count, self.actual_evicted_bytes,
        );
        for (i, row) in self.rows.values().enumerate() {
            if i != 0 { out.push(','); }
            let id = row.id;
            let _ = write!(out,
                "{{\"id\":\"{}.{}\",\"bytes\":{},\"evicted\":{},\"reused\":{},\"eligible\":{},\"incoming_dependency\":{},\"dependency_after_sweep\":{},\"released\":{},\"remapped\":{},\"uncertain\":{}",
                id.resource, id.revision, row.bytes, row.evicted, boolean(row.reused(complete)), boolean(row.eligible),
                boolean(row.incoming_dependency), boolean(row.dependency_after_sweep), row.released, row.remapped, row.uncertain,
            );
            if let Some((at, revision)) = row.reuse {
                let _ = write!(out, ",\"reuse_at_ms\":{}", at);
                if let Some(revision) = revision {
                    let _ = write!(out, ",\"reuse_revision\":{}", revision);
                } else {
                    out.push_str(",\"reuse_revision\":null");
                }
            }
            out.push('}');
        }
        out.push_str("]}\n");
        out
    }
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn wants_identity(evict_observe: bool, state_contract: bool) -> bool {
    evict_observe || state_contract
}

#[cfg(windows)]
mod runtime {
    use super::*;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

    struct Config {
        path: PathBuf,
        sweep: Option<u64>,
        horizon_ms: u64,
        max_candidates: usize,
    }

    fn config() -> Option<&'static Config> {
        static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
        CONFIG.get_or_init(|| {
            let path = PathBuf::from(std::env::var_os("VICTORY_METAL_TEX_EVICT_OBSERVE")?);
            if let Err(error) = victory_core::ensure_outside_repo(&path) {
                tracing::warn!(%error, "Metal: texture observation path refused");
                return None;
            }
            let number = |name| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
            Some(Config {
                path,
                sweep: number("VICTORY_METAL_TEX_EVICT_OBSERVE_SWEEP").filter(|&n| n != 0),
                horizon_ms: number("VICTORY_METAL_TEX_EVICT_OBSERVE_HORIZON_MS")
                    .unwrap_or(crate::backend::metal_tex_evict::FAST_BACK_MS).clamp(1, 60_000),
                max_candidates: number("VICTORY_METAL_TEX_EVICT_OBSERVE_MAX_CANDIDATES")
                    .unwrap_or(65_536).clamp(1, 65_536) as usize,
            })
        }).as_ref()
    }

    pub(crate) fn next_identity() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        if super::wants_identity(
            config().is_some(),
            crate::backend::metal_state_contract::enabled() || crate::backend::metal_deps_census::enabled(),
        ) {
            NEXT.fetch_add(1, Relaxed)
        } else {
            0
        }
    }

    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static STOPPING: AtomicBool = AtomicBool::new(false);
    static CLAIMED: AtomicBool = AtomicBool::new(false);
    static OBSERVATION: Mutex<Option<Observation>> = Mutex::new(None);

    pub(in crate::backend) fn active() -> bool {
        ACTIVE.load(Acquire)
    }

    pub(in crate::backend) fn wants_sweep(sweep: u64) -> bool {
        !CLAIMED.load(Relaxed) && !STOPPING.load(Acquire)
            && config().is_some_and(|c| c.sweep.is_none_or(|selected| selected == sweep))
    }

    pub(in crate::backend) fn claim(sweep: u64, matured: usize, matured_bytes: u64, need: u64) -> Option<Observation> {
        let config = config()?;
        if STOPPING.load(Acquire) || !config.sweep.map_or(matured != 0, |selected| selected == sweep)
            || CLAIMED.swap(true, Relaxed)
        {
            return None;
        }
        Some(Observation {
            sweep, start_ms: crate::backend::metal_tex_evict::now_ms(),
            horizon_ms: config.horizon_ms, need, matured_count: matured, matured_bytes,
            actual_evicted_count: 0, actual_evicted_bytes: 0,
            candidates_complete: matured <= config.max_candidates,
            sweep_complete: false,
            rows: BTreeMap::new(),
        })
    }

    pub(in crate::backend) fn limit() -> usize {
        config().map_or(0, |c| c.max_candidates)
    }

    // The caller holds the texture cache lock while installing the rows.
    pub(in crate::backend) fn install(observation: Observation) {
        let mut state = OBSERVATION.lock().unwrap_or_else(|e| e.into_inner());
        if STOPPING.load(Acquire) { return; }
        *state = Some(observation);
        ACTIVE.store(true, Release);
    }

    pub(in crate::backend) fn update(f: impl FnOnce(&mut Observation)) {
        if active() {
            let mut state = OBSERVATION.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(observation) = state.as_mut() {
                f(observation);
            }
        }
    }

    pub(in crate::backend) fn lookup(id: Identity, made: bool) {
        update(|observation| observation.lookup(id, crate::backend::metal_tex_evict::now_ms(), made));
    }

    pub(in crate::backend) fn lookup_miss(resource: u64) {
        update(|o| o.lookup_miss(resource, crate::backend::metal_tex_evict::now_ms()));
    }

    pub(in crate::backend) fn invalidate(id: Identity, released: bool) {
        update(|observation| observation.invalidate(id, crate::backend::metal_tex_evict::now_ms(), released));
    }

    pub(crate) fn release_resource(resource: u64) {
        invalidate(Identity { resource, revision: 0 }, true);
    }

    pub(in crate::backend) fn complete_sweep(count: usize, bytes: u64) {
        update(|o| {
            o.actual_evicted_count = count;
            o.actual_evicted_bytes = bytes;
            o.sweep_complete = true;
        });
        if STOPPING.load(Acquire) { finish(true); }
    }

    pub(in crate::backend) fn finish(shutdown: bool) {
        if shutdown { STOPPING.store(true, Release); }
        if !active() { return; }
        let mut state = OBSERVATION.lock().unwrap_or_else(|e| e.into_inner());
        let Some(observation) = state.as_ref() else { return; };
        if !observation.sweep_complete { return; }
        let now = crate::backend::metal_tex_evict::now_ms();
        // A renderer boundary past the full window is evidence of completion.
        if !shutdown && now.saturating_sub(observation.start_ms) <= observation.horizon_ms { return; }
        let complete = !STOPPING.load(Acquire);
        let observation = state.take().expect("observing");
        ACTIVE.store(false, Release);
        drop(state);
        let Some(config) = config() else { return; };
        let result = std::fs::OpenOptions::new().write(true).create_new(true).open(&config.path)
            .and_then(|mut file| std::io::Write::write_all(&mut file, observation.json(complete).as_bytes()));
        match result {
            Ok(()) => tracing::info!(path = %config.path.display(), sweep = observation.sweep, "Metal: texture sweep observation saved"),
            Err(error) => tracing::warn!(path = %config.path.display(), %error, "Metal: texture sweep observation write failed"),
        }
    }
}

#[cfg(windows)]
pub(super) use runtime::{active, claim, complete_sweep, finish, install, invalidate, limit, lookup, lookup_miss, update, wants_sweep};
#[cfg(windows)]
pub(crate) use runtime::{next_identity, release_resource};

#[cfg(test)]
mod tests {
    use super::*;

    fn observation() -> Observation {
        let rows = (1..=5).map(|resource| {
            let id = Identity { resource, revision: 1 };
            (resource, Row::new(id, resource as usize, 1024))
        }).collect();
        Observation { sweep: 2, start_ms: 100, horizon_ms: 20, need: 1024, matured_count: 5, matured_bytes: 5120, actual_evicted_count: 0, actual_evicted_bytes: 0, candidates_complete: true, sweep_complete: true, rows }
    }

    #[test]
    fn observed_lookup_or_make_requires_the_same_resource_lifetime() {
        let mut o = observation();
        let id = |resource, revision| Identity { resource, revision };
        o.lookup(id(1, 1), 110, false);
        o.rows.get_mut(&2).unwrap().evicted = true;
        o.lookup(id(2, 2), 120, true);
        o.lookup(id(3, 2), 110, false);
        o.lookup(id(4, 1), 121, false);
        o.lookup(id(99, 1), 110, true);
        assert_eq!(o.rows[&1].reused(true), Some(true));
        assert_eq!(o.rows[&2].reused(true), Some(true));
        assert_eq!(o.rows[&3].reused(true), Some(false));
        assert_eq!(o.rows[&4].reused(true), Some(false));
        assert_eq!(o.rows[&5].reused(false), None);
    }

    #[test]
    fn passive_residency_is_not_demand_and_dependencies_censor_negatives() {
        let mut o = observation();
        assert!(o.sweep_complete);
        assert_eq!(o.rows[&1].key, 1);
        assert!(o.rows[&1].needs_dependency_check());
        o.rows.get_mut(&2).unwrap().note_dependency(true);
        o.rows.get_mut(&3).unwrap().note_dependency(false);
        o.rows.get_mut(&4).unwrap().uncertain = true;
        o.lookup_miss(5, 120);
        assert_eq!(o.rows[&1].reused(true), Some(false));
        for resource in 2..=4 {
            assert_eq!(o.rows[&resource].reused(true), None);
            assert!(!o.rows[&resource].needs_dependency_check());
        }
        assert_eq!(o.rows[&5].reused(true), Some(true));
        assert!(o.json(true).contains("\"reuse_revision\":null"));
    }

    #[test]
    fn release_remap_and_incomplete_windows_censor_unobserved_returns() {
        let mut o = observation();
        let id = |resource| Identity { resource, revision: 1 };
        o.invalidate(id(1), 110, true);
        o.lookup(id(1), 111, true);
        o.invalidate(id(2), 110, false);
        o.lookup(id(3), 109, false);
        o.invalidate(id(3), 110, true);
        o.candidates_complete = false;
        assert_eq!(o.rows[&1].reused(true), None);
        assert_eq!(o.rows[&2].reused(true), None);
        assert_eq!(o.rows[&3].reused(false), Some(true));
        assert_eq!(o.rows[&4].reused(false), None);
        let json = o.json(false);
        assert!(json.contains("\"horizon_complete\":false,\"candidates_complete\":false"));
        assert!(json.contains("\"id\":\"1.1\",\"bytes\":1024,\"evicted\":false,\"reused\":null,\"eligible\":null"));
    }

    #[test]
    fn state_contract_arms_texture_identities_without_evict_observation() {
        assert!(!wants_identity(false, false));
        assert!(wants_identity(true, false));
        assert!(wants_identity(false, true));
        assert!(wants_identity(true, true));
    }
}
