//! `VICTORY_METAL_WARM_BINDINGS` (on by default, `0` turns it off): what the first draw or dispatch with a
//! shader makes on the title's recording thread is made earlier, on workers
//! of its own, when the title creates a pipeline with that shader. That is
//! the shader's default translation and its heap accesses
//! ([`crate::draw::warm_metal_bindings`]: the native program decoded, built
//! into IR, structured and its resources tracked, kept by the shader and
//! never on disk).
//!
//! In the first 3D frame of the FHD route (8 s, about 1,200 pipelines bound
//! for the first time), a pipeline whose pixel shader still lacked its
//! default translation held the recording thread for 2 ms of translation and
//! 10 to 14 ms after it. The time grows with the container: 22 ms past
//! 32 KB. Those pipelines add up to about 3.5 s of the frame
//! (`gpu-floor/LOAD-TIME.md`). Both results are kept by the shader in a
//! `OnceLock`, so whichever thread makes one first, every later use reads
//! the same value. The switch changes when and on which thread they are
//! made, not what they are.
//!
//! Only shaders of the previous run's manifest (`used-pipelines.manifest`)
//! are warmed: those are the ones a run binds. On a first run the manifest
//! is empty and nothing is queued. Unset or `0`: nothing is queued, as
//! before.

use std::collections::{HashSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use crate::pipeline::Shader;

use super::metal_manifest::UsedShaders;

/// Workers of the switch. They run below normal priority, like the shader
/// workers, so the title's own threads come first.
const WORKERS: usize = 3;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_WARM_BINDINGS").ok().as_deref());
        if on {
            tracing::info!(
                workers = WORKERS,
                "Metal: manifest shaders get their translation and heap accesses when the title creates a pipeline, \
                 off the recording threads (VICTORY_METAL_WARM_BINDINGS)"
            );
        }
        on
    })
}

/// On when unset, empty, `1` or `on`; any other value (`0`, `off`) turns it off.
fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1" | "on"))
}

#[cfg(test)]
#[test]
fn warm_bindings_are_on_unless_turned_off() {
    for value in [None, Some(""), Some("1"), Some("on"), Some(" 1 ")] {
        assert!(parse(value), "{value:?}");
    }
    for value in [Some("0"), Some("off"), Some(" 0 "), Some("2")] {
        assert!(!parse(value), "{value:?}");
    }
}

#[derive(Default)]
struct Queue {
    /// Shaders queued once, by the shared container's address (shaders are
    /// never let go, `pipeline::SHADERS`).
    seen: HashSet<usize>,
    jobs: VecDeque<Arc<Shader>>,
    started: bool,
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
static WORK: Condvar = Condvar::new();
static WARMED: AtomicU64 = AtomicU64::new(0);
static WARM_US: AtomicU64 = AtomicU64::new(0);

/// At the title's creation of a pipeline: queues its shaders that the
/// previous run bound.
pub(super) fn queue(used: &UsedShaders, shaders: &[Arc<Shader>]) {
    let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let queue = guard.get_or_insert_with(Queue::default);
    let before = queue.jobs.len();
    for shader in shaders {
        if used.is_manifest_shader(shader.stage, &shader.hash)
            && queue.seen.insert(Arc::as_ptr(shader) as usize)
        {
            queue.jobs.push_back(Arc::clone(shader));
        }
    }
    if queue.jobs.len() == before {
        return;
    }
    if !queue.started {
        queue.started = true;
        for index in 0..WORKERS {
            if let Err(error) = std::thread::Builder::new()
                .name(format!("metal-bind-warm-{index}"))
                .spawn(worker)
            {
                tracing::warn!(%error, "Metal bindings warm worker could not start");
            }
        }
    }
    WORK.notify_all();
}

fn worker() {
    victory_metal::thread_qos::own_thread_start();
    super::metal_pso_worker::lower_worker_priority();
    loop {
        let shader = {
            let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(shader) = guard.as_mut().and_then(|queue| queue.jobs.pop_front()) {
                    break shader;
                }
                guard = WORK.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };
        if super::metal_shutdown::requested() {
            return;
        }
        let start = Instant::now();
        // A shader whose analysis panics panics on the recording thread too,
        // as before the switch: the lock is left unset for it.
        if catch_unwind(AssertUnwindSafe(|| crate::draw::warm_metal_bindings(&shader))).is_err() {
            tracing::warn!(stage = shader.stage, hash = %shader.hash, "Metal bindings warm-up panicked");
        }
        let elapsed = start.elapsed().as_micros() as u64;
        let us = WARM_US.fetch_add(elapsed, Ordering::Relaxed) + elapsed;
        let warmed = WARMED.fetch_add(1, Ordering::Relaxed) + 1;
        if warmed.is_power_of_two() {
            tracing::info!(warmed, warm_ms = us / 1000, "Metal bindings warmed off the recording threads");
        }
    }
}
