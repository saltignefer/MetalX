//! Per-thread time in the free-run window (`VICTORY_FREE_RUN_THREADS=1`
//! with `VICTORY_METAL_NULL_SUBMIT_FROM_3D`): how long each thread spends in
//! our code (by [`Cat`], the title's D3D12 and xmem calls) and blocked in
//! the title's own waits (Win32 waits, sleeps, critical sections, SRW locks,
//! bound to timing wrappers by `victory-hle` only with this switch), and
//! which thread set the handle a long wait ended on.
//!
//! At each title `PresentX` in the window the presenting thread's split and
//! the sums over all threads go into a `free-run threads` line. Every
//! [`SUMMARY_EVERY`] window frames, `free-run thread` lines give each busy
//! thread's split per frame since the settle frames, `free-run edge` lines
//! the longest waiter → setter pairs, and `free-run forced` lines the
//! addresses of memory waits the null sink let through. The thread lines
//! also carry the record sub-laps sampled one record in [`RECORD_SAMPLE`]
//! (`record_sub`, sampled time only) and the misses of a descriptor heap's
//! `pending` lock (`pending_lock_contended`).
//!
//! Edges count settled window frames only: the window's opening and each
//! present take what came before. A wait that ends on a handle set once
//! inside it (each handle keeps its last two sets) gives a hop, its wake time
//! minus the set time; with more sets in it (a semaphore released in a burst)
//! the wake is ambiguous and gives none. `free-run hop` lines give each
//! edge's hop histogram and ambiguous wakes. The `path` field of `free-run
//! threads` walks back from the present, no further than the previous one:
//! the presenting thread's last blocking wait, then, on the thread whose set
//! ended it, that thread's last blocking wait before the set, [`PATH_DEPTH`]
//! steps at most, `lost` where a thread kept no wait that early ([`RECENT`]);
//! `free-run path` lines count the frames of each chain.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

/// Where a thread's time went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cat {
    /// `PresentX`.
    Present = 0,
    /// `ExecuteCommandLists`.
    Execute,
    /// Recording a draw or dispatch for Metal.
    Record,
    /// `CopyPageMappingsBatchX` (tiled heap page mappings).
    PageMap,
    /// `XMemMapPhysicalPages`, `XMemMapPhysicalPagesScatter`.
    XmemMap,
    /// Other xmem calls: virtual and physical allocation, free, the title's allocator hooks.
    XmemOther,
    /// Resource and placed view creation.
    Resource,
    /// The title's `WaitForSingleObject(Ex)` and `WaitForMultipleObjects`.
    Wait,
    /// The title's `Sleep`.
    Sleep,
    /// The title's `EnterCriticalSection`.
    Crit,
    /// The title's `AcquireSRWLockExclusive`.
    Srw,
    /// Mirroring descriptor writes (`copy_simple`, `copy_descriptors`,
    /// `create_*view`) into a shader-visible heap.
    Descriptor,
    /// `ResourceBarrier`.
    Barrier,
    /// Closing a command list.
    Close,
}

pub(crate) const CATS: usize = 14;
const NAMES: [&str; CATS] = ["present", "execute", "record", "page_map", "xmem_map", "xmem_other", "resource", "wait", "sleep", "crit", "srw",
    "descriptor", "barrier", "close"];
/// The title's waits; every other category is our code.
const WAITS: std::ops::RangeInclusive<usize> = Cat::Wait as usize..=Cat::Srw as usize;

/// A part of recording a draw or dispatch, timed one record in [`RECORD_SAMPLE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordLap {
    /// `metal_pack_stage`.
    Pack,
    /// `bind_metal_heaps` and the ambient resolve.
    Bind,
    /// The shader's write, slot and depth image metadata.
    Meta,
    /// Pushing the op.
    Push,
}

const RECORD_LAPS: usize = 4;
const RECORD_LAP_NAMES: [&str; RECORD_LAPS] = ["pack", "bind", "meta", "push"];
pub const RECORD_SAMPLE: u32 = 16;
/// Slots past the categories: the record laps, then the contended locks (a count).
const SLOTS: usize = CATS + RECORD_LAPS + 1;
const CONTENDED: usize = CATS + RECORD_LAPS;
/// Waits shorter than this are not traced to the thread that ended them.
const EDGE_MIN_NS: u64 = 200_000;
/// Waits shorter than this did not block: they are no step of a path.
const PATH_MIN_NS: u64 = 10_000;
/// Steps of a frame's path; blocking waits each thread keeps for it.
const PATH_DEPTH: usize = 3;
const RECENT: usize = 64;
/// Upper bounds (us) of the hop histogram's buckets; the last one is open.
const HOP_BOUNDS_US: [u64; 7] = [5, 10, 20, 40, 80, 160, 320];
const HOPS: usize = HOP_BOUNDS_US.len() + 1;
const SUMMARY_EVERY: u64 = 120;

/// Whether per-thread time is kept.
pub fn enabled() -> bool {
    #[cfg(test)]
    if tests::ON_HERE.with(std::cell::Cell::get) { return true; }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::enabled() && std::env::var_os("VICTORY_FREE_RUN_THREADS").is_some_and(|v| v == "1");
        if on { tracing::info!("free run: per-thread time in our calls and the title's waits (VICTORY_FREE_RUN_THREADS=1)"); }
        on
    })
}

struct Stats {
    tid: u32,
    ns: [AtomicU64; SLOTS],
    n: [AtomicU64; SLOTS],
    /// The last [`RECENT`] blocking waits, oldest first.
    recent: Mutex<VecDeque<Finished>>,
}

static THREADS: Mutex<Vec<Arc<Stats>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Stats> = {
        let stats = Arc::new(Stats { tid: thread_id(), ns: Default::default(), n: Default::default(), recent: Mutex::default() });
        THREADS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&stats));
        stats
    };
}

#[cfg(windows)]
fn thread_id() -> u32 {
    // SAFETY: no arguments.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn thread_id() -> u32 {
    thread_local! { static ID: u32 = { static NEXT: AtomicU64 = AtomicU64::new(1); NEXT.fetch_add(1, Ordering::Relaxed) as u32 }; }
    ID.with(|id| *id)
}

fn add(slot: usize, ns: u64) {
    // A thread being torn down has no stats left: its time is dropped.
    let _ = MINE.try_with(|stats| {
        stats.ns[slot].fetch_add(ns, Ordering::Relaxed);
        stats.n[slot].fetch_add(1, Ordering::Relaxed);
    });
}

thread_local! {
    /// Inside a [`Timed`]: a nested one is inert, so no time counts twice
    /// (a placed view's descriptor mirror inside its `resource`).
    static TIMING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static RECORDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Times this thread's stay in `cat` until it drops; inert while off or
/// inside another one.
#[must_use]
pub struct Timed(Option<(Cat, Instant)>);

impl Timed {
    /// Whether this one times (the switch is on and it is not nested).
    pub fn on(&self) -> bool {
        self.0.is_some()
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some((cat, start)) = self.0 {
            add(cat as usize, start.elapsed().as_nanos() as u64);
            TIMING.with(|timing| timing.set(false));
        }
    }
}

pub fn timed(cat: Cat) -> Timed {
    timed_if(enabled(), cat)
}

fn timed_if(on: bool, cat: Cat) -> Timed {
    if !on || TIMING.with(|timing| timing.replace(true)) {
        return Timed(None);
    }
    Timed(Some((cat, Instant::now())))
}

/// The [`RecordLap`]s of one record in [`RECORD_SAMPLE`]; inert while off
/// and between samples.
pub struct RecordLaps(Option<Instant>);

pub fn record_laps() -> RecordLaps {
    record_laps_if(enabled())
}

fn record_laps_if(on: bool) -> RecordLaps {
    if !on {
        return RecordLaps(None);
    }
    let n = RECORDS.with(|records| records.replace(records.get().wrapping_add(1)));
    RecordLaps(n.is_multiple_of(RECORD_SAMPLE).then(Instant::now))
}

impl RecordLaps {
    /// Charges the time since the last lap to `lap`.
    pub fn lap(&mut self, lap: RecordLap) {
        if let Some(since) = self.0 {
            let now = Instant::now();
            add(CATS + lap as usize, now.saturating_duration_since(since).as_nanos() as u64);
            self.0 = Some(now);
        }
    }

    /// Leaves the time since the last lap uncharged.
    pub fn skip(&mut self) {
        if self.0.is_some() {
            self.0 = Some(Instant::now());
        }
    }
}

/// `lock` on a descriptor heap's `pending` set; `timing`: count a busy
/// first try (the [`Timed`] of the call is on). Off, the plain lock.
pub fn pending_lock<T>(lock: &Mutex<T>, timing: bool) -> std::sync::MutexGuard<'_, T> {
    lock_noting_busy(lock, timing, || {
        let _ = MINE.try_with(|stats| stats.n[CONTENDED].fetch_add(1, Ordering::Relaxed));
    })
}

fn lock_noting_busy<T>(lock: &Mutex<T>, try_first: bool, busy: impl FnOnce()) -> std::sync::MutexGuard<'_, T> {
    if try_first {
        match lock.try_lock() {
            Ok(guard) => return guard,
            Err(std::sync::TryLockError::Poisoned(e)) => return e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => busy(),
        }
    }
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

/// A title wait that began at `start` has ended on `handle` (`None`: none,
/// or not known).
pub fn waited(cat: Cat, start: Instant, handle: Option<usize>) {
    let now = Instant::now();
    add(cat as usize, ns_between(start, now));
    let _ = MINE.try_with(|stats| record_wait(&LINKS, &stats.recent, stats.tid, cat, (start, now), handle));
}

fn ns_between(from: Instant, to: Instant) -> u64 {
    to.saturating_duration_since(from).as_nanos() as u64
}

/// What [`waited`] keeps of `waiter`'s wait over `span`: its edge and hop in
/// `links`, and in `recent` the wait if it blocked.
fn record_wait(links: &Mutex<Links>, recent: &Mutex<VecDeque<Finished>>, waiter: u32, cat: Cat, span: (Instant, Instant), handle: Option<usize>) {
    let ns = ns_between(span.0, span.1);
    let ended = handle.map_or(Ended::Unknown, |handle| links.lock().unwrap_or_else(|e| e.into_inner()).wait(waiter, handle, ns, span));
    if ns < PATH_MIN_NS { return; }
    let mut recent = recent.lock().unwrap_or_else(|e| e.into_inner());
    if recent.len() == RECENT { recent.pop_front(); }
    recent.push_back(Finished { end: span.1, ns, cat, ended });
}

/// The title sets an event or releases a semaphore.
pub fn note_set(handle: usize) {
    if !enabled() { return; }
    LINKS.lock().unwrap_or_else(|e| e.into_inner()).set(handle, thread_id(), Instant::now());
}

/// The window opens: edges and hops from before it are dropped.
pub(crate) fn window_open() {
    if !enabled() { return; }
    LINKS.lock().unwrap_or_else(|e| e.into_inner()).open();
}

/// What waits on handles ended on: waiter → setter, since the last present.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Edge {
    /// Waits of at least [`EDGE_MIN_NS`]: their ns and count.
    ns: u64,
    waits: u64,
    /// Hops by [`HOP_BOUNDS_US`] bucket, and their ns.
    hops: [u64; HOPS],
    hop_ns: u64,
    /// Wakes more than one set may have caused: no hop.
    ambiguous: u64,
}

type Edges = HashMap<(u32, u32), Edge>;

/// The last two sets of a handle: thread and time.
#[derive(Clone, Copy, Debug)]
struct Sets {
    last: (u32, Instant),
    before: Option<(u32, Instant)>,
}

/// Which set ended a wait on a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ended {
    /// No hooked set falls in the wait.
    Unknown,
    /// One set falls in it, and the one before it does not: its thread and time.
    By(u32, Instant),
    /// More than one set may fall in it (a semaphore released in a burst).
    Ambiguous,
}

impl Sets {
    /// The set that ended a wait over `(start, wake)`, and the thread its
    /// edge names (the last set by the wake, else the last set; 0: none).
    fn ended(sets: Option<Sets>, (start, wake): (Instant, Instant)) -> (Ended, u32) {
        let Some(sets) = sets else { return (Ended::Unknown, 0) };
        let within = |&(_, at): &(u32, Instant)| start <= at && at <= wake;
        let (tid, at) = sets.last;
        if within(&sets.last) {
            let ended = if sets.before.is_some_and(|(_, before)| before >= start) { Ended::Ambiguous } else { Ended::By(tid, at) };
            return (ended, tid);
        }
        match sets.before {
            // Set again after the wake, before it was noted: the set before
            // may have woken it, or an older one; set twice, the one that
            // woke it is gone.
            Some(before) if at > wake && within(&before) => (Ended::Ambiguous, before.0),
            Some(before) if at > wake && before.1 > wake => (Ended::Ambiguous, tid),
            Some(before) if at > wake => (Ended::Unknown, before.0),
            _ => (Ended::Unknown, tid),
        }
    }
}

#[derive(Default)]
struct Links {
    /// The threads that last set or released each handle, and when.
    setters: HashMap<usize, Sets>,
    /// (waiter, setter or 0) since the last present.
    pending: Edges,
}

impl Links {
    fn set(&mut self, handle: usize, tid: u32, at: Instant) {
        let before = self.setters.get(&handle).map(|sets| sets.last);
        self.setters.insert(handle, Sets { last: (tid, at), before });
    }

    /// `waiter`'s wait of `ns` over `span` (start, wake) ended on `handle`: which set ended it.
    fn wait(&mut self, waiter: u32, handle: usize, ns: u64, span: (Instant, Instant)) -> Ended {
        let (ended, setter) = Sets::ended(self.setters.get(&handle).copied(), span);
        let hop = match ended { Ended::By(_, at) => Some(ns_between(at, span.1)), _ => None };
        self.note(waiter, setter, ns, hop, ended == Ended::Ambiguous);
        ended
    }

    fn note(&mut self, waiter: u32, setter: u32, ns: u64, hop: Option<u64>, ambiguous: bool) {
        if ns < EDGE_MIN_NS && hop.is_none() && !ambiguous { return; }
        let edge = self.pending.entry((waiter, setter)).or_default();
        if ns >= EDGE_MIN_NS {
            edge.ns += ns;
            edge.waits += 1;
        }
        if let Some(hop) = hop {
            edge.hops[hop_bucket(hop)] += 1;
            edge.hop_ns += hop;
        }
        edge.ambiguous += u64::from(ambiguous);
    }

    fn open(&mut self) {
        self.pending.clear();
    }

    /// The edges since the last take.
    fn take(&mut self) -> Edges {
        std::mem::take(&mut self.pending)
    }
}

static LINKS: LazyLock<Mutex<Links>> = LazyLock::new(Mutex::default);

fn hop_bucket(ns: u64) -> usize {
    HOP_BOUNDS_US.iter().position(|&bound| ns < bound * 1000).unwrap_or(HOP_BOUNDS_US.len())
}

/// A blocking wait (at least [`PATH_MIN_NS`]) that ended at `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Finished {
    end: Instant,
    ns: u64,
    cat: Cat,
    ended: Ended,
}

/// A thread's last blocking wait for a path step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lookup {
    Found(Finished),
    /// None ended in the bounds.
    None,
    /// None kept: the [`RECENT`] kept waits all ended later, older ones were dropped.
    Lost,
}

/// The last wait in `recent` that ended in `[floor, at]`.
fn last_wait(recent: &VecDeque<Finished>, floor: Option<Instant>, at: Instant) -> Lookup {
    match recent.iter().rev().find(|wait| wait.end <= at) {
        Some(wait) if floor.is_none_or(|floor| wait.end >= floor) => Lookup::Found(*wait),
        Some(_) => Lookup::None,
        None if recent.len() == RECENT => Lookup::Lost,
        None => Lookup::None,
    }
}

/// One step of a frame's path: `tid` waited `wait_ns` in `cat`, then ran
/// `run_ns` until the present or the set the step before waited on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    tid: u32,
    cat: Cat,
    wait_ns: u64,
    run_ns: u64,
    /// How the wait ended, and its hop when one set ended it.
    ended: Ended,
    hop_ns: Option<u64>,
}

/// A frame's path; `lost`: it stopped on a thread whose kept waits all ended too late.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Path {
    steps: Vec<Step>,
    lost: bool,
}

impl Path {
    /// The threads along it, the setter past the last step, then `lost`.
    fn chain(&self) -> String {
        let mut chain: Vec<String> = self.steps.iter().map(|step| step.tid.to_string()).collect();
        if let Some(Step { ended: Ended::By(setter, _), .. }) = self.steps.last() { chain.push(setter.to_string()); }
        if self.lost { chain.push("lost".into()); }
        chain.join("<")
    }

    /// `tid/cat/wait_us/run_us/setter/hop_us` per step, `<` between, then
    /// `lost`; setter 0 and hop `-`: not known, `?`: more than one set.
    fn text(&self) -> String {
        let mut parts: Vec<String> = self.steps.iter().map(|step| {
            let (setter, hop) = match step.ended {
                Ended::By(setter, _) => (setter, step.hop_ns.map_or("-".into(), |ns| (ns / 1000).to_string())),
                Ended::Unknown => (0, "-".into()),
                Ended::Ambiguous => (0, "?".into()),
            };
            format!("{}/{}/{}/{}/{setter}/{hop}", step.tid, NAMES[step.cat as usize], step.wait_ns / 1000, step.run_ns / 1000)
        }).collect();
        if self.lost { parts.push("lost".into()); }
        if parts.is_empty() { "-".into() } else { parts.join("<") }
    }
}

/// The path back from `tid` at `at`: `lookup(tid, at)` gives a thread's
/// last blocking wait that ended by `at`.
fn critical_path(mut tid: u32, mut at: Instant, lookup: impl Fn(u32, Instant) -> Lookup) -> Path {
    let mut path = Path { steps: Vec::with_capacity(PATH_DEPTH), lost: false };
    while path.steps.len() < PATH_DEPTH {
        let wait = match lookup(tid, at) {
            Lookup::Found(wait) => wait,
            Lookup::None => break,
            Lookup::Lost => { path.lost = true; break; }
        };
        let set = match wait.ended { Ended::By(setter, set_at) => Some((setter, set_at)), _ => None };
        path.steps.push(Step {
            tid, cat: wait.cat, wait_ns: wait.ns, run_ns: ns_between(wait.end, at), ended: wait.ended,
            hop_ns: set.map(|(_, set_at)| ns_between(set_at, wait.end)),
        });
        let Some(next) = set else { break };
        (tid, at) = next;
    }
    path
}

/// The presenting thread `me`'s path at `now` over the threads' kept waits,
/// none before `floor` (the previous present). A reused thread id reads its newest thread.
fn frame_path(stats: &[Arc<Stats>], me: u32, now: Instant, floor: Option<Instant>) -> Path {
    critical_path(me, now, |tid, at| stats.iter().rev().find(|s| s.tid == tid)
        .map_or(Lookup::None, |s| last_wait(&s.recent.lock().unwrap_or_else(|e| e.into_inner()), floor, at)))
}

/// Addresses of memory waits the null sink let through, and their count.
static FORCED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

pub(crate) fn note_forced(address: usize, wait: &dyn std::fmt::Debug) {
    let mut forced = FORCED.lock().unwrap_or_else(|e| e.into_inner());
    let map = forced.get_or_insert_with(HashMap::new);
    let first = !map.contains_key(&address);
    *map.entry(address).or_insert(0) += 1;
    if first && map.len() <= 16 {
        tracing::info!(address = format_args!("{address:#x}"), ?wait, "free-run forced: a memory wait let through (first time for this address)");
    }
}

type ThreadTimes = Vec<(u32, [u64; SLOTS], [u64; SLOTS])>;

#[derive(Default)]
struct Totals {
    frames: u64,
    threads: HashMap<u32, ([u64; SLOTS], [u64; SLOTS])>,
    edges: Edges,
    /// Each path's chain → frames, hop ns and run ns along it.
    paths: HashMap<String, (u64, u64, u64)>,
}

impl Totals {
    /// A window frame ends with `edges` and `path`; only a `settled` one
    /// counts. Returns `settled`.
    fn close_frame(&mut self, edges: Edges, path: &Path, settled: bool) -> bool {
        if !settled { return false; }
        self.frames += 1;
        for (key, edge) in edges {
            let sum = self.edges.entry(key).or_default();
            sum.ns += edge.ns;
            sum.waits += edge.waits;
            for (sum, n) in sum.hops.iter_mut().zip(edge.hops) { *sum += n; }
            sum.hop_ns += edge.hop_ns;
            sum.ambiguous += edge.ambiguous;
        }
        if !path.steps.is_empty() || path.lost {
            let sum = self.paths.entry(path.chain()).or_default();
            sum.0 += 1;
            sum.1 += path.steps.iter().filter_map(|step| step.hop_ns).sum::<u64>();
            sum.2 += path.steps.iter().map(|step| step.run_ns).sum::<u64>();
        }
        true
    }

    /// The edges with waits of at least [`EDGE_MIN_NS`], longest first:
    /// waiter, setter, ms and waits per frame, waits.
    fn edge_rows(&self) -> Vec<(u32, u32, String, String, u64)> {
        let frames = self.frames.max(1) as f64;
        let mut edges: Vec<_> = self.edges.iter().filter(|(_, edge)| edge.waits != 0).collect();
        edges.sort_by_key(|(key, edge)| (std::cmp::Reverse(edge.ns), **key));
        edges.into_iter().take(16).map(|(&(waiter, setter), edge)| (waiter, setter,
            format!("{:.2}", edge.ns as f64 / 1e6 / frames), format!("{:.1}", edge.waits as f64 / frames), edge.waits)).collect()
    }

    /// The edges with hops or ambiguous wakes, most hops first: waiter,
    /// setter, hops per frame, mean hop us, histogram, ambiguous wakes per frame.
    fn hop_rows(&self) -> Vec<(u32, u32, String, String, String, String)> {
        let frames = self.frames.max(1) as f64;
        let mut hops: Vec<_> = self.edges.iter().filter(|(_, edge)| edge.hops.iter().any(|&n| n != 0) || edge.ambiguous != 0).collect();
        hops.sort_by_key(|(key, edge)| (std::cmp::Reverse(edge.hops.iter().sum::<u64>()), **key));
        hops.into_iter().take(16).map(|(&(waiter, setter), edge)| {
            let count = edge.hops.iter().sum::<u64>();
            let mean = if count == 0 { "-".into() } else { format!("{:.1}", edge.hop_ns as f64 / 1e3 / count as f64) };
            (waiter, setter, format!("{:.1}", count as f64 / frames), mean, hop_histogram(&edge.hops), format!("{:.1}", edge.ambiguous as f64 / frames))
        }).collect()
    }

    /// The most frequent chains: chain, frames, share, hop and run us per path frame.
    fn path_rows(&self) -> Vec<(String, u64, String, String, String)> {
        let frames = self.frames.max(1) as f64;
        let mut paths: Vec<_> = self.paths.iter().collect();
        paths.sort_by_key(|(chain, (n, _, _))| (std::cmp::Reverse(*n), *chain));
        paths.into_iter().take(8).map(|(chain, &(n, hop_ns, run_ns))| (chain.clone(), n, format!("{:.2}", n as f64 / frames),
            format!("{:.1}", hop_ns as f64 / 1e3 / n as f64), format!("{:.1}", run_ns as f64 / 1e3 / n as f64))).collect()
    }
}

/// `<bound:count` per hop bucket with hops, `bound+` for the open one.
fn hop_histogram(hops: &[u64; HOPS]) -> String {
    let parts: Vec<String> = (0..HOPS).filter(|&i| hops[i] != 0).map(|i| match HOP_BOUNDS_US.get(i) {
        Some(bound) => format!("<{bound}:{}", hops[i]),
        None => format!("{}+:{}", HOP_BOUNDS_US[HOPS - 2], hops[i]),
    }).collect();
    if parts.is_empty() { "-".into() } else { parts.join(",") }
}

static TOTALS: Mutex<Option<Totals>> = Mutex::new(None);

/// Ends a window frame: the edges since the last present, `path` and the
/// threads' times count when `settled`. Returns `settled`.
fn close_present(links: &Mutex<Links>, totals: &mut Totals, path: &Path, threads: ThreadTimes, settled: bool) -> bool {
    let edges = links.lock().unwrap_or_else(|e| e.into_inner()).take();
    if !totals.close_frame(edges, path, settled) { return false; }
    for (tid, ns, n) in threads {
        let entry = totals.threads.entry(tid).or_insert(([0; SLOTS], [0; SLOTS]));
        for i in 0..SLOTS { entry.0[i] += ns[i]; entry.1[i] += n[i]; }
    }
    true
}

/// At the title's `PresentX` of `frame` in the window: `interval_ns` since
/// the last one; `settled`: past the settle frames.
pub(crate) fn frame(frame: u64, window_frame: u64, interval_ns: u64, settled: bool) {
    if !enabled() { return; }
    let now = Instant::now();
    super::xmem::frame(frame, window_frame, settled);
    let me = thread_id();
    let stats = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    let threads: ThreadTimes = stats.iter()
        .map(|s| (s.tid,
            std::array::from_fn(|i| s.ns[i].swap(0, Ordering::Relaxed)),
            std::array::from_fn(|i| s.n[i].swap(0, Ordering::Relaxed))))
        .collect();
    let path = frame_path(&stats, me, now, now.checked_sub(std::time::Duration::from_nanos(interval_ns)));
    drop(stats);
    let mut all = [0u64; CATS];
    let mut mine = [0u64; CATS];
    let mut active = 0;
    for (tid, ns, _) in &threads {
        if ns[..CATS].iter().any(|&v| v != 0) { active += 1; }
        for i in 0..CATS { all[i] += ns[i]; }
        if *tid == me { mine.copy_from_slice(&ns[..CATS]); }
    }
    let us = |v: u64| v / 1000;
    let (ours, waits) = ours_and_waits(&mine);
    tracing::info!(
        frame, window_frame, present_tid = me, interval_us = us(interval_ns),
        me_ours_us = us(ours), me_waits_us = us(waits),
        me_rest_us = us(interval_ns.saturating_sub(ours + waits)),
        me = %split(&mine), all = %split(&all), active_threads = active, path = %path.text(),
        "free-run threads"
    );
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let totals = totals.get_or_insert_with(Totals::default);
    if !close_present(&LINKS, totals, &path, threads, settled) { return; }
    if window_frame.is_multiple_of(SUMMARY_EVERY) { summary(frame, totals); }
}

/// Our time and the title's waits among the categories `ns`.
fn ours_and_waits(ns: &[u64]) -> (u64, u64) {
    (0..CATS).fold((0, 0), |(ours, waits), i| if WAITS.contains(&i) { (ours, waits + ns[i]) } else { (ours + ns[i], waits) })
}

/// The sampled record laps' `name:ms/calls` per frame, as one field.
fn record_sub(ns: &[u64; SLOTS], n: &[u64; SLOTS], frames: f64) -> String {
    let parts: Vec<String> = (0..RECORD_LAPS).filter(|&i| n[CATS + i] != 0)
        .map(|i| format!("{}:{:.3}ms/{:.0}", RECORD_LAP_NAMES[i], ns[CATS + i] as f64 / 1e6 / frames, n[CATS + i] as f64 / frames)).collect();
    if parts.is_empty() { "-".into() } else { parts.join(",") }
}

/// `name=us` for each category with time, as one field.
fn split(ns: &[u64; CATS]) -> String {
    let parts: Vec<String> = (0..CATS).filter(|&i| ns[i] >= 1000).map(|i| format!("{}:{}", NAMES[i], ns[i] / 1000)).collect();
    if parts.is_empty() { "-".into() } else { parts.join(",") }
}

fn summary(frame: u64, totals: &Totals) {
    let frames = totals.frames.max(1) as f64;
    let per_frame = |ns: u64| ns as f64 / 1e6 / frames;
    let mut threads: Vec<_> = totals.threads.iter().collect();
    threads.sort_by_key(|(_, (ns, _))| std::cmp::Reverse(ns.iter().sum::<u64>()));
    for (tid, (ns, n)) in threads.into_iter().filter(|(_, (ns, _))| per_frame(ns[..CATS].iter().sum()) >= 0.5).take(40) {
        let (ours, waits) = ours_and_waits(ns);
        let cats: Vec<String> = (0..CATS).filter(|&i| ns[i] != 0)
            .map(|i| format!("{}:{:.2}ms/{:.0}", NAMES[i], per_frame(ns[i]), n[i] as f64 / frames)).collect();
        tracing::info!(frame, frames = totals.frames, tid, ours_ms = format!("{:.2}", per_frame(ours)),
            waits_ms = format!("{:.2}", per_frame(waits)), split = %cats.join(","),
            record_sub = %record_sub(ns, n, frames), record_sample = RECORD_SAMPLE,
            pending_lock_contended = format!("{:.1}", n[CONTENDED] as f64 / frames),
            "free-run thread (per window frame since the settle frames: ms and calls; record_sub: sampled records only)");
    }
    for (waiter, setter, ms_per_frame, waits_per_frame, waits) in totals.edge_rows() {
        tracing::info!(frame, waiter, setter, ms_per_frame, waits, waits_per_frame,
            "free-run edge (waits of 0.2 ms or more in the window frames since the settle frames; setter 0: unknown)");
    }
    for (waiter, setter, hops_per_frame, mean_us, us, ambiguous_per_frame) in totals.hop_rows() {
        tracing::info!(frame, waiter, setter, hops_per_frame, mean_us, us, ambiguous_per_frame,
            "free-run hop (wake minus the one set that ended the wait, setter -> waiter, per window frame since the settle frames; \
             ambiguous: more than one set may have)");
    }
    for (chain, frames, share, hop_us, run_us) in totals.path_rows() {
        tracing::info!(frame, chain, frames, share, hop_us, run_us,
            "free-run path (presenting thread <- the setters of the last blocking waits; lost: past the kept waits; per path frame: hops and runs along it)");
    }
    let forced = FORCED.lock().unwrap_or_else(|e| e.into_inner());
    let mut forced: Vec<_> = forced.iter().flat_map(|m| m.iter()).collect();
    forced.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
    let top: Vec<String> = forced.iter().take(12).map(|(at, count)| format!("{at:#x}:{count}")).collect();
    tracing::info!(frame, addresses = forced.len(), top = %top.join(","), "free-run forced (memory waits let through, by address, since the start)");
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The telemetry is on for this thread (the test process sets no switch).
        pub(super) static ON_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn split_names_categories_with_a_microsecond_or_more() {
        let mut ns = [0u64; CATS];
        assert_eq!(split(&ns), "-");
        ns[Cat::Record as usize] = 2_500;
        ns[Cat::Crit as usize] = 999;
        ns[Cat::Wait as usize] = 7_000_000;
        assert_eq!(split(&ns), "record:2,wait:7000");
    }

    #[test]
    fn names_match_categories() {
        assert_eq!(NAMES[Cat::Srw as usize], "srw");
        assert_eq!(NAMES[*WAITS.start()], "wait");
        assert_eq!(NAMES[Cat::Descriptor as usize], "descriptor");
        assert_eq!(NAMES[Cat::Barrier as usize], "barrier");
        assert_eq!(Cat::Close as usize + 1, CATS);
        assert_eq!(RECORD_LAP_NAMES[RecordLap::Push as usize], "push");
        assert_eq!(RecordLap::Push as usize + 1, RECORD_LAPS);
    }

    #[test]
    fn new_categories_count_as_ours() {
        let mut ns = [0u64; SLOTS];
        ns[Cat::Record as usize] = 1;
        ns[Cat::Wait as usize] = 10;
        ns[Cat::Srw as usize] = 20;
        ns[Cat::Descriptor as usize] = 100;
        ns[Cat::Barrier as usize] = 200;
        ns[Cat::Close as usize] = 400;
        ns[CATS + RecordLap::Pack as usize] = 5000;
        assert_eq!(ours_and_waits(&ns), (701, 30), "record laps are inside record");
        let mut cats = [0u64; CATS];
        cats[Cat::Descriptor as usize] = 3000;
        assert_eq!(split(&cats), "descriptor:3");
    }

    #[test]
    fn line_has_record_sub_per_frame() {
        let (mut ns, mut n) = ([0u64; SLOTS], [0u64; SLOTS]);
        assert_eq!(record_sub(&ns, &n, 2.0), "-");
        ns[CATS + RecordLap::Pack as usize] = 3_000_000;
        n[CATS + RecordLap::Pack as usize] = 4;
        n[CATS + RecordLap::Push as usize] = 2;
        assert_eq!(record_sub(&ns, &n, 2.0), "pack:1.500ms/2,push:0.000ms/1");
    }

    #[test]
    fn pending_lock_counts_only_a_busy_first_try() {
        let lock = Mutex::new(0u32);
        let busy = std::sync::atomic::AtomicU32::new(0);
        let note = || { busy.fetch_add(1, Ordering::SeqCst); };
        *lock_noting_busy(&lock, false, note) += 1;
        *lock_noting_busy(&lock, true, note) += 1;
        assert_eq!(busy.load(Ordering::SeqCst), 0, "a free lock is no miss");
        std::thread::scope(|scope| {
            let held = lock.lock().unwrap();
            scope.spawn(|| *lock_noting_busy(&lock, true, note) += 1);
            while busy.load(Ordering::SeqCst) == 0 { std::thread::yield_now(); }
            drop(held);
        });
        assert_eq!(busy.load(Ordering::SeqCst), 1);
        assert_eq!(*lock.lock().unwrap(), 3, "a miss still takes the lock");
    }

    #[test]
    fn a_nested_timed_is_inert() {
        assert!(!timed_if(false, Cat::Descriptor).on());
        let outer = timed_if(true, Cat::Resource);
        assert!(outer.on());
        assert!(!timed_if(true, Cat::Descriptor).on());
        drop(outer);
        assert!(timed_if(true, Cat::Descriptor).on());
    }

    #[test]
    fn edges_from_before_the_window_stay_out_of_the_summary() {
        let (mut links, mut totals) = (Links::default(), Totals::default());
        // Load: a minute of waits before the window opens (its first
        // frame is settled when SETTLE is 0).
        links.note(7, 9, 60_000_000_000, None, false);
        links.open();
        for _ in 0..2 {
            links.note(7, 9, 1_000_000, None, false);
            links.note(7, 9, 1_000_000, None, false);
            links.note(7, 0, 100_000, None, false);
            assert!(totals.close_frame(links.take(), &Path::default(), true));
        }
        // A settle frame: its waits are dropped too.
        links.note(7, 9, 5_000_000, None, false);
        assert!(!totals.close_frame(links.take(), &Path::default(), false));
        assert_eq!(totals.frames, 2);
        assert_eq!(totals.edge_rows(), vec![(7, 9, "2.00".to_string(), "2.0".to_string(), 4)], "a short wait is no edge");
    }

    fn us(n: u64) -> std::time::Duration {
        std::time::Duration::from_micros(n)
    }

    #[test]
    fn a_wake_pairs_with_the_one_set_inside_its_wait() {
        let mut links = Links::default();
        let start = Instant::now() + us(1_000_000);
        // A set a second before the wait: stale, the set after it ended the wait.
        links.set(0x40, 5, start - us(1_000_000));
        links.set(0x40, 9, start + us(100));
        assert_eq!(links.setters[&0x40].before.map(|(tid, _)| tid), Some(5));
        assert_eq!(links.wait(7, 0x40, 118_000, (start, start + us(118))), Ended::By(9, start + us(100)));
        // Set before the wait began: no hop, the edge still names its setter.
        let later = start + us(5_000_000);
        assert_eq!(links.wait(7, 0x40, 1_000_000, (later, later + us(1_000))), Ended::Unknown);
        // Short and stale: nothing at all.
        assert_eq!(links.wait(8, 0x40, 1_000, (later, later + us(1))), Ended::Unknown);
        links.note(7, 9, 300_000, Some(500_000), false);
        let edges = links.take();
        let edge = edges[&(7, 9)];
        assert_eq!((edge.waits, edge.ns, edge.hop_ns, edge.ambiguous), (2, 1_300_000, 518_000, 0));
        assert_eq!(hop_histogram(&edge.hops), "<20:1,320+:1");
        assert!(!edges.contains_key(&(8, 9)));
        assert_eq!((hop_bucket(4_999), hop_bucket(5_000), hop_bucket(320_000)), (0, 1, HOPS - 1));
        assert!(links.take().is_empty());
    }

    #[test]
    fn a_second_set_inside_the_wait_makes_the_wake_ambiguous() {
        let mut links = Links::default();
        let start = Instant::now();
        let wake = start + us(140);
        links.set(0x40, 9, start + us(100));
        links.set(0x40, 11, start + us(138));
        assert_eq!(links.wait(7, 0x40, 140_000, (start, wake)), Ended::Ambiguous);
        // A stale set, then two inside the wait: the second moves the first back.
        links.set(0x41, 5, start - us(1_000));
        links.set(0x41, 9, start + us(50));
        links.set(0x41, 11, start + us(100));
        assert_eq!(links.wait(7, 0x41, 140_000, (start, wake)), Ended::Ambiguous);
        let edges = links.take();
        assert_eq!(edges.keys().collect::<Vec<_>>(), vec![&(7, 11)]);
        assert_eq!((hop_histogram(&edges[&(7, 11)].hops).as_str(), edges[&(7, 11)].hop_ns, edges[&(7, 11)].ambiguous), ("-", 0, 2));
    }

    #[test]
    fn a_set_after_the_wake_gives_no_zero_hop() {
        let mut links = Links::default();
        let start = Instant::now() + us(1_000_000);
        let wake = start + us(140);
        // The set that woke it, then one before the waiter took the lock.
        links.set(0x40, 9, start + us(100));
        links.set(0x40, 11, wake + us(3));
        assert_eq!(links.wait(7, 0x40, 140_000, (start, wake)), Ended::Ambiguous);
        // Nothing hooked inside the wait: the edge names the last set before the wake.
        links.set(0x50, 5, start - us(1_000_000));
        links.set(0x50, 6, wake + us(3));
        assert_eq!(links.wait(7, 0x50, 300_000, (start, wake)), Ended::Unknown);
        links.set(0x60, 6, wake + us(3));
        assert_eq!(links.wait(8, 0x60, 300_000, (start, wake)), Ended::Unknown);
        // Set twice after the wake: the set that woke it is gone.
        links.set(0x70, 12, start + us(100));
        links.set(0x70, 13, wake + us(3));
        links.set(0x70, 14, wake + us(5));
        assert_eq!(links.wait(9, 0x70, 140_000, (start, wake)), Ended::Ambiguous);
        let edges = links.take();
        assert_eq!((edges[&(7, 9)].hop_ns, edges[&(7, 9)].ambiguous, hop_histogram(&edges[&(7, 9)].hops).as_str()), (0, 1, "-"));
        assert_eq!((edges[&(7, 5)].waits, edges[&(7, 5)].ambiguous), (1, 0));
        assert_eq!(edges[&(8, 6)].waits, 1);
        assert_eq!((edges[&(9, 14)].ambiguous, edges[&(9, 14)].hop_ns), (1, 0));
        assert_eq!(edges.len(), 4, "the late setter 11 names no edge");
    }

    #[test]
    fn settled_frames_add_up_hops_and_ambiguous_wakes() {
        let (mut links, mut totals) = (Links::default(), Totals::default());
        for frame in 0..3 {
            links.note(7, 9, 300_000, Some(18_000), false);
            links.note(7, 9, 1_000, Some(400_000), false);
            links.note(7, 9, 1_000, None, true);
            links.note(7, 11, 1_000, Some(5_000), false);
            links.note(8, 9, 1_000, None, true);
            assert_eq!(totals.close_frame(links.take(), &Path::default(), frame != 1), frame != 1);
        }
        let edge = totals.edges[&(7, 9)];
        assert_eq!((totals.frames, edge.waits, edge.ns, edge.hop_ns, edge.ambiguous), (2, 2, 600_000, 836_000, 2));
        assert_eq!(hop_histogram(&edge.hops), "<20:2,320+:2");
        assert_eq!(totals.edge_rows(), vec![(7, 9, "0.30".to_string(), "1.0".to_string(), 2)], "hop-only edges are no edges");
        let row = |waiter, setter, hops: &str, mean: &str, histogram: &str, ambiguous: &str|
            (waiter, setter, hops.to_string(), mean.to_string(), histogram.to_string(), ambiguous.to_string());
        assert_eq!(totals.hop_rows(), vec![
            row(7, 9, "2.0", "209.0", "<20:2,320+:2", "1.0"),
            row(7, 11, "1.0", "5.0", "<10:2", "0.0"),
            row(8, 9, "0.0", "-", "-", "1.0"),
        ]);
    }

    fn finished(t0: Instant, end: u64, ns: u64, set: Option<(u32, u64)>) -> Finished {
        let ended = set.map_or(Ended::Unknown, |(tid, at)| Ended::By(tid, t0 + us(at)));
        Finished { end: t0 + us(end), ns, cat: Cat::Wait, ended }
    }

    #[test]
    fn waits_keep_blocking_ones_with_the_set_that_ended_them() {
        let (links, recent) = (Mutex::new(Links::default()), Mutex::new(VecDeque::new()));
        let t0 = Instant::now() + us(1_000_000);
        links.lock().unwrap().set(0x40, 9, t0 - us(1_000_000));
        record_wait(&links, &recent, 7, Cat::Wait, (t0, t0 + us(500)), Some(0x40));
        links.lock().unwrap().set(0x40, 9, t0 + us(600));
        record_wait(&links, &recent, 7, Cat::Wait, (t0 + us(550), t0 + us(620)), Some(0x40));
        record_wait(&links, &recent, 7, Cat::Crit, (t0 + us(700), t0 + us(709)), None);
        record_wait(&links, &recent, 7, Cat::Crit, (t0 + us(800), t0 + us(810)), None);
        let kept: Vec<Finished> = recent.lock().unwrap().iter().copied().collect();
        assert_eq!(kept, vec![
            Finished { end: t0 + us(500), ns: 500_000, cat: Cat::Wait, ended: Ended::Unknown },
            Finished { end: t0 + us(620), ns: 70_000, cat: Cat::Wait, ended: Ended::By(9, t0 + us(600)) },
            Finished { end: t0 + us(810), ns: 10_000, cat: Cat::Crit, ended: Ended::Unknown },
        ], "a stale set ends no step; a wait under PATH_MIN_NS is not kept");
        assert_eq!(links.lock().unwrap().take()[&(7, 9)].waits, 1);
        for n in 0..RECENT as u64 {
            record_wait(&links, &recent, 7, Cat::Sleep, (t0 + us(1_000 + n * 100), t0 + us(1_050 + n * 100)), None);
        }
        let recent = recent.lock().unwrap();
        assert_eq!((recent.len(), recent[0].end), (RECENT, t0 + us(1_050)));
    }

    #[test]
    fn a_lookup_takes_the_newest_wait_inside_its_bounds() {
        let t0 = Instant::now();
        let mut recent: VecDeque<Finished> = [100, 200, 300].into_iter().map(|end| finished(t0, end, 50_000, None)).collect();
        let found = |lookup| match lookup { Lookup::Found(wait) => Some(wait.end), _ => None };
        assert_eq!(found(last_wait(&recent, None, t0 + us(250))), Some(t0 + us(200)));
        assert_eq!(last_wait(&recent, None, t0 + us(50)), Lookup::None);
        assert_eq!(last_wait(&recent, Some(t0 + us(210)), t0 + us(250)), Lookup::None, "before the previous present");
        assert_eq!(found(last_wait(&recent, Some(t0 + us(200)), t0 + us(250))), Some(t0 + us(200)));
        recent = (0..RECENT as u64).map(|n| finished(t0, 1_000 + n, 50_000, None)).collect();
        assert_eq!(last_wait(&recent, None, t0 + us(500)), Lookup::Lost);
    }

    #[test]
    fn the_path_walks_back_through_the_setters() {
        let t0 = Instant::now();
        let mut recent: HashMap<u32, VecDeque<Finished>> = HashMap::new();
        recent.insert(308, [finished(t0, 100, 50_000, Some((320, 90))), finished(t0, 27_000, 26_000_000, Some((320, 26_980)))].into());
        // 320's wait that ended after its set is not on the path.
        recent.insert(320, [finished(t0, 20_000, 3_000_000, Some((344, 19_975))), finished(t0, 26_990, 20_000, None)].into());
        let mut ambiguous = finished(t0, 10_000, 400_000, None);
        ambiguous.ended = Ended::Ambiguous;
        recent.insert(344, [ambiguous].into());
        let lookup = |tid: u32, at: Instant| recent.get(&tid).map_or(Lookup::None, |waits| last_wait(waits, None, at));
        let path = critical_path(308, t0 + us(28_000), lookup);
        assert_eq!(path.text(), "308/wait/26000/1000/320/20<320/wait/3000/6980/344/25<344/wait/400/9975/0/?");
        let mut totals = Totals::default();
        assert!(totals.close_frame(Edges::new(), &path, true));
        assert_eq!(totals.paths["308<320<344"], (1, 45_000, 17_955_000));
        assert_eq!(totals.path_rows(), vec![("308<320<344".to_string(), 1, "1.00".to_string(), "45.0".to_string(), "17955.0".to_string())]);
        assert_eq!(critical_path(308, t0 + us(50), lookup), Path::default());
        assert_eq!(Path::default().text(), "-");
    }

    #[test]
    fn a_long_chain_stops_at_the_depth_bound_and_names_the_next_setter() {
        let t0 = Instant::now();
        // Thread n waited until 1000 - 100 n, set by thread n + 1 five us before.
        let lookup = |tid: u32, before: Instant| {
            let end = 1000 - 100 * u64::from(tid);
            let wait = finished(t0, end, 50_000, Some((tid + 1, end - 5)));
            if wait.end <= before { Lookup::Found(wait) } else { Lookup::None }
        };
        let path = critical_path(1, t0 + us(950), lookup);
        assert_eq!(path.steps.iter().map(|step| step.tid).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(path.chain(), "1<2<3<4");
    }

    #[test]
    fn a_path_past_the_kept_waits_says_lost() {
        let t0 = Instant::now();
        let lookup = |tid: u32, _: Instant| if tid == 1 { Lookup::Found(finished(t0, 100, 50_000, Some((2, 90)))) } else { Lookup::Lost };
        let path = critical_path(1, t0 + us(200), lookup);
        assert_eq!((path.text().as_str(), path.chain().as_str()), ("1/wait/50/100/2/10<lost", "1<2<lost"));
        let mut totals = Totals::default();
        assert!(totals.close_frame(Edges::new(), &critical_path(1, t0, |_, _| Lookup::Lost), true));
        assert_eq!(totals.paths["lost"].0, 1);
    }

    #[test]
    fn a_reused_thread_id_reads_its_newest_thread() {
        let t0 = Instant::now();
        let stats = |waits: Vec<Finished>| Arc::new(Stats { tid: 5, ns: Default::default(), n: Default::default(), recent: Mutex::new(waits.into()) });
        let threads = [stats(vec![finished(t0, 100, 50_000, None)]), stats(vec![finished(t0, 200, 70_000, None)])];
        assert_eq!(frame_path(&threads, 5, t0 + us(300), None).text(), "5/wait/70/100/0/-");
        assert_eq!(frame_path(&threads, 5, t0 + us(300), Some(t0 + us(250))), Path::default());
    }

    type Job = Box<dyn FnOnce() + Send>;

    /// A thread the telemetry is on for.
    struct Worker(std::sync::mpsc::Sender<Job>);

    impl Worker {
        fn spawn() -> Self {
            let (tx, rx) = std::sync::mpsc::channel::<Job>();
            std::thread::spawn(move || {
                ON_HERE.with(|on| on.set(true));
                for job in rx { job() }
            });
            Self(tx)
        }

        fn run<R: Send + 'static>(&self, f: impl FnOnce() -> R + Send + 'static) -> R {
            let (tx, rx) = std::sync::mpsc::channel();
            self.0.send(Box::new(move || { let _ = tx.send(f()); })).unwrap();
            rx.recv().unwrap()
        }
    }

    /// The events this thread logs, as `message key=value...` lines.
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<String>>>);

    struct Line(String);

    impl tracing::field::Visit for Line {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            use std::fmt::Write;
            if field.name() == "message" {
                self.0.insert_str(0, &format!("{value:?}"));
            } else {
                let _ = write!(self.0, " {}={value:?}", field.name());
            }
        }
    }

    impl tracing::Subscriber for Capture {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool { true }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id { tracing::span::Id::from_u64(1) }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut line = Line(String::new());
            event.record(&mut line);
            self.0.lock().unwrap().push(line.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// `key`'s value in a captured line, quotes trimmed.
    fn field<'a>(line: &'a str, key: &str) -> &'a str {
        let at = line.find(&format!(" {key}=")).unwrap_or_else(|| panic!("{key} in {line}")) + key.len() + 2;
        line[at..].split(' ').next().unwrap().trim_matches('"')
    }

    /// The only test that drives the process-wide state, on threads that
    /// have the telemetry on.
    #[test]
    fn a_window_of_real_threads_counts_its_settled_frames() {
        const MAIN: usize = 0x7e57_0010;
        const SIDE: usize = 0x7e57_0020;
        ON_HERE.with(|on| on.set(true));
        let (b, c) = (std::sync::Arc::new(Worker::spawn()), std::sync::Arc::new(Worker::spawn()));
        let (me, tb, tc) = (thread_id(), b.run(thread_id), c.run(thread_id));
        // c sleeps 300 us and sets SIDE; b's 2 ms wait ends on it; b sets
        // MAIN, which ends this thread's wait of `main`.
        // The last frame's sets end before the next one's waits begin.
        let one_frame = |main: Option<std::time::Duration>| {
            std::thread::sleep(us(2_500));
            c.run(|| waited(Cat::Sleep, Instant::now() - us(300), None));
            let side = std::sync::Arc::clone(&c);
            b.run(move || {
                let start = Instant::now() - us(2_000);
                side.run(|| note_set(SIDE));
                waited(Cat::Wait, start, Some(SIDE));
            });
            let Some(main) = main else { return };
            let start = Instant::now() - main;
            b.run(|| note_set(MAIN));
            waited(Cat::Wait, start, Some(MAIN));
        };
        one_frame(Some(us(5_000_000)));
        window_open();
        let capture = Capture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let mut last = Instant::now();
            for window_frame in 1..=SUMMARY_EVERY {
                // The last frame's present does not wait: its path stops at the previous present.
                one_frame((window_frame < SUMMARY_EVERY).then_some(us(1_000)));
                let interval = std::mem::replace(&mut last, Instant::now()).elapsed();
                frame(1000 + window_frame, window_frame, interval.as_nanos() as u64, window_frame > super::super::SETTLE);
            }
        });
        let totals = TOTALS.lock().unwrap();
        let totals = totals.as_ref().unwrap();
        let settled = SUMMARY_EVERY - super::super::SETTLE;
        assert_eq!(totals.frames, settled);
        let edge = totals.edge_rows().into_iter().find(|row| row.0 == me).unwrap();
        assert_eq!((edge.1, edge.3.as_str(), edge.4), (tb, "1.0", settled - 1), "{edge:?}");
        let ms: f64 = edge.2.parse().unwrap();
        assert!((0.99..1.5).contains(&ms), "one 1 ms wait a frame, the 5 s before the window left out: {edge:?}");
        for (waiter, setter) in [(me, tb), (tb, tc)] {
            let hops = totals.hop_rows().into_iter().find(|row| (row.0, row.1) == (waiter, setter)).unwrap();
            assert_eq!((hops.2.as_str(), hops.5.as_str()), ("1.0", "0.0"), "{hops:?}");
        }
        let paths: Vec<_> = totals.paths.iter().map(|(chain, (n, _, _))| (chain.clone(), *n)).collect();
        assert_eq!(paths, vec![(format!("{me}<{tb}<{tc}"), settled - 1)]);
        assert!(totals.threads.contains_key(&tc));
        // The lines: one per present with the path last, the summary's edge and hop lines.
        let lines = capture.0.lock().unwrap();
        let of = |message: &str| lines.iter().filter(|line| line.starts_with(message)).collect::<Vec<_>>();
        let presents = of("free-run threads");
        assert_eq!(presents.len(), SUMMARY_EVERY as usize);
        let settled_line = presents[SUMMARY_EVERY as usize - 2];
        assert!(settled_line.ends_with(&format!(" path={}", field(settled_line, "path"))), "{settled_line}");
        let path = field(settled_line, "path");
        assert_eq!(path.split('<').map(|step| step.split('/').next().unwrap().parse::<u32>().unwrap()).collect::<Vec<_>>(), vec![me, tb, tc], "{path}");
        assert_eq!(field(presents[SUMMARY_EVERY as usize - 1], "path"), "-");
        let edge = of("free-run edge").into_iter().find(|line| field(line, "waiter") == me.to_string()).expect("the summary's edge line");
        assert_eq!((field(edge, "setter"), field(edge, "waits")), (tb.to_string().as_str(), (settled - 1).to_string().as_str()), "{edge}");
        assert!(edge.ends_with(&format!(" waits_per_frame=\"{}\"", field(edge, "waits_per_frame"))), "{edge}");
        let hop = of("free-run hop").into_iter().find(|line| field(line, "waiter") == me.to_string()).expect("the summary's hop line");
        assert_eq!((field(hop, "setter"), field(hop, "hops_per_frame"), field(hop, "ambiguous_per_frame")), (tb.to_string().as_str(), "1.0", "0.0"), "{hop}");
        assert_eq!(of("free-run path").len(), 1);
    }

    #[test]
    fn record_laps_sample_one_record_in_sixteen() {
        assert!(record_laps_if(false).0.is_none());
        let sampled = (0..RECORD_SAMPLE * 4).filter(|_| record_laps_if(true).0.is_some()).count();
        assert_eq!(sampled, 4);
    }
}
