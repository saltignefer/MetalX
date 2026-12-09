//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, ready reads started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: status entries and fence signals wait for every earlier
//! request on their queue. Status entries report the first failure (in
//! queue order) since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use victory_formats::bcpack::{self, Tables};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::dstorage_policy::{Held, half_submits, submits_itself, write_while_list_changes};
use super::xasync::{E_INVALIDARG, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const E_DSTORAGE_INVALID_QUEUE_CAPACITY: HRESULT = 0x8924_0003_u32 as i32;
const E_DSTORAGE_END_OF_FILE: HRESULT = 0x8924_0007_u32 as i32;
const E_DSTORAGE_UNSUPPORTED_OPTIONS: HRESULT = 0x8924_000C_u32 as i32;
const E_DSTORAGE_IOBUFFER_TOO_SMALL: HRESULT = 0x8924_000F_u32 as i32;
const E_DSTORAGE_INVALID_QUEUE_PRIORITY: HRESULT = 0x8924_0013_u32 as i32;
const E_DSTORAGE_DECOMPRESSION_ERROR: HRESULT = 0x8924_0030_u32 as i32;
const E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR: HRESULT = 0x8924_0032_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File { file });
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if !(2..=0x2000).contains(&desc.capacity) {
        return E_DSTORAGE_INVALID_QUEUE_CAPACITY;
    }
    if !(-1..=2).contains(&desc.priority) {
        return E_DSTORAGE_INVALID_QUEUE_PRIORITY;
    }
    if desc.capacity < 0x80 {
        tracing::debug!(capacity = desc.capacity, "dstorage: small console queue");
    }
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

/// The title asks for 32 MiB. A higher floor lets more workers read
/// compressed chunks at the same time.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let staging = u64::from(size).max(staging_floor());
    tracing::info!(requested = size, staging, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        let mut lanes = scheduler.lock();
        if staging > lanes.staging && std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        lanes.staging = staging;
    }
    S_OK
}

fn staging_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        parse_staging_floor(std::env::var("VICTORY_DSTORAGE_STAGING_MB").ok().as_deref())
    })
}

fn parse_staging_floor(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .and_then(|mib| mib.checked_mul(MIB))
        .unwrap_or(256 * MIB)
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request or signal finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
const MIB: u64 = 1 << 20;
/// The console's default staging buffer.
const STAGING: u64 = 32 * MIB;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    since: Option<std::time::Instant>,
    /// Whether a half-full queue submits itself
    /// ([`super::dstorage_policy::half_submits`]).
    half_submits: bool,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Physical-page reads deferred by a half-full auto-submit.
    held_reads: Vec<(u64, Read)>,
    /// Submitted reads and completions, by sequence number.
    reads: VecDeque<(u64, Read)>,
    completions: VecDeque<(u64, Completion)>,
    running: BTreeSet<u64>,
    signaling: bool,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Read,
    staging: u64,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    asked.map_or(processors, |n| n.clamp(1, 64))
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING.max(staging_floor()),
                    starved: false,
                    clock: [0; 3],
                    now: 0,
                    lane_now: [0; 3],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    since: None,
                    half_submits: half_submits(std::env::var_os("VICTORY_DSTORAGE_HALF").as_deref()),
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let workers = worker_count(
            std::env::var("VICTORY_DSTORAGE_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse().ok()),
            std::thread::available_parallelism().map_or(4, |n| n.get()),
        );
        let below = std::env::var("VICTORY_DSTORAGE_PRIORITY").is_ok_and(|v| v.trim() == "below");
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(move || {
                        if below {
                            use windows_sys::Win32::System::Threading::{
                                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                            };
                            // SAFETY: this pseudo-handle names the calling thread.
                            unsafe {
                                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)
                            };
                        }
                        work(scheduler)
                    })
                    .is_ok()
            })
            .count();
        let half = scheduler.lock().half_submits;
        tracing::info!(workers = started, below, half_submits = half, "dstorage: workers");
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A worker: signals ready fences or runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        if let Some((id, signal)) = lanes.take_signal() {
            // Signal can run GPU work. Keep it outside the scheduler lock.
            drop(lanes);
            signal.run();
            lanes = scheduler.lock();
            if let Some(lane) = lanes.lanes.get_mut(&id) {
                lane.signaling = false;
                lane.flush_statuses();
            }
            scheduler.finished.notify_all();
            continue;
        }
        let Some(job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        let started = std::time::Instant::now();
        let result = execute(&job.request);
        lanes = scheduler.lock();
        lanes.count(&job, started);
        lanes.finish(job, result);
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers = format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any).
    fn start(&mut self) -> Option<Job> {
        let busy = || self.lanes.iter().filter(|(_, l)| !l.reads.is_empty());
        let (_, class) = busy().map(|(_, l)| (self.clock[l.class], l.class)).min()?;
        let (_, _, id) = busy()
            .filter(|(_, l)| l.class == class)
            .filter_map(|(&id, l)| Some((l.clock, l.reads.front()?.0, id)))
            .min()?;
        let lane = self.lanes.get_mut(&id)?;
        let (_, request) = lane.reads.front()?;
        let staging = staging_bytes(request);
        if self.staged > 0 && self.staged + staging > self.staging {
            self.starved = true;
            self.refused += 1;
            return None;
        }
        let (seq, request) = lane.reads.pop_front()?;
        lane.running.insert(seq);
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            staging,
        })
    }

    fn finish(&mut self, job: Job, result: Result<(), HRESULT>) {
        let Job { lane, seq, request, staging } = job;
        drop(request);
        self.staged -= staging;
        if let Some(lane) = self.lanes.get_mut(&lane) {
            lane.running.remove(&seq);
            if let Err(hr) = result {
                lane.failures.insert(seq, hr);
            }
            lane.flush_statuses();
        }
    }

    fn take_signal(&mut self) -> Option<(u64, FenceSignal)> {
        self.lanes.iter_mut().find_map(|(&id, lane)| {
            let Some((seq, Completion::Signal(_))) = lane.completions.front() else {
                return None;
            };
            if !lane.completion_ready(*seq) {
                return None;
            }
            let Some((_, Completion::Signal(signal))) = lane.completions.pop_front() else {
                unreachable!();
            };
            lane.signaling = true;
            Some((id, signal))
        })
    }

    /// Enqueues a command once there is space. Returns true on auto-submit
    /// (only with [`Lanes::half_submits`]).
    fn enqueue(&mut self, id: u64, command: Command) -> bool {
        let Some(lane) = self.lanes.get_mut(&id) else {
            return false;
        };
        let capacity = lane.capacity;
        lane.unsubmitted.push(command);
        if !self.half_submits || lane.unsubmitted.len() < (capacity / 2).max(1) {
            return false;
        }
        self.submit_as(id, false);
        static AUTO_SUBMITS: AtomicU64 = AtomicU64::new(0);
        let count = AUTO_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            let held = self.lanes[&id].held_reads.len();
            tracing::info!(count, capacity, held, "dstorage: half-full queue auto-submitted");
        }
        true
    }

    /// Moves a queue's enqueued commands to the workers.
    fn submit(&mut self, id: u64) {
        self.submit_as(id, true);
    }

    /// A half-full auto-submit leaves physical-page reads for the title's
    /// Submit, when the title has replaced any stale page numbers. A fence
    /// signal releases the reads held before it: the title may wait on the
    /// fence without calling Submit, and must see their data once it fires.
    fn submit_as(&mut self, id: u64, release_pages: bool) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let mut released = release_pages && !lane.held_reads.is_empty();
        if release_pages {
            lane.reads.extend(lane.held_reads.drain(..));
        }
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request) if !release_pages && request.options & PAGE_DESTINATION != 0 => {
                    lane.held_reads.push((seq, request));
                }
                Command::Read(request) => lane.reads.push_back((seq, request)),
                Command::Complete(completion) => {
                    if matches!(completion, Completion::Signal(_)) && !lane.held_reads.is_empty() {
                        lane.reads.extend(lane.held_reads.drain(..));
                        released = true;
                    }
                    lane.completions.push_back((seq, completion));
                }
            }
        }
        if released {
            lane.reads.make_contiguous().sort_unstable_by_key(|&(seq, _)| seq);
        }
        lane.flush_statuses();
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            held_reads: Vec::new(),
            reads: VecDeque::new(),
            completions: VecDeque::new(),
            running: BTreeSet::new(),
            signaling: false,
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    /// Commands held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len()
            + self.held_reads.len()
            + self.reads.len()
            + self.completions.len()
            + self.running.len()
            + usize::from(self.signaling)
    }

    /// Whether every earlier command has finished. Only statuses can sit
    /// behind held reads: a signal released the ones before it.
    fn completion_ready(&self, seq: u64) -> bool {
        !self.signaling
            && self.held_reads.first().is_none_or(|&(held, _)| held >= seq)
            && self
                .reads
                .front()
                .is_none_or(|&(waiting, _)| waiting >= seq)
            && self.running.first().is_none_or(|&running| running >= seq)
    }

    fn flush_statuses(&mut self) {
        while let Some((seq, Completion::Status(status))) = self.completions.front() {
            if !self.completion_ready(*seq) {
                return;
            }
            let later = self.failures.split_off(seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
            self.completions.pop_front();
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads and signals already running.
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    let unsubmitted = std::mem::take(&mut lane.unsubmitted);
    let held_reads = std::mem::take(&mut lane.held_reads);
    let reads = std::mem::take(&mut lane.reads);
    let completions = std::mem::take(&mut lane.completions);
    while lanes
        .lanes
        .get(&id)
        .is_some_and(|l| !l.running.is_empty() || l.signaling)
    {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
    drop(lanes);
    drop((unsubmitted, held_reads, reads, completions));
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
const SUPPORTED_OPTIONS: u64 = ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

/// A pending request retains its file object until completion or cancellation.
struct Read {
    request: Request,
    file: Option<NonNull<Instance<File>>>,
}

impl Read {
    fn new(request: Request) -> Self {
        // Unsupported source options must reach execute's error path before
        // interpreting source as a File.
        let file = if request.options & (!SUPPORTED_OPTIONS | MEMORY_SOURCE) == 0 {
            NonNull::new(request.source.cast_mut().cast::<Instance<File>>())
        } else {
            None
        };
        if let Some(file) = file {
            add_ref_instance(file.as_ptr());
        }
        Self { request, file }
    }
}

impl std::ops::Deref for Read {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

impl Drop for Read {
    fn drop(&mut self) {
        if let Some(file) = self.file {
            release(file.as_ptr());
        }
    }
}

enum Command {
    Read(Read),
    Complete(Completion),
}

impl Command {
    fn read(request: Request) -> Self {
        Self::Read(Read::new(request))
    }
}

enum Completion {
    Status(Status),
    Signal(FenceSignal),
}

const FENCE_IID: Guid = Guid::new(
    0x0a75_3dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);
const FENCE_SIGNAL_SLOT: usize = 10;

type ComQuery = unsafe extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT;
type ComRelease = unsafe extern "system" fn(*mut c_void) -> u32;
type ComSignal = unsafe extern "system" fn(*mut c_void, u64) -> HRESULT;

/// A queued signal owns the reference returned by QueryInterface.
struct FenceSignal {
    fence: *mut c_void,
    release: ComRelease,
    signal: ComSignal,
    value: u64,
}

impl FenceSignal {
    fn new(object: *mut c_void, value: u64) -> Option<Self> {
        let [query, _, _] = com_vtable(object)?;
        if !executable(query) {
            return None;
        }
        // SAFETY: the caller's COM interface stays live during this call.
        // Its QueryInterface must supply a retained ID3D12Fence.
        let query = unsafe { std::mem::transmute::<*const c_void, ComQuery>(query) };
        let mut fence = std::ptr::null_mut();
        if unsafe { query(object, &FENCE_IID, &mut fence) } < 0 {
            return None;
        }
        let [_, _, release] = com_vtable(fence)?;
        if !executable(release) {
            return None;
        }
        // SAFETY: slot 2 is IUnknown::Release.
        let release = unsafe { std::mem::transmute::<*const c_void, ComRelease>(release) };
        let signal = com_vtable::<{ FENCE_SIGNAL_SLOT + 1 }>(fence)
            .map_or(std::ptr::null(), |slots| slots[FENCE_SIGNAL_SLOT]);
        if !executable(signal) {
            // SAFETY: release the interface reference acquired above.
            unsafe { release(fence) };
            return None;
        }
        // SAFETY: slot 10 is ID3D12Fence::Signal.
        let signal = unsafe { std::mem::transmute::<*const c_void, ComSignal>(signal) };
        Some(Self {
            fence,
            release,
            signal,
            value,
        })
    }

    fn run(self) {
        // SAFETY: this signal owns a reference to the fence.
        let hr = unsafe { (self.signal)(self.fence, self.value) };
        if hr < 0 {
            tracing::warn!(hr, value = self.value, "dstorage: fence signal failed");
        }
    }
}

impl Drop for FenceSignal {
    fn drop(&mut self) {
        // SAFETY: this releases the owned reference.
        unsafe { (self.release)(self.fence) };
    }
}

fn com_vtable<const N: usize>(object: *mut c_void) -> Option<[*const c_void; N]> {
    if object.is_null() || !object.cast::<usize>().is_aligned() {
        return None;
    }
    let [table] = read_pointer_words(object)?;
    read_pointer_words(table)
}

fn read_pointer_words<const N: usize>(address: *const c_void) -> Option<[*const c_void; N]> {
    let mut words = [std::ptr::null::<c_void>(); N];
    // SAFETY: the OS copies readable memory into our buffer and rejects
    // invalid source addresses without dereferencing them in Rust.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address,
            words.as_mut_ptr().cast(),
            size_of_val(&words),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(words)
}

fn executable(address: *const c_void) -> bool {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: VirtualQuery looks up the address and writes into info.
    let queried = unsafe { victory_core::host_pages::virtual_query(address, &mut info, size_of_val(&info)) };
    queried != 0
        && info.State == MEM_COMMIT
        && info.Protect & PAGE_GUARD == 0
        && matches!(
            info.Protect & 0xff,
            PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    queue(this, Command::read(request));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Complete(Completion::Status(Status { array, index })),
    );
}

extern "system" fn enqueue_signal(this: QueueRef, fence: *mut c_void, value: u64) {
    if let Some(signal) = FenceSignal::new(fence, value) {
        queue(this, Command::Complete(Completion::Signal(signal)));
    }
}

/// Adds a command to the queue; blocks while the queue is full. A queue
/// full of commands nobody submitted submits itself, since nothing else
/// could make room; with `VICTORY_DSTORAGE_HALF=1` a queue also submits
/// itself once half of it is enqueued.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return;
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Enqueue cannot return to the title to call Submit while it waits for space.
        let held = Held {
            unsubmitted: lane.unsubmitted.len(),
            held: lane.held_reads.len(),
            reads: lane.reads.len(),
            running: lane.running.len(),
            signaling: lane.signaling,
        };
        if submits_itself(&held) {
            static SELF_SUBMITS: AtomicU64 = AtomicU64::new(0);
            let count = SELF_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                tracing::warn!(
                    queue = id,
                    count,
                    commands = held.unsubmitted,
                    held_page_reads = held.held,
                    "dstorage: a full queue submits itself before the title's Submit"
                );
            }
            lanes.submit(id);
            scheduler.work.notify_all();
            // Statuses with nothing before them land at once: look again.
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    if lanes.enqueue(id, command) {
        scheduler.work.notify_all();
    }
}

extern "system" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len() + l.held_reads.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads and signals already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request.
fn execute(request: &Request) -> Result<(), HRESULT> {
    #[cfg(test)]
    tests::pause_ordered_signal_read(request);

    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        hr
    };
    if options & !SUPPORTED_OPTIONS != 0 {
        return Err(fail(E_DSTORAGE_UNSUPPORTED_OPTIONS, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_DSTORAGE_IOBUFFER_TOO_SMALL, "source larger than destination"));
        }
        let size = request.source_size as usize;
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_will_write` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        let bounce = victory_gpu::fault_tracking() && options & (PAGE_DESTINATION | MEMORY_SOURCE) == 0;
        return into_destination(request, size, |out| {
            if !bounce {
                return read_into(request, out).map(|()| size);
            }
            let mut data = vec![0; size];
            read_into(request, &mut data)?;
            out.copy_from_slice(&data);
            Ok(size)
        })
        .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    let source = read_source(request).map_err(|hr| fail(hr, "reading the source"))?;
    // The console's order: zlib first, then BCPack.
    let source = if bc != 0 && options & ZLIB != 0 {
        let mut packed = vec![0; request.intermediate_size as usize];
        let n = inflate(&source, &mut packed).map_err(|hr| fail(hr, "zlib"))?;
        drop(source);
        packed.truncate(n);
        Cow::Owned(packed)
    } else {
        source
    };
    into_destination(request, size, |out| match tables {
        Some(tables) => bcpack::decode(bc, &source, out, tables)
            .map(|()| out.len())
            .map_err(|e| fail(E_DSTORAGE_DECOMPRESSION_ERROR, &e.to_string())),
        None => inflate(&source, out)
            .inspect(|&n| short_inflate(request, n, out.len()))
            .map_err(|hr| fail(hr, "zlib")),
    })?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// Counts zlib streams that end short of their destination: the bytes
/// after the stream keep whatever the destination held.
fn short_inflate(request: &Request, written: usize, len: usize) {
    use victory_gpu::zero_census::ZeroCensus;
    static SHORT: ZeroCensus = ZeroCensus::new();
    if written < len
        && let Some(total) = SHORT.note()
    {
        tracing::info!(
            site = "dstorage.inflate_short",
            total,
            written,
            len,
            name = text(request.name),
            "zero census"
        );
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_DSTORAGE_DECOMPRESSION_ERROR)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_DSTORAGE_DECOMPRESSION_ERROR)
        }
    }
}

/// The tables VIctory ships with.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR.get().ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Cow<'static, [u8]>, HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Cow::Borrowed(bytes));
    }
    let mut bytes = vec![0; size];
    read_into(request, &mut bytes)?;
    Ok(Cow::Owned(bytes))
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// How often a read the host refuses is tried again (about 0.25 s in all).
const READ_RETRIES: u32 = 8;

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the queued read retains it.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .file;
    let started = std::time::Instant::now();
    let (mut done, mut tries) = (0, 0);
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        let error = match file.seek_read(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(E_DSTORAGE_END_OF_FILE),
            Ok(n) => {
                done += n;
                continue;
            }
            Err(error) => error,
        };
        // Title memory the GPU side guards again in the moment between our
        // opening it and the kernel's write fails the read (and a busy host
        // can refuse one): opened again and tried again, since the title
        // never learns of a failed read. From AnyXboxX.
        tracing::warn!(
            %error,
            offset = request.offset,
            size = out.len(),
            done,
            tries,
            "dstorage: a read of the file failed"
        );
        if tries == READ_RETRIES {
            break Err(from_win32(&error));
        }
        std::thread::sleep(std::time::Duration::from_millis(1 << tries));
        tries += 1;
        victory_gpu::kernel_will_write(out.as_ptr() as usize + done, out.len() - done);
    };
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        // Opens the guarded blocks and tells the GPU side a placed texture
        // there changes. `fill` writes from user mode (a file read is read
        // beside first, see `execute`), so a block guarded again meanwhile
        // faults into the guard instead of failing the write.
        victory_gpu::kernel_will_write(request.destination as usize, len);
        victory_loader::writelog::note(request.destination as usize, len, victory_loader::writelog::Source::DStorageMemory);
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        let written = fill(out)?;
        super::xmem::virtual_written(request.destination as usize, written);
        return Ok(());
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let list: *const usize = request.destination.cast();
    let n = (offset + len).div_ceil(PAGE);
    // If the list names other pages by the time the data is written, they
    // get it as well (from AnyXboxX).
    write_while_list_changes(
        filled(list, n),
        || read_list(list, n),
        |now| super::xmem::pages_known(now, offset, len),
        |pages| into_pages(request, pages, offset, len, &mut fill),
        |old, now| {
            tracing::warn!(
                list = format_args!("{list:p}"),
                offset,
                len,
                first = format_args!("{:#x}", old.first().copied().unwrap_or(0)),
                first_now = format_args!("{:#x}", now.first().copied().unwrap_or(0)),
                "dstorage: a destination's page list changed during the write; written to its new pages too"
            );
        },
    )
}

/// Runs `fill` on `len` bytes of `pages`, from `offset` into the first.
fn into_pages(
    request: &Request,
    pages: &[usize],
    offset: usize,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(pages, offset, len) {
        let written = fill(window.bytes())?;
        window.completed(written);
        return Ok(());
    }
    let mut data = vec![0; len];
    let n = fill(&mut data)?;
    // A page the title has just made, or a view the host refuses for a moment (commit
    // or address space short while a load maps many at once), can come right a little
    // later: tried again before the request fails (`VICTORY_DSTORAGE_RETRIES`, default 12,
    // about 1.5 s in all).
    static RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let retries = *RETRIES.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_RETRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
    });
    let mut written = super::xmem::write_physical(pages, offset, &data[..n]);
    let mut tries = 0;
    while !written && tries < retries {
        std::thread::sleep(std::time::Duration::from_millis((2u64 << tries.min(6)).min(128)));
        tries += 1;
        written = super::xmem::write_physical(pages, offset, &data[..n]);
    }
    if written {
        if tries > 0 {
            tracing::info!(offset, len, tries, "dstorage: a destination's physical pages written after a retry");
        }
        Ok(())
    } else {
        let known = super::xmem::pages_known(pages, offset, len);
        tracing::warn!(known, last_error = std::io::Error::last_os_error().raw_os_error(), "dstorage: retries used up");
        // Said aloud: the title never reads a request's result
        // (it only polls for completion), so a destination left unwritten
        // is a model or texture that silently holds whatever its pages
        // held before.
        tracing::warn!(
            offset,
            len,
            pages = pages.len(),
            first = format_args!("{:#x}", pages.first().copied().unwrap_or(0)),
            options = format_args!("{:#x}", request.options),
            "dstorage: a destination's physical pages could not be written (unknown page or a host failure); its request fails"
        );
        Err(E_INVALIDARG)
    }
}

/// The `n` page numbers `array` holds now.
fn read_list(array: *const usize, n: usize) -> Vec<usize> {
    // SAFETY: the title passes a page number per 64 KiB of destination
    // and keeps the array until the request completes; it may write it
    // from another thread meanwhile.
    (0..n).map(|i| unsafe { array.add(i).read_volatile() }).collect()
}

/// The page numbers of a destination. The title fills the array after it
/// enqueued the request (a copy taken then holds zeros, or the numbers of
/// the array's last use), so it is read when the request runs; a number
/// that is still zero then is waited for, a tenth of a second at most.
fn filled(array: *const usize, n: usize) -> Vec<usize> {
    static LATE: AtomicU64 = AtomicU64::new(0);
    let read = || read_list(array, n);
    let mut pages = read();
    if !pages.contains(&0) {
        return pages;
    }
    let began = std::time::Instant::now();
    while pages.contains(&0) && began.elapsed() < std::time::Duration::from_millis(100) {
        std::thread::sleep(std::time::Duration::from_millis(2));
        pages = read();
    }
    let late = LATE.fetch_add(1, Ordering::Relaxed) + 1;
    if late <= 8 || late.is_power_of_two() {
        tracing::warn!(
            requests = late,
            pages = n,
            waited_ms = began.elapsed().as_millis() as u64,
            filled = !pages.contains(&0),
            "dstorage: a request ran before its page array was filled"
        );
    }
    pages
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    enqueue_signal as *const (),  // 0x28
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    const ORDERED_SIGNAL_READ: u64 = u64::MAX;
    static READ_GATE: OnceLock<(Sender<()>, Mutex<Receiver<()>>)> = OnceLock::new();

    pub(super) fn pause_ordered_signal_read(request: &Request) {
        if request.tag == ORDERED_SIGNAL_READ
            && let Some((started, resume)) = READ_GATE.get()
            && started.send(()).is_ok()
        {
            let _ = resume.lock().unwrap().recv();
        }
    }

    struct MockFence {
        before: Status,
        signals: Mutex<Vec<(u64, HRESULT)>>,
    }

    extern "system" fn query_mock_fence(
        this: *mut Instance<MockFence>,
        iid: *const Guid,
        out: Out,
    ) -> HRESULT {
        // SAFETY: QueryInterface is called with a valid GUID and out pointer.
        if unsafe { *iid } != FENCE_IID {
            return E_NOINTERFACE;
        }
        add_ref_instance(this);
        put(out, this.cast())
    }

    extern "system" fn signal_mock_fence(this: *const Instance<MockFence>, value: u64) -> HRESULT {
        // SAFETY: the caller holds a reference to the mock fence.
        let mock = &unsafe { &*this }.state;
        let before = mock.before.entry().load(Ordering::Acquire);
        mock.signals.lock().unwrap().push((value, before));
        S_OK
    }

    static MOCK_FENCE_VTABLE: Methods<11> = Methods({
        let mut slots = [std::ptr::null(); 11];
        slots[0] = query_mock_fence as *const ();
        slots[1] = add_ref_instance::<MockFence> as *const ();
        slots[2] = release::<MockFence> as *const ();
        slots[FENCE_SIGNAL_SLOT] = signal_mock_fence as *const ();
        slots
    });

    #[test]
    fn fence_signals_follow_an_async_read_in_queue_order() {
        let (started, read_started) = mpsc::channel();
        let (resume, read_resume) = mpsc::channel();
        READ_GATE.set((started, Mutex::new(read_resume))).unwrap();

        let (_dir, file) = file_with(b"abcdefgh");
        let queue = new_queue(0);
        let array = status_array(2);
        add_ref_instance(array.cast::<Instance<StatusArray>>());
        let fence = Instance::create(
            Object::new("test fence", &MOCK_FENCE_VTABLE),
            MockFence {
                before: Status {
                    array: array.cast(),
                    index: 0,
                },
                signals: Mutex::new(Vec::new()),
            },
        );
        // SAFETY: this test holds the initial reference until the end.
        let mock = unsafe { &*fence.cast::<Instance<MockFence>>() };

        // Keep the destination alive even if a check panics before the read finishes.
        let out = Box::into_raw(Box::new([0u8; 4]));
        let mut read = request(0, out.cast(), 4, file, 2, 4);
        read.tag = ORDERED_SIGNAL_READ;
        enqueue(queue, &read);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        read_started.recv_timeout(Duration::from_secs(10)).unwrap();

        let signal: extern "system" fn(*mut c_void, *mut c_void, u64) = call(queue, 0x28);
        let unreadable = std::ptr::without_provenance_mut(0x1000);
        let bogus_slots = [std::ptr::null::<c_void>(); 3];
        let bogus_table = bogus_slots.as_ptr();
        signal(queue, std::ptr::null_mut(), 1);
        signal(queue, unreadable, 2);
        signal(queue, std::ptr::from_ref(&bogus_table).cast_mut().cast(), 3);
        signal(queue, fence, 0x1234_5678_9abc_def0);
        signal(queue, fence, 42);
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(result(array, 1), E_PENDING);
        assert!(mock.state.signals.lock().unwrap().is_empty());
        let refs_while_pending = mock.refs.load(Ordering::Acquire);
        resume.send(()).unwrap();

        assert_eq!(wait(array, 1), S_OK);
        // SAFETY: the trailing status confirms the write is finished.
        assert_eq!(*unsafe { Box::from_raw(out) }, *b"cdef");
        assert_eq!(
            *mock.state.signals.lock().unwrap(),
            [(0x1234_5678_9abc_def0, S_OK), (42, S_OK)]
        );
        assert_eq!(refs_while_pending, 3);
        assert_eq!(release(fence.cast::<Instance<MockFence>>()), 0);
        release(queue.cast::<Instance<Queue>>());
        release(array.cast::<Instance<StatusArray>>());
        release(file.cast::<Instance<File>>());
    }

    #[test]
    fn a_page_array_filled_late_is_waited_for() {
        let array: &'static [std::sync::atomic::AtomicUsize] = Box::leak(Box::new([std::sync::atomic::AtomicUsize::new(7), std::sync::atomic::AtomicUsize::new(0)]));
        let title = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            array[1].store(8, Ordering::Release);
        });
        assert_eq!(filled(array.as_ptr().cast(), 2), [7, 8]);
        title.join().unwrap();
        // One never filled is given up on.
        array[0].store(0, Ordering::Release);
        assert_eq!(filled(array.as_ptr().cast(), 2), [0, 8]);
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = compress_zlib(&plain);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), E_DSTORAGE_DECOMPRESSION_ERROR);
        assert_eq!(result(array, 0), E_DSTORAGE_END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn queue_capacity_and_priority_are_validated() {
        let factory = factory().cast::<Object>();
        let mut desc = QueueDesc {
            source_type: 0,
            capacity: 0x80,
            priority: 0,
            name: c"limits".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        for capacity in [0, 1, 0x2001, u16::MAX] {
            desc.capacity = capacity;
            assert_eq!(
                create_queue(factory, &desc, std::ptr::null(), &mut queue) as u32,
                0x8924_0003
            );
            assert!(queue.is_null());
        }
        desc.capacity = 0x80;
        for priority in [i8::MIN, -2, 3, i8::MAX] {
            desc.priority = priority;
            assert_eq!(
                create_queue(factory, &desc, std::ptr::null(), &mut queue) as u32,
                0x8924_0013
            );
            assert!(queue.is_null());
        }
        for (capacity, priority) in [(2, -1), (4, 0), (0x7f, 1), (0x80, -1), (0x2000, 2)] {
            desc.capacity = capacity;
            desc.priority = priority;
            assert_eq!(create_queue(factory, &desc, std::ptr::null(), &mut queue), S_OK);
            void(queue, 0x40);
            queue = std::ptr::null_mut();
        }
    }

    #[test]
    fn unsupported_options_and_oversized_requests_report_dstorage_errors() {
        let source = [0u8; 2];
        let mut out = [0u8; 1];
        let mut request = request(
            MEMORY_SOURCE | (1 << 23), out.as_mut_ptr().cast(), out.len(),
            source.as_ptr().cast(), 0, source.len(),
        );
        assert_eq!(execute(&request), Err(0x8924_000C_u32 as i32));
        request.options = MEMORY_SOURCE;
        assert_eq!(execute(&request), Err(0x8924_000F_u32 as i32));
    }

    /// Half of a queue enqueued runs nothing until the title's Submit
    /// (`VICTORY_DSTORAGE_HALF` unset): the title fills in the batch's page
    /// lists in its Submit, so a list read before it names the pages its
    /// addresses showed before. From AnyXboxX.
    #[test]
    fn half_a_queue_waits_for_the_submit() {
        use crate::modules::xmem;
        // Two pages the title owns: the one its list still names from
        // earlier, and the one it maps for this batch when it submits.
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let [stale, right] = pages;
        let plain = pattern(64);
        let mut list = [stale];
        let (queue, array) = (new_queue(1), status_array(1));
        // More than half of the queue's 128.
        for i in 0..100 {
            let mut r = request(
                PAGE_DESTINATION | MEMORY_SOURCE,
                list.as_mut_ptr().cast(),
                plain.len(),
                plain.as_ptr().cast(),
                0,
                plain.len(),
            );
            r.page_offset = i * 64;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING, "ran before the Submit");
        // SAFETY: our own list, which no worker reads before the Submit.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), right) };
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        let bytes = |page: usize| -> Vec<u8> { xmem::page_window(&[page], 0, 6400).unwrap().bytes().to_vec() };
        assert!(bytes(stale) == [0; 6400], "written to the page the list named before");
        assert!(bytes(right) == plain.repeat(100), "not written to the page the list names");
        void(queue, 0x40);
        assert_eq!(xmem::XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A queue full of commands nobody submitted submits itself: the
    /// Enqueue that waits for room cannot return for the title to submit.
    #[test]
    fn a_full_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut outs = [[0u8; 16]; 4];
        for out in &mut outs[..2] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        enqueue_status(queue, array, 0);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(result(array, 0), E_PENDING, "three of four: not submitted");
        // One more than fits: would wait for good.
        for out in &mut outs[2..] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        assert_eq!(wait(array, 0), S_OK);
        void(queue, 0x40);
        assert!(outs[..2].iter().all(|out| out[..] == pattern(64)[8..24]));
    }

    /// Without `VICTORY_DSTORAGE_HALF`, a half-full lane holds every
    /// command, reads into addresses too, until the Submit.
    #[test]
    fn without_half_submits_a_half_full_lane_starts_nothing() {
        let mut l = lanes(STAGING);
        l.half_submits = false;
        l.lanes.insert(0, Lane::new(0, 4));
        let read = |options| Command::read(request(options, std::ptr::null_mut(), 16, std::ptr::null(), 0, 16));
        assert!(!l.enqueue(0, read(0)));
        assert!(!l.enqueue(0, read(PAGE_DESTINATION)));
        assert!(!l.enqueue(0, read(0)));
        assert!(l.start().is_none(), "nothing submitted");
        assert!(l.lanes[&0].held_reads.is_empty());
        l.submit(0);
        let order: Vec<u64> = std::iter::from_fn(|| l.start()).map(|job| job.request.options).collect();
        assert_eq!(order, [0, PAGE_DESTINATION, 0]);
    }

    /// The destination's list names other pages by the time the data is
    /// written: they are written too, in place (consecutive pages) and
    /// through a buffer. From AnyXboxX.
    #[test]
    fn a_list_that_changes_during_the_write_has_its_new_pages_written() {
        use crate::modules::xmem;
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        for old in [[pages[0], pages[1]], [pages[1], pages[0]]] {
            let new = [pages[3], pages[2]];
            let mut list = old;
            let at = list.as_mut_ptr();
            let len = PAGE + 100;
            let r = request(PAGE_DESTINATION, at.cast(), len, std::ptr::null(), 0, len);
            let mut runs = 0;
            let written = into_destination(&r, len, |out| {
                runs += 1;
                out.fill(0xa5);
                // SAFETY: our own list.
                unsafe { at.cast::<[usize; 2]>().write_volatile(new) };
                Ok(out.len())
            });
            assert_eq!((written, runs), (Ok(()), 2));
            assert!(xmem::page_window(&new[..1], 0, PAGE).unwrap().bytes().iter().all(|&b| b == 0xa5));
            assert!(xmem::page_window(&new[1..], 0, 100).unwrap().bytes().iter().all(|&b| b == 0xa5));
            for page in new {
                xmem::page_window(&[page], 0, PAGE).unwrap().bytes().fill(0);
            }
        }
        assert_eq!(xmem::XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A file read into memory that is read-only for a moment (as a guard of
    /// the GPU side's would be, between our opening it and the kernel's
    /// write) is tried again, not failed. From AnyXboxX.
    #[test]
    fn a_read_into_memory_guarded_for_a_moment_is_tried_again() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        let plain = pattern(3 * 4096);
        let (_dir, file) = file_with(&plain);
        // SAFETY: a fresh allocation; its middle page is read-only until the
        // thread opens it.
        let at = unsafe { VirtualAlloc(std::ptr::null(), plain.len(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let protect = move |to| {
            let mut old = 0;
            // SAFETY: as above.
            unsafe { VirtualProtect((at + 4096) as *const _, 4096, to, &mut old) }
        };
        assert_ne!(protect(PAGE_READONLY), 0);
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            protect(PAGE_READWRITE)
        });
        let r = request(0, at as *mut c_void, plain.len(), file, 0, plain.len());
        // The kernel's own write (`execute` reads beside first when the GPU
        // side guards title memory, and the copy faults into the guard).
        // SAFETY: as above.
        let out = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, plain.len()) };
        assert_eq!(read_into(&r, out), Ok(()));
        assert_ne!(opener.join().unwrap(), 0);
        // SAFETY: as above, all of it readable.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, plain.len()) }, plain);
        // SAFETY: our allocation.
        unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
            // The lane tests below exercise the half-full submit.
            half_submits: true,
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        lane.unsubmitted.push(Command::read(r));
    }

    #[test]
    fn half_full_submit_defers_physical_pages_and_preserves_status_order() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 5));
        let array = status_array(2);
        let status = |index| {
            let array = array.cast::<Instance<StatusArray>>();
            add_ref_instance(array);
            let status = Status { array, index };
            status.entry().store(E_PENDING, Ordering::Release);
            Command::Complete(Completion::Status(status))
        };

        let read = |options| {
            Command::read(request(options, std::ptr::null_mut(), 16, std::ptr::null(), 0, 16))
        };
        assert!(!l.enqueue(0, read(PAGE_DESTINATION)));
        assert!(l.enqueue(0, status(0)));
        assert!(l.start().is_none());
        assert_eq!(result(array, 0), E_PENDING);

        assert!(!l.enqueue(0, read(0)));
        assert!(l.enqueue(0, status(1)));
        let plain = l.start().unwrap();
        assert_eq!(plain.request.options, 0);
        l.finish(plain, Err(E_DSTORAGE_END_OF_FILE));
        assert!(l.start().is_none());
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(result(array, 1), E_PENDING);

        l.submit(0);
        let paged = l.start().unwrap();
        assert_eq!(paged.request.options, PAGE_DESTINATION);
        l.finish(paged, Ok(()));
        assert_eq!(result(array, 0), S_OK);
        assert_eq!(result(array, 1), E_DSTORAGE_END_OF_FILE);
        release(array.cast::<Instance<StatusArray>>());
    }

    #[test]
    fn a_fence_signal_releases_held_physical_page_reads_before_it() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 9));
        let array = status_array(1);
        add_ref_instance(array.cast::<Instance<StatusArray>>());
        let fence = Instance::create(
            Object::new("held fence", &MOCK_FENCE_VTABLE),
            MockFence {
                before: Status {
                    array: array.cast(),
                    index: 0,
                },
                signals: Mutex::new(Vec::new()),
            },
        );
        let status = {
            let array = array.cast::<Instance<StatusArray>>();
            add_ref_instance(array);
            let status = Status { array, index: 0 };
            status.entry().store(E_PENDING, Ordering::Release);
            Command::Complete(Completion::Status(status))
        };
        let paged = |size| {
            Command::read(request(
                PAGE_DESTINATION,
                std::ptr::null_mut(),
                size,
                std::ptr::null(),
                0,
                size,
            ))
        };
        let signal = Command::Complete(Completion::Signal(FenceSignal::new(fence, 9).unwrap()));

        // Read, signal, read, status: the fourth of nine auto-submits. The
        // signal releases the read before it and the later read stays held.
        assert!(!l.enqueue(0, paged(16)));
        assert!(!l.enqueue(0, signal));
        assert!(!l.enqueue(0, paged(32)));
        assert!(l.enqueue(0, status));
        assert_eq!(l.lanes[&0].held_reads.len(), 1);
        assert!(l.take_signal().is_none(), "the signal waits for the read before it");

        let before = l.start().expect("the signal released the read before it");
        assert_eq!(before.request.destination_size, 16);
        assert!(l.start().is_none(), "the read after the signal waits for Submit");
        assert!(l.take_signal().is_none(), "the released read is still running");
        l.finish(before, Ok(()));

        let (_, signal) = l.take_signal().expect("the signal follows its read");
        signal.run();
        l.lanes.get_mut(&0).unwrap().signaling = false;
        l.lanes.get_mut(&0).unwrap().flush_statuses();
        assert_eq!(result(array, 0), E_PENDING, "the status still waits for Submit");
        assert!(l.start().is_none());

        l.submit(0);
        let after = l.start().unwrap();
        assert_eq!(after.request.destination_size, 32);
        l.finish(after, Ok(()));
        assert_eq!(result(array, 0), S_OK);
        // SAFETY: this test holds the initial reference.
        let mock = unsafe { &*fence.cast::<Instance<MockFence>>() };
        assert_eq!(*mock.state.signals.lock().unwrap(), [(9, E_PENDING)]);
        assert_eq!(release(fence.cast::<Instance<MockFence>>()), 0);
        release(array.cast::<Instance<StatusArray>>());
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| l.submit(id));
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0);
        assert!(l.start().is_none());
        l.finish(second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn staging_floor_keeps_more_large_reads_in_flight() {
        assert_eq!(parse_staging_floor(None), 256 * MIB);
        assert_eq!(parse_staging_floor(Some(" 64 ")), 64 * MIB);
        assert_eq!(parse_staging_floor(Some("0")), 0);
        assert_eq!(parse_staging_floor(Some("invalid")), 256 * MIB);
        assert_eq!(parse_staging_floor(Some("18446744073709551615")), 256 * MIB);

        let scheduler = scheduler().unwrap();
        assert_eq!(
            set_staging_buffer_size(std::ptr::null(), STAGING as u32),
            S_OK
        );
        let staging = scheduler.lock().staging;
        assert_eq!(staging, STAGING.max(staging_floor()));

        let mut l = lanes(staging);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 24 * MIB as u32);
        read(&mut l, 0, ZLIB, 24 * MIB as u32);
        l.submit(0);
        assert!(l.start().is_some());
        assert_eq!(l.start().is_some(), staging >= 48 * MIB);
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 24), 24);
        assert_eq!(worker_count(None, 128), 128);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(8), 24), 8);
        assert_eq!(worker_count(Some(100), 24), 64);
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Complete(Completion::Status(Status { array, index }))
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let [first, second, last]: [Job; 3] = std::array::from_fn(|_| l.start().unwrap());
        // The last read and the first finish; the second then fails.
        l.finish(last, Ok(()));
        l.finish(first, Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(second, Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR));
        assert_eq!(results(), (E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = compress_zlib(&BC4_STREAM);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn queued_file_reads_retain_the_file_until_completion_or_cancellation() {
        let contents = pattern(64);
        let (_dir, file) = file_with(&contents);
        let queue = new_queue(0);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), out.len(), file, 0, out.len()));
        let file_ref = file.cast::<Instance<File>>();
        // The initial COM reference remains ours throughout this test.
        assert_eq!(unsafe { &*file_ref }.refs.load(Ordering::Acquire), 2);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, contents[..16]);
        assert_eq!(unsafe { &*file_ref }.refs.load(Ordering::Acquire), 1);
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), out.len(), file, 0, out.len()));
        assert_eq!(unsafe { &*file_ref }.refs.load(Ordering::Acquire), 2);
        void(queue, 0x40);
        assert_eq!(unsafe { &*file_ref }.refs.load(Ordering::Acquire), 1);
        release(file_ref);
        release(queue.cast::<Instance<Queue>>());
        release(array.cast::<Instance<StatusArray>>());
    }

    /// One synthetic BC2 block: zero predictor/residuals, explicit alpha 8,
    /// black endpoints and rank-zero colour indices (code 2 for every pixel).
    /// Encoded with uniform test models, independently of the built-in tables.
    #[test]
    fn bc2_requests_support_file_memory_and_zlib_sources() {
        with_test_tables();
        let packed = [
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4,
            1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
            2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 4,
            4, 4, 4, 4, 5, 5, 1, 1, 4, 16, 4, 1, 1, 0, 0, 1,
            8, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 1, 1, 2, 9, 2,
            3, 3, 2, 2, 5, 17, 5, 2, 2, 0, 0,
        ];
        let expected = [0x88u8, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                        0, 0, 0, 0, 0xaa, 0xaa, 0xaa, 0xaa];
        for memory in [false, true] {
            for zlib in [false, true] {
                let source = if zlib { compress_zlib(&packed) } else { packed.to_vec() };
                let (_dir, file) = file_with(&source);
                let (queue, array) = (new_queue(u64::from(memory)), status_array(1));
                let mut out = [0xa5u8; 16];
                let options = (2 << 1) | if memory { MEMORY_SOURCE } else { 0 }
                    | if zlib { ZLIB } else { 0 };
                let origin = if memory { source.as_ptr().cast() } else { file };
                let mut r = request(options, out.as_mut_ptr().cast(), out.len(), origin, 0, source.len());
                r.intermediate_size = packed.len() as u32;
                enqueue(queue, &r);
                enqueue_status(queue, array, 0);
                void(queue, 0x30);
                assert_eq!(wait(array, 0), S_OK, "memory={memory} zlib={zlib}");
                assert_eq!(out, expected, "memory={memory} zlib={zlib}");
            }
        }
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = compress_zlib(&plain);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
        let plain = pattern(65_537);
        let packed = compress_zlib(&plain);

        // Exact fit.
        let mut exact = vec![0u8; plain.len()];
        assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
        assert_eq!(exact, plain);

        // Short stream into a larger buffer passes and returns bytes written;
        // guard bytes outside the slice passed to `inflate` stay untouched.
        let mut larger = vec![0xAA; plain.len() + 64];
        assert_eq!(
            inflate(&packed, &mut larger[..plain.len() + 32]),
            Ok(plain.len())
        );
        assert_eq!(&larger[..plain.len()], &plain[..]);
        assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

        // Empty valid stream passes for empty or non-empty destinations.
        let empty = compress_zlib(&[]);
        assert_eq!(inflate(&empty, &mut []), Ok(0));
        let mut scratch = [0x55u8; 4];
        assert_eq!(inflate(&empty, &mut scratch), Ok(0));

        // Oversized stream (destination too small, including empty) fails.
        let mut small = vec![0u8; plain.len() - 1];
        assert_eq!(inflate(&packed, &mut small), Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR));
        assert_eq!(inflate(&packed, &mut []), Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR));

        // Truncated stream (missing trailer or payload bytes) fails.
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate(&packed[..packed.len() - 1], &mut out),
            Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR)
        );
        assert_eq!(
            inflate(&packed[..packed.len() / 2], &mut out),
            Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR)
        );
        assert_eq!(inflate(&[], &mut out), Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR));

        // Corrupt Adler-32 trailer fails.
        let mut bad_adler = packed.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert_eq!(inflate(&bad_adler, &mut out), Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR));

        // Corrupt header/payload fails, and subsequent valid inflate on the
        // same thread still succeeds (verifies thread-local state reset).
        let mut bad_body = packed.clone();
        bad_body[2] ^= 0xFF;
        assert_eq!(inflate(&bad_body, &mut out), Err(E_DSTORAGE_ZLIB_DECOMPRESSION_ERROR));
        assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }
}
