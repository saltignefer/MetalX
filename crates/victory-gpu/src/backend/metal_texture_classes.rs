//! `VICTORY_METAL_TEXTURE_CLASSES=1` (off by default): what the live title
//! textures are, for the question of which of them could leave GPU memory
//! (`goal-33ms/MEMORY-PRESSURE.md` §4). Counting only: nothing it reads
//! changes what a texture is, when it is made, or when it goes.
//!
//! Each texture gets its class when it is made ([`class_bits`]): format
//! family, layout in console memory, mip count, heap or standalone, how the
//! title backs the resource, whether the GPU writes it. Every [`EVERY_3D`]
//! 3D presents the `metal-texture-classes` thread walks the texture cache
//! under its lock, reading per texture only the class, the bytes, the upload
//! count and the last lookup (no clone, no drop), and logs the
//! `Metal texture classes` line with what the walk cost (`walk_us`,
//! `lock_hold_us`), the bytes not looked up for 3 / 10 / 30 s, and the fill
//! of the texture heaps (`usedSize` against capacity).
#![cfg(any(windows, test))]
#![cfg_attr(not(windows), allow(dead_code))]

use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// 3D presents between walks.
pub(crate) const EVERY_3D: u64 = 120;
/// Textures read under one hold of the texture cache's lock.
pub(crate) const CHUNK: usize = 512;
/// Idle thresholds, milliseconds since the last texture cache lookup.
const IDLE_MS: [u64; 3] = [3_000, 10_000, 30_000];

/// `VICTORY_METAL_TEXTURE_CLASSES`, read once: `1` turns the census on.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting_for(std::env::var("VICTORY_METAL_TEXTURE_CLASSES").ok().as_deref());
        if on {
            tracing::info!(every_3d = EVERY_3D,
                "Metal: texture class census on (VICTORY_METAL_TEXTURE_CLASSES=1): counting only, walked off the submit thread");
        }
        on
    })
}

pub(crate) fn setting_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

// --- classes ---------------------------------------------------------------

/// Format family.
pub(crate) const PLAIN: u16 = 0;
pub(crate) const BLOCK: u16 = 1;
pub(crate) const DEPTH: u16 = 2;
pub(crate) const UNKNOWN: u16 = 3;
/// Layout of the title's bytes: none (not title-filled), linear, tiled.
pub(crate) const NO_LAYOUT: u16 = 0;
pub(crate) const LINEAR: u16 = 1;
pub(crate) const TILED: u16 = 2;
/// How the title backs the resource (`resource::backing_kind`): committed,
/// placed, memory the title mapped itself; 3 is no resource.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const COMMITTED: u16 = 0;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PLACED: u16 = 1;
pub(crate) const ADDRESS: u16 = 2;

/// What a texture is, as known when it is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attrs {
    pub(crate) family: u16,
    pub(crate) layout: u16,
    pub(crate) mips: u32,
    pub(crate) heap: bool,
    pub(crate) backing: u16,
    pub(crate) gpu_written: bool,
}

/// The class packed in 10 bits: family 2, layout 2, mip bucket 2, heap 1,
/// backing 2, GPU-written 1.
pub(crate) fn class_bits(a: Attrs) -> u16 {
    let mips = match a.mips { 0 | 1 => 0, 2..=8 => 1, _ => 2 };
    (a.family & 3) | ((a.layout & 3) << 2) | (mips << 4) | (u16::from(a.heap) << 6) | ((a.backing & 3) << 7) | (u16::from(a.gpu_written) << 9)
}

fn family(bits: u16) -> usize { (bits & 3) as usize }
fn layout(bits: u16) -> usize { ((bits >> 2) & 3) as usize }
fn mip_bucket(bits: u16) -> usize { ((bits >> 4) & 3) as usize }
fn heap(bits: u16) -> usize { ((bits >> 6) & 1) as usize }
fn backing(bits: u16) -> usize { ((bits >> 7) & 3) as usize }
fn gpu_written(bits: u16) -> bool { (bits >> 9) & 1 != 0 }

/// The classes of `MEMORY-PRESSURE.md` §4.1: A streamed block-compressed,
/// tiled, mipped; B plain tiled read-only; C plain linear single-level
/// read-only; D GPU-written; rest. Exclusive, in that order.
fn table(bits: u16) -> usize {
    let (f, l, m) = (family(bits) as u16, layout(bits) as u16, mip_bucket(bits));
    if gpu_written(bits) { 3 }
    else if f == BLOCK && l == TILED && m > 0 { 0 }
    else if f == PLAIN && l == TILED { 1 }
    else if f == PLAIN && l == LINEAR && m == 0 { 2 }
    else { 4 }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Sum {
    pub(crate) n: u64,
    pub(crate) bytes: u64,
}

impl Sum {
    fn add(&mut self, bytes: u64) {
        self.n += 1;
        self.bytes += bytes;
    }
}

/// Bytes of mip levels `from..to` of a `width` x `height` texture with
/// `layers` slices, `samples` samples and `element` (bytes, block edge;
/// `None`: 4 bytes a texel): each level's edges halve (at least one block).
/// Depth is taken as array slices (3D textures, rare here, keep it).
pub(crate) fn level_bytes(width: u64, height: u64, layers: u64, samples: u32, element: Option<(u64, u64)>, from: u32, to: u32) -> u64 {
    let (bytes, block) = element.unwrap_or((4, 1));
    let block = block.max(1);
    (from..to.min(32)).map(|level| {
        let (w, h) = ((width >> level).max(1), (height >> level).max(1));
        w.div_ceil(block).saturating_mul(h.div_ceil(block)).saturating_mul(layers.max(1))
            .saturating_mul(u64::from(samples.max(1))).saturating_mul(bytes)
    }).fold(0, u64::saturating_add)
}

/// One title-filled texture's mip chain against its content, for the
/// mip tail census.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Chain {
    pub(crate) mips: u32,
    /// First allocated guest mip (`0` for full chain; `> 0` when trimmed).
    pub(crate) alloc_first: u32,
    /// The finest level with content (`published.first_mip`; `mips`: none yet).
    pub(crate) first: u32,
    /// The finest level a view asked for (`requested_mip`; `mips`: none).
    pub(crate) requested: u32,
    /// Bytes of all allocated levels (`alloc_first..mips`), and of allocated
    /// levels finer than `first` (`alloc_first..first`).
    pub(crate) total: u64,
    pub(crate) dead: u64,
    /// Bytes saved by trimming (`0..alloc_first`; `0` when not trimmed).
    pub(crate) saved: u64,
    /// Its size in its texture heap (0: standalone).
    pub(crate) heap_size: u64,
    /// `first` at the previous walk (`None`: not seen, or no content then),
    /// and the bytes of the levels it gained since.
    pub(crate) previous: Option<u32>,
    pub(crate) gained: u64,
}

/// The mip tail census: title-filled textures whose finest levels hold
/// nothing, by why, family, mip bucket and placement.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Tail {
    /// Some content, finer levels without: textures and the bytes of those levels.
    pub(crate) dead: Sum,
    /// Those bytes in heap terms (each texture's heap size by its dead share).
    pub(crate) dead_heap: u64,
    pub(crate) first_ge1: u64,
    pub(crate) first_ge2: u64,
    /// No content at all yet: textures and all their bytes.
    pub(crate) never: Sum,
    /// A view asked for finer levels than there are (`requested < first`):
    /// not committed by the title, or not uploaded yet.
    pub(crate) content_limited: Sum,
    /// No view asked for finer levels (`first <= requested`).
    pub(crate) request_limited: Sum,
    pub(crate) family: [Sum; 4],
    pub(crate) mips: [Sum; 3],
    pub(crate) place: [Sum; 2],
    /// Gained finer levels since the previous walk: textures and the bytes of those levels.
    pub(crate) gained: Sum,
    /// Trimmed live textures (`alloc_first > 0`) and bytes saved vs full chain.
    pub(crate) trimmed: Sum,
    /// Process-wide trim regrow / pin / missing-level counters.
    pub(crate) trim: super::metal_texture_trim::TrimSnapshot,
}

impl Tail {
    pub(crate) fn add(&mut self, bits: u16, c: Chain) {
        if c.alloc_first > 0 {
            self.trimmed.add(c.saved);
        }
        if c.previous.is_some_and(|p| c.first < p) {
            self.gained.add(c.gained);
        }
        if c.first >= c.mips {
            self.never.add(c.total);
            return;
        }
        if c.first <= c.alloc_first {
            return;
        }
        self.first_ge1 += 1;
        self.first_ge2 += u64::from(c.first >= 2);
        self.dead.add(c.dead);
        self.dead_heap += (c.heap_size as u128 * c.dead as u128 / u128::from(c.total.max(1))) as u64;
        if c.requested < c.first { self.content_limited.add(c.dead) } else { self.request_limited.add(c.dead) }
        self.family[family(bits)].add(c.dead);
        self.mips[mip_bucket(bits).min(2)].add(c.dead);
        self.place[heap(bits)].add(c.dead);
    }

    fn write(&self, out: &mut String) {
        use super::metal_texture_trim::RegrowReason;
        let s = |sum: Sum| format!("{}/{}", sum.n, sum.bytes >> 20);
        let _ = write!(
            out,
            " | mip_tail (title-filled; levels finer than the finest with content, textures/MiB) dead={} dead_heap_mib={} first_ge1={} first_ge2={} never={} content_limited={} request_limited={} bc={} plain={} mips_2_8={} mips_9plus={} heap={} standalone={} gained={} trimmed={} trim_regrow={}/{}/{} trim_regrow_by=",
            s(self.dead),
            self.dead_heap >> 20,
            self.first_ge1,
            self.first_ge2,
            s(self.never),
            s(self.content_limited),
            s(self.request_limited),
            s(self.family[BLOCK as usize]),
            s(self.family[PLAIN as usize]),
            s(self.mips[1]),
            s(self.mips[2]),
            s(self.place[1]),
            s(self.place[0]),
            s(self.gained),
            s(self.trimmed),
            self.trim.regrow_count,
            self.trim.regrow_bytes >> 20,
            self.trim.regrow_us,
        );
        for (i, name) in RegrowReason::NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { "," };
            let _ = write!(
                out,
                "{sep}{name}:{}/{}",
                self.trim.by_count[i],
                self.trim.by_bytes[i] >> 20
            );
        }
        let _ = write!(
            out,
            " trim_pinned={} trim_missing_hit={} trim_regrow_copy_bytes={} trim_shadow_trimmed={} trim_shadow_newly_eligible={} trim_shadow_finer={} trim_address_reuse={}",
            self.trim.pinned, self.trim.missing_hit, self.trim.copy_bytes,
            self.trim.shadow_trimmed, self.trim.shadow_newly_eligible, self.trim.shadow_finer,
            self.trim.address_reuse,
        );
        let p = self.trim.publish;
        let _ = write!(
            out,
            " trim_regrow_publish=deferred:{},promoted:{},discarded:{},held_view:{},held_nonview:{},released:{},kept:{},before_filled_view:{},before_filled_nonview:{} trim_regrow_held_unfilled_cells={} trim_regrow_held_pending_cells={} trim_regrow_held_waits={}/{}us trim_regrow_held_wait_max_unlocked={}us trim_regrow_held_waits_locked={}/{}us trim_regrow_held_wait_max_locked={}us trim_regrow_rebound_cells={} trim_regrow_wait_frames={}/{} trim_regrow_pending_views={}/{}",
            p.deferred, p.promoted, p.discarded, p.held_view, p.held_nonview, p.released, p.held_kept, p.early_view, p.early_nonview,
            p.held_unfilled_cells, p.held_pending_cells, p.held_waits, p.held_wait_us, p.held_wait_max_unlocked, p.held_waits_locked, p.held_wait_locked_us,
            p.held_wait_max_locked, p.cells, p.wait_frames, p.wait_frames_max,
            p.pending_views, p.pending_frames,
        );
    }
}

/// The census of one walk.
#[derive(Default, Debug)]
pub(crate) struct Tally {
    pub(crate) tail: Tail,
    pub(crate) all: Sum,
    family: [Sum; 4],
    layout: [Sum; 3],
    mips: [Sum; 3],
    heap: [Sum; 2],
    backing: [Sum; 4],
    gpu: Sum,
    /// Uploaded more than once: the title's bytes changed after the first
    /// upload (later mips of a streamed texture, a rewrite, a refresh).
    rewritten: Sum,
    table: [Sum; 5],
    /// Not title-filled from a placed or committed resource but from memory
    /// the title mapped itself (reserved-like), read-only.
    address: Sum,
    idle: [Sum; 3],
    /// Idle bytes of class A and of heap textures, at each threshold.
    idle_a: [Sum; 3],
    idle_heap: [Sum; 3],
}

impl Tally {
    /// One texture: its class, approximate bytes, uploads published so far,
    /// and milliseconds since its last texture cache lookup.
    pub(crate) fn add(&mut self, bits: u16, bytes: u64, uploads: u32, idle_ms: u64) {
        self.all.add(bytes);
        self.family[family(bits)].add(bytes);
        self.layout[layout(bits).min(2)].add(bytes);
        self.mips[mip_bucket(bits).min(2)].add(bytes);
        self.heap[heap(bits)].add(bytes);
        self.backing[backing(bits)].add(bytes);
        if gpu_written(bits) { self.gpu.add(bytes); }
        if uploads > 1 { self.rewritten.add(bytes); }
        let t = table(bits);
        self.table[t].add(bytes);
        if backing(bits) as u16 == ADDRESS && !gpu_written(bits) { self.address.add(bytes); }
        for (i, &limit) in IDLE_MS.iter().enumerate() {
            if idle_ms >= limit {
                self.idle[i].add(bytes);
                if t == 0 { self.idle_a[i].add(bytes); }
                if heap(bits) == 1 { self.idle_heap[i].add(bytes); }
            }
        }
    }

    fn write(&self, out: &mut String) {
        let s = |sum: Sum| format!("{}/{}", sum.n, sum.bytes >> 20);
        let _ = write!(out, " | sums are textures/MiB | family bc={} plain={} depth={} other={}",
            s(self.family[BLOCK as usize]), s(self.family[PLAIN as usize]), s(self.family[DEPTH as usize]), s(self.family[UNKNOWN as usize]));
        let _ = write!(out, " | layout none={} linear={} tiled={}", s(self.layout[0]), s(self.layout[1]), s(self.layout[2]));
        let _ = write!(out, " | mips 1={} 2_8={} 9plus={}", s(self.mips[0]), s(self.mips[1]), s(self.mips[2]));
        let _ = write!(out, " | place heap={} standalone={}", s(self.heap[1]), s(self.heap[0]));
        let _ = write!(out, " | backing committed={} placed={} address={} none={}",
            s(self.backing[0]), s(self.backing[1]), s(self.backing[2]), s(self.backing[3]));
        let _ = write!(out, " | writer gpu={} title_rewrote={}", s(self.gpu), s(self.rewritten));
        let _ = write!(out, " | table a_bc_tiled_mipped={} b_plain_tiled={} c_linear_single={} d_gpu_written={} rest={} address_readonly={}",
            s(self.table[0]), s(self.table[1]), s(self.table[2]), s(self.table[3]), s(self.table[4]), s(self.address));
        let _ = write!(out, " | idle (since the last texture cache lookup; an upper bound: a texture read only through cached heap entries never looks itself up) 3s={} 10s={} 30s={} a_3s={} a_10s={} a_30s={} heap_3s={} heap_10s={} heap_30s={}",
            s(self.idle[0]), s(self.idle[1]), s(self.idle[2]), s(self.idle_a[0]), s(self.idle_a[1]), s(self.idle_a[2]),
            s(self.idle_heap[0]), s(self.idle_heap[1]), s(self.idle_heap[2]));
        self.tail.write(out);
    }
}

/// Texture heaps of one size class: capacity held, `usedSize`, count; the
/// sizes of the textures holding references; empty and draining heaps;
/// heaps by `usedSize` against capacity (under 25, 50, 75, 100 %); the
/// largest free block of each (`maxAvailableSizeWithAlignment` at a page),
/// summed, and heaps by it (under 1, 8, 32 MiB, larger).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct HeapFill {
    pub(crate) held: u64,
    pub(crate) used: u64,
    pub(crate) heaps: u64,
    pub(crate) referenced: u64,
    pub(crate) empty: u64,
    pub(crate) draining: u64,
    pub(crate) quarters: [u64; 4],
    pub(crate) largest_free: u64,
    pub(crate) largest_free_q: [u64; 4],
}

impl HeapFill {
    pub(crate) fn add(&mut self, capacity: u64, used: u64, referenced: u64, empty: bool, draining: bool, largest_free: u64) {
        self.held += capacity;
        self.used += used;
        self.heaps += 1;
        self.referenced += referenced;
        self.empty += u64::from(empty);
        self.draining += u64::from(draining);
        let quarter = (used.saturating_mul(4) / capacity.max(1)).min(3) as usize;
        self.quarters[quarter] += 1;
        self.largest_free += largest_free;
        let bucket = match largest_free { 0..1_048_576 => 0, 1_048_576..8_388_608 => 1, 8_388_608..33_554_432 => 2, _ => 3 };
        self.largest_free_q[bucket] += 1;
    }

    fn write(&self, out: &mut String, name: &str) {
        let (q, f) = (self.quarters, self.largest_free_q);
        let _ = write!(out, " {name} held={} used={} n={} referenced={} empty={} draining={} fill_q={}/{}/{}/{} largest_free={} largest_free_q={}/{}/{}/{}",
            self.held >> 20, self.used >> 20, self.heaps, self.referenced >> 20, self.empty, self.draining, q[0], q[1], q[2], q[3],
            self.largest_free >> 20, f[0], f[1], f[2], f[3]);
    }
}

/// Who holds the texture heaps' used bytes, in MiB: textures in the cache
/// (their heap sizes), live textures outside the cache by kind, the reuse
/// cache; `usedSize` against the referenced sizes; free space; empty heaps
/// kept; spares ready; heaps released whole (running total).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct HeapOwners {
    pub(crate) cache: u64,
    /// Live title-memory textures outside the cache, by [`OUTSIDE_KINDS`]:
    /// count, approximate bytes, heap bytes.
    pub(crate) outside: [[u64; 3]; 5],
    /// Live textures without title memory (not in the write registry), approximate bytes.
    pub(crate) unregistered: u64,
    pub(crate) reuse_entries: u64,
    pub(crate) reuse: u64,
    pub(crate) retired_pending: u64,
    pub(crate) spare_ready: u64,
}

/// Kinds of [`HeapOwners::outside`]: read-only, read-only that the GPU
/// wrote (copies or resolves into it), render target, depth, unordered access.
pub(crate) const OUTSIDE_KINDS: [&str; 5] = ["read", "gpu_written", "rt", "depth", "uav"];

impl HeapOwners {
    fn write(&self, out: &mut String, heaps: &[HeapFill; 2]) {
        let mib = |b: u64| b >> 20;
        let used = heaps[0].used + heaps[1].used;
        let referenced = heaps[0].referenced + heaps[1].referenced;
        let held = heaps[0].held + heaps[1].held;
        let outside_heap: u64 = self.outside.iter().map(|k| k[2]).sum();
        let _ = write!(out, " heap_owners used={} cache={} outside={} reuse={}/{} other_refs={} used_minus_refs={} free={}",
            mib(used), mib(self.cache), mib(outside_heap), self.reuse_entries, mib(self.reuse),
            mib(referenced.saturating_sub(self.cache + outside_heap + self.reuse)), (used as i64 - referenced as i64) >> 20,
            mib(held.saturating_sub(used)));
        for (name, k) in OUTSIDE_KINDS.iter().zip(self.outside) {
            let _ = write!(out, " outside_{name}={}/{}/{}", k[0], mib(k[1]), mib(k[2]));
        }
        let released = [0, 1].map(|i| HEAPS_RELEASED[i].load(Ordering::Relaxed));
        let _ = write!(out, " unregistered_mib={} retired_pending_mib={} spare_ready_mib={} heaps_released={}/{}",
            mib(self.unregistered), mib(self.retired_pending), mib(self.spare_ready),
            released[0] + released[1], mib(released[0] * (64 << 20) + released[1] * (256 << 20)));
    }
}

// --- residency commits ----------------------------------------------------------

/// Residency commit census: kept beside the texture classes and printed by
/// the same walker. Commit wall time is the one `VICTORY_METAL_COMMIT_STATS`
/// already measures around `MTLResidencySet commit` (no second timer);
/// bytes are the set's `allocatedSize` before and after.
#[derive(Default)]
struct CommitWindow {
    /// By op: flush, add, remove, clear, other.
    commits: [AtomicU64; 5],
    us: [AtomicU64; 5],
    max_us: [AtomicU64; 5],
    slow: AtomicU64,
    added: AtomicU64,
    removed: AtomicU64,
    /// Adds a flush (or immediate add) committed, by `victory_metal::AddCause`.
    causes: [AtomicU64; 8],
    /// Flushes that committed a new 256 / 64 MiB texture heap: count, wall time, longest.
    heap_flushes: [AtomicU64; 2],
    heap_flush_us: [AtomicU64; 2],
    heap_flush_max_us: [AtomicU64; 2],
}

static WINDOW: OnceLock<CommitWindow> = OnceLock::new();

fn window() -> &'static CommitWindow {
    WINDOW.get_or_init(CommitWindow::default)
}

fn op_index(op: &str) -> usize {
    match op { "flush" => 0, "add" => 1, "remove" => 2, "clear" => 3, _ => 4 }
}

/// Texture heaps made, by size class (64, 256 MiB): taken from the spare
/// thread (made and committed off the submission path), and made where they
/// were asked for, of those on the submit thread.
static HEAPS_SPARE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HEAPS_INLINE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HEAPS_INLINE_SUBMIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Texture heaps released whole (empty), by size class.
static HEAPS_RELEASED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// An empty texture heap of `capacity` was released (left the pool and its residency).
pub(crate) fn note_heap_released(capacity: u64) {
    HEAPS_RELEASED[usize::from(capacity >= 256 << 20)].fetch_add(1, Ordering::Relaxed);
}

/// A texture heap of `capacity` was taken from the spares or made inline.
pub(crate) fn note_heap(capacity: u64, spare: bool) {
    if !enabled() { return; }
    let class = usize::from(capacity >= 256 << 20);
    if spare {
        HEAPS_SPARE[class].fetch_add(1, Ordering::Relaxed);
    } else {
        HEAPS_INLINE[class].fetch_add(1, Ordering::Relaxed);
        #[cfg(windows)]
        if crate::queue::on_submit_thread() { HEAPS_INLINE_SUBMIT[class].fetch_add(1, Ordering::Relaxed); }
    }
}

/// At backend start: with the census on, the residency commit observer.
pub(crate) fn init() {
    #[cfg(windows)]
    if enabled() {
        victory_metal::set_commit_observer(observe_commit);
    }
}

/// One residency commit's line, and its share of the window.
#[cfg(windows)]
fn observe_commit(r: &victory_metal::CommitRecord) {
    let i = op_index(r.op);
    // Adds are committed by a flush (or at once, unbatched): the adds noted
    // since the last such commit are this one's. A removal also lands the
    // shard's waiting adds, but the next flush is credited with their causes.
    let causes = if i <= 1 { victory_metal::take_pending_causes() } else { [0; 8] };
    let (added, removed) = match (r.before, r.after) {
        (Some(before), Some(after)) => (after.saturating_sub(before), before.saturating_sub(after)),
        _ => (0, 0),
    };
    let w = window();
    w.commits[i].fetch_add(1, Ordering::Relaxed);
    w.us[i].fetch_add(r.us, Ordering::Relaxed);
    w.max_us[i].fetch_max(r.us, Ordering::Relaxed);
    if r.us >= 50_000 { w.slow.fetch_add(1, Ordering::Relaxed); }
    w.added.fetch_add(added, Ordering::Relaxed);
    w.removed.fetch_add(removed, Ordering::Relaxed);
    for (slot, &n) in w.causes.iter().zip(&causes) { slot.fetch_add(n, Ordering::Relaxed); }
    for (h, cause) in [(1, 1), (0, 2)] {
        if causes[cause] != 0 {
            w.heap_flushes[h].fetch_add(1, Ordering::Relaxed);
            w.heap_flush_us[h].fetch_add(r.us, Ordering::Relaxed);
            w.heap_flush_max_us[h].fetch_max(r.us, Ordering::Relaxed);
        }
    }
    tracing::info!(line = %commit_line(FRAMES_3D.load(Ordering::Relaxed), r.op, r.shard, r.changes, r.us, r.after, added, removed, &causes),
        "Metal residency commit census (VICTORY_METAL_TEXTURE_CLASSES=1)");
}

/// One commit: 3D frame, op, shard, changes, wall time, set bytes and the
/// causes of the adds it committed (non-zero only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_line(frames_3d: u64, op: &str, shard: usize, changes: usize, us: u64, after: Option<u64>, added: u64, removed: u64,
    causes: &[u64; 8]) -> String
{
    let mut out = format!("frames_3d={frames_3d} op={op} shard={shard} changes={changes} us={us} set_mib={} added_kib={} removed_kib={} causes=",
        after.map_or(-1, |b| (b >> 20) as i64), added >> 10, removed >> 10);
    let mut any = false;
    for (name, &n) in CAUSE_NAMES.iter().zip(causes) {
        if n != 0 {
            let _ = write!(out, "{}{name}:{n}", if any { "," } else { "" });
            any = true;
        }
    }
    if !any { out.push_str("none"); }
    out
}

/// The window's commits since the last walk, and the texture heaps made.
pub(crate) fn commit_window_line() -> String {
    let w = window();
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let mut out = String::from("commits");
    for (i, op) in ["flush", "add", "remove", "clear", "other"].iter().enumerate() {
        let _ = write!(out, " {op}={}/{}ms/max{}ms", take(&w.commits[i]), take(&w.us[i]) / 1000, take(&w.max_us[i]) / 1000);
    }
    let _ = write!(out, " slow_50ms={} added_mib={} removed_mib={} | flushed_adds_by_cause", take(&w.slow), take(&w.added) >> 20, take(&w.removed) >> 20);
    for (i, name) in CAUSE_NAMES.iter().enumerate() {
        let _ = write!(out, " {name}={}", take(&w.causes[i]));
    }
    let _ = write!(out, " | flushes_with_new_heap 256mib={}/{}ms/max{}ms 64mib={}/{}ms/max{}ms",
        take(&w.heap_flushes[1]), take(&w.heap_flush_us[1]) / 1000, take(&w.heap_flush_max_us[1]) / 1000,
        take(&w.heap_flushes[0]), take(&w.heap_flush_us[0]) / 1000, take(&w.heap_flush_max_us[0]) / 1000);
    let _ = write!(out, " | heaps_made (cumulative) 256mib spare={} inline={} inline_on_submit={} 64mib spare={} inline={} inline_on_submit={}",
        HEAPS_SPARE[1].load(Ordering::Relaxed), HEAPS_INLINE[1].load(Ordering::Relaxed), HEAPS_INLINE_SUBMIT[1].load(Ordering::Relaxed),
        HEAPS_SPARE[0].load(Ordering::Relaxed), HEAPS_INLINE[0].load(Ordering::Relaxed), HEAPS_INLINE_SUBMIT[0].load(Ordering::Relaxed));
    out
}

/// `victory_metal::ADD_CAUSES`, here so the host tests need no Metal crate export.
const CAUSE_NAMES: [&str; 8] = ["other", "heap_256mib", "heap_64mib", "texture", "wrapper", "pool", "staging", "rt"];

// --- when to walk ------------------------------------------------------------

/// Whether a walk is due at `frames_3d` 3D presents, the last walk at `last`.
pub(crate) fn due(on: bool, frames_3d: u64, last: u64) -> bool {
    on && frames_3d >= last + EVERY_3D
}

static FRAMES_3D: AtomicU64 = AtomicU64::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);

/// After a 3D present (`metal_render`): with the census on, the walker
/// thread starts once and sees the count. Off: nothing at all.
pub(crate) fn presented_3d(frames_3d: u64) {
    if !enabled() { return; }
    FRAMES_3D.store(frames_3d, Ordering::Relaxed);
    if !STARTED.swap(true, Ordering::AcqRel) {
        start();
    }
}

#[cfg(windows)]
fn start() {
    let spawned = std::thread::Builder::new().name("metal-texture-classes".into()).spawn(|| {
        let mut last = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            let frames_3d = FRAMES_3D.load(Ordering::Relaxed);
            if !due(true, frames_3d, last) { continue; }
            last = frames_3d;
            if let Some(backend) = super::metal::backend() {
                backend.texture_class_census(frames_3d);
            }
        }
    });
    if let Err(error) = spawned {
        tracing::warn!(%error, "Metal: texture class census thread did not start");
    }
}

#[cfg(not(windows))]
fn start() {}

/// The `Metal texture classes` line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn line(frames_3d: u64, tally: &Tally, live_bytes: u64, walk_us: u64, lock_wait_us: u64, lock_hold_us: u64,
    lock_hold_max_us: u64, heaps: [HeapFill; 2], heaps_us: u64, owners: &HeapOwners) -> String
{
    let mut out = format!(
        "frames_3d={frames_3d} textures={} cached_mib={} live_texture_mib={} walk_us={walk_us} lock_wait_us={lock_wait_us} lock_hold_us={lock_hold_us} lock_hold_max_us={lock_hold_max_us} heaps_us={heaps_us}",
        tally.all.n, tally.all.bytes >> 20, live_bytes >> 20);
    {
        use super::metal_tex_evict::STATS;
        let _ = write!(out, " evicted={}/{} remade_after_eviction={}/{} fast_backs={} idle_sweeps={}",
            STATS.evicted_count.load(Ordering::Relaxed), STATS.evicted_bytes.load(Ordering::Relaxed) >> 20,
            STATS.remade.load(Ordering::Relaxed), STATS.remade_bytes.load(Ordering::Relaxed) >> 20,
            STATS.fast_backs.load(Ordering::Relaxed), STATS.idle_sweeps.load(Ordering::Relaxed));
    }
    heaps[1].write(&mut out, "heaps_256mib");
    heaps[0].write(&mut out, "heaps_64mib");
    owners.write(&mut out, &heaps);
    super::metal_refresh_prune::write(&mut out);
    tally.write(&mut out);
    out
}

#[cfg(windows)]
pub(crate) fn regrow_window_line(frames_3d: u64, current: super::metal_texture_trim::TrimSnapshot) -> String {
    use super::metal_texture_trim::TrimSnapshot;
    static PREVIOUS: std::sync::Mutex<Option<(u64, TrimSnapshot)>> = std::sync::Mutex::new(None);
    let mut previous = PREVIOUS.lock().unwrap_or_else(|e| e.into_inner());
    let (frame, prior) = previous.replace((frames_3d, current)).unwrap_or_default();
    format!(" trim_regrow_window={}/{}/{}/{}/{}", frames_3d.saturating_sub(frame),
        current.regrow_count.saturating_sub(prior.regrow_count),
        current.regrow_us.saturating_sub(prior.regrow_us),
        current.copy_bytes.saturating_sub(prior.copy_bytes),
        (current.publish.early_view + current.publish.early_nonview)
            .saturating_sub(prior.publish.early_view + prior.publish.early_nonview))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attrs(family: u16, layout: u16, mips: u32, heap: bool, backing: u16, gpu_written: bool) -> Attrs {
        Attrs { family, layout, mips, heap, backing, gpu_written }
    }

    #[test]
    fn only_one_turns_it_on_and_off_walks_nothing() {
        assert!(setting_for(Some("1")));
        assert!(setting_for(Some(" 1 ")));
        assert!(!setting_for(None));
        assert!(!setting_for(Some("0")));
        assert!(!setting_for(Some("on")));
        // Off: never due, however many frames went by.
        assert!(!due(false, 10_000, 0));
        assert!(due(true, EVERY_3D, 0));
        assert!(!due(true, EVERY_3D - 1, 0));
        assert!(!due(true, 2 * EVERY_3D - 1, EVERY_3D));
    }

    #[test]
    fn with_the_census_off_a_present_starts_no_walker() {
        // `enabled()` reads the environment once; the test process does not set it.
        assert!(!enabled());
        presented_3d(10 * EVERY_3D);
        assert!(!STARTED.load(Ordering::Acquire));
        assert_eq!(FRAMES_3D.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn bits_keep_every_field() {
        let a = attrs(BLOCK, TILED, 10, true, PLACED, false);
        let bits = class_bits(a);
        assert_eq!((family(bits), layout(bits), mip_bucket(bits), heap(bits), backing(bits), gpu_written(bits)),
            (BLOCK as usize, TILED as usize, 2, 1, PLACED as usize, false));
        let d = class_bits(attrs(DEPTH, NO_LAYOUT, 1, false, COMMITTED, true));
        assert_eq!((family(d), mip_bucket(d), heap(d), gpu_written(d)), (DEPTH as usize, 0, 0, true));
        assert_eq!(mip_bucket(class_bits(attrs(PLAIN, LINEAR, 8, false, ADDRESS, false))), 1);
    }

    #[test]
    fn the_table_classes_are_exclusive_in_order() {
        assert_eq!(table(class_bits(attrs(BLOCK, TILED, 9, true, PLACED, false))), 0);
        assert_eq!(table(class_bits(attrs(PLAIN, TILED, 1, true, PLACED, false))), 1);
        assert_eq!(table(class_bits(attrs(PLAIN, LINEAR, 1, false, COMMITTED, false))), 2);
        assert_eq!(table(class_bits(attrs(PLAIN, LINEAR, 4, false, COMMITTED, false))), 4);
        // GPU-written wins over everything else.
        assert_eq!(table(class_bits(attrs(BLOCK, TILED, 9, true, PLACED, true))), 3);
        assert_eq!(table(class_bits(attrs(BLOCK, LINEAR, 1, false, ADDRESS, false))), 4);
    }

    #[test]
    fn a_commit_line_names_only_the_causes_it_carried_and_the_window_restarts() {
        let mut causes = [0u64; 8];
        causes[1] = 1;
        causes[4] = 3;
        let s = commit_line(42, "flush", 2, 4, 125_000, Some(9 << 30), 256 << 20, 0, &causes);
        assert_eq!(s, "frames_3d=42 op=flush shard=2 changes=4 us=125000 set_mib=9216 added_kib=262144 removed_kib=0 causes=heap_256mib:1,wrapper:3");
        assert!(commit_line(0, "remove", 0, 1, 10, None, 0, 0, &[0; 8]).ends_with("set_mib=-1 added_kib=0 removed_kib=0 causes=none"));
        let w = window();
        w.commits[0].fetch_add(2, Ordering::Relaxed);
        w.heap_flushes[1].fetch_add(1, Ordering::Relaxed);
        let line = commit_window_line();
        assert!(line.starts_with("commits flush=2/0ms/max0ms"));
        assert!(line.contains("flushes_with_new_heap 256mib=1/"));
        assert!(commit_window_line().starts_with("commits flush=0/0ms/max0ms"));
        // The census is off in tests: no heap is counted.
        note_heap(256 << 20, false);
        assert_eq!(HEAPS_INLINE[1].load(Ordering::Relaxed), 0);
    }

    #[test]
    fn the_mip_tail_counts_levels_finer_than_the_content_by_why_and_what_was_gained() {
        // 1024x1024 BC1 (8 bytes a 4x4 block), 11 levels.
        let bc1 = Some((8, 4));
        let total = level_bytes(1024, 1024, 1, 1, bc1, 0, 11);
        assert_eq!(level_bytes(1024, 1024, 1, 1, bc1, 0, 1), 256 * 256 * 8);
        // Levels 0 and 1 are 15/16 of the chain, about.
        let fine = level_bytes(1024, 1024, 1, 1, bc1, 0, 2);
        assert!(fine * 100 / total >= 93, "{fine} of {total}");
        // The smallest levels are one block each.
        assert_eq!(level_bytes(1024, 1024, 1, 1, bc1, 9, 11), 2 * 8);
        let bits = class_bits(Attrs { family: BLOCK, layout: TILED, mips: 11, heap: true, backing: ADDRESS, gpu_written: false });
        let chain = |first, requested, previous: Option<u32>| Chain {
            mips: 11, alloc_first: 0, first, requested, total, dead: level_bytes(1024, 1024, 1, 1, bc1, 0, first), saved: 0, heap_size: 2 * total,
            previous, gained: previous.filter(|&p| first < p).map_or(0, |p| level_bytes(1024, 1024, 1, 1, bc1, first, p)),
        };
        let mut t = Tail::default();
        t.add(bits, chain(2, 0, Some(4)));   // a view wants level 0: content-limited; gained levels 2-3
        t.add(bits, chain(3, 5, None));      // no view asked finer than 5: request-limited
        t.add(bits, chain(0, 0, Some(2)));   // full chain now: not dead, but gained levels 0-1
        t.add(bits, chain(11, 11, None));    // no content yet
        assert_eq!((t.first_ge1, t.first_ge2, t.dead.n, t.never.n), (2, 2, 2, 1));
        assert_eq!(t.dead.bytes, fine + level_bytes(1024, 1024, 1, 1, bc1, 0, 3));
        assert_eq!((t.content_limited.n, t.request_limited.n), (1, 1));
        assert_eq!(t.dead_heap, 2 * t.dead.bytes);
        assert_eq!((t.family[BLOCK as usize].n, t.mips[2].n, t.place[1].n), (2, 2, 2));
        assert_eq!(t.gained.n, 2);
        assert_eq!(t.gained.bytes, level_bytes(1024, 1024, 1, 1, bc1, 2, 4) + fine);
        let mut out = String::new();
        t.write(&mut out);
        assert!(out.contains(" first_ge1=2 first_ge2=2 never=1/"), "{out}");
        assert!(
            out.contains(" trimmed=0/0 trim_regrow=0/0/0 trim_regrow_by=view:0/0,copy:0/0,resolve:0/0,rtv_dsv_uav:0/0,clear:0/0,other:0/0 trim_pinned=0 trim_missing_hit=0"),
            "{out}"
        );
    }

    #[test]
    fn trimmed_mip_tail_reports_zero_dead_for_allocated_tail_and_formats_trim_telemetry() {
        use super::super::metal_texture_trim::{RegrowReason, TrimSnapshot};
        let bc1 = Some((8, 4));
        let bits = class_bits(Attrs { family: BLOCK, layout: TILED, mips: 11, heap: true, backing: ADDRESS, gpu_written: false });
        let saved = level_bytes(1024, 1024, 1, 1, bc1, 0, 2);
        let alloc_total = level_bytes(1024, 1024, 1, 1, bc1, 2, 11);
        let mut t = Tail::default();
        // Trimmed at k=2, uploaded from mip 2: dead allocated levels == 0!
        t.add(bits, Chain {
            mips: 11,
            alloc_first: 2,
            first: 2,
            requested: 2,
            total: alloc_total,
            dead: 0,
            saved,
            heap_size: alloc_total,
            previous: None,
            gained: 0,
        });
        assert_eq!((t.dead.n, t.dead.bytes, t.dead_heap, t.first_ge1, t.first_ge2), (0, 0, 0, 0, 0));
        assert_eq!(t.trimmed, Sum { n: 1, bytes: saved });

        // Trimmed at k=2, but only mip 3 committed (content-limited): dead = levels(2, 3).
        let dead_2_3 = level_bytes(1024, 1024, 1, 1, bc1, 2, 3);
        t.add(bits, Chain {
            mips: 11,
            alloc_first: 2,
            first: 3,
            requested: 2,
            total: alloc_total,
            dead: dead_2_3,
            saved,
            heap_size: alloc_total,
            previous: None,
            gained: 0,
        });
        assert_eq!(t.dead, Sum { n: 1, bytes: dead_2_3 });
        assert_eq!(t.content_limited, Sum { n: 1, bytes: dead_2_3 });
        assert_eq!(t.request_limited.n, 0);
        assert_eq!(t.trimmed, Sum { n: 2, bytes: 2 * saved });

        let mut snap = TrimSnapshot {
            regrow_count: 3,
            regrow_bytes: 5 << 20,
            regrow_us: 420,
            pinned: 4,
            missing_hit: 0,
            ..Default::default()
        };
        snap.by_count[RegrowReason::View.index()] = 2;
        snap.by_bytes[RegrowReason::View.index()] = 3 << 20;
        snap.by_count[RegrowReason::Copy.index()] = 1;
        snap.by_bytes[RegrowReason::Copy.index()] = 2 << 20;
        t.trim = snap;

        let mut out = String::new();
        t.write(&mut out);
        assert!(out.contains(" trimmed=2/"), "{out}");
        assert!(
            out.contains(" trim_regrow=3/5/420 trim_regrow_by=view:2/3,copy:1/2,resolve:0/0,rtv_dsv_uav:0/0,clear:0/0,other:0/0 trim_pinned=4 trim_missing_hit=0"),
            "{out}"
        );
    }

    #[test]
    fn the_tally_sums_bytes_by_class_rewrites_and_idle_time() {
        let mut t = Tally::default();
        let a = class_bits(attrs(BLOCK, TILED, 10, true, PLACED, false));
        let d = class_bits(attrs(DEPTH, NO_LAYOUT, 1, false, COMMITTED, true));
        let r = class_bits(attrs(PLAIN, TILED, 1, false, ADDRESS, false));
        t.add(a, 4 << 20, 3, 12_000);
        t.add(d, 8 << 20, 0, 0);
        t.add(r, 1 << 20, 1, 40_000);
        assert_eq!(t.all, Sum { n: 3, bytes: 13 << 20 });
        assert_eq!(t.table[0], Sum { n: 1, bytes: 4 << 20 });
        assert_eq!(t.table[3], Sum { n: 1, bytes: 8 << 20 });
        assert_eq!(t.table[1], Sum { n: 1, bytes: 1 << 20 });
        assert_eq!(t.rewritten, Sum { n: 1, bytes: 4 << 20 });
        assert_eq!(t.address, Sum { n: 1, bytes: 1 << 20 });
        assert_eq!(t.idle, [Sum { n: 2, bytes: 5 << 20 }, Sum { n: 2, bytes: 5 << 20 }, Sum { n: 1, bytes: 1 << 20 }]);
        assert_eq!(t.idle_a[1], Sum { n: 1, bytes: 4 << 20 });
        assert_eq!(t.idle_a[2], Sum::default());
        assert_eq!(t.idle_heap[0], Sum { n: 1, bytes: 4 << 20 });
        let (mut small, mut large) = (HeapFill::default(), HeapFill::default());
        small.add(64 << 20, 1 << 20, 1 << 20, true, false, 63 << 20);
        large.add(256 << 20, 200 << 20, 195 << 20, false, true, 512 << 10);
        large.add(256 << 20, 100 << 20, 95 << 20, false, false, 20 << 20);
        let owners = HeapOwners { cache: 200 << 20, outside: [[2, 10 << 20, 20 << 20], [1, 4 << 20, 0], [0; 3], [0; 3], [0; 3]],
            reuse_entries: 3, reuse: 30 << 20, ..Default::default() };
        let s = line(240, &t, 20 << 20, 500, 3, 400, 120, [small, large], 90, &owners);
        assert!(s.starts_with("frames_3d=240 textures=3 cached_mib=13 live_texture_mib=20 walk_us=500 lock_wait_us=3 lock_hold_us=400 lock_hold_max_us=120"));
        assert!(s.contains(" evicted=0/0 remade_after_eviction=0/0 fast_backs=0 idle_sweeps=0"));
        assert!(s.contains(" heaps_256mib held=512 used=300 n=2 referenced=290 empty=0 draining=1 fill_q=0/1/0/1 largest_free=20 largest_free_q=1/0/1/0 \
            heaps_64mib held=64 used=1 n=1 referenced=1 empty=1 draining=0 fill_q=1/0/0/0 largest_free=63 largest_free_q=0/0/0/1 \
            heap_owners used=301 cache=200 outside=20 reuse=3/30 other_refs=41 used_minus_refs=10 free=275 outside_read=2/10/20 \
            outside_gpu_written=1/4/0 outside_rt=0/0/0 outside_depth=0/0/0 outside_uav=0/0/0 unregistered_mib=0 retired_pending_mib=0 \
            spare_ready_mib=0 heaps_released=0/0 "), "{s}");
        assert!(s.contains("table a_bc_tiled_mipped=1/4 b_plain_tiled=1/1 c_linear_single=0/0 d_gpu_written=1/8"));
    }
}
