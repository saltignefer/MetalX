//! The guard's state of view memory, block by block (see the parent
//! module): which 64 KiB blocks we made read-only, which of those were not
//! written since a check took them, which were found uncommitted, which
//! were guarded together with the other views of their pages, and which
//! are written so often that they are left open for a while.
//!
//! All of it used to sit behind one mutex. A check walks thousands of
//! blocks and makes runs of them read-only, and every write fault of the
//! title's threads, every kernel write of the runtime's, waited for the
//! whole walk: some 350 faults and 220 checks a frame queued on that one
//! lock. Here the blocks sit in chunks of 64 behind a read-write lock that
//! is only written to add or forget a chunk; each chunk holds its state as
//! one bit per block in atomic words, and a lease bit per block stands for
//! the old mutex over that block alone.
//!
//! # Leases
//!
//! A block's protection and its state bits change together only under its
//! lease. Leases are taken in ascending block order (chunk by chunk, bit by
//! bit within a chunk) by everything that waits for them: the write fault
//! handler, the runtime's writes, mapping notifications. A check only
//! *tries* for its leases and never waits: a block it cannot lease is
//! reported written and left alone, which costs a copy and can lose none.
//! Nothing done under a lease writes title memory, and the only locks
//! taken under one are leaves: the map of chunks ([`Table`]'s lock, when
//! a check makes the chunk of another view) and the views table
//! ([`Memory::alias_groups`] and [`Memory::aliases_of`], asked by a check
//! and by an opening under their leases so that no view mapped meanwhile
//! is missed). Their holders take no other lock and wait for no lease.
//! The mapping locks are only tried under a lease ([`Memory::steady`]). So
//! waits form no cycle: a holder waits only for higher blocks' leases or
//! for a leaf, and a check never waits for a lease.
//!
//! # Exactness
//!
//! A block is clean only while it has been read-only at every view of its
//! pages since the check that last took it, so a write since must fault (or
//! be told, [`Table::open`]). Opening clears the clean bits of every view
//! it opens before it makes any of them writable, all under their leases:
//! a write lands only after the views it shows at are no longer clean, and
//! a check that saw one clean saw it before the write.
//!
//! # Hot blocks
//!
//! A block written again soon after each time it is guarded costs a
//! protection call, a fault and another protection call every frame, and
//! under Wine each is a trip through the signal and virtual-memory layers.
//! Such a block rests ([`Hot`]): it is left writable and reported written at
//! every check (its copy is taken again, which a write would have caused
//! anyway), for a number of checks that doubles each time it proves hot
//! again, then guarded once more to see whether it cooled down.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Blocks per chunk: one bit of each state word per block.
pub(crate) const CHUNK: usize = 64;

/// What the guard needs of the system, for blocks (64 KiB units, by
/// number): the Windows calls in the parent module, a simulation in tests.
pub(crate) trait Memory {
    /// Makes blocks `[from, to)` read-only, or read-write again; whether
    /// the system did.
    fn protect(&self, from: usize, to: usize, read_only: bool) -> bool;
    /// The end (exclusive) of the wholly uncommitted blocks from `block` on;
    /// `block` itself if it is committed.
    fn uncommitted_end(&self, block: usize) -> usize;
    /// For the blocks of `[from, to)` whose pages are shown at other views
    /// too (and not at too many to guard them all): the block and every
    /// view's block of its page, its own included. Empty when views are not
    /// guarded together.
    fn alias_groups(&self, from: usize, to: usize) -> Vec<(usize, Vec<usize>)>;
    /// The block of every view of `block`'s page, its own included.
    fn aliases_of(&self, block: usize) -> Vec<usize>;
    /// A clock in milliseconds, never 0, for telling hot blocks.
    fn now_ms(&self) -> u32;
    /// Holds what blocks `[from, to)` show as it is until dropped, without
    /// waiting: `None` while the runtime changes it. The runtime maps a view
    /// and only then says so ([`Table::remapped`]); a block made read-only
    /// in between would be forgotten read-only, and the title's next write
    /// there would crash.
    fn steady(&self, from: usize, to: usize) -> Option<impl Sized>;
}

/// When a block is hot, and how long it rests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hot {
    /// Times in a row a block must be written within [`Hot::window_ms`] of
    /// being guarded before it rests; 0 never rests one.
    pub(crate) threshold: u8,
    /// A write this soon after the block was guarded makes it hotter; a
    /// later one cools it down entirely.
    pub(crate) window_ms: u32,
    /// The most checks a block rests for.
    pub(crate) max_rest: u8,
}

impl Hot {
    /// No block ever rests.
    #[cfg(test)]
    pub(crate) const OFF: Hot = Hot { threshold: 0, window_ms: 0, max_rest: 0 };
    /// The default: four quick writes in a row, a frame's worth of window
    /// at 15 frames a second, a rest of at most 32 checks.
    pub(crate) const DEFAULT: Hot = Hot { threshold: 4, window_ms: 64, max_rest: 32 };

    /// Checks to rest for at `heat` (at least the threshold): one at the
    /// threshold, twice as many for each quick write past it.
    fn rest_for(self, heat: u8) -> u8 {
        let doublings = heat.saturating_sub(self.threshold).min(7);
        (1u16 << doublings).min(u16::from(self.max_rest.max(1))) as u8
    }
}

/// Most a block's heat counts up to.
const HEAT_MAX: u8 = 32;

/// The state of [`CHUNK`] blocks.
pub(crate) struct Chunk {
    /// Made read-only by us.
    protected: AtomicU64,
    /// Of those, not written since a check took them.
    clean: AtomicU64,
    /// Found wholly uncommitted by a check that reported them.
    absent: AtomicU64,
    /// Guarded together with the other views of their pages: a write to one
    /// opens them all.
    aliased: AtomicU64,
    /// Left writable for a while because they are hot ([`Hot`]).
    resting: AtomicU64,
    /// Leases: held by whoever changes a block's protection and state.
    leased: AtomicU64,
    /// When each block was last made read-only ([`Memory::now_ms`]; 0 never).
    armed: [AtomicU32; CHUNK],
    /// Quick writes in a row after guarding.
    heat: [AtomicU8; CHUNK],
    /// Checks left to rest.
    rest: [AtomicU8; CHUNK],
}

impl Chunk {
    fn new() -> Self {
        Chunk {
            protected: AtomicU64::new(0),
            clean: AtomicU64::new(0),
            absent: AtomicU64::new(0),
            aliased: AtomicU64::new(0),
            resting: AtomicU64::new(0),
            leased: AtomicU64::new(0),
            armed: std::array::from_fn(|_| AtomicU32::new(0)),
            heat: std::array::from_fn(|_| AtomicU8::new(0)),
            rest: std::array::from_fn(|_| AtomicU8::new(0)),
        }
    }

    /// Nothing noted for any block, and no lease held.
    fn idle(&self) -> bool {
        (self.protected.load(SeqCst)
            | self.clean.load(SeqCst)
            | self.absent.load(SeqCst)
            | self.aliased.load(SeqCst)
            | self.resting.load(SeqCst)
            | self.leased.load(SeqCst))
            == 0
    }

    fn arm(&self, block: usize, now: u32) {
        self.armed[block % CHUNK].store(now, Relaxed);
    }

    /// `block` was opened by a write: hotter if the write came soon after
    /// it was guarded, cold otherwise.
    fn heat_up(&self, block: usize, now: u32, hot: Hot) {
        let i = block % CHUNK;
        let armed = self.armed[i].load(Relaxed);
        let quick = armed != 0 && now.wrapping_sub(armed) <= hot.window_ms;
        let heat = &self.heat[i];
        if quick {
            heat.store(heat.load(Relaxed).saturating_add(1).min(HEAT_MAX), Relaxed);
        } else {
            heat.store(0, Relaxed);
        }
    }

    /// Whether a check leaves `block` (reported written, not guarded) open
    /// this time rather than guard it. Only checks call it.
    fn rests(&self, block: usize, hot: Hot) -> bool {
        if hot.threshold == 0 {
            return false;
        }
        let (i, b) = (block % CHUNK, bit(block));
        if self.resting.load(Relaxed) & b != 0 {
            let left = self.rest[i].load(Relaxed);
            if left > 0 {
                self.rest[i].store(left - 1, Relaxed);
                return true;
            }
            // Rested enough: guard it once more and see.
            self.resting.fetch_and(!b, Relaxed);
            return false;
        }
        let heat = self.heat[i].load(Relaxed);
        if heat < hot.threshold {
            return false;
        }
        self.rest[i].store(hot.rest_for(heat) - 1, Relaxed);
        self.resting.fetch_or(b, Relaxed);
        true
    }
}

#[inline]
fn bit(block: usize) -> u64 {
    1 << (block % CHUNK)
}

/// The first block of chunk `c`, and the one past its last.
#[inline]
fn chunk_blocks(c: usize) -> (usize, usize) {
    (c.saturating_mul(CHUNK), c.saturating_add(1).saturating_mul(CHUNK))
}

/// The bits of chunk `c` for blocks `[first, last)`.
fn span_mask(c: usize, first: usize, last: usize) -> u64 {
    let (start, end) = chunk_blocks(c);
    let (lo, hi) = (first.max(start), last.min(end));
    if hi <= lo {
        return 0;
    }
    let n = hi - lo;
    let ones = if n >= CHUNK { !0 } else { (1u64 << n) - 1 };
    ones << (lo - start)
}

/// The blocks of chunk `c` whose bits are set in `mask`, in order.
fn blocks_of(c: usize, mut mask: u64) -> impl Iterator<Item = usize> {
    let start = c * CHUNK;
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(start + i)
    })
}

/// The chunks that blocks `[first, last)` lie in; `None` for no blocks.
fn chunks_of(first: usize, last: usize) -> Option<std::ops::RangeInclusive<usize>> {
    (first < last).then(|| first / CHUNK..=(last - 1) / CHUNK)
}

/// Waits a little for a lease.
fn pause(spins: &mut u32) {
    if *spins < 64 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
    *spins = spins.saturating_add(1);
}

/// Takes those of `mask`'s leases that are free, without waiting: the bits
/// taken.
fn try_take(chunk: &Chunk, mask: u64) -> u64 {
    let mut seen = chunk.leased.load(Relaxed);
    loop {
        let take = mask & !seen;
        if take == 0 {
            return 0;
        }
        match chunk.leased.compare_exchange_weak(seen, seen | take, Acquire, Relaxed) {
            Ok(_) => return take,
            Err(now) => seen = now,
        }
    }
}

/// Takes all of `mask`'s leases, lowest block first, waiting for each
/// that is held: a waiter never holds a higher block while it waits for a
/// lower one.
fn wait_take(chunk: &Chunk, mask: u64) {
    let mut held = 0u64;
    let mut spins = 0;
    while held != mask {
        let need = mask & !held;
        let seen = chunk.leased.load(Relaxed);
        let busy = need & seen;
        // The needed bits below the lowest one held by someone else.
        let free = if busy == 0 { need } else { need & ((busy & busy.wrapping_neg()) - 1) };
        if free == 0 {
            pause(&mut spins);
            continue;
        }
        if chunk.leased.compare_exchange_weak(seen, seen | free, Acquire, Relaxed).is_ok() {
            held |= free;
            spins = 0;
        }
    }
}

/// Leases held, by chunk in ascending order; given back when dropped.
#[derive(Default)]
pub(crate) struct Held {
    parts: Vec<(usize, Arc<Chunk>, u64)>,
}

impl Held {
    fn push(&mut self, c: usize, chunk: Arc<Chunk>, mask: u64) {
        debug_assert!(self.parts.last().is_none_or(|p| p.0 < c), "leases out of order");
        if mask != 0 {
            self.parts.push((c, chunk, mask));
        }
    }

    fn mask(&self, c: usize) -> u64 {
        self.parts.binary_search_by_key(&c, |p| p.0).map_or(0, |k| self.parts[k].2)
    }

    /// Whether `block`'s lease is held here.
    pub(crate) fn has(&self, block: usize) -> bool {
        self.mask(block / CHUNK) & bit(block) != 0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        for (_, chunk, mask) in self.parts.drain(..) {
            chunk.leased.fetch_and(!mask, Release);
        }
    }
}

/// Why blocks are opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    /// The title wrote one: it faulted.
    Fault,
    /// The runtime is about to write them through the kernel.
    Write,
    /// Another view of their pages was mapped.
    Mapped,
}

/// What [`Table::open`] did. Its leases are held until it is dropped, so
/// that the fault handler can look at the faulting page before anyone
/// guards it again.
#[derive(Default)]
pub(crate) struct Opened {
    /// Whether any block of the range was guarded.
    pub(crate) any: bool,
    /// Blocks opened because they show the range's pages elsewhere.
    pub(crate) aliases: usize,
    _held: Held,
}

/// The guard's state of every block it has looked at.
pub(crate) struct Table {
    /// Chunk number → its state. Written only to add or forget a chunk.
    chunks: RwLock<BTreeMap<usize, Arc<Chunk>>>,
}

impl Table {
    pub(crate) const fn new() -> Self {
        Table { chunks: RwLock::new(BTreeMap::new()) }
    }

    fn read(&self) -> RwLockReadGuard<'_, BTreeMap<usize, Arc<Chunk>>> {
        self.chunks.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, BTreeMap<usize, Arc<Chunk>>> {
        self.chunks.write().unwrap_or_else(|e| e.into_inner())
    }

    fn chunk(&self, c: usize) -> Option<Arc<Chunk>> {
        self.read().get(&c).cloned()
    }

    /// The chunks of blocks `[first, last)` that exist, in order.
    fn existing(&self, first: usize, last: usize) -> Vec<(usize, Arc<Chunk>)> {
        let Some(range) = chunks_of(first, last) else {
            return Vec::new();
        };
        self.read().range(range).map(|(&c, chunk)| (c, chunk.clone())).collect()
    }

    /// Every chunk of blocks `[first, last)`, made if missing, in order.
    fn made(&self, first: usize, last: usize) -> Vec<(usize, Arc<Chunk>)> {
        let Some(range) = chunks_of(first, last) else {
            return Vec::new();
        };
        let found = self.existing(first, last);
        if found.len() == range.end() - range.start() + 1 {
            return found;
        }
        drop(found);
        let mut map = self.write();
        range.map(|c| (c, map.entry(c).or_insert_with(|| Arc::new(Chunk::new())).clone())).collect()
    }

    /// Whether the guard knows `block` for view memory: read-only by our
    /// hand, noted absent, or resting.
    pub(crate) fn known(&self, block: usize) -> bool {
        self.chunk(block / CHUNK).is_some_and(|chunk| {
            (chunk.protected.load(SeqCst) | chunk.absent.load(SeqCst) | chunk.resting.load(Relaxed)) & bit(block)
                != 0
        })
    }

    /// A check of view blocks `[first, last)` before a copy takes them: the
    /// blocks written since they were last checked (all those never
    /// checked), guarded again before the copy. Callers serialize their
    /// checks (the parent's journal), and number what they find.
    pub(crate) fn check<M: Memory>(&self, mem: &M, hot: Hot, first: usize, last: usize) -> Vec<usize> {
        let mut written = Vec::new();
        if first >= last {
            return written;
        }
        let span = self.made(first, last);
        let clean = |c: usize, chunk: &Chunk, from: usize| {
            let mask = span_mask(c, from, last);
            chunk.clean.load(SeqCst) & mask == mask
        };
        if span.iter().all(|(c, chunk)| clean(*c, chunk, first)) {
            // Nothing written, mapped or new since the range was last taken.
            return written;
        }
        let c0 = first / CHUNK;
        let mut run: Option<usize> = None;
        let mut uncommitted_until = first;
        let mut block = first;
        while block < last {
            let (c, chunk) = &span[block / CHUNK - c0];
            if (block == first || block.is_multiple_of(CHUNK)) && clean(*c, chunk, block) {
                // The rest of this chunk is clean: on to the next one.
                if let Some(from) = run.take() {
                    self.protect(mem, from, block);
                }
                block = chunk_blocks(*c).1.min(last);
                continue;
            }
            let b = bit(block);
            let mut open = chunk.clean.load(SeqCst) & b == 0;
            if open && chunk.absent.load(SeqCst) & b != 0 {
                // Ordinary commits need no runtime mapping notification.
                // Reuse this check's query for the following blocks in the
                // same region.
                if block >= uncommitted_until {
                    uncommitted_until = mem.uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    chunk.absent.fetch_and(!b, SeqCst);
                }
            }
            if open {
                written.push(block);
                // Still read-only (guarded for another view of its pages, or
                // not noted clean while one of those was busy): no
                // protection call, but its other views are made sure of
                // before it is noted clean.
                if chunk.protected.load(SeqCst) & b != 0 || !chunk.rests(block, hot) {
                    run.get_or_insert(block);
                    block += 1;
                    continue;
                }
            }
            if let Some(from) = run.take() {
                self.protect(mem, from, block);
            }
            block += 1;
        }
        if let Some(from) = run.take() {
            self.protect(mem, from, last);
        }
        written
    }

    /// Makes blocks `[from, to)` read-only (those not already) and notes
    /// them guarded and clean; block by block if they span views, leaving
    /// out any that fail, and noting those not committed (unmapped) absent.
    /// The same physical pages at every other view of them are made
    /// read-only too: a write through one of those is this memory written,
    /// and only a fault can say so. A block whose lease, or one of whose
    /// other views' lease, is held by someone else is not noted clean: it
    /// is reported again.
    fn protect<M: Memory>(&self, mem: &M, from: usize, to: usize) {
        let span = self.made(from, to);
        // Being remapped: reported, and guarded at a later check.
        let Some(_steady) = mem.steady(from, to) else {
            return;
        };
        let mut held = Held::default();
        for (c, chunk) in &span {
            let got = try_take(chunk, span_mask(*c, from, to));
            held.push(*c, chunk.clone(), got);
        }
        // The views of the blocks' pages, asked under their leases: a view
        // mapped since is in the views table already, or its notification
        // (`views_mapped`, which opens every view of the pages) waits for
        // these leases and finds the blocks guarded. Asked before them, a
        // view mapped in between would stay writable while its pages here
        // are noted clean.
        let groups = mem.alias_groups(from, to);
        let mut others: BTreeMap<usize, Arc<Chunk>> = BTreeMap::new();
        for (_, views) in &groups {
            for &v in views {
                if !(from..to).contains(&v) && !others.contains_key(&(v / CHUNK)) {
                    others.extend(self.made(v, v + 1));
                }
            }
        }
        let now = mem.now_ms();
        let chunk_of = |block: usize| -> &Arc<Chunk> { &span[block / CHUNK - from / CHUNK].1 };
        let bare = |block: usize| held.has(block) && chunk_of(block).protected.load(SeqCst) & bit(block) == 0;
        let mut at = from;
        while at < to {
            if !bare(at) {
                at += 1;
                continue;
            }
            let mut end = at + 1;
            while end < to && bare(end) {
                end += 1;
            }
            let whole = mem.protect(at, end, true);
            for block in at..end {
                let chunk = chunk_of(block);
                if whole || mem.protect(block, block + 1, true) {
                    chunk.protected.fetch_or(bit(block), SeqCst);
                    chunk.arm(block, now);
                } else if block < mem.uncommitted_end(block) {
                    chunk.absent.fetch_or(bit(block), SeqCst);
                }
            }
            at = end;
        }
        // Blocks whose pages another view shows writable still.
        let mut unsure: Vec<usize> = Vec::new();
        for (block, views) in &groups {
            let block = *block;
            if !held.has(block) || chunk_of(block).protected.load(SeqCst) & bit(block) == 0 {
                continue;
            }
            chunk_of(block).aliased.fetch_or(bit(block), SeqCst);
            for &view in views {
                if view == block {
                    continue;
                }
                let mut steady = None;
                let (chunk, ours) = if held.has(view) {
                    (chunk_of(view), true)
                } else if let Some(chunk) = others.get(&(view / CHUNK)).or_else(|| {
                    (from..to).contains(&view).then(|| chunk_of(view))
                }) {
                    steady = mem.steady(view, view + 1);
                    if steady.is_none() || try_take(chunk, bit(view)) == 0 {
                        unsure.push(block);
                        continue;
                    }
                    (chunk, false)
                } else {
                    unsure.push(block);
                    continue;
                };
                // Noted before it is read-only: a fault there finds it.
                chunk.aliased.fetch_or(bit(view), SeqCst);
                // Not noted clean: the copies at that view have not taken
                // the pages (a check reports a block read-only and not clean
                // as written, then notes it clean). A block clean stays so:
                // had the pages been written since its copies took them,
                // opening would have opened it.
                if chunk.protected.load(SeqCst) & bit(view) == 0 {
                    if mem.protect(view, view + 1, true) {
                        chunk.protected.fetch_or(bit(view), SeqCst);
                        chunk.arm(view, now);
                    } else {
                        // Writable there still (or once committed, which
                        // no one tells): not clean here either.
                        unsure.push(block);
                    }
                }
                if !ours {
                    chunk.leased.fetch_and(!bit(view), Release);
                }
                drop(steady);
            }
        }
        for (c, chunk, mask) in &held.parts {
            let mut clean = mask & chunk.protected.load(SeqCst);
            for &block in &unsure {
                if block / CHUNK == *c {
                    clean &= !bit(block);
                }
            }
            chunk.clean.fetch_or(clean, SeqCst);
        }
    }

    /// Gives write access back to the guarded blocks of `[first, last)` and
    /// notes them written; with `aliases`, also to every other view of the
    /// pages of those of them guarded together with their views. Waits for
    /// the blocks' leases, and holds them until what it returns is dropped.
    pub(crate) fn open<M: Memory>(
        &self,
        mem: &M,
        hot: Hot,
        first: usize,
        last: usize,
        aliases: bool,
        cause: Cause,
    ) -> Opened {
        let span = self.existing(first, last);
        if span.is_empty() {
            return Opened::default();
        }
        // The blocks of the range guarded with their views, and those views.
        let mut asked: Vec<usize> = Vec::new();
        let mut views: Vec<usize> = Vec::new();
        let aliased_in = |held: Option<&Held>| -> Vec<usize> {
            if !aliases {
                return Vec::new();
            }
            span.iter()
                .flat_map(|(c, chunk)| {
                    let mut mask = chunk.aliased.load(SeqCst) & span_mask(*c, first, last);
                    if let Some(held) = held {
                        mask &= held.mask(*c);
                    }
                    blocks_of(*c, mask)
                })
                .collect()
        };
        let mut wanted = aliased_in(None);
        let (held, plan, fresh) = loop {
            for &block in &wanted {
                if let Err(k) = asked.binary_search(&block) {
                    asked.insert(k, block);
                    views.extend(mem.aliases_of(block));
                }
            }
            views.sort_unstable();
            views.dedup();
            // Leases to take, by chunk: the range's, and the views'.
            let mut plan: BTreeMap<usize, (Arc<Chunk>, u64, u64)> = BTreeMap::new();
            for (c, chunk) in &span {
                plan.insert(*c, (chunk.clone(), span_mask(*c, first, last), 0));
            }
            for &view in &views {
                let c = view / CHUNK;
                if let Some(part) = plan.get_mut(&c) {
                    part.2 |= bit(view);
                    continue;
                }
                // Made if missing, and leased with the rest: a view with no
                // state now can be guarded (and noted clean) by a check
                // before these leases are taken, and is then opened here.
                // Left out, it would stay clean while this opens its pages.
                for (c, chunk) in self.made(view, view + 1) {
                    plan.insert(c, (chunk, 0, bit(view)));
                }
            }
            let mut held = Held::default();
            for (&c, (chunk, range, other)) in &plan {
                wait_take(chunk, range | other);
                held.push(c, chunk.clone(), range | other);
            }
            // The blocks guarded with their views, and the views of their
            // pages, asked again under the leases: a view mapped from now on
            // waits for them to be told (`views_mapped` opens every view of
            // the pages), and one mapped before is in the views table. Left
            // out, a check could guard it with these blocks and note it clean
            // before they are leased here, and it would stay clean while
            // this opens its pages. Only these are opened: a view asked
            // before that shows other pages now may be guarded with their
            // views, and opening it alone would leave those clean.
            wanted = aliased_in(Some(&held));
            let mut fresh: Vec<usize> = wanted.iter().flat_map(|&block| mem.aliases_of(block)).collect();
            fresh.sort_unstable();
            fresh.dedup();
            let seen = wanted.iter().all(|b| asked.binary_search(b).is_ok());
            if seen && fresh.iter().all(|v| views.binary_search(v).is_ok()) {
                break (held, plan, fresh);
            }
            views.extend(fresh);
        };
        let mut opened = Opened::default();
        // Not clean, all of them, before any is writable.
        let mut others: BTreeMap<usize, u64> = BTreeMap::new();
        for &view in &fresh {
            *others.entry(view / CHUNK).or_default() |= bit(view);
        }
        let targets: Vec<(usize, &Arc<Chunk>, u64, u64, u64)> = plan
            .iter()
            .map(|(&c, (chunk, range, _))| {
                let guarded = chunk.protected.load(SeqCst);
                let other = others.get(&c).copied().unwrap_or(0);
                (c, chunk, guarded & range, guarded & other & !range, other)
            })
            .collect();
        for &(_, chunk, range, other, _) in &targets {
            chunk.clean.fetch_and(!(range | other), SeqCst);
        }
        let now = mem.now_ms();
        for &(c, chunk, range, other, _) in &targets {
            let open = range | other;
            let mut blocks = blocks_of(c, open).peekable();
            while let Some(at) = blocks.next() {
                let mut end = at + 1;
                while blocks.next_if_eq(&end).is_some() {
                    end += 1;
                }
                if !mem.protect(at, end, false) {
                    for block in at..end {
                        mem.protect(block, block + 1, false);
                    }
                }
            }
            chunk.protected.fetch_and(!open, SeqCst);
            if cause != Cause::Mapped && hot.threshold != 0 {
                for block in blocks_of(c, open) {
                    chunk.heat_up(block, now, hot);
                }
            }
            opened.any |= range != 0;
            opened.aliases += other.count_ones() as usize;
        }
        if aliases {
            // The range's views are no longer guarded together.
            for &(c, chunk, _, _, views) in &targets {
                let mut forget = views;
                for &block in &wanted {
                    if block / CHUNK == c {
                        forget |= bit(block);
                    }
                }
                chunk.aliased.fetch_and(!forget, SeqCst);
            }
        }
        opened._held = held;
        opened
    }

    /// What blocks `[first, last)` show is new (mapped or unmapped by the
    /// runtime): read-write, and no longer guarded nor known unmapped.
    pub(crate) fn remapped(&self, first: usize, last: usize) {
        let span = self.existing(first, last);
        if span.is_empty() {
            return;
        }
        let mut held = Held::default();
        for (c, chunk) in &span {
            let mask = span_mask(*c, first, last);
            wait_take(chunk, mask);
            held.push(*c, chunk.clone(), mask);
        }
        for (c, chunk, mask) in &held.parts {
            for word in [&chunk.protected, &chunk.clean, &chunk.absent, &chunk.aliased, &chunk.resting] {
                word.fetch_and(!mask, SeqCst);
            }
            for block in blocks_of(*c, *mask) {
                let i = block % CHUNK;
                chunk.armed[i].store(0, Relaxed);
                chunk.heat[i].store(0, Relaxed);
                chunk.rest[i].store(0, Relaxed);
            }
        }
        drop(held);
        // Chunks left with nothing to remember are forgotten, when no one
        // else holds them (no one can take one while the map is written).
        let idle: Vec<usize> = span.iter().filter(|(_, chunk)| chunk.idle()).map(|(c, _)| *c).collect();
        drop(span);
        if idle.is_empty() {
            return;
        }
        let mut map = self.write();
        for c in idle {
            if map.get(&c).is_some_and(|chunk| Arc::strong_count(chunk) == 1 && chunk.idle()) {
                map.remove(&c);
            }
        }
    }

    /// The state of `block`, for tests.
    #[cfg(test)]
    pub(crate) fn state(&self, block: usize) -> State {
        let Some(chunk) = self.chunk(block / CHUNK) else {
            return State::default();
        };
        let b = bit(block);
        let on = |word: &AtomicU64| word.load(SeqCst) & b != 0;
        State {
            protected: on(&chunk.protected),
            clean: on(&chunk.clean),
            absent: on(&chunk.absent),
            aliased: on(&chunk.aliased),
            resting: on(&chunk.resting),
            leased: on(&chunk.leased),
            heat: chunk.heat[block % CHUNK].load(Relaxed),
        }
    }

    /// Chunks held, for tests.
    #[cfg(test)]
    pub(crate) fn chunks(&self) -> usize {
        self.read().len()
    }
}

/// A block's state ([`Table::state`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct State {
    pub(crate) protected: bool,
    pub(crate) clean: bool,
    pub(crate) absent: bool,
    pub(crate) aliased: bool,
    pub(crate) resting: bool,
    pub(crate) leased: bool,
    pub(crate) heat: u8,
}

#[cfg(test)]
mod tests {
    //! The guard's protocol against a simulated memory: views of physical
    //! pages with a protection each, writes that fault into the handler
    //! ([`Table::open`]) when they meet a read-only view, and host copies
    //! that take what checks report (numbered as the parent's journal does).

    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    /// Views per page past which they are not guarded together (the
    /// parent's `MANY_VIEWS`).
    const MANY: usize = 64;

    /// No page shown: the block is no view (a placeholder).
    const NONE: usize = usize::MAX;

    /// What a check's [`Memory::steady`] runs first, once, on a block of
    /// its range: a change made by another thread at that moment.
    type Hook = Box<dyn FnOnce(&Sim) + Send>;

    /// Blocks `[base, base + len)` of views over physical pages.
    struct Sim {
        base: usize,
        /// By view block: read-only, committed, the page mapped there
        /// ([`NONE`]: none), the page the views table says it shows (told
        /// after the mapping, as the runtime does), and whether a new view
        /// (allocation) starts there.
        ro: Vec<AtomicBool>,
        committed: Vec<AtomicBool>,
        mapped: Vec<AtomicUsize>,
        page: Vec<AtomicUsize>,
        starts: Vec<bool>,
        /// By page: its content, the number of writes it took.
        bytes: Vec<AtomicU64>,
        /// Protection changes and writes exclude each other, as a change of
        /// page tables and a store do: a store lands before the change or
        /// faults after it.
        tables: RwLock<()>,
        /// Held alone by the runtime around a change of mapping and its
        /// notification (the parent's `title_memory_remapping`).
        mapping: RwLock<()>,
        /// Protection calls made.
        calls: AtomicUsize,
        clock: AtomicU32,
        /// Views guarded together.
        together: bool,
        /// A protection call to read-only of this block waits, once the
        /// block is read-only, until it is sent on.
        pause: Mutex<Option<(usize, mpsc::Receiver<()>, mpsc::Sender<()>)>>,
        /// Run by the first [`Memory::steady`] over this block.
        hook: Mutex<Option<(usize, Hook)>>,
    }

    impl Sim {
        /// `views` views of `pages` pages each, one after another: block
        /// `k` of a view shows page `k`.
        fn new(base: usize, pages: usize, views: usize) -> Sim {
            let len = pages * views;
            let shown: Vec<usize> = (0..len).map(|k| k % pages).collect();
            Sim::laid_out(base, &shown, (0..len).map(|k| k % pages == 0).collect())
        }

        /// Block `base + k` shows page `shown[k]` ([`NONE`]: no view
        /// there yet), each block a view of its own.
        fn with_views(base: usize, shown: &[usize]) -> Sim {
            Sim::laid_out(base, shown, vec![true; shown.len()])
        }

        fn laid_out(base: usize, shown: &[usize], starts: Vec<bool>) -> Sim {
            let pages = shown.iter().filter(|&&p| p != NONE).max().map_or(0, |&p| p + 1);
            Sim {
                base,
                ro: shown.iter().map(|_| AtomicBool::new(false)).collect(),
                committed: shown.iter().map(|_| AtomicBool::new(true)).collect(),
                mapped: shown.iter().map(|&p| AtomicUsize::new(p)).collect(),
                page: shown.iter().map(|&p| AtomicUsize::new(p)).collect(),
                starts,
                bytes: (0..pages).map(|_| AtomicU64::new(0)).collect(),
                tables: RwLock::new(()),
                mapping: RwLock::new(()),
                calls: AtomicUsize::new(0),
                clock: AtomicU32::new(1),
                together: true,
                pause: Mutex::new(None),
                hook: Mutex::new(None),
            }
        }

        /// The page the views table has at view block `base + k`.
        fn page_at(&self, k: usize) -> usize {
            self.page[k].load(SeqCst)
        }

        /// The page mapped at view block `base + k`; a block with none is
        /// not to be written.
        fn mapped_at(&self, k: usize) -> usize {
            let page = self.mapped[k].load(SeqCst);
            assert_ne!(page, NONE, "a write where no view is mapped");
            page
        }

        fn end(&self) -> usize {
            self.base + self.ro.len()
        }

        fn at(&self, block: usize) -> Option<usize> {
            block.checked_sub(self.base).filter(|&k| k < self.ro.len())
        }

        fn content(&self, block: usize) -> u64 {
            match self.mapped[self.at(block).unwrap()].load(SeqCst) {
                NONE => u64::MAX,
                page => self.bytes[page].load(SeqCst),
            }
        }

        /// The title stores to `block`: through the handler if it faults.
        fn store(&self, table: &Table, hot: Hot, block: usize) {
            let k = self.at(block).unwrap();
            loop {
                {
                    let _tables = self.tables.read().unwrap();
                    if !self.ro[k].load(SeqCst) {
                        self.bytes[self.mapped_at(k)].fetch_add(1, SeqCst);
                        return;
                    }
                }
                // The fault handler.
                let opened = table.open(self, hot, block, block + 1, true, Cause::Fault);
                if opened.any {
                    continue;
                }
                let writable = !self.ro[k].load(SeqCst);
                drop(opened);
                assert!(writable, "an access violation the handler let through at block {block}");
            }
        }

        /// The runtime writes `block` through the kernel, which does not
        /// fault: it fails on a read-only view.
        fn kernel_store(&self, table: &Table, hot: Hot, block: usize) -> bool {
            self.kernel_write(table, hot, block, block + 1)
        }

        /// As [`Sim::kernel_store`], for blocks `[from, to)` at once.
        fn kernel_write(&self, table: &Table, hot: Hot, from: usize, to: usize) -> bool {
            drop(table.open(self, hot, from, to, true, Cause::Write));
            let _tables = self.tables.read().unwrap();
            if (from..to).any(|block| self.ro[self.at(block).unwrap()].load(SeqCst)) {
                return false;
            }
            for block in from..to {
                self.bytes[self.mapped_at(self.at(block).unwrap())].fetch_add(1, SeqCst);
            }
            true
        }

        /// The runtime maps view block `block` anew (the same page,
        /// writable), then says so: the block is new, and the page's other
        /// views are to be looked at again (the parent's `views_mapped`).
        fn remap(&self, table: &Table, block: usize) {
            self.show(table, block, self.mapped[self.at(block).unwrap()].load(SeqCst));
        }

        /// The runtime maps view block `block` to show `page`, writable, or
        /// unmaps it ([`NONE`]), as xmem does: the mapping, then
        /// `title_memory_remapped` (the block is new), then the views table
        /// and, for a view, `views_mapped` (every view of the page is
        /// looked at again).
        fn show(&self, table: &Table, block: usize, page: usize) {
            let _changing = self.mapping.write().unwrap();
            self.map(table, block, page);
            if page != NONE {
                self.told(table, block);
            }
        }

        /// [`Sim::show`] up to the views table, with the mapping gate
        /// held by the caller: `views_mapped` is still to come
        /// ([`Sim::told`]).
        fn map(&self, table: &Table, block: usize, page: usize) {
            let k = self.at(block).unwrap();
            {
                let _tables = self.tables.write().unwrap();
                self.mapped[k].store(page, SeqCst);
                self.ro[k].store(false, SeqCst);
            }
            // `title_memory_remapped`: the old view is forgotten, then the
            // blocks' state.
            self.page[k].store(NONE, SeqCst);
            table.remapped(block, block + 1);
            if page == NONE {
                return;
            }
            // `title_memory_view`: the views table, then `views_mapped`.
            self.page[k].store(page, SeqCst);
        }

        /// `views_mapped` for view block `block`.
        fn told(&self, table: &Table, block: usize) {
            for view in self.aliases_of(block) {
                drop(table.open(self, Hot::OFF, view, view + 1, true, Cause::Mapped));
            }
        }
    }

    impl Memory for Sim {
        fn protect(&self, from: usize, to: usize, read_only: bool) -> bool {
            self.calls.fetch_add(1, SeqCst);
            let (Some(a), Some(b)) = (self.at(from), self.at(to - 1)) else {
                return false;
            };
            {
                let _tables = self.tables.write().unwrap();
                // One call cannot span views, nor uncommitted pages.
                if (a + 1..=b).any(|k| self.starts[k]) || (a..=b).any(|k| !self.committed[k].load(SeqCst)) {
                    return false;
                }
                for k in a..=b {
                    self.ro[k].store(read_only, SeqCst);
                }
            }
            if read_only {
                let mut pause = self.pause.lock().unwrap();
                if pause.as_ref().is_some_and(|p| (from..to).contains(&p.0)) {
                    let (_, wait, told) = pause.take().unwrap();
                    drop(pause);
                    told.send(()).unwrap();
                    wait.recv().unwrap();
                }
            }
            true
        }

        fn uncommitted_end(&self, block: usize) -> usize {
            let Some(k) = self.at(block) else { return block };
            if self.committed[k].load(SeqCst) {
                return block;
            }
            let mut end = k;
            while end < self.ro.len() && !self.committed[end].load(SeqCst) && (end == k || !self.starts[end]) {
                end += 1;
            }
            self.base + end
        }

        fn alias_groups(&self, from: usize, to: usize) -> Vec<(usize, Vec<usize>)> {
            if !self.together {
                return Vec::new();
            }
            (from..to)
                .filter_map(|block| {
                    let views = self.aliases_of(block);
                    (2..=MANY).contains(&views.len()).then_some((block, views))
                })
                .collect()
        }

        fn aliases_of(&self, block: usize) -> Vec<usize> {
            let Some(k) = self.at(block) else { return Vec::new() };
            let page = self.page_at(k);
            if page == NONE {
                return Vec::new();
            }
            (0..self.ro.len()).filter(|&v| self.page_at(v) == page).map(|v| self.base + v).collect()
        }

        fn now_ms(&self) -> u32 {
            self.clock.load(SeqCst).max(1)
        }

        fn steady(&self, from: usize, to: usize) -> Option<impl Sized> {
            let hook = {
                let mut hook = self.hook.lock().unwrap();
                if hook.as_ref().is_some_and(|h| (from..to).contains(&h.0)) { hook.take() } else { None }
            };
            if let Some((_, run)) = hook {
                run(self);
            }
            self.mapping.try_read().ok()
        }
    }

    /// Host copies of ranges of view blocks, refreshed as the parent's
    /// callers do: every check is numbered, each block keeps the number of
    /// the last check that found it written, and a copy takes again the
    /// blocks written since its own last refresh.
    struct Copies {
        journal: Mutex<Journal>,
    }

    struct Journal {
        asked: u64,
        written: BTreeMap<usize, u64>,
        /// Per copy: its range, the check it last refreshed at, what it holds.
        copies: Vec<(usize, usize, u64, Vec<u64>)>,
    }

    impl Copies {
        fn new(ranges: &[(usize, usize)]) -> Copies {
            let copies = ranges.iter().map(|&(a, b)| (a, b, 0, vec![u64::MAX; b - a])).collect();
            Copies { journal: Mutex::new(Journal { asked: 0, written: BTreeMap::new(), copies }) }
        }

        /// Refreshes copy `n`; the blocks it took again.
        fn refresh(&self, sim: &Sim, table: &Table, hot: Hot, n: usize) -> Vec<usize> {
            let mut j = self.journal.lock().unwrap();
            let j = &mut *j;
            let (first, last, _, _) = j.copies[n];
            let found = table.check(sim, hot, first, last);
            j.asked += 1;
            for &block in &found {
                j.written.insert(block, j.asked);
            }
            let (_, _, seen, held) = &mut j.copies[n];
            let mut took = Vec::new();
            for block in first..last {
                if j.written.get(&block).is_some_and(|&w| w > *seen) {
                    held[block - first] = sim.content(block);
                    took.push(block);
                }
            }
            *seen = j.asked;
            took
        }

        /// Every copy, refreshed, holds what its memory holds.
        fn verify(&self, sim: &Sim, table: &Table, hot: Hot) {
            let n = self.journal.lock().unwrap().copies.len();
            for k in 0..n {
                self.refresh(sim, table, hot, k);
            }
            let j = self.journal.lock().unwrap();
            for (first, _, _, held) in &j.copies {
                for (i, &have) in held.iter().enumerate() {
                    let block = first + i;
                    assert_eq!(have, sim.content(block), "copy of block {block} missed a write: {:?}", table.state(block));
                }
            }
        }
    }

    /// Runs `f` on a thread, failing if it does not finish in time (a
    /// deadlock).
    fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
        let (done, wait) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let out = f();
            let _ = done.send(());
            out
        });
        match wait.recv_timeout(Duration::from_secs(secs)) {
            Ok(()) => worker.join().unwrap(),
            Err(mpsc::RecvTimeoutError::Disconnected) => match worker.join() {
                Ok(out) => out,
                Err(panic) => std::panic::resume_unwind(panic),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => panic!("deadlock: not done after {secs} s"),
        }
    }

    /// A small deterministic generator.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    #[test]
    fn masks_and_chunk_spans() {
        assert_eq!(span_mask(0, 0, 64), !0);
        assert_eq!(span_mask(1, 0, 64), 0);
        assert_eq!(span_mask(1, 70, 72), 0b11 << 6);
        assert_eq!(span_mask(2, 70, 200), !0);
        assert_eq!(span_mask(3, 70, 200), (1 << 8) - 1);
        assert_eq!(blocks_of(2, 0b1010).collect::<Vec<_>>(), [129, 131]);
        assert_eq!(chunks_of(5, 5), None);
        assert_eq!(chunks_of(63, 65), Some(0..=1));
        // At the top of the address space (a `fread` with a huge count).
        let top = usize::MAX / (64 << 10) + 1;
        assert_eq!(chunks_of(top - 1, top), Some((top - 1) / CHUNK..=(top - 1) / CHUNK));
        assert_ne!(span_mask((top - 1) / CHUNK, top - 1, top), 0);
        assert_eq!(chunk_blocks(usize::MAX).1, usize::MAX);
    }

    #[test]
    fn rests_double_up_to_the_most() {
        let hot = Hot { threshold: 3, window_ms: 10, max_rest: 8 };
        assert_eq!([3, 4, 5, 6, 7, 20].map(|h| hot.rest_for(h)), [1, 2, 4, 8, 8, 8]);
    }

    #[test]
    fn a_check_reports_each_write_once() {
        let sim = Sim::new(1000, 100, 1);
        let table = Table::new();
        let (first, last) = (sim.base, sim.end());
        assert_eq!(table.check(&sim, Hot::OFF, first, last), (first..last).collect::<Vec<_>>());
        assert!(table.state(first + 7).protected && table.state(first + 7).clean);
        assert!(table.check(&sim, Hot::OFF, first, last).is_empty(), "nothing written since");
        let calls = sim.calls.load(SeqCst);
        assert_eq!(calls, 1, "one run, one protection call");
        sim.store(&table, Hot::OFF, first + 70);
        assert!(!table.state(first + 70).protected);
        assert_eq!(table.check(&sim, Hot::OFF, first, last), [first + 70]);
        assert!(table.check(&sim, Hot::OFF, first + 60, first + 80).is_empty());
        assert!(table.known(first + 70) && !table.known(last + 1));
    }

    #[test]
    fn a_run_across_views_is_guarded_view_by_view() {
        let sim = Sim::new(64 * 3 + 5, 10, 3);
        let table = Table::new();
        let (first, last) = (sim.base, sim.end());
        assert_eq!(table.check(&sim, Hot::OFF, first, last).len(), 30);
        assert!((first..last).all(|b| table.state(b).clean));
        assert!(sim.ro.iter().all(|ro| ro.load(SeqCst)));
    }

    #[test]
    fn uncommitted_blocks_are_reported_once_until_committed() {
        let sim = Sim::new(500, 8, 1);
        let table = Table::new();
        for k in 3..6 {
            sim.committed[k].store(false, SeqCst);
        }
        let (first, last) = (sim.base, sim.end());
        assert_eq!(table.check(&sim, Hot::OFF, first, last).len(), 8);
        assert!(table.state(first + 4).absent && !table.state(first + 4).protected);
        assert!(table.check(&sim, Hot::OFF, first, last).is_empty(), "absent blocks are skipped");
        assert!(table.known(first + 3), "absent is known view memory");
        // An ordinary commit, which the runtime does not tell.
        sim.committed[4].store(true, SeqCst);
        assert_eq!(table.check(&sim, Hot::OFF, first, last), [first + 4]);
        assert!(table.check(&sim, Hot::OFF, first, last).is_empty());
    }

    #[test]
    fn a_write_through_another_view_is_reported_at_every_view() {
        let sim = Sim::new(64 * 7 + 60, 4, 2);
        let table = Table::new();
        let one = (sim.base, sim.base + 4);
        let two = (sim.base + 4, sim.base + 8);
        assert_eq!(table.check(&sim, Hot::OFF, one.0, one.1).len(), 4);
        // The other view was guarded with the first, but not noted clean.
        assert!(table.state(two.0).protected && !table.state(two.0).clean && table.state(two.0).aliased);
        assert_eq!(table.check(&sim, Hot::OFF, two.0, two.1).len(), 4, "the second view's first check");
        assert!(table.check(&sim, Hot::OFF, one.0, one.1).is_empty());
        assert!(table.check(&sim, Hot::OFF, two.0, two.1).is_empty());
        sim.store(&table, Hot::OFF, two.0 + 1);
        assert_eq!(table.check(&sim, Hot::OFF, one.0, one.1), [one.0 + 1]);
        assert_eq!(table.check(&sim, Hot::OFF, two.0, two.1), [two.0 + 1]);
        // Told rather than faulted: the same.
        assert!(sim.kernel_store(&table, Hot::OFF, one.0 + 2));
        assert_eq!(table.check(&sim, Hot::OFF, two.0, two.1), [two.0 + 2]);
        assert_eq!(table.check(&sim, Hot::OFF, one.0, one.1), [one.0 + 2]);
    }

    #[test]
    fn views_left_apart_are_guarded_one_by_one() {
        let mut sim = Sim::new(64, 2, 2);
        sim.together = false;
        let table = Table::new();
        assert_eq!(table.check(&sim, Hot::OFF, 64, 66).len(), 2);
        assert!(!sim.ro[2].load(SeqCst), "the other view is left alone");
    }

    /// A check that cannot lease a block (someone opens it) reports it and
    /// leaves it alone: it does not wait, and does not note it clean.
    #[test]
    fn a_check_reports_a_leased_block_and_leaves_it() {
        let sim = Sim::new(256, 4, 1);
        let table = Table::new();
        table.check(&sim, Hot::OFF, 256, 260);
        sim.store(&table, Hot::OFF, 257);
        let chunk = table.chunk(4).unwrap();
        wait_take(&chunk, bit(257));
        assert_eq!(table.check(&sim, Hot::OFF, 256, 260), [257]);
        assert!(!table.state(257).protected && !table.state(257).clean);
        chunk.leased.fetch_and(!bit(257), Release);
        assert_eq!(table.check(&sim, Hot::OFF, 256, 260), [257], "reported until guarded");
        assert!(table.state(257).clean);
        assert!(table.check(&sim, Hot::OFF, 256, 260).is_empty());
    }

    /// A write that faults while a check is guarding its block waits for the
    /// check, then opens the block: it neither crashes nor is lost.
    #[test]
    fn a_fault_during_guarding_waits_and_opens() {
        within(30, || {
            let sim = Arc::new(Sim::new(128, 3, 1));
            let table = Arc::new(Table::new());
            let (go, wait) = mpsc::channel();
            let (told, paused) = mpsc::channel();
            *sim.pause.lock().unwrap() = Some((129, wait, told));
            let checker = {
                let (sim, table) = (sim.clone(), table.clone());
                std::thread::spawn(move || table.check(&*sim, Hot::OFF, 128, 131))
            };
            paused.recv().unwrap();
            // Read-only now, its state not yet noted, its lease held.
            assert!(sim.ro[1].load(SeqCst) && table.state(129).leased);
            let stored = Arc::new(AtomicBool::new(false));
            let writer = {
                let (sim, table, stored) = (sim.clone(), table.clone(), stored.clone());
                std::thread::spawn(move || {
                    sim.store(&table, Hot::OFF, 129);
                    stored.store(true, SeqCst);
                })
            };
            std::thread::sleep(Duration::from_millis(50));
            assert!(!stored.load(SeqCst), "the write landed while its block was being guarded");
            go.send(()).unwrap();
            assert_eq!(checker.join().unwrap(), [128, 129, 130]);
            writer.join().unwrap();
            assert!(stored.load(SeqCst));
            assert_eq!(table.check(&*sim, Hot::OFF, 128, 131), [129]);
        });
    }

    #[test]
    fn a_fault_outside_the_guard_is_not_taken() {
        let sim = Sim::new(64, 4, 1);
        let table = Table::new();
        let opened = table.open(&sim, Hot::OFF, 66, 67, true, Cause::Fault);
        assert!(!opened.any && opened._held.parts.is_empty());
        table.check(&sim, Hot::OFF, 64, 66);
        let opened = table.open(&sim, Hot::OFF, 66, 67, true, Cause::Fault);
        assert!(!opened.any, "a block of a known chunk that is not ours");
        assert!(opened._held.has(66), "held until the handler looked at the page");
        drop(opened);
        assert!(!table.state(66).leased);
    }

    /// A view of a block's page mapped while a check guards the block
    /// (after the check made its chunk, before it takes its lease) is
    /// guarded with it: the check asks the views of the block's pages under
    /// its lease. Asked before, the new view stayed writable while the
    /// block was noted clean, and a write through the view was lost.
    #[test]
    fn a_view_mapped_while_a_check_guards_its_page_is_guarded_too() {
        within(30, || {
            // Block 640 shows page 0; 710, in the next chunk, nothing yet.
            let (b, v) = (640, 710);
            let mut shown = vec![NONE; 80];
            shown[b - 640] = 0;
            let sim = Sim::with_views(640, &shown);
            let table = Arc::new(Table::new());
            let copies = Copies::new(&[(b, b + 1)]);
            let mapper = table.clone();
            *sim.hook.lock().unwrap() = Some((b, Box::new(move |sim: &Sim| sim.show(&mapper, v, 0))));
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 0), [b]);
            assert!(sim.hook.lock().unwrap().is_none(), "the view was not mapped during the check");
            assert!(table.state(b).clean);
            assert!(sim.ro[v - 640].load(SeqCst), "the new view was left writable over a clean block");
            assert!(table.state(v).aliased && table.state(b).aliased);
            sim.store(&table, Hot::OFF, v);
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 0), [b], "the write through the new view");
            copies.verify(&sim, &table, Hot::OFF);
        });
    }

    /// An opening that finds a view of its pages without state (its chunk
    /// forgotten when the view was unmapped, and the view mapped again)
    /// leases and opens it with the rest, though a check guards it and
    /// notes it clean while the opening waits for an earlier lease. Left
    /// out, the view stayed clean while the opening gave write access to
    /// its pages at another view, and the write there was lost to it.
    #[test]
    fn a_view_guarded_while_an_opening_waits_for_its_leases_is_opened_too() {
        within(30, || {
            // Blocks 640 and 641 show pages 1 and 2; 642 and 710 (the
            // next chunk) page 0.
            let (x0, x1, b, v) = (640, 641, 642, 710);
            let mut shown = vec![NONE; 80];
            shown[x0 - 640] = 1;
            shown[x1 - 640] = 2;
            shown[b - 640] = 0;
            shown[v - 640] = 0;
            let sim = Arc::new(Sim::with_views(640, &shown));
            let table = Arc::new(Table::new());
            let copies = Copies::new(&[(x0, b + 1), (v, v + 1)]);
            copies.refresh(&sim, &table, Hot::OFF, 0);
            assert!(table.state(b).clean && table.state(b).aliased && table.state(v).aliased);
            // Unmapped: its chunk, idle, is forgotten; the block at the
            // other view stays guarded with its views.
            sim.show(&table, v, NONE);
            assert_eq!(table.chunks(), 1);
            assert!(table.state(b).clean && table.state(b).aliased);
            // Someone holds x1 (a fault there, say).
            let chunk = table.chunk(x0 / CHUNK).unwrap();
            wait_take(&chunk, bit(x1));
            // Mapped again, and while the views table has it but before the
            // runtime says so, the runtime writes x0..=b: the opening sees
            // the view with no state, takes x0 and waits for x1.
            let changing = sim.mapping.write().unwrap();
            sim.map(&table, v, 0);
            let writer = {
                let (sim, table) = (sim.clone(), table.clone());
                std::thread::spawn(move || assert!(sim.kernel_write(&table, Hot::OFF, x0, b + 1)))
            };
            while !table.state(x0).leased {
                std::thread::yield_now();
            }
            sim.told(&table, v);
            drop(changing);
            // A check guards the new view with b, and notes it clean.
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 1), [v]);
            assert!(table.state(v).clean && table.state(b).protected);
            chunk.leased.fetch_and(!bit(x1), Release);
            writer.join().unwrap();
            assert!(!table.state(v).clean, "the view stayed clean while its pages were written at another");
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 1), [v], "the write at b, seen at the view");
            copies.verify(&sim, &table, Hot::OFF);
            assert!((640..720).all(|b| !table.state(b).leased), "a lease was left held");
        });
    }

    /// An opening asks the views of its pages again under its leases: a
    /// view mapped after it first asked, guarded with the opening's blocks
    /// and noted clean by a check while the opening waits for an earlier
    /// lease, is opened with the rest. Not asked again, the view stayed
    /// clean while the opening gave write access to its pages elsewhere.
    #[test]
    fn a_view_mapped_while_an_opening_waits_for_its_leases_is_opened_too() {
        within(30, || {
            // Blocks 640 and 641 show pages 1 and 2; 642 and 643 page 0;
            // 710 (the next chunk) nothing yet.
            let (x0, x1, b, w1, w2) = (640, 641, 642, 643, 710);
            let mut shown = vec![NONE; 80];
            shown[x0 - 640] = 1;
            shown[x1 - 640] = 2;
            shown[b - 640] = 0;
            shown[w1 - 640] = 0;
            let sim = Arc::new(Sim::with_views(640, &shown));
            let table = Arc::new(Table::new());
            let copies = Copies::new(&[(x0, w1 + 1), (w2, w2 + 1)]);
            copies.refresh(&sim, &table, Hot::OFF, 0);
            assert!(table.state(b).clean && table.state(b).aliased && table.state(w1).aliased);
            // Someone holds x1; the runtime writes x0..=b, and the opening,
            // having asked the views of b's page, takes x0 and waits.
            let chunk = table.chunk(x0 / CHUNK).unwrap();
            wait_take(&chunk, bit(x1));
            let writer = {
                let (sim, table) = (sim.clone(), table.clone());
                std::thread::spawn(move || assert!(sim.kernel_write(&table, Hot::OFF, x0, b + 1)))
            };
            while !table.state(x0).leased {
                std::thread::yield_now();
            }
            // A new view of page 0, told (b and w1 opened), then guarded
            // with them by a check that notes it clean.
            sim.show(&table, w2, 0);
            assert!(!table.state(b).protected && !table.state(b).aliased);
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 1), [w2]);
            assert!(table.state(w2).clean && table.state(b).protected && table.state(b).aliased);
            chunk.leased.fetch_and(!bit(x1), Release);
            writer.join().unwrap();
            assert!(!table.state(w2).clean, "the new view stayed clean while its pages were written at another");
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 1), [w2], "the write at b, seen at the new view");
            copies.verify(&sim, &table, Hot::OFF);
            assert!((640..720).all(|b| !table.state(b).leased), "a lease was left held");
        });
    }

    /// An opening opens only the views its pages have under its leases: a
    /// view it asked before, mapped to other pages since and guarded with
    /// their views while the opening waits for an earlier lease, is left
    /// guarded. Opened, it was writable while those views were clean.
    #[test]
    fn a_view_moved_away_while_an_opening_waits_for_its_leases_is_left_guarded() {
        within(30, || {
            // Blocks 640 and 641 show pages 1 and 2; 642 and 643 page 0;
            // 710 (the next chunk) page 3.
            let (x0, x1, b, s, y) = (640, 641, 642, 643, 710);
            let mut shown = vec![NONE; 80];
            shown[x0 - 640] = 1;
            shown[x1 - 640] = 2;
            shown[b - 640] = 0;
            shown[s - 640] = 0;
            shown[y - 640] = 3;
            let sim = Arc::new(Sim::with_views(640, &shown));
            let table = Arc::new(Table::new());
            let copies = Copies::new(&[(x0, s + 1), (y, y + 1)]);
            copies.refresh(&sim, &table, Hot::OFF, 0);
            assert!(table.state(b).clean && table.state(b).aliased && table.state(s).aliased);
            // Someone holds x1; the runtime writes x0..=b, and the opening,
            // having asked the views of b's page (b and s), takes x0 and
            // waits.
            let chunk = table.chunk(x0 / CHUNK).unwrap();
            wait_take(&chunk, bit(x1));
            let writer = {
                let (sim, table) = (sim.clone(), table.clone());
                std::thread::spawn(move || assert!(sim.kernel_write(&table, Hot::OFF, x0, b + 1)))
            };
            while !table.state(x0).leased {
                std::thread::yield_now();
            }
            // s shows page 3 now, and a check guards it with y and notes
            // y clean.
            sim.show(&table, s, 3);
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 1), [y]);
            assert!(table.state(y).clean && table.state(s).protected && table.state(s).aliased);
            chunk.leased.fetch_and(!bit(x1), Release);
            writer.join().unwrap();
            assert!(sim.ro[s - 640].load(SeqCst), "a view of other pages was opened while their views were clean");
            sim.store(&table, Hot::OFF, s);
            assert_eq!(copies.refresh(&sim, &table, Hot::OFF, 1), [y], "the write at s, seen at y");
            copies.verify(&sim, &table, Hot::OFF);
            assert!((640..720).all(|b| !table.state(b).leased), "a lease was left held");
        });
    }

    #[test]
    fn hot_blocks_rest_longer_each_time_and_cool_down() {
        let hot = Hot { threshold: 2, window_ms: 5, max_rest: 4 };
        let sim = Sim::new(320, 2, 1);
        let table = Table::new();
        let block = 320;
        table.check(&sim, hot, 320, 322);
        // Written right after every check: a probe (protected) or a rest.
        let mut pattern = String::new();
        for _ in 0..24 {
            let resting_before = table.state(block).resting;
            sim.store(&table, hot, block);
            let found = table.check(&sim, hot, 320, 322);
            assert_eq!(found, [block], "a hot block is reported at every check");
            let s = table.state(block);
            pattern.push(if s.protected { 'P' } else { 'r' });
            assert!(!s.clean || s.protected);
            let _ = resting_before;
        }
        // Two quick writes heat it to the threshold; then rests of 1, 2, 4,
        // 4... checks, each followed by a probe.
        assert_eq!(&pattern[..18], "PrPrrPrrrrPrrrrPrr", "{pattern}");
        let calls = sim.calls.load(SeqCst);
        // Resting checks make no protection calls, nor do their writes fault.
        let checks_resting = pattern.matches('r').count();
        assert!(checks_resting >= 14 && calls < 2 * 24, "{calls} calls");
        // Written long after being guarded: cold again.
        while !table.state(block).protected {
            table.check(&sim, hot, 320, 322);
        }
        sim.clock.fetch_add(100, SeqCst);
        sim.store(&table, hot, block);
        assert_eq!(table.state(block).heat, 0);
        assert_eq!(table.check(&sim, hot, 320, 322), [block]);
        assert!(table.state(block).protected && table.state(block).clean, "guarded again at once");
        assert!(table.check(&sim, hot, 320, 322).is_empty());
    }

    #[test]
    fn a_resting_block_is_known_view_memory_and_remapping_forgets_it() {
        let hot = Hot { threshold: 1, window_ms: 5, max_rest: 8 };
        let sim = Sim::new(640, 1, 1);
        let table = Table::new();
        table.check(&sim, hot, 640, 641);
        sim.store(&table, hot, 640);
        table.check(&sim, hot, 640, 641);
        let s = table.state(640);
        assert!(s.resting && !s.protected && table.known(640));
        sim.remap(&table, 640);
        assert_eq!(table.state(640), State::default());
        assert_eq!(table.chunks(), 0, "an idle chunk is forgotten");
    }

    #[test]
    fn remapping_forgets_guards_and_idle_chunks() {
        let sim = Sim::new(64 * 9, 130, 1);
        let table = Table::new();
        let (first, last) = (sim.base, sim.end());
        table.check(&sim, Hot::OFF, first, last);
        assert_eq!(table.chunks(), 3);
        // The mapping changed under the guard: new and writable.
        {
            let _tables = sim.tables.write().unwrap();
            for ro in &sim.ro[..64] {
                ro.store(false, SeqCst);
            }
        }
        table.remapped(first, first + 64);
        assert_eq!(table.chunks(), 2);
        assert_eq!(table.check(&sim, Hot::OFF, first, last), (first..first + 64).collect::<Vec<_>>());
        table.remapped(0, usize::MAX / (64 << 10) + 1);
        assert_eq!(table.chunks(), 0);
    }

    /// Leases are exclusive, and waiters taking them in ascending order
    /// while checks try for them never deadlock.
    #[test]
    fn leases_exclude_each_other_without_deadlock() {
        within(60, || {
            let chunks: Arc<Vec<Arc<Chunk>>> = Arc::new((0..4).map(|_| Arc::new(Chunk::new())).collect());
            let inside: Arc<Vec<AtomicU32>> = Arc::new((0..4 * CHUNK).map(|_| AtomicU32::new(0)).collect());
            let threads: Vec<_> = (0..8)
                .map(|t| {
                    let (chunks, inside) = (chunks.clone(), inside.clone());
                    std::thread::spawn(move || {
                        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (t as u64 + 1));
                        for _ in 0..20_000 {
                            let a = rng.below(4 * CHUNK);
                            let b = (a + 1 + rng.below(90)).min(4 * CHUNK);
                            let mut held = Held::default();
                            for c in chunks_of(a, b).unwrap() {
                                let mask = span_mask(c, a, b);
                                let got = if t % 3 == 0 {
                                    try_take(&chunks[c], mask)
                                } else {
                                    wait_take(&chunks[c], mask);
                                    mask
                                };
                                held.push(c, chunks[c].clone(), got);
                            }
                            for block in a..b {
                                if held.has(block) {
                                    assert_eq!(inside[block].fetch_add(1, SeqCst), 0, "two holders of block {block}");
                                }
                            }
                            std::hint::spin_loop();
                            for block in a..b {
                                if held.has(block) {
                                    inside[block].fetch_sub(1, SeqCst);
                                }
                            }
                        }
                    })
                })
                .collect();
            for thread in threads {
                thread.join().unwrap();
            }
            assert!(chunks.iter().all(|c| c.leased.load(SeqCst) == 0));
        });
    }

    #[test]
    fn a_waiter_takes_the_free_blocks_below_a_held_one_first() {
        let chunk = Arc::new(Chunk::new());
        assert_eq!(try_take(&chunk, 0b0100), 0b0100);
        assert_eq!(try_take(&chunk, 0b0110), 0b0010, "only what is free");
        let waiter = {
            let chunk = chunk.clone();
            std::thread::spawn(move || wait_take(&chunk, 0b1001))
        };
        while chunk.leased.load(SeqCst) & 1 == 0 {
            std::thread::yield_now();
        }
        // Block 3 is free, but past nothing held: taken too.
        waiter.join().unwrap();
        assert_eq!(chunk.leased.load(SeqCst), 0b1111);
        let blocked = {
            let chunk = chunk.clone();
            std::thread::spawn(move || wait_take(&chunk, 0b1_0101))
        };
        std::thread::sleep(Duration::from_millis(30));
        // Waiting for block 0 (held), it has taken nothing above it.
        assert_eq!(chunk.leased.load(SeqCst) & 0b1_0000, 0);
        chunk.leased.fetch_and(!0b0101, Release);
        blocked.join().unwrap();
        assert_eq!(chunk.leased.load(SeqCst), 0b1_1111);
    }

    /// Title threads write (some views of the same pages), the runtime
    /// writes through the kernel and remaps views, and copies refresh all
    /// the while from two threads: once all is quiet, every copy holds what
    /// its memory holds. With hot blocks resting and without.
    fn stress(hot: Hot, seed: u64, moves: bool) {
        within(120, move || {
            // Three views of the same 150 pages: 450 blocks over chunk
            // boundaries.
            let sim = Arc::new(Sim::new(64 * 11 + 37, 150, 3));
            let table = Arc::new(Table::new());
            let (first, last) = (sim.base, sim.end());
            let copies = Arc::new(Copies::new(&[
                (first, first + 150),
                (first + 150, first + 300),
                (first + 300, last),
                (first + 40, first + 90),
                (first + 140, first + 170),
                (first + 299, first + 301),
            ]));
            let stop = Arc::new(AtomicBool::new(false));
            let mut threads = Vec::new();
            for t in 0..4u64 {
                let (sim, table, stop) = (sim.clone(), table.clone(), stop.clone());
                threads.push(std::thread::spawn(move || {
                    let mut rng = Rng(seed ^ (t + 1).wrapping_mul(0x2545_F491_4F6C_DD1D));
                    let mut n = 0;
                    while !stop.load(Relaxed) || n < 2000 {
                        // A few blocks are written all the time.
                        let block = if rng.below(4) == 0 { first + rng.below(8) * 50 } else { first + rng.below(450) };
                        match (t, rng.below(40)) {
                            (3, 0) => sim.remap(&table, block),
                            // The view of a block moved to another page:
                            // views of pages come and go.
                            (3, 1) if moves => sim.show(&table, block, rng.below(150)),
                            (3, k) if k < 20 => {
                                sim.kernel_store(&table, hot, block);
                            }
                            _ => sim.store(&table, hot, block),
                        }
                        if rng.below(16) == 0 {
                            sim.clock.fetch_add(1, SeqCst);
                        }
                        n += 1;
                    }
                }));
            }
            let refreshes = Arc::new(AtomicUsize::new(0));
            for t in 0..2u64 {
                let (sim, table, copies, stop, refreshes) =
                    (sim.clone(), table.clone(), copies.clone(), stop.clone(), refreshes.clone());
                threads.push(std::thread::spawn(move || {
                    let mut rng = Rng(seed ^ (t + 7).wrapping_mul(0x9E37_79B9));
                    while !stop.load(Relaxed) {
                        copies.refresh(&sim, &table, hot, rng.below(6));
                        refreshes.fetch_add(1, Relaxed);
                    }
                }));
            }
            std::thread::sleep(Duration::from_millis(400));
            stop.store(true, SeqCst);
            for thread in threads {
                thread.join().unwrap();
            }
            assert!(refreshes.load(SeqCst) > 50);
            copies.verify(&sim, &table, hot);
            // And again after another round of writes, all of them seen.
            for block in (first..last).step_by(7) {
                sim.store(&table, hot, block);
            }
            copies.verify(&sim, &table, hot);
            assert!((first..last).all(|b| !table.state(b).leased), "a lease was left held");
        });
    }

    #[test]
    fn copies_miss_no_write_under_contention() {
        for seed in [1, 0xDEAD_BEEF, 0x1234_5678_9ABC] {
            stress(Hot::OFF, seed, false);
        }
    }

    #[test]
    fn copies_miss_no_write_with_hot_blocks_resting() {
        for seed in [3, 0xC0FF_EE11, 0x0BAD_F00D] {
            stress(Hot { threshold: 2, window_ms: 3, max_rest: 4 }, seed, false);
            stress(Hot::DEFAULT, seed, false);
        }
    }

    /// As [`copies_miss_no_write_under_contention`], with views mapped to
    /// other pages all the while: a page's views come and go between a
    /// check's and an opening's steps.
    #[test]
    fn copies_miss_no_write_while_views_come_and_go() {
        for seed in [5, 0xFACE_B00C, 0x5EED_0000_0001] {
            stress(Hot::OFF, seed, true);
            stress(Hot::DEFAULT, seed, true);
        }
    }

    /// Faults on different blocks do not wait for one another, nor for a
    /// check of other blocks: many threads fault on their own blocks while
    /// checks guard them again, and all finish.
    #[test]
    fn faults_on_many_threads_all_go_through() {
        within(60, || {
            let sim = Arc::new(Sim::new(64 * 40, 256, 1));
            let table = Arc::new(Table::new());
            let (first, last) = (sim.base, sim.end());
            table.check(&*sim, Hot::OFF, first, last);
            let stop = Arc::new(AtomicBool::new(false));
            let checker = {
                let (sim, table, stop) = (sim.clone(), table.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut n = 0;
                    while !stop.load(Relaxed) {
                        table.check(&*sim, Hot::OFF, first, last);
                        n += 1;
                    }
                    n
                })
            };
            let writers: Vec<_> = (0..8)
                .map(|t| {
                    let (sim, table) = (sim.clone(), table.clone());
                    std::thread::spawn(move || {
                        for k in 0..4000 {
                            sim.store(&table, Hot::OFF, first + t * 32 + k % 32);
                        }
                    })
                })
                .collect();
            for writer in writers {
                writer.join().unwrap();
            }
            stop.store(true, SeqCst);
            assert!(checker.join().unwrap() > 0);
            let total: u64 = sim.bytes.iter().map(|b| b.load(SeqCst)).sum();
            assert_eq!(total, 8 * 4000);
        });
    }
}
