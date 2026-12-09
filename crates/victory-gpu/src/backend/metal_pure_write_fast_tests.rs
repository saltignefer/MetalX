use super::*;
use crate::backend::metal_memory::Words;
use crate::backend::metal_pure_slots::POOL_RANGE_PAGE as PAGE;
use crate::descriptor::{SlotScope, SlotStamp};

/// A heap's pool rewrite parts, owned.
struct Heap {
    ranges: PoolRanges,
    marked: SlotBits,
    tables: Option<ViewTables>,
    entries: Vec<DescriptorEntry>,
    stamps: Vec<SlotStamp>,
    shadow: Option<Vec<SlotStamp>>,
}

impl Heap {
    fn new(count: u32, tables: bool, shadow: bool) -> Self {
        Self {
            ranges: PoolRanges::default(),
            marked: SlotBits::default(),
            tables: tables.then(|| ViewTables::new(Words::owned(ViewTables::bytes(count).div_ceil(4)), count)),
            entries: vec![DescriptorEntry::NULL; count as usize],
            stamps: (0..count).map(|_| SlotStamp::default()).collect(),
            shadow: shadow.then(|| (0..count).map(|_| SlotStamp::default()).collect()),
        }
    }

    fn parts(&mut self, index: u32) -> Parts<'_> {
        Parts {
            ranges: &mut self.ranges,
            marked: &self.marked,
            tables: self.tables.as_mut(),
            entry: self.entries.as_mut_ptr().wrapping_add(index as usize),
            stamp: self.stamps.get(index as usize).map(SlotStampRef::from),
            shadow: self.shadow.as_ref().and_then(|s| s.get(index as usize)).map(SlotStampRef::from),
            flat_v5_clean: None,
        }
    }

    /// The pass's general write of a pool answer, as far as the pool parts
    /// go (`pure_write` after its fast branch, `Index::Full`).
    fn general(&mut self, index: u32, answer: &Answer) {
        withdraw_all(self, index);
        self.ranges.set_counted(index, Some(((answer.va, answer.va + answer.bytes), answer.key)), false);
        self.marked.set(index);
        if let Some(tables) = &mut self.tables { tables.set(index, answer.table.0, answer.table.1); }
        self.entries[index as usize] = answer.entry;
    }

    /// The caller's publication after a write (not after a kept slot).
    fn publish(&self, index: u32, answer: &Answer) {
        let scope = SlotScope::Pool(answer.va, answer.bytes, answer.memory);
        self.stamps[index as usize].publish_scoped(answer.key, 1, None, scope);
        if let Some(shadow) = &self.shadow { shadow[index as usize].publish_scoped(answer.key, 1, None, scope); }
    }

    /// Everything the rewrite may change, comparable.
    #[allow(clippy::type_complexity)]
    fn state(&self) -> ((Vec<(u64, u64, [u32; 2])>, Vec<(u64, Vec<u32>, usize)>, usize), Vec<u32>, Vec<(u64, u32)>,
        Vec<DescriptorEntry>, Vec<(bool, bool)>) {
        let n = self.entries.len() as u32;
        let stamp = |s: &SlotStamp, i: u32| (s.is_published(), self.ranges.get(i).is_some_and(|(lo, hi)| {
            s.is_pool_publication(self.ranges.key(i).unwrap_or_default(), lo, hi - lo, MEMORY)
        }));
        (
            self.ranges.snapshot(),
            self.marked.iter().collect(),
            (0..n).map(|i| self.tables.as_ref().map_or((0, 0), |t| t.get(i))).collect(),
            self.entries.clone(),
            (0..n).map(|i| {
                let (p, q) = stamp(&self.stamps[i as usize], i);
                let shadow = self.shadow.as_ref().map_or((false, false), |s| stamp(&s[i as usize], i));
                (p && q, shadow.0 && shadow.1)
            }).collect(),
        )
    }
}

/// The off path's kept check, written out apart from [`plan`]: `pure_kept`
/// (the entry, then `pool_slot_indexed`, then
/// `SlotStamp::keep_pool_publications`, which clears the helper's marks).
fn reference_kept(heap: &Heap, index: u32, answer: &Answer) -> bool {
    let i = index as usize;
    heap.entries[i] == answer.entry
        && answer.bytes != 0
        && heap.ranges.get(index) == Some((answer.va, answer.va + answer.bytes))
        && heap.ranges.key(index) == Some(answer.key)
        && heap.marked.contains(index)
        && heap.tables.as_ref().is_none_or(|t| t.get(index) == answer.table)
        && SlotStamp::keep_pool_publications(heap.stamps.get(i), heap.shadow.as_ref().and_then(|s| s.get(i)),
            answer.key, answer.va, answer.bytes, answer.memory)
}

/// The off path's rewrite decision without [`plan`]: kept, else the pool
/// rewrite (`pure_write`'s fast branch) for a slot with a range and its bit,
/// else the general write. `None`: kept; else whether the entry changed.
fn reference_off(heap: &mut Heap, index: u32, answer: &Answer, keep: bool, memo: bool, counts: &mut FastWriteTotals)
    -> Option<bool> {
    if keep && reference_kept(heap, index, answer) {
        counts.pure_was_pool += 1;
        counts.pure_fast_safe += 1;
        return None;
    }
    if heap.ranges.get(index).is_some() && heap.marked.contains(index) {
        return Some(unsafe {
            rewrite(heap.parts(index), index, answer.key, (answer.va, answer.va + answer.bytes), || answer.table,
                answer.entry, memo, counts, |_| {})
        });
    }
    let written = heap.entries[index as usize] != answer.entry;
    heap.general(index, answer);
    Some(written)
}

fn withdraw_all(heap: &Heap, index: u32) {
    withdraw(heap.stamps.get(index as usize).map(SlotStampRef::from));
    withdraw(heap.shadow.as_ref().and_then(|s| s.get(index as usize)).map(SlotStampRef::from));
}

const MEMORY: SlotMemory = SlotMemory { title: 7, wrappers: 3 };

fn answer(key: u32, va: u64, bytes: u64) -> Answer {
    Answer {
        key: [key, 1], va, bytes,
        entry: DescriptorEntry::buffer(0x1_0000_0000 + va, bytes),
        table: (0x2_0000_0000 + va, (bytes as u32) & 0xfff),
        memory: MEMORY,
    }
}

/// A small deterministic generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The next answer for a slot now at `at` (`None`: fresh), as the title's
/// ring buffers move: mostly the next constant buffer of the same 64 KiB
/// page, sometimes another page, the same answer, or a long range.
fn next_answer(rng: &mut Rng, at: Option<Answer>) -> Answer {
    let key = 1 + rng.below(4) as u32;
    let Some(at) = at else { return answer(key, 0x4000_0000 + rng.below(64) * PAGE + rng.below(256) * 256, 256) };
    match rng.below(100) {
        0..=9 => at,
        10..=69 => {
            let va = at.va - at.va % PAGE + (at.va % PAGE + 256) % PAGE;
            answer(at.key[0], va, at.bytes.min(PAGE))
        }
        70..=94 => answer(key, 0x4000_0000 + rng.below(64) * PAGE + rng.below(256) * 256, 256 * (1 + rng.below(4))),
        95..=97 => answer(key, 0x8000_0000 + rng.below(8) * PAGE, 3 * PAGE),
        _ => answer(key, at.va, at.bytes),
    }
}

#[test]
fn the_switch_reads_one_on_and_shadow() {
    assert_eq!(mode_for(None), Mode::Off);
    assert_eq!(mode_for(Some("0")), Mode::Off);
    assert_eq!(mode_for(Some("off")), Mode::Off);
    assert_eq!(mode_for(Some("yes")), Mode::Off);
    assert_eq!(mode_for(Some("1")), Mode::On);
    assert_eq!(mode_for(Some(" ON ")), Mode::On);
    assert_eq!(mode_for(Some("true")), Mode::On);
    assert_eq!(mode_for(Some("Shadow")), Mode::Shadow);
}

/// The fused rewrite leaves every part as the off path (`pure_kept`, then
/// `rewrite` or the general write) does, write for write, across fresh
/// slots, same-page ring advances, page switches, long ranges, kept
/// answers, other keys, and with or without tables and shadow stamps.
#[test]
fn the_fused_rewrite_leaves_what_the_off_path_leaves() {
    for (seed, tables, shadow, keep, memo) in [
        (1, true, false, true, true), (2, false, false, true, false), (3, true, true, false, true), (4, false, true, true, true),
        (5, true, false, false, false),
    ] {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed);
        let count = 512u32;
        let (mut off, mut on) = (Heap::new(count, tables, shadow), Heap::new(count, tables, shadow));
        let mut now: Vec<Option<Answer>> = vec![None; count as usize];
        let (mut off_counts, mut on_counts) = (FastWriteTotals::default(), FastWriteTotals::default());
        let mut steps = [0u32; 3];
        for _ in 0..20_000 {
            let index = rng.below(u64::from(count)) as u32;
            let answer = next_answer(&mut rng, now[index as usize]);
            now[index as usize] = Some(answer);
            // Off: the reference kept check, then the rewrite or the general write.
            let off_written = reference_off(&mut off, index, &answer, keep, memo, &mut off_counts);
            if off_written.is_some() { off.publish(index, &answer); }
            // On: the fused rewrite, else the same general write.
            let step = unsafe { rewrite_fused(on.parts(index), index, &answer, keep, memo, &mut on_counts) };
            match step {
                Some(Step::Kept) => steps[0] += 1,
                Some(Step::Wrote(written)) => {
                    steps[1] += 1;
                    assert_eq!(Some(written), off_written, "seed {seed}");
                    on.publish(index, &answer);
                }
                Some(Step::Rewritten) => panic!("seed {seed}: no stamp is withdrawn here"),
                None => {
                    steps[2] += 1;
                    let written = on.entries[index as usize] != answer.entry;
                    on.general(index, &answer);
                    assert_eq!(Some(written), off_written, "seed {seed}");
                    on.publish(index, &answer);
                }
            }
            assert_eq!(step == Some(Step::Kept), off_written.is_none(), "seed {seed}");
        }
        assert_eq!(off.state(), on.state(), "seed {seed}");
        assert_eq!(off_counts, on_counts, "seed {seed}");
        assert!(steps.iter().all(|&n| n > 0) || !keep && steps[0] == 0, "seed {seed}: {steps:?}");
        assert!(on_counts.pool_page_pushes > 0 && on_counts.pure_live_fences > 0, "seed {seed}");
    }
}

/// After any rewrite, a remap or retirement question over the slot's new
/// range names it, and one over its old page alone (when it moved away)
/// does not: the index answers for the slot's current range only.
#[test]
fn a_rewritten_slot_is_found_by_its_range_and_only_by_it() {
    let mut heap = Heap::new(64, true, false);
    let mut counts = FastWriteTotals::default();
    let first = answer(1, 0x4000_0000, 256);
    heap.general(5, &first);
    for (va, bytes) in [(0x4000_0100, 256), (0x4001_0000, 256), (0x8000_0000, 3 * PAGE), (0x4002_0000, 512), (0x4002_0000, 512)] {
        let before = heap.ranges.get(5).unwrap();
        let a = answer(1, va, bytes);
        let step = unsafe { rewrite_fused(heap.parts(5), 5, &a, true, true, &mut counts) };
        // The same answer again: kept (no write, no publication).
        let same = before == (va, va + bytes);
        assert_eq!(step, Some(if same { Step::Kept } else { Step::Wrote(true) }));
        assert_eq!(heap.ranges.affected(&[(va, bytes)]), [5]);
        if before.1 <= va || before.0 >= va + bytes {
            assert!(heap.ranges.affected(&[(before.0, before.1 - before.0)]).is_empty());
        }
        if !same { heap.publish(5, &a); }
    }
}

/// Shadow's check passes the off path's own write and catches each way
/// the fused write could go wrong.
#[test]
fn the_shadow_check_passes_the_write_and_catches_each_fault() {
    let setup = || {
        let mut heap = Heap::new(16, true, true);
        let a = answer(1, 0x4000_0000, 256);
        heap.general(3, &a);
        heap.publish(3, &a);
        heap
    };
    let b = answer(1, 0x4001_0100, 256);
    let run = |heap: &mut Heap, fault: Option<&str>| {
        let p = unsafe { plan(&heap.parts(3), 3, &b, true) };
        let mut counts = FastWriteTotals::default();
        let written = unsafe {
            rewrite(heap.parts(3), 3, b.key, (b.va, b.va + b.bytes), || b.table, b.entry, true, &mut counts, |_| {})
        };
        match fault {
            Some("entry") => heap.entries[3].metadata ^= 1,
            Some("range") => { heap.ranges.set(3, Some(((b.va, b.va + 128), b.key))); }
            Some("table") => heap.tables.as_mut().unwrap().set(3, 1, 1),
            Some("stamp") => heap.stamps[3].publish_scoped(b.key, 1, None, SlotScope::Pool(b.va, b.bytes, MEMORY)),
            Some("bit") => { let mut m = SlotBits::default(); std::mem::swap(&mut m, &mut heap.marked); }
            _ => {}
        }
        let done = Done { pool: true, kept: false, written, live: counts.pure_live_fences, pushed: counts.pool_page_pushes,
            withdrawn: false };
        let done = match fault {
            Some("written") => Done { written: !written, ..done },
            Some("live") => Done { live: 0, ..done },
            Some("push") => Done { pushed: 0, ..done },
            Some("kept") => Done { kept: true, ..done },
            Some("eligible") => Done { pool: false, ..done },
            _ => done,
        };
        unsafe { check(&heap.parts(3), 3, &b, p, done) }
    };
    assert_eq!(run(&mut setup(), None), Ok(()));
    for fault in ["entry", "range", "table", "stamp", "bit", "written", "live", "push", "kept", "eligible"] {
        assert_eq!(run(&mut setup(), Some(fault)), Err(fault), "{fault}");
    }
    // A slot that is no pool rewrite: no plan; the general write is no fault, a pool one is.
    let mut heap = Heap::new(16, false, false);
    let p = unsafe { plan(&heap.parts(2), 2, &b, true) };
    assert_eq!(p, None);
    let general = Done { pool: false, kept: false, written: true, live: 0, pushed: 0, withdrawn: false };
    assert_eq!(unsafe { check(&heap.parts(2), 2, &b, None, general) }, Ok(()));
    assert_eq!(unsafe { check(&heap.parts(2), 2, &b, None, Done { pool: true, ..general }) }, Err("eligible"));
}

/// A title write withdraws a kept slot's stamp between the plan and the
/// write: `apply` does not keep it (`keep_pool_publications` refuses) but
/// rewrites it as the off path does when `pure_kept` refuses, and the
/// caller publishes it again; shadow counts the race, not a mismatch.
#[test]
fn a_stamp_withdrawn_after_the_plan_is_rewritten_and_published() {
    for shadow_page in [false, true] {
        let a = answer(1, 0x4000_0000, 256);
        let setup = || {
            let mut heap = Heap::new(16, true, shadow_page);
            heap.general(3, &a);
            heap.publish(3, &a);
            heap
        };
        let mut heap = setup();
        let p = unsafe { plan(&heap.parts(3), 3, &a, true) }.unwrap();
        assert!(p.kept);
        // The concurrent title write: the stamp (or the shadow) withdrawn.
        if shadow_page { heap.shadow.as_ref().unwrap()[3].invalidate(); } else { heap.stamps[3].invalidate(); }
        let mut counts = FastWriteTotals::default();
        let step = unsafe { apply(heap.parts(3), 3, &a, p, true, &mut counts) };
        assert_eq!(step, Step::Rewritten);
        let mut tally = Tally::default();
        tally.step(Some(step));
        assert_eq!((tally.fused_wrote, tally.withdrawn), (1, 1));
        assert!(!heap.stamps[3].is_published() && heap.shadow.as_ref().is_none_or(|s| !s[3].is_published()), "both withdrawn");
        assert_eq!((counts.pure_live_fences, counts.pool_page_pushes), (0, 0));
        // The caller publishes a slot that was not kept: it stands again.
        heap.publish(3, &a);
        assert!(heap.stamps[3].is_pool_publication(a.key, a.va, a.bytes, MEMORY));
        assert_eq!(heap.ranges.affected(&[(a.va, a.bytes)]), [3]);
        // The off path on the same race: `pure_kept` refuses, the rewrite runs.
        let mut off = setup();
        if shadow_page { off.shadow.as_ref().unwrap()[3].invalidate(); } else { off.stamps[3].invalidate(); }
        let mut off_counts = FastWriteTotals::default();
        assert_eq!(reference_off(&mut off, 3, &a, true, true, &mut off_counts), Some(false));
        off.publish(3, &a);
        assert_eq!(off.state(), heap.state());
        assert_eq!(off_counts, counts);
        // Shadow: planned kept, the off path refused with the stamps
        // withdrawn: no mismatch; without the withdrawal, a "kept" mismatch.
        let mut sh = setup();
        let p = unsafe { plan(&sh.parts(3), 3, &a, true) };
        if shadow_page { sh.shadow.as_ref().unwrap()[3].invalidate(); } else { sh.stamps[3].invalidate(); }
        let withdrawn = !stamps_stand(&sh.parts(3), &a);
        let mut counts = FastWriteTotals::default();
        let written = unsafe {
            rewrite(sh.parts(3), 3, a.key, (a.va, a.va + a.bytes), || a.table, a.entry, true, &mut counts, |_| {})
        };
        let done = Done { pool: true, kept: false, written, live: 0, pushed: 0, withdrawn };
        assert_eq!(unsafe { check(&sh.parts(3), 3, &a, p, done) }, Ok(()));
        assert_eq!(unsafe { check(&sh.parts(3), 3, &a, p, Done { withdrawn: false, ..done }) }, Err("kept"));
    }
}

/// Shadow's kept branch asks the index too: a kept slot a remap of its
/// range would not find is a mismatch.
#[test]
fn the_shadow_check_of_a_kept_slot_asks_the_index() {
    let a = answer(1, 0x4000_0000, 256);
    let mut heap = Heap::new(16, false, false);
    heap.general(3, &a);
    heap.publish(3, &a);
    let p = unsafe { plan(&heap.parts(3), 3, &a, true) };
    assert!(p.is_some_and(|p| p.kept));
    let done = Done { pool: true, kept: true, written: false, live: 0, pushed: 0, withdrawn: false };
    assert_eq!(unsafe { check(&heap.parts(3), 3, &a, p, done) }, Ok(()));
    // The slot's page list loses it (its range stays): no longer reached.
    heap.ranges.unlist(3);
    assert_eq!(heap.ranges.get(3), Some((a.va, a.va + a.bytes)));
    assert_eq!(unsafe { check(&heap.parts(3), 3, &a, p, done) }, Err("index"));
}

/// Past `SLOT_STRIDES_COUNT` the tables keep an address and no stride: the
/// shadow check compares with what the table stores, not the answer's stride.
#[test]
fn the_shadow_check_reads_no_stride_past_the_stride_table() {
    use victory_shader::emit::SLOT_STRIDES_COUNT;
    let count = SLOT_STRIDES_COUNT + 8;
    let index = SLOT_STRIDES_COUNT + 3;
    let mut heap = Heap::new(count, true, false);
    let a = answer(1, 0x4000_0000, 256);
    let b = answer(1, 0x4001_0100, 256);
    assert_ne!(b.table.1, 0);
    heap.general(index, &a);
    heap.publish(index, &a);
    let p = unsafe { plan(&heap.parts(index), index, &b, true) };
    let mut counts = FastWriteTotals::default();
    let written = unsafe {
        rewrite(heap.parts(index), index, b.key, (b.va, b.va + b.bytes), || b.table, b.entry, true, &mut counts, |_| {})
    };
    assert_eq!(heap.tables.as_ref().unwrap().get(index), (b.table.0, 0));
    let done = Done { pool: true, kept: false, written, live: counts.pure_live_fences, pushed: counts.pool_page_pushes,
        withdrawn: false };
    assert_eq!(unsafe { check(&heap.parts(index), index, &b, p, done) }, Ok(()));
    heap.tables.as_mut().unwrap().set(index, b.table.0 ^ 8, 0);
    assert_eq!(unsafe { check(&heap.parts(index), index, &b, p, done) }, Err("table"));
}

/// The per-present line's counts, taken once.
#[test]
fn the_tally_flushes_into_the_line_once() {
    let mut tally = Tally::default();
    tally.step(Some(Step::Kept));
    tally.step(Some(Step::Wrote(true)));
    tally.step(None);
    tally.checked(1, Ok(()));
    tally.flush();
    let line = take_fields();
    assert!(line.contains("write_fast_kept=1 write_fast_wrote=1 write_fast_general=1 write_fast_withdrawn=0 write_fast_checked=1 write_fast_mismatch=0"), "{line}");
    assert!(take_fields().contains("write_fast_kept=0"));
}

/// W12-172 microbenchmark (release, pinned: `bench-run -- <test binary>
/// pure_write_fast_bench --ignored --nocapture`): 47 batches a frame, 19,000
/// pool slots in all, of a 65,536-slot heap with tables, as the off path
/// writes them (the kept check, then the rewrite with laps on one slot in
/// 16, which is what the pass does with `VICTORY_METAL_PURE_LEAN`) and as
/// the fused rewrite does (one clock pair on a sampled slot). Prints ns per
/// slot and clock reads per slot.
#[test]
#[ignore = "benchmark"]
fn pure_write_fast_bench() {
    use std::time::Instant;
    const SLOTS: u32 = 19_000;
    const BATCHES: u32 = 47;
    const FRAMES: u32 = 200;
    let count = 65_536u32;
    let mut rng = Rng(0x5eed);
    // The frame's requests: 19,000 distinct slots, batch by batch in slot order runs.
    let mut slots: Vec<u32> = (0..count).collect();
    for i in (1..slots.len()).rev() { slots.swap(i, rng.below(i as u64 + 1) as usize); }
    let mut slots: Vec<u32> = slots[..SLOTS as usize].to_vec();
    for batch in slots.chunks_mut((SLOTS / BATCHES) as usize + 1) { batch.sort_unstable(); }
    // Each frame's answers, the same for both arms.
    let mut now: Vec<Option<Answer>> = vec![None; count as usize];
    let frames: Vec<Vec<Answer>> = (0..FRAMES).map(|_| slots.iter().map(|&i| {
        let a = next_answer(&mut rng, now[i as usize]);
        now[i as usize] = Some(a);
        a
    }).collect()).collect();
    let warm = |heap: &mut Heap| for (&i, a) in slots.iter().zip(&frames[FRAMES as usize - 1]) { heap.general(i, a); heap.publish(i, a); };
    let mut results = Vec::new();
    for arm in ["off", "off_fast_gen", "fused", "off", "off_fast_gen", "fused", "off", "off_fast_gen", "fused"] {
        let mut heap = Heap::new(count, true, false);
        warm(&mut heap);
        let mut counts = FastWriteTotals::default();
        let mut clocks = 0u64;
        let mut sampled = 0u64;
        let mut sink = 0u64;
        let started = Instant::now();
        for frame in &frames {
            for (&index, answer) in slots.iter().zip(frame) {
                sampled += 1;
                let sample = sampled.is_multiple_of(16);
                let writing = sample.then(Instant::now);
                let written = match arm {
                    "fused" => match unsafe { rewrite_fused(heap.parts(index), index, answer, true, true, &mut counts) } {
                        Some(Step::Kept) => None,
                        Some(Step::Wrote(w)) => Some(w),
                        Some(Step::Rewritten) => Some(false),
                        None => { heap.general(index, answer); Some(true) }
                    },
                    _ => {
                        let keep = arm == "off_fast_gen";
                        // `pure_kept`: reads the entry, range, key, bit, tables and stamps.
                        let kept = keep && unsafe { plan(&heap.parts(index), index, answer, true) }.is_some_and(|p| p.kept);
                        if kept {
                            None
                        } else if heap.ranges.get(index).is_some() && heap.marked.contains(index) {
                            let mut lap = sample.then(Instant::now);
                            let mut laps = [0u64; 5];
                            let note = |i: usize| if let Some(at) = lap.as_mut() {
                                let t = Instant::now();
                                laps[i] += t.saturating_duration_since(*at).as_nanos() as u64;
                                *at = t;
                                clocks += 1;
                            };
                            let w = unsafe {
                                rewrite(heap.parts(index), index, answer.key, (answer.va, answer.va + answer.bytes),
                                    || answer.table, answer.entry, true, &mut counts, note)
                            };
                            if sample { clocks += 1; }
                            sink = sink.wrapping_add(laps.iter().sum::<u64>());
                            Some(w)
                        } else {
                            heap.general(index, answer);
                            Some(true)
                        }
                    }
                };
                if let Some(writing) = writing { sink = sink.wrapping_add(writing.elapsed().as_nanos() as u64); clocks += 2; }
                if written.is_some() { heap.publish(index, answer); }
            }
        }
        let ns = started.elapsed().as_nanos() as f64 / f64::from(FRAMES * SLOTS);
        let per_clock = clocks as f64 / f64::from(FRAMES * SLOTS);
        println!("pure_write_fast_bench arm={arm} ns_per_slot={ns:.2} ms_per_19000={:.3} clocks_per_slot={per_clock:.3} \
                  live_writes={} pushes={} sink={}", ns * f64::from(SLOTS) / 1e6, counts.pure_live_fences, counts.pool_page_pushes, sink % 2);
        results.push((arm, ns, per_clock));
    }
    let median = |arm: &str| {
        let mut v: Vec<f64> = results.iter().filter(|r| r.0 == arm).map(|r| r.1).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!("pure_write_fast_bench median off={:.2} off_fast_gen={:.2} fused={:.2} ns/slot",
        median("off"), median("off_fast_gen"), median("fused"));
}

/// `VICTORY_METAL_PURE_WRITE_FAST` with `VICTORY_METAL_CLOCK_DIET`: both off
/// time a pass's write as before the levers; the diet on leaves only the
/// census's timer, whatever the write mode.
#[test]
fn write_clocks_with_the_clock_diet() {
    for diet in [false, true] {
        for mode in [Mode::Off, Mode::Shadow, Mode::On] {
            for due in [false, true] {
                for census in [false, true] {
                    // As the pass: a due lean sample, unless the diet keeps no clock.
                    let sample = due && crate::clock_diet::keeps_with(diet, true);
                    let (writing, laps) = write_clocks(census, sample, mode);
                    let case = format!("diet={diet} mode={mode:?} due={due} census={census}");
                    if diet {
                        assert_eq!((writing, laps), (census, false), "{case}");
                    } else if mode == Mode::On {
                        assert_eq!((writing, laps), (census || due, false), "{case}");
                    } else {
                        assert_eq!((writing, laps), (census || due, due), "{case}");
                    }
                }
            }
        }
    }
}
