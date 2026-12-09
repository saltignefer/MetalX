use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use super::*;
use super::super::metal_depth_access::{AttachedDepth, DepthBatch, DepthHeapView, DepthJoinProbe, DepthResolver, DepthTargetsOf};
use super::super::metal_depth_sync::{DepthSubresource, DepthWriteKinds};
use super::super::metal_render_merge::WriterHeadGaps;
use super::super::metal_submit_plan::{
    ClearUse, MergeDraw, Plane, RunDepth, ScheduleOp, clear_order_into, enclose_readonly_draws_refusing_into, hoist_windows,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % bound
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next(100) < percent
    }
}

/// A depth view naming `levels` x `slices` of `texture`'s `plane`.
#[derive(Clone)]
struct View {
    texture: u64,
    shadow: bool,
    plane: usize,
    levels: (u16, u16),
    slices: (u16, u16),
    kind: DepthWriteKinds,
}

impl<'a> DepthHeapView<'a> for View {
    type Target = u64;

    fn shadow(&self) -> bool {
        self.shadow
    }

    fn write_kind(&self) -> DepthWriteKinds {
        self.kind
    }

    fn add_targets(&'a self, targets: &mut DepthTargetsOf<u64>) {
        for level in self.levels.0..self.levels.0 + self.levels.1 {
            for slice in self.slices.0..self.slices.0 + self.slices.1 {
                targets.insert(DepthSubresource { texture: self.texture, level, slice, plane: self.plane }, self.texture);
            }
        }
    }
}

type Heap = BTreeMap<u32, View>;

fn random_heap(rng: &mut Rng, views: u32, textures: u64) -> Heap {
    (0..views).map(|slot| {
        let kind = [DepthWriteKinds::D2, DepthWriteKinds::D2_ARRAY, DepthWriteKinds::OTHER][rng.next(3) as usize];
        (slot, View {
            texture: 1 + rng.next(textures),
            shadow: rng.chance(50),
            plane: rng.next(2) as usize,
            levels: (rng.next(3) as u16, 1 + rng.next(2) as u16),
            slices: (rng.next(3) as u16, 1 + rng.next(3) as u16),
            kind,
        })
    }).collect()
}

/// A slot list: unknown (`None`, every view), empty, or a few slots (some
/// past the heap's end).
fn random_slots(rng: &mut Rng, views: u32) -> Option<Vec<u32>> {
    match rng.next(4) {
        0 => None,
        1 => Some(Vec::new()),
        _ => Some((0..1 + rng.next(3)).map(|_| rng.next(u64::from(views) + 2) as u32).collect()),
    }
}

struct Command {
    heap: Option<u64>,
    reads: Option<Vec<u32>>,
    writes: Option<Vec<u32>>,
    kinds: DepthWriteKinds,
    attachment: Option<AttachedDepth>,
    extra: Option<DepthTargetsOf<u64>>,
    new_pass: bool,
}

fn random_commands(rng: &mut Rng, n: usize, heaps: u64, views: u32, textures: u64) -> Vec<Command> {
    (0..n).map(|_| Command {
        heap: (!rng.chance(10)).then(|| rng.next(heaps)),
        reads: random_slots(rng, views),
        writes: random_slots(rng, views),
        kinds: [DepthWriteKinds::NONE, DepthWriteKinds::D2, DepthWriteKinds::D2_ARRAY, DepthWriteKinds::ALL][rng.next(4) as usize],
        attachment: rng.chance(60).then(|| AttachedDepth {
            texture: 1 + rng.next(textures), level: rng.next(3) as u16, slice: rng.next(4) as u16,
        }),
        extra: rng.chance(10).then(|| {
            let key = DepthSubresource { texture: 1 + rng.next(textures), level: rng.next(3) as u16, slice: rng.next(4) as u16, plane: rng.next(2) as usize };
            BTreeMap::from([(key, key.texture)])
        }),
        new_pass: rng.chance(15),
    }).collect()
}

/// Feeds `commands` to a silent batch and a probe in lockstep: the same
/// decision at every command, the same shadow writes after it.
fn differential(seed: u64) -> usize {
    let mut rng = Rng::new(seed);
    let textures = 1 + rng.next(4);
    let views = 1 + rng.next(8) as u32;
    let heaps: HashMap<u64, Heap> = (0..2).map(|h| (h, random_heap(&mut rng, views, textures))).collect();
    let commands = random_commands(&mut rng, 64, 2, views, textures);
    let mut resolver = DepthResolver::default();
    let ids: Vec<_> = commands.iter().map(|cmd| {
        let heap = cmd.heap.and_then(|h| heaps.get_key_value(&h)).map(|(&h, heap)| (h, heap));
        resolver.resolve_scoped(heap, cmd.reads.as_deref(), cmd.writes.as_deref(), cmd.kinds, None::<&()>, |_, _| true)
    }).collect();
    let mut batch = DepthBatch::silent();
    let mut probe = DepthJoinProbe::default();
    let mut refused = 0;
    for (i, (cmd, &id)) in commands.iter().zip(&ids).enumerate() {
        if cmd.new_pass {
            batch = DepthBatch::silent();
            probe = DepthJoinProbe::default();
        }
        let access = resolver.access(id, cmd.attachment, cmd.extra.as_ref());
        let joined = batch.try_extend(access);
        assert_eq!(probe.try_extend(access), joined, "seed {seed} command {i}: the decision");
        assert!(batch.writes().keys().eq(probe.writes()), "seed {seed} command {i}: the shadow writes");
        refused += usize::from(!joined);
    }
    refused
}

#[test]
fn mode_parses() {
    assert_eq!(Mode::parse(None), Mode::Off);
    assert_eq!(Mode::parse(Some("0")), Mode::Off);
    assert_eq!(Mode::parse(Some("1")), Mode::On);
    assert_eq!(Mode::parse(Some(" shadow ")), Mode::Shadow);
    assert!(Mode::Off.reference() && !Mode::Off.probe());
    assert!(!Mode::On.reference() && Mode::On.probe());
    assert!(Mode::Shadow.reference() && Mode::Shadow.probe());
}

/// W12-148: the probe answers as the silent batch it replaces, over 512
/// random heaps and command streams; the streams refuse often enough to
/// test the refusals.
#[test]
fn probe_matches_silent_batch_fuzz() {
    let refused: usize = (0..512).map(differential).sum();
    assert!(refused > 512, "refusals exercised: {refused}");
}

/// A whole-heap native read part (unknown read slots) after a shadow
/// write of one of its subresources: refused by both; the attachment's own
/// subresource never conflicts; a merged part checked again after the writes
/// grew is refused again.
#[test]
fn probe_refuses_native_read_of_a_shadow_write() {
    let key = |texture, slice| DepthSubresource { texture, level: 0, slice, plane: 0 };
    let heap: Heap = BTreeMap::from([
        (0, View { texture: 1, shadow: false, plane: 0, levels: (0, 1), slices: (0, 4), kind: DepthWriteKinds::D2_ARRAY }),
        (1, View { texture: 1, shadow: true, plane: 0, levels: (0, 1), slices: (2, 1), kind: DepthWriteKinds::D2 }),
    ]);
    let mut resolver = DepthResolver::default();
    let h = Some((7, &heap));
    let whole = resolver.resolve_scoped(h, None, Some(&[]), DepthWriteKinds::NONE, None::<&()>, |_, _| true);
    let writer = resolver.resolve_scoped(h, Some(&[]), Some(&[1]), DepthWriteKinds::D2, None::<&()>, |_, _| true);
    let at = |slice| Some(AttachedDepth { texture: 1, level: 0, slice });
    let mut probe = DepthJoinProbe::default();
    let mut batch = DepthBatch::silent();
    for (id, attachment, expect) in [(whole, None, true), (writer, at(2), true), (whole, None, true), (writer, None, true), (whole, None, false)] {
        let access = resolver.access(id, attachment, None);
        assert_eq!(batch.try_extend(access), expect);
        assert_eq!(probe.try_extend(access), expect);
    }
    assert_eq!(probe.writes().copied().collect::<Vec<_>>(), [key(1, 2)]);
}

/// Consecutive draws of one attachment repeating a whole-heap write part
/// (unknown write slots) with empty native reads: the probe walks the part's
/// shadow writes once and answers as the batch; the same part under another
/// attachment is walked again (its covered subresource differs), and a later
/// whole-heap native read is still refused.
#[test]
fn probe_skips_repeated_write_parts() {
    let key = |slice| DepthSubresource { texture: 1, level: 0, slice, plane: 0 };
    let heap: Heap = BTreeMap::from([
        (0, View { texture: 1, shadow: false, plane: 0, levels: (0, 1), slices: (0, 4), kind: DepthWriteKinds::D2_ARRAY }),
        (1, View { texture: 1, shadow: true, plane: 0, levels: (0, 1), slices: (0, 4), kind: DepthWriteKinds::D2_ARRAY }),
    ]);
    let mut resolver = DepthResolver::default();
    let h = Some((7, &heap));
    let writer = resolver.resolve_scoped(h, Some(&[]), None, DepthWriteKinds::ALL, None::<&()>, |_, _| true);
    let reader = resolver.resolve_scoped(h, None, Some(&[]), DepthWriteKinds::NONE, None::<&()>, |_, _| true);
    let at = |slice| Some(AttachedDepth { texture: 1, level: 0, slice });
    let mut probe = DepthJoinProbe::default();
    let mut batch = DepthBatch::silent();
    let mut steps = vec![(writer, at(0), true); 6];
    steps.extend([(writer, at(1), true), (writer, at(1), true), (reader, at(2), false)]);
    for (i, (id, attachment, expect)) in steps.into_iter().enumerate() {
        let access = resolver.access(id, attachment, None);
        assert_eq!(batch.try_extend(access), expect, "step {i}: the batch");
        assert_eq!(probe.try_extend(access), expect, "step {i}: the probe");
        assert!(batch.writes().keys().eq(probe.writes()), "step {i}: the shadow writes");
        if i < 6 {
            assert_eq!(probe.merged_write_parts(), 1, "step {i}: the repeated part is walked once");
        }
    }
    // The writer under two attachments; the refused reader merges nothing.
    assert_eq!(probe.merged_write_parts(), 2);
    assert_eq!(probe.writes().copied().collect::<Vec<_>>(), [key(0), key(1), key(2), key(3)]);
}

/// A synthetic heavy frame: `submissions` op lists of draws, dispatches
/// (boundaries), guest barriers and clears, with the draws' merge facts and
/// depth accesses. Shaped on the Series S `a2_shadow_vis` census (W12-148):
/// ~3,000 draws and ~2,300 dispatches over ~460 submissions, most draws
/// in runs of identical attachments, many read-only draws with unknown read
/// slots over a heap holding depth views (`tbdr_dwr_unknown_heap_has_z`).
struct Frame {
    heap: Heap,
    subs: Vec<Vec<Op>>,
    slots: Vec<Option<Vec<u32>>>,
}

#[derive(Clone, Copy)]
enum Op {
    Draw { targets: u32, merge: MergeDraw, image_writer: bool, reads: usize, writes: usize, attachment: Option<AttachedDepth> },
    Dispatch,
    Barrier,
    Clear(u64),
}

fn frame(seed: u64, subresources: u32) -> Frame {
    let mut rng = Rng::new(seed);
    // Shadow-map and G-buffer depth textures: arrays and mips, a few shadow views.
    let mut heap = Heap::new();
    let mut slot = 0;
    let mut named = 0;
    while named < subresources {
        let texture = 1 + u64::from(slot / 4);
        let (levels, slices) = (1 + rng.next(4) as u16, 1 + rng.next(8) as u16);
        heap.insert(slot, View {
            texture, shadow: rng.chance(8), plane: 0, levels: (0, levels), slices: (0, slices),
            kind: if slices == 1 { DepthWriteKinds::D2 } else { DepthWriteKinds::D2_ARRAY },
        });
        named += u32::from(levels) * u32::from(slices);
        slot += 1;
    }
    let views = slot;
    // Slot lists: unknown, empty, and a few small known lists.
    let mut slots = vec![None, Some(Vec::new())];
    for _ in 0..16 {
        slots.push(Some((0..1 + rng.next(3)).map(|_| rng.next(u64::from(views)) as u32).collect()));
    }
    let subs = (0..460).map(|_| {
        let mut ops = Vec::new();
        let mut targets = rng.next(6) as u32;
        let attachment = |targets: u32| Some(AttachedDepth { texture: 1 + u64::from(targets), level: 0, slice: 0 });
        while ops.len() < 12 {
            match rng.next(100) {
                0..=52 => {
                    if rng.chance(30) { targets = rng.next(6) as u32; }
                    let image_writer = rng.chance(10);
                    let merge = MergeDraw {
                        direct: rng.chance(60), read_only: !image_writer && rng.chance(70), depth_images: true,
                        uav_boundary: false, writes_depth: rng.chance(35), samples_attachment: rng.chance(40),
                        samples_color: false, image_free: !image_writer, stores: image_writer || rng.chance(10),
                    };
                    let reads = if rng.chance(70) { 0 } else { 1 + rng.next(17) as usize };
                    let writes = if rng.chance(5) { 0 } else { 1 };
                    ops.push(Op::Draw { targets, merge, image_writer, reads, writes, attachment: attachment(targets) });
                }
                53..=92 => ops.push(Op::Dispatch),
                93..=97 => ops.push(Op::Barrier),
                _ => ops.push(Op::Clear(u64::from(targets))),
            }
        }
        ops
    }).collect();
    Frame { heap, subs, slots }
}

/// The plan's phases on one submission, the writer gap census joining
/// depth through `join` (`fast`: the probe; else a silent batch per pass).
/// `times`: the four phases after resolution, then the depth resolution
/// (the same work in both modes).
fn plan_frame(frame: &Frame, fast: bool, times: &mut [Duration; 5]) -> u64 {
    let mut checksum = 0u64;
    let heap = Some((1u64, &frame.heap));
    for ops in &frame.subs {
        // As `plan_merge_order`: the depth parts resolve once per
        // submission (the draws phase), the census asks them again.
        let t = Instant::now();
        let mut resolver = DepthResolver::default();
        let ids: Vec<_> = ops.iter().map(|op| match *op {
            Op::Draw { reads, writes, .. } => Some(resolver.resolve_scoped(heap, frame.slots[reads].as_deref(),
                frame.slots[writes].as_deref(), DepthWriteKinds::ALL, None::<&()>, |_, _| true)),
            _ => None,
        }).collect();
        times[4] += t.elapsed();
        let draw = |i: usize| match ops[i] { Op::Draw { targets, merge, .. } => Some((targets, merge)), _ => None };
        let is_barrier = |i: usize| matches!(ops[i], Op::Barrier);
        let t = Instant::now();
        let mut order = Vec::new();
        clear_order_into(ops.iter().map(|op| match *op {
            Op::Clear(texture) => ScheduleOp::Clear(Plane { texture, resource: texture as usize, level: 0, slice: 0, plane: 0 }, 1),
            Op::Draw { .. } => ScheduleOp::Draw,
            _ => ScheduleOp::Boundary,
        }), true, |i, plane| match ops[i] {
            Op::Draw { targets, .. } if u64::from(targets) == plane.texture => ClearUse::Attach,
            _ => ClearUse::Unrelated,
        }, &mut order, &mut Vec::new(), &mut Vec::new());
        times[0] += t.elapsed();
        let t = Instant::now();
        let same = |a: usize, b: usize| matches!((draw(a), draw(b)), (Some((x, _)), Some((y, _))) if x == y);
        hoist_windows(&mut order, |i| draw(i).is_some(), same, |_, x| matches!(ops[x], Op::Clear(_)));
        times[1] += t.elapsed();
        let t = Instant::now();
        let rule = |a: usize, b: usize, prior: &RunDepth| match (draw(a), draw(b)) {
            (Some((x, h)), Some((y, m))) if x == y => Some(super::super::metal_render_merge::merge_in_run(h, m, *prior,
                super::super::metal_submit_plan::ReadOnlyRuns::AttachmentLegal, true)),
            _ => None,
        };
        let mut planned = Vec::new();
        enclose_readonly_draws_refusing_into(&order, is_barrier, |a, b, prior: &RunDepth| matches!(rule(a, b, prior), Some(Ok(_))),
            |prior, op| if let Some((_, d)) = draw(op) { prior.record(d) }, |_, _| true, |_, _, _, _| {}, |_| {}, |_, _, _| {},
            &mut planned);
        times[2] += t.elapsed();
        let t = Instant::now();
        let mut batch = (!fast).then(DepthBatch::silent);
        let mut probe = fast.then(DepthJoinProbe::default);
        let join_depth = |op: usize, new_pass: bool| {
            let Op::Draw { attachment, .. } = ops[op] else { return false };
            let access = resolver.access(ids[op].expect("a draw"), attachment, None);
            if let Some(batch) = batch.as_mut() {
                if new_pass { *batch = DepthBatch::silent(); }
                batch.try_extend(access)
            } else {
                let probe = probe.as_mut().expect("one of the two");
                if new_pass { *probe = DepthJoinProbe::default(); }
                probe.try_extend(access)
            }
        };
        let gaps = WriterHeadGaps::scan(&order, is_barrier,
            |head| matches!(rule(head, head, &RunDepth::default()), Some(Ok(_))),
            |head| matches!(ops[head], Op::Draw { image_writer: true, .. }),
            |head, member| match (draw(head), draw(member)) {
                (Some((x, h)), Some((y, m))) if x == y => Some((h, m, 1 << 20)),
                _ => None,
            },
            |_, _| false, join_depth);
        times[3] += t.elapsed();
        checksum = checksum.wrapping_mul(31).wrapping_add(gaps.pairs * 7 + gaps.dwr_bytes + planned.len() as u64 + order.len() as u64);
    }
    checksum
}

/// W12-148 micro-benchmark (release): ns per synthetic heavy frame of each
/// plan phase, the writer gap census with the silent batch (`off`) and
/// with the probe (`on`), interleaved. `MPF_SUBRES` (default 1536): the
/// depth subresources the heap's views name.
///
/// `mv-build-wait hosttest <rev> -p victory-gpu --release --lib merge_plan_fast_bench -- --ignored --nocapture`
#[test]
#[ignore = "benchmark"]
fn merge_plan_fast_bench() {
    let subresources = std::env::var("MPF_SUBRES").ok().and_then(|v| v.parse().ok()).unwrap_or(1536);
    let frames = 24u32;
    let frame = frame(0x148, subresources);
    let draws = frame.subs.iter().flatten().filter(|op| matches!(op, Op::Draw { .. })).count();
    let dispatches = frame.subs.iter().flatten().filter(|op| matches!(op, Op::Dispatch)).count();
    let (mut off, mut on) = ([Duration::ZERO; 5], [Duration::ZERO; 5]);
    // Warm both, then A B A B.
    let reference = plan_frame(&frame, false, &mut [Duration::ZERO; 5]);
    assert_eq!(plan_frame(&frame, true, &mut [Duration::ZERO; 5]), reference, "the same census");
    for _ in 0..frames {
        assert_eq!(plan_frame(&frame, false, &mut off), reference);
        assert_eq!(plan_frame(&frame, true, &mut on), reference);
    }
    let per = |d: Duration| d.as_nanos() as f64 / f64::from(frames);
    let names = ["clear_order", "hoist", "enclose", "writer_gaps"];
    println!("[merge-plan-fast-bench] subresources={subresources} views={} submissions={} draws={draws} dispatches={dispatches}",
        frame.heap.len(), frame.subs.len());
    for (k, name) in names.iter().enumerate() {
        println!("[merge-plan-fast-bench] {name:<12} off={:>12.0} ns/frame on={:>12.0} ns/frame", per(off[k]), per(on[k]));
    }
    // The four phases above exclude the per-submission depth resolution,
    // which both modes share; `with_resolve` adds it back.
    let post_resolve = |t: &[Duration; 5]| t[..4].iter().map(|&d| per(d)).sum::<f64>();
    let with_resolve = |t: &[Duration; 5]| post_resolve(t) + per(t[4]);
    println!("[merge-plan-fast-bench] resolve      off={:>12.0} ns/frame on={:>12.0} ns/frame", per(off[4]), per(on[4]));
    println!("[merge-plan-fast-bench] post_resolve_plan off={:>12.0} ns/frame on={:>12.0} ns/frame speedup={:.1}x (writer_gaps {:.1}x)",
        post_resolve(&off), post_resolve(&on), post_resolve(&off) / post_resolve(&on), per(off[3]) / per(on[3]));
    println!("[merge-plan-fast-bench] with_resolve off={:>12.0} ns/frame on={:>12.0} ns/frame speedup={:.1}x",
        with_resolve(&off), with_resolve(&on), with_resolve(&off) / with_resolve(&on));
}
