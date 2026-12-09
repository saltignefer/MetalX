//! V3 (#5900): random streams of draws, compute and indirect dispatches,
//! copies and RT acceleration-structure builds, each fed to the production
//! decision that orders it, against an independent RAW/WAW/WAR oracle over
//! title memory, and the RT scratch ring against the ranges still live on
//! the GPU.
//!
//! - compute and indirect dispatches: [`HazardWave::decide_record`] of a
//!   wave built by [`HazardWave::for_head`], cleared by title barriers;
//! - indirect draws: [`IndirectOverlapGuard`] over the UAV writes of the
//!   draws before them in the render pass;
//! - copies: [`texture_copy_run`], the copies that share one blit pass;
//! - RT builds: scratch from [`take`] on a [`FrameRing`], sealed at commit,
//!   released by `completed`, `begin_frame` and `rescue`;
//! - `boundary_slots`' plan: [`BoundarySlots`] over random groups of deferred
//!   slot writes, against applying every write in order.
//!
//! Not modelled: commutative atomics (R2), precise texture extents, batch
//! elisions and the other `VICTORY_METAL_*` switches (all off here).
//! Known limit: under `VICTORY_METAL_NARROW_CS_BARRIER=1` a buffer barrier
//! keeps the wave's texture uses, which the oracle does not model, so the
//! stream test skips itself.
//!
//! `PROPTEST_CASES` sets the number of streams (default 2048, under a
//! second; 50 000 take about 8 s).

use std::cell::Cell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use super::metal_ccs_hazards::hazard_fast::HazardFast;
use super::metal_ccs_hazards::{DispatchAccess, HazardWave, Kind, Origin, WaveDecision};
use super::metal_ccs_summary::BindingAccess;
use super::metal_rt_exec::{GuestMemory, UNSEALED, take};
use super::metal_rt_heap::{FrameRing, RING_FRAMES};
use super::metal_submit_plan::{
    BoundarySlots, CopyAccess, CopyRegion, DeferredSlot, GpuRange, IndirectOverlapGuard,
    texture_copy_run,
};

/// Title bytes `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    start: u64,
    end: u64,
}

impl Span {
    fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Small title windows so that random accesses overlap often.
const TITLE: u64 = 0x10_000;

fn span() -> impl Strategy<Value = Span> {
    (0u64..16, 1u64..=4).prop_map(|(at, len)| Span {
        start: TITLE + at * 0x40,
        end: TITLE + (at + len) * 0x40,
    })
}

/// Two Metal aliases of the same title bytes, far apart in GPU addresses.
const ALIASES: [u64; 2] = [0x1000_0000, 0x2000_0000];

#[derive(Clone, Copy, Debug)]
struct BufAccess {
    span: Span,
    alias: usize,
    write: bool,
}

fn buf_access() -> impl Strategy<Value = BufAccess> {
    (span(), 0..ALIASES.len(), any::<bool>()).prop_map(|(span, alias, write)| BufAccess {
        span,
        alias,
        write,
    })
}

/// A compute dispatch's accesses: buffers and R1 textures (any texture).
#[derive(Clone, Debug)]
struct Dispatch {
    buffers: Vec<BufAccess>,
    texture_read: bool,
    texture_write: bool,
}

fn dispatch() -> impl Strategy<Value = Dispatch> {
    (
        prop::collection::vec(buf_access(), 0..4),
        any::<bool>(),
        prop::bool::weighted(0.2),
    )
        .prop_map(|(buffers, texture_read, texture_write)| Dispatch {
            buffers,
            texture_read,
            texture_write,
        })
}

/// One side of a copy. Buffer wrappers 1 and 2 map the same title bytes,
/// 3 the bytes after them; textures 10/11 are two views of resource 1,
/// 20 the only view of resource 2.
#[derive(Clone, Copy, Debug)]
enum Side {
    Buffer {
        handle: u64,
        lo: u64,
        hi: u64,
    },
    Texture {
        handle: u64,
        mip: u32,
        x: u64,
        w: u64,
    },
}

const BUFFER_BASE: [(u64, u64); 3] = [(1, TITLE), (2, TITLE), (3, TITLE + 0x200)];
const TEXTURE_OF: [(u64, usize); 3] = [(10, 1), (11, 1), (20, 2)];

impl Side {
    fn region(self) -> CopyRegion {
        match self {
            Side::Buffer { handle, lo, hi } => CopyRegion::Buffer { handle, lo, hi },
            Side::Texture { handle, mip, x, w } => {
                let resource = TEXTURE_OF.iter().find(|(h, _)| *h == handle).unwrap().1;
                CopyRegion::Texture {
                    handle,
                    resource,
                    mip,
                    slice: 0,
                    origin: [x, 0, 0],
                    size: [w, 1, 1],
                }
            }
        }
    }

    /// The bytes or texels this side truly touches.
    fn truly_overlaps(self, other: Self) -> bool {
        match (self, other) {
            (
                Side::Buffer { handle: a, lo, hi },
                Side::Buffer {
                    handle: b,
                    lo: l,
                    hi: h,
                },
            ) => {
                let base = |handle| BUFFER_BASE.iter().find(|(x, _)| *x == handle).unwrap().1;
                Span {
                    start: base(a) + lo,
                    end: base(a) + hi,
                }
                .overlaps(Span {
                    start: base(b) + l,
                    end: base(b) + h,
                })
            }
            (
                Side::Texture {
                    handle: a,
                    mip,
                    x,
                    w,
                },
                Side::Texture {
                    handle: b,
                    mip: m,
                    x: y,
                    w: v,
                },
            ) => {
                let resource = |handle| TEXTURE_OF.iter().find(|(h, _)| *h == handle).unwrap().1;
                resource(a) == resource(b) && mip == m && x < y + v && y < x + w
            }
            _ => false,
        }
    }

    /// Sides a blit pass cannot tell apart without the title mapping: two
    /// buffer wrappers, or two views of one texture resource.
    fn ambiguous(self, other: Self) -> bool {
        match (self, other) {
            (Side::Buffer { handle: a, .. }, Side::Buffer { handle: b, .. }) => a != b,
            (Side::Texture { handle: a, .. }, Side::Texture { handle: b, .. }) => {
                let resource = |handle| TEXTURE_OF.iter().find(|(h, _)| *h == handle).unwrap().1;
                a != b && resource(a) == resource(b)
            }
            _ => false,
        }
    }
}

fn buffer_side() -> impl Strategy<Value = Side> {
    (prop::sample::select(&BUFFER_BASE[..]), 0u64..8, 1u64..=4).prop_map(
        |((handle, _), at, len)| Side::Buffer {
            handle,
            lo: at * 0x40,
            hi: (at + len) * 0x40,
        },
    )
}

fn texture_side() -> impl Strategy<Value = Side> {
    (
        prop::sample::select(&TEXTURE_OF[..]),
        0u32..2,
        0u64..8,
        1u64..=4,
    )
        .prop_map(|((handle, _), mip, x, w)| Side::Texture { handle, mip, x, w })
}

#[derive(Clone, Copy, Debug)]
struct CopyOp {
    read: Side,
    write: Side,
}

fn copy() -> impl Strategy<Value = CopyOp> {
    prop_oneof![
        (buffer_side(), texture_side()).prop_map(|(read, write)| CopyOp { read, write }),
        (texture_side(), buffer_side()).prop_map(|(read, write)| CopyOp { read, write }),
        (texture_side(), texture_side()).prop_map(|(read, write)| CopyOp { read, write }),
    ]
}

/// Every copy hazard between an earlier copy `a` and a later one `b`.
fn copy_hazard(a: CopyOp, b: CopyOp, rule: impl Fn(Side, Side) -> bool) -> bool {
    rule(a.write, b.read) || rule(a.write, b.write) || rule(a.read, b.write)
}

#[derive(Clone, Debug)]
enum Op {
    /// A draw that writes a buffer UAV, or none.
    Draw {
        uav: Option<Span>,
    },
    /// An indirect draw: argument and count reads, then its own UAV write.
    DrawIndirect {
        args: Span,
        count: Option<Span>,
        uav: Option<Span>,
    },
    Compute(Dispatch),
    /// An indirect dispatch: its argument bytes are read through `alias`.
    Indirect {
        args: Span,
        alias: usize,
        dispatch: Dispatch,
    },
    /// A title barrier (or helper) inside the compute encoder.
    TitleBarrier,
    Copy(CopyOp),
    /// A BLAS/TLAS build's scratch: `bytes` aligned to `1 << align_shift`.
    RtBuild {
        bytes: u64,
        align_shift: u32,
    },
    /// The command buffer being encoded commits: its ranges get a serial.
    Commit,
    /// The GPU completes `ahead` more committed command buffers.
    Complete {
        ahead: u64,
    },
    BeginFrame,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        2 => prop::option::weighted(0.7, span()).prop_map(|uav| Op::Draw { uav }),
        2 => (span(), prop::option::of(span()), prop::option::weighted(0.5, span()))
            .prop_map(|(args, count, uav)| Op::DrawIndirect { args, count, uav }),
        4 => dispatch().prop_map(Op::Compute),
        2 => (span(), 0..ALIASES.len(), dispatch()).prop_map(|(args, alias, dispatch)| Op::Indirect { args, alias, dispatch }),
        1 => Just(Op::TitleBarrier),
        3 => copy().prop_map(Op::Copy),
        3 => (rt_bytes(), prop::sample::select(&[0u32, 4, 8][..]))
            .prop_map(|(bytes, align_shift)| Op::RtBuild { bytes, align_shift }),
        1 => Just(Op::Commit),
        1 => (1u64..=3).prop_map(|ahead| Op::Complete { ahead }),
        1 => Just(Op::BeginFrame),
    ]
}

/// Scratch sizes up to half a partition, often at an alignment or a
/// partition edge.
fn rt_bytes() -> impl Strategy<Value = u64> {
    prop_oneof![
        2 => 1u64..=PARTITION / 2,
        1 => prop::sample::select(&[1u64, 2, 255, 256, 257, 1023, 1024, 1025, 2047, 2048][..]),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoder {
    None,
    Render,
    Compute,
    Blit,
}

/// GPU completion in commit order, shared by the ring's `rescue` wait and
/// the oracle.
struct Gpu {
    overlap: bool,
    committed: Cell<u64>,
    completed: Cell<u64>,
}

impl GuestMemory for Gpu {
    fn read(&self, _va: u64, _len: usize) -> Option<Vec<u8>> {
        None
    }

    fn overlap(&self) -> bool {
        self.overlap
    }

    fn settled(&self, serial: u64) -> bool {
        if serial > self.committed.get() {
            return false;
        }
        self.completed.set(self.completed.get().max(serial));
        true
    }
}

const PARTITION: u64 = 4096;

/// A scratch range the GPU may still use: `serial` is [`UNSEALED`] until
/// its command buffer commits.
#[derive(Clone, Copy, Debug)]
struct Live {
    offset: u64,
    bytes: u64,
    serial: u64,
}

struct Machine {
    encoder: Encoder,
    wave: HazardWave,
    /// The oracle's compute wave: what ran since the last barrier.
    wave_buffers: Vec<BufAccess>,
    wave_texture: (bool, bool),
    guard: IndirectOverlapGuard,
    pass_uavs: Vec<Span>,
    copies: Vec<CopyOp>,
    ring: FrameRing,
    gpu: Gpu,
    live: Vec<Live>,
    /// The ring entered a new partition and no build took from it yet.
    fresh: bool,
    /// Builds that got scratch.
    taken: u64,
}

impl Machine {
    fn new(overlap: bool) -> Self {
        let mut ring = FrameRing::new(PARTITION * RING_FRAMES as u64);
        // The backend begins a frame before its first build.
        assert!(ring.begin_frame());
        Self {
            encoder: Encoder::None,
            wave: HazardWave::for_head("v3-proptest"),
            wave_buffers: Vec::new(),
            wave_texture: (false, false),
            guard: IndirectOverlapGuard::default(),
            pass_uavs: Vec::new(),
            copies: Vec::new(),
            ring,
            gpu: Gpu {
                overlap,
                committed: Cell::new(0),
                completed: Cell::new(0),
            },
            live: Vec::new(),
            fresh: true,
            taken: 0,
        }
    }

    /// Ends the open encoder when `next` needs another one.
    fn switch(&mut self, next: Encoder) -> Result<(), TestCaseError> {
        if self.encoder == next {
            return Ok(());
        }
        match self.encoder {
            Encoder::Blit => self.flush_copies()?,
            Encoder::Render => {
                self.guard.clear();
                self.pass_uavs.clear();
            }
            Encoder::Compute => {
                self.wave = HazardWave::for_head("v3-proptest");
                self.wave_buffers.clear();
                self.wave_texture = (false, false);
            }
            Encoder::None => {}
        }
        self.encoder = next;
        Ok(())
    }

    fn step(&mut self, op: &Op) -> Result<(), TestCaseError> {
        match op {
            Op::Draw { uav } => {
                self.switch(Encoder::Render)?;
                self.draw_uav(*uav);
            }
            Op::DrawIndirect { args, count, uav } => {
                self.switch(Encoder::Render)?;
                let range = |s: Span| GpuRange::new(s.start, s.end - s.start);
                let hazard = self
                    .pass_uavs
                    .iter()
                    .any(|w| w.overlaps(*args) || count.is_some_and(|c| w.overlaps(c)));
                let split = self
                    .guard
                    .overlaps_indirect(range(*args), count.and_then(range));
                prop_assert_eq!(
                    split,
                    hazard,
                    "indirect draw args {:?} count {:?} after UAV writes {:?}",
                    args,
                    count,
                    self.pass_uavs
                );
                if split {
                    // The pass ends before the draw that reads what it wrote.
                    self.guard.clear();
                    self.pass_uavs.clear();
                }
                self.draw_uav(*uav);
            }
            Op::Compute(dispatch) => {
                self.switch(Encoder::Compute)?;
                self.dispatch(None, dispatch)?;
            }
            Op::Indirect {
                args,
                alias,
                dispatch,
            } => {
                self.switch(Encoder::Compute)?;
                self.dispatch(Some((*args, *alias)), dispatch)?;
            }
            Op::TitleBarrier => {
                if self.encoder == Encoder::Compute {
                    self.wave.clear();
                    self.wave_buffers.clear();
                    self.wave_texture = (false, false);
                }
            }
            Op::Copy(copy) => {
                self.switch(Encoder::Blit)?;
                self.copies.push(*copy);
            }
            Op::RtBuild { bytes, align_shift } => self.rt_build(*bytes, 1 << align_shift)?,
            Op::Commit => {
                let serial = self.gpu.committed.get() + 1;
                self.gpu.committed.set(serial);
                self.ring.seal(UNSEALED, serial);
                for live in &mut self.live {
                    if live.serial == UNSEALED {
                        live.serial = serial;
                    }
                }
            }
            Op::Complete { ahead } => {
                let done = (self.gpu.completed.get() + ahead).min(self.gpu.committed.get());
                self.gpu.completed.set(done);
                self.ring.completed(done);
            }
            Op::BeginFrame => {
                self.fresh = self.ring.begin_frame();
            }
        }
        Ok(())
    }

    fn draw_uav(&mut self, uav: Option<Span>) {
        if let Some(uav) = uav {
            self.guard
                .record_uav(GpuRange::new(uav.start, uav.end - uav.start).unwrap());
            self.pass_uavs.push(uav);
        }
    }

    fn dispatch(
        &mut self,
        args: Option<(Span, usize)>,
        dispatch: &Dispatch,
    ) -> Result<(), TestCaseError> {
        let mut next = DispatchAccess::default();
        let mut buffers = dispatch.buffers.clone();
        if let Some((args, alias)) = args {
            buffers.push(BufAccess {
                span: args,
                alias,
                write: false,
            });
        }
        for (i, access) in buffers.iter().enumerate() {
            let origin = if args.is_some() && i + 1 == buffers.len() {
                Origin::Indirect
            } else {
                Origin::Slot
            };
            let len = access.span.end - access.span.start;
            let gpu = (ALIASES[access.alias] + access.span.start, len);
            let kind = if access.write {
                Kind::Write
            } else {
                Kind::Read
            };
            next.push_from_in(HazardFast::Off, origin, gpu, (access.span.start, len), kind);
        }
        if dispatch.texture_read {
            next.texture(None, &BindingAccess::Read);
        }
        if dispatch.texture_write {
            next.texture(Some(None), &BindingAccess::Write);
        }

        let (wave_read, wave_write) = self.wave_texture;
        let buffer_hazard = buffers.iter().any(|n| {
            self.wave_buffers
                .iter()
                .any(|e| n.span.overlaps(e.span) && (n.write || e.write))
        });
        let texture_hazard = (dispatch.texture_write && (wave_read || wave_write))
            || (wave_write && (dispatch.texture_read || dispatch.texture_write));
        let empty = self.wave_buffers.is_empty() && !wave_read && !wave_write;
        let expected = if empty {
            WaveDecision::First
        } else if buffer_hazard || texture_hazard {
            WaveDecision::Barrier
        } else {
            WaveDecision::Concurrent
        };
        let (decided, _) =
            self.wave
                .decide_record(&next, "v3-proptest", args.is_some(), false, None);
        // A wave of nothing known yet decides `First` or `Concurrent` alike.
        let same = decided == expected || (empty && decided == WaveDecision::Concurrent);
        prop_assert!(
            same,
            "decided {:?}, oracle {:?}: next {:?} after wave {:?} textures {:?}",
            decided,
            expected,
            buffers,
            self.wave_buffers,
            self.wave_texture
        );
        if expected == WaveDecision::Barrier {
            self.wave_buffers.clear();
            self.wave_texture = (false, false);
        }
        self.wave_buffers.extend(buffers);
        self.wave_texture.0 |= dispatch.texture_read;
        self.wave_texture.1 |= dispatch.texture_write;
        Ok(())
    }

    /// The blit encoder's copies, in the runs [`texture_copy_run`] cuts.
    fn flush_copies(&mut self) -> Result<(), TestCaseError> {
        let copies = std::mem::take(&mut self.copies);
        let mut at = 0;
        while at < copies.len() {
            let run = texture_copy_run(copies[at..].iter().copied().map(|c| CopyAccess {
                read: c.read.region(),
                write: c.write.region(),
            }));
            prop_assert!(run >= 1, "empty copy run at {}", at);
            let pass = &copies[at..at + run];
            for (i, a) in pass.iter().enumerate() {
                for b in &pass[i + 1..] {
                    prop_assert!(
                        !copy_hazard(*a, *b, Side::truly_overlaps),
                        "copies {:?} and {:?} share a blit pass but conflict",
                        a,
                        b
                    );
                }
            }
            if let Some(next) = copies.get(at + run) {
                let cause = |a: Side, b: Side| a.truly_overlaps(b) || a.ambiguous(b);
                prop_assert!(
                    pass.iter().any(|a| copy_hazard(*a, *next, cause)),
                    "copy {:?} starts a new pass with no hazard against {:?}",
                    next,
                    pass
                );
            }
            at += run;
        }
        Ok(())
    }

    fn rt_build(&mut self, bytes: u64, align: u64) -> Result<(), TestCaseError> {
        let fresh = std::mem::take(&mut self.fresh);
        let Some(offset) = take(&mut self.ring, bytes, align, UNSEALED, &self.gpu) else {
            // A refusal needs a reason: half a partition fits a fresh one, and
            // with overlapping queues and nothing live `rescue` moves on.
            let must = fresh || (self.gpu.overlap && self.live.is_empty());
            prop_assert!(
                !must,
                "no scratch for {:#x} bytes: fresh partition {}, overlap {}, live {:?}",
                bytes,
                fresh,
                self.gpu.overlap,
                self.live
            );
            return Ok(());
        };
        self.taken += 1;
        // What `rescue` saw complete is free.
        let done = self.gpu.completed.get();
        self.live
            .retain(|live| live.serial == UNSEALED || live.serial > done);
        prop_assert_eq!(offset % align, 0);
        prop_assert!(
            offset + bytes <= PARTITION * RING_FRAMES as u64,
            "scratch {:#x}+{:#x} past the ring",
            offset,
            bytes
        );
        prop_assert!(
            offset / PARTITION == (offset + bytes - 1) / PARTITION,
            "scratch {:#x}+{:#x} crosses a partition",
            offset,
            bytes
        );
        for live in &self.live {
            prop_assert!(
                offset + bytes <= live.offset || live.offset + live.bytes <= offset,
                "scratch {:#x}+{:#x} overlaps live {:?} (completed {})",
                offset,
                bytes,
                live,
                done
            );
        }
        self.live.push(Live {
            offset,
            bytes,
            serial: UNSEALED,
        });
        Ok(())
    }

    fn finish(&mut self) -> Result<(), TestCaseError> {
        self.switch(Encoder::None)
    }
}

fn streams() -> impl Strategy<Value = (bool, Vec<Op>)> {
    (any::<bool>(), prop::collection::vec(op(), 1..96))
}

/// Runs one stream; how many builds got scratch.
fn run_stream(overlap: bool, ops: &[Op]) -> Result<u64, TestCaseError> {
    let mut machine = Machine::new(overlap);
    for op in ops {
        machine.step(op)?;
        // Releases only ever free what completed.
        let done = machine.gpu.completed.get();
        machine
            .live
            .retain(|live| live.serial == UNSEALED || live.serial > done);
    }
    machine.finish()?;
    Ok(machine.taken)
}

#[test]
fn random_streams_order_every_hazard_and_keep_live_scratch_apart() {
    if super::metal_ccs_hazards::narrow_cs_barrier_enabled() {
        eprintln!("skipped: the oracle has no narrow barriers (VICTORY_METAL_NARROW_CS_BARRIER=1)");
        return;
    }
    // No regression files next to the source (asset policy); a failure
    // prints its shrunk stream.
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let config = Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let taken = Cell::new(0u64);
    let result = runner.run(&streams(), |(overlap, ops)| {
        taken.set(taken.get() + run_stream(overlap, &ops)?);
        Ok(())
    });
    if let Err(error) = result {
        panic!("{error}");
    }
    assert!(taken.get() > 0, "no RT build ever got scratch");
}

// `boundary_slots`' plan: one write per physical destination of a boundary,
// the last source wins, through each of `BoundarySlots`' three indexes
// (hashed, flat, epoch), each kept across boundaries as the backend keeps it.

/// Heaps past the flat index's 8 dense tables, slots past its 2^20 cap.
fn deferred_slot() -> impl Strategy<Value = DeferredSlot> {
    let index = prop_oneof![8 => 0u32..48, 1 => (1u32 << 20)..(1 << 20) + 4];
    (
        0usize..12,
        index,
        1u64..4,
        prop::option::weighted(0.25, 0u32..48),
    )
        .prop_map(|(heap, index, handle, twin)| DeferredSlot {
            heap: 0x1000 + heap,
            index,
            handle,
            twin,
        })
}

/// Boundaries of groups drawn from a small pool, so a group often repeats
/// right after itself (the plan skips it) or after another one (it must run).
fn boundaries() -> impl Strategy<Value = Vec<Vec<Vec<DeferredSlot>>>> {
    prop::collection::vec(prop::collection::vec(deferred_slot(), 0..6), 1..5).prop_flat_map(
        |pool| {
            let group = prop::sample::select(pool);
            prop::collection::vec(prop::collection::vec(group, 0..10), 1..6)
        },
    )
}

#[derive(Clone, Copy, Debug)]
enum Index {
    Hashed,
    Flat,
    Epoch,
}

/// Applies every slot of every group in order: destinations in order of
/// their first write, each holding its last source.
fn plan_oracle(groups: &[Vec<DeferredSlot>]) -> Vec<DeferredSlot> {
    let mut writes: Vec<DeferredSlot> = Vec::new();
    for slot in groups.iter().flatten() {
        let at = |s: &DeferredSlot| (s.heap, s.twin.unwrap_or(s.index));
        match writes.iter_mut().find(|w| at(w) == at(slot)) {
            Some(write) => *write = *slot,
            None => writes.push(*slot),
        }
    }
    writes
}

fn check_plan(index: Index, boundaries: &[Vec<Vec<DeferredSlot>>]) -> Result<(), TestCaseError> {
    let mut plan = BoundarySlots::default();
    for (n, groups) in boundaries.iter().enumerate() {
        let slices = groups.iter().map(Vec::as_slice);
        match index {
            Index::Hashed => plan.fill_groups_with(slices, false),
            Index::Flat => plan.fill_groups_with(slices, true),
            Index::Epoch => plan.fill_groups_epoch(slices),
        }
        let expected = plan_oracle(groups);
        prop_assert_eq!(&plan.writes, &expected, "{:?} boundary {}", index, n);
        prop_assert_eq!(
            plan.index_len(),
            expected.len(),
            "{:?} boundary {}",
            index,
            n
        );
        for (position, write) in expected.iter().enumerate() {
            let at = write.twin.unwrap_or(write.index);
            prop_assert_eq!(
                plan.position(write.heap, at),
                Some(position),
                "{:?} boundary {} {:?}",
                index,
                n,
                write
            );
        }
        // Destinations of the other boundaries are absent from this one.
        for slot in boundaries.iter().flatten().flatten() {
            let at = slot.twin.unwrap_or(slot.index);
            let present = expected
                .iter()
                .any(|w| (w.heap, w.twin.unwrap_or(w.index)) == (slot.heap, at));
            prop_assert_eq!(
                plan.contains(slot.heap, at),
                present,
                "{:?} boundary {} {:?}",
                index,
                n,
                slot
            );
        }
    }
    Ok(())
}

#[test]
fn boundary_plans_keep_one_write_per_destination_with_the_last_source() {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let config = Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let result = runner.run(&boundaries(), |boundaries| {
        for index in [Index::Hashed, Index::Flat, Index::Epoch] {
            check_plan(index, &boundaries)?;
        }
        Ok(())
    });
    if let Err(error) = result {
        panic!("{error}");
    }
}
