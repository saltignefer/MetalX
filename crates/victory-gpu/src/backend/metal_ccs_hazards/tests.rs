use super::*;
use crate::backend::metal_ccs_summary::AtomicOp::{self, *};
use crate::backend::metal_ccs_summary::{AccessSummary, SlotAccess};
use WaveDecision::{Barrier, Concurrent, First};

/// Accesses at the same Metal and title addresses.
fn dispatch(ranges: &[(u64, u64, bool)]) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for &(address, bytes, write) in ranges {
        if write { access.write((address, bytes), (address, bytes)) } else { access.read((address, bytes), (address, bytes)) }
    }
    access
}

fn atomic(address: u64, bytes: u64, map: &MapRef) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    access.atomic((address, bytes), (address, bytes), *map);
    access
}

fn textures(read: bool, write: bool) -> DispatchAccess {
    DispatchAccess { texture_read: read, texture_write: write, ..DispatchAccess::default() }
}

fn with(mut a: DispatchAccess, b: &DispatchAccess) -> DispatchAccess {
    a.join(b);
    a
}

// Pipeline names intentionally do not enter the overlap rule. The same
// accesses must order identically on either side of a pipeline change.
fn sequence(dispatches: &[(&str, DispatchAccess)]) -> Vec<WaveDecision> {
    let mut wave = HazardWave::default();
    dispatches.iter().map(|(_, access)| wave.record(access)).collect()
}

// The probe names digest prefixes. Synthetic suffixes exercise the
// full 16-digit shader identity used by the runtime.
const SPRITE: &str = "c9da71da01234567";
const DRAW_BATCH: &str = "f8f50ab889abcdef";
const OTHER: &str = "4e7bba07ffbe5625";

/// W12-236c: a rewind is the list as it was at the checkpoint, whatever
/// the slot probes did since (pushes, merges that clear `store_only`,
/// a texture's write, flags, an unknown), under each push mode.
#[test]
fn a_rewind_undoes_every_probe_since_its_checkpoint() {
    let extent = TextureExtent { backing: 0x4000_0000, resource: 7, mips: (0, 1), slices: (0, 1) };
    for mode in [HazardFast::Off, HazardFast::On, HazardFast::V2] {
        let mut access = DispatchAccess { dedup: Dedup::of(mode), ..DispatchAccess::default() };
        access.store_probe = true;
        access.write((0x100, 64), (0x100, 64));
        access.store_probe = false;
        access.read((0x200, 32), (0x200, 32));
        access.note_texture(TextureUse { extent, write: false });
        let before = format!("{access:?}");
        let mark = access.checkpoint();
        // The probes: a merge that clears store_only, new accesses past
        // 32, a texture made written, flags and an unknown.
        access.write((0x100, 64), (0x100, 64));
        for k in 0..40 {
            access.read((0x10_000 + 0x100 * k, 16), (0x10_000 + 0x100 * k, 16));
        }
        access.note_texture(TextureUse { extent, write: true });
        access.typed_buffer = true;
        access.split_windows += 3;
        access.read_any();
        access.mark(Unknown::ProbeMiss);
        assert_ne!(format!("{access:?}"), before);
        access.rewind(mark);
        assert_eq!(format!("{access:?}"), before, "{mode:?}");
        assert!(access.accesses[0].store_only);
        // The same probes after the rewind list as they would have.
        let mut again = access.clone();
        again.read((0x300, 8), (0x300, 8));
        let mut fresh = DispatchAccess { dedup: Dedup::of(mode), ..DispatchAccess::default() };
        fresh.store_probe = true;
        fresh.write((0x100, 64), (0x100, 64));
        fresh.store_probe = false;
        fresh.read((0x200, 32), (0x200, 32));
        fresh.note_texture(TextureUse { extent, write: false });
        fresh.read((0x300, 8), (0x300, 8));
        assert_eq!(format!("{again:?}"), format!("{fresh:?}"), "{mode:?}");
    }
}

#[test]
fn particle_batch_digest_matches_prefix_but_requires_same_full_hash() {
    assert!(particle_batch_shader(SPRITE).is_some());
    assert_eq!(particle_batch_shader(SPRITE), particle_batch_shader(&SPRITE.to_ascii_uppercase()));
    assert!(particle_batch_shader(DRAW_BATCH).is_some());
    for hash in ["c9da71da", "f8f50ab8zzzzzzzz", OTHER, "0c9da71da1234567"] {
        assert_eq!(particle_batch_shader(hash), None);
    }
    let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() };
    let write = dispatch(&[(100, 4, true)]);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, First);
    assert_eq!(wave.decide_shader(&write, "c9da71da01234568", false, None).0, Barrier);
}

#[test]
fn particle_batch_preserves_writes_until_shader_switch_barrier() {
    let mut wave = HazardWave { particle_batch_enabled: true, all: true, ..HazardWave::default() };
    let mut tally = EncoderHazards::default();
    for (shader, count, base) in [(SPRITE, 93, 0x1000), (DRAW_BATCH, 77, 0x2000)] {
        for emitter in 0..count {
            // Both shaders name a shared pool/counter range, plus each
            // emitter's own write. Keeping all these accesses is essential.
            let next = dispatch(&[(0x100, 64, true), (base + 4 * emitter, 4, true)]);
            let (decision, _) = wave.decide_shader(&next, shader, false, Some(ShaderTag::of(shader)));
            let expected = if emitter != 0 {
                WaveDecision::ParticleBatchElided
            } else if shader == SPRITE {
                First
            } else {
                Barrier
            };
            assert_eq!(decision, expected);
            tally.note(&next, decision);
        }
        assert!(wave.batch_pending());
        assert_eq!(wave.accesses.accesses.len(), count as usize + 1);
        // A downstream read of the first emitter still conflicts after
        // every subsequent emitter has been recorded in the wave.
        assert!(wave.accesses.find_conflict(&dispatch(&[(base, 4, false)])).is_some());
    }
    assert_eq!(tally.particle_batch_elided, 168);
    assert_eq!(tally.concurrent, 168);
    assert_eq!(tally.barriers, 1);
    // Even a different shader with disjoint accesses fences the batch.
    assert_eq!(wave.decide_shader(&dispatch(&[(0x3000, 4, false)]), OTHER, false, None).0, Barrier);
    assert!(!wave.batch_pending());
}

#[test]
fn particle_batch_guest_barriers_reset_the_wave() {
    use super::super::metal_submit_plan::{ComputeStep, DispatchGrid, fill_compute_pass_plan};
    let mut plan = Vec::new();
    fill_compute_pass_plan([DispatchGrid::Direct, DispatchGrid::Direct, DispatchGrid::Barrier,
        DispatchGrid::Direct, DispatchGrid::Direct], true, true, &mut plan);
    let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() };
    let write = dispatch(&[(100, 4, true)]);
    let mut decisions = Vec::new();
    let mut explicit = 0;
    for step in plan {
        match step {
            ComputeStep::Barrier => {
                explicit += 1;
                wave.clear();
                assert!(!wave.batch_pending());
            }
            ComputeStep::Dispatch(_) => decisions.push(wave.decide_shader(&write, SPRITE, false, None).0),
            _ => panic!("unexpected step"),
        }
    }
    assert_eq!(explicit, 1);
    assert_eq!(decisions, [First, WaveDecision::ParticleBatchElided, First, WaveDecision::ParticleBatchElided]);
}

#[test]
fn particle_batch_orders_prior_work_even_when_first_emitter_was_disjoint() {
    let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() };
    let prior = dispatch(&[(100, 4, true)]);
    let emitter = dispatch(&[(200, 4, true)]);
    let overlaps_both = dispatch(&[(200, 4, true), (100, 4, false)]);
    assert_eq!(wave.decide_shader(&prior, OTHER, false, None).0, First);
    assert_eq!(wave.decide_shader(&emitter, SPRITE, false, None).0, Concurrent);
    assert_eq!(wave.decide_shader(&overlaps_both, SPRITE, false, None).0, Barrier);
    assert_eq!(wave.decide_shader(&emitter, SPRITE, false, None).0, WaveDecision::ParticleBatchElided);
    wave.clear();
    assert_eq!(wave.decide_shader(&prior, OTHER, false, None).0, First);
    assert_eq!(wave.decide_shader(&overlaps_both, SPRITE, false, None).0, Barrier);
}

#[test]
fn particle_batch_keeps_unknown_texture_and_indirect_hazards() {
    let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() };
    let write = dispatch(&[(100, 4, true), (200, 4, true)]);
    let mut unknown = write.clone();
    unknown.mark(Unknown::NoSummary);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, First);
    assert_eq!(wave.decide_shader(&unknown, SPRITE, false, None).0, Barrier);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, Barrier);
    let texture = with(textures(false, true), &write);
    wave.clear();
    assert_eq!(wave.decide_shader(&texture, SPRITE, false, None).0, First);
    assert_eq!(wave.decide_shader(&texture, SPRITE, false, None).0, Barrier);
    let mut indirect = dispatch(&[(100, 4, true), (200, 4, false)]);
    // The indirect read also occurs as a shader binding. Deduplicating
    // the range must not hide its argument dependency from the batch.
    indirect.push_from(Origin::Indirect, (200, 4), (200, 4), Kind::Read);
    assert_eq!(indirect.accesses.len(), 2);
    wave.clear();
    assert_eq!(wave.decide_shader(&write, DRAW_BATCH, true, None).0, First);
    assert_eq!(wave.decide_shader(&indirect, DRAW_BATCH, true, None).0, Barrier);
    assert_eq!(wave.decide_shader(&write, DRAW_BATCH, true, None).0, Barrier);
    wave.clear();
    let shader_read = dispatch(&[(100, 4, true), (200, 4, false)]);
    assert_eq!(wave.decide_shader(&shader_read, DRAW_BATCH, false, None).0, First);
    assert_eq!(wave.decide_shader(&indirect, DRAW_BATCH, true, None).0, Barrier);
    assert_eq!(wave.decide_shader(&indirect, DRAW_BATCH, true, None).0, WaveDecision::ParticleBatchElided);
    assert_eq!(wave.decide_shader(&shader_read, DRAW_BATCH, false, None).0, Barrier);
    // A change of dispatch kind ends the batch even with disjoint accesses.
    let disjoint = dispatch(&[(300, 4, true)]);
    assert_eq!(wave.decide_shader(&disjoint, DRAW_BATCH, true, None).0, Barrier);
    assert_eq!(wave.decide_shader(&shader_read, DRAW_BATCH, false, None).0, Barrier);
}

#[test]
fn particle_batch_off_uses_original_hazard_decisions() {
    let mut wave = HazardWave::default();
    let write = dispatch(&[(100, 4, true)]);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, First);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, Barrier);
    assert_eq!(wave.decide_shader(&write, DRAW_BATCH, false, None).0, Barrier);
    assert_eq!(wave.decide_shader(&dispatch(&[(200, 4, true)]), OTHER, false, None).0, Concurrent);
    assert_eq!(wave.decide_shader(&dispatch(&[(300, 4, true)]), OTHER, true, None).0, Concurrent);
    assert!(!wave.batch_pending());
}

fn uniform(op: AtomicOp) -> MapRef {
    MapRef::new(CommutativeMap::Uniform(op))
}

fn bounds() -> MapRef {
    MapRef::new(CommutativeMap::Fields {
        period: Some(32),
        fields: vec![(0, SMin), (4, SMin), (8, SMin), (12, SMax), (16, SMax), (20, SMax), (24, SMax)],
    })
}

/// One access named at `origin`, at the same Metal and title bytes.
fn named(origin: Origin, address: u64, bytes: u64, kind: Kind) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    access.push_from(origin, (address, bytes), (address, bytes), kind);
    access
}

#[test]
fn origin_never_enters_a_decision_or_equality() {
    for origin in Origin::ALL {
        let a = named(origin, 100, 8, Kind::Write);
        let b = named(Origin::Slot, 100, 8, Kind::Write);
        assert_eq!(a.accesses, b.accesses);
        assert_eq!(sequence(&[("a", a.clone()), ("b", named(Origin::Root, 108, 8, Kind::Write))]), [First, Concurrent]);
        assert_eq!(sequence(&[("a", a), ("b", named(Origin::Counter, 104, 8, Kind::Read))]), [First, Barrier]);
    }
    // One range named twice is kept once, at its first origin.
    let mut twice = named(Origin::Root, 100, 8, Kind::Read);
    twice.push_from(Origin::Indirect, (100, 8), (100, 8), Kind::Read);
    assert_eq!(twice.accesses.len(), 1);
    assert_eq!(twice.accesses[0].origin, Origin::Root);
}

/// W12-125 TLC trace (`formal/gpu-top15-next-lever/out-run1-model-bug`,
/// `safe_hop_n3_c2_notb`): an indirect dispatch whose program takes a
/// commutative atomic on its own argument bytes still reads those bytes
/// as arguments, so it may not join a wave that takes the same atomic
/// there. The argument read stays a separate access beside the atomic.
#[test]
fn indirect_args_under_a_same_map_atomic_still_wait_for_the_wave() {
    let add = || Kind::Atomic(uniform(AtomicOp::Add));
    let atomic = named(Origin::Slot, 200, 4, add());
    let mut indirect = named(Origin::Slot, 200, 4, add());
    indirect.push_from(Origin::Indirect, (200, 4), (200, 4), Kind::Read);
    assert_eq!(indirect.accesses.len(), 2);
    assert_eq!(sequence(&[("a", atomic.clone()), ("b", atomic.clone())]), [First, Concurrent]);
    assert_eq!(sequence(&[("a", atomic.clone()), ("b", indirect)]), [First, Barrier]);
}

/// Astra P1 (W12-125): on a hop head a store at disjoint Metal and title
/// addresses from the next dispatch's read may be a second wrapper of
/// the same double-mapped bytes. Unproven, it keeps the barrier and the
/// translation in place; proven the sole GPU name, it runs concurrently
/// and the translation hoists. Other heads are not asked.
#[test]
fn hop_heads_fence_writes_without_a_sole_gpu_name() {
    let hop = super::super::metal_submit_plan::HOP_HEADS;
    let reader = named(Origin::Slot, 0x9000, 16, Kind::Read);
    let args = named(Origin::Indirect, 0x9000, 16, Kind::Read);
    let writer = |head: &str, sole: bool| {
        let mut access = DispatchAccess::default();
        access.write((0x1000, 16), (0x40_0000, 16));
        access.read((0x2000, 16), (0x2000, 16));
        let mut asked = 0;
        access.require_sole_backing(super::super::metal_submit_plan::sole_backing_head(head, false), |gpu, title| {
            asked += 1;
            assert_eq!((gpu.start, title.start), (0x1000, 0x40_0000), "writes only");
            sole
        });
        (access, asked)
    };
    let upper = hop.map(|head| head.to_ascii_uppercase());
    for head in hop.into_iter().chain(upper.iter().map(String::as_str)) {
        let (unproven, asked) = writer(head, false);
        assert_eq!(asked, 1);
        assert!(unproven.unknown() && unproven.marked(Unknown::UnprovenBacking), "{head}");
        assert_eq!(sequence(&[("w", unproven.clone()), ("r", reader.clone())]), [First, Barrier]);
        let mut guard = HoistGuard::default();
        guard.add(&unproven);
        assert!(guard.earlier_unknown() && guard.refuses(&args));
        let (proven, _) = writer(head, true);
        assert!(!proven.unknown());
        assert_eq!(sequence(&[("w", proven.clone()), ("r", reader.clone())]), [First, Concurrent]);
        let mut guard = HoistGuard::default();
        guard.add(&proven);
        assert!(!guard.refuses(&args));
    }
    for head in [PARTICLE_HEAD, "11eeb27c2d15980d", "5e436c09d90ed218"] {
        let (access, asked) = writer(head, false);
        assert_eq!(asked, 0, "{head}");
        assert!(!access.unknown());
    }
}

#[test]
fn hop_heads_switch_takes_the_literal_one_only() {
    assert!(hop_heads_switch(Some("1")));
    for off in [None, Some("0"), Some("on"), Some("TRUE"), Some("true"), Some(" 1 "), Some("1 "), Some("")] {
        assert!(!hop_heads_switch(off), "{off:?}");
    }
}

#[test]
fn the_conflict_names_the_first_reason_a_barrier_goes_in() {
    let mut unknown = DispatchAccess::default();
    unknown.mark(Unknown::HeapUnresolved);
    let known = dispatch(&[(100, 4, true)]);
    assert_eq!(known.conflict(&unknown), Some(Conflict::UnknownNext));
    assert_eq!(unknown.conflict(&known), Some(Conflict::UnknownWave));
    assert_eq!(unknown.conflict(&unknown), Some(Conflict::UnknownWave));
    assert_eq!(textures(true, false).conflict(&textures(false, true)), Some(Conflict::Texture));
    assert_eq!(textures(false, true).conflict(&textures(true, false)), Some(Conflict::Texture));
    assert_eq!(textures(true, false).conflict(&textures(true, false)), None);
    // Buffers: origins, the pair, same or partial bytes, the ranges.
    let root = named(Origin::Root, 0x1000, 0x10_0000, Kind::Write);
    let slot = named(Origin::Slot, 0x8000, 0x100, Kind::Read);
    assert_eq!(root.conflict(&slot), Some(Conflict::Buffer {
        wave: Origin::Root, next: Origin::Slot, pair: Pair::WriteRead, same: false,
        wave_gpu: Some((0x1000, 0x10_0000)), wave_title: (0x1000, 0x10_0000), next_gpu: Some((0x8000, 0x100)), next_title: (0x8000, 0x100),
        wave_shader: None, next_shader: None,
    }));
    let Some(Conflict::Buffer { pair, same, .. }) = slot.conflict(&root) else { panic!() };
    assert_eq!((pair, same), (Pair::ReadWrite, false));
    let Some(Conflict::Buffer { pair, same, .. }) = root.conflict(&root) else { panic!() };
    assert_eq!((pair, same), (Pair::WriteWrite, true));
    // Atomics: another alias, another map, against a load.
    let add = uniform(AtomicOp::Add);
    let mut aliased = DispatchAccess::default();
    aliased.atomic((0x9000, 64), (100, 64), add);
    let Some(Conflict::Buffer { pair, .. }) = atomic(100, 64, &add).conflict(&aliased) else { panic!() };
    assert_eq!(pair, Pair::AtomicAlias);
    let Some(Conflict::Buffer { pair, .. }) = atomic(100, 64, &add).conflict(&atomic(100, 64, &uniform(AtomicOp::Or))) else { panic!() };
    assert_eq!(pair, Pair::AtomicMap);
    let Some(Conflict::Buffer { pair, .. }) = atomic(100, 64, &add).conflict(&dispatch(&[(100, 4, false)])) else { panic!() };
    assert_eq!(pair, Pair::AtomicMixed);
    // No conflict where the wave records none.
    assert_eq!(atomic(100, 64, &add).conflict(&atomic(96, 64, &add)), None);
    assert_eq!(known.conflict(&dispatch(&[(104, 4, true)])), None);
}

#[test]
fn decide_returns_the_conflict_only_with_a_barrier() {
    let tag = Some(ShaderTag::of("aa"));
    let mut wave = HazardWave::default();
    let write = dispatch(&[(100, 4, true)]);
    assert_eq!(wave.decide(&write, tag), (First, None));
    assert_eq!(wave.decide(&dispatch(&[(200, 4, true)]), tag), (Concurrent, None));
    let (decision, conflict) = wave.decide(&dispatch(&[(100, 4, false)]), tag);
    assert_eq!(decision, Barrier);
    assert!(matches!(conflict, Some(Conflict::Buffer { pair: Pair::WriteRead, same: true, .. })));
    // The barrier started a new wave holding the read alone.
    assert_eq!(wave.decide(&dispatch(&[(200, 4, false)]), tag), (Concurrent, None));
    // Without diagnostics the same decisions, and no conflict described.
    let mut quiet = HazardWave::default();
    assert_eq!(quiet.decide(&write, None), (First, None));
    assert_eq!(quiet.decide(&dispatch(&[(200, 4, true)]), None), (Concurrent, None));
    assert_eq!(quiet.decide(&dispatch(&[(100, 4, false)]), None), (Barrier, None));
    assert_eq!(quiet.decide(&dispatch(&[(200, 4, false)]), None), (Concurrent, None));
}

/// A wave dispatch writing a pool range and taking a no-return add on a
/// counter word, then one writing the same pool range and taking a
/// returning atomic (a write) on the same word.
fn pool_and_counter() -> (DispatchAccess, DispatchAccess) {
    let mut wave = DispatchAccess::default();
    wave.write((0x4b_0000, 0x4b_0000), (0x4b_0000, 0x4b_0000));
    wave.atomic((0xa0_0000, 4), (0xa0_0000, 4), uniform(Add));
    let mut next = DispatchAccess::default();
    next.write((0x4b_0000, 0x4b_0000), (0x4b_0000, 0x4b_0000));
    next.write((0xa0_0000, 4), (0xa0_0000, 4));
    (wave, next)
}

#[test]
fn conflict_all_is_off_by_default_and_changes_nothing() {
    for value in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("2")] {
        assert!(!parse_opt_in(value), "{value:?}");
    }
    for value in ["1", "on", "TRUE", " true "] {
        assert!(parse_opt_in(Some(value)), "{value:?}");
    }
    assert!(!HazardWave::default().all);
    let (first, next) = pool_and_counter();
    let tag = |s| Some(ShaderTag::of(s));
    let mut off = HazardWave::default();
    assert_eq!(off.decide(&first, tag("4e7bba07")).0, First);
    let (decision, conflict) = off.decide(&next, tag("5e436c09"));
    assert_eq!(decision, Barrier);
    assert!(matches!(conflict, Some(Conflict::Buffer { pair: Pair::WriteWrite, .. })), "{conflict:?}");
    // Off, the planner keeps no pairs, and `note_all` takes no lock.
    assert!(off.found_all.is_empty());
    off.note_all(false, 1);
    assert!(off.found_all.is_empty());
}

#[test]
fn conflict_all_counts_every_pair_behind_the_same_barrier() {
    let (first, next) = pool_and_counter();
    let (a, b) = (ShaderTag::of("4e7bba07ffbe5625"), ShaderTag::of("5e436c09d90ed218"));
    let mut off = HazardWave::default();
    let mut on = HazardWave { all: true, ..HazardWave::default() };
    let off_first = off.decide(&first, Some(a));
    assert_eq!(on.decide(&first, Some(a)), off_first);
    assert!(on.found_all.is_empty());
    let off_next = off.decide(&next, Some(b));
    let on_next = on.decide(&next, Some(b));
    // The same decision and the same first conflict.
    assert_eq!(on_next, off_next);
    assert_eq!(on_next.0, Barrier);
    let pool = AllKind::Buffer { wave: Origin::Slot, next: Origin::Slot, pair: Pair::WriteWrite };
    let counter = AllKind::Buffer { wave: Origin::Slot, next: Origin::Slot, pair: Pair::AtomicMixed };
    assert_eq!(on.found_all, vec![
        AllPair { wave_shader: Some(a), next_shader: b, kind: pool, bytes: 0x4b_0000, next_title: 0x4b_0000 },
        AllPair { wave_shader: Some(a), next_shader: b, kind: counter, bytes: 4, next_title: 0xa0_0000 },
    ]);
    // Without a shader to name, nothing is taken.
    let mut quiet = HazardWave { all: true, ..HazardWave::default() };
    quiet.decide(&first, None);
    assert_eq!(quiet.decide(&next, None).0, Barrier);
    assert!(quiet.found_all.is_empty());

    let mut census = AllCensus::default();
    assert_eq!(census.add(7, &on.found_all, false), None);
    assert_eq!(census.add(7, &on.found_all, true), None);
    assert_eq!(census.add(7, &on.found_all[..1], false), None);
    // A late barrier of frame 6 joins the open frame; frame 8 closes it.
    assert_eq!(census.add(6, &[], false), None);
    let line = census.add(8, &on.found_all[1..], false).unwrap();
    assert_eq!(line, "frame=7 head=4e7bba07 dispatches=3 multi=2 pairs=5 groups=4 \
        top=4e7bba07>5e436c09/slot>slot/ww/4800KiB/first=2,\
        4e7bba07>5e436c09/slot>slot/atomic_mixed/1KiB/first=1,\
        4e7bba07>5e436c09/slot>slot/atomic_mixed/1KiB/repeat=1,\
        4e7bba07>5e436c09/slot>slot/ww/4800KiB/repeat=1");
    assert_eq!(census.take_line().unwrap(), "frame=8 head=4e7bba07 dispatches=1 multi=0 pairs=1 groups=1 \
        top=4e7bba07>5e436c09/slot>slot/atomic_mixed/1KiB/first=1");
    assert_eq!(census.take_line(), None);
}

#[test]
fn conflict_all_names_every_wave_shader_behind_identical_ranges() {
    let (a, b, c) = (ShaderTag::of("aaaaaaaa"), ShaderTag::of("bbbbbbbb"), ShaderTag::of("cccccccc"));
    let read = dispatch(&[(0x1000, 64, false)]);
    let mut wave = HazardWave { all: true, ..HazardWave::default() };
    let mut off = HazardWave::default();
    for (shader, decision) in [(a, First), (b, Concurrent)] {
        assert_eq!(wave.decide(&read, Some(shader)), (decision, None));
        assert_eq!(off.decide(&read, Some(shader)), (decision, None));
    }
    // `join` keeps one copy of the range; the census keeps both readers.
    assert_eq!(wave.accesses.accesses.len(), 1);
    assert!(off.all_accesses.is_empty());
    let write = dispatch(&[(0x1000, 64, true)]);
    let on_next = wave.decide(&write, Some(c));
    // The same decision and first conflict as with the census off.
    assert_eq!(on_next, off.decide(&write, Some(c)));
    assert!(matches!(on_next, (Barrier, Some(Conflict::Buffer { wave_shader: Some(w), .. })) if w == a), "{on_next:?}");
    let kind = AllKind::Buffer { wave: Origin::Slot, next: Origin::Slot, pair: Pair::ReadWrite };
    assert_eq!(wave.found_all, vec![
        AllPair { wave_shader: Some(a), next_shader: c, kind, bytes: 64, next_title: 0x1000 },
        AllPair { wave_shader: Some(b), next_shader: c, kind, bytes: 64, next_title: 0x1000 },
    ]);
    // The barrier started a new wave of `c` alone.
    assert_eq!(wave.all_accesses.len(), 1);
    assert_eq!(wave.all_accesses[0].1, Some(c));
}

#[test]
fn conflict_all_flush_logs_the_last_frame() {
    let _census = CONFLICT_ALL_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = take_conflict_all();
    let (first, next) = pool_and_counter();
    let mut wave = HazardWave { all: true, ..HazardWave::default() };
    wave.decide(&first, Some(ShaderTag::of("4e7bba07")));
    wave.decide(&next, Some(ShaderTag::of("5e436c09")));
    let found = std::mem::take(&mut wave.found_all);
    {
        let mut census = CONFLICT_ALL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // No later frame closes frame 11.
        assert_eq!(census.add(11, &found, false), None);
    }
    let line = take_conflict_all().expect("the last frame");
    assert!(line.starts_with("frame=11 head=4e7bba07 dispatches=1 multi=1 pairs=2 groups=2 "), "{line}");
    assert_eq!(take_conflict_all(), None);
}

#[test]
fn conflict_all_lists_reasons_beside_buffer_pairs() {
    let mut wave = HazardWave { all: true, ..HazardWave::default() };
    let tag = ShaderTag::of("aa");
    wave.decide(&with(textures(false, true), &dispatch(&[(100, 4, true)])), Some(tag));
    let mut next = with(textures(true, false), &dispatch(&[(100, 4, false)]));
    next.mark(Unknown::NoViewFacts);
    assert_eq!(wave.decide(&next, Some(tag)).0, Barrier);
    let kinds: Vec<AllKind> = wave.found_all.iter().map(|p| p.kind).collect();
    assert_eq!(kinds, [
        AllKind::UnknownNext,
        AllKind::Texture,
        AllKind::Buffer { wave: Origin::Slot, next: Origin::Slot, pair: Pair::WriteRead },
    ]);
    assert_eq!(wave.found_all[0].wave_shader, None);
    assert_eq!(wave.found_all[2].wave_shader, Some(tag));
}

#[test]
fn a_buffer_conflict_names_the_wave_dispatch_that_recorded_the_bytes() {
    let (a, b, c) = (ShaderTag::of("4e7bba07ffbe5625"), ShaderTag::of("5e436c09d90ed218"), ShaderTag::of("c0ffee"));
    assert_eq!(format!("{a:?} {c:?}"), "4e7bba07 c0ffee");
    let mut wave = HazardWave::default();
    // a writes 100, b writes 200 (and 100 again, already the wave's).
    assert_eq!(wave.decide(&dispatch(&[(100, 4, true)]), Some(a)).0, First);
    assert_eq!(wave.decide(&dispatch(&[(200, 4, true)]), Some(b)).0, Concurrent);
    // c reads 200: b's bytes.
    let (decision, conflict) = wave.decide(&dispatch(&[(200, 4, false)]), Some(c));
    assert_eq!(decision, Barrier);
    let Some(Conflict::Buffer { wave_shader, next_shader, .. }) = conflict else { panic!("{conflict:?}") };
    assert_eq!((wave_shader, next_shader), (Some(b), Some(c)));
    assert!(conflict_sample(&conflict.unwrap()).unwrap()
        .starts_with("slot>slot pair=wr same=true wave_shader=5e436c09 next_shader=c0ffee "), "{conflict:?}");
    // The barrier cleared the owners: the new wave is c's alone.
    let (_, conflict) = wave.decide(&dispatch(&[(200, 4, true)]), Some(a));
    let Some(Conflict::Buffer { wave_shader, next_shader, .. }) = conflict else { panic!("{conflict:?}") };
    assert_eq!((wave_shader, next_shader), (Some(c), Some(a)));
    // A dispatch joined without diagnostics leaves its bytes unnamed.
    let mut mixed = HazardWave::default();
    assert_eq!(mixed.decide(&dispatch(&[(100, 4, true)]), Some(a)).0, First);
    assert_eq!(mixed.decide(&dispatch(&[(200, 4, true)]), None).0, Concurrent);
    assert_eq!(mixed.decide(&dispatch(&[(300, 4, true)]), Some(b)).0, Concurrent);
    let (_, conflict) = mixed.decide(&dispatch(&[(100, 4, false)]), Some(c));
    assert!(matches!(conflict, Some(Conflict::Buffer { wave_shader: None, .. })), "{conflict:?}");
    let mut mixed = HazardWave::default();
    assert_eq!(mixed.decide(&dispatch(&[(200, 4, true)]), None).0, First);
    assert_eq!(mixed.decide(&dispatch(&[(300, 4, true)]), Some(b)).0, Concurrent);
    let (_, conflict) = mixed.decide(&dispatch(&[(300, 4, false)]), Some(c));
    assert!(matches!(conflict, Some(Conflict::Buffer { wave_shader: Some(tag), .. }) if tag == b), "{conflict:?}");
}

#[test]
fn a_counter_conflict_names_no_metal_bytes() {
    // A counter at title 0x2000 against a slot whose Metal alias of the
    // same title bytes is 0x9000: the same bytes, Metal unknown.
    let counter = named(Origin::Counter, 0x2000, 4, Kind::Write);
    let mut slot = DispatchAccess::default();
    slot.read((0x9000, 4), (0x2000, 4));
    let conflict = counter.conflict(&slot).unwrap();
    assert_eq!(conflict, Conflict::Buffer {
        wave: Origin::Counter, next: Origin::Slot, pair: Pair::WriteRead, same: true,
        wave_gpu: None, wave_title: (0x2000, 4), next_gpu: Some((0x9000, 4)), next_title: (0x2000, 4),
        wave_shader: None, next_shader: None,
    });
    assert_eq!(conflict_sample(&conflict).unwrap(),
        "counter>slot pair=wr same=true wave_shader=- next_shader=- wave_gpu=- wave_title=0x2000+0x4 next_gpu=0x9000+0x4 next_title=0x2000+0x4");
    let mut counts = ConflictCounts::default();
    counts.add(&conflict, false);
    counts.add(&slot.conflict(&counter).unwrap(), false);
    assert!(counts.line().ends_with(" same=2 partial=0"), "{}", counts.line());
    // Other title bytes stay partial.
    let mut wide = DispatchAccess::default();
    wide.read((0x9000, 8), (0x2000, 8));
    let Some(Conflict::Buffer { same, next_gpu, .. }) = counter.conflict(&wide) else { panic!() };
    assert_eq!((same, next_gpu), (false, Some((0x9000, 8))));
}

#[test]
fn the_conflict_census_line_lists_non_zero_entries() {
    let mut counts = ConflictCounts::default();
    assert_eq!(counts.line(), "barriers=0 repeat=0 why=- origins=- pairs=- same=0 partial=0");
    let root = named(Origin::Root, 0x1000, 0x1000, Kind::Write);
    let slot = named(Origin::Slot, 0x1800, 0x100, Kind::Write);
    counts.add(&Conflict::UnknownNext, false);
    counts.add(&root.conflict(&slot).unwrap(), true);
    counts.add(&root.conflict(&root).unwrap(), true);
    counts.add(&Conflict::Texture, false);
    assert_eq!(counts.line(),
        "barriers=4 repeat=2 why=unknown_next:1,texture:1,buffer:2 origins=root>slot:1,root>root:1 pairs=ww:2 same=1 partial=1");
    assert_eq!(conflict_sample(&root.conflict(&slot).unwrap()).unwrap(),
        "root>slot pair=ww same=false wave_shader=- next_shader=- wave_gpu=0x1000+0x1000 wave_title=0x1000+0x1000 next_gpu=0x1800+0x100 next_title=0x1800+0x100");
    assert_eq!(conflict_sample(&Conflict::UnknownWave), None);
}

#[test]
fn sample_slots_stop_at_the_budget() {
    let taken = AtomicU64::new(0);
    for _ in 0..CONFLICT_SAMPLES {
        assert!(take_sample(&taken));
    }
    assert!(!take_sample(&taken));
    assert!(!take_sample(&taken));
    assert_eq!(taken.load(Ordering::Relaxed), CONFLICT_SAMPLES);
}

#[test]
fn root_kinds_parse_on_by_default() {
    for value in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("true"), Some("2")] {
        assert!(parse_root_kinds(value), "{value:?}");
    }
    for value in [Some("0"), Some(" 0 "), Some("off"), Some("false")] {
        assert!(!parse_root_kinds(value), "{value:?}");
    }
}

#[test]
fn a_root_uav_takes_only_a_uniform_atomic_and_only_when_on() {
    let add = BindingAccess::Atomic(uniform(AtomicOp::Add));
    let fields = BindingAccess::Atomic(bounds());
    // Off: as before the switch, whatever the summary says.
    for access in [None, Some(&add), Some(&fields), Some(&BindingAccess::Read), Some(&BindingAccess::Write)] {
        assert_eq!(root_kind(true, access, false), Kind::Write);
        assert_eq!(root_kind(false, access, false), Kind::Read);
        assert_eq!(root_kind(false, access, true), Kind::Read);
    }
    // On: a uniform atomic only; a field map (a root view names no
    // field), a summary read (the emitter saw a store) or none: a write.
    assert_eq!(root_kind(true, Some(&add), true), Kind::Atomic(uniform(AtomicOp::Add)));
    for access in [None, Some(&fields), Some(&BindingAccess::Read), Some(&BindingAccess::Write)] {
        assert_eq!(root_kind(true, access, true), Kind::Write);
    }
}

#[test]
fn open_ended_root_atomics_of_one_op_share_a_wave_and_nothing_else_does() {
    // Per-emitter root UAVs: each runs from its address to the buffer's
    // end, so every later one lies inside every earlier one.
    let emitter = |at: u64, kind: Kind| {
        let mut access = DispatchAccess::default();
        access.push_from(Origin::Root, (0x10_0000 + at, 0x1_0000 - at), (0x4000_0000 + at, 0x1_0000 - at), kind);
        access
    };
    let add = || Kind::Atomic(uniform(AtomicOp::Add));
    assert_eq!(sequence(&[("u", emitter(0, add())), ("u", emitter(0x100, add())), ("u", emitter(0x200, add()))]),
        [First, Concurrent, Concurrent]);
    // As writes (the switch off) every one fences the next.
    assert_eq!(sequence(&[("u", emitter(0, Kind::Write)), ("u", emitter(0x100, Kind::Write)), ("u", emitter(0x200, Kind::Write))]),
        [First, Barrier, Barrier]);
    // Another op, a load or a store of the same bytes still fences.
    for other in [Kind::Atomic(uniform(AtomicOp::Or)), Kind::Read, Kind::Write] {
        assert_eq!(sequence(&[("u", emitter(0, add())), ("o", emitter(0x100, other))]), [First, Barrier], "{other:?}");
        assert_eq!(sequence(&[("o", emitter(0x100, other)), ("u", emitter(0, add()))]), [First, Barrier], "{other:?}");
    }
    // The same title bytes under another Metal alias do not commute.
    let mut aliased = DispatchAccess::default();
    aliased.push_from(Origin::Root, (0x90_0000, 0x1_0000), (0x4000_0000, 0x1_0000), add());
    assert_eq!(sequence(&[("u", emitter(0, add())), ("a", aliased)]), [First, Barrier]);
}

#[test]
fn raw_war_waw_within_and_across_pipelines() {
    for second in ["a", "b"] {
        for (first_write, second_write) in [(true, false), (false, true), (true, true)] {
            assert_eq!(sequence(&[("a", dispatch(&[(100, 8, first_write)])), (second, dispatch(&[(104, 8, second_write)]))]), [First, Barrier]);
        }
    }
}

#[test]
fn ranges_are_half_open_bytes() {
    // [100, 108) and [108, 116) touch no common byte.
    for (a, b) in [(true, true), (true, false), (false, true)] {
        assert_eq!(sequence(&[("a", dispatch(&[(100, 8, a)])), ("a", dispatch(&[(108, 8, b)]))]), [First, Concurrent]);
        assert_eq!(sequence(&[("a", dispatch(&[(100, 8, a)])), ("a", dispatch(&[(107, 8, b)]))]), [First, Barrier]);
        assert_eq!(sequence(&[("a", dispatch(&[(100, 8, a)])), ("a", dispatch(&[(92, 9, b)]))]), [First, Barrier]);
        assert_eq!(sequence(&[("a", dispatch(&[(100, 8, a)])), ("a", dispatch(&[(92, 8, b)]))]), [First, Concurrent]);
    }
}

#[test]
fn a_conflict_with_any_earlier_dispatch_of_the_wave_fences() {
    // The third dispatch is clear of the second but reads what the
    // first wrote: the wave holds every dispatch since the barrier.
    // Once that barrier fires, both earlier dispatches are complete, so
    // a fourth dispatch reading the second's write runs concurrently with
    // the third; a fifth writing what the third read barriers again.
    assert_eq!(sequence(&[
        ("a", dispatch(&[(100, 4, true)])),
        ("a", dispatch(&[(200, 4, true)])),
        ("a", dispatch(&[(100, 4, false)])),
        ("a", dispatch(&[(200, 4, false)])),
        ("a", dispatch(&[(100, 4, true)])),
    ]), [First, Concurrent, Barrier, Concurrent, Barrier]);
}

#[test]
fn the_metal_or_the_title_name_alone_overlaps() {
    // One title range wrapped by two Metal buffers at different Metal
    // addresses, and two title ranges a Metal window happens to join.
    let mut a = DispatchAccess::default();
    a.write((5000, 8), (100, 8));
    let mut b = DispatchAccess::default();
    b.read((9000, 8), (100, 8));
    assert_eq!(sequence(&[("a", a.clone()), ("b", b)]), [First, Barrier]);
    let mut c = DispatchAccess::default();
    c.read((5000, 8), (700, 8));
    assert_eq!(sequence(&[("a", a), ("c", c)]), [First, Barrier]);
}

#[test]
fn read_read_and_disjoint_writes_share_wave_across_pipelines() {
    assert_eq!(sequence(&[
        ("a", dispatch(&[(100, 4, false), (200, 8, true)])),
        ("b", dispatch(&[(100, 4, false), (208, 8, true)])),
        ("b", dispatch(&[(200, 4, false)])),
        ("a", dispatch(&[(208, 4, true)])),
    ]), [First, Concurrent, Barrier, Concurrent]);
}

#[test]
fn exposure_clear_accumulate_reduce_and_consume_are_ordered() {
    assert_eq!(sequence(&[
        ("clear", dispatch(&[(100, 256, true)])),
        ("accumulate", dispatch(&[(100, 256, true), (500, 16, false)])),
        ("reduce", dispatch(&[(100, 256, false), (1000, 4, true)])),
        ("tonemap", dispatch(&[(1000, 4, false)])),
    ]), [First, Barrier, Barrier, Barrier]);
}

#[test]
fn indirect_args_and_count_read_earlier_writes() {
    for (address, bytes) in [(102, 4), (304, 4)] {
        assert_eq!(sequence(&[
            ("producer", dispatch(&[(address, bytes, true)])),
            ("indirect", dispatch(&[(100, 12, false), (304, 4, false)])),
        ]), [First, Barrier]);
    }
}

#[test]
fn cull_counters_commute_until_a_reader_or_an_indirect_consumer() {
    // The BatchCull / MeshletCull shape (`VICTORY_METAL_PARTICLE_CONCURRENT=cull`):
    // dispatches bump a visible count with no-return adds
    // (`InterlockedAdd` whose result is unused) and write their own
    // survivors; then an indirect dispatch takes its arguments and
    // count from what they made.
    const COUNTER: u64 = 0x1000;
    const ARGS: u64 = 0x2000;
    let add = uniform(Add);
    let cull = |out: u64| with(atomic(COUNTER, 4, &add), &dispatch(&[(out, 64, true), (0x9000, 256, false)]));
    // Counter adds commute; outputs are disjoint; a shared input is read.
    assert_eq!(sequence(&[("c", cull(0x3000)), ("c", cull(0x3040))]), [First, Concurrent]);
    // An indirect consumer counting by the counter: RAW over an atomic.
    let consumer = dispatch(&[(ARGS, 12, false), (COUNTER, 4, false)]);
    assert_eq!(sequence(&[("c", cull(0x3000)), ("c", cull(0x3040)), ("i", consumer)]), [First, Concurrent, Barrier]);
    // One whose arguments are survivors the wave wrote.
    let from_survivors = dispatch(&[(0x3040, 12, false)]);
    assert_eq!(sequence(&[("c", cull(0x3000)), ("c", cull(0x3040)), ("i", from_survivors)]), [First, Concurrent, Barrier]);
    // A store to the counter (its clear) on either side of the adds.
    let clear = dispatch(&[(COUNTER, 4, true)]);
    assert_eq!(sequence(&[("c", cull(0x3000)), ("z", clear.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("z", clear), ("c", cull(0x3000))]), [First, Barrier]);
    // A returning append (`idx = InterlockedAdd(counter, 1)`, `glc`) is a
    // write of its binding in the summary
    // (`returning_float_wide_and_mixed_accesses_refuse_the_binding`):
    // two appenders order even into disjoint rows.
    let append = |out: u64| dispatch(&[(COUNTER, 4, true), (out, 64, true)]);
    assert_eq!(sequence(&[("a", append(0x3000)), ("a", append(0x3040))]), [First, Barrier]);
    // Forced hoisting never lifts a translation above the counter's
    // atomics or the survivors' stores; other arguments it does.
    let mut guard = HoistGuard::default();
    guard.add(&cull(0x3000));
    assert!(guard.refuses(&dispatch(&[(COUNTER, 4, false)])));
    assert!(guard.refuses(&dispatch(&[(0x3000, 12, false)])));
    assert!(!guard.refuses(&dispatch(&[(ARGS, 12, false)])));
}

#[test]
fn encoder_tallies_count_the_waves_decisions() {
    let mut unknown = dispatch(&[(100, 4, false)]);
    unknown.mark(Unknown::NoSummary);
    let mut wave = HazardWave::default();
    let mut tally = EncoderHazards::default();
    for access in [dispatch(&[(100, 4, true)]), dispatch(&[(200, 4, true)]), dispatch(&[(100, 4, false)]), unknown] {
        let decision = wave.record(&access);
        tally.note(&access, decision);
    }
    assert_eq!(tally, EncoderHazards {
        encoders: 0, dispatches: 4, concurrent: 1, barriers: 2, unknown: 1, particle_batch_elided: 0, backing_unknown: 0, rt_resolve_batch_elided: 0, why: 1 << Unknown::NoSummary as u8,
        ..Default::default()
    });
}

#[test]
fn heads_line_ranks_concurrent_and_unknown_heads() {
    let tally = |encoders, dispatches, concurrent, barriers, unknown, why: &[Unknown]| EncoderHazards {
        encoders, dispatches, concurrent, barriers, unknown, particle_batch_elided: 0, backing_unknown: 0, rt_resolve_batch_elided: 0,
        why: why.iter().fold(0u32, |bits, w| bits | 1 << *w as u8),
        ..Default::default()
    };
    let mut heads: HashMap<String, EncoderHazards> = [
        ("aa".to_string(), tally(2, 10, 3, 1, 0, &[])),
        ("bb".to_string(), tally(1, 40, 30, 2, 4, &[Unknown::RootMemory, Unknown::NoSummary])),
        ("cc".to_string(), tally(5, 8, 0, 0, 8, &[Unknown::HeapUnresolved])),
        ("dd".to_string(), tally(1, 3, 3, 0, 0, &[])),
    ].into_iter().collect();
    // Ties go by head; reasons in `Unknown::ALL` order.
    assert_eq!(heads_line(&heads, 2), "ccs_hazard_heads=4 top_concurrent=bb:1/40/30/2/4,aa:2/10/3/1/0 \
        top_unknown=cc:8/8[heap_unresolved],bb:4/40[no_summary+root_memory]");
    assert_eq!(heads_line(&HashMap::new(), 8), "ccs_hazard_heads=0 top_concurrent= top_unknown=");
    heads.get_mut("bb").unwrap().particle_batch_elided = 12;
    assert!(heads_line(&heads, 2).ends_with(" particle_batch_elided=12"));
}

/// W12-153: a head's `[reasons]` are its whole encoder's; the blame
/// names the shaders behind them by full digest. It changes no decision,
/// counts every unknown dispatch once (named or `other`) and merges per
/// head.
#[test]
fn blame_names_the_unknown_dispatches_by_shader() {
    let unknown = |why: Unknown| {
        let mut access = dispatch(&[(100, 4, false)]);
        access.mark(why);
        access
    };
    let run = |blame: bool| {
        let mut wave = HazardWave::default();
        let mut tally = EncoderHazards::default();
        let mut decisions = Vec::new();
        let mut accesses = vec![
            ("91b10a7300000000", dispatch(&[(0x100, 4, true)])),
            // One 8-hex prefix, two shaders: named apart.
            ("1f32b230aaaa0001", unknown(Unknown::NoViewFacts)),
            ("1f32b230aaaa0001", unknown(Unknown::NoViewFacts)),
            ("1f32b230bbbb0002", unknown(Unknown::Backing)),
        ];
        let fill = ["a000000000000001", "a000000000000002", "a000000000000003", "a000000000000004", "a000000000000005", "a000000000000006"];
        accesses.extend(fill.iter().map(|shader| (*shader, unknown(Unknown::NoSummary))));
        accesses.extend([
            // The slots are full; no digest: both `other`.
            ("c000000000000009", unknown(Unknown::RootMemory)),
            ("nodigest", unknown(Unknown::RootMemory)),
            ("91b10a7300000000", dispatch(&[(0x200, 4, true)])),
        ]);
        for (shader, access) in &accesses {
            let decision = wave.record(access);
            decisions.push(decision);
            tally.note(access, decision);
            if blame {
                tally.blame(access, shader);
            }
        }
        (decisions, tally)
    };
    let (plain_decisions, plain) = run(false);
    let (decisions, blamed) = run(true);
    assert_eq!(decisions, plain_decisions);
    assert_eq!(EncoderHazards { culprits: Default::default(), culprit_other: 0, ..blamed }, plain);
    let named: u64 = blamed.culprits.iter().map(|c| c.unknown).sum();
    assert_eq!(named + blamed.culprit_other, blamed.unknown);
    assert_eq!(blamed.culprit_other, 2);
    let mut heads: HashMap<String, EncoderHazards> = [("91b10a73".to_string(), blamed)].into_iter().collect();
    assert_eq!(heads_line(&heads, 1), "ccs_hazard_heads=1 top_concurrent= \
        top_unknown=91b10a73:11/13[no_summary+root_memory+no_view_facts+backing]\
        {1f32b230aaaa0001:2[no_view_facts]|1f32b230bbbb0002:1[backing]|a000000000000001:1[no_summary]|a000000000000002:1[no_summary]|\
        a000000000000003:1[no_summary]|a000000000000004:1[no_summary]|a000000000000005:1[no_summary]|a000000000000006:1[no_summary]}+other:2");
    // An unblamed encoder (the flag off) leaves the census as it was.
    let before = heads["91b10a73"];
    heads.get_mut("91b10a73").unwrap().add(&plain);
    assert_eq!(heads["91b10a73"].culprits, before.culprits);
    assert_eq!(heads["91b10a73"].culprit_other, before.culprit_other);
    // A second encoder of the head: same shaders merge, a new one falls to `other`.
    let mut more = EncoderHazards::default();
    let again = unknown(Unknown::NoViewFacts);
    more.note(&again, WaveDecision::Barrier);
    more.blame(&again, "1f32b230aaaa0001");
    let late = unknown(Unknown::Counter);
    more.note(&late, WaveDecision::Barrier);
    more.blame(&late, "d000000000000000");
    heads.get_mut("91b10a73").unwrap().add(&more);
    let total = heads["91b10a73"];
    assert_eq!(total.culprits[0], Culprit { shader: 0x1f32b230aaaa0001, unknown: 3, why: 1 << Unknown::NoViewFacts as u8 });
    assert_eq!(total.culprit_other, 3);
    assert_eq!(total.culprits.iter().map(|c| c.unknown).sum::<u64>() + total.culprit_other, before.unknown + more.unknown);
}

#[test]
fn unknown_range_orders_both_sides_and_explicit_barrier_resets_wave() {
    let known = dispatch(&[(100, 4, false)]);
    let unknown = dispatch(&[(u64::MAX, 4, true)]);
    assert!(unknown.unknown());
    assert!(dispatch(&[(0, 4, false)]).unknown());
    let mut wave = HazardWave::default();
    assert_eq!(wave.record(&known), First);
    assert_eq!(wave.record(&unknown), Barrier);
    assert_eq!(wave.record(&known), Barrier);
    wave.clear();
    assert_eq!(wave.record(&unknown), First);
    wave.clear();
    assert_eq!(wave.record(&known), First);
}

#[test]
fn r1_texture_reads_share_a_wave_without_texture_writers() {
    // Particle updates: every dispatch reads textures, none writes one.
    let update = with(textures(true, false), &dispatch(&[(100, 64, false)]));
    assert_eq!(sequence(&[("u", update.clone()), ("u", update.clone()), ("u", update.clone())]), [First, Concurrent, Concurrent]);
    // Any texture writer conflicts with a texture reader on either side
    // and with another writer: all textures are one location.
    let writer = textures(false, true);
    assert_eq!(sequence(&[("u", update.clone()), ("w", writer.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("w", writer.clone()), ("u", update.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("w", writer.clone()), ("w", writer.clone())]), [First, Barrier]);
    // A writer reached later in the wave fences the readers before it,
    // and after the barrier the readers share again.
    assert_eq!(sequence(&[("u", update.clone()), ("u", update.clone()), ("w", writer.clone()), ("u", update.clone()), ("u", update)]),
        [First, Concurrent, Barrier, Barrier, Concurrent]);
    // Buffer-only dispatches are free of a texture writer.
    assert_eq!(sequence(&[("w", writer), ("b", dispatch(&[(100, 4, true)]))]), [First, Concurrent]);
}

#[test]
fn r2_same_uniform_atomics_commute_and_nothing_else_does() {
    for op in AtomicOp::ALL {
        let map = uniform(op);
        assert_eq!(sequence(&[("a", atomic(100, 64, &map)), ("b", atomic(96, 64, &map))]), [First, Concurrent], "{op:?}");
        for other in AtomicOp::ALL.into_iter().filter(|&other| other != op) {
            assert_eq!(sequence(&[("a", atomic(100, 64, &map)), ("b", atomic(100, 64, &uniform(other)))]), [First, Barrier], "{op:?} {other:?}");
        }
        // A load or a store of the same bytes, in either order.
        for write in [false, true] {
            assert_eq!(sequence(&[("a", atomic(100, 64, &map)), ("b", dispatch(&[(120, 4, write)]))]), [First, Barrier]);
            assert_eq!(sequence(&[("b", dispatch(&[(120, 4, write)])), ("a", atomic(100, 64, &map))]), [First, Barrier]);
        }
        // A dispatch that also loads the bytes through another binding.
        let both = with(atomic(100, 64, &map), &dispatch(&[(100, 4, false)]));
        assert_eq!(sequence(&[("a", atomic(100, 64, &map)), ("b", both)]), [First, Barrier]);
    }
}

#[test]
fn r2_field_maps_commute_only_aligned_and_equal() {
    let map = bounds();
    // Emitters with their own element, the same element, or elements of
    // one shared view: aligned on the 32-byte stride.
    for b in [100, 132, 164, 4196] {
        assert_eq!(sequence(&[("u", atomic(100, 32, &map)), ("u", atomic(b, 32, &map)), ("u", atomic(100, 4128, &map))]),
            [First, Concurrent, Concurrent], "{b}");
    }
    // Misaligned: field 0 of one meets field 4 of the other.
    assert_eq!(sequence(&[("u", atomic(100, 64, &map)), ("u", atomic(104, 64, &map))]), [First, Barrier]);
    // Same fields, another stride; another op on a field; a raw map.
    let other_stride = MapRef::new(CommutativeMap::Fields { period: Some(64), fields: map_fields(&map) });
    let other_op = MapRef::new(CommutativeMap::Fields {
        period: Some(32), fields: vec![(0, SMin), (4, SMin), (8, SMin), (12, SMax), (16, SMax), (20, SMax), (24, UMax)],
    });
    let raw = MapRef::new(CommutativeMap::Fields { period: None, fields: map_fields(&map) });
    for other in [other_stride, other_op, raw, uniform(SMin), uniform(SMax)] {
        assert_eq!(sequence(&[("u", atomic(100, 64, &map)), ("u", atomic(100, 64, &other))]), [First, Barrier], "{other:?}");
    }
    // Raw maps: the same start only.
    assert_eq!(sequence(&[("u", atomic(100, 64, &raw)), ("u", atomic(100, 64, &raw))]), [First, Concurrent]);
    assert_eq!(sequence(&[("u", atomic(100, 64, &raw)), ("u", atomic(132, 64, &raw))]), [First, Barrier]);
}

fn map_fields(map: &CommutativeMap) -> Vec<(u32, AtomicOp)> {
    let CommutativeMap::Fields { fields, .. } = map else { unreachable!() };
    fields.clone()
}

#[test]
fn r2_needs_one_metal_alias_of_the_bytes() {
    let map = uniform(Add);
    let mut a = DispatchAccess::default();
    a.atomic((5000, 64), (100, 64), map);
    let mut b = DispatchAccess::default();
    b.atomic((5000, 64), (100, 64), map);
    assert_eq!(sequence(&[("a", a.clone()), ("b", b)]), [First, Concurrent]);
    // The same title bytes through another Metal buffer.
    let mut c = DispatchAccess::default();
    c.atomic((9000, 64), (100, 64), map);
    assert_eq!(sequence(&[("a", a), ("c", c)]), [First, Barrier]);
}

/// Runs each dispatch's atomics on a memory of `words` dwords, in the
/// order `order` (a permutation of all (dispatch, atomic) pairs that
/// keeps each dispatch's own order or not: atomics of one dispatch run
/// in any lane order on the GPU too).
fn run(order: &[(usize, usize)], dispatches: &[Vec<(usize, AtomicOp, u32)>], words: usize) -> Vec<u32> {
    let mut memory: Vec<u32> = (0..words as u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
    for &(d, k) in order {
        let (word, op, x) = dispatches[d][k];
        memory[word] = op.apply(memory[word], x);
    }
    memory
}

/// Every interleaving of `n` atomics.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for rest in permutations(n - 1) {
        for at in 0..=rest.len() {
            let mut p = rest.clone();
            p.insert(at, n - 1);
            out.push(p);
        }
    }
    out
}

/// A tiny deterministic generator for the randomized cases.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

#[test]
fn r2_every_commutative_op_gives_one_memory_in_every_interleaving() {
    // Exhaustive on small widths: two dispatches of two atomics each on
    // the same dword and on two dwords, every interleaving of the four.
    let values: [u32; 7] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1234_5678];
    for op in AtomicOp::ALL {
        for &a in &values {
            for &b in &values {
                for words in [1, 2] {
                    let dispatches = vec![
                        vec![(0, op, a), ((words - 1), op, b)],
                        vec![((words - 1), op, b ^ a), (0, op, a.wrapping_add(b))],
                    ];
                    let all: Vec<(usize, usize)> = (0..2).flat_map(|d| (0..2).map(move |k| (d, k))).collect();
                    let reference = run(&all, &dispatches, words);
                    for p in permutations(4) {
                        let order: Vec<_> = p.iter().map(|&i| all[i]).collect();
                        assert_eq!(run(&order, &dispatches, words), reference, "{op:?} {a:#x} {b:#x}");
                    }
                }
            }
        }
    }
    // Randomized: one field map (UpdateParticles' bounds), many
    // dispatches over a shared element array, random interleavings.
    let map = bounds();
    let CommutativeMap::Fields { fields, period: Some(stride) } = &*map else { unreachable!() };
    let mut rng = Lcg(0x5eed);
    for _ in 0..200 {
        let elements = 1 + rng.next() as usize % 3;
        let dispatches: Vec<Vec<(usize, AtomicOp, u32)>> = (0..1 + rng.next() % 6).map(|_| {
            (0..1 + rng.next() % 12).map(|_| {
                let (at, op) = fields[rng.next() as usize % fields.len()];
                let element = rng.next() as usize % elements;
                (element * (*stride as usize / 4) + at as usize / 4, op, rng.next())
            }).collect()
        }).collect();
        let words = elements * *stride as usize / 4;
        let all: Vec<(usize, usize)> = dispatches.iter().enumerate()
            .flat_map(|(d, atomics)| (0..atomics.len()).map(move |k| (d, k))).collect();
        let reference = run(&all, &dispatches, words);
        for _ in 0..20 {
            let mut order = all.clone();
            for i in (1..order.len()).rev() {
                order.swap(i, rng.next() as usize % (i + 1));
            }
            assert_eq!(run(&order, &dispatches, words), reference);
        }
    }
}

#[test]
fn r2_refused_mixes_do_not_commute_as_memory_either() {
    // Why the classifier refuses them: two ops on one field, an atomic
    // with a store, or an atomic whose old value is returned give
    // different memory (or results) in different orders.
    let start = 5;
    assert_ne!(SMax.apply(SMin.apply(start, 3), 9), SMin.apply(SMax.apply(start, 9), 3));
    assert_ne!(Add.apply(start, 1), Add.apply(7, 1)); // store 7 before or after the add
    let returned = |first: u32| Add.apply(start, first); // what the second sees
    assert_ne!(returned(1), returned(2));
}

#[test]
fn hoisted_translations_keep_their_records_apart_from_the_wave() {
    // `IndirectInterval::On` writes the interval's records at a site
    // fenced from its dispatches, so the planner sees only title
    // accesses: the argument bytes each dispatch reads stay listed and
    // a later writer of them is fenced.
    let reader = dispatch(&[(100, 12, false)]);
    assert_eq!(sequence(&[("a", reader.clone()), ("b", reader.clone())]), [First, Concurrent]);
    assert_eq!(sequence(&[("a", reader.clone()), ("w", dispatch(&[(104, 4, true)]))]), [First, Barrier]);
    let mut wave = HazardWave::default();
    assert_eq!(wave.record(&reader), First);
    wave.clear(); // the barrier after the site
    assert_eq!(wave.record(&dispatch(&[(104, 4, true)])), First);
}

#[test]
fn r2_field_maps_need_a_period_dividing_the_address_wrap() {
    // A period of 12 does not divide 2^32: the map is refused even at
    // the same start (the summary never makes one).
    let twelve = MapRef::new(CommutativeMap::Fields { period: Some(12), fields: vec![(0, SMin), (8, SMax)] });
    assert_eq!(sequence(&[("u", atomic(100, 24, &twelve)), ("u", atomic(100, 24, &twelve))]), [First, Barrier]);
    let thirty_two = MapRef::new(CommutativeMap::Fields { period: Some(32), fields: vec![(0, SMin), (8, SMax)] });
    assert_eq!(sequence(&[("u", atomic(100, 64, &thirty_two)), ("u", atomic(132, 64, &thirty_two))]), [First, Concurrent]);
}

#[test]
fn forced_hoisting_refuses_title_aliases_and_unknown_producers() {
    use crate::backend::metal_submit_plan::{ComputeStep, DispatchGrid, fill_compute_pass_plan};
    // A producer's UAV over title bytes [T, T + 16) at Metal address M1;
    // the next dispatch's indirect arguments over the same title bytes,
    // read through another Metal buffer at M2.
    const T: u64 = 0x4000_0000;
    const M1: u64 = 0x1_0000_0000;
    const M2: u64 = 0x2_0000_0000;
    let mut producer = DispatchAccess::default();
    producer.write((M1, 16), (T, 16));
    let mut args = DispatchAccess::default();
    args.read((M2, 16), (T, 16));
    assert!(!producer.accesses[0].gpu.overlaps(args.accesses[0].gpu));
    // The interval of [producer, consumer] as `mark_interval_early`
    // marks it for the particle encoder, then planned as `1` plans it.
    let plan = |earlier: &DispatchAccess, args: &DispatchAccess| {
        let mut guard = HoistGuard::default();
        guard.add(earlier);
        let grid = if guard.refuses(args) { DispatchGrid::Indirect } else { DispatchGrid::IndirectEarly };
        let mut plan = Vec::new();
        fill_compute_pass_plan([DispatchGrid::Direct, grid], true, true, &mut plan);
        plan
    };
    use ComputeStep::{Barrier as Fence, Dispatch, Translate, TranslateSite};
    let in_place = [Dispatch(0), Fence, Translate(1), Fence, Dispatch(1)];
    let hoisted = [TranslateSite { first: 1, end: 2 }, Fence, Dispatch(0), Dispatch(1)];
    assert_eq!(plan(&producer, &args), in_place);
    // A producer whose accesses are unknown (a failed slot probe), and
    // arguments whose own bytes cannot be named.
    let unknown = DispatchAccess { unknown: true, ..DispatchAccess::default() };
    assert_eq!(plan(&unknown, &args), in_place);
    let mut unlisted = DispatchAccess::default();
    unlisted.read((u64::MAX, 16), (T, 16));
    assert_eq!(plan(&DispatchAccess::default(), &unlisted), in_place);
    // The same Metal bytes under another title name, and an atomic.
    let mut metal_alias = DispatchAccess::default();
    metal_alias.write((M2, 16), (T + 0x100, 16));
    assert_eq!(plan(&metal_alias, &args), in_place);
    let mut atomic = DispatchAccess::default();
    atomic.atomic((M1, 16), (T, 16), uniform(Add));
    assert_eq!(plan(&atomic, &args), in_place);
    // A reader of the bytes and a writer of other bytes leave it hoisted.
    let mut reader = DispatchAccess::default();
    reader.read((M1, 16), (T, 16));
    assert_eq!(plan(&reader, &args), hoisted);
    let mut elsewhere = DispatchAccess::default();
    elsewhere.write((M1 + 16, 16), (T + 16, 16));
    assert_eq!(plan(&elsewhere, &args), hoisted);
    // Every earlier dispatch of the interval counts until it ends.
    let mut guard = HoistGuard::default();
    guard.add(&producer);
    guard.add(&elsewhere);
    assert!(guard.refuses(&args));
    guard.clear();
    guard.add(&elsewhere);
    assert!(!guard.refuses(&args));
}

/// Unknown dispatches with whatever `collect` might have listed before
/// it stopped probing: nothing, buffer bytes, textures, an atomic.
fn unknown_variants() -> Vec<DispatchAccess> {
    let bare = DispatchAccess { unknown: true, ..DispatchAccess::default() };
    let mut bytes = dispatch(&[(100, 8, true), (300, 8, false)]);
    bytes.mark(Unknown::NoViewFacts);
    let mut texture = textures(true, true);
    texture.mark(Unknown::ConstWindow);
    let mut atomic = atomic(100, 8, &uniform(Add));
    atomic.mark(Unknown::HeapUnresolved);
    vec![bare, bytes, texture, atomic]
}

#[test]
fn unknown_dispatch_decisions_do_not_depend_on_its_listed_accesses() {
    // `collect` stops probing a dispatch at its first unknown reason
    // (no heaps lock for the rest): exact only if what an unknown
    // dispatch lists changes no wave decision before or after it.
    let neighbours = [
        DispatchAccess::default(),
        dispatch(&[(100, 4, false)]),
        dispatch(&[(100, 4, true)]),
        dispatch(&[(900, 4, true)]),
        textures(true, false),
        textures(false, true),
        atomic(100, 8, &uniform(Add)),
    ];
    let reference = DispatchAccess { unknown: true, ..DispatchAccess::default() };
    for unknown in unknown_variants() {
        for before in &neighbours {
            for after in &neighbours {
                for tail in &neighbours {
                    let run = |middle: &DispatchAccess| sequence(&[
                        ("a", before.clone()), ("b", middle.clone()), ("c", after.clone()), ("d", tail.clone()),
                    ]);
                    assert_eq!(run(&unknown), run(&reference));
                }
            }
        }
        // An unknown first dispatch of a wave too.
        for after in &neighbours {
            assert_eq!(
                sequence(&[("a", unknown.clone()), ("b", after.clone())]),
                sequence(&[("a", reference.clone()), ("b", after.clone())]),
            );
        }
    }
}

#[test]
fn an_unknown_earlier_dispatch_closes_hoisting_until_the_interval_ends() {
    // `mark_interval_early` stops collecting earlier dispatches once one
    // is unknown: exact only if nothing added later can reopen hoisting.
    let mut args = DispatchAccess::default();
    args.read((0x2000, 16), (0x2000, 16));
    let later = [DispatchAccess::default(), dispatch(&[(0x9000, 16, false)]), dispatch(&[(0x2000, 16, true)])];
    for unknown in unknown_variants() {
        let mut guard = HoistGuard::default();
        assert!(!guard.earlier_unknown());
        guard.add(&dispatch(&[(0x9000, 16, true)]));
        assert!(!guard.earlier_unknown());
        guard.add(&unknown);
        assert!(guard.earlier_unknown());
        assert!(guard.refuses(&args));
        for next in &later {
            guard.add(next);
            assert!(guard.earlier_unknown());
            assert!(guard.refuses(&args));
        }
        guard.clear();
        assert!(!guard.earlier_unknown());
        assert!(!guard.refuses(&args));
    }
}

#[test]
fn a_store_through_a_shader_view_slot_is_a_write() {
    use crate::backend::metal_ccs_summary::tests::{LOAD_DWORD, NO_OFFSET, STORE_DWORD, mubuf, summary};
    // `buffer_store_dword` through the binding at table byte 0, whose
    // slot holds an SRV (`View::Shader`) of a buffer. Metal builds the
    // same raw entry for an SRV and a UAV; the collector takes the
    // view's class and title range from it, never its kind.
    let s = summary(&[mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET)], &[0], 0);
    assert!(!s.raw_write);
    let slots = SlotAccess { heap: 1, slots: vec![(5, s.bindings[0].1.clone())], unlisted: s.unlisted(), raw_write: s.raw_write, index: Default::default() };
    assert_eq!(slots.of(5, Some(1)), BindingAccess::Write);
    let srv = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(100, 16), counter: None, texture: None, is_uav: false };
    let mut store = DispatchAccess::default();
    store.slot(5000, 16, Some(&srv), &slots.of(5, Some(1)));
    assert!(!store.unknown());
    let mut reader = DispatchAccess::default();
    reader.slot(5000, 16, Some(&srv), &BindingAccess::Read);
    assert_eq!(sequence(&[("r", reader.clone()), ("s", store.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("s", store), ("r", reader.clone())]), [First, Barrier]);
    // A program that only loads through the slot reads it, as two
    // readers that share a wave.
    let l = summary(&[mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], &[0], 0);
    let loads = SlotAccess { heap: 1, slots: vec![(5, l.bindings[0].1.clone())], unlisted: l.unlisted(), raw_write: l.raw_write, index: Default::default() };
    let mut load = DispatchAccess::default();
    load.slot(5000, 16, Some(&srv), &loads.of(5, Some(1)));
    assert_eq!(sequence(&[("r", reader), ("l", load)]), [First, Concurrent]);
    // A slot with no live view, or a typed entry under an atomic map.
    let mut gone = DispatchAccess::default();
    gone.slot(5000, 16, None, &BindingAccess::Read);
    assert!(gone.unknown());
    let mut typed = DispatchAccess::default();
    typed.slot(5000, TYPED_BUFFER | 16, Some(&srv), &BindingAccess::Atomic(uniform(Add)));
    assert_eq!(sequence(&[("t", typed.clone()), ("t", typed)]), [First, Barrier]);
}

#[test]
fn backend_root_views_only_title_memory_by_address_is_unknown() {
    use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_SAMPLER_HEAP, SLOT_STRIDES, SLOT_VIEW_ADDRESSES};
    // Host tables read-only to shaders, and the faults list only stored.
    for memory in [false, true] {
        for slot in [SLOT_STRIDES, SLOT_SAMPLER_HEAP, SLOT_VIEW_ADDRESSES] {
            assert_eq!(backend_root(false, slot, memory), None, "{slot}");
        }
        // Title memory by address reaches any title bytes.
        assert_eq!(backend_root(false, SLOT_MEMORY, memory), Some(Unknown::RootMemory));
        // The same slots in the other role, and anything else, stay unknown.
        assert_eq!(backend_root(false, SLOT_FAULTS, memory), Some(Unknown::RootOther));
        for slot in [SLOT_STRIDES, SLOT_MEMORY, SLOT_VIEW_ADDRESSES, SLOT_SAMPLER_HEAP, 7] {
            assert_eq!(backend_root(true, slot, memory), Some(Unknown::RootOther), "{slot}");
        }
        assert_eq!(backend_root(false, 7, memory), Some(Unknown::RootOther));
    }
    // The faults list beside its SLOT_MEMORY adds nothing: the pair is
    // unknown by SLOT_MEMORY alone. Without it, a root UAV not known.
    assert_eq!(backend_root(true, SLOT_FAULTS, true), None);
    assert_eq!(backend_root(true, SLOT_FAULTS, false), Some(Unknown::RootOther));
    let pair = [(false, SLOT_MEMORY), (true, SLOT_FAULTS)];
    let marks = |roots: &[(bool, u8)]| {
        let memory = roots.contains(&(false, SLOT_MEMORY));
        let mut access = DispatchAccess::default();
        for &(uav, slot) in roots {
            if let Some(why) = backend_root(uav, slot, memory) { access.mark(why) }
        }
        access
    };
    let paired = marks(&pair);
    assert!(paired.unknown() && paired.marked(Unknown::RootMemory) && !paired.marked(Unknown::RootOther));
    let alone = marks(&pair[1..]);
    assert!(alone.unknown() && alone.marked(Unknown::RootOther));
    // The constant windows' shadow counters: our buffer, atomics only.
    use victory_shader::emit::SLOT_CONST_WINDOW_FAULTS;
    for memory in [false, true] {
        assert_eq!(backend_root(true, SLOT_CONST_WINDOW_FAULTS, memory), None);
        assert_eq!(backend_root(false, SLOT_CONST_WINDOW_FAULTS, memory), Some(Unknown::RootOther));
    }
}

const VIEW_HEAP: usize = 0x7000_1000;
/// The Metal name of title bytes at `va` in these tests.
const GPU: u64 = 0x10_0000_0000;

fn window(at: u32, bit: u8, slot: Option<u32>) -> crate::backend::metal_const_window::WindowBinding {
    crate::backend::metal_const_window::WindowBinding { at, bit, bytes: 256, slot: slot.map(|index| (VIEW_HEAP, index)) }
}

fn windows(windows: &[crate::backend::metal_const_window::WindowBinding]) -> StageWindows {
    StageWindows { word_at: Some(0), windows: windows.to_vec(), rows_at: Vec::new() }
}

/// The constant windows' zero buffer in these tests.
const ZERO: u64 = 0x9_0000_0000;

/// What a submission binds to `stage`'s windows when its slots hold the
/// buffer views of `heap` (slot → title address and bytes).
fn bound(stage: &StageWindows, heap: &[(u32, u64, u64)]) -> Entries {
    Entries::of([stage], ZERO, |h, index| {
        assert_eq!(h, VIEW_HEAP);
        heap.iter().find(|(slot, ..)| *slot == index).map(|&(_, va, bytes)| (GPU + va, bytes))
    })
}

/// `collect`'s steps for a dispatch whose only roots are constant
/// windows at top-level offsets `roots`, as recording leaves it
/// (`stage`, the exact list `slots`, the summary's slot uses `uses`),
/// over the view heap `heap` (slot → title address and bytes of a buffer
/// view), which the submission also bound the windows from.
fn collect_windows(stage: &StageWindows, roots: &[u32], slots: &[u32], uses: &SlotAccess, heap: &[(u32, u64, u64)]) -> DispatchAccess {
    collect_bound(stage, roots, slots, uses, heap, &bound(stage, heap), true, false)
}

/// [`collect_windows`] with the windows bound from `windows` (what the
/// slots held at staging), the probe reading `heap` (what they hold
/// now), and the converter's bounds checks and shadow mode on or off.
fn collect_bound(
    stage: &StageWindows, roots: &[u32], slots: &[u32], uses: &SlotAccess, heap: &[(u32, u64, u64)], windows: &Entries,
    bounds_checked: bool, shadow: bool,
) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for &at in roots {
        if let Some(why) = window_root(stage, at, Some(uses.heap), Some(slots)) {
            access.mark(why);
        }
    }
    for &index in slots {
        let &(_, va, bytes) = heap.iter().find(|(slot, ..)| *slot == index).expect("a live view at every listed slot");
        let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(va, bytes), counter: None, texture: None, is_uav: false };
        let reached = slots.iter().filter(|&&slot| slot == index).count();
        let used = slot_use(Some(uses), index, reached, windows_at(stage, Some(uses.heap), index), false);
        if let Some(why) = window_entry(stage, Some(uses.heap), index, (GPU + va, bytes), windows, bounds_checked, shadow) {
            access.mark(why);
        }
        access.slot(GPU + va, bytes, Some(&facts), &used);
    }
    access
}

/// A program that reads its constant buffer at `cb` and stores through
/// the view at `out` (a store makes every unlisted use a write).
fn reads_and_stores(cb: u32, out: u32) -> SlotAccess {
    SlotAccess {
        heap: VIEW_HEAP,
        slots: vec![(cb, BindingAccess::Read), (out, BindingAccess::Write)],
        unlisted: BindingAccess::Write,
        raw_write: false,
        index: Default::default(),
    }
}

#[test]
fn a_constant_window_root_is_listed_by_its_heap_slot_never_unbound() {
    const CB: u32 = 17;
    let stage = windows(&[window(8, 0, Some(CB)), window(16, 1, None)]);
    // Recording: the window's slot (`metal_const_window`), then the
    // translation's own heap accesses (`metal_heap_slots`).
    let slots = [CB, CB, 40];
    assert_eq!(window_root(&stage, 8, Some(VIEW_HEAP), Some(&slots[..])), None);
    // No slot (past the heap, no view heap): only our zero buffer.
    assert_eq!(window_root(&stage, 16, Some(VIEW_HEAP), Some(&slots[..])), None);
    assert_eq!(window_root(&stage, 16, Some(VIEW_HEAP), None), None);
    // Nothing lists the window's bytes: unknown, by its own reason.
    assert_eq!(window_root(&stage, 24, Some(VIEW_HEAP), Some(&slots[..])), Some(Unknown::ConstWindow));
    assert_eq!(window_root(&stage, 8, Some(VIEW_HEAP), Some(&[40][..])), Some(Unknown::ConstWindow));
    assert_eq!(window_root(&stage, 8, Some(VIEW_HEAP), None), Some(Unknown::ConstWindow));
    assert_eq!(window_root(&stage, 8, Some(VIEW_HEAP + 1), Some(&slots[..])), Some(Unknown::ConstWindow));
    let heap = [(CB, 0x4000, 256), (40, 0x8000, 64)];
    let access = collect_windows(&stage, &[8, 16], &slots, &reads_and_stores(CB, 40), &heap);
    assert!(!access.unknown() && !access.marked(Unknown::RootUnbound) && !access.marked(Unknown::ConstWindow));
    assert!(access.accesses.contains(&Access {
        gpu: GpuRange::new(GPU + 0x4000, 256).unwrap(),
        title: GpuRange::new(0x4000, 256).unwrap(),
        kind: Kind::Read,
        origin: Origin::Slot,
        indirect: false,
        backing: None,
        store_only: false,
    }));
}

#[test]
fn a_write_then_a_constant_window_read_of_the_same_bytes_fences() {
    // Dispatch A stores through slot 9 into the very buffer dispatch B's
    // window (slot 17) reads, with its root CBV or with the heap path
    // alike: both read the view the probe of slot 17 lists.
    let heap = [(9, 0x4000, 256), (17, 0x4000, 256), (40, 0x8000, 64), (41, 0x9000, 64)];
    let writer = collect_windows(&windows(&[]), &[], &[9], &reads_and_stores(5, 9), &heap);
    let stage = windows(&[window(8, 0, Some(17))]);
    let reader = collect_windows(&stage, &[8], &[17, 17, 40], &reads_and_stores(17, 40), &heap);
    assert!(!writer.unknown() && !reader.unknown());
    assert_eq!(sequence(&[("w", writer.clone()), ("r", reader.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("r", reader), ("w", writer.clone())]), [First, Barrier]);
    // Only the window's slot names the bytes (a slot the translation's
    // own list does not hold): still read.
    let only = collect_windows(&stage, &[8], &[17], &reads_and_stores(17, 41), &heap);
    assert_eq!(sequence(&[("w", writer), ("r", only)]), [First, Barrier]);
}

#[test]
fn constant_window_reads_share_a_wave() {
    // Both programs store (their own output) and read one shared
    // constant buffer (slot 17) through a window, plus one of their own.
    let heap = [(17, 0x4000, 256), (18, 0x5000, 256), (19, 0x6000, 256), (40, 0x8000, 64), (41, 0x9000, 64)];
    let a = windows(&[window(8, 0, Some(17)), window(16, 1, Some(18))]);
    let b = windows(&[window(8, 0, Some(17)), window(16, 1, Some(19)), window(24, 2, None)]);
    let uses = |own: u32, out: u32| SlotAccess {
        slots: vec![(17, BindingAccess::Read), (own, BindingAccess::Read), (out, BindingAccess::Write)],
        ..reads_and_stores(17, out)
    };
    let first = collect_windows(&a, &[8, 16], &[17, 18, 17, 18, 40], &uses(18, 40), &heap);
    let second = collect_windows(&b, &[8, 16, 24], &[17, 19, 17, 19, 41], &uses(19, 41), &heap);
    assert!(!first.unknown() && !second.unknown());
    assert_eq!(sequence(&[("a", first), ("b", second)]), [First, Concurrent]);
    // The window's own entry in the exact list is not one more unlisted
    // use, which a storing program would take as a write of the buffer.
    assert_eq!(uses(18, 40).of(17, Some(2)), BindingAccess::Write);
    assert_eq!(slot_use(Some(&uses(18, 40)), 17, 2, 1, false), BindingAccess::Read);
    // A window's read never commutes as an atomic; no summary: a write.
    let atomics = SlotAccess { slots: vec![(17, BindingAccess::Atomic(uniform(Add)))], ..reads_and_stores(17, 40) };
    assert_eq!(slot_use(Some(&atomics), 17, 2, 1, false), BindingAccess::Write);
    assert_eq!(slot_use(Some(&atomics), 17, 1, 0, false), BindingAccess::Atomic(uniform(Add)));
    assert_eq!(slot_use(None, 17, 2, 1, false), BindingAccess::Write);
}

/// Astra P1: the root CBV is fixed at staging from the entry the slot
/// held then (buffer A); refresh ahead for a later packet may rewrite
/// the slot (buffer B) before `collect` probes it. The probe lists B
/// while the CBV reads A: unknown, never B recorded in A's place.
#[test]
fn a_window_slot_rewritten_after_binding_is_unknown() {
    const CB: u32 = 17;
    let stage = windows(&[window(8, 0, Some(CB))]);
    let (a, b) = ((CB, 0x4000, 256), (CB, 0x8000, 256));
    let staged = bound(&stage, &[a]);
    assert_eq!(staged.bound(&stage.windows[0]).0, Bind::Window { va: GPU + 0x4000 });
    let slots = [CB, CB, 40];
    let uses = reads_and_stores(CB, 40);
    let raced = collect_bound(&stage, &[8], &slots, &uses, &[b, (40, 0xc000, 64)], &staged, true, false);
    assert!(raced.unknown() && raced.marked(Unknown::ConstWindow));
    // A writer to A then the window: fenced, not one wave.
    let writer = collect_windows(&windows(&[]), &[], &[9], &reads_and_stores(5, 9), &[(9, 0x4000, 256)]);
    assert!(!writer.unknown());
    assert_eq!(sequence(&[("w", writer), ("r", raced)]), [First, Barrier]);
    // The slot unchanged since binding: listed as read.
    let same = collect_bound(&stage, &[8], &slots, &uses, &[a, (40, 0xc000, 64)], &staged, true, false);
    assert!(!same.unknown() && !same.marked(Unknown::ConstWindow));
    // Per binding: a window's entry must be the live one, metadata too;
    // the heap path reads the live slot, the zero buffer none of it.
    let live = (GPU + 0x8000, 256);
    let window = Bind::Window { va: GPU + 0x4000 };
    assert_eq!(window_bound(window, Some((GPU + 0x4000, 256)), live, 256, true, false), Some(Unknown::ConstWindow));
    assert_eq!(window_bound(window, Some((GPU + 0x8000, 512)), live, 256, true, false), Some(Unknown::ConstWindow));
    assert_eq!(window_bound(window, None, live, 256, true, false), Some(Unknown::ConstWindow));
    assert_eq!(window_bound(window, Some(live), live, 256, true, false), None);
    use metal_const_window::Zero;
    for bind in [Bind::Heap(Fallback::Typed), Bind::Heap(Fallback::Unresolved), Bind::Zero(Zero::Null), Bind::Zero(Zero::NotBuffer)] {
        assert_eq!(window_bound(bind, Some((GPU + 0x4000, 256)), live, 256, true, false), None, "{bind:?}");
    }
}

/// Astra P2: a view shorter than the window takes the heap path, whose
/// raw loads past the view's end read 0 only with the converter's bounds
/// checks. Without them a load past a 16-byte view reads the next bytes,
/// unlisted, which a writer to them could share a wave with.
#[test]
fn a_short_window_view_needs_the_converters_bounds_checks() {
    const CB: u32 = 17;
    let stage = windows(&[window(8, 0, Some(CB))]);
    let short = (CB, 0x4000, 16);
    let staged = bound(&stage, &[short]);
    assert_eq!(staged.bound(&stage.windows[0]).0, Bind::Heap(Fallback::Short));
    let slots = [CB, CB, 40];
    let uses = reads_and_stores(CB, 40);
    let heap = [short, (40, 0xc000, 64)];
    let checked = collect_bound(&stage, &[8], &slots, &uses, &heap, &staged, true, false);
    assert!(!checked.unknown() && !checked.marked(Unknown::ConstWindow));
    let unchecked = collect_bound(&stage, &[8], &slots, &uses, &heap, &staged, false, false);
    assert!(unchecked.unknown() && unchecked.marked(Unknown::ConstWindow));
    // A writer to the dword past the view: one wave only when checked.
    let next = collect_windows(&windows(&[]), &[], &[9], &reads_and_stores(5, 9), &[(9, 0x4010, 4)]);
    assert_eq!(sequence(&[("r", checked), ("w", next.clone())]), [First, Concurrent]);
    assert_eq!(sequence(&[("r", unchecked), ("w", next.clone())]), [First, Barrier]);
    // Unchecked, the heap path is known only over a live untyped view
    // that covers the window, whatever made the binding take it.
    let long = (GPU + 0x4000, 256);
    assert_eq!(window_bound(Bind::Heap(Fallback::Short), Some((GPU + 0x4000, 16)), long, 256, false, false), Some(Unknown::ConstWindow));
    assert_eq!(window_bound(Bind::Heap(Fallback::Unresolved), None, long, 256, false, false), None);
    assert_eq!(window_bound(Bind::Heap(Fallback::Unresolved), None, (GPU + 0x4000, 16), 256, false, false), Some(Unknown::ConstWindow));
    let typed = (GPU + 0x4000, 256 | TYPED_BUFFER);
    assert_eq!(window_bound(Bind::Heap(Fallback::Typed), None, typed, 256, false, false), Some(Unknown::ConstWindow));
    assert_eq!(window_bound(Bind::Heap(Fallback::Typed), None, typed, 256, true, false), None);
    // A window bound to its buffer reads inside it either way.
    assert_eq!(window_bound(Bind::Window { va: long.0 }, Some(long), long, 256, false, false), None);
    // Shadow mode: staging binds Zero on a NULL slot, then refresh-ahead
    // installs a 16-byte buffer before the probe. Without bounds checks
    // the shadow shader's heap load can read past byte 16 -> must fence.
    let zero_staged = bound(&stage, &[]);
    assert!(matches!(zero_staged.bound(&stage.windows[0]).0, Bind::Zero(_)));
    let shadow_unchecked = collect_bound(&stage, &[8], &slots, &uses, &heap, &zero_staged, false, true);
    assert!(shadow_unchecked.unknown() && shadow_unchecked.marked(Unknown::ConstWindow));
    assert_eq!(sequence(&[("r", shadow_unchecked), ("w", next.clone())]), [First, Barrier]);
    // With bounds checks enabled (or non-shadow mode), the same sequence is safe.
    let shadow_checked = collect_bound(&stage, &[8], &slots, &uses, &heap, &zero_staged, true, true);
    assert!(!shadow_checked.unknown() && !shadow_checked.marked(Unknown::ConstWindow));
    assert_eq!(sequence(&[("r", shadow_checked), ("w", next)]), [First, Concurrent]);
    assert_eq!(window_bound(Bind::Zero(metal_const_window::Zero::Null), None, (GPU + 0x4000, 16), 256, false, false), None);
    assert_eq!(window_bound(Bind::Zero(metal_const_window::Zero::Null), None, long, 256, false, true), None);
}

#[test]
fn a_null_entry_without_heap_view_stays_fenced_and_refines_reason_only() {
    let facts = |title| ViewFacts { class: ViewClass::Buffer, title, counter: None, texture: None, is_uav: false };
    // Two-command submission scenario (Astra P2-2): dispatch A named a
    // null view at physical slot 7, while a later command in the same
    // submission installed a refused buffer view (encoded as NULL with no
    // heap key). Even though A's own deferred slot says TitleRange::Null,
    // A MUST stay fenced (unknown = true, NoViewFacts).
    let mut dispatch_a = DispatchAccess::default();
    dispatch_a.mark(null_entry_reason(0, 0, Some(&facts(TitleRange::Null))));
    assert!(dispatch_a.unknown() && dispatch_a.marked(Unknown::NoViewFacts));
    // When the command's own deferred slot names a refused buffer range,
    // it stays fenced and refines the diagnostic reason to NullEntry.
    let mut dispatch_b = DispatchAccess::default();
    dispatch_b.mark(null_entry_reason(0, 0, Some(&facts(TitleRange::Range(100, 64)))));
    assert!(dispatch_b.unknown() && dispatch_b.marked(Unknown::NullEntry) && !dispatch_b.marked(Unknown::NoViewFacts));
    // Non-null entry or missing deferred facts stays NoViewFacts.
    assert_eq!(null_entry_reason(0, 0, None), Unknown::NoViewFacts);
    assert_eq!(null_entry_reason(5000, 64, Some(&facts(TitleRange::Range(100, 64)))), Unknown::NoViewFacts);
    assert_eq!(null_entry_reason(0, TYPED_BUFFER, Some(&facts(TitleRange::Range(100, 64)))), Unknown::NullEntry);
    // When two handles name the same physical slot in unresolved_deferred,
    // the last one wins (matching submission boundary install order).
    let both = [
        DeferredSlot { heap: 9, index: 7, handle: 64, twin: None },
        DeferredSlot { heap: 9, index: 7, handle: 99, twin: None },
    ];
    let chosen: Vec<u64> = unresolved_deferred(&both, Some(9), &[]).map(|s| s.handle).collect();
    assert_eq!(chosen, vec![99]);
}

#[test]
fn a_slot_entry_must_be_made_from_its_view() {
    // Raw, typed (bytes, not elements) and constant entries are sized
    // with the view's own bytes: listed.
    let facts = |title| ViewFacts { class: ViewClass::Buffer, title, counter: None, texture: None, is_uav: false };
    for metadata in [64, TYPED_BUFFER | 64] {
        let mut ok = DispatchAccess::default();
        ok.slot(5000, metadata, Some(&facts(TitleRange::Range(100, 64))), &BindingAccess::Read);
        assert!(!ok.unknown(), "{metadata:#x}");
    }
    // A size other than the view's: never trusted, by either name.
    for len in [63, 65, 256] {
        let mut other = DispatchAccess::default();
        other.slot(5000, 64, Some(&facts(TitleRange::Range(100, len))), &BindingAccess::Read);
        assert!(other.unknown() && other.marked(Unknown::TitleMismatch), "{len}");
    }
    // A NULL entry over a view of bytes (a refused typed view), a null
    // view over an entry of bytes, and an unknown range.
    let mut null = DispatchAccess::default();
    null.slot(0, 0, Some(&facts(TitleRange::Range(100, 64))), &BindingAccess::Write);
    assert!(null.unknown() && null.marked(Unknown::NullEntry));
    let mut stale = DispatchAccess::default();
    stale.slot(5000, 64, Some(&facts(TitleRange::Null)), &BindingAccess::Read);
    assert!(stale.unknown() && stale.marked(Unknown::TitleMismatch));
    let mut unknown = DispatchAccess::default();
    unknown.slot(5000, 64, Some(&facts(TitleRange::Unknown)), &BindingAccess::Read);
    assert!(unknown.unknown() && unknown.marked(Unknown::TitleUnknown));
    // A null view over a null entry touches nothing.
    let mut nothing = DispatchAccess::default();
    nothing.slot(0, 0, Some(&facts(TitleRange::Null)), &BindingAccess::Write);
    assert!(!nothing.unknown() && nothing.accesses.is_empty());
    // A counter at no known address.
    let mut counter = DispatchAccess::default();
    counter.slot(5000, 64, Some(&ViewFacts { counter: Some(None), ..facts(TitleRange::Range(100, 64)) }), &BindingAccess::Read);
    assert!(counter.unknown() && counter.marked(Unknown::CounterUnknown));
}

#[test]
fn unknown_reasons_join_clear_and_print_non_zero_only() {
    let mut a = DispatchAccess::default();
    a.mark(Unknown::RootMemory);
    let mut b = DispatchAccess::default();
    b.read((0, 4), (0, 4));
    assert!(b.marked(Unknown::BadRange));
    let joined = with(a, &b);
    assert!(joined.unknown() && joined.marked(Unknown::RootMemory) && joined.marked(Unknown::BadRange));
    let mut wave = HazardWave::default();
    wave.record(&joined);
    wave.clear();
    assert_eq!(wave.accesses.why, 0);
    assert_eq!(Unknown::ALL.len(), Unknown::COUNT);
    for (i, why) in Unknown::ALL.iter().enumerate() {
        assert_eq!(*why as usize, i);
    }
    let mut counts = [0; Unknown::COUNT];
    counts[Unknown::NoSummary as usize] = 3;
    counts[Unknown::RootMemory as usize] = 5;
    assert_eq!(unknown_line(10, 6, &counts),
        "ccs_hazard_planned=10 ccs_hazard_unknown=6 ccs_hazard_unknown_why=no_summary:3,root_memory:5");
}

/// `VICTORY_METAL_RT_RESOLVE_EXACT`: a known dispatch lists the buffer
/// bytes it may store to, plain or atomic, under both names; reads and
/// textures add nothing, and any unknown access lists nothing at all.
#[test]
fn buffer_writes_list_stores_and_atomics_while_every_access_is_known() {
    let range = |start, bytes| GpuRange::new(start, bytes).unwrap();
    let any = |_, _| true;
    let mut access = dispatch(&[(0x1000, 16, false), (0x2000, 32, true)]);
    access.atomic((0x3000, 4), (0x3000, 4), uniform(Add));
    assert_eq!(access.buffer_writes(any), Ok(vec![
        (range(0x2000, 32), range(0x2000, 32)),
        (range(0x3000, 4), range(0x3000, 4)),
    ]));
    // The same bytes under another Metal name keep both names.
    let mut alias = DispatchAccess::default();
    alias.write((0x5000, 16), (0x9000, 16));
    assert_eq!(alias.buffer_writes(any), Ok(vec![(range(0x5000, 16), range(0x9000, 16))]));
    assert_eq!(dispatch(&[(0x1000, 16, false)]).buffer_writes(any), Ok(Vec::new()));
    assert_eq!(textures(true, true).buffer_writes(any), Ok(Vec::new()));
    // One unknown access (a missed probe, a range of no bytes) hides the rest.
    let mut missed = dispatch(&[(0x2000, 32, true)]);
    missed.mark(Unknown::ProbeMiss);
    assert_eq!(missed.write_fence(), Some(WriteFence::Unknown));
    assert_eq!(missed.buffer_writes(any), Err(WriteFence::Unknown));
    let mut empty = dispatch(&[(0x2000, 32, true)]);
    empty.write((0, 16), (0x2000, 16));
    assert!(empty.marked(Unknown::BadRange));
    assert_eq!(empty.buffer_writes(any), Err(WriteFence::Unknown));
    assert_eq!(with(access, &missed).buffer_writes(any), Err(WriteFence::Unknown));
}

/// Astra P1: a UAV counter is named by its title address alone, which
/// XMem can alias to a later indirect count's bytes at another title
/// address: a dispatch reaching any counter-backed UAV lists no writes,
/// though the hazard planner still knows all its accesses.
#[test]
fn counter_backed_uav_writes_fence_the_batch() {
    let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: Some(Some(0x8000)), texture: None, is_uav: false };
    let mut access = DispatchAccess::default();
    access.slot(0x5000, 64, Some(&facts), &BindingAccess::Write);
    assert!(!access.unknown(), "the planner lists the counter by title address");
    assert_eq!(access.write_fence(), Some(WriteFence::Counter));
    assert_eq!(access.buffer_writes(|_, _| true), Err(WriteFence::Counter));
    // Read through the slot, the counter still takes stores.
    let mut read = DispatchAccess::default();
    read.slot(0x5000, 64, Some(&facts), &BindingAccess::Read);
    assert_eq!(read.buffer_writes(|_, _| true), Err(WriteFence::Counter));
    // Joined into a known dispatch, the fence holds; a wave's clear drops it.
    let plain = dispatch(&[(0x2000, 32, true)]);
    assert_eq!(plain.buffer_writes(|_, _| true).map(|w| w.len()), Ok(1));
    assert_eq!(with(plain, &access).buffer_writes(|_, _| true), Err(WriteFence::Counter));
    let mut wave = HazardWave::default();
    wave.record(&access);
    wave.clear();
    assert_eq!(wave.accesses.write_fence(), None);
    // An unknown access outranks the counter as the reason.
    let mut both = access.clone();
    both.mark(Unknown::ProbeMiss);
    assert_eq!(both.buffer_writes(|_, _| true), Err(WriteFence::Unknown));
}

/// L8-1 W1/W3 (`VICTORY_METAL_INDIRECT_BATCH_RESCUED`): a rescued
/// collect lists nothing while an access is unknown (a raw store) or a
/// UAV it reaches has a counter, and the dispatch ends its batch. The
/// counter's bytes reach the next indirect count through another
/// mapping (XMem), disjoint from the counter's title address.
#[test]
fn rescued_lists_fence_unknown_and_counter_writers() {
    use super::super::metal_submit_plan::{ComputeBatchAccess, compute_indirect_batches};
    let any = |_, _| true;
    let range = |start, bytes| GpuRange::new(start, bytes).unwrap();
    let rescued = |access: DispatchAccess| ResolveWrites { access, bindings: true };
    let args = |at: u64| Some(vec![IndirectMemoryRange { gpu: range(at, 12), title: Some(range(at, 12)) }]);
    let batch = |first: Result<Vec<IndirectMemoryRange>, WriteFence>, next: u64| {
        let exact = first.is_ok();
        let accesses = [
            ComputeBatchAccess { args: args(0x100), writes: first.ok(), exact, ..Default::default() },
            ComputeBatchAccess { args: args(next), writes: Some(Vec::new()), ..Default::default() },
        ];
        compute_indirect_batches(&accesses).0
    };
    let known = rescued(dispatch(&[(0x1000, 16, false), (0x2000, 32, true)]));
    assert_eq!(known.listed(any), Ok(vec![IndirectMemoryRange { gpu: range(0x2000, 32), title: Some(range(0x2000, 32)) }]));
    assert_eq!(batch(known.listed(any), 0x6_0000), [0..2]);
    // W1: a raw store hides where it writes.
    let mut raw = dispatch(&[(0x2000, 32, true)]);
    raw.mark(Unknown::RawWrite);
    let raw = rescued(raw);
    assert_eq!(raw.listed(any), Err(WriteFence::Unknown));
    assert!(batch(raw.listed(any), 0x6_0000).is_empty());
    // W3: append/consume UAV with a counter at title 0x8000.
    let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: Some(Some(0x8000)), texture: None, is_uav: true };
    let mut append = DispatchAccess::default();
    append.slot(0x5000, 64, Some(&facts), &BindingAccess::Write);
    let append = rescued(append);
    assert_eq!(append.listed(any), Err(WriteFence::Counter));
    assert!(batch(append.listed(any), 0x6_0000).is_empty());
}

/// L8-1 W5/F1: only `VICTORY_METAL_CCS_CONST_WINDOW=1` lists the write
/// set collect's binding-slot writes. Its `shadow` takes no slots it
/// alone recorded; `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` alone records
/// slots for its own collect only, so the write set collect (`cw` and
/// `v2` false, no E2, no split, not a ray-resolve program) sees none.
#[test]
fn rescued_lists_need_a_live_rescuer() {
    use const_window::ConstWindowRule as Cw;
    use heap_resolve::HeapResolve as Hr;
    use heap_resolve_v2::HeapResolveV2 as V2;
    for cw in [Cw::Off, Cw::Shadow, Cw::On] {
        assert_eq!(rescuers_live(cw), cw == Cw::On, "{cw:?}");
    }
    let slots: &[u32] = &[3, 7];
    let writes = |cw, heap, v2, named| {
        shared_binding_slots(Some(slots), RuleModes { cw, heap, v2, split: false }, false, false, false, named)
    };
    for named in [false, true] {
        assert_eq!(writes(Cw::Off, Hr::Off, V2::On, named), None, "V2 alone");
        assert_eq!(writes(Cw::Off, Hr::Off, V2::Shadow, named), None, "V2 shadow alone");
        assert_eq!(writes(Cw::Shadow, Hr::Off, V2::On, named), None, "CW shadow + V2");
        assert_eq!(writes(Cw::Shadow, Hr::Off, V2::Off, named), None, "CW shadow");
        assert_eq!(writes(Cw::On, Hr::Off, V2::Off, named), Some(slots), "CW");
        assert_eq!(writes(Cw::On, Hr::On, V2::Off, named), Some(slots), "CW + heap");
    }
    // With V2 recording too, CW's slots stay shared where they are E2's.
    assert_eq!(writes(Cw::On, Hr::Off, V2::On, true), Some(slots));
    assert_eq!(writes(Cw::On, Hr::Off, V2::On, false), None);
    // Where a rule records slots, the write set collect of a named
    // program gets them exactly when the rescuer counts as live (with
    // every rule off, recording makes none).
    for cw in [Cw::Off, Cw::Shadow, Cw::On] {
        for v2 in [V2::Off, V2::Shadow, V2::On].into_iter().filter(|&v2| cw != Cw::Off || v2 != V2::Off) {
            assert_eq!(writes(cw, Hr::Off, v2, true).is_some(), rescuers_live(cw), "{cw:?} {v2:?}");
        }
    }
    assert_eq!(const_window::live_binding_slots(Some(&[3]), Cw::Shadow, false, false), None);
}

/// L8-1 W2: random encoders over title sections mapped once or twice
/// (two Metal and title names, disjoint under both). With rescued
/// lists proven by sole names, no batch ever moves a translation across
/// an earlier member's store to the bytes it reads, by either name.
#[test]
fn rescued_lists_never_hoist_across_a_store_through_another_mapping() {
    use super::super::metal_submit_plan::{ComputeBatchAccess, compute_indirect_batches};
    use proptest::prelude::*;
    use proptest::test_runner::{Config, TestRunner};
    const SECTIONS: u64 = 4;
    let view = |section: u64, alias: bool| {
        let alias = u64::from(alias);
        let gpu = GpuRange::new(0x10_0000 + section * 0x1000 + alias * 0x100_0000, 16).unwrap();
        (gpu, GpuRange::new(0x20_0000 + section * 0x1000 + alias * 0x200_0000, 16).unwrap())
    };
    let section_of = |title: GpuRange| (title.start & 0x1_ffff) / 0x1000;
    let dispatch = (0..SECTIONS, prop::collection::vec((0..SECTIONS, any::<bool>()), 0..3));
    let encoder = (prop::array::uniform4(any::<bool>()), prop::collection::vec(dispatch, 2..7));
    let mut runner = TestRunner::new(Config { cases: 512, failure_persistence: None, ..Config::default() });
    let result = runner.run(&encoder, |(mapped_twice, dispatches)| {
        let unique = |_: GpuRange, title: GpuRange| !mapped_twice[section_of(title) as usize];
        let accesses: Vec<_> = dispatches.iter().map(|(reads, stores)| {
            let mut access = DispatchAccess::default();
            for &(section, alias) in stores {
                let (gpu, title) = view(section, alias && mapped_twice[section as usize]);
                access.write((gpu.start, 16), (title.start, 16));
            }
            let writes = ResolveWrites { access, bindings: true }.listed(unique);
            let (gpu, title) = view(*reads, false);
            ComputeBatchAccess { args: Some(vec![IndirectMemoryRange { gpu, title: Some(title) }]), exact: writes.is_ok(), writes: writes.ok(), ..Default::default() }
        }).collect();
        for group in compute_indirect_batches(&accesses).0 {
            for n in group.start + 1..group.end {
                let read = dispatches[n].0;
                let crossed = dispatches[group.start..n].iter().any(|(_, stores)| stores.iter().any(|&(section, _)| section == read));
                prop_assert!(!crossed, "{group:?} moves {n}'s translation across a store to section {read}");
            }
        }
        Ok(())
    });
    if let Err(error) = result {
        panic!("{error}");
    }
}

/// Astra P1: a write whose Metal address is not proven the sole GPU name
/// of its bytes (a scatter / multi-section guest snapshot, or any
/// backing the caller cannot identify) fences the batch, even when its
/// Metal and title spans are disjoint from every argument read.
#[test]
fn writes_of_unproven_backing_fence_the_batch() {
    let mut access = dispatch(&[(0x1000, 16, false), (0x2000, 32, true)]);
    // A scatter snapshot wraps the same title bytes at another Metal address.
    access.write((0x7_0000, 64), (0x40_0000, 64));
    let stable = |gpu: GpuRange, title: GpuRange| gpu.start == title.start;
    assert_eq!(access.buffer_writes(stable), Err(WriteFence::Backing));
    // The proof is asked of writes only, each under both names.
    let mut asked = Vec::new();
    let _ = access.buffer_writes(|gpu, title| { asked.push((gpu.start, title.start)); true });
    assert_eq!(asked, [(0x2000, 0x2000), (0x7_0000, 0x40_0000)]);
    // Reads of unproven backing do not fence: they are not the write set.
    let mut reads = dispatch(&[(0x2000, 32, true)]);
    reads.read((0x7_0000, 64), (0x40_0000, 64));
    assert_eq!(reads.buffer_writes(stable).map(|w| w.len()), Ok(1));
    // No proof at all (an ambiguous backing identity): nothing listed.
    assert_eq!(dispatch(&[(0x2000, 32, true)]).buffer_writes(|_, _| false), Err(WriteFence::Backing));
    // A dispatch that writes nothing needs no proof.
    assert_eq!(dispatch(&[(0x1000, 16, false)]).buffer_writes(|_, _| false), Ok(Vec::new()));
}

/// Two title views of one writable section (`TitleRange::Alias`): view A
/// at title 0x40_0000, view B at title 0x90_0000, both onto the section
/// bytes at alias 0xF000_0000. A writer through A and a reader through B
/// are disjoint under both their Metal and their title names.
fn two_views(title: GpuRange) -> Backing {
    let section = |offset: u64| Backing::Section(GpuRange::new(0xF000_0000 + offset, title.end - title.start).unwrap());
    match title.start {
        0x40_0000..0x41_0000 => section(title.start - 0x40_0000),
        0x90_0000..0x91_0000 => section(title.start - 0x90_0000),
        0x1000..0x10_0000 => Backing::Private,
        _ => Backing::Unproven,
    }
}

#[test]
fn two_views_of_one_section_conflict_in_the_wave_and_the_hoist_guard() {
    let mut writer = DispatchAccess::default();
    writer.write((0x7_0000, 64), (0x40_0000, 64));
    let mut reader = DispatchAccess::default();
    reader.read((0xA_0000, 64), (0x90_0000, 64));
    // The indirect arguments of a later dispatch, read through view B.
    let mut args = DispatchAccess::default();
    args.push_from(Origin::Indirect, (0xA_0010, 12), (0x90_0010, 12), Kind::Read);
    // Unproven: no name in common, so both would let the pair through.
    let pair = |writer: &DispatchAccess, next: &DispatchAccess| {
        let mut wave = HazardWave::default();
        assert_eq!(wave.record(writer), First);
        wave.record(next)
    };
    assert_eq!(pair(&writer, &reader), Concurrent);
    let mut guard = HoistGuard::default();
    guard.add(&writer);
    assert!(!guard.refuses(&args));
    // With the backing proved, the section bytes meet.
    for access in [&mut writer, &mut reader, &mut args] {
        access.prove_backing(two_views);
        assert!(!access.unknown());
    }
    assert_eq!(pair(&writer, &reader), Barrier);
    assert_eq!(pair(&reader, &writer), Barrier);
    assert!(writer.conflict(&reader).is_some_and(|c| matches!(c, Conflict::Buffer { pair: Pair::WriteRead, .. })));
    let mut guard = HoistGuard::default();
    guard.add(&writer);
    assert!(guard.overlaps(&args) && guard.refuses(&args));
    // Other bytes of the same section, or private memory, stay apart.
    let mut elsewhere = DispatchAccess::default();
    elsewhere.read((0xA_0100, 64), (0x90_0100, 64));
    elsewhere.write((0x2000, 64), (0x2000, 64));
    elsewhere.prove_backing(two_views);
    assert!(!elsewhere.unknown());
    assert_eq!(pair(&writer, &elsewhere), Concurrent);
    let mut later_args = DispatchAccess::default();
    later_args.push_from(Origin::Indirect, (0xA_0100, 12), (0x90_0100, 12), Kind::Read);
    later_args.prove_backing(two_views);
    assert!(!guard.refuses(&later_args));
    // Atomics through the two views meet on one byte but not one
    // address: they do not commute.
    let map = uniform(Add);
    let mut a = DispatchAccess::default();
    a.atomic((0x7_0000, 4), (0x40_0000, 4), map);
    let mut b = DispatchAccess::default();
    b.atomic((0x7_0000 + 0x90_0000 - 0x40_0000, 4), (0x90_0000, 4), map);
    assert_eq!(pair(&a, &b), Concurrent, "disjoint names, same Metal-title alias");
    a.prove_backing(two_views);
    b.prove_backing(two_views);
    assert_eq!(pair(&a, &b), Barrier);
}

/// Bytes no backing proves (a guest snapshot, an opportunistic `Direct`
/// range) and a UAV counter there leave the dispatch unknown: the wave
/// fences it on both sides and the hoist guard hoists nothing past it,
/// nor arguments it reads.
#[test]
fn unproven_backing_is_unknown_to_the_wave_and_the_hoist_guard() {
    let mut snapshot = DispatchAccess::default();
    snapshot.write((0x7_0000, 64), (0x60_0000, 64));
    snapshot.prove_backing(two_views);
    assert!(snapshot.unknown() && snapshot.marked(Unknown::Backing) && !snapshot.marked(Unknown::Counter));
    let mut counter = dispatch(&[(0x2000, 64, true)]);
    counter.counter = true;
    counter.push_from(Origin::Counter, (0x70_0000, 4), (0x70_0000, 4), Kind::Write);
    counter.prove_backing(two_views);
    assert!(counter.unknown() && counter.marked(Unknown::Counter) && !counter.marked(Unknown::Backing));
    let mut tally = EncoderHazards::default();
    tally.note(&counter, Barrier);
    tally.note(&dispatch(&[(0x3000, 4, false)]), Concurrent);
    assert_eq!((tally.unknown, tally.backing_unknown), (1, 1));
    let other = dispatch(&[(0x9000, 64, false)]);
    for unknown in [&snapshot, &counter] {
        let mut wave = HazardWave::default();
        assert_eq!(wave.record(&other), First);
        assert_eq!(wave.record(unknown), Barrier);
        assert_eq!(wave.record(&other), Barrier);
        let mut guard = HoistGuard::default();
        guard.add(unknown);
        assert!(guard.earlier_unknown() && guard.refuses(&other));
    }
    // Unproven argument bytes: their translation stays in place.
    let mut args = DispatchAccess::default();
    args.push_from(Origin::Indirect, (0xB_0000, 12), (0x60_0000, 12), Kind::Read);
    args.prove_backing(two_views);
    assert!(HoistGuard::default().refuses(&args));
    // Already unknown: the reason stays the first one.
    let mut raw = DispatchAccess::default();
    raw.mark(Unknown::RawWrite);
    raw.write((0x7_0000, 64), (0x60_0000, 64));
    raw.prove_backing(|_| panic!("not asked"));
    assert!(!raw.marked(Unknown::Backing));
}

/// Z3 `hoist-writes-only` (`d-veha12-wave12/formal/hoist-writes-only`,
/// `out/summary.txt`): the argument and count reads of a translation.
fn hoist_args(args: (u64, u64, u64), count: Option<(u64, u64)>) -> DispatchAccess {
    let (gpu, title, bytes) = args;
    let mut access = DispatchAccess::default();
    access.read((gpu, bytes), (title, bytes));
    if let Some((gpu, title)) = count {
        access.read((gpu, 4), (title, 4));
    }
    access
}

fn resolve(access: DispatchAccess) -> ResolveWrites {
    ResolveWrites { access, bindings: true }
}

/// `ReachHoistAcrossUnknownRead`: a dispatch whose heap reads do not
/// resolve and which stores nothing hoists under the switch; the base
/// guard (`add` of `collect`) refuses it.
#[test]
fn z3_hoist_writes_only_reach_across_unknown_read() {
    let args = hoist_args((0x4000, 0x1000, 12), Some((0x4100, 0x1100)));
    let mut all = dispatch(&[(0x9000, 64, false)]);
    all.mark(Unknown::HeapUnresolved);
    let mut base = HoistGuard::default();
    base.add(&all);
    assert!(base.refuses(&args));
    // `collect_writes` lists the binding slots' stores: none.
    let mut guard = HoistGuard::default();
    assert!(guard.add_writes(Some(&resolve(dispatch(&[(0x9000, 64, false)]))), |_, _| false));
    assert!(!guard.refuses(&args));
}

/// `MutIgnoreUnknownWrite`: an unlisted store (k=1 model) poisons the
/// interval even beside a proven write disjoint from the arguments.
#[test]
fn z3_hoist_writes_only_unknown_write_refuses() {
    let args = hoist_args((1_073_741_428, 268_435_015, 2927), Some((654_049_338, 2_768_241_917)));
    let mut writes = DispatchAccess::default();
    writes.write((3_513_908_742, 272), (2_147_483_520, 272));
    let mut guard = HoistGuard::default();
    assert!(guard.add_writes(Some(&resolve(writes.clone())), |_, _| true));
    assert!(!guard.refuses(&args));
    writes.mark(Unknown::RawWrite);
    let mut guard = HoistGuard::default();
    assert!(!guard.add_writes(Some(&resolve(writes)), |_, _| true));
    assert!(guard.refuses(&args));
    // An ambient replacement after it: stores not its own.
    let mut guard = HoistGuard::default();
    assert!(!guard.add_writes(None, |_, _| true));
    assert!(guard.refuses(&args));
}

/// `MutIgnoreAliasBacking`: writes disjoint from the arguments under
/// both names but not proven the sole GPU name of their bytes (the
/// model's alias meets the argument bytes physically) refuse.
#[test]
fn z3_hoist_writes_only_unproven_backing_refuses() {
    let args = hoist_args((3071, 2_093_056, 4096), Some((2044, 2044)));
    let mut writes = DispatchAccess::default();
    writes.write((4_097_836_111, 4096), (4_294_962_687, 4096));
    writes.write((4_294_962_174, 1023), (4_294_962_176, 1023));
    let mut guard = HoistGuard::default();
    assert!(!guard.add_writes(Some(&resolve(writes.clone())), |_, _| false));
    assert!(guard.refuses(&args));
    // The mutation: names compared alone would hoist.
    let mut names_only = HoistGuard::default();
    assert!(names_only.add_writes(Some(&resolve(writes)), |_, _| true));
    assert!(!names_only.refuses(&args));
    // A UAV counter fences the list too.
    let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: Some(Some(0x8000)), texture: None, is_uav: false };
    let mut counted = DispatchAccess::default();
    counted.slot(0x5000, 64, Some(&facts), &BindingAccess::Write);
    let mut guard = HoistGuard::default();
    assert!(!guard.add_writes(Some(&resolve(counted)), |_, _| true));
    assert!(guard.refuses(&args));
}

/// `MutSkipCountBuffer`: a proven write over the count bytes alone
/// keeps the translation in place.
#[test]
fn z3_hoist_writes_only_count_write_refuses() {
    let count = (25_297_764, 536_869_988);
    let mut writes = DispatchAccess::default();
    writes.write((3_304_353_552, 1598), (8_934_720, 1598));
    writes.write((25_296_526, 2728), (536_868_750, 2728));
    let mut guard = HoistGuard::default();
    assert!(guard.add_writes(Some(&resolve(writes)), |_, _| true));
    assert!(guard.refuses(&hoist_args((3_312_120_623, 16_701_791, 1409), Some(count))));
    // Without the count read the arguments alone are clear.
    assert!(!guard.refuses(&hoist_args((3_312_120_623, 16_701_791, 1409), None)));
}

/// W12-135b: the memoized full collect answers for `collect_writes` only
/// where both list the same writes; there a guard fed either way decides
/// every translation alike, under both the plain and the indexed (F1)
/// guard, and any other full collect leaves the guard untouched (the
/// write set collect decides).
#[test]
fn planned_writes_decide_as_the_write_set_collect() {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    for round in 0..400 {
        let mut access = DispatchAccess::default();
        for _ in 0..(1 + next() % 5) {
            let roll = next();
            let (gpu, title, bytes) = (0x1000 + (roll % 64) * 0x40, 0x10_0000 + ((roll >> 8) % 64) * 0x40, 4 + (roll >> 16) % 0x80);
            match (roll >> 24) % 3 {
                0 => access.read((gpu, bytes), (title, bytes)),
                1 => access.write((gpu, bytes), (title, bytes)),
                _ => access.atomic((gpu, bytes), (title, bytes), uniform(Add)),
            }
        }
        assert!(access.writes_as_collected());
        let proven = round % 3 != 0;
        let unique = move |gpu: GpuRange, _: GpuRange| proven || gpu.start % 0x80 == 0;
        for fast in [false, true] {
            let (mut by_writes, mut by_plan) = (HoistGuard::new(fast), HoistGuard::new(fast));
            let listed = by_writes.add_writes(Some(&resolve(access.clone())), unique);
            assert_eq!(by_plan.add_planned_writes(&access, unique), Some(listed));
            assert_eq!(by_plan.earlier_unknown(), by_writes.earlier_unknown());
            for _ in 0..16 {
                let roll = next();
                let args = hoist_args((0x1000 + (roll % 80) * 0x40, 0x10_0000 + ((roll >> 8) % 80) * 0x40, 12),
                    ((roll >> 20) % 2 == 0).then(|| (0x1000 + ((roll >> 24) % 80) * 0x40, 0x10_0000 + ((roll >> 32) % 80) * 0x40)));
                assert_eq!(by_plan.refuses(&args), by_writes.refuses(&args), "round {round} fast {fast}");
            }
        }
    }
    // Not proven: the write set collect decides, the guard is untouched.
    let base = dispatch(&[(0x2000, 32, true)]);
    let mut unknown = base.clone();
    unknown.mark(Unknown::HeapUnresolved);
    let mut counter = DispatchAccess::default();
    let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: Some(Some(0x8000)), texture: None, is_uav: false };
    counter.slot(0x5000, 64, Some(&facts), &BindingAccess::Write);
    let mut resolve_listed = base.clone();
    resolve_listed.qualify_rt(true, |_, _| true);
    let mut rescued = base.clone();
    rescued.split_rescued = true;
    let mut any = base.clone();
    any.read_any();
    for planned in [unknown, counter, resolve_listed, rescued, any] {
        assert!(!planned.writes_as_collected());
        let mut guard = HoistGuard::new(true);
        assert_eq!(guard.add_planned_writes(&planned, |_, _| true), None);
        assert!(!guard.earlier_unknown());
        assert!(!guard.refuses(&hoist_args((0x2000, 0x2000, 12), None)));
    }
    // A ray-resolve qualification of a plain dispatch (an rt wave) keeps the proof.
    let mut plain_rt = base;
    plain_rt.qualify_rt(false, |_, _| true);
    assert!(plain_rt.writes_as_collected());
}

/// `VICTORY_METAL_NARROW_CS_BARRIER=1`: each barrier's scope, over the
/// plain and the indexed (F1) wave. Buffers alone only for a conflict
/// of two buffer accesses with the switch on; a texture, mixed, unknown
/// or read-of-any-bytes conflict, or the switch off, fences both.
#[test]
fn narrow_barrier_fences_buffers_alone_only_for_buffer_conflicts() {
    let mut any = dispatch(&[(0x9000, 16, false)]);
    any.read_any();
    let mut unknown = dispatch(&[(0x1000, 16, false)]);
    unknown.mark(Unknown::ProbeMiss);
    let buffer_write = dispatch(&[(0x1000, 64, true)]);
    let cases: [(&str, DispatchAccess, DispatchAccess, bool); 7] = [
        ("buffer only", buffer_write.clone(), dispatch(&[(0x1000, 16, false)]), true),
        ("texture only", textures(false, true), textures(true, false), false),
        ("mixed", with(buffer_write.clone(), &textures(false, true)), with(dispatch(&[(0x1000, 16, false)]), &textures(true, false)), false),
        ("unknown next", buffer_write.clone(), unknown.clone(), false),
        ("unknown wave", unknown, dispatch(&[(0x1000, 16, false)]), false),
        ("any read", any, buffer_write.clone(), false),
        ("buffer conflict beside a texture write", with(buffer_write.clone(), &textures(false, true)), dispatch(&[(0x1000, 16, true)]), true),
    ];
    for (name, wave_side, next, narrow) in cases {
        for (on, fast) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut wave = HazardWave::default().narrowed(on);
            if fast { wave = wave.indexed(); }
            assert_eq!(wave.record(&wave_side), First);
            assert_eq!(wave.record(&next), Barrier, "{name}");
            assert_eq!(wave.barrier_buffers_only(), on && narrow, "{name} on={on} fast={fast}");
        }
    }
}

/// A barrier that ends a particle batch fences both scopes even when
/// its conflict is two buffer accesses: the batch's left-out conflicts
/// are fenced by it too.
#[test]
fn narrow_barrier_never_ends_a_batch() {
    let write = dispatch(&[(100, 4, true)]);
    let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() }.narrowed(true);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, First);
    assert_eq!(wave.decide_shader(&write, SPRITE, false, None).0, WaveDecision::ParticleBatchElided);
    assert_eq!(wave.decide_shader(&write, OTHER, false, None).0, Barrier);
    assert!(!wave.barrier_buffers_only(), "the batch end is a full barrier");
    // The same buffer conflict past the batch fences buffers alone.
    assert_eq!(wave.decide_shader(&write, OTHER, false, None).0, Barrier);
    assert!(wave.barrier_buffers_only());
}

/// A buffer barrier orders no texture access: a texture write before
/// it still meets a texture read after it, with a barrier of both
/// scopes; a full barrier then ends the texture side too.
#[test]
fn narrow_barrier_keeps_the_wave_texture_side() {
    for fast in [false, true] {
        let mut wave = HazardWave::default().narrowed(true);
        if fast { wave = wave.indexed(); }
        let writer = with(dispatch(&[(0x1000, 64, true)]), &textures(false, true));
        assert_eq!(wave.record(&writer), First);
        assert_eq!(wave.record(&dispatch(&[(0x1000, 16, false)])), Barrier);
        assert!(wave.barrier_buffers_only());
        // The reader of the texture written before the buffer barrier.
        assert_eq!(wave.record(&textures(true, false)), Barrier, "fast={fast}");
        assert!(!wave.barrier_buffers_only());
        // Past the full barrier the texture write is fenced.
        assert_eq!(wave.record(&textures(true, false)), Concurrent);
        // Switch off: the buffer barrier is full and the reader joins.
        let mut off = HazardWave::default();
        assert_eq!(off.record(&writer), First);
        assert_eq!(off.record(&dispatch(&[(0x1000, 16, false)])), Barrier);
        assert!(!off.barrier_buffers_only());
        assert_eq!(off.record(&textures(true, false)), Concurrent);
    }
}

/// Buffer accesses through view-heap slots as the collector takes them:
/// a typed entry ([`TYPED_BUFFER`], a Metal texture buffer) when `typed`.
fn slots(ranges: &[(u64, u64, bool)], typed: bool) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for &(address, bytes, write) in ranges {
        let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(address, bytes), counter: None, texture: None, is_uav: false };
        let used = if write { BindingAccess::Write } else { BindingAccess::Read };
        access.slot(address, if typed { TYPED_BUFFER | bytes } else { bytes }, Some(&facts), &used);
    }
    assert!(!access.unknown);
    assert_eq!(access.typed_buffer, typed);
    access
}

/// Astra P1 (W12-135b): a typed buffer view is a Metal texture, so with
/// `VICTORY_METAL_NARROW_CS_BARRIER=1` every barrier whose wave or next
/// dispatch reaches one fences textures too: typed store -> typed load,
/// typed store -> raw load, raw store -> typed load, and an unrelated
/// raw buffer conflict beside a typed store, over the plain and the
/// indexed (F1) wave. Raw buffers alone still narrow.
#[test]
fn typed_buffer_hazards_never_get_a_buffer_barrier() {
    let (a, b) = (0x1000, 0x8000);
    let cases: [(&str, DispatchAccess, DispatchAccess, bool); 7] = [
        ("raw store -> raw load", slots(&[(a, 64, true)], false), slots(&[(a, 64, false)], false), true),
        ("typed store -> typed load", slots(&[(a, 64, true)], true), slots(&[(a, 64, false)], true), false),
        ("typed store -> typed store", slots(&[(a, 64, true)], true), slots(&[(a, 64, true)], true), false),
        ("typed load -> typed store", slots(&[(a, 64, false)], true), slots(&[(a, 64, true)], true), false),
        ("typed store -> raw load", slots(&[(a, 64, true)], true), slots(&[(a, 64, false)], false), false),
        ("raw store -> typed load", slots(&[(a, 64, true)], false), slots(&[(a, 64, false)], true), false),
        ("raw conflict beside a typed store", with(slots(&[(a, 64, true)], false), &slots(&[(b, 64, true)], true)),
            slots(&[(a, 64, false)], false), false),
    ];
    for (name, wave_side, next, narrow) in cases {
        for fast in [false, true] {
            let mut wave = HazardWave::default().narrowed(true);
            if fast { wave = wave.indexed(); }
            assert_eq!(wave.record(&wave_side), First);
            assert_eq!(wave.record(&next), Barrier, "{name}");
            assert_eq!(wave.barrier_buffers_only(), narrow, "{name} fast={fast}");
        }
    }
}

/// A typed store is never left out of the wave by a barrier of buffers
/// alone: a raw buffer conflict beside it gets a barrier of both
/// scopes, and later typed and raw accesses of its bytes are ordered
/// by barriers of both scopes too.
#[test]
fn typed_buffer_store_survives_no_buffer_barrier() {
    let (a, b) = (0x1000, 0x8000);
    for fast in [false, true] {
        let mut wave = HazardWave::default().narrowed(true);
        if fast { wave = wave.indexed(); }
        assert_eq!(wave.record(&with(slots(&[(a, 64, true)], false), &slots(&[(b, 64, true)], true))), First);
        // A raw conflict on `a` beside the typed store of `b`: both scopes.
        assert_eq!(wave.record(&slots(&[(a, 64, false)], false)), Barrier, "fast={fast}");
        assert!(!wave.barrier_buffers_only(), "the wave holds a typed store, fast={fast}");
        // The typed store before it is fenced; a typed load of `b` joins.
        assert_eq!(wave.record(&slots(&[(b, 64, false)], true)), Concurrent);
        // Typed WAR, then typed store -> raw load: both scopes each.
        assert_eq!(wave.record(&slots(&[(b, 64, true)], true)), Barrier);
        assert!(!wave.barrier_buffers_only());
        assert_eq!(wave.record(&slots(&[(b, 64, false)], false)), Barrier);
        assert!(!wave.barrier_buffers_only(), "typed store -> raw load, fast={fast}");
    }
}

/// The buffer accesses a narrow barrier clears were ordered for raw
/// accesses alone (`formal/narrow-cs-barrier`, MutNoNarrowDebt): a raw
/// store, a narrow barrier, then a typed store or load of the same
/// bytes gets a barrier of both scopes, with or without a conflict
/// left in the wave; raw dispatches past it join as before.
#[test]
fn typed_buffer_past_a_narrow_barrier_gets_both_scopes() {
    let (a, b) = (0x1000, 0x8000);
    for typed_write in [false, true] {
        for fast in [false, true] {
            let mut wave = HazardWave::default().narrowed(true);
            if fast { wave = wave.indexed(); }
            assert_eq!(wave.record(&slots(&[(a, 64, true), (b, 64, true)], false)), First);
            assert_eq!(wave.record(&slots(&[(a, 64, false)], false)), Barrier);
            assert!(wave.barrier_buffers_only());
            // A raw dispatch owes nothing.
            assert_eq!(wave.record(&slots(&[(0x9000, 64, true)], false)), Concurrent);
            // `b`'s raw store was fenced by buffers alone.
            assert_eq!(wave.record(&slots(&[(b, 64, typed_write)], true)), Barrier, "typed_write={typed_write} fast={fast}");
            assert!(!wave.barrier_buffers_only());
            // Past the full barrier the debt is paid.
            assert_eq!(wave.record(&slots(&[(0xA000, 64, false)], true)), Concurrent);
        }
    }
}

/// Astra P1 (W12-135c): a batch elision never pays the narrow debt.
/// Raw stores of `a` and `b`, a raw load of `a` (a barrier of buffers
/// alone), then a particle batch whose second dispatch both meets its
/// batch on `c` (an elidable conflict) and loads `b` through a typed
/// view: it gets a barrier of both scopes, which clears the debt.
#[test]
fn particle_batch_elision_past_a_narrow_barrier_pays_the_debt() {
    let (a, b, c) = (0x1000, 0x8000, 0x20000);
    for fast in [false, true] {
        let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() }.narrowed(true);
        if fast { wave = wave.indexed(); }
        assert_eq!(wave.decide_shader(&slots(&[(a, 64, true), (b, 64, true)], false), OTHER, false, None).0, First);
        assert_eq!(wave.decide_shader(&slots(&[(a, 64, false)], false), OTHER, false, None).0, Barrier);
        assert!(wave.barrier_buffers_only() && wave.narrowed);
        let emit = slots(&[(c, 64, true)], false);
        assert_eq!(wave.decide_shader(&emit, SPRITE, false, None).0, Concurrent);
        // Raw alone, the batch still elides past the narrow barrier.
        assert_eq!(wave.decide_shader(&emit, SPRITE, false, None).0, WaveDecision::ParticleBatchElided, "fast={fast}");
        let typed_reader = with(emit.clone(), &slots(&[(b, 64, false)], true));
        assert_eq!(wave.decide_shader(&typed_reader, SPRITE, false, None).0, Barrier, "fast={fast}");
        assert!(!wave.barrier_buffers_only(), "both scopes, fast={fast}");
        assert!(!wave.narrowed, "the debt is paid, fast={fast}");
        // The batch elides again past the full barrier.
        assert_eq!(wave.decide_shader(&emit, SPRITE, false, None).0, WaveDecision::ParticleBatchElided);
    }
}

/// Astra P1 (W12-135c): the ray-resolve batch rule never pays the
/// narrow debt either: a same-view store that would be left out gets a
/// barrier of both scopes when it also loads, through a typed view,
/// bytes stored before a barrier of buffers alone (`narrowed` refusal).
#[test]
fn rt_resolve_elision_past_a_narrow_barrier_pays_the_debt() {
    let (a, b, s) = (0x1000, 0x8000, 0x40000);
    for fast in [false, true] {
        let mut wave = rt_wave().narrowed(true);
        if fast { wave = wave.indexed(); }
        let writer = other(rt_access(&[(a, a, 64, 'W'), (b, b, 64, 'W')]), true);
        assert_eq!(wave.decide_shader(&writer, OTHER, false, None).0, First);
        assert_eq!(wave.decide_shader(&other(rt_access(&[(a, a, 64, 'R')]), true), OTHER, false, None).0, Barrier);
        assert!(wave.barrier_buffers_only() && wave.narrowed);
        let store = rt_qualified(rt_access(&[(s, s, 64, 'W')]), true);
        assert_eq!(wave.decide_shader(&store, RT_A, true, None).0, Concurrent);
        assert_eq!(wave.decide_shader(&store, RT_A, true, None).0, Elided, "raw alone elides, fast={fast}");
        let mut typed = rt_access(&[(s, s, 64, 'W'), (b, b, 64, 'R')]);
        typed.typed_buffer = true;
        let typed = rt_qualified(typed, true);
        assert_eq!(wave.decide_shader(&typed, RT_A, true, None).0, Barrier, "fast={fast}");
        assert!(!wave.barrier_buffers_only() && !wave.narrowed, "fast={fast}");
        assert!(!wave.batch_pending());
    }
}

/// Astra P1 (W12-135c): a read of bytes no list names (`any_read`, an
/// unresolved heap read, which may go through a typed view) or an
/// unknown access past a barrier of buffers alone gets a barrier of
/// both scopes, over the plain and the indexed (F1) wave; and a wave
/// holding one is never fenced by buffers alone.
#[test]
fn unresolved_heap_access_past_a_narrow_barrier_gets_both_scopes() {
    let (a, b) = (0x1000, 0x8000);
    let mut any = dispatch(&[(0x9000, 16, false)]);
    any.read_any();
    let mut unknown = dispatch(&[(0x9000, 16, false)]);
    unknown.mark(Unknown::HeapUnresolved);
    for (name, next) in [("any_read", &any), ("unknown", &unknown)] {
        for fast in [false, true] {
            let mut wave = HazardWave::default().narrowed(true);
            if fast { wave = wave.indexed(); }
            assert_eq!(wave.record(&slots(&[(a, 64, true), (b, 64, true)], false)), First);
            assert_eq!(wave.record(&slots(&[(a, 64, false)], false)), Barrier);
            assert!(wave.barrier_buffers_only());
            assert_eq!(wave.record(next), Barrier, "{name} fast={fast}");
            assert!(!wave.barrier_buffers_only() && !wave.narrowed, "{name} fast={fast}");
        }
    }
    // The wave's unresolved read may be a typed load: a raw conflict
    // beside it fences both scopes, and a store of its bytes past it
    // is ordered.
    for fast in [false, true] {
        let mut wave = HazardWave::default().narrowed(true);
        if fast { wave = wave.indexed(); }
        assert_eq!(wave.record(&with(slots(&[(a, 64, true)], false), &any)), First);
        assert_eq!(wave.record(&slots(&[(a, 64, false)], false)), Barrier);
        assert!(!wave.barrier_buffers_only(), "fast={fast}");
    }
}

/// `VICTORY_METAL_ENCODE_LOOP_FAST=1` and `=shadow` with
/// `VICTORY_METAL_NARROW_CS_BARRIER=1` (W12-158b): raw stores of `a` and
/// `b` beside a named texture write, a wave past [`fast_wave::LAZY_INDEX_AT`],
/// a raw load of `a` (a barrier of buffers alone that keeps the texture
/// write), a second wave past the threshold on the kept index, then a
/// typed load of `b` (both scopes, the debt paid) and a reader of the
/// texture. The lazy wave places the scan's barriers of the scan's
/// scope, debt and texture side; the shadow twin inherits the switch
/// and is in the live wave's state after every decision.
#[test]
fn lazy_and_shadow_waves_narrow_as_the_scan_across_the_index_threshold() {
    use super::fast_wave::LAZY_INDEX_AT;
    let (a, b) = (0x1000, 0x8000);
    let extent = TextureExtent { backing: 0x4000_0000, resource: 7, mips: (0, 1), slices: (0, 1) };
    let named = |write: bool| DispatchAccess { textures: vec![TextureUse { extent, write }], ..DispatchAccess::default() };
    let reads = |base: u64| (0..LAZY_INDEX_AT as u64 + 40).map(move |k| slots(&[(base + 0x100 * k, 64, false)], false));
    let mut steps = vec![with(slots(&[(a, 64, true), (b, 64, true)], false), &named(true))];
    steps.extend(reads(0x10_0000));
    steps.push(slots(&[(a, 64, false)], false));
    steps.extend(reads(0x20_0000));
    steps.push(slots(&[(b, 64, false)], true));
    steps.push(named(false));
    let mut scan = HazardWave::default().narrowed(true);
    let mut lazy = HazardWave::default().narrowed(true).lazy();
    let mut shadowed = HazardWave::default().narrowed(true).shadowed();
    assert!(shadowed.twin.as_deref().is_some_and(|twin| twin.narrow_barriers && twin.lazy_twin));
    let mut trace = Vec::new();
    let mut lazy_indexed = 0;
    for (i, step) in steps.iter().enumerate() {
        let want = scan.decide_shader(step, OTHER, false, None);
        assert_eq!(lazy.decide_shader(step, OTHER, false, None), want, "lazy step {i}");
        assert_eq!(shadowed.decide_shader(step, OTHER, false, None), want, "shadow step {i}");
        let state = (scan.barrier_buffers_only(), scan.narrowed);
        assert_eq!((lazy.barrier_buffers_only(), lazy.narrowed), state, "lazy step {i}");
        assert_eq!((shadowed.barrier_buffers_only(), shadowed.narrowed), state, "shadow step {i}");
        assert!(scan.accesses.same_list(&lazy.accesses) && scan.accesses.same_list(&shadowed.accesses), "step {i}");
        let twin = shadowed.twin.as_deref().expect("twin");
        assert!(twin.same_state(&shadowed), "twin step {i}");
        assert_eq!(twin.index.is_some(), twin.accesses.accesses.len() >= LAZY_INDEX_AT, "twin step {i}");
        lazy_indexed += usize::from(lazy.index.is_some());
        if want.0 == Barrier {
            trace.push((i, state, scan.accesses.textures.clone()));
        }
    }
    let narrow_at = LAZY_INDEX_AT + 41;
    let typed_at = narrow_at + LAZY_INDEX_AT + 41;
    assert_eq!(trace, [
        (narrow_at, (true, true), vec![TextureUse { extent, write: true }]),
        (typed_at, (false, false), vec![]),
    ]);
    // The texture write behind the full barrier is fenced: its reader joins.
    assert!(shadowed.pending && !shadowed.narrowed);
    assert!(lazy_indexed > 2 * 40, "both waves crossed the threshold: {lazy_indexed}");
}

/// `shadow` compares the twin's whole state (W12-158b P1): the first
/// conflict of each decision even unlogged, each named texture (not
/// their count), the narrow debt and the batch snapshots. Each mutation
/// of the twin alone is a mismatch.
#[test]
fn shadow_twin_state_names_every_difference() {
    let extent = TextureExtent { backing: 0x4000_0000, resource: 7, mips: (0, 1), slices: (0, 1) };
    let named = DispatchAccess { textures: vec![TextureUse { extent, write: false }], ..DispatchAccess::default() };
    let planned = || {
        let mut wave = HazardWave { particle_batch_enabled: true, ..HazardWave::default() }.narrowed(true).shadowed();
        assert_eq!(wave.decide_shader(&with(dispatch(&[(0x1000, 64, true)]), &named), OTHER, false, None).0, First);
        assert_eq!(wave.decide_shader(&dispatch(&[(0x1000, 16, false)]), OTHER, false, None).0, Barrier);
        assert!(wave.barrier_buffers_only() && wave.narrowed);
        assert_eq!(wave.decide_shader(&dispatch(&[(0x9000, 64, true)]), SPRITE, false, None).0, Concurrent);
        assert_eq!(wave.decide_shader(&dispatch(&[(0x9000, 64, true)]), SPRITE, false, None).0, WaveDecision::ParticleBatchElided);
        // Unlogged (`diagnose` none), the first conflict is still kept.
        assert!(matches!(wave.first, Some(Conflict::Buffer { .. })));
        assert!(wave.before_batch.is_some() && wave.batch_identity.is_some() && !wave.accesses.textures.is_empty());
        let twin = wave.twin.take().expect("twin");
        assert!(twin.same_state(&wave));
        (wave, twin)
    };
    let mutations: [(&str, fn(&mut HazardWave)); 8] = [
        ("first conflict", |t| t.first = Some(Conflict::Texture)),
        ("first pair", |t| t.first_at = t.first_at.map(|(wave, next)| (wave + 1, next))),
        ("texture extent", |t| t.accesses.textures[0].extent.mips = (1, 2)),
        ("texture write", |t| t.accesses.textures[0].write = true),
        ("narrow debt", |t| t.narrowed = !t.narrowed),
        ("barrier scope", |t| t.buffers_only = !t.buffers_only),
        ("batch snapshot", |t| t.before_batch.as_mut().expect("before").accesses.clear()),
        ("batch identity", |t| t.batch_identity = None),
    ];
    for (name, mutate) in mutations {
        let (wave, mut twin) = planned();
        mutate(&mut twin);
        assert!(!twin.same_state(&wave), "{name}");
    }
}

/// `shadow` counts each barrier once in the split's shared counters
/// (W12-158b P2): the twin's decisions are not counted.
#[test]
fn shadow_twin_leaves_the_split_counters_to_the_live_wave() {
    let mut any = dispatch(&[(0x9000, 16, false)]);
    any.read_any();
    let write = dispatch(&[(0x9000, 64, true)]);
    let count = |mut wave: HazardWave| {
        let before = split::thread_counts();
        for _ in 0..3 {
            wave.decide_shader(&any, OTHER, false, None);
            wave.decide_shader(&write, OTHER, false, None);
        }
        split::thread_counts().0 - before.0
    };
    let plain = count(HazardWave::default());
    assert!(plain > 0);
    assert_eq!(count(HazardWave::default().shadowed()), plain);
}

/// The split's shadow wave pays the same debt for its unresolved reads
/// (W12-135c): the live collect of the third dispatch is a raw read,
/// the split's an `any_read`; only the split's wave owes the barrier.
#[test]
fn split_shadow_any_read_past_a_narrow_barrier_gets_both_scopes() {
    let (a, b) = (0x1000, 0x8000);
    let shadowed = |live: DispatchAccess, split: DispatchAccess| DispatchAccess { shadow: Some(Box::new(split)), ..live };
    let same = |access: DispatchAccess| shadowed(access.clone(), access);
    let mut any = dispatch(&[(0x9000, 16, false)]);
    any.read_any();
    let mut wave = HazardWave::default().narrowed(true);
    assert_eq!(wave.decide_shader(&same(slots(&[(a, 64, true), (b, 64, true)], false)), OTHER, false, None).0, First);
    assert_eq!(wave.decide_shader(&same(slots(&[(a, 64, false)], false)), OTHER, false, None).0, Barrier);
    let shadow = wave.shadow.as_deref().expect("the split's wave");
    assert!(shadow.barrier_buffers_only() && shadow.narrowed);
    assert_eq!(wave.decide_shader(&shadowed(dispatch(&[(0x9000, 16, false)]), any), OTHER, false, None).0, Concurrent);
    let shadow = wave.shadow.as_deref().expect("the split's wave");
    assert!(!shadow.barrier_buffers_only() && !shadow.narrowed, "the split's wave fenced both scopes");
    assert!(wave.narrowed, "the live wave owes the debt still");
}

/// Astra P2 (W12-135b): the split's shadow wave takes the live wave's
/// `VICTORY_METAL_NARROW_CS_BARRIER`, so fed the same dispatches it
/// places the same barriers of the same scope (here a narrow buffer
/// barrier that keeps a texture write, then the texture barrier it
/// leaves to a later reader).
#[test]
fn split_shadow_wave_narrows_as_the_live_wave() {
    let shadowed = |access: DispatchAccess| DispatchAccess { shadow: Some(Box::new(access.clone())), ..access };
    let steps = [
        shadowed(with(dispatch(&[(0x1000, 64, true)]), &textures(false, true))),
        shadowed(dispatch(&[(0x1000, 16, false)])),
        shadowed(textures(true, false)),
        shadowed(textures(true, false)),
    ];
    for on in [false, true] {
        let mut wave = HazardWave::default().narrowed(on);
        let mut decisions = Vec::new();
        for step in &steps {
            let live = wave.decide_shader(step, OTHER, false, None).0;
            let shadow = wave.shadow.as_deref().expect("the split's wave");
            assert_eq!(shadow.narrow_barriers, on);
            assert_eq!(shadow.barrier_buffers_only(), wave.barrier_buffers_only(), "on={on}");
            assert_eq!((shadow.pending, shadow.accesses.texture_write), (wave.pending, wave.accesses.texture_write), "on={on}");
            decisions.push((live, wave.barrier_buffers_only()));
        }
        let want = if on {
            [(First, false), (Barrier, true), (Barrier, false), (Concurrent, false)]
        } else {
            [(First, false), (Barrier, false), (Concurrent, false), (Concurrent, false)]
        };
        assert_eq!(decisions, want, "on={on}");
    }
}

#[test]
fn rt_resolve_line_names_the_reasons_seen() {
    let mut counts = [0; Unknown::COUNT];
    counts[Unknown::NoHeapSlots as usize] = 3;
    counts[Unknown::RawWrite as usize] = 1;
    assert_eq!(rt_resolve_line(8, 4, 2, [1, 1], 3, &counts),
        "rt_resolve_exact_checked=8 rt_resolve_exact_known=4 rt_resolve_exact_applied=2 rt_resolve_exact_counter=1 rt_resolve_exact_backing=1 rt_resolve_exact_bindings=3 rt_resolve_exact_unknown_why=raw_write:1,no_heap_slots:3");
    assert_eq!(rt_resolve_line(1, 1, 0, [0, 0], 0, &[0; Unknown::COUNT]),
        "rt_resolve_exact_checked=1 rt_resolve_exact_known=1 rt_resolve_exact_applied=0 rt_resolve_exact_counter=0 rt_resolve_exact_backing=0 rt_resolve_exact_bindings=0 rt_resolve_exact_unknown_why=");
}

/// W9-12, Series X `fhd-q-w81bsx-sxw8`: every ray-resolve dispatch was
/// `heap_unresolved` (its heap reads do not resolve from root state, so
/// no exact list) and `const_window` (its window's slot is in no exact
/// list). A write set takes the binding slots in that case alone; the
/// planner never does, and any other reason stays unknown.
#[test]
fn write_sets_take_the_binding_slots_where_heap_reads_do_not_resolve() {
    use Scope::{All, Writes};
    let exact = [4u32, 5];
    let bindings = [7u32, 12];
    // An exact list serves both scopes; its reason is never asked.
    for scope in [All, Writes] {
        assert_eq!(slot_list(scope, Some(&exact[..]), Some(&bindings[..]), false, || unreachable!()), Ok(SlotList::Exact(&exact[..])));
    }
    assert_eq!(slot_list(Writes, None, Some(&bindings[..]), false, || Unknown::HeapUnresolved), Ok(SlotList::Bindings(&bindings[..])));
    // The hazard planner reads too: unknown, as before.
    assert_eq!(slot_list(All, None, Some(&bindings[..]), false, || Unknown::HeapUnresolved), Err(Unknown::HeapUnresolved));
    // A store recording could not name (`binding_slots` `None`).
    assert_eq!(slot_list(Writes, None, None, false, || Unknown::HeapUnresolved), Err(Unknown::HeapUnresolved));
    // Other reasons: a table outside a view heap, other root-indexed views.
    for why in [Unknown::NoHeapSlots, Unknown::HeapIndexed] {
        assert_eq!(slot_list(Writes, None, Some(&bindings[..]), false, || why), Err(why));
    }
    // The const_window half: a window whose slot no exact list names is
    // unknown to the planner (unchanged); a write set does not ask
    // (`Scope::Writes` skips the read-only window roots).
    let stage = windows(&[window(8, 0, Some(40))]);
    assert_eq!(window_root(&stage, 8, Some(VIEW_HEAP), None), Some(Unknown::ConstWindow));
}

/// Probes `slots` as `collect` does for [`SlotList::Bindings`] (no
/// constant window counted there): each slot's live entry and view from
/// `live`, reached as `access` says.
fn binding_writes(slots: &[u32], access: &SlotAccess, live: impl Fn(u32) -> (u64, u64, ViewFacts)) -> ResolveWrites {
    let mut writes = DispatchAccess::default();
    for &index in slots {
        let reached = slots.iter().filter(|&&slot| slot == index).count();
        let used = slot_use(Some(access), index, reached, 0, false);
        let (gpu_va, metadata, facts) = live(index);
        writes.probed(gpu_va, metadata, Some(&facts), || None, &used);
    }
    ResolveWrites { access: writes, bindings: true }
}

/// A resolve that reads its materials through the heap by index (no
/// exact list) and stores through table binding slot 7 and its
/// unsigned twin 12 (binding slot 9 only read): the write set lists both
/// written views under both names, and no read; an unproven backing or
/// a counter still fences it; the batch rule splits at exact overlap.
#[test]
fn binding_slot_write_sets_are_known_exact_and_fenced_as_any() {
    use crate::backend::metal_submit_plan::{ComputeBatchAccess, IndirectMemoryRange, compute_indirect_batches};
    let range = |start, bytes| GpuRange::new(start, bytes).unwrap();
    let access = SlotAccess {
        heap: VIEW_HEAP,
        slots: vec![(7, BindingAccess::Write), (9, BindingAccess::Read)],
        unlisted: BindingAccess::Write,
        raw_write: false,
        index: Default::default(),
    };
    // `write_binding_slots`: twins first, then every named binding.
    let slots = [12u32, 7, 9];
    let buffer = |title: u64| ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(title, 0x100), counter: None, texture: None, is_uav: false };
    let live = |index: u32| (0x10_0000 + u64::from(index) * 0x1000, 0x100, buffer(0x90_0000 + u64::from(index) * 0x1000));
    let writes = binding_writes(&slots, &access, live);
    assert!(!writes.access.unknown(), "{:#x}", writes.access.why);
    assert_eq!(writes.write_fence(), None);
    let listed = writes.buffer_writes(|_, _| true).unwrap();
    assert_eq!(listed, [
        (range(0x10_c000, 0x100), range(0x90_c000, 0x100)),
        (range(0x10_7000, 0x100), range(0x90_7000, 0x100)),
    ]);
    // Not the sole GPU name of its bytes (Astra P1): fenced.
    assert_eq!(writes.buffer_writes(|gpu, _| gpu.start != 0x10_7000), Err(WriteFence::Backing));
    // A counter on the written view: fenced.
    let counted = binding_writes(&slots, &access, |index| {
        let (gpu_va, metadata, mut facts) = live(index);
        if index == 7 { facts.counter = Some(Some(0x8000)); }
        (gpu_va, metadata, facts)
    });
    assert_eq!(counted.buffer_writes(|_, _| true), Err(WriteFence::Counter));
    // A written slot whose entry was not made from its view (another
    // size): unknown, no list.
    let missing = binding_writes(&slots, &access, |index| {
        let (gpu_va, metadata, facts) = live(index);
        (gpu_va, if index == 12 { 0x80 } else { metadata }, facts)
    });
    assert_eq!(missing.write_fence(), Some(WriteFence::Unknown));
    // Into the batch rule: a later resolve whose arguments lie past
    // both writes joins; one whose arguments are the twin's bytes by
    // title address (through another Metal buffer) splits.
    let as_ranges = |listed: &[(GpuRange, GpuRange)]| listed.iter().map(|&(gpu, title)| IndirectMemoryRange { gpu, title: Some(title) }).collect();
    let args = |gpu: u64, title: u64| Some(vec![IndirectMemoryRange { gpu: range(gpu, 12), title: Some(range(title, 12)) }]);
    let batch = |next_args| {
        let accesses = [
            ComputeBatchAccess { args: args(0x1000, 0x5000), writes: Some(as_ranges(&listed)), exact: true, ..Default::default() },
            ComputeBatchAccess { args: next_args, writes: Some(Vec::new()), ..Default::default() },
        ];
        compute_indirect_batches(&accesses).0
    };
    assert_eq!(batch(args(0x2000, 0x6000)), [0..2]);
    assert!(batch(args(0x7_0000, 0x90_c004)).is_empty());
    assert!(batch(args(0x10_7008, 0x6000)).is_empty());
}

#[test]
fn an_atomic_slot_in_both_slot_lists_is_taken_once() {
    // A declared UAV in the exact heap slots and among the deferred
    // slots: one atomic access, so two emitters share a wave.
    let slots = SlotAccess { heap: 9, slots: vec![(7, BindingAccess::Atomic(bounds()))], unlisted: BindingAccess::Write, raw_write: false, index: Default::default() };
    let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(100, 64), counter: None, texture: None, is_uav: false };
    let deferred = [DeferredSlot { heap: 9, index: 7, handle: 64, twin: None }];
    let emitter = |resolved: &[u32]| {
        let mut access = DispatchAccess::default();
        access.slot(5000, 64, Some(&facts), &slots.of(7, Some(1)));
        for slot in unresolved_deferred(&deferred, Some(slots.heap), resolved) {
            access.slot(5000, 64, Some(&facts), &slots.of(slot.index, None));
        }
        access
    };
    let once = emitter(&[7]);
    assert_eq!(once.accesses.len(), 1);
    assert_eq!(sequence(&[("u", once.clone()), ("u", once)]), [First, Concurrent]);
    // Left unresolved, the deferred use is a write besides and fences.
    let twice = emitter(&[]);
    assert_eq!(sequence(&[("u", twice.clone()), ("u", twice)]), [First, Barrier]);
    // Physical slots: a twin by its twin, another heap apart, each once.
    let twin = DeferredSlot { twin: Some(12), ..deferred[0] };
    assert_eq!(unresolved_deferred(&[twin], Some(9), &[12]).count(), 0);
    assert_eq!(unresolved_deferred(&[twin], Some(9), &[7]).count(), 1);
    let other = DeferredSlot { heap: 4, ..deferred[0] };
    assert_eq!(unresolved_deferred(&[other, other], Some(9), &[7]).count(), 1);
}

/// A view of placed memory with `dimension` (word 1 of its view
/// description), at a placed address.
fn placed(unordered: bool, dimension: u32) -> View {
    let mut desc = [0u32; 16];
    desc[0] = 28; // R8G8B8A8_UNORM
    desc[1] = dimension;
    desc[6] = 16; // a buffer view's element count (SRV layout)
    desc[8] = 1; // raw
    desc[10] = 0x4000_0000;
    let mut resource = [0u32; 14];
    resource[0] = if dimension == 1 { 1 } else { 3 };
    View::Placed(unordered, resource, desc)
}

#[test]
fn placed_texture_views_are_textures_not_unknown_buffers() {
    use crate::backend::metal_views::buffer_request;
    let texture = ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, counter: None, texture: None, is_uav: false };
    for (unordered, dimension) in [(false, 4), (true, 4), (false, 5), (false, 9), (true, 8), (false, 3)] {
        let view = placed(unordered, dimension);
        // Taken as a buffer it names no bytes: every slot holding one
        // was `title_unknown`.
        assert_eq!(buffer_request(&view, None, true).0, Err(NoRange::Unreadable), "{dimension}");
        // Its entry is a texture's (`encode_slot_indexed`), and so is its class.
        assert_eq!(view_class(&view, |_| panic!("a placed view names no resource")), ViewClass::Texture, "{dimension}");
        // A texture entry (no GPU address, min-LOD 0) read through it:
        // a texture read, no buffer bytes, not unknown.
        let mut read = DispatchAccess::default();
        read.slot(0, 0x0000_0003_0000_0000, Some(&texture), &BindingAccess::Write);
        assert!(!read.unknown() && read.texture_read && read.accesses.is_empty(), "{dimension}");
        // R1: readers share a wave; a texture writer (the program's image
        // stores) fences them on either side.
        assert_eq!(sequence(&[("u", read.clone()), ("u", read.clone())]), [First, Concurrent]);
        assert_eq!(sequence(&[("u", read.clone()), ("w", textures(false, true))]), [First, Barrier]);
        assert_eq!(sequence(&[("w", textures(false, true)), ("u", read)]), [First, Barrier]);
    }
    // A NULL entry with no live key (a placed texture not found) stays
    // fenced whatever its own deferred view says (P2-2).
    assert_eq!(null_entry_reason(0, 0, Some(&texture)), Unknown::NoViewFacts);
    // A placed buffer view stays a buffer of its placed bytes.
    let buffer = placed(false, 1);
    assert_eq!(view_class(&buffer, |_| panic!("a placed view names no resource")), ViewClass::Buffer);
    assert_eq!(title_range(buffer_request(&buffer, None, true).0), TitleRange::Range(0x4000_0000, 64));
}

#[test]
fn view_classes_follow_the_entry_made() {
    let buffer = |_: usize| true;
    let texture = |_: usize| false;
    assert_eq!(view_class(&View::Sampler([0; 13]), buffer), ViewClass::Sampler);
    assert_eq!(view_class(&View::ConsoleSampler([0; 27]), buffer), ViewClass::Sampler);
    assert_eq!(view_class(&View::Shader(0, None), buffer), ViewClass::NoResource);
    assert_eq!(view_class(&View::Unordered(0, 0, None), texture), ViewClass::NoResource);
    assert_eq!(view_class(&View::Shader(7, None), texture), ViewClass::Texture);
    assert_eq!(view_class(&View::Unordered(7, 0, None), texture), ViewClass::Texture);
    assert_eq!(view_class(&View::Shader(7, None), buffer), ViewClass::Buffer);
    assert_eq!(view_class(&View::Unordered(7, 9, None), buffer), ViewClass::Buffer);
    assert_eq!(view_class(&View::Constant(0x1000, 256), texture), ViewClass::Buffer);
}

#[test]
fn title_ranges_from_buffer_requests() {
    assert_eq!(title_range(Ok(Request::Null)), TitleRange::Null);
    assert_eq!(title_range(Ok(Request::Range { va: 0x1000, bytes: 64 })), TitleRange::Range(0x1000, 64));
    assert_eq!(title_range(Ok(Request::Range { va: 0x1000, bytes: 1 << 40 })), TitleRange::Range(0x1000, u32::MAX.into()));
    assert_eq!(title_range(Err(NoRange::Typed { va: 0x2000, bytes: 32, format: 42 })), TitleRange::Range(0x2000, 32));
    // At title address 0, or no bytes to name.
    assert_eq!(title_range(Ok(Request::Range { va: 0, bytes: 64 })), TitleRange::Unknown);
    assert_eq!(title_range(Err(NoRange::NotYet)), TitleRange::Unknown);
    assert_eq!(title_range(Err(NoRange::Unreadable)), TitleRange::Unknown);
}

type Key = Option<[u32; 2]>;

fn keys(texture: Key, gpu: Key, pool: Key, guest: Key)
    -> HeapKeys<impl FnOnce() -> Key, impl FnOnce() -> Key, impl FnOnce() -> Key, impl FnOnce() -> Key> {
    HeapKeys { texture: move || texture, gpu: move || gpu, pool: move || pool, guest: move || guest }
}

#[test]
fn pure_pool_slots_are_named_by_their_pool_record_for_the_planner() {
    let k = |n| Some([n, 1]);
    // A pure slot under the full index: its key in pool_ranges only.
    assert_eq!(live_slot_key(5000, || true, true, keys(None, None, k(6), None)), k(6));
    // Other probes keep their answer: none for such a slot.
    assert_eq!(live_slot_key(5000, || true, false, keys(None, None, k(6), None)), None);
    // Index off or shadow: pure slots keep gpu_slots records; a pool
    // record alone names nothing.
    assert_eq!(live_slot_key(5000, || false, true, keys(None, None, k(6), k(7))), None);
    assert_eq!(live_slot_key(5000, || false, true, keys(None, k(3), k(6), k(7))), k(3));
    // A gpu_slots record first; the guest record still answers after.
    assert_eq!(live_slot_key(5000, || true, true, keys(None, k(3), k(6), k(7))), k(3));
    assert_eq!(live_slot_key(5000, || true, true, keys(None, None, None, k(7))), k(7));
    assert_eq!(live_slot_key(5000, || true, false, keys(None, None, None, k(7))), k(7));
    // Entries at no GPU address (textures, NULL): texture_keys alone.
    // A NULL entry with no texture key has none however the buffer
    // records read (P2-2 keeps it unknown).
    for (gpu_pool, pool_keys) in [(false, false), (true, false), (true, true)] {
        assert_eq!(live_slot_key(0, || gpu_pool, pool_keys, keys(None, k(3), k(6), k(7))), None);
        assert_eq!(live_slot_key(0, || gpu_pool, pool_keys, keys(k(2), k(3), k(6), k(7))), k(2));
    }
    // Named, a pool slot's entry made from its view is listed; it was
    // `no_view_facts` before.
    let facts = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: None, texture: None, is_uav: false };
    let mut before = DispatchAccess::default();
    before.slot(5000, 64, None, &BindingAccess::Read);
    assert!(before.unknown() && before.marked(Unknown::NoViewFacts));
    let mut reader = DispatchAccess::default();
    reader.slot(5000, 64, Some(&facts), &BindingAccess::Read);
    assert!(!reader.unknown());
    assert_eq!(sequence(&[("r", reader.clone()), ("r", reader.clone())]), [First, Concurrent]);
    // The same title bytes written through a guest window (another Metal
    // name) still fence it.
    let mut writer = DispatchAccess::default();
    writer.slot(9000, 64, Some(&facts), &BindingAccess::Write);
    assert_eq!(sequence(&[("r", reader), ("w", writer)]), [First, Barrier]);
}

#[test]
fn no_heap_slots_reasons_split_unresolved_indexed_and_unbound() {
    use victory_shader::resource::RootIndexedView;
    let view = RootIndexedView { table_slot: 1, constant_slot: 0, constant_dword: 2, byte_offset: 0, shift: 5 };
    assert_eq!(no_heap_slots_reason(Some(&None), &[]), Unknown::HeapUnresolved);
    let access = Some(HeapAccess { tables: vec![(1, 0)], indexed: vec![view] });
    assert_eq!(no_heap_slots_reason(Some(&access), &[]), Unknown::HeapIndexed);
    assert_eq!(no_heap_slots_reason(Some(&access), &[view]), Unknown::NoHeapSlots);
    assert_eq!(no_heap_slots_reason(None, &[]), Unknown::NoHeapSlots);
    for why in [Unknown::HeapUnresolved, Unknown::HeapIndexed, Unknown::NoHeapSlots] {
        let mut access = DispatchAccess::default();
        access.mark(why);
        assert!(access.unknown() && access.marked(why));
    }
    let mut counts = [0; Unknown::COUNT];
    counts[Unknown::HeapUnresolved as usize] = 2;
    counts[Unknown::HeapIndexed as usize] = 1;
    assert_eq!(unknown_line(4, 3, &counts),
        "ccs_hazard_planned=4 ccs_hazard_unknown=3 ccs_hazard_unknown_why=heap_unresolved:2,heap_indexed:1");
}

#[test]
fn the_pool_mode_is_asked_only_after_a_gpu_slots_miss() {
    let k = |n| Some([n, 1]);
    let never = || -> bool { panic!("gpu_pool asked before a gpu_slots miss") };
    // Texture hits and gpu_slots hits, whatever the caller.
    for pool_keys in [false, true] {
        assert_eq!(live_slot_key(0, never, pool_keys, keys(k(2), k(3), k(6), k(7))), k(2));
        assert_eq!(live_slot_key(0, never, pool_keys, keys(None, k(3), k(6), k(7))), None);
        assert_eq!(live_slot_key(5000, never, pool_keys, keys(None, k(3), k(6), k(7))), k(3));
    }
    // Asked once on a miss.
    let asked = std::cell::Cell::new(0);
    let pool = || { asked.set(asked.get() + 1); true };
    assert_eq!(live_slot_key(5000, pool, false, keys(None, None, k(6), k(7))), k(7));
    assert_eq!(asked.get(), 1);
}

fn texture_facts() -> ViewFacts {
    ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, counter: None, texture: None, is_uav: false }
}

#[test]
fn a_deferred_slot_takes_the_view_installed_at_its_physical_slot() {
    use crate::backend::metal_submit_plan::unique_deferred;
    // Command A deferred a placed texture view (handle 64) at physical
    // slot 7 of heap 9; command B, later in the submission, a buffer
    // view (handle 99) at the same slot. The boundary installs B's last.
    let a = [DeferredSlot { heap: 9, index: 7, handle: 64, twin: None }];
    let b = [DeferredSlot { heap: 9, index: 7, handle: 99, twin: None }];
    let installed = unique_deferred(a.iter().chain(&b).copied());
    assert_eq!(installed.writes.len(), 1);
    let buffer = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: None, texture: None, is_uav: false };
    // Each record's entry (`gpu_va`, `metadata`) and view, as encoded.
    let made = |handle: u64| match handle {
        64 => ((0u64, 3u64 << 32), texture_facts()),
        99 => ((5000, 64), buffer),
        _ => unreachable!(),
    };
    // The live probe of a deferred slot: the entry and view of the
    // record last installed at its physical slot, read together.
    let probe = |slot: &DeferredSlot| {
        let at = installed.destinations.get(&(slot.heap, slot.twin.unwrap_or(slot.index))).copied().unwrap();
        made(installed.writes[at].handle)
    };
    let mut dispatch_a = DispatchAccess::default();
    for slot in unresolved_deferred(&a, Some(9), &[]) {
        let ((gpu_va, metadata), live) = probe(slot);
        dispatch_a.probed(gpu_va, metadata, Some(&live), || Some(made(slot.handle).1), &BindingAccess::Read);
    }
    // B's buffer bytes are A's access: never dropped as a texture read.
    assert!(!dispatch_a.unknown() && !dispatch_a.texture_read);
    assert_eq!(dispatch_a.accesses.len(), 1);
    let writer = dispatch(&[(5000, 64, true)]);
    assert_eq!(sequence(&[("a", dispatch_a.clone()), ("w", writer.clone())]), [First, Barrier]);
    let mut title_writer = DispatchAccess::default();
    title_writer.write((9000, 64), (0x1000, 64));
    assert_eq!(sequence(&[("a", dispatch_a), ("w", title_writer)]), [First, Barrier]);
    // A's own texture facts over B's buffer entry: never a silent
    // texture read; unknown.
    let mut stale = DispatchAccess::default();
    stale.slot(5000, 64, Some(&texture_facts()), &BindingAccess::Read);
    assert!(stale.unknown() && stale.marked(Unknown::TextureOverBuffer));
    assert!(!stale.texture_read && stale.accesses.is_empty());
    assert_eq!(sequence(&[("s", stale), ("w", writer)]), [First, Barrier]);
    // A twin names its physical slot by the twin.
    let twin_a = [DeferredSlot { twin: Some(40), ..a[0] }];
    let twin_b = [DeferredSlot { index: 3, twin: Some(40), ..b[0] }];
    let installed = unique_deferred(twin_a.iter().chain(&twin_b).copied());
    assert_eq!(installed.writes.len(), 1);
    assert_eq!(installed.writes[installed.destinations[&(9, 40)]].handle, 99);
}

#[test]
fn a_keyless_null_entry_at_a_deferred_slot_stays_unknown() {
    // A refused or invalid placed view leaves a NULL entry with no
    // record key at the physical slot; this command's own view there
    // refines the reason alone.
    let refused_buffer = ViewFacts { class: ViewClass::Buffer, title: TitleRange::Range(0x1000, 64), counter: None, texture: None, is_uav: false };
    let null_view = ViewFacts { class: ViewClass::NoResource, title: TitleRange::Null, counter: None, texture: None, is_uav: false };
    let cases = [
        (Some(texture_facts()), Unknown::NoViewFacts),
        (Some(null_view), Unknown::NoViewFacts),
        (None, Unknown::NoViewFacts),
        (Some(refused_buffer), Unknown::NullEntry),
    ];
    for (own, why) in cases {
        for access in &[BindingAccess::Read, BindingAccess::Write] {
            for metadata in [0, TYPED_BUFFER] {
                let mut probed = DispatchAccess::default();
                probed.probed(0, metadata, None, || own, access);
                assert!(probed.unknown() && probed.marked(why), "{own:?} {metadata:#x}");
                assert!(!probed.texture_read && probed.accesses.is_empty());
            }
        }
    }
    // A keyed entry, or a keyless one at a GPU address, never reads
    // the command's own view.
    let own = || -> Option<ViewFacts> { panic!("own view read for a keyed or non-NULL entry") };
    let mut keyed = DispatchAccess::default();
    keyed.probed(5000, 64, Some(&refused_buffer), own, &BindingAccess::Read);
    assert!(!keyed.unknown() && keyed.accesses.len() == 1);
    let mut keyless = DispatchAccess::default();
    keyless.probed(5000, 64, None, own, &BindingAccess::Read);
    assert!(keyless.unknown() && keyless.marked(Unknown::NoViewFacts));
}

#[test]
fn a_texture_at_min_lod_zero_is_a_texture_read_not_a_null_entry() {
    // `DescriptorEntry::texture(91, 0.0, 3)`: no GPU address and a
    // min-LOD clamp of 0.0 in the size field, as a NULL entry has; only
    // its view id (never read by the planner) tells it from one.
    let (gpu_va, texture_view_id, metadata) = (0u64, 91u64, u64::from(0f32.to_bits()) | 3 << 32);
    #[cfg(windows)]
    assert_eq!(
        victory_metal::ir::DescriptorEntry::texture(texture_view_id, 0.0, 3),
        victory_metal::ir::DescriptorEntry { gpu_va, texture_view_id, metadata },
    );
    assert_ne!(texture_view_id, 0);
    for metadata in [metadata, 0] {
        assert_eq!(metadata & 0xffff_ffff, 0);
        // Its live key names the texture view: a texture read.
        let mut read = DispatchAccess::default();
        read.probed(gpu_va, metadata, Some(&texture_facts()), || panic!("own view read for a keyed entry"), &BindingAccess::Read);
        assert!(!read.unknown() && read.why == 0, "{metadata:#x}");
        assert!(read.texture_read && read.accesses.is_empty());
        assert_eq!(sequence(&[("t", read.clone()), ("t", read.clone())]), [First, Concurrent]);
        assert_eq!(sequence(&[("t", read), ("w", textures(false, true))]), [First, Barrier]);
    }
}

#[test]
fn a_deferred_sampler_with_a_null_entry_stays_unknown() {
    let sampler_facts = ViewFacts { class: ViewClass::Sampler, title: TitleRange::Null, counter: None, texture: None, is_uav: false };
    let (null_va, null_meta) = (0u64, 0u64);
    #[cfg(windows)]
    assert_eq!(
        victory_metal::ir::DescriptorEntry::NULL,
        victory_metal::ir::DescriptorEntry { gpu_va: null_va, texture_view_id: 0, metadata: null_meta },
    );
    // Failed Metal sampler creation installs DescriptorEntry::NULL even
    // though the command's handle still names a sampler record. The probe
    // must return no live view so the dispatch stays fenced as unknown.
    let live = deferred_sampler_view(null_va, || -> Option<ViewFacts> {
        panic!("sampler handle consulted for a physical NULL entry")
    });
    assert!(live.is_none());
    let mut failed = DispatchAccess::default();
    failed.probed(null_va, null_meta, live.as_ref(), || Some(sampler_facts), &BindingAccess::Read);
    assert!(failed.unknown() && failed.marked(Unknown::NoViewFacts));
    let other = dispatch(&[(100, 16, false)]);
    assert_eq!(sequence(&[("ok", other.clone()), ("null_sampler", failed)]), [First, Barrier]);

    // A live sampler entry (nonzero GPU resource id) reads its handle and
    // stays known so independent dispatches can share a wave.
    let (valid_va, valid_meta) = (42u64, u64::from(0.5f32.to_bits()));
    #[cfg(windows)]
    assert_eq!(
        victory_metal::ir::DescriptorEntry::sampler(valid_va, 0.5),
        victory_metal::ir::DescriptorEntry { gpu_va: valid_va, texture_view_id: 0, metadata: valid_meta },
    );
    let live = deferred_sampler_view(valid_va, || Some(sampler_facts));
    assert_eq!(live, Some(sampler_facts));
    let mut ok = DispatchAccess::default();
    ok.probed(valid_va, valid_meta, live.as_ref(), || panic!("own view read for a live sampler"), &BindingAccess::Read);
    assert!(!ok.unknown() && ok.why == 0);
    assert_eq!(sequence(&[("a", other), ("b", ok)]), [First, Concurrent]);
}

// `VICTORY_METAL_CCS_PRECISE_HAZARDS` (W12-26): textures by subresource.

/// A view of resource `resource` (its memory at `0x1000_0000 *
/// resource`) over levels `mips` and slices `slices`.
fn extent(resource: u64, mips: (u32, u32), slices: (u32, u32)) -> TextureExtent {
    TextureExtent { backing: 0x1000_0000 * resource, resource, mips, slices }
}

/// A dispatch reaching each of `uses` (extent, written) by a slot.
fn subresources(uses: &[(TextureExtent, bool)]) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for &(extent, write) in uses {
        access.texture(Some(Some(extent)), if write { &BindingAccess::Write } else { &BindingAccess::Read });
    }
    access
}

#[test]
fn texture_extents_meet_by_resource_levels_and_slices() {
    let x = |mips, slices| extent(1, mips, slices);
    assert!(x((0, 1), (0, 1)).overlaps(&x((0, 1), (0, 1))));
    assert!(!x((0, 1), (0, 1)).overlaps(&x((1, 2), (0, 1))), "another level");
    assert!(!x((0, 1), (0, 1)).overlaps(&x((0, 1), (1, 2))), "another slice");
    assert!(!x((0, 2), (0, 1)).overlaps(&x((2, 3), (0, 1))), "spans are half-open");
    assert!(x(ALL, ALL).overlaps(&x((5, 6), (3, 4))));
    assert!(x((2, u32::MAX), (0, 1)).overlaps(&x((7, 8), (0, 1))));
    // Another texture: never.
    assert!(!x(ALL, ALL).overlaps(&extent(2, ALL, ALL)));
    // Another resource over the same memory (an alias): wholly,
    // whatever the spans say.
    let alias = TextureExtent { resource: 9, ..x((3, 4), (0, 1)) };
    assert!(alias.overlaps(&x((0, 1), (1, 2))) && x((0, 1), (1, 2)).overlaps(&alias));
    // Null views share the null textures, and no title texture.
    assert!(TextureExtent::NULL.overlaps(&TextureExtent::NULL));
    assert!(!TextureExtent::NULL.overlaps(&x(ALL, ALL)));
}

#[test]
fn a_dependent_mip_chain_stays_in_order() {
    // Mip generation reads level n and writes n + 1; BC compression
    // then reads the last level written and writes a buffer.
    let x = |mip: u32| extent(1, (mip, mip + 1), (0, 1));
    let downsample = |from: u32| subresources(&[(x(from), false), (x(from + 1), true)]);
    let mut compress = subresources(&[(x(2), false)]);
    compress.write((0x9000, 256), (0x9000, 256));
    assert_eq!(sequence(&[("mip1", downsample(0)), ("mip2", downsample(1)), ("bc", compress)]), [First, Barrier, Barrier]);
    assert_eq!(downsample(0).conflict(&downsample(1)), Some(Conflict::Texture));
    // RAW, WAR and WAW on one level.
    for (wave, next) in [(true, false), (false, true), (true, true)] {
        assert_eq!(sequence(&[("a", subresources(&[(x(1), wave)])), ("b", subresources(&[(x(1), next)]))]), [First, Barrier], "{wave} {next}");
    }
    // A view of every level from 0 after a write of level 3.
    let all = subresources(&[(extent(1, (0, u32::MAX), (0, 1)), false)]);
    assert_eq!(sequence(&[("w", subresources(&[(x(3), true)])), ("r", all)]), [First, Barrier]);
}

#[test]
fn independent_textures_and_disjoint_subresources_share_a_wave() {
    let chain = |resource: u64, slice: u32| subresources(&[
        (extent(resource, (0, 1), (slice, slice + 1)), false),
        (extent(resource, (1, 2), (slice, slice + 1)), true),
    ]);
    // Level 1 of two textures, then level 1 of another slice of the first.
    assert_eq!(sequence(&[("x", chain(1, 0)), ("y", chain(2, 0)), ("x1", chain(1, 1))]), [First, Concurrent, Concurrent]);
    assert_eq!(chain(1, 0).conflict(&chain(2, 0)), None);
    // Reads of one level beside a write of another.
    let level = |mip: u32, write| subresources(&[(extent(1, (mip, mip + 1), ALL), write)]);
    assert_eq!(sequence(&[("r0", level(0, false)), ("w1", level(1, true)), ("r0b", level(0, false))]), [First, Concurrent, Concurrent]);
    // BC compression of one texture beside mip generation of another.
    let mut compress = subresources(&[(extent(3, (0, 1), (0, 1)), false)]);
    compress.write((0x9000, 256), (0x9000, 256));
    assert_eq!(sequence(&[("mips", chain(1, 0)), ("bc", compress)]), [First, Concurrent]);
}

/// The white frames of unrestricted concurrency (`5e436c09`): the
/// exposure histogram consumed a luminance write still running.
#[test]
fn an_exposure_histogram_chain_stays_in_order() {
    let luminance = |mips| extent(3, mips, (0, 1));
    let write = subresources(&[(luminance((0, 1)), true)]);
    // The histogram reads every level and writes its bins.
    let mut histogram = subresources(&[(luminance(ALL), false)]);
    histogram.write((0x7000, 1024), (0x7000, 1024));
    let mut exposure = dispatch(&[(0x7000, 1024, false)]);
    exposure.write((0x7800, 16), (0x7800, 16));
    assert_eq!(sequence(&[("lum", write.clone()), ("hist", histogram.clone()), ("exposure", exposure)]), [First, Barrier, Barrier]);
    assert_eq!(write.conflict(&histogram), Some(Conflict::Texture));
    // Through an alias of the luminance memory, the same.
    let alias = subresources(&[(TextureExtent { resource: 30, ..luminance((4, 5)) }, false)]);
    assert_eq!(sequence(&[("lum", write), ("alias", alias)]), [First, Barrier]);
}

#[test]
fn aliased_views_of_one_memory_meet_wholly() {
    // A view placed over a target's memory in another format: two
    // resources, one host texture, numbered as each resource is.
    let target = extent(4, (2, 3), (0, 1));
    let alias = TextureExtent { resource: 40, mips: (0, 1), ..target };
    assert_eq!(sequence(&[("write", subresources(&[(target, true)])), ("read", subresources(&[(alias, false)]))]), [First, Barrier]);
    assert_eq!(sequence(&[("write", subresources(&[(alias, true)])), ("read", subresources(&[(target, false)]))]), [First, Barrier]);
    // Reads of either still share a wave.
    assert_eq!(sequence(&[("a", subresources(&[(target, false)])), ("b", subresources(&[(alias, false)]))]), [First, Concurrent]);
}

#[test]
fn unnamed_textures_still_take_any_texture() {
    let named = |write| subresources(&[(extent(1, (0, 1), (0, 1)), write)]);
    // An image store no slot names, or a written view whose
    // subresources cannot be named, writes any texture.
    assert_eq!(sequence(&[("named_read", named(false)), ("any_write", textures(false, true))]), [First, Barrier]);
    assert_eq!(sequence(&[("any_write", textures(false, true)), ("named_read", named(false))]), [First, Barrier]);
    // An unnamed read meets any named write, never a named read.
    assert_eq!(sequence(&[("any_read", textures(true, false)), ("named_write", named(true))]), [First, Barrier]);
    assert_eq!(sequence(&[("named_write", named(true)), ("any_read", textures(true, false))]), [First, Barrier]);
    assert_eq!(sequence(&[("any_read", textures(true, false)), ("named_read", named(false))]), [First, Concurrent]);
    // A wave keeps what each of its dispatches named.
    let wave = with(named(true), &textures(true, false));
    assert!(wave.texture_conflict(&named(false)) && wave.textures.len() == 1);
    let mut cleared = HazardWave::default();
    cleared.record(&named(true));
    assert_eq!(cleared.record(&named(true)), Barrier);
    assert!(cleared.accesses.textures.len() == 1 && cleared.accesses.textures[0].write);
    // Without named textures, R1 as before.
    assert!(textures(true, false).texture_conflict(&textures(false, true)));
    assert!(textures(false, true).texture_conflict(&textures(true, false)));
    assert!(!textures(true, false).texture_conflict(&textures(true, false)));
}

#[test]
fn texture_slots_take_what_the_shader_does_through_them() {
    let facts = |texture| ViewFacts { class: ViewClass::Texture, title: TitleRange::Unknown, counter: None, texture, is_uav: false };
    let x = extent(1, (0, 1), (0, 1));
    // Without the switch: R1, a read whatever the slot's use.
    let mut coarse = DispatchAccess::default();
    coarse.slot(0, 0, Some(&facts(None)), &BindingAccess::Write);
    assert!(coarse.texture_read && !coarse.texture_write && coarse.textures.is_empty());
    // With it: the extent, read or written as the slot is used, one
    // entry per extent.
    let mut precise = DispatchAccess::default();
    precise.slot(0, 0, Some(&facts(Some(Some(x)))), &BindingAccess::Read);
    assert_eq!(precise.textures, [TextureUse { extent: x, write: false }]);
    let atomic = BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(Add)));
    precise.slot(0, 0, Some(&facts(Some(Some(x)))), &atomic);
    assert_eq!(precise.textures, [TextureUse { extent: x, write: true }]);
    assert!(!precise.texture_read && !precise.texture_write && !precise.unknown());
    // Subresources that cannot be named: any texture.
    let mut any = DispatchAccess::default();
    any.slot(0, 0, Some(&facts(Some(None))), &BindingAccess::Write);
    assert!(any.texture_write && !any.texture_read && any.textures.is_empty());
    let mut any = DispatchAccess::default();
    any.slot(0, 0, Some(&facts(Some(None))), &BindingAccess::Read);
    assert!(any.texture_read && !any.texture_write);
    // A null view reaches the null textures.
    let null = ViewFacts { class: ViewClass::NoResource, title: TitleRange::Null, counter: None, texture: Some(Some(TextureExtent::NULL)), is_uav: false };
    let mut reads_null = DispatchAccess::default();
    reads_null.slot(0, 0, Some(&null), &BindingAccess::Read);
    assert_eq!(reads_null.textures, [TextureUse { extent: TextureExtent::NULL, write: false }]);
    // A texture view over a buffer entry stays unknown.
    let mut over = DispatchAccess::default();
    over.slot(0x5000, 64, Some(&facts(Some(Some(x)))), &BindingAccess::Read);
    assert!(over.unknown() && over.marked(Unknown::TextureOverBuffer) && over.textures.is_empty());
}

#[test]
fn texture_views_name_the_levels_and_slices_the_host_view_reaches() {
    // D3D12_RESOURCE_DIMENSION_TEXTURE2D.
    const T2D: u32 = 3;
    let shape = |dimension: u32, mips: u16, layers: u16, samples: u32| {
        move |_: usize| Some(TextureShape { memory: 0x4000_0000, dimension, mips, layers, samples })
    };
    let srv = |words: [u32; 10]| View::Shader(7, Some(words));
    let uav = |words: [u32; 10]| View::Unordered(7, 0, Some(words));
    let spans = |e: Option<TextureExtent>| e.map(|e| (e.mips, e.slices));
    // SRV 2D: three levels from 2; every level from 2 (MipLevels -1).
    assert_eq!(spans(texture_extent(&srv([28, 4, 0x1688, 0, 2, 3, 0, 0, 0, 0]), shape(T2D, 8, 1, 1))), Some(((2, 5), (0, 1))));
    assert_eq!(spans(texture_extent(&srv([28, 4, 0x1688, 0, 2, u32::MAX, 0, 0, 0, 0]), shape(T2D, 8, 1, 1))), Some(((2, u32::MAX), (0, 1))));
    // SRV 2D array: slices 1..3; cube array: cube 1, faces 6..12.
    assert_eq!(spans(texture_extent(&srv([28, 5, 0x1688, 0, 0, 1, 1, 2, 0, 0]), shape(T2D, 4, 6, 1))), Some(((0, 1), (1, 3))));
    assert_eq!(spans(texture_extent(&srv([28, 10, 0x1688, 0, 0, 1, 6, 1, 0, 0]), shape(T2D, 1, 12, 1))), Some(((0, 1), (6, 12))));
    // UAV 2D: level 3; UAV 2D array: level 1, slices 2..4.
    assert_eq!(spans(texture_extent(&uav([28, 4, 3, 0, 0, 0, 0, 0, 0, 0]), shape(T2D, 8, 1, 1))), Some(((3, 4), (0, 1))));
    assert_eq!(spans(texture_extent(&uav([28, 5, 1, 2, 2, 0, 0, 0, 0, 0]), shape(T2D, 8, 6, 1))), Some(((1, 2), (2, 4))));
    // A volume level holds all its depth, whatever FirstWSlice says.
    assert_eq!(spans(texture_extent(&uav([28, 8, 0, 5, 1, 0, 0, 0, 0, 0]), shape(4, 3, 16, 1))), Some(((0, 1), (0, 1))));
    // A first level or slice past the texture's: the host clamps it onto
    // the last, so every one.
    assert_eq!(spans(texture_extent(&uav([28, 4, 8, 0, 0, 0, 0, 0, 0, 0]), shape(T2D, 8, 1, 1))), Some((ALL, (0, 1))));
    assert_eq!(spans(texture_extent(&srv([28, 5, 0x1688, 0, 0, 1, 6, 1, 0, 0]), shape(T2D, 1, 6, 1))), Some(((0, 1), ALL)));
    // A multisampled array is one host slice.
    assert_eq!(spans(texture_extent(&uav([28, 5, 0, 1, 1, 0, 0, 0, 0, 0]), shape(T2D, 1, 4, 4))), Some(((0, 1), ALL)));
    // No description: the whole texture. One the host makes no view
    // of (a multisampled array SRV, a buffer view): every subresource.
    assert_eq!(spans(texture_extent(&View::Shader(7, None), shape(T2D, 8, 6, 1))), Some((ALL, ALL)));
    assert_eq!(spans(texture_extent(&srv([28, 7, 0x1688, 0, 0, 1, 0, 2, 0, 0]), shape(T2D, 1, 2, 4))), Some((ALL, ALL)));
    assert_eq!(spans(texture_extent(&uav([28, 1, 0, 0, 0, 0, 0, 0, 0, 0]), shape(T2D, 1, 1, 1))), Some((ALL, ALL)));
    // The backing is the resource's memory.
    let e = texture_extent(&srv([28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]), shape(T2D, 1, 1, 1)).unwrap();
    assert_eq!((e.backing, e.resource), (0x4000_0000, 7));
    // Null views; placed views, resources with no memory or no texture:
    // not named (any texture).
    assert_eq!(texture_extent(&View::Shader(0, None), |_| panic!("a null view names no resource")), Some(TextureExtent::NULL));
    assert_eq!(texture_extent(&View::Unordered(0, 0, None), |_| panic!("a null view names no resource")), Some(TextureExtent::NULL));
    let placed = View::Placed(false, [0; 14], [0; 16]);
    assert_eq!(texture_extent(&placed, |_| panic!("a placed view names no resource")), None);
    assert_eq!(texture_extent(&View::Shader(7, None), |_| None), None);
    let no_memory = TextureShape { memory: 0, dimension: T2D, mips: 1, layers: 1, samples: 1 };
    assert_eq!(texture_extent(&View::Shader(7, None), |_| Some(no_memory)), None);
}

/// W12-26 P1: a dispatch whose heap reads do not resolve from root
/// state (a per-lane or heap index: `heap_unresolved`) has no exact
/// slot list, so its constant window's root is not listed either
/// (`const_window`): it stays unknown and fenced on both sides, named
/// textures or not. A window whose slot the exact list names is known.
#[test]
fn unresolved_heap_reads_and_their_windows_stay_fenced() {
    let stage = windows(&[window(8, 0, Some(40))]);
    let mut unresolved = subresources(&[(extent(1, (0, 1), (0, 1)), false)]);
    if let Some(why) = window_root(&stage, 8, Some(VIEW_HEAP), None) {
        unresolved.mark(why);
    }
    unresolved.mark(no_heap_slots_reason(Some(&None), &[]));
    assert!(unresolved.marked(Unknown::ConstWindow) && unresolved.marked(Unknown::HeapUnresolved));
    let other = subresources(&[(extent(2, (0, 1), (0, 1)), false)]);
    assert_eq!(sequence(&[("other", other.clone()), ("unresolved", unresolved.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("unresolved", unresolved), ("other", other)]), [First, Barrier]);
    assert_eq!(window_root(&stage, 8, Some(VIEW_HEAP), Some(&[40][..])), None);
}

// `VICTORY_METAL_CCS_EXTENDED` (W12-72).

/// What [`collect`]'s E2 path makes of a binding-slot list: the
/// listed buffer accesses, and any texture read for the heap image
/// reads no binding names.
fn bindings_read(ranges: &[(u64, u64, bool)]) -> DispatchAccess {
    DispatchAccess { texture_read: true, bindings_read: true, ..dispatch(ranges) }
}

/// R2 on the particle shape (`UpdateParticles` / `Collision`): no-return
/// atomics of one op commute, with no barrier; a returning atomic
/// (`DrawBatch`'s append: a write in the summary), another op, or a load
/// or store of the same bytes is always ordered.
#[test]
fn no_return_atomics_of_one_op_commute_and_nothing_else_does() {
    let (add, max) = (uniform(Add), uniform(UMax));
    assert_eq!(sequence(&[("u", atomic(100, 16, &add)), ("c", atomic(104, 4, &add)), ("u", atomic(100, 16, &add))]),
        [First, Concurrent, Concurrent]);
    assert_eq!(sequence(&[("u", atomic(100, 16, &max)), ("c", atomic(100, 16, &max))]), [First, Concurrent]);
    // Another op on the same bytes.
    assert_eq!(sequence(&[("u", atomic(100, 16, &add)), ("c", atomic(100, 16, &max))]), [First, Barrier]);
    // A returning append is a write: ordered both ways.
    let append = dispatch(&[(100, 4, true)]);
    assert_eq!(sequence(&[("u", atomic(100, 16, &add)), ("d", append.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("d", append.clone()), ("u", atomic(100, 16, &add))]), [First, Barrier]);
    assert_eq!(sequence(&[("d", append.clone()), ("d", append)]), [First, Barrier]);
    // A read of the atomic bytes, on either side, and a dispatch that
    // both reads and takes the atomic.
    let read = dispatch(&[(108, 4, false)]);
    assert_eq!(sequence(&[("u", atomic(100, 16, &add)), ("r", read.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("r", read.clone()), ("u", atomic(100, 16, &add))]), [First, Barrier]);
    let mixed = with(atomic(100, 16, &add), &read);
    assert_eq!(sequence(&[("u", atomic(100, 16, &add)), ("m", mixed.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("m", mixed), ("u", atomic(100, 16, &add))]), [First, Barrier]);
    // Disjoint bytes of any kind share the wave.
    assert_eq!(sequence(&[("u", atomic(100, 16, &add)), ("r", dispatch(&[(116, 4, false)]))]), [First, Concurrent]);
}

/// E3: a slot two listed bindings reach with the same atomic map stays
/// that atomic under the switch, and commutes with another dispatch's
/// same atomics; off, or with another map or an unlisted use besides,
/// it is a write.
#[test]
fn e3_same_map_bindings_on_one_slot_stay_atomic_only_under_the_switch() {
    let add = BindingAccess::Atomic(uniform(Add));
    let max = BindingAccess::Atomic(uniform(UMax));
    let uses = |slots: Vec<(u32, BindingAccess)>, unlisted| SlotAccess { heap: VIEW_HEAP, slots, unlisted, raw_write: false, index: Default::default() };
    let two = uses(vec![(17, add.clone()), (17, add.clone())], BindingAccess::Write);
    assert_eq!(slot_use(Some(&two), 17, 2, 0, false), BindingAccess::Write);
    assert_eq!(slot_use(Some(&two), 17, 2, 0, true), add);
    // An unlisted use besides (reached once more), a window's read.
    assert_eq!(slot_use(Some(&two), 17, 3, 0, true), BindingAccess::Write);
    assert_eq!(slot_use(Some(&two), 17, 3, 1, true), BindingAccess::Write);
    // Two maps, or an atomic beside a load.
    let ops = uses(vec![(17, add.clone()), (17, max)], BindingAccess::Read);
    assert_eq!(slot_use(Some(&ops), 17, 2, 0, true), BindingAccess::Write);
    let load = uses(vec![(17, add.clone()), (17, BindingAccess::Read)], BindingAccess::Read);
    assert_eq!(slot_use(Some(&load), 17, 2, 0, true), BindingAccess::Write);
    // Fields maps: equal ones only.
    let fields = BindingAccess::Atomic(bounds());
    let same = uses(vec![(17, fields.clone()), (17, fields.clone())], BindingAccess::Write);
    assert_eq!(slot_use(Some(&same), 17, 2, 0, true), fields);
    // In the planner: the E3 slot commutes with the same op, a write never.
    let mut e3 = DispatchAccess::default();
    e3.view((100, 64), (100, 64), &slot_use(Some(&two), 17, 2, 0, true), true);
    let mut off = DispatchAccess::default();
    off.view((100, 64), (100, 64), &slot_use(Some(&two), 17, 2, 0, false), true);
    assert_eq!(sequence(&[("a", e3.clone()), ("b", atomic(100, 64, &uniform(Add)))]), [First, Concurrent]);
    assert_eq!(sequence(&[("a", off), ("b", atomic(100, 64, &uniform(Add)))]), [First, Barrier]);
    // A typed entry never takes an atomic.
    let mut typed = DispatchAccess::default();
    typed.view((100, 64), (100, 64), &add, false);
    assert_eq!(sequence(&[("a", typed), ("b", e3)]), [First, Barrier]);
}

/// E2: the binding slots stand in for the exact list in the planner's
/// scope only when the summary proves they list every buffer access.
#[test]
fn e2_binding_slots_list_a_full_collect_only_when_reads_are_listed() {
    use Scope::{All, Writes};
    let bindings = [7u32, 12];
    assert_eq!(slot_list(All, None, Some(&bindings[..]), true, || Unknown::HeapUnresolved), Ok(SlotList::Bindings(&bindings[..])));
    assert_eq!(slot_list(All, None, Some(&bindings[..]), false, || Unknown::HeapUnresolved), Err(Unknown::HeapUnresolved));
    assert_eq!(slot_list(All, None, None, true, || Unknown::HeapUnresolved), Err(Unknown::HeapUnresolved));
    assert_eq!(slot_list(Writes, None, Some(&bindings[..]), true, || Unknown::HeapUnresolved), Ok(SlotList::Bindings(&bindings[..])));
    for why in [Unknown::NoHeapSlots, Unknown::HeapIndexed] {
        assert_eq!(slot_list(All, None, Some(&bindings[..]), true, || why), Err(why));
    }
    // Who may list reads: the switch, a non-ray-resolve program, and a
    // summary with every buffer access named.
    let named = AccessSummary::default();
    assert!(reads_listed(true, false, Some(&named)));
    assert!(!reads_listed(false, false, Some(&named)));
    assert!(!reads_listed(true, true, Some(&named)));
    assert!(!reads_listed(true, false, None));
    for unnamed in [
        AccessSummary { unnamed_buffer: true, ..AccessSummary::default() },
        AccessSummary { unnamed_write: true, ..AccessSummary::default() },
        AccessSummary { raw_write: true, ..AccessSummary::default() },
    ] {
        assert!(!reads_listed(true, false, Some(&unnamed)), "{unnamed:?}");
    }
}

/// The `ccs_unknown_*` split of `heap_unresolved` under the switch, by
/// what the summary says; off, and for any other reason, unchanged.
#[test]
fn extended_reasons_split_heap_unresolved_only_under_the_switch() {
    let buffer = AccessSummary { unnamed_buffer: true, ..AccessSummary::default() };
    let write = AccessSummary { unnamed_write: true, unnamed_buffer: true, ..AccessSummary::default() };
    let named = AccessSummary::default();
    for s in [Some(&buffer), Some(&write), Some(&named), None] {
        assert_eq!(extended_reason(Unknown::HeapUnresolved, false, s), Unknown::HeapUnresolved);
        assert_eq!(extended_reason(Unknown::NoHeapSlots, true, s), Unknown::NoHeapSlots);
        assert_eq!(extended_reason(Unknown::HeapIndexed, true, s), Unknown::HeapIndexed);
    }
    assert_eq!(extended_reason(Unknown::HeapUnresolved, true, Some(&buffer)), Unknown::HeapBuffer);
    assert_eq!(extended_reason(Unknown::HeapUnresolved, true, Some(&write)), Unknown::HeapUnnamedWrite);
    assert_eq!(extended_reason(Unknown::HeapUnresolved, true, Some(&named)), Unknown::HeapBindingUnnamed);
    assert_eq!(extended_reason(Unknown::HeapUnresolved, true, None), Unknown::HeapBindingUnnamed);
    // The new reasons count in the line by their keys.
    let mut counts = [0; Unknown::COUNT];
    counts[Unknown::HeapBuffer as usize] = 3;
    counts[Unknown::HeapUnnamedWrite as usize] = 2;
    counts[Unknown::HeapBindingUnnamed as usize] = 1;
    assert_eq!(unknown_line(9, 6, &counts),
        "ccs_hazard_planned=9 ccs_hazard_unknown=6 ccs_hazard_unknown_why=heap_buffer:3,heap_unnamed_write:2,heap_binding_unnamed:1");
    assert_eq!(Unknown::ALL.len(), Unknown::COUNT);
    assert!(Unknown::ALL.iter().enumerate().all(|(i, why)| *why as usize == i));
    assert!(Unknown::COUNT <= 32, "one bit each in a u32");
}

/// E2 in the planner: a dispatch listed through its binding slots runs
/// beside disjoint buffer work, and is ordered against an overlapping
/// write or read, and against any texture writer (its heap image reads
/// name no texture).
#[test]
fn e2_disjoint_binding_slot_dispatches_share_a_wave_and_overlaps_fence() {
    // Light-mask shape: each dispatch reads its inputs and writes its
    // own mask, disjoint from the other's.
    let a = bindings_read(&[(0x1000, 256, false), (0x2000, 256, true)]);
    let b = bindings_read(&[(0x1000, 256, false), (0x3000, 256, true)]);
    assert_eq!(sequence(&[("a", a.clone()), ("b", b.clone())]), [First, Concurrent]);
    // The next one reads what `a` wrote (RAW), or writes what `a` reads (WAR).
    let raw = bindings_read(&[(0x2080, 16, false), (0x4000, 256, true)]);
    let war = bindings_read(&[(0x1000, 4, true)]);
    assert_eq!(sequence(&[("a", a.clone()), ("raw", raw)]), [First, Barrier]);
    assert_eq!(sequence(&[("a", a.clone()), ("war", war)]), [First, Barrier]);
    // WAW on the mask.
    assert_eq!(sequence(&[("a", a.clone()), ("a", a.clone())]), [First, Barrier]);
    // Any texture writer, on either side.
    let writer = with(textures(false, true), &dispatch(&[(0x5000, 16, true)]));
    assert_eq!(sequence(&[("a", a.clone()), ("w", writer.clone())]), [First, Barrier]);
    assert_eq!(sequence(&[("w", writer), ("a", a.clone())]), [First, Barrier]);
    // An unknown neighbour stays apart; a barrier resets the wave.
    let mut unknown = DispatchAccess::default();
    unknown.mark(Unknown::HeapBuffer);
    assert_eq!(sequence(&[("a", a.clone()), ("u", unknown.clone()), ("b", b.clone())]), [First, Barrier, Barrier]);
    assert_eq!(sequence(&[("u", unknown), ("a", a), ("b", b)]), [First, Barrier, Concurrent]);
}

/// Off (the default): what E2 would list stays unknown with the very
/// reason it had, and an unknown dispatch is fenced on both sides, as
/// before the switch.
#[test]
fn extended_off_keeps_the_baseline_decisions() {
    let bindings = [7u32];
    let listed = reads_listed(false, false, Some(&AccessSummary::default()));
    assert!(!listed);
    let why = slot_list(Scope::All, None, Some(&bindings[..]), listed, || Unknown::HeapUnresolved).unwrap_err();
    let why = extended_reason(why, false, Some(&AccessSummary::default()));
    assert_eq!(why, Unknown::HeapUnresolved);
    let mut unresolved = DispatchAccess::default();
    unresolved.mark(why);
    let other = dispatch(&[(0x9000, 4, true)]);
    assert_eq!(sequence(&[("o", other.clone()), ("u", unresolved.clone()), ("o", other)]), [First, Barrier, Barrier]);
    assert!(!ccs_extended_enabled_for_test(None) && !ccs_extended_enabled_for_test(Some("0")));
    assert!(ccs_extended_enabled_for_test(Some("1")) && ccs_extended_enabled_for_test(Some(" ON ")));
}

fn ccs_extended_enabled_for_test(value: Option<&str>) -> bool {
    parse_opt_in(value)
}

// ---- VICTORY_METAL_RT_RESOLVE_BATCH (W12-104, W12-104b). Each test below
// replays a model of `formal/rt-resolve-batch-elision/verify_rt_batch.py`
// (Z3, `out/cex_s3_a2.json`; W12-104b adds Astra Max's counterexamples as
// `Astra*` scenarios) with its exact addresses: a mutation's
// counterexample must keep its barrier under the real rule, a witness
// must be reached.

/// Two ray-resolve shaders: the model's digests 0 and 1.
const RT_A: &str = "a5e1000000000000";
const RT_B: &str = "a5e1000000000001";

/// One access by (Metal address, title address, bytes, kind): `R`ead,
/// `W`rite (a plain store, [`Access::store_only`]), `M`ixed write (a load
/// and a store through one binding, or a returning atomic: never a plain
/// store), `A`tomic (`Add`), `I`ndirect argument read, `C`ounter.
fn rt_access(list: &[(u64, u64, u64, char)]) -> DispatchAccess {
    let mut access = DispatchAccess::default();
    for &(gpu, title, bytes, kind) in list {
        match kind {
            'R' => access.read((gpu, bytes), (title, bytes)),
            'W' => {
                access.store_probe = true;
                access.write((gpu, bytes), (title, bytes));
                access.store_probe = false;
            }
            'M' => access.write((gpu, bytes), (title, bytes)),
            'A' => access.atomic((gpu, bytes), (title, bytes), uniform(Add)),
            'I' => access.push_from(Origin::Indirect, (gpu, bytes), (title, bytes), Kind::Read),
            'C' => {
                access.counter = true;
                access.push_from(Origin::Counter, (title, 4), (title, 4), Kind::Write);
            }
            _ => unreachable!(),
        }
    }
    access
}

/// A ray-resolve dispatch of the RT wave, backed when every store is `unique`.
fn rt_qualified(mut access: DispatchAccess, unique: bool) -> DispatchAccess {
    access.qualify_rt(true, |_, _| unique);
    access
}

/// Any other dispatch of the RT wave, backed when every store is `unique`.
fn other(mut access: DispatchAccess, unique: bool) -> DispatchAccess {
    access.qualify_rt(false, |_, _| unique);
    access
}

/// The live wave of `1` (`for_head` of the RT head).
fn rt_wave() -> HazardWave {
    HazardWave { rt_batch: true, ..HazardWave::default() }
}

/// The shadow planner's dry wave (`dry_for_head`).
fn dry_wave() -> HazardWave {
    HazardWave { rt_batch: true, dry: true, ..HazardWave::default() }
}

/// Decisions of `steps` (shader, indirect, access), first records each.
fn rt_sequence(wave: &mut HazardWave, steps: &[(&str, bool, &DispatchAccess)]) -> Vec<WaveDecision> {
    steps.iter().map(|(hash, indirect, access)| wave.decide_shader(access, hash, *indirect, None).0).collect()
}

use WaveDecision::RtResolveBatchElided as Elided;

#[test]
fn rt_resolve_batch_switch_parses_and_digests_need_the_full_hash() {
    assert_eq!(RtResolveBatch::parse(None), RtResolveBatch::Off);
    for off in ["", "0", "on", "true", "2", "SHADOW"] {
        assert_eq!(RtResolveBatch::parse(Some(off)), RtResolveBatch::Off, "{off}");
    }
    assert_eq!(RtResolveBatch::parse(Some(" 1 ")), RtResolveBatch::On);
    assert_eq!(RtResolveBatch::parse(Some("shadow")), RtResolveBatch::Shadow);
    assert_eq!(shader_digest(RT_B), Some(0xa5e1_0000_0000_0001));
    assert_eq!(shader_digest("a5e1"), None);
    assert_eq!(shader_digest("a5e10000000000zz"), None);
    // The switch is unset in tests: no head takes it, live or dry.
    for head in [RT_RESOLVE_BATCH_HEAD, PARTICLE_HEAD] {
        assert!(!HazardWave::for_head(head).rt_resolve_batch_on(), "{head}");
        assert!(!HazardWave::dry_for_head(head).rt_resolve_batch_on(), "{head}");
    }
    // P2-1: only the RT head's wave collects through `resolve_slots`.
    assert!(HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true).rt_resolve_batch_on());
    assert!(HazardWave::of_head(&RT_RESOLVE_BATCH_HEAD.to_ascii_uppercase(), true).rt_resolve_batch_on());
    for head in [PARTICLE_HEAD, RT_A, "1f32b2302bce7ce4"] {
        assert!(!HazardWave::of_head(head, true).rt_resolve_batch_on(), "{head}");
    }
    assert!(HazardWave::dry_for_head(RT_RESOLVE_BATCH_HEAD).dry);
}

#[test]
fn rt_resolve_qualifies_only_known_counterless_sole_named_stores() {
    let write = rt_access(&[(0x1000, 0x8000, 64, 'W'), (0x2000, 0x9000, 64, 'R')]);
    assert!(rt_qualified(write.clone(), true).rt_backed && rt_qualified(write.clone(), true).rt_resolve);
    assert!(!rt_qualified(write.clone(), false).rt_backed);
    assert!(other(write.clone(), true).rt_backed && !other(write.clone(), true).rt_resolve);
    let mut unknown = write.clone();
    unknown.mark(Unknown::HeapBuffer);
    assert!(!rt_qualified(unknown, true).rt_backed);
    assert!(!rt_qualified(rt_access(&[(0, 0x41086, 4, 'C')]), true).rt_backed);
    // A read-only dispatch has no store to prove.
    assert!(rt_qualified(rt_access(&[(0x2000, 0x9000, 64, 'R')]), false).rt_backed);
    // E2 for a resolve: its full binding slots list a full collect.
    assert_eq!(slot_list(Scope::All, None, Some(&[3, 5][..]), true, || Unknown::HeapUnresolved), Ok(SlotList::Bindings(&[3, 5][..])));
}

/// P1-1: a plain store stays one only while every equal access merged
/// into it (in the dispatch or the wave) is one too; a counter never is.
#[test]
fn rt_store_only_is_kept_only_by_plain_stores() {
    let plain = rt_access(&[(0x4000, 0x4000, 64, 'W')]);
    assert!(plain.accesses[0].store_only);
    assert!(!rt_access(&[(0x4000, 0x4000, 64, 'M')]).accesses[0].store_only);
    let merged = rt_access(&[(0x4000, 0x4000, 64, 'W'), (0x4000, 0x4000, 64, 'M')]);
    assert_eq!(merged.accesses.len(), 1);
    assert!(!merged.accesses[0].store_only);
    assert!(!with(plain.clone(), &rt_access(&[(0x4000, 0x4000, 64, 'M')])).accesses[0].store_only);
    assert!(with(plain.clone(), &plain).accesses[0].store_only);
    let mut probe = DispatchAccess { store_probe: true, ..DispatchAccess::default() };
    probe.push_from(Origin::Counter, (0x10, 4), (0x10, 4), Kind::Write);
    probe.push_from(Origin::Root, (0x20, 4), (0x20, 4), Kind::Write);
    probe.read((0x30, 4), (0x30, 4));
    assert!(probe.accesses.iter().all(|access| !access.store_only));
}

/// `ReachChainOfThreeElided`: three resolves of one shader storing the
/// same view run as one wave; the encoder ends with a barrier and a
/// later reader of the view still waits for all of them.
#[test]
fn z3_witness_chain_of_same_view_stores_is_one_wave() {
    let store = rt_qualified(rt_access(&[(2011168731, 2228241, 175471, 'W')]), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &store), (RT_A, true, &store), (RT_A, true, &store)]), [First, Elided, Elided]);
    assert!(wave.batch_pending());
    let mut tally = EncoderHazards::default();
    tally.note(&store, Elided);
    assert_eq!((tally.concurrent, tally.rt_resolve_batch_elided, tally.barriers), (1, 1, 0));
    let reader = rt_qualified(rt_access(&[(2011168731 + 64, 2228241 + 64, 4, 'R')]), true);
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &reader)]), [Barrier]);
    assert!(!wave.batch_pending());
}

/// `ReachElide`: disjoint work joins first, then the same-view store
/// whose indirect arguments meet no store of the wave.
#[test]
fn z3_witness_elide_beside_disjoint_work_and_indirect_args() {
    let d0 = rt_qualified(rt_access(&[(3363829664, 2981097985, 4292, 'W')]), true);
    let d1 = rt_qualified(rt_access(&[(2147420174, 2180014743, 497240, 'W')]), true);
    let d2 = rt_qualified(rt_access(&[(3367325382, 2474102662, 896566, 'I'), (3363829664, 2981097985, 4292, 'W')]), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &d0), (RT_A, true, &d1), (RT_A, true, &d2)]), [First, Concurrent, Elided]);
}

/// `ReachElideWithBefore`: a backed texture writer before the batch
/// meets no access of the resolves, so the batch still elides.
#[test]
fn z3_witness_elide_after_unrelated_work_before_the_batch() {
    let d0 = other(textures(false, true), true);
    let d1 = rt_qualified(rt_access(&[(2147101966, 589371130, 447428, 'W')]), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(OTHER, true, &d0), (RT_A, true, &d1), (RT_A, true, &d1)]), [First, Concurrent, Elided]);
}

/// `MutAllowRaw` (I1): an atomic then a load of the same bytes.
#[test]
fn z3_mut_allow_raw_keeps_the_barrier() {
    let d0 = rt_qualified(rt_access(&[(67108867, 4294443008, 266245, 'A')]), true);
    let d1 = rt_qualified(rt_access(&[(67108867, 4294443008, 266245, 'R')]), true);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &d0), (RT_A, true, &d1)]), [First, Barrier]);
    // A store then a load (RAW) of the same view.
    let store = rt_qualified(rt_access(&[(0x4000, 0x4000, 64, 'W')]), true);
    let load = rt_qualified(rt_access(&[(0x4010, 0x4010, 4, 'R'), (0x4000, 0x4000, 64, 'W')]), true);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &store), (RT_A, true, &load)]), [First, Barrier]);
}

/// `MutAllowWar` (I2): a load, then an atomic on its bytes.
#[test]
fn z3_mut_allow_war_keeps_the_barrier() {
    let d0 = rt_qualified(DispatchAccess::default(), true);
    let d1 = rt_qualified(rt_access(&[(2165448960, 2147483645, 1, 'R')]), true);
    let d2 = rt_qualified(rt_access(&[(2165448960, 2147483645, 1, 'A')]), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &d0), (RT_A, true, &d1), (RT_A, true, &d2)]), [First, Concurrent, Barrier]);
}

/// `MutElideUnknown` (I3): an unknown resolve is never a batch member.
#[test]
fn z3_mut_elide_unknown_keeps_the_barrier() {
    let mut d0 = DispatchAccess::default();
    d0.mark(Unknown::HeapBindingUnnamed);
    let d0 = rt_qualified(d0, true);
    let d1 = rt_qualified(DispatchAccess::default(), true);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &d0), (RT_A, true, &d1)]), [First, Barrier]);
}

/// `MutElideTexture` (I4): a texture hazard keeps its barrier.
#[test]
fn z3_mut_elide_texture_keeps_the_barrier() {
    let d0 = other(rt_access(&[(0, 2147483648, 4, 'C')]), true);
    let d1 = rt_qualified(with(textures(true, false), &rt_access(&[(2223112194, 2147483647, 1048575, 'R')])), true);
    let d2 = rt_qualified(textures(false, true), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(OTHER, true, &d0), (RT_B, true, &d1), (RT_B, true, &d2)]), [First, Barrier, Barrier]);
}

/// `MutSkipBefore` (I5): the store before the batch began still orders
/// the batch's store of the same bytes.
#[test]
fn z3_mut_skip_before_keeps_the_barrier() {
    let d0 = rt_qualified(rt_access(&[(2182086656, 2147483645, 1, 'W')]), true);
    let d1 = rt_qualified(DispatchAccess::default(), true);
    let d2 = d0.clone();
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &d0), (RT_B, true, &d1), (RT_B, true, &d2)]), [First, Concurrent, Barrier]);
}

/// `MutIgnoreIdentity` (I5): another shader ends the batch.
#[test]
fn z3_mut_ignore_identity_keeps_the_barrier() {
    let store = rt_qualified(rt_access(&[(33554434, 4294967280, 9, 'W')]), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_B, true, &store), (RT_B, true, &store), (RT_A, true, &store)]), [First, Elided, Barrier]);
}

/// `MutPartialWaw` (I7): stores that overlap without naming one view.
#[test]
fn z3_mut_partial_waw_keeps_the_barrier() {
    let d0 = rt_qualified(rt_access(&[(3703587, 2146797785, 976413, 'W')]), true);
    let d1 = rt_qualified(rt_access(&[(4457003, 0, 780126, 'W')]), true);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &d0), (RT_A, true, &d1)]), [First, Barrier]);
}

/// `MutIgnoreCounter` (I7): a UAV counter write is never sole-named.
#[test]
fn z3_mut_ignore_counter_keeps_the_barrier() {
    let d0 = other(rt_access(&[(41088, 35078, 8192, 'A')]), true);
    let d1 = rt_qualified(rt_access(&[(41086, 41086, 4, 'W')]), true);
    let d2 = rt_qualified(rt_access(&[(0, 41086, 4, 'C')]), true);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(OTHER, true, &d0), (RT_A, true, &d1), (RT_A, true, &d2)]), [First, Barrier, Barrier]);
}

/// `MutNoUnique` (I8): stores not proven sole-named may meet a load by
/// another name of the bytes.
#[test]
fn z3_mut_no_unique_keeps_the_barrier() {
    let d0 = rt_qualified(rt_access(&[(2049, 4294966527, 2, 'W'), (2281709600, 2137980415, 1048540, 'R')]), false);
    let d1 = rt_qualified(rt_access(&[(2049, 4294966527, 2, 'W')]), false);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &d0), (RT_A, true, &d1)]), [First, Barrier]);
}

/// `AstraImpure` / `MutImpureWaw` (P1-1, I1): stores of one view whose
/// binding also loads (or a returning atomic) are a read and a write,
/// whichever side holds them.
#[test]
fn z3_astra_impure_write_keeps_the_barrier() {
    let mixed = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'M')]), true);
    let plain = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W')]), true);
    for (a, b) in [(&mixed, &mixed), (&plain, &mixed), (&mixed, &plain)] {
        assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, a), (RT_A, true, b)]), [First, Barrier]);
    }
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &plain), (RT_A, true, &plain)]), [First, Elided]);
}

/// `MutAllowDirect` / `MutAllowRepeat` (P1-2, I12): a direct dispatch,
/// and a later native record of one indirect title dispatch, are no bin
/// dispatch of the title contract: never left out, and they end a batch.
#[test]
fn z3_mut_direct_and_repeat_records_keep_the_barrier() {
    let store = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W')]), true);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, false, &store), (RT_A, false, &store)]), [First, Barrier]);
    let mut wave = rt_wave();
    assert_eq!(wave.decide_record(&store, RT_A, true, false, None).0, First);
    assert_eq!(wave.decide_record(&store, RT_A, true, true, None).0, Barrier);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &store), (RT_A, true, &store)]), [First, Elided]);
    assert_eq!(wave.decide_record(&store, RT_A, true, true, None).0, Barrier);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &store), (RT_A, true, &store), (RT_A, false, &store)]), [First, Elided, Barrier]);
}

/// `AstraAliasRaw` / `MutPreBatchUnbacked` (P1-3, I8; Astra's `SAT
/// First, Concurrent, Elide`): A (no resolve) stores X through an alias
/// with no backing proof; B stores private Y; C stores Y and reads X
/// through a disjoint Metal and title alias. Nothing the planner names
/// overlaps A and C, so only A's backing keeps C's barrier.
#[test]
fn z3_astra_alias_raw_pre_batch_writer_keeps_the_barrier() {
    let a = rt_access(&[(0x1000, 0x8000, 64, 'W')]);
    let b = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W')]), true);
    let c = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W'), (0x5000, 0xA000, 64, 'R')]), true);
    let unbacked = other(a.clone(), false);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(OTHER, true, &unbacked), (RT_A, true, &b), (RT_A, true, &c)]), [First, Concurrent, Barrier]);
    // The very same stream with A backed is the batch.
    let backed = other(a, true);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(OTHER, true, &backed), (RT_A, true, &b), (RT_A, true, &c)]), [First, Concurrent, Elided]);
    // An unbacked resolve before the batch keeps it too.
    let unbacked = rt_qualified(rt_access(&[(0x1000, 0x8000, 64, 'W')]), false);
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_B, true, &unbacked), (RT_A, true, &b), (RT_A, true, &c)]), [First, Concurrent, Barrier]);
}

/// `AstraBatchEnd` / `MutNoBatchEnd` (P1-4, I11; Astra's `First, Elide,
/// Concurrent`): after an elision any other dispatch, disjoint or not,
/// gets a barrier; with nothing left out it joins as before.
#[test]
fn z3_astra_first_elide_concurrent_ends_the_batch() {
    let a = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W')]), true);
    let b = rt_qualified(rt_access(&[(0x90000, 0x90000, 64, 'W')]), true);
    let c = other(rt_access(&[(0x90000, 0x90000, 64, 'R')]), true);
    for (hash, next) in [(RT_B, &b), (OTHER, &c)] {
        let mut wave = rt_wave();
        assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &a), (RT_A, true, &a), (hash, true, next)]), [First, Elided, Barrier]);
        assert!(!wave.batch_pending());
    }
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &a), (RT_B, true, &b)]), [First, Concurrent]);
    // The batch's own disjoint dispatch still joins.
    assert_eq!(rt_sequence(&mut rt_wave(), &[(RT_A, true, &a), (RT_A, true, &a), (RT_A, true, &b)]), [First, Elided, Concurrent]);
}

/// `MutShadowElides` / `ReachShadowCount` (I9): a live wave without `1`
/// (`shadow` too) decides as before the switch, whatever the facts.
#[test]
fn z3_mut_shadow_elides_keeps_the_barrier_and_off_is_unchanged() {
    let store = rt_qualified(rt_access(&[(1610613317, 640, 2, 'W')]), true);
    let cases: Vec<Vec<(&str, bool, DispatchAccess)>> = vec![
        vec![(RT_A, true, store.clone()), (RT_A, true, store.clone()), (RT_A, true, store.clone())],
        vec![(OTHER, true, other(textures(false, true), true)), (RT_A, true, store.clone()), (RT_A, true, store.clone())],
        vec![(RT_A, true, store.clone()), (RT_B, true, rt_qualified(DispatchAccess::default(), true)), (RT_B, true, store.clone())],
    ];
    for case in &cases {
        let steps: Vec<_> = case.iter().map(|(h, i, a)| (*h, *i, a)).collect();
        let off = rt_sequence(&mut HazardWave::default(), &steps);
        assert!(!off.contains(&Elided));
        // Facts as collected without the switch decide the same on an RT wave.
        let plain: Vec<_> = case.iter().map(|(h, i, a)| (*h, *i, DispatchAccess { rt_resolve: false, rt_backed: false, ..a.clone() })).collect();
        let plain: Vec<_> = plain.iter().map(|(h, i, a)| (*h, *i, a)).collect();
        assert_eq!(rt_sequence(&mut rt_wave(), &plain), off);
    }
}

/// `MutShadowClears` / `MutDryCountsLive` (P2-2, I13, I14): the dry
/// wave keeps every dispatch `1` keeps, so its decisions match `1`'s on
/// the same stream (the old shadow cleared at each would-be elision and
/// counted A2 again); its elisions count as shadow, never as left out.
#[test]
fn z3_dry_plan_matches_live_one_for_one() {
    let a0 = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W'), (0x70000, 0x70000, 64, 'W')]), true);
    let a1 = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W')]), true);
    let a2 = rt_qualified(rt_access(&[(0x40000, 0x40000, 64, 'W'), (0x70000, 0x70000, 4, 'R')]), true);
    let steps = [(RT_A, true, &a0), (RT_A, true, &a1), (RT_A, true, &a2)];
    let live = rt_sequence(&mut rt_wave(), &steps);
    assert_eq!(live, [First, Elided, Barrier]);
    assert_eq!(rt_sequence(&mut dry_wave(), &steps), live);
    let mut tally = EncoderHazards::default();
    tally.note_dry(&a1, Elided);
    tally.note_dry(&a2, Barrier);
    assert_eq!((tally.concurrent, tally.rt_resolve_batch_elided, tally.barriers), (1, 0, 1));
    assert!(std::ptr::eq(rt_batch_counter(Ok(true)), &RT_BATCH_SHADOW));
    assert!(std::ptr::eq(rt_batch_counter(Ok(false)), &RT_BATCH_ELIDED));
    assert!(std::ptr::eq(rt_batch_counter(Err(RtRefusal::Unbacked)), &RT_BATCH_REFUSED[RtRefusal::Unbacked as usize]));
}

/// Astra P2 (W12-135d): a ray-resolve dispatch that pays the narrow
/// debt is refused as `narrowed` with no conflict with the wave too;
/// with none and no debt nothing is counted.
#[test]
fn rt_narrow_debt_is_counted_without_a_conflict() {
    assert_eq!(rt_gate(None, true), RtGate::Refused(RtRefusal::Narrowed));
    assert_eq!(rt_gate(Some(true), true), RtGate::Refused(RtRefusal::Narrowed));
    assert_eq!(rt_gate(Some(false), true), RtGate::Refused(RtRefusal::Reason));
    assert_eq!(rt_gate(Some(false), false), RtGate::Refused(RtRefusal::Reason));
    assert_eq!(rt_gate(Some(true), false), RtGate::Decide);
    assert_eq!(rt_gate(None, false), RtGate::Free);
}

/// `MutAnyHead` (I10) and guest barriers: a wave without the switch
/// never elides, and a guest barrier ends the batch.
#[test]
fn z3_mut_any_head_and_guest_barriers_end_the_batch() {
    let store = rt_qualified(rt_access(&[(3247505601, 3660578818, 586813, 'W')]), true);
    assert_eq!(rt_sequence(&mut HazardWave::default(), &[(RT_A, true, &store), (RT_A, true, &store)]), [First, Barrier]);
    let mut wave = rt_wave();
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &store), (RT_A, true, &store)]), [First, Elided]);
    wave.clear();
    assert!(!wave.batch_pending() && wave.rt_identity.is_none() && wave.rt_before.is_none() && !wave.rt_unbacked);
    assert_eq!(rt_sequence(&mut wave, &[(RT_A, true, &store), (RT_A, true, &store)]), [First, Elided]);
}

/// W12-104c: the `11eeb27c` encoder as the live loop plans it, from
/// the forced hoist guard (`mark_interval_early`) through
/// `fill_compute_pass_plan` to the wave. Bin dispatches of one resolve
/// shader, no exact slot list (every SX resolve: `rt_resolve_exact_bindings`
/// = known), each storing one view with plain stores and reading its
/// own argument record. Listed as the wave lists them
/// (`collect_planned`), their translations share one site and the
/// write-after-writes are left out; listed as `collect` lists them
/// (unknown), each translation stays at its dispatch fenced on both
/// sides, the wave clears before every resolve, and nothing is.
#[test]
fn rt_listed_resolves_hoist_and_elide_in_the_planned_encoder() {
    use super::super::metal_submit_plan::{ComputeStep, DispatchGrid, fill_compute_pass_plan};
    // A resolve's full collect: through `resolve_slots` (rt), else E2
    // never lists a ray-resolve program's reads.
    let summary = AccessSummary::default();
    assert!(!reads_listed(true, true, Some(&summary)));
    assert_eq!(slot_list(Scope::All, None, None, reads_listed(true, true, Some(&summary)), || Unknown::HeapUnresolved), Err(Unknown::HeapUnresolved));
    assert_eq!(slot_list(Scope::All, None, Some(&[3, 5][..]), true, || Unknown::HeapUnresolved), Ok(SlotList::Bindings(&[3, 5][..])));
    let args = |k: u64| (0x6000_0000 + 12 * k, 0x8000_0000 + 12 * k, 12, 'I');
    let bins: Vec<DispatchAccess> = (0..4).map(|k| rt_qualified(rt_access(&[(0x5000_0000, 0x7000_0000, 4096, 'W'), args(k)]), true)).collect();
    let reads = |k: u64| { let (gpu, title, bytes, _) = args(k); rt_access(&[(gpu, title, bytes, 'I')]) };
    let run = |listed: bool| {
        // `mark_interval_early` with `exact`: one interval, no title barrier.
        let mut hoist = HoistGuard::default();
        let mut kept = false;
        let mut grids = Vec::new();
        for (k, bin) in bins.iter().enumerate() {
            kept |= hoist.unknown(&reads(k as u64)) || hoist.overlaps(&reads(k as u64));
            grids.push(if kept { DispatchGrid::Indirect } else { DispatchGrid::IndirectEarly });
            let mut collected = bin.clone();
            if !listed {
                collected.mark(Unknown::HeapUnresolved);
            }
            hoist.add(&collected);
        }
        let mut plan = Vec::new();
        fill_compute_pass_plan(grids.iter().copied(), true, true, &mut plan);
        // The live loop: a barrier step clears the wave; each dispatch's
        // first record is decided by the RT head's wave.
        let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
        let mut tally = EncoderHazards::default();
        for step in &plan {
            match *step {
                ComputeStep::Barrier => wave.clear(),
                ComputeStep::Dispatch(n) => {
                    let decision = wave.decide_record(&bins[n], RT_A, true, false, None).0;
                    tally.note(&bins[n], decision);
                }
                _ => {}
            }
        }
        (grids, plan, tally, wave.batch_pending())
    };
    let (grids, plan, tally, pending) = run(true);
    assert_eq!(grids, [DispatchGrid::IndirectEarly; 4]);
    assert_eq!(plan, [ComputeStep::TranslateSite { first: 0, end: 4 }, ComputeStep::Barrier,
        ComputeStep::Dispatch(0), ComputeStep::Dispatch(1), ComputeStep::Dispatch(2), ComputeStep::Dispatch(3)]);
    assert_eq!((tally.rt_resolve_batch_elided, tally.barriers), (3, 0));
    // The encoder still ends with a barrier after the batch.
    assert!(pending);
    // The catch-22 before W12-104c: the first resolve is unknown to the
    // guard, so every later translation stays in place.
    let (grids, plan, tally, pending) = run(false);
    assert_eq!(&grids[1..], [DispatchGrid::Indirect; 3]);
    assert_eq!(plan.iter().filter(|step| **step == ComputeStep::Barrier).count(), 1 + 2 * 3);
    assert_eq!((tally.rt_resolve_batch_elided, tally.barriers), (0, 0));
    assert!(!pending);
    // A listed resolve storing the argument bytes by their title name
    // alone (another Metal wrapper) keeps the later translation in place.
    let mut hoist = HoistGuard::default();
    hoist.add(&rt_qualified(rt_access(&[(0x1000_0000, 0x8000_0000 + 12, 12, 'W')]), true));
    assert!(!hoist.unknown(&reads(1)) && hoist.overlaps(&reads(1)));
    assert!(!hoist.overlaps(&reads(2)));
}

/// W12-157: `VICTORY_METAL_XLATE_ROLLING_SITES` over random particle-like
/// encoders, through the real `HoistGuard`, `IntervalSites` and
/// `fill_compute_pass_plan` (`mark_interval_early`'s loop, as the tests
/// above mirror it). No translation step runs before a dispatch that
/// precedes its own and writes its arguments with no barrier between
/// (P1 of `scripts/formal/xlate_rolling_sites.py`), none crosses a title
/// barrier (P2), the base rule's sites all survive (P3), and the
/// concurrent plan never has more barriers than the base one.
#[test]
fn rolling_sites_keep_every_translation_after_its_writers() {
    use super::super::metal_submit_plan::{ComputeStep, DispatchGrid, IntervalSites, SitePlace, fill_compute_pass_plan};
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let slot = |k: u64| (0x6000_0000 + 64 * k, 0x8000_0000 + 64 * k, 16);
    for _ in 0..4000 {
        let n = 1 + next(9) as usize;
        // Per op: a title barrier, or a dispatch (indirect?, its args slot, its write slot or unknown).
        let mut ops = Vec::new();
        for _ in 0..n {
            if next(5) == 0 { ops.push(None); }
            let writes = match next(6) { 0 => None, 1 => Some(None), w => Some(Some(w - 2)) };
            ops.push(Some((next(3) != 0, next(4), writes)));
        }
        let access = |writes: Option<Option<u64>>| {
            let mut a = match writes {
                Some(Some(k)) => { let (g, t, b) = slot(k); rt_access(&[(g, t, b, 'W')]) }
                _ => DispatchAccess::default(),
            };
            if writes.is_none() { a.mark(Unknown::HeapUnresolved); }
            a
        };
        let reads = |k: u64| { let (g, t, b) = slot(k); rt_access(&[(g, t, b, 'I')]) };
        let run = |rolling: bool| {
            let (mut hoist, mut sites) = (HoistGuard::default(), IntervalSites::new(rolling));
            let (mut grids, mut dispatches) = (Vec::new(), Vec::new());
            let mut pending: Vec<&DispatchAccess> = Vec::new();
            let accesses: Vec<_> = ops.iter().map(|op| op.map(|(_, _, w)| access(w))).collect();
            for (op, acc) in ops.iter().zip(&accesses) {
                let (Some((indirect, args, _)), Some(acc)) = (op, acc) else {
                    grids.push(DispatchGrid::Barrier);
                    hoist.clear();
                    sites.clear();
                    pending.clear();
                    continue;
                };
                let index = grids.len();
                dispatches.push(index);
                if !indirect {
                    grids.push(DispatchGrid::Direct);
                    pending.push(acc);
                    continue;
                }
                for earlier in pending.drain(..) { hoist.add(earlier); }
                let r = reads(*args);
                grids.push(match sites.place(!hoist.refuses(&r)) {
                    SitePlace::Early => DispatchGrid::IndirectEarly,
                    SitePlace::InPlace => DispatchGrid::Indirect,
                    SitePlace::Restart => { hoist.clear(); DispatchGrid::IndirectSite }
                });
                pending.push(acc);
            }
            let mut plan = Vec::new();
            fill_compute_pass_plan(grids.iter().copied(), true, true, &mut plan);
            (grids, plan)
        };
        let (base_grids, base_plan) = run(false);
        let (grids, plan) = run(true);
        // Dispatch n's op, by plan index.
        let disp: Vec<_> = ops.iter().filter_map(|op| *op).collect();
        // Each dispatch's title barrier interval.
        let interval: Vec<_> = ops.iter().scan(0, |k, op| { *k += usize::from(op.is_none()); Some(op.map(|_| *k)) }).flatten().collect();
        let barriers = |plan: &[ComputeStep]| plan.iter().filter(|s| **s == ComputeStep::Barrier).count();
        for (at, step) in plan.iter().enumerate() {
            let range = match *step {
                ComputeStep::TranslateSite { first, end } => first..end,
                ComputeStep::Translate(k) => k..k + 1,
                _ => continue,
            };
            // P2: a site's dispatches share one title barrier interval.
            assert_eq!(interval[range.start], interval[range.end - 1], "P2 {grids:?} {plan:?}");
            // A site's range also spans the direct dispatches between its translations.
            for i in range.filter(|&i| disp[i].0) {
                let Some(own) = plan.iter().position(|&s| s == ComputeStep::Dispatch(i)) else { continue };
                assert!(at < own && plan[at + 1..own].contains(&ComputeStep::Barrier));
                for (j, s) in plan[..own].iter().enumerate() {
                    let ComputeStep::Dispatch(d) = *s else { continue };
                    let fenced = j < at && plan[j + 1..at].contains(&ComputeStep::Barrier);
                    let writes_args = match disp[d].2 { None => true, Some(w) => w == Some(disp[i].1) };
                    assert!(fenced || !writes_args, "P1 {ops:?} {grids:?} {plan:?}");
                }
            }
        }
        // P3: base sites survive; never more barriers.
        for (b, r) in base_grids.iter().zip(&grids) {
            assert!(*b != DispatchGrid::IndirectEarly || *r == DispatchGrid::IndirectEarly, "{base_grids:?} {grids:?}");
        }
        assert!(barriers(&plan) <= barriers(&base_plan), "{base_plan:?} {plan:?}");
    }
}

/// W12-157 Astra P1: a producer storing through view A of a section and
/// a later indirect dispatch reading its arguments through view B meet
/// only by their backing. A guard that names neither (no `backed`, no
/// sole-name proof) clears the translation past the store, so no rolling
/// site opens on it; a backed guard keeps it in place.
#[test]
fn rolling_sites_need_a_guard_that_sees_section_aliases() {
    let mut producer = DispatchAccess::default();
    producer.write((0x7_0000, 64), (0x40_0000, 64));
    let mut args = DispatchAccess::default();
    args.push_from(Origin::Indirect, (0xA_0010, 12), (0x90_0010, 12), Kind::Read);
    for fast in [false, true] {
        let mut plain = HoistGuard::new(fast);
        plain.add(&producer);
        assert!(!plain.refuses(&args), "names alone miss the alias");
        let (mut backed_producer, mut backed_args) = (producer.clone(), args.clone());
        backed_producer.prove_backing(two_views);
        backed_args.prove_backing(two_views);
        let mut backed = HoistGuard::new(fast);
        backed.add(&backed_producer);
        assert!(backed.refuses(&backed_args), "fast={fast}");
    }
    // Only a guard that sees aliases opens sites; never a non-forced one.
    // `rt` (`add_rt`) or `writes_only` alone, on a head neither backed nor a hop, does not.
    assert!(!hoist_sees_aliases(true, false, false));
    for (backed, hop) in [(true, false), (false, true), (true, true)] {
        assert!(hoist_sees_aliases(true, backed, hop));
        assert!(!hoist_sees_aliases(false, backed, hop));
    }
}

/// W12.3 P2-1: `VICTORY_METAL_HOIST_WRITES_ONLY=1` never takes the guard
/// of an `RT_RESOLVE_BATCH` encoder off the wave's list: the encoder of
/// `rt_listed_resolves_hoist_and_elide_in_the_planned_encoder` with the
/// switch on still hoists its translations to one site and elides the
/// bins' write-after-writes. Off the RT encoder, the switch still holds.
#[test]
fn hoist_writes_only_keeps_the_rt_encoder_listed_and_elided() {
    use super::super::metal_submit_plan::{ComputeStep, DispatchGrid, fill_compute_pass_plan};
    assert!(!hoist_by_writes(true, true, true), "an RT guard lists as its wave");
    assert!(hoist_by_writes(true, false, true));
    assert!(!hoist_by_writes(false, false, true) && !hoist_by_writes(true, false, false));
    let args = |k: u64| (0x6000_0000 + 12 * k, 0x8000_0000 + 12 * k, 12, 'I');
    let bins: Vec<DispatchAccess> = (0..4).map(|k| rt_qualified(rt_access(&[(0x5000_0000, 0x7000_0000, 4096, 'W'), args(k)]), true)).collect();
    let reads = |k: u64| { let (gpu, title, bytes, _) = args(k); rt_access(&[(gpu, title, bytes, 'I')]) };
    let run = |writes_only: bool| {
        // `mark_interval_early` of the RT encoder (`rt`, `exact`).
        let mut hoist = HoistGuard::default();
        let mut kept = false;
        let mut grids = Vec::new();
        for (k, bin) in bins.iter().enumerate() {
            kept |= hoist.unknown(&reads(k as u64)) || hoist.overlaps(&reads(k as u64));
            grids.push(if kept { DispatchGrid::Indirect } else { DispatchGrid::IndirectEarly });
            if hoist_by_writes(true, true, writes_only) {
                // `collect_writes` lists no ray-resolve dispatch through its `resolve_slots`.
                hoist.add_writes(None, |_, _| true);
            } else {
                hoist.add_rt(bin);
            }
        }
        let mut plan = Vec::new();
        fill_compute_pass_plan(grids.iter().copied(), true, true, &mut plan);
        let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
        let mut tally = EncoderHazards::default();
        for step in &plan {
            match *step {
                ComputeStep::Barrier => wave.clear(),
                ComputeStep::Dispatch(n) => tally.note(&bins[n], wave.decide_record(&bins[n], RT_A, true, false, None).0),
                _ => {}
            }
        }
        (grids, tally.rt_resolve_batch_elided)
    };
    assert_eq!(run(false), run(true));
    assert_eq!(run(true), (vec![DispatchGrid::IndirectEarly; 4], 3));
}

/// W12.3 P2-3: `VICTORY_METAL_4E7B_SPLIT_READS=shadow` collects the
/// split beside the access the wave decides; the head's requirements
/// (`require_sole_backing`, `qualify_rt`) hold for it too, so the split's
/// wave on a hop or RT head plans what `SPLIT_READS=1` would.
#[test]
fn split_shadow_takes_the_head_requirements() {
    let hop = super::super::metal_submit_plan::HOP_HEADS[0];
    let collected = || {
        let mut split = DispatchAccess::default();
        split.write((0x1000, 16), (0x40_0000, 16));
        let mut access = split.clone();
        access.read((0x2000, 16), (0x2000, 16));
        access.shadow = Some(Box::new(split));
        access
    };
    let reader = named(Origin::Slot, 0x9000, 16, Kind::Read);
    for (head, sole, unknown) in [(hop, false, true), (hop, true, false), ("0123456789abcdef", false, false)] {
        let mut access = collected();
        let mut asked = 0;
        access.require_sole_backing(super::super::metal_submit_plan::is_hop_head(head), |_, _| {
            asked += 1;
            sole
        });
        let split = access.shadow.as_deref().unwrap();
        assert_eq!(access.marked(Unknown::UnprovenBacking), unknown, "{head} {sole}");
        assert_eq!(split.marked(Unknown::UnprovenBacking), unknown, "{head} {sole}");
        assert_eq!(asked, if head == hop { 2 } else { 0 });
        // The split's wave keeps the barrier `SPLIT_READS=1` keeps.
        let expected = if unknown { [First, Barrier] } else { [First, Concurrent] };
        assert_eq!(sequence(&[("w", split.clone()), ("r", reader.clone())]), expected, "{head} {sole}");
    }
    // An unknown primary still asks for its split.
    let mut access = collected();
    access.mark(Unknown::NoSummary);
    access.require_sole_backing(true, |_, _| false);
    assert!(access.shadow.as_deref().unwrap().marked(Unknown::UnprovenBacking));
    // `qualify_rt`: the split is a ray-resolve dispatch backed as its primary is.
    for sole in [false, true] {
        let mut access = collected();
        access.qualify_rt(true, |_, _| sole);
        let split = access.shadow.as_deref().unwrap();
        assert!(access.rt_resolve && split.rt_resolve);
        assert_eq!((access.rt_backed, split.rt_backed), (sole, sole));
    }
}

/// W12.3 Astra P1: under `VICTORY_METAL_RT_RESOLVE_BATCH=1` with
/// `VICTORY_METAL_HOIST_WRITES_ONLY=1` the RT encoder's guard lists as its
/// wave (`hoist_by_writes` off). A producer storing through one mapping of
/// a section is disjoint, by Metal and by title address, from the next
/// dispatch's argument read through another mapping of the same bytes, so
/// only its `rt_backed` proof may let the translation move ahead of it.
#[test]
fn rt_hoist_guard_keeps_a_section_alias_write_in_place() {
    assert!(!hoist_by_writes(true, true, true), "the RT guard lists as its wave");
    // Two mappings of one section: (Metal, title) of each.
    let (alias_a, alias_b) = ((0x5000_0000, 0x7000_0000), (0x6000_0000, 0x8000_0000));
    let producer = |sole: bool| other(rt_access(&[(alias_a.0, alias_a.1, 12, 'W')]), sole);
    let reads = rt_access(&[(alias_b.0, alias_b.1, 12, 'I')]);
    for fast in [false, true] {
        for sole in [false, true] {
            let mut hoist = HoistGuard::new(fast);
            hoist.add_rt(&producer(sole));
            assert!(!hoist.overlaps(&reads), "disjoint under both names");
            assert_eq!(hoist.refuses(&reads), !sole, "fast={fast} sole={sole}");
        }
        // The plain join alone would hoist past the unproven alias.
        let mut plain = HoistGuard::new(fast);
        plain.add(&producer(false));
        assert!(!plain.refuses(&reads), "fast={fast}");
    }
    // A backed ray-resolve bin still hoists (no store listed unproven).
    let mut hoist = HoistGuard::default();
    hoist.add_rt(&rt_qualified(rt_access(&[(alias_a.0, alias_a.1, 4096, 'W')]), true));
    assert!(!hoist.refuses(&reads));
}

/// W12.3 Astra P2: `VICTORY_METAL_4E7B_SPLIT_READS=shadow` plans the
/// split's collect with the wave's ray-resolve batch, so on the RT head
/// it leaves out the barriers `SPLIT_READS=1` would and counts no more.
#[test]
fn split_shadow_plans_the_rt_batch_as_split_reads_would() {
    let bins: Vec<DispatchAccess> = (0..4)
        .map(|k| rt_qualified(rt_access(&[(0x5000_0000, 0x7000_0000, 4096, 'W'), (0x6000_0000 + 12 * k, 0x8000_0000 + 12 * k, 12, 'I')]), true))
        .collect();
    // `SPLIT_READS=1`: the RT wave decides the split's collect itself.
    let mut split_on = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
    let expected: Vec<_> = bins.iter().map(|bin| split_on.decide_record(bin, RT_A, true, false, None).0).collect();
    assert_eq!(expected, [First, Elided, Elided, Elided]);
    let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
    let shadowed: Vec<_> = bins.iter().map(|bin| wave.decide_split(bin, None, RT_A, true, false)).collect();
    assert_eq!(shadowed, expected);
    // Through `decide_record`, each primary carrying its split.
    let mut wave = HazardWave::of_head(RT_RESOLVE_BATCH_HEAD, true);
    for bin in &bins {
        let mut primary = bin.clone();
        primary.shadow = Some(Box::new(bin.clone()));
        wave.decide_record(&primary, RT_A, true, false, None);
    }
    let shadow = wave.shadow.as_deref().expect("the split's wave");
    assert!(shadow.rt_batch && shadow.split_shadow && shadow.rt_elided && !shadow.dry);
}
