use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use super::super::metal_submit_plan::{DepthUse, omit_depth_attachment};
use super::*;

const RGBA8: u32 = 70;
const RGBA16F: u32 = 115;

fn built_twins(keys: &[TrimKey]) -> TrimTwins<u32> {
    let twins = TrimTwins::default();
    for (i, &key) in keys.iter().enumerate() {
        twins.want(key);
        twins.settle(key, Some(Some(i as u32)));
    }
    twins
}

fn draw(writes: u8, colors: [u32; 8], twins: &TrimTwins<u32>) -> Option<Draw<'_, u32>> {
    Some(Draw { writes, colors, depth: 252, stencil: 0, twins })
}

/// The keys waiting for their twins.
fn wanted<T>(twins: &TrimTwins<T>) -> Vec<TrimKey> {
    twins.to_build(false).0.into_iter().flatten().collect()
}

#[test]
fn the_switch_is_one_or_shadow() {
    assert_eq!(parse(Some("1")), Mode::On);
    assert_eq!(parse(Some(" 1\n")), Mode::On);
    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    for off in [None, Some("0"), Some(""), Some("on"), Some("SHADOW"), Some("2")] {
        assert_eq!(parse(off), Mode::Off, "{off:?}");
    }
}

#[test]
fn twins_are_found_by_every_format_and_asked_for_once() {
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    let key = trim_key(colors, 252, 0, 0b10, false);
    let twins = TrimTwins::<u32>::default();
    assert!(!twins.pending() && twins.get(&key).is_none());
    twins.want(key);
    twins.want(key);
    assert!(twins.pending());
    assert_eq!(wanted(&twins), [key]);
    // Retry keeps it wanted; a final outcome without a twin settles it.
    twins.settle(key, None);
    assert_eq!(wanted(&twins), [key]);
    twins.settle(key, Some(None));
    assert!(!twins.pending() && wanted(&twins).is_empty() && twins.get(&key).is_none());
    twins.want(key);
    assert!(!twins.pending(), "a settled key is not asked again");
    // ForeignTwin: the same pipeline and mask built for another format of a bound color.
    let built = built_twins(&[trim_key([RGBA16F, RGBA16F, 0, 0, 0, 0, 0, 0], 252, 0, 0b10, false)]);
    assert!(built.get(&key).is_none());
    // The pass that omits depth needs a twin without depth formats.
    let built = built_twins(&[key]);
    assert_eq!(built.get(&key), Some(&0));
    assert!(built.get(&trim_key(colors, 252, 0, 0b10, true)).is_none());
    // At most TWINS keys are asked for.
    let many = TrimTwins::<u32>::default();
    for mask in 1..=(TWINS as u8 + 2) {
        many.want(trim_key([RGBA8; 8], 0, 0, mask, false));
    }
    assert_eq!(wanted(&many).len(), TWINS);
}

#[test]
fn a_pass_trims_with_the_twins_of_all_its_draws() {
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    let key = trim_key(colors, 252, 0, 0b10, false);
    let ready = built_twins(&[key]);
    let none = TrimTwins::<u32>::default();
    // Two draws writing slot 0, both with their twin: slot 1 goes.
    let plan_of = |mode, draws: &[Option<Draw<'_, u32>>]| plan(mode, 0b11, 0, true, false, draws);
    assert_eq!(plan_of(Mode::On, &[draw(1, colors, &ready), draw(1, colors, &ready)]), Plan { would: 0b10, mask: 0b10, missing: Missing::No });
    // Shadow and off never trim.
    assert_eq!(plan_of(Mode::Shadow, &[draw(1, colors, &ready)]), Plan { would: 0b10, mask: 0, missing: Missing::No });
    assert_eq!(plan_of(Mode::Off, &[draw(1, colors, &ready)]), Plan::default());
    // ReadyFirstDraw: the second draw has no twin: nothing goes and it asks for one.
    assert_eq!(plan_of(Mode::On, &[draw(1, colors, &ready), draw(1, colors, &none)]), Plan { would: 0b10, mask: 0, missing: Missing::Pending });
    assert_eq!(wanted(&none), [key]);
    let shadow_none = TrimTwins::<u32>::default();
    assert_eq!(plan_of(Mode::Shadow, &[draw(1, colors, &shadow_none)]), Plan { would: 0b10, mask: 0, missing: Missing::Pending });
    assert_eq!(wanted(&shadow_none), [key]);
    // WrittenFirstDraw: the second draw writes slot 1.
    assert_eq!(plan_of(Mode::On, &[draw(1, colors, &ready), draw(0b10, colors, &ready)]), Plan::default());
    // An op that is not a draw may write any slot.
    assert_eq!(plan_of(Mode::On, &[draw(1, colors, &ready), None]), Plan::default());
    // A draw built for other formats than the pass's keeps the pass whole.
    let other = [RGBA16F, RGBA16F, 0, 0, 0, 0, 0, 0];
    let other_twins = built_twins(&[trim_key(other, 252, 0, 0b10, false)]);
    let plan_other = plan_of(Mode::On, &[draw(1, colors, &ready), draw(1, other, &other_twins)]);
    assert_eq!((plan_other.mask, plan_other.missing), (0, Missing::Refused));
    // R28: such a draw asks for nothing.
    assert!(wanted(&other_twins).is_empty());
}

/// R10/R13/R04/R16: a pass that omits its depth-stencil attachment trims with
/// twins without depth and stencil formats, and keeps its last color.
#[test]
fn a_pass_without_its_depth_trims_with_depthless_keys() {
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    // Depth D32S8 with stencil: both formats leave the key under omit_depth.
    let omitted = trim_key(colors, 260, 261, 0b10, true);
    assert_eq!((omitted.depth, omitted.stencil), (0, 0));
    let kept = trim_key(colors, 260, 261, 0b10, false);
    assert_eq!((kept.depth, kept.stencil), (260, 261));
    let twins = built_twins(&[omitted]);
    let stencil_draw = |twins| Some(Draw { writes: 1, colors, depth: 260, stencil: 261, twins });
    // R10: ready reads the omitted key.
    let p = plan(Mode::On, 0b11, 0, true, true, &[stencil_draw(&twins)]);
    assert_eq!(p, Plan { would: 0b10, mask: 0b10, missing: Missing::No });
    // A twin with the stencil format left in does not stand in for it (R16).
    let stencil_left = built_twins(&[TrimKey { stencil: 261, ..omitted }]);
    assert_eq!(plan(Mode::On, 0b11, 0, true, true, &[stencil_draw(&stencil_left)]).mask, 0);
    // R13: one unwritten color and the omitted depth: the color is the last attachment.
    let one = built_twins(&[trim_key([RGBA8, 0, 0, 0, 0, 0, 0, 0], 260, 261, 0b1, true)]);
    let lone = Some(Draw { writes: 0, colors: [RGBA8, 0, 0, 0, 0, 0, 0, 0], depth: 260, stencil: 261, twins: &one });
    assert_eq!(plan(Mode::On, 0b1, 0, true, true, &[lone]), Plan::default());
    // Kept depth: the same color goes.
    let kept_twins = built_twins(&[trim_key([RGBA8, 0, 0, 0, 0, 0, 0, 0], 260, 261, 0b1, false)]);
    let lone = Some(Draw { writes: 0, colors: [RGBA8, 0, 0, 0, 0, 0, 0, 0], depth: 260, stencil: 261, twins: &kept_twins });
    assert_eq!(plan(Mode::On, 0b1, 0, true, false, &[lone]).mask, 0b1);
}

/// F1: the pass's slots and the `Clear` loads among them, the slots it binds nothing for.
#[test]
fn clear_loads_are_never_trimmed_and_trimmed_slots_bind_nothing() {
    // Loads: slot 0 Load, slot 1 none, slot 2 Clear (folded or forwarded), slot 3 DontCare.
    let colors = [Some("load"), None, Some("clear"), Some("dontcare")];
    assert_eq!(pass_slots(&colors, |c| *c == "clear"), (0b1101, 0b0100));
    assert_eq!(pass_slots::<&str>(&[], |_| true), (0, 0));
    let mut nine: Vec<Option<u8>> = vec![Some(0); 9];
    assert_eq!(pass_slots(&nine, |_| false).0, 0xff, "8 slots at most");
    trim_slots(&mut nine, 0b1000_0001);
    assert_eq!(nine.iter().map(Option::is_some).collect::<Vec<_>>(), [false, true, true, true, true, true, true, false, true]);
    let mut colors = colors;
    trim_slots(&mut colors, 0b1000);
    assert_eq!(colors, [Some("load"), None, Some("clear"), None]);
    trim_slots(&mut colors, 0);
    assert_eq!(colors, [Some("load"), None, Some("clear"), None]);
}

/// F1: the pipeline a draw encodes with.
#[test]
fn a_draw_takes_its_trimmed_twin_then_its_depthless_one() {
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    let twins = built_twins(&[trim_key(colors, 252, 0, 0b10, false), trim_key(colors, 252, 0, 0b10, true)]);
    let d = Draw { writes: 1, colors, depth: 252, stencil: 0, twins: &twins };
    assert_eq!(d.pick(true, false, 0), Pick::Own);
    assert_eq!(d.pick(false, true, 0), Pick::Own);
    assert_eq!(d.pick(true, true, 0), Pick::Depthless);
    assert_eq!(d.pick(true, false, 0b10), Pick::Trimmed(&0));
    assert_eq!(d.pick(true, true, 0b10), Pick::Trimmed(&1), "the twin without depth formats");
    assert_eq!(d.built_key(), TrimKey { colors, depth: 252, stencil: 0 });
}

/// F1: a built twin is set only if it fits; R18: it leaves `Wanted`.
#[test]
fn an_offered_twin_is_set_only_if_it_fits() {
    use super::super::metal_submit_plan::DrawAbi;
    let abi = DrawAbi { mesh: false, geometry: None, triangle_list_only: false, needs_draw_params: true, mesh_tg: [0; 3], vertex_slots: 0b11 };
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    let want = trim_key(colors, 252, 0, 0b10, false);
    let owner = TrimTwins::<u32>::default();
    let none = TrimTwins::<u32>::default();
    let twin_of = |colors| Draw { writes: 1, colors, depth: 252, stencil: 0, twins: &none };
    owner.want(want);
    // Built for other formats, another ABI or other bindings: refused for good.
    assert!(!owner.offer(want, abi, abi, true, &twin_of([RGBA16F, 0, 0, 0, 0, 0, 0, 0]), 1));
    assert_eq!((owner.status(&want), owner.get(&want)), (Some(Ask::Refused), None));
    assert!(!owner.pending());
    for (twin_abi, same) in [(DrawAbi { vertex_slots: 1, ..abi }, true), (abi, false)] {
        let other = TrimTwins::<u32>::default();
        other.want(want);
        assert!(!other.offer(want, abi, twin_abi, same, &twin_of([RGBA8, 0, 0, 0, 0, 0, 0, 0]), 1));
        assert_eq!(other.status(&want), Some(Ask::Refused));
    }
    let fits = TrimTwins::<u32>::default();
    fits.want(want);
    assert!(fits.offer(want, abi, abi, true, &twin_of([RGBA8, 0, 0, 0, 0, 0, 0, 0]), 7));
    assert_eq!((fits.status(&want), fits.get(&want)), (Some(Ask::Built), Some(&7)));
    assert!(wanted(&fits).is_empty() && !fits.pending(), "a built twin is not wanted any more");
    assert_eq!(fits.all().copied().collect::<Vec<_>>(), [7]);
}

/// A masked pipeline's asks are refused; over TWINS keys too.
#[test]
fn masked_pipelines_and_extra_keys_are_refused() {
    let key = |mask| trim_key([RGBA8; 8], 0, 0, mask, false);
    let twins = TrimTwins::<u32>::default();
    twins.want(key(1));
    assert_eq!(twins.to_build(true).1, 0);
    assert_eq!(twins.status(&key(1)), Some(Ask::Refused));
    assert!(!twins.pending());
    assert_eq!(twins.status(&key(2)), None);
    let many = TrimTwins::<u32>::default();
    for mask in 1..=TWINS as u8 + 1 {
        many.want(key(mask));
    }
    assert_eq!(many.status(&key(TWINS as u8 + 1)), Some(Ask::Refused));
    assert_eq!(many.to_build(false).1, TWINS);
    // A pass whose twin is refused is counted as refused, not pending.
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    let refused = TrimTwins::<u32>::default();
    refused.want(trim_key(colors, 252, 0, 0b10, false));
    refused.to_build(true);
    assert_eq!(plan(Mode::On, 0b11, 0, true, false, &[draw(1, colors, &refused)]).missing, Missing::Refused);
}

/// F2: alpha-to-coverage reads color attachment 0's alpha.
#[test]
fn alpha_to_coverage_writes_slot_0() {
    assert_eq!(trim_writes(0b10, false), 0b10);
    assert_eq!(trim_writes(0b10, true), 0b11);
    assert_eq!(trim_writes(0, true), 0b1);
    // A pass of such a draw keeps slot 0.
    let colors = [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0];
    let twins = built_twins(&[trim_key(colors, 252, 0, 0b01, false)]);
    assert_eq!(plan(Mode::On, 0b11, 0, true, false, &[draw(trim_writes(0b10, true), colors, &twins)]), Plan::default());
}

/// F5, R29-R31: the counters sum per field and the line reads by key.
#[test]
fn the_counters_sum_each_field_and_the_line_reads_by_key() {
    let counters = Counters::default();
    let trimmed = Plan { would: 0b10, mask: 0b10, missing: Missing::No };
    counters.note(&trimmed, 6 << 20, 4 << 20);
    counters.note(&Plan { would: 0b10, mask: 0, missing: Missing::Pending }, 3 << 20, 0);
    counters.note(&Plan { would: 0b10, mask: 0, missing: Missing::Refused }, 1 << 20, 0);
    counters.note(&Plan::default(), 0, 0);
    // A trimmed pass whose slots moved no bytes still counts as trimmed.
    counters.note(&trimmed, 0, 0);
    let trim = counters.take();
    assert_eq!(trim, Trim { seen: 5, would: 10 << 20, twin_missing: 1, twin_refused: 1, trimmed: 4 << 20, passes: 2 });
    assert_eq!(counters.take(), Trim::default());
    assert_eq!(
        line(9, &trim),
        "[vm-tbdr-trim] frame=9 trim_would_mb=10.0 trim_twin_missing=1 trim_mb=4.0 trim_passes=2 trim_seen=5 trim_twin_refused=1"
    );
    assert_eq!(line(1, &Trim::default()), "[vm-tbdr-trim] frame=1 trim_would_mb=0.0 trim_twin_missing=0 trim_mb=0.0 trim_passes=0 trim_seen=0 trim_twin_refused=0");
}

#[test]
fn an_inline_resolve_never_lands_on_a_trimmed_slot() {
    // ResolveOnTrimmed: slot 1 is trimmed (None); its resolve stays its own op.
    let mut colors = [Some('a'), None, Some('c')];
    assert!(resolve_store(&mut colors, 1).is_none());
    assert!(colors[1].is_none(), "no descriptor is made for it");
    assert_eq!(resolve_store(&mut colors, 2).copied(), Some('c'));
    assert!(resolve_store(&mut colors, 8).is_none());
}

/// How a draw's trimmed twin stands in the model ([`TrimColor.tla`]'s `tw`).
#[derive(Clone, Copy, Debug)]
enum Twin {
    None,
    Exact,
    /// Built for the same mask and other formats.
    Foreign,
}

#[derive(Clone, Debug)]
struct ModelDraw {
    writes: u8,
    depth_test: bool,
    twin: Twin,
}

#[derive(Clone, Debug)]
struct Pass {
    bound: u8,
    formats: [u32; 8],
    depth: bool,
    depth_clear: bool,
    clears: u8,
    draws: Vec<ModelDraw>,
    depthless_twins: bool,
    /// A resolve of this slot right after the pass.
    resolve: Option<usize>,
}

const SLOTS: usize = 3;

fn pass() -> impl Strategy<Value = Pass> {
    let draw = (0u8..1 << SLOTS, any::<bool>(), 0u8..3).prop_map(|(writes, depth_test, twin)| ModelDraw {
        writes,
        depth_test,
        twin: [Twin::None, Twin::Exact, Twin::Foreign][usize::from(twin)],
    });
    (
        0u8..1 << SLOTS,
        proptest::array::uniform3(prop_oneof![Just(RGBA8), Just(RGBA16F)]),
        any::<bool>(),
        any::<bool>(),
        0u8..1 << SLOTS,
        proptest::collection::vec(draw, 1..4),
        any::<bool>(),
        0..SLOTS + 1,
    )
        .prop_filter_map("a pass binds an attachment", |(bound, f, depth, depth_clear, clears, draws, depthless_twins, resolve)| {
            (bound != 0 || depth).then(|| Pass {
                bound,
                formats: std::array::from_fn(|slot| if slot < SLOTS && bound & (1 << slot) != 0 { f[slot] } else { 0 }),
                depth,
                depth_clear: depth && depth_clear,
                clears: clears & bound,
                draws,
                depthless_twins,
                resolve: (resolve < SLOTS && bound & (1 << resolve) != 0).then_some(resolve),
            })
        })
}

/// A slot's bytes: what it held before the pass, the clear, a draw's write, or garbage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Old,
    Clear,
    Drawn(usize),
}

/// What anyone sees of a pass: every slot's memory after it and the resolve's destination.
#[derive(Debug, PartialEq, Eq)]
struct Seen {
    memory: Vec<Value>,
    resolved: Option<Value>,
}

/// Runs `pass` as encoded with `mask` dropped: `Err` if Metal would refuse it.
fn run(p: &Pass, mask: u8, omit_depth: bool, psos: &[[u32; 8]]) -> Result<Seen, String> {
    let has = |set: u8, slot: usize| set & (1 << slot) != 0;
    let attached = p.bound & !mask;
    let pass_formats: [u32; 8] = std::array::from_fn(|slot| if has(attached, slot) { p.formats[slot] } else { 0 });
    if attached == 0 && !(p.depth && !omit_depth) {
        return Err("no attachment".into());
    }
    if let Some(pso) = psos.iter().find(|&&pso| pso != pass_formats) {
        return Err(format!("pipeline formats {pso:?} for a pass of {pass_formats:?}"));
    }
    // Dropped slots go as None; the others load (or clear) into the tile.
    let mut colors: Vec<Option<Value>> = (0..SLOTS)
        .map(|slot| {
            (has(p.bound, slot) && !has(mask, slot)).then_some(if has(p.clears, slot) { Value::Clear } else { Value::Old })
        })
        .collect();
    for (i, draw) in p.draws.iter().enumerate() {
        for (slot, color) in colors.iter_mut().enumerate() {
            if has(draw.writes, slot)
                && let Some(value) = color
            {
                *value = Value::Drawn(i);
            }
        }
    }
    let memory = (0..SLOTS).map(|slot| if has(p.bound, slot) { colors[slot].unwrap_or(Value::Old) } else { Value::Old }).collect::<Vec<_>>();
    // Folded into the store of the slot's attachment if there is one, else its own op after the pass.
    let resolved = p.resolve.map(|slot| match resolve_store(&mut colors, slot) {
        Some(value) => *value,
        None => memory[slot],
    });
    Ok(Seen { memory, resolved })
}

/// `TrimSafe` of Loopy's `TrimColor.tla` over the real planner: the trimmed
/// pass is valid for Metal and nothing anyone sees changes.
fn trim_is_safe(p: &Pass, mode: Mode) -> Result<(), TestCaseError> {
    let omit_depth = p.depth
        && omit_depth_attachment(
            true,
            p.bound != 0,
            p.depth_clear,
            p.draws.iter().map(|d| DepthUse { test: d.depth_test, twin: p.depthless_twins, ..DepthUse::default() }),
        );
    let depth = if p.depth { 252 } else { 0 };
    let foreign = p.formats.map(|f| match f {
        RGBA8 => RGBA16F,
        RGBA16F => RGBA8,
        other => other,
    });
    let stores: Vec<TrimTwins<[u32; 8]>> = p.draws.iter().map(|_| TrimTwins::default()).collect();
    let draws: Vec<_> = p
        .draws
        .iter()
        .zip(&stores)
        .map(|(d, twins)| Some(Draw { writes: d.writes, colors: p.formats, depth, stencil: 0, twins }))
        .collect();
    // A first pass asks for the twins of the mask the planner picks; each draw's
    // build then lands as the model says: none, exact, or for other formats.
    plan(Mode::Shadow, p.bound, p.clears, p.depth, omit_depth, &draws);
    for (d, store) in p.draws.iter().zip(&stores) {
        for key in wanted(store) {
            match d.twin {
                Twin::None => store.settle(key, Some(None)),
                Twin::Exact => store.settle(key, Some(Some(key.colors))),
                Twin::Foreign => {
                    let colors = std::array::from_fn(|slot| if key.colors[slot] == 0 { 0 } else { foreign[slot] });
                    let built = TrimKey { colors, ..key };
                    store.want(built);
                    store.settle(built, Some(Some(built.colors)));
                    store.settle(key, Some(None));
                }
            }
        }
    }
    let planned = plan(mode, p.bound, p.clears, p.depth, omit_depth, &draws);
    prop_assert_eq!(planned.mask & !p.bound, 0);
    if mode != Mode::On {
        prop_assert_eq!(planned.mask, 0);
    }
    let full = vec![p.formats; p.draws.len()];
    let base = run(p, 0, omit_depth, &full).map_err(TestCaseError::fail)?;
    // Each draw takes its twin of the mask, or its own pipeline without one.
    let psos: Vec<[u32; 8]> = draws
        .iter()
        .flatten()
        .map(|d| {
            if planned.mask == 0 {
                p.formats
            } else {
                d.twins.get(&d.key(planned.mask, omit_depth)).copied().unwrap_or(p.formats)
            }
        })
        .collect();
    let trimmed = run(p, planned.mask, omit_depth, &psos).map_err(TestCaseError::fail)?;
    prop_assert_eq!(trimmed, base);
    Ok(())
}

#[test]
fn trimmed_passes_see_and_leave_what_whole_ones_do() {
    let mut runner = TestRunner::new(Config { cases: 4096, failure_persistence: None, ..Config::default() });
    for mode in [Mode::On, Mode::Shadow] {
        runner.run(&pass(), |p| trim_is_safe(&p, mode)).unwrap();
    }
}

#[test]
fn the_model_reaches_trims_of_every_kind() {
    // The witnesses of TrimColor.tla: a trim, one of every color (depth left), and
    // one of a resolve source.
    let exact = |writes| ModelDraw { writes, depth_test: true, twin: Twin::Exact };
    let base = Pass {
        bound: 0b011,
        formats: [RGBA8, RGBA16F, 0, 0, 0, 0, 0, 0],
        depth: true,
        depth_clear: false,
        clears: 0,
        draws: vec![exact(0b001)],
        depthless_twins: false,
        resolve: Some(1),
    };
    for p in [base.clone(), Pass { draws: vec![exact(0)], ..base.clone() }] {
        trim_is_safe(&p, Mode::On).unwrap();
    }
    let stores = TrimTwins::default();
    let key = trim_key(base.formats, 252, 0, 0b011, false);
    stores.want(key);
    stores.settle(key, Some(Some(())));
    let all = plan(Mode::On, 0b011, 0, true, false, &[Some(Draw { writes: 0, colors: base.formats, depth: 252, stencil: 0, twins: &stores })]);
    assert_eq!(all.mask, 0b011, "every color of a pass with depth");
}
