//! `VICTORY_SHADER_OWN_INDEX_WATERFALL` ([`super::super::own_index_waterfall`]), on the
//! register-index waterfall programs of `exact_loop_tests` (`CS_PrescalarizeLightLoop`'s shape).
use super::super::own_index_waterfall as own;
use super::*;

/// The `simd_broadcast_first` calls (the first-lane reads) in the MSL the translation of `p`
/// prints as, with its DXIL.
fn first_lane_reads(native: &crate::native::NativeProgram, p: &Program, proven: bool, switch: bool) -> (usize, usize) {
    use crate::msl;
    let (dxil, kernels) = msl::capture(|| emit(native, p, proven, switch));
    let dxil = dxil.expect("a translation");
    let kernel = kernels.into_iter().rev().find(|(d, _)| *d == dxil).and_then(|(_, k)| k.ok()).expect("a kernel");
    let layout: Vec<msl::Location> = kernel
        .roots()
        .iter()
        .enumerate()
        .map(|(i, r)| msl::Location {
            binding: match *r {
                msl::Root::UserData => msl::Binding::UserData,
                msl::Root::Cbv(n) => msl::Binding::RootCbv(n),
                msl::Root::Srv(n) => msl::Binding::RootSrv(n),
                msl::Root::Uav(n) => msl::Binding::RootUav(n),
                msl::Root::StaticSamplers => msl::Binding::StaticSamplers,
            },
            offset: (i as u32) * 8,
        })
        .collect();
    let source = kernel.source(&layout, msl::MathMode::Safe).expect("MSL");
    (source.matches("simd_broadcast_first").count(), dxil.len())
}

fn waterfall(leak: bool) -> (crate::native::NativeProgram, Program) {
    program(&sky_loop(Shape { extra: Extra::IndexWaterfall { leak }, ..NONE }))
}

/// The translation of `p` on a host wave of 32, in the proven exact form or not.
fn emit(native: &crate::native::NativeProgram, p: &Program, proven: bool, switch: bool) -> Option<Vec<u8>> {
    own::with_on(switch, || {
        exact_loop::with_proven(proven, || exact_loop::with_on(proven, || emit_on_wave32(native, p)))
    })
    .map(|s| s.dxil)
    .ok()
}

#[test]
fn the_switch_is_off_unless_one_or_on() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("junk")] {
        assert!(!own::on_for(off), "{off:?}");
    }
    for on in [Some("1"), Some("on"), Some(" on ")] {
        assert!(own::on_for(on), "{on:?}");
    }
    assert_eq!(own::with_on(false, own::key), None, "off adds nothing to the cache key");
    assert!(own::with_on(true, own::key).is_some());
}

#[test]
fn only_a_waterfall_read_is_taken_and_only_while_on() {
    let (_, p) = waterfall(false);
    let found = super::super::lower::first_lane::index_waterfalls_of(&p);
    assert_eq!(found.len(), 1);
    assert_eq!(own::with_on(true, || own::reads(&p)), found);
    assert!(own::with_on(false, || own::reads(&p)).is_empty());
    // the index read past the loop: not a waterfall, so nothing changes
    let (native, p) = waterfall(true);
    assert!(own::with_on(true, || own::reads(&p)).is_empty());
    for proven in [false, true] {
        assert_eq!(emit(&native, &p, proven, true), emit(&native, &p, proven, false));
    }
}

/// Off, every form translates byte for byte as without the switch.
#[test]
fn off_changes_no_translation() {
    let (native, p) = waterfall(false);
    for proven in [false, true] {
        // (the switch as the environment leaves it: unset in tests)
        let unset = exact_loop::with_proven(proven, || exact_loop::with_on(proven, || emit_on_wave32(&native, &p)))
            .map(|s| s.dxil)
            .ok();
        assert!(unset.is_some());
        assert_eq!(emit(&native, &p, proven, false), unset);
    }
    for shape in ACCEPTED {
        let (native, p) = program(&sky_loop(shape));
        assert!(super::super::lower::first_lane::index_waterfalls_of(&p).is_empty());
        assert_eq!(emit(&native, &p, true, true), emit(&native, &p, true, false), "a program without a waterfall");
    }
}

/// On, the direct wave32 form reads no first lane for the waterfall: the loop folds to one
/// round, and the module is smaller.
#[test]
fn on_the_proven_form_drops_the_first_lane_read() {
    let (native, p) = waterfall(false);
    let (off, off_len) = first_lane_reads(&native, &p, true, false);
    let (on, on_len) = first_lane_reads(&native, &p, true, true);
    assert!(off > 0, "the waterfall reads the first lane");
    assert_eq!(on, 0, "each lane takes its own index");
    assert!(on_len < off_len, "{on_len} < {off_len}");
}

/// On, the scheduled form (not proven) translates too, with fewer first-lane reads.
#[test]
fn on_the_scheduled_form_translates_with_fewer_reads() {
    let (native, p) = waterfall(false);
    let (off, _) = first_lane_reads(&native, &p, false, false);
    let (on, _) = first_lane_reads(&native, &p, false, true);
    assert!(on < off, "{on} < {off}");
}
