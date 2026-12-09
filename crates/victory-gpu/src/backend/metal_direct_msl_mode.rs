//! Which compute programs `VICTORY_SHADER_DIRECT_MSL` sends to direct MSL
//! ([`super::metal_direct_msl`]): `1` every one, `rt_only` only those with a lifted ray query.
//!
//! Kept apart from [`super::metal_direct_msl_cache`], whose source is hashed into every
//! `.vmsl` key, and outside the translator, whose sources key the DXIL cache: the mode changes
//! no printed source and no translation, so neither cache moves with it.

use victory_shader::{Container, FourCC};

/// Which compute programs `VICTORY_SHADER_DIRECT_MSL` asks to print ([`mode_for`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// Unset, `0` or anything unknown: none.
    Off,
    /// `1`: every compute program.
    All,
    /// `rt_only`: only programs with a lifted ray query ([`has_ray_query`]), and only with
    /// `VICTORY_SHADER_RT_OPT=1` (`super::metal_direct_msl::rays`); every other program never
    /// comes near direct MSL (no `.vmsl` lookup, print or compile) and keeps MSC's pipeline.
    RtOnly,
}

/// [`Mode`] for the variable's `value`: `1` and `rt_only` exactly, anything else off.
pub(super) fn mode_for(value: Option<&str>) -> Mode {
    match value {
        Some("1") => Mode::All,
        Some("rt_only") => Mode::RtOnly,
        _ => Mode::Off,
    }
}

/// Whether direct compute runs in `mode` with ray queries `rays` on: always for [`Mode::All`],
/// only with them for [`Mode::RtOnly`] (without, every ray query is refused, so it would print
/// nothing it then compiled).
pub(super) fn compute_on(mode: Mode, rays: bool) -> bool {
    match mode {
        Mode::Off => false,
        Mode::All => true,
        Mode::RtOnly => rays,
    }
}

/// Whether a program with a ray query or not (`has_ray_query`, asked only for
/// [`Mode::RtOnly`]) is asked for in `mode`, the switch on (`super::metal_direct_msl::enabled`).
pub(super) fn asks(mode: Mode, has_ray_query: impl FnOnce() -> bool) -> bool {
    match mode {
        Mode::Off => false,
        Mode::All => true,
        Mode::RtOnly => has_ray_query(),
    }
}

/// `D3D_SHADER_REQUIRES_RAYTRACING_TIER_1_1` in `SFI0`.
const RAYTRACING_TIER_1_1: u64 = 0x10_0000;

/// Whether the translated DXIL container `dxil` has a lifted ray query: the translator
/// declares inline ray tracing in `SFI0` exactly when it lifts a traversal into one (the lift
/// sets the flag; a lift that falls back leaves it clear). Read from the container header
/// alone, so a disk-cache hit answers without parsing the program.
pub(super) fn has_ray_query(dxil: &[u8]) -> bool {
    Container::parse(dxil)
        .ok()
        .and_then(|container| container.part(FourCC::SFI0).and_then(|part| part.data.get(..8)?.try_into().ok()))
        .is_some_and(|features: [u8; 8]| u64::from_le_bytes(features) & RAYTRACING_TIER_1_1 != 0)
}

/// Mixes `rt_only` (direct compute on in [`Mode::RtOnly`]) into the PSO failure cache's
/// fingerprint (`FailedPsos::open`). A program `rt_only` leaves on MSC is recorded under its
/// MSC key, where `1` would have tried direct MSL first: a failure recorded under `rt_only`
/// must never stop `1` from trying. Off and `1` hash nothing here, so their fingerprints are
/// as before the mode.
pub(super) fn hash_rt_only(build: &mut blake3::Hasher, rt_only: bool) {
    if rt_only {
        build.update(b"VICTORY_SHADER_DIRECT_MSL=rt_only");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn direct_msl_reads_one_and_rt_only_and_nothing_else() {
        assert_eq!(mode_for(None), Mode::Off);
        for off in ["", "0", "2", "on", "true", "RT_ONLY", "rt-only", "rt_only ", " 1", "1\n", "rt"] {
            assert_eq!(mode_for(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(mode_for(Some("1")), Mode::All);
        assert_eq!(mode_for(Some("rt_only")), Mode::RtOnly);
    }

    /// `rt_only` runs only with `VICTORY_SHADER_RT_OPT=1`: without it every ray query is
    /// refused, so it would print nothing. `1` runs with or without; off never.
    #[test]
    fn rt_only_runs_only_with_rt_opt() {
        for rays in [false, true] {
            assert!(!compute_on(Mode::Off, rays));
            assert!(compute_on(Mode::All, rays));
            assert_eq!(compute_on(Mode::RtOnly, rays), rays);
        }
        assert!(!compute_on(mode_for(Some("rt_only")), false));
        assert!(compute_on(mode_for(Some("rt_only")), true));
    }

    /// Under `rt_only` only a program with a ray query is asked for; a program without one is
    /// skipped before any `.vmsl` lookup. `1` asks for every program without looking.
    #[test]
    fn rt_only_asks_only_for_ray_query_programs() {
        let looked = Cell::new(0);
        let with = |has: bool| {
            let looked = &looked;
            move || {
                looked.set(looked.get() + 1);
                has
            }
        };
        assert!(!asks(Mode::RtOnly, with(false)), "a plain compute program stays on MSC");
        assert!(asks(Mode::RtOnly, with(true)), "a ray query program is asked");
        assert_eq!(looked.get(), 2);
        assert!(asks(Mode::All, with(false)));
        assert!(asks(Mode::All, with(true)));
        assert!(!asks(Mode::Off, with(true)));
        assert_eq!(looked.get(), 2, "only rt_only reads the program");
    }

    /// A DXBC container of `parts`, as `victory_shader::dxbc` reads it.
    fn container(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
        let header = 32 + 4 * parts.len();
        let mut offsets = Vec::new();
        let mut body = Vec::new();
        for (fourcc, data) in parts {
            offsets.push((header + body.len()) as u32);
            body.extend_from_slice(&fourcc.0);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let mut bytes = b"DXBC".to_vec();
        bytes.extend_from_slice(&[0; 16]);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&((header + body.len()) as u32).to_le_bytes());
        bytes.extend_from_slice(&(parts.len() as u32).to_le_bytes());
        for offset in offsets {
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        bytes.extend_from_slice(&body);
        bytes
    }

    #[test]
    fn only_inline_ray_tracing_reads_as_a_ray_query() {
        let sfi0 = |features: u64| container(&[(FourCC::SFI0, &features.to_le_bytes())]);
        assert!(has_ray_query(&sfi0(RAYTRACING_TIER_1_1)));
        assert!(has_ray_query(&sfi0(RAYTRACING_TIER_1_1 | 0x200 | 0x200_0000)));
        assert!(!has_ray_query(&sfi0(0)));
        assert!(!has_ray_query(&sfi0(0x200 | 0x200_0000 | 0x40_0000)));
        assert!(!has_ray_query(&container(&[])), "no SFI0");
        assert!(!has_ray_query(&container(&[(FourCC::SFI0, &[0xff; 4])])), "a short SFI0");
        assert!(!has_ray_query(b"not a container"));
    }

    /// The PSO failure fingerprint's direct MSL tail, as `FailedPsos::open` builds it from
    /// `VICTORY_SHADER_DIRECT_MSL` and `VICTORY_SHADER_RT_OPT`.
    fn failure_tail(mode: Option<&str>, rt_opt: Option<&str>) -> blake3::Hash {
        let mode = mode_for(mode);
        let rays = rt_opt == Some("1");
        let on = compute_on(mode, rays);
        let mut build = blake3::Hasher::new();
        // `metal_direct_msl::hash_rays`.
        if on && rays {
            build.update(b"VICTORY_SHADER_RT_OPT=1");
        }
        hash_rt_only(&mut build, on && mode == Mode::RtOnly);
        build.finalize()
    }

    /// `rt_only` records its failures apart from `1`, so a program `rt_only` left on MSC can
    /// never stop `1` from trying direct MSL; off and `1` keep their fingerprints exactly.
    #[test]
    fn rt_only_records_pso_failures_apart_from_one() {
        let rt_only = failure_tail(Some("rt_only"), Some("1"));
        let one = failure_tail(Some("1"), Some("1"));
        assert_ne!(rt_only, one);
        let mut baseline = blake3::Hasher::new();
        baseline.update(b"VICTORY_SHADER_RT_OPT=1");
        assert_eq!(one, baseline.finalize(), "1 + RT_OPT=1 as before rt_only");
        let empty = blake3::Hasher::new().finalize();
        assert_eq!(failure_tail(Some("1"), None), empty, "1 as before rt_only");
        assert_eq!(failure_tail(None, None), empty, "off as before rt_only");
        assert_eq!(failure_tail(None, Some("1")), empty, "off with RT_OPT=1 as before");
        // `rt_only` without RT_OPT is off, and records as off does.
        assert_eq!(failure_tail(Some("rt_only"), None), empty);
    }
}
