//! `VICTORY_SHADER_DMSL_BOUNDS_V2=1` (or `on`; off by default, W12-250): direct MSL compute
//! kernels and direct fragments enable lossless raw/root bounds-check collapse, single-`rem`
//! vector helpers, same-BB/dominator base-offset coalescing and fragment descriptor caching
//! ([`victory_shader::msl::Options::bounds_v2`]). Read only with direct compute
//! (`VICTORY_SHADER_DIRECT_MSL`) or direct fragments (`VICTORY_SHADER_DIRECT_MSL_PS`) on.
//!
//! The source differs from the one without it for the same DXIL, so with the lever on:
//! - the compute and fragment `.vmsl` printer versions are taken apart ([`apart`]), under a
//!   tag that hashes the bounds-v2 pass's own source ([`version`], `msl/bounds_v2.rs`, which
//!   the plain printer version leaves out), so no `.vmsl` entry or `.dmsl.metallib` is shared;
//! - the direct compute and fragment archive keys are taken apart the same way, and the
//!   direct compute, render and mesh archive files carry `-fb2` ([`archive_suffix`]);
//! - the PSO failure fingerprint takes the lever ([`hash_failed`]).
//!
//! Off (unset, `0` or anything but `1`/`on`), every key, file name and fingerprint is as
//! before the lever.

use std::sync::OnceLock;

/// Which stages print with bounds v2: [`BoundsV2::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct BoundsV2 {
    pub compute: bool,
    pub fragment: bool,
}

/// A lever value turns it on only when it is `1` or `on`, trimmed: the launcher's
/// `OFF_UNLESS_ON_LEVERS` reading (`launcher/macos/src/runtime.rs`) and `msl_why`'s
/// ([`victory_shader::msl::bounds_v2_lever_on`]).
pub(super) fn on_for(value: Option<&str>) -> bool {
    victory_shader::msl::bounds_v2_lever_on(value)
}

impl BoundsV2 {
    /// The stages for the lever's `value` and the direct compute and fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let on = on_for(value);
        BoundsV2 { compute: compute && on, fragment: fragment && on }
    }

    fn any(self) -> bool {
        self.compute || self.fragment
    }
}

/// What identifies the bounds-v2 pass's own source (`msl/bounds_v2.rs`,
/// [`victory_shader::msl::BOUNDS_V2_SOURCE`]), which the printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL bounds v2 version")
            .update(victory_shader::msl::BOUNDS_V2_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `on` is off; otherwise a key derived from it and the bounds-v2 pass's
/// [`version`], with the same first byte (shard). Applied to the compute and fragment printer
/// versions of the `.vmsl` keys and to the direct archive keys.
pub(super) fn apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL bounds v2");
    hash.update(version());
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// What an archive file name of a bounds-v2 stage ends with: `-fb2`, or nothing off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-fb2" } else { "" }
}

/// The PSO failure fingerprint takes each bounds-v2 stage: a pipeline that failed without
/// the lever is built again with it. Off, nothing is hashed.
pub(super) fn hash_failed(build: &mut blake3::Hasher, bounds_v2: BoundsV2) {
    if bounds_v2.any() {
        build.update(b"VICTORY_SHADER_DMSL_BOUNDS_V2=1");
        build.update(&[u8::from(bounds_v2.compute), u8::from(bounds_v2.fragment)]);
        build.update(version());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFF: [Option<&str>; 9] =
        [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2"), Some("ON"), Some("01")];
    const ON: [Option<&str>; 4] = [Some("1"), Some(" 1"), Some("on"), Some(" on\n")];

    #[test]
    fn the_lever_takes_one_and_on_and_needs_a_direct_switch() {
        for value in OFF {
            assert_eq!(BoundsV2::from_values(true, true, value), BoundsV2::default(), "{value:?}");
        }
        for value in ON {
            assert_eq!(BoundsV2::from_values(true, true, value), BoundsV2 { compute: true, fragment: true });
            assert_eq!(BoundsV2::from_values(false, false, value), BoundsV2::default(), "{value:?}");
            assert_eq!(BoundsV2::from_values(true, false, value), BoundsV2 { compute: true, fragment: false });
            assert_eq!(BoundsV2::from_values(false, true, value), BoundsV2 { compute: false, fragment: true });
        }
    }

    #[test]
    fn off_keeps_every_key_and_on_takes_them_apart() {
        use super::super::metal_direct_msl_fast_bounds as fb;
        for key in [[0u8; 32], [7u8; 32], *blake3::hash(b"direct").as_bytes()] {
            assert_eq!(apart(key, false), key);
            let on = apart(key, true);
            assert_ne!(on, key);
            assert_eq!(on[0], key[0], "same shard");
            assert_eq!(on, apart(key, true), "stable");
            let all = [key, fb::apart(key, true), on, apart(fb::apart(key, true), true)];
            for (i, a) in all.iter().enumerate() {
                for b in &all[i + 1..] {
                    assert_ne!(a, b);
                }
            }
        }
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-fb2");
        let fingerprint = |bounds_v2: BoundsV2| {
            let mut build = blake3::Hasher::new();
            build.update(b"base");
            hash_failed(&mut build, bounds_v2);
            build.finalize()
        };
        assert_eq!(fingerprint(BoundsV2::default()), blake3::Hasher::new().update(b"base").finalize());
        let all = [
            BoundsV2::default(),
            BoundsV2 { compute: true, fragment: false },
            BoundsV2 { compute: false, fragment: true },
            BoundsV2 { compute: true, fragment: true },
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(fingerprint(*a), fingerprint(*b), "{a:?} {b:?}");
            }
        }
        assert_ne!(version(), fb::version());
    }

    #[test]
    fn the_printer_version_leaves_the_bounds_v2_source_out() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::BOUNDS_V2_SOURCE));
        assert!(victory_shader::msl::BOUNDS_V2_SOURCE.contains("static inline uint4 vm_ld4_v2("));
    }
}
