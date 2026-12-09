//! `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` (`1`/`on`/`all`, `vec`, `ballot`, `atomic`; off by
//! default, W12-294): Apple AGX vector-load (`vm_ld3`/`vm_st3`), 32-bit `simd_ballot` +
//! `simd_prefix_exclusive_sum`, and compute uniform-address `vm_atomic_add` optimizations in
//! direct MSL (`victory_shader::msl::Options::agx_vec_ballot`).
//!
//! Off (unset, `0`, `off`, or any unrecognized value), every key, archive stem, and failure
//! fingerprint is unchanged. When on:
//! - compute and fragment `.vmsl` printer versions and direct archive keys are taken apart
//!   ([`apart`]) by mode and by `msl/agx_vec_ballot.rs`'s source ([`version`]), preserving shard
//!   byte `key[0]`;
//! - direct compute, render, and mesh archive stems carry `-agxvb` ([`archive_suffix`]), placed
//!   strictly before `-air`;
//! - the PSO failure fingerprint hashes the active stage modes ([`hash_failed`]).

use std::sync::OnceLock;

use victory_shader::msl::AgxVecBallotOpt;

/// Which stages run with `VICTORY_SHADER_AGX_VEC_BALLOT_OPT`: [`Self::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct AgxVecBallotStages {
    pub compute: AgxVecBallotOpt,
    pub fragment: AgxVecBallotOpt,
}

impl AgxVecBallotStages {
    /// The per-stage modes for `value` and the direct compute/fragment switches.
    /// Part C (`atomic`) is compute-only (gated off in fragments because of helper lanes), so
    /// `atomic`-only mode leaves fragment keys and archives unchanged (`Off`).
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let mode = AgxVecBallotOpt::parse(value);
        let fragment_mode = if mode.vec_on() || mode.ballot_on() { mode } else { AgxVecBallotOpt::Off };
        Self {
            compute: if compute { mode } else { AgxVecBallotOpt::Off },
            fragment: if fragment { fragment_mode } else { AgxVecBallotOpt::Off },
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn any(self) -> bool {
        self.compute.is_on() || self.fragment.is_on()
    }
}

/// Hash of `msl/agx_vec_ballot.rs` ([`victory_shader::msl::AGX_VEC_BALLOT_SOURCE`]), which the
/// default printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL agx vec ballot version")
            .update(victory_shader::msl::AGX_VEC_BALLOT_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `mode` is [`AgxVecBallotOpt::Off`]; otherwise a key derived from `key`,
/// `mode`'s canonical tag, and [`version`], preserving shard byte `key[0]`.
pub(super) fn apart(key: [u8; 32], mode: AgxVecBallotOpt) -> [u8; 32] {
    let Some(tag) = mode.key() else {
        return key;
    };
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL agx vec ballot v1");
    hash.update(version());
    hash.update(tag.as_bytes());
    hash.update(&[0]);
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// Archive stem suffix for a stage with `mode` active: `-agxvb`, or empty when off.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn archive_suffix(mode: AgxVecBallotOpt) -> &'static str {
    if mode.is_on() { "-agxvb" } else { "" }
}

/// Hash active stage modes into the PSO failure fingerprint. Off, nothing is hashed.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn hash_failed(build: &mut blake3::Hasher, stages: AgxVecBallotStages) {
    if stages.any() {
        build.update(b"VICTORY_SHADER_AGX_VEC_BALLOT_OPT=");
        build.update(stages.compute.key().unwrap_or("off").as_bytes());
        build.update(b":");
        build.update(stages.fragment.key().unwrap_or("off").as_bytes());
        build.update(&[0]);
        build.update(version());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFF: [Option<&str>; 8] =
        [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("true"), Some("2")];

    #[test]
    fn lever_parses_modes_and_requires_direct_stage() {
        for value in OFF {
            assert_eq!(AgxVecBallotStages::from_values(true, true, value), AgxVecBallotStages::default(), "{value:?}");
        }
        for (raw, expected_cs, expected_ps) in [
            ("1", AgxVecBallotOpt::All, AgxVecBallotOpt::All),
            (" on ", AgxVecBallotOpt::All, AgxVecBallotOpt::All),
            ("ALL", AgxVecBallotOpt::All, AgxVecBallotOpt::All),
            ("vec", AgxVecBallotOpt::Vec, AgxVecBallotOpt::Vec),
            ("ballot", AgxVecBallotOpt::Ballot, AgxVecBallotOpt::Ballot),
            // Part C (`atomic`) is compute-only; fragment stays Off so fragment keys/archives stay unchanged.
            ("atomic", AgxVecBallotOpt::Atomic, AgxVecBallotOpt::Off),
        ] {
            assert_eq!(
                AgxVecBallotStages::from_values(true, true, Some(raw)),
                AgxVecBallotStages { compute: expected_cs, fragment: expected_ps }
            );
            assert_eq!(
                AgxVecBallotStages::from_values(false, false, Some(raw)),
                AgxVecBallotStages::default()
            );
            assert_eq!(
                AgxVecBallotStages::from_values(true, false, Some(raw)),
                AgxVecBallotStages { compute: expected_cs, fragment: AgxVecBallotOpt::Off }
            );
            assert_eq!(
                AgxVecBallotStages::from_values(false, true, Some(raw)),
                AgxVecBallotStages { compute: AgxVecBallotOpt::Off, fragment: expected_ps }
            );
        }
    }

    #[test]
    fn apart_preserves_shard_and_separates_every_mode() {
        use super::super::{metal_direct_msl_fast_bounds as fb, metal_direct_msl_lean as lean};
        let modes = [
            AgxVecBallotOpt::Off,
            AgxVecBallotOpt::All,
            AgxVecBallotOpt::Vec,
            AgxVecBallotOpt::Ballot,
            AgxVecBallotOpt::Atomic,
        ];
        for key in [[0u8; 32], [5u8; 32], *blake3::hash(b"agxvb").as_bytes()] {
            assert_eq!(apart(key, AgxVecBallotOpt::Off), key);
            let derived: Vec<[u8; 32]> = modes.iter().map(|&m| apart(key, m)).collect();
            for (i, a) in derived.iter().enumerate() {
                assert_eq!(a[0], key[0], "shard byte preserved");
                for b in &derived[i + 1..] {
                    assert_ne!(a, b);
                }
            }
            assert_ne!(apart(key, AgxVecBallotOpt::All), lean::apart(key, true));
            assert_ne!(apart(key, AgxVecBallotOpt::All), fb::apart(key, true));
        }

        // Archive suffix is empty when off, `-agxvb` for every active mode.
        assert_eq!(archive_suffix(AgxVecBallotOpt::Off), "");
        for mode in [AgxVecBallotOpt::All, AgxVecBallotOpt::Vec, AgxVecBallotOpt::Ballot, AgxVecBallotOpt::Atomic] {
            assert_eq!(archive_suffix(mode), "-agxvb");
        }

        // Failure fingerprint is unchanged when both stages are off and distinct for active modes.
        let fp = |stages: AgxVecBallotStages| {
            let mut build = blake3::Hasher::new();
            build.update(b"base");
            hash_failed(&mut build, stages);
            build.finalize()
        };
        let base_fp = blake3::Hasher::new().update(b"base").finalize();
        assert_eq!(fp(AgxVecBallotStages::default()), base_fp);
        let stage_cases = [
            AgxVecBallotStages::default(),
            AgxVecBallotStages::from_values(true, true, Some("all")),
            AgxVecBallotStages::from_values(true, true, Some("vec")),
            AgxVecBallotStages::from_values(true, true, Some("ballot")),
            AgxVecBallotStages::from_values(true, true, Some("atomic")),
            AgxVecBallotStages::from_values(true, false, Some("all")),
            AgxVecBallotStages::from_values(false, true, Some("all")),
        ];
        for (i, a) in stage_cases.iter().enumerate() {
            for b in &stage_cases[i + 1..] {
                assert_ne!(fp(*a), fp(*b), "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn printer_version_leaves_agx_vec_ballot_source_out() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::AGX_VEC_BALLOT_SOURCE));
        assert!(victory_shader::msl::AGX_VEC_BALLOT_SOURCE.contains("pub(super) fn vec_helpers("));
    }
}
