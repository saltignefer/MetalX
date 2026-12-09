//! `VICTORY_SHADER_AGX_SPILL_UNIFORM` (default off; `1`/`on`/`all`, `spill`, `uniform`, W12-284):
//! Direct MSL cache keys, archive stems, and PSO failure fingerprints for AGX uniform-base bounds.
//!
//! - Only the `uniform` half (`1`/`on`/`all`/`uniform`) changes Direct MSL output for a given
//!   DXIL (`spill`-only changes DXIL itself, which `shader_cache::hash_agx_spill_uniform` already
//!   keys apart). Therefore Direct MSL `.vmsl` versions, PSO archive keys, and `-agxun` archive
//!   stems are gated strictly on Direct MSL stage enablement + `mode.uniform()`, mirroring
//!   `metal_direct_msl_lean` and `metal_direct_msl_fast_bounds`.
//! - When off (or `spill`-only for Direct MSL), every Direct MSL key and archive stem is
//!   byte-for-byte unchanged.

use std::sync::OnceLock;

use victory_shader::emit::AgxSpillUniform;

/// Which Direct MSL stages print with AGX uniform-base bounds (`Options::agx_uniform`):
/// [`AgxUniform::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct AgxUniform {
    pub compute: bool,
    pub fragment: bool,
}

impl AgxUniform {
    /// The stages for `mode` and the direct compute and fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, mode: AgxSpillUniform) -> Self {
        let on = mode.uniform();
        Self { compute: compute && on, fragment: fragment && on }
    }
}

/// What identifies `msl/agx_uniform.rs` ([`victory_shader::msl::AGX_UNIFORM_SOURCE`]), which the
/// plain printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL agx uniform version")
            .update(victory_shader::msl::AGX_UNIFORM_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `on` is off; otherwise a key derived from it and [`version`], keeping the
/// first byte (shard). Applied to the compute and fragment `.vmsl` printer versions and to the
/// direct compute and fragment archive keys.
pub(super) fn apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL agx uniform v1");
    hash.update(version());
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// What an archive file name of an AGX uniform-base Direct MSL stage ends with (before `-air`):
/// `-agxun`, or nothing off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-agxun" } else { "" }
}

/// The PSO failure fingerprint takes `spill` and/or active Direct MSL `stages`; when neither is
/// active, nothing is hashed.
pub(super) fn hash_failed(build: &mut blake3::Hasher, stages: AgxUniform, mode: AgxSpillUniform) {
    if !mode.spill() && !stages.compute && !stages.fragment {
        return;
    }
    build.update(b"VICTORY_SHADER_AGX_SPILL_UNIFORM=");
    build.update(&[u8::from(mode.spill()), u8::from(stages.compute), u8::from(stages.fragment)]);
    if stages.compute || stages.fragment {
        build.update(version());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_and_spill_only_keep_direct_msl_keys_and_stages_stay_gated() {
        assert_eq!(AgxUniform::from_values(true, true, AgxSpillUniform::Off), AgxUniform::default());
        assert_eq!(AgxUniform::from_values(true, true, AgxSpillUniform::Spill), AgxUniform::default());
        assert_eq!(AgxUniform::from_values(false, false, AgxSpillUniform::All), AgxUniform::default());
        assert_eq!(
            AgxUniform::from_values(true, false, AgxSpillUniform::Uniform),
            AgxUniform { compute: true, fragment: false }
        );
        assert_eq!(
            AgxUniform::from_values(false, true, AgxSpillUniform::All),
            AgxUniform { compute: false, fragment: true }
        );

        for key in [[0u8; 32], [7u8; 32], *blake3::hash(b"direct").as_bytes()] {
            assert_eq!(apart(key, false), key);
            let derived = apart(key, true);
            assert_eq!(derived[0], key[0], "same shard");
            assert_ne!(derived, key);
        }
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-agxun");

        let fp = |stages: AgxUniform, mode: AgxSpillUniform| {
            let mut b = blake3::Hasher::new();
            b.update(b"base");
            hash_failed(&mut b, stages, mode);
            b.finalize()
        };
        let base = blake3::Hasher::new().update(b"base").finalize();
        assert_eq!(fp(AgxUniform::default(), AgxSpillUniform::Off), base);
        assert_eq!(fp(AgxUniform::default(), AgxSpillUniform::Uniform), base);
        let configs = [
            (AgxUniform::default(), AgxSpillUniform::Off),
            (AgxUniform::default(), AgxSpillUniform::Spill),
            (AgxUniform { compute: true, fragment: false }, AgxSpillUniform::Uniform),
            (AgxUniform { compute: false, fragment: true }, AgxSpillUniform::Uniform),
            (AgxUniform { compute: true, fragment: true }, AgxSpillUniform::Uniform),
            (AgxUniform { compute: true, fragment: true }, AgxSpillUniform::All),
        ];
        for (i, &(sa, ma)) in configs.iter().enumerate() {
            for &(sb, mb) in &configs[i + 1..] {
                assert_ne!(fp(sa, ma), fp(sb, mb), "{sa:?}/{ma:?} vs {sb:?}/{mb:?}");
            }
        }
    }

    #[test]
    fn printer_version_leaves_agx_uniform_source_out() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::AGX_UNIFORM_SOURCE));
        assert!(victory_shader::msl::AGX_UNIFORM_SOURCE.contains("static inline uint4 vm_crow("));
    }
}
