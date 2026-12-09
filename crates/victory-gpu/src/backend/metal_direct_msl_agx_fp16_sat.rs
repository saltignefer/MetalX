//! `VICTORY_SHADER_AGX_FP16_SAT_OPT` (W12-293): Direct MSL key separation and archive stem
//! tagging (`-agxfp`, strictly before `-air`) for Apple AGX G15 16-bit packing / exact
//! `fma(half)` / free `.abs`/`.neg` (`fp16`) and free `.sat` clamp / known-bits `mul24` shift
//! elision (`sat`).
//!
//! Off (`0`, `off`, unset, or unrecognized), every key, file name, and fingerprint is unchanged.

use victory_shader::emit::AgxFp16SatOpt;

/// Which stages run under `VICTORY_SHADER_AGX_FP16_SAT_OPT`: [`AgxFp16Sat::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct AgxFp16Sat {
    pub compute: AgxFp16SatOpt,
    pub fragment: AgxFp16SatOpt,
}

impl AgxFp16Sat {
    /// The per-stage modes for the lever's `value` and the direct compute/fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let mode = AgxFp16SatOpt::parse(value);
        Self {
            compute: if compute { mode } else { AgxFp16SatOpt::Off },
            fragment: if fragment { mode } else { AgxFp16SatOpt::Off },
        }
    }
}

/// `key` unchanged when `mode` is `Off`; otherwise a key derived from `key` and `mode`'s
/// canonical tag (`fp16`, `sat`, `all`), preserving shard byte `key[0]`.
pub(super) fn apart(key: [u8; 32], mode: AgxFp16SatOpt) -> [u8; 32] {
    let Some(tag) = mode.key() else {
        return key;
    };
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL agx fp16 sat opt v1");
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

/// Archive stem tag for an active stage: `-agxfp`, or empty when `Off`.
pub(super) fn archive_suffix(mode: AgxFp16SatOpt) -> &'static str {
    if mode.is_on() { "-agxfp" } else { "" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apart_preserves_shard_byte_and_separates_modes() {
        let base = [0x42u8; 32];
        assert_eq!(apart(base, AgxFp16SatOpt::Off), base);
        let fp16 = apart(base, AgxFp16SatOpt::Fp16);
        let sat = apart(base, AgxFp16SatOpt::Sat);
        let all = apart(base, AgxFp16SatOpt::All);
        for k in [fp16, sat, all] {
            assert_eq!(k[0], base[0], "shard byte must be preserved");
            assert_ne!(k, base);
        }
        assert_ne!(fp16, sat);
        assert_ne!(fp16, all);
        assert_ne!(sat, all);
    }

    #[test]
    fn stages_gate_by_direct_msl_and_suffix_is_agxfp() {
        assert_eq!(
            AgxFp16Sat::from_values(false, false, Some("1")),
            AgxFp16Sat::default()
        );
        assert_eq!(
            AgxFp16Sat::from_values(true, false, Some("fp16")),
            AgxFp16Sat { compute: AgxFp16SatOpt::Fp16, fragment: AgxFp16SatOpt::Off }
        );
        assert_eq!(
            AgxFp16Sat::from_values(false, true, Some("sat")),
            AgxFp16Sat { compute: AgxFp16SatOpt::Off, fragment: AgxFp16SatOpt::Sat }
        );
        assert_eq!(archive_suffix(AgxFp16SatOpt::Off), "");
        assert_eq!(archive_suffix(AgxFp16SatOpt::Fp16), "-agxfp");
        assert_eq!(archive_suffix(AgxFp16SatOpt::Sat), "-agxfp");
        assert_eq!(archive_suffix(AgxFp16SatOpt::All), "-agxfp");
    }
}
