#![cfg_attr(not(windows), allow(dead_code))]
//! `VICTORY_SHADER_DMSL_TEX_READ_OPT` (`0`/`off` default; `hoist` = Tiers 1+2; `1`/`hw`/`on` =
//! Tiers 1+2+3, W12-255): lossless SRV `texture.read` bounds-guard optimizations
//! ([`victory_shader::msl::Options::tex_read`]). Read only with direct compute
//! (`VICTORY_SHADER_DIRECT_MSL`) or direct fragments (`VICTORY_SHADER_DIRECT_MSL_PS`) on.
//!
//! With the lever enabled:
//! - the compute and fragment `.vmsl` printer versions are taken apart ([`apart`]), per mode
//!   (`hoist` vs `hw`), hashing `msl/tex_read.rs` ([`version`], which the plain printer version
//!   leaves out), so no `.vmsl` entry or `.dmsl.metallib` is shared across modes;
//! - the direct compute and fragment archive keys are taken apart the same way, and archive
//!   files carry `-trh` (`hoist`) or `-tr` (`hw`) before `-air` ([`archive_suffix`]);
//! - the PSO failure fingerprint takes the lever ([`hash_failed`]).
//!
//! Off (unset, `0`, `off` or anything else), every key, file name and fingerprint is unchanged.

use std::sync::OnceLock;

pub(crate) use victory_shader::msl::TexReadOpt;

/// Which mode each direct MSL stage uses: [`TexRead::default`] is both `Off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct TexRead {
    pub compute: TexReadOpt,
    pub fragment: TexReadOpt,
}

/// Parses `VICTORY_SHADER_DMSL_TEX_READ_OPT` (`1`/`hw`/`on` -> `Hw`, `hoist` -> `Hoist`,
/// else `Off`).
pub(super) fn mode_for(value: Option<&str>) -> TexReadOpt {
    victory_shader::msl::tex_read_opt_mode(value)
}

impl TexRead {
    /// The per-stage modes for `value` and the direct compute / fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let mode = mode_for(value);
        Self {
            compute: if compute { mode } else { TexReadOpt::Off },
            fragment: if fragment { mode } else { TexReadOpt::Off },
        }
    }

    pub(super) fn any(self) -> bool {
        self.compute.is_on() || self.fragment.is_on()
    }

    pub(super) fn any_hw(self) -> bool {
        self.compute.is_hw() || self.fragment.is_hw()
    }
}

/// Hash of `msl/tex_read.rs` ([`victory_shader::msl::TEX_READ_SOURCE`]), which the plain
/// printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL tex read opt version")
            .update(victory_shader::msl::TEX_READ_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `mode == Off`; otherwise derived from `key`, `mode` and [`version`],
/// preserving the shard byte `key[0]`.
pub(super) fn apart(key: [u8; 32], mode: TexReadOpt) -> [u8; 32] {
    let context = match mode {
        TexReadOpt::Off => return key,
        TexReadOpt::Hoist => "victory-gpu direct MSL tex read hoist v1",
        TexReadOpt::Hw => "victory-gpu direct MSL tex read hw v1",
    };
    let mut hash = blake3::Hasher::new_derive_key(context);
    hash.update(version());
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// Archive suffix for `mode`: `""` (`Off`), `"-trh"` (`Hoist`), or `"-tr"` (`Hw`).
pub(super) fn archive_suffix(mode: TexReadOpt) -> &'static str {
    mode.archive_suffix()
}

/// The PSO failure fingerprint takes each active stage's mode; off, nothing is hashed.
pub(super) fn hash_failed(build: &mut blake3::Hasher, stages: TexRead) {
    if stages.any() {
        build.update(b"VICTORY_SHADER_DMSL_TEX_READ_OPT");
        build.update(&[stages.compute as u8, stages.fragment as u8]);
        build.update(version());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lever_modes_require_a_direct_stage() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("2")] {
            assert_eq!(TexRead::from_values(true, true, off), TexRead::default(), "{off:?}");
        }
        for hoist in ["hoist", " HOIST\n"] {
            assert_eq!(
                TexRead::from_values(true, true, Some(hoist)),
                TexRead { compute: TexReadOpt::Hoist, fragment: TexReadOpt::Hoist }
            );
            assert_eq!(TexRead::from_values(false, false, Some(hoist)), TexRead::default());
            assert_eq!(
                TexRead::from_values(true, false, Some(hoist)),
                TexRead { compute: TexReadOpt::Hoist, fragment: TexReadOpt::Off }
            );
        }
        for hw in ["1", " 1 ", "hw", "HW", "on", " on "] {
            assert_eq!(
                TexRead::from_values(true, true, Some(hw)),
                TexRead { compute: TexReadOpt::Hw, fragment: TexReadOpt::Hw }
            );
            assert_eq!(TexRead::from_values(false, false, Some(hw)), TexRead::default());
            assert_eq!(
                TexRead::from_values(false, true, Some(hw)),
                TexRead { compute: TexReadOpt::Off, fragment: TexReadOpt::Hw }
            );
        }
    }

    #[test]
    fn off_keeps_keys_and_modes_separate_them() {
        use super::super::metal_direct_msl_fast_bounds as fast_bounds;
        for key in [[0u8; 32], [7u8; 32], *blake3::hash(b"direct").as_bytes()] {
            assert_eq!(apart(key, TexReadOpt::Off), key);
            let h = apart(key, TexReadOpt::Hoist);
            let w = apart(key, TexReadOpt::Hw);
            assert_eq!(h[0], key[0]);
            assert_eq!(w[0], key[0]);
            assert_ne!(h, key);
            assert_ne!(w, key);
            assert_ne!(h, w);
            assert_ne!(h, fast_bounds::apart(key, true));
            assert_ne!(w, fast_bounds::apart(key, true));
        }
        assert_eq!(archive_suffix(TexReadOpt::Off), "");
        assert_eq!(archive_suffix(TexReadOpt::Hoist), "-trh");
        assert_eq!(archive_suffix(TexReadOpt::Hw), "-tr");

        let fp = |stages: TexRead| {
            let mut b = blake3::Hasher::new();
            b.update(b"base");
            hash_failed(&mut b, stages);
            *b.finalize().as_bytes()
        };
        assert_eq!(fp(TexRead::default()), *blake3::hash(b"base").as_bytes());
        let fp_hoist = fp(TexRead { compute: TexReadOpt::Hoist, fragment: TexReadOpt::Off });
        let fp_hw = fp(TexRead { compute: TexReadOpt::Hw, fragment: TexReadOpt::Off });
        assert_ne!(fp_hoist, fp(TexRead::default()));
        assert_ne!(fp_hw, fp(TexRead::default()));
        assert_ne!(fp_hoist, fp_hw);
    }

    #[test]
    fn printer_version_leaves_tex_read_source_out() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::TEX_READ_SOURCE));
        assert!(victory_shader::msl::TEX_READ_SOURCE.contains("static inline uint vm_tex_meta("));
    }
}
