//! `VICTORY_SHADER_REMAT_V3=1` (or `on`, or ablation submodes `remat` / `fold`; off by default,
//! W12-265): extends `REMAT_V2=cbuf` with LDS-only barrier & host-immutable SRV/CBV remat in IR
//! and enables Direct MSL dead-bool / redundant copy folding
//! ([`victory_shader::msl::Options::bool_fold`]).
//!
//! When active, the printed MSL and/or translated DXIL differ from base, so:
//! - the compute and fragment `.vmsl` printer versions are taken apart ([`apart`]) under a tag
//!   that hashes `msl/bool_fold.rs` ([`version`]) and the active mode, so no `.vmsl` entry or
//!   `.dmsl.metallib` is shared with base or across submodes;
//! - the direct compute and fragment archive keys are taken apart the same way, and the direct
//!   compute, render and mesh archive files carry `-rv3` before `-air` ([`archive_suffix`]);
//! - the PSO failure fingerprint takes the lever ([`hash_failed`]).
//!
//! Off (unset, `0`, `off` or anything else), every key, file name and fingerprint is unchanged.

use std::sync::OnceLock;

/// Which stages have `VICTORY_SHADER_REMAT_V3` active, and its canonical mode (`"on"`, `"remat"`,
/// or `"fold"`). [`RematV3::default`] is off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct RematV3 {
    pub compute_fold: bool,
    pub fragment_fold: bool,
    pub compute_mode: Option<&'static str>,
    pub fragment_mode: Option<&'static str>,
}

/// Canonical mode for `VICTORY_SHADER_REMAT_V3` (`None` off; `"on"`, `"remat"`, `"fold"` on).
pub(super) fn mode_for(value: Option<&str>) -> Option<&'static str> {
    victory_shader::emit::remat_v3_key_for(value)
}

impl RematV3 {
    /// Active stages for the lever's `value` and the direct compute and fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let mode = mode_for(value);
        let fold = victory_shader::emit::remat_v3_fold_for(value);
        RematV3 {
            compute_fold: compute && fold,
            fragment_fold: fragment && fold,
            compute_mode: compute.then_some(mode).flatten(),
            fragment_mode: fragment.then_some(mode).flatten(),
        }
    }

    pub(super) fn any(self) -> bool {
        self.compute_mode.is_some() || self.fragment_mode.is_some()
    }
}

/// What identifies `msl/bool_fold.rs` ([`victory_shader::msl::BOOL_FOLD_SOURCE`]), which the
/// plain printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL remat v3 bool_fold version")
            .update(victory_shader::msl::BOOL_FOLD_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `mode` is `None`; otherwise a key derived from `key`, `mode`, and
/// [`version`] (when bool folding is on), preserving byte 0 (shard).
pub(super) fn apart(key: [u8; 32], mode: Option<&str>) -> [u8; 32] {
    let Some(mode) = mode else {
        return key;
    };
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL remat v3");
    hash.update(mode.as_bytes());
    hash.update(&[0]);
    if mode != "remat" {
        hash.update(version());
    }
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// What an archive file name of a `REMAT_V3` stage ends with before `-air`: `-rv3`, or nothing off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-rv3" } else { "" }
}

/// Hashes `VICTORY_SHADER_REMAT_V3` into the PSO failure fingerprint when active for any direct
/// MSL stage; off, hashes nothing so the fingerprint stays identical.
pub(super) fn hash_failed(hash: &mut blake3::Hasher, stages: RematV3) {
    if !stages.any() {
        return;
    }
    hash.update(b"VICTORY_SHADER_REMAT_V3=");
    if let Some(m) = stages.compute_mode {
        hash.update(b"c:");
        hash.update(m.as_bytes());
    }
    if let Some(m) = stages.fragment_mode {
        hash.update(b"f:");
        hash.update(m.as_bytes());
    }
    hash.update(&[0]);
    if stages.compute_fold || stages.fragment_fold {
        hash.update(version());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_keeps_every_key_suffix_and_fingerprint_unchanged() {
        let key = [0x42u8; 32];
        assert_eq!(apart(key, None), key);
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-rv3");

        let h0 = blake3::Hasher::new();
        let mut h1 = blake3::Hasher::new();
        hash_failed(&mut h1, RematV3::from_values(true, true, Some("0")));
        assert_eq!(h0.finalize(), h1.finalize());

        let mut h2 = blake3::Hasher::new();
        hash_failed(&mut h2, RematV3::from_values(true, true, Some("1")));
        assert_ne!(h0.finalize(), h2.finalize());
    }

    #[test]
    fn modes_apart_and_preserve_shard_byte() {
        let key = [0x5Au8; 32];
        let on = apart(key, Some("on"));
        let remat = apart(key, Some("remat"));
        let fold = apart(key, Some("fold"));
        assert_ne!(on, key);
        assert_ne!(remat, key);
        assert_ne!(fold, key);
        assert_ne!(on, remat);
        assert_ne!(on, fold);
        assert_ne!(remat, fold);
        assert_eq!(on[0], key[0]);
        assert_eq!(remat[0], key[0]);
        assert_eq!(fold[0], key[0]);
    }
}
