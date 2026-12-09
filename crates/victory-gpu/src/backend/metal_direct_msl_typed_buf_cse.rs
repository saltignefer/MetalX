//! `VICTORY_SHADER_TYPED_BUF_CSE=1` / `VICTORY_SHADER_TYPED_BUF_V2=1` (or `on`; off by
//! default, W12-266 / W12-318): typed-buffer class-dispatch grouping & bounds CSE
//! (`victory_shader::bitcode::opt::TYPED_BUF_CSE` and `victory_shader::msl::Options::typed_buf_cse`).
//!
//! With the lever on:
//! - the compute and fragment `.vmsl` printer versions are taken apart ([`apart`]), so no
//!   `.vmsl` entry or `.dmsl.metallib` is shared with the off form;
//! - the direct compute and fragment archive keys are taken apart the same way, and the
//!   direct compute, render and mesh archive files carry `-tbc` ([`archive_suffix`]) before `-air`;
//! - the PSO failure fingerprint takes the lever ([`hash_failed`]).
//!
//! Off (unset, `0` or anything but `1`/`on`), every key, file name and fingerprint is as
//! before the lever.

#![cfg_attr(not(windows), allow(dead_code))]

/// Which Direct MSL stages run typed-buffer CSE: [`TypedBufCse::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct TypedBufCse {
    pub compute: bool,
    pub fragment: bool,
}

/// A lever value turns it on only when it is `1` or `on`, trimmed: matching
/// `victory_shader::emit::typed_buf_cse_for` and `launcher/macos/src/runtime.rs`'s
/// `OFF_UNLESS_ON_LEVERS`.
pub(super) fn on_for(value: Option<&str>) -> bool {
    victory_shader::emit::typed_buf_cse_for(value)
}

impl TypedBufCse {
    /// The Direct MSL stages for `VICTORY_SHADER_TYPED_BUF_CSE` / `VICTORY_SHADER_TYPED_BUF_V2`
    /// and the direct compute and fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, cse: Option<&str>, v2: Option<&str>) -> Self {
        let on = on_for(cse) || victory_shader::emit::typed_buf_v2_for(v2);
        TypedBufCse { compute: compute && on, fragment: fragment && on }
    }

    fn any(self) -> bool {
        self.compute || self.fragment
    }
}

/// `key` unchanged when `on` is off; otherwise a key derived from it with the same first byte
/// (shard). Applied to the compute and fragment printer versions of the `.vmsl` keys and to the
/// direct archive keys.
pub(super) fn apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL typed buf cse v1");
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// What an archive file name of a typed-buffer-CSE stage carries: `-tbc`, or nothing off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-tbc" } else { "" }
}

/// The PSO failure fingerprint takes each typed-buffer-CSE stage: a pipeline that failed without
/// the lever is built again with it. Off, nothing is hashed.
pub(super) fn hash_failed(build: &mut blake3::Hasher, tbc: TypedBufCse) {
    if tbc.any() {
        build.update(b"VICTORY_SHADER_TYPED_BUF_CSE_DMSL=1");
        build.update(&[u8::from(tbc.compute), u8::from(tbc.fragment)]);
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
            assert_eq!(TypedBufCse::from_values(true, true, value, None), TypedBufCse::default(), "{value:?}");
            assert_eq!(TypedBufCse::from_values(true, true, None, value), TypedBufCse::default(), "v2 {value:?}");
        }
        for value in ON {
            assert_eq!(
                TypedBufCse::from_values(true, true, value, None),
                TypedBufCse { compute: true, fragment: true }
            );
            assert_eq!(TypedBufCse::from_values(false, false, value, None), TypedBufCse::default(), "{value:?}");
            assert_eq!(
                TypedBufCse::from_values(true, false, value, None),
                TypedBufCse { compute: true, fragment: false }
            );
            assert_eq!(
                TypedBufCse::from_values(false, true, value, None),
                TypedBufCse { compute: false, fragment: true }
            );
            // VICTORY_SHADER_TYPED_BUF_V2=1|on alone enables Direct MSL typed_buf_cse too.
            assert_eq!(
                TypedBufCse::from_values(true, true, None, value),
                TypedBufCse { compute: true, fragment: true }
            );
            assert_eq!(
                TypedBufCse::from_values(true, true, Some("0"), value),
                TypedBufCse { compute: true, fragment: true }
            );
            assert_eq!(TypedBufCse::from_values(false, false, None, value), TypedBufCse::default(), "v2 {value:?}");
            assert_eq!(
                TypedBufCse::from_values(true, false, None, value),
                TypedBufCse { compute: true, fragment: false }
            );
            assert_eq!(
                TypedBufCse::from_values(false, true, None, value),
                TypedBufCse { compute: false, fragment: true }
            );
        }
    }

    #[test]
    fn off_keeps_every_key_and_on_takes_them_apart() {
        use super::super::metal_direct_msl_fast_bounds as fb;
        for key in [[0u8; 32], [7u8; 32], *blake3::hash(b"direct").as_bytes()] {
            assert_eq!(apart(key, false), key);
            let tbc = apart(key, true);
            assert_ne!(tbc, key);
            assert_eq!(tbc[0], key[0], "keeps shard byte");
            assert_ne!(tbc, fb::apart(key, true), "distinct from fast_bounds");
            assert_ne!(apart(fb::apart(key, true), true), fb::apart(key, true));
        }
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-tbc");
    }
}
