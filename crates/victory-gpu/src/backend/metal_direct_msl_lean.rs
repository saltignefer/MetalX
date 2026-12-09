//! `VICTORY_SHADER_DIRECT_MSL_LEAN=1` (or `on`; off by default, W12-227): direct MSL compute
//! kernels and direct fragments print in the printer's lean form
//! ([`victory_shader::msl::Options::lean`]): each variable declared in the scope it is live in
//! (no loop-carried `phi` Clang would build for a function-top declaration), constant buffer
//! reads without branches and one bounds branch per device vector read (SRV texel loads keep
//! D3D's out-of-bounds zeros, as the plain form). Read only with direct compute
//! (`VICTORY_SHADER_DIRECT_MSL`) or direct fragments (`VICTORY_SHADER_DIRECT_MSL_PS`) on.
//!
//! The lean source differs from the plain one for the same DXIL, so with the lever on:
//! - the compute and fragment `.vmsl` printer versions are taken apart ([`apart`]), under a
//!   tag that hashes the lean form's own source ([`version`], `msl/lean.rs`, which the plain
//!   printer version leaves out), so no `.vmsl` entry or `.dmsl.metallib` is shared;
//! - the direct compute and fragment archive keys are taken apart the same way, and the
//!   direct compute, render and mesh archive files carry `-lean` ([`archive_suffix`]);
//! - the PSO failure fingerprint takes the lever ([`hash_failed`]).
//!
//! Off (unset, `0` or anything but `1`/`on`), every key, file name and fingerprint is as
//! before the lever.

use std::sync::OnceLock;

/// Which stages print lean: [`Lean::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Lean {
    pub compute: bool,
    pub fragment: bool,
}

/// A lever value turns it on only when it is `1` or `on`, trimmed: the launcher's
/// `OFF_UNLESS_ON_LEVERS` reading (`launcher/macos/src/runtime.rs`) and `msl_why`'s
/// ([`victory_shader::msl::lean_lever_on`]).
pub(super) fn on_for(value: Option<&str>) -> bool {
    victory_shader::msl::lean_lever_on(value)
}

impl Lean {
    /// The stages for the lever's `value` and the direct compute and fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let on = on_for(value);
        Lean { compute: compute && on, fragment: fragment && on }
    }

    fn any(self) -> bool {
        self.compute || self.fragment
    }
}

/// What identifies the lean form's own source (`msl/lean.rs`,
/// [`victory_shader::msl::LEAN_SOURCE`]), which the printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL lean version")
            .update(victory_shader::msl::LEAN_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `on` is off; otherwise a key derived from it and the lean form's
/// [`version`], with the same first byte (shard). Applied to the compute and fragment printer
/// versions of the `.vmsl` keys and to the direct archive keys.
pub(super) fn apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL lean v1");
    hash.update(version());
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// What an archive file name of a lean stage ends with: `-lean`, or nothing off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-lean" } else { "" }
}

/// The PSO failure fingerprint takes each lean stage: a pipeline that failed with the plain
/// source is built again with the lean one. Off, nothing is hashed.
pub(super) fn hash_failed(build: &mut blake3::Hasher, lean: Lean) {
    if lean.any() {
        build.update(b"VICTORY_SHADER_DIRECT_MSL_LEAN=1");
        build.update(&[u8::from(lean.compute), u8::from(lean.fragment)]);
        build.update(version());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ON` is off: the launcher's list compares `on` byte for byte, as `on_for` does.
    const OFF: [Option<&str>; 9] =
        [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2"), Some("ON"), Some("01")];
    const ON: [Option<&str>; 4] = [Some("1"), Some(" 1"), Some("on"), Some(" on\n")];

    #[test]
    fn the_lever_takes_one_and_on_and_needs_a_direct_switch() {
        for value in OFF {
            assert_eq!(Lean::from_values(true, true, value), Lean::default(), "{value:?}");
        }
        for value in ON {
            assert_eq!(Lean::from_values(true, true, value), Lean { compute: true, fragment: true });
            assert_eq!(Lean::from_values(false, false, value), Lean::default(), "{value:?}");
            assert_eq!(Lean::from_values(true, false, value), Lean { compute: true, fragment: false });
            assert_eq!(Lean::from_values(false, true, value), Lean { compute: false, fragment: true });
        }
    }

    /// Off, every key, suffix and fingerprint is as before; on, each is apart, keeps its shard
    /// and depends on the lean form's own source.
    #[test]
    fn off_keeps_every_key_and_on_takes_them_apart() {
        for key in [[0u8; 32], [7u8; 32], *blake3::hash(b"direct").as_bytes()] {
            assert_eq!(apart(key, false), key);
            let on = apart(key, true);
            assert_ne!(on, key);
            assert_eq!(on[0], key[0], "same shard");
            assert_eq!(on, apart(key, true), "stable");
        }
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-lean");
        let fingerprint = |lean: Lean| {
            let mut build = blake3::Hasher::new();
            build.update(b"base");
            hash_failed(&mut build, lean);
            build.finalize()
        };
        assert_eq!(fingerprint(Lean::default()), blake3::Hasher::new().update(b"base").finalize());
        let all = [
            Lean::default(),
            Lean { compute: true, fragment: false },
            Lean { compute: false, fragment: true },
            Lean { compute: true, fragment: true },
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(fingerprint(*a), fingerprint(*b), "{a:?} {b:?}");
            }
        }
        let expected = *blake3::Hasher::new_derive_key("victory-gpu direct MSL lean version")
            .update(victory_shader::msl::LEAN_SOURCE.as_bytes())
            .finalize()
            .as_bytes();
        assert_eq!(version(), &expected);
        let printer = blake3::Hasher::new_derive_key("victory-gpu direct MSL printer version").finalize();
        assert_ne!(version(), printer.as_bytes());
    }

    /// The lean form's source is not in the printer version: an edit of `msl/lean.rs` keeps
    /// every key with the lever off.
    #[test]
    fn the_printer_version_leaves_the_lean_source_out() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::LEAN_SOURCE));
        assert!(victory_shader::msl::LEAN_SOURCE.contains("pub(super) fn scope("));
    }
}
