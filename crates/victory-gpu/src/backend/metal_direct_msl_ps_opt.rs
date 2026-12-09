//! `VICTORY_SHADER_PS_OPT_V1=1` (or `on`; off by default, W12-317): lossless pixel shader
//! optimizations (Part 3A static loop-bound elision, Part 3B monotonic intra-block
//! register-pressure sinking, Part 3C Direct MSL conservative depth & coverage outputs).
//!
//! With the lever on:
//! - the DXIL shader caches (`shader_cache::build`, `rectangle_pixel`) hash `VICTORY_SHADER_PS_OPT_V1=1`;
//! - the Direct MSL fragment `.vmsl` printer version and direct fragment archive keys are taken
//!   apart ([`apart`]), preserving shard byte `key[0]`;
//! - direct render and mesh archive stems carry `-psopt` ([`archive_prefix`]) strictly before `-air`;
//! - the PSO failure fingerprint hashes the lever ([`hash_failed`]).
//!
//! Off (unset, `0`, `off`, or anything other than `1`/`on` trimmed), every key, file name, and
//! fingerprint is 100% identical to before the lever.

#![cfg_attr(not(windows), allow(dead_code))]

use std::borrow::Cow;

/// A lever value turns it on only when it is `1` or `on`, trimmed: matching
/// `victory_shader::emit::ps_opt_v1_for` and `launcher/macos/src/runtime.rs`'s
/// `OFF_UNLESS_ON_LEVERS`.
#[cfg(test)]
pub(super) fn on_for(value: Option<&str>) -> bool {
    victory_shader::emit::ps_opt_v1_for(value)
}

/// `key` unchanged when `on` is off; otherwise a key derived from it under a domain tag of its
/// own, preserving the shard byte `key[0]`. Applied to fragment `.vmsl` printer versions and
/// direct fragment archive keys.
pub(super) fn apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL ps opt v1");
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// Archive stem suffix for a direct fragment archive with `VICTORY_SHADER_PS_OPT_V1` on:
/// `-psopt`, or empty when off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-psopt" } else { "" }
}

/// Appends `-psopt` to a direct graphics (`render`/`mesh`) archive `prefix` when `on` is true,
/// placed strictly before `-air` on graphics AIR shards. Compute archives and off runs stay
/// unchanged.
pub(super) fn archive_prefix(
    is_graphics: bool,
    graphics_air: bool,
    prefix: Cow<'static, str>,
    on: bool,
) -> Cow<'static, str> {
    if !is_graphics || !on {
        return prefix;
    }
    let suffix = archive_suffix(true);
    match prefix.strip_suffix("-air") {
        Some(source) if graphics_air => format!("{source}{suffix}-air").into(),
        _ => format!("{prefix}{suffix}").into(),
    }
}

/// [`archive_prefix`] using the current process's Direct MSL fragment `VICTORY_SHADER_PS_OPT_V1`
/// state.
#[cfg(windows)]
pub(super) fn prefix(
    is_graphics: bool,
    graphics_air: bool,
    p: Cow<'static, str>,
) -> Cow<'static, str> {
    archive_prefix(is_graphics, graphics_air, p, super::metal_direct_msl::ps_opt_fragment())
}

/// Render-archive staging directory prefix (`<prefix>-`) with `-psopt` placed before `-air` when
/// Direct MSL fragment `VICTORY_SHADER_PS_OPT_V1` is active.
#[cfg(windows)]
pub(super) fn render_staging(graphics_air: bool, p: Cow<'static, str>) -> String {
    format!("{}-", prefix(true, graphics_air, p))
}

/// Mixes `VICTORY_SHADER_PS_OPT_V1` into the PSO failure fingerprint (`FailedPsos::open`):
/// hashes both the DXIL translation lever and Direct MSL fragment activation only when on.
/// Off, nothing is hashed so fingerprints stay identical.
#[cfg(windows)]
pub(super) fn hash_failed(build: &mut blake3::Hasher) {
    if victory_shader::emit::ps_opt_v1() {
        build.update(b"VICTORY_SHADER_PS_OPT_V1=1");
    }
    if super::metal_direct_msl::ps_opt_fragment() {
        build.update(b"VICTORY_SHADER_PS_OPT_V1_DMSL=1");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFF: [Option<&str>; 9] = [
        None,
        Some(""),
        Some("0"),
        Some(" 0 "),
        Some("off"),
        Some("true"),
        Some("2"),
        Some("ON"),
        Some("01"),
    ];
    const ON: [Option<&str>; 4] = [Some("1"), Some(" 1"), Some("on"), Some(" on\n")];

    #[test]
    fn lever_takes_one_and_on_only() {
        for value in OFF {
            assert!(!on_for(value), "{value:?}");
        }
        for value in ON {
            assert!(on_for(value), "{value:?}");
        }
    }

    #[test]
    fn off_keeps_every_key_and_on_takes_them_apart() {
        use super::super::metal_direct_msl_typed_buf_cse as tbc;
        for key in [[0u8; 32], [9u8; 32], *blake3::hash(b"ps-opt-v1").as_bytes()] {
            assert_eq!(apart(key, false), key);
            let k = apart(key, true);
            assert_ne!(k, key);
            assert_eq!(k[0], key[0], "keeps shard byte");
            assert_ne!(k, tbc::apart(key, true), "distinct from typed_buf_cse");
        }
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-psopt");
        assert_eq!(
            archive_prefix(false, false, "compute-pso-dmsl-v2-air".into(), true),
            "compute-pso-dmsl-v2-air"
        );
        assert_eq!(
            archive_prefix(true, false, "render-pso-dps".into(), false),
            "render-pso-dps"
        );
        assert_eq!(
            archive_prefix(true, false, "render-pso-dps".into(), true),
            "render-pso-dps-psopt"
        );
        assert_eq!(
            archive_prefix(true, true, "render-pso-dps-air".into(), true),
            "render-pso-dps-psopt-air"
        );
        assert_eq!(
            archive_prefix(true, true, "mesh-pso-dps-agxvb-air".into(), true),
            "mesh-pso-dps-agxvb-psopt-air"
        );
    }
}
