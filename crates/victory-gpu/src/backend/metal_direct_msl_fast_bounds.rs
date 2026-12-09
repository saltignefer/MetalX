//! `VICTORY_SHADER_DMSL_FAST_BOUNDS=1` (or `on`; off by default, W12-242): direct MSL compute
//! kernels and direct fragments read constant buffer rows with fast bounds
//! ([`victory_shader::msl::Options::fast_bounds`]): one test against the view's whole rows and
//! one load per row, no per-dword tail. That reads what the per-dword bounds read for every
//! constant buffer view a valid `CreateConstantBufferView` makes (its size a multiple of 256,
//! written into the entry unchanged). Read only with direct compute
//! (`VICTORY_SHADER_DIRECT_MSL`) or direct fragments (`VICTORY_SHADER_DIRECT_MSL_PS`) on.
//!
//! The source differs from the one without it for the same DXIL, so with the lever on:
//! - the compute and fragment `.vmsl` printer versions are taken apart ([`apart`]), under a
//!   tag that hashes the row helper's own source ([`version`], `msl/fast_bounds.rs`, which the
//!   plain printer version leaves out), so no `.vmsl` entry or `.dmsl.metallib` is shared;
//! - the direct compute and fragment archive keys are taken apart the same way, and the
//!   direct compute, render and mesh archive files carry `-fb` ([`archive_suffix`]);
//! - the PSO failure fingerprint takes the lever ([`hash_failed`]).
//!
//! Off (unset, `0` or anything but `1`/`on`), every key, file name and fingerprint is as
//! before the lever.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

/// Set by `metal_direct_msl::fast_bounds_stages()` when fast bounds is active for at least
/// one direct MSL stage (keeps `VICTORY_SHADER_DMSL_FAST_BOUNDS` read in one place only).
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Record whether `VICTORY_SHADER_DMSL_FAST_BOUNDS` is active for any direct MSL stage.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn set_active(active: bool) {
    ACTIVE.store(active, Ordering::Relaxed);
}

/// Count of `CreateConstantBufferView` calls with a ragged size (`size & 12 != 0`, not a
/// multiple of 16 bytes). Fast bounds reads whole 16-byte rows without a per-dword tail,
/// so a ragged CBV under `VICTORY_SHADER_DMSL_FAST_BOUNDS=1` is noteworthy.
static RAGGED_CBVS: AtomicU64 = AtomicU64::new(0);

/// Number of ragged CBVs (`size & 12 != 0`) seen by `create_cbv` in this process.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn ragged_cbv_count() -> u64 {
    RAGGED_CBVS.load(Ordering::Relaxed)
}

/// Cold path called from `descriptor::create_cbv` only when `size & 12 != 0`.
/// Counts every ragged CBV and emits a one-time warning if fast bounds is active.
#[cold]
#[inline(never)]
pub(crate) fn note_ragged_cbv(size: u32) {
    let count = RAGGED_CBVS.fetch_add(1, Ordering::Relaxed) + 1;
    if ACTIVE.load(Ordering::Relaxed) {
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                size,
                ragged_cbvs = count,
                "VICTORY_SHADER_DMSL_FAST_BOUNDS=1: saw CreateConstantBufferView with ragged size (size & 12 != 0); fast bounds reads whole 16-byte rows"
            );
        });
    }
}

/// Which stages read rows with fast bounds: [`FastBounds::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct FastBounds {
    pub compute: bool,
    pub fragment: bool,
}

/// A lever value turns it on only when it is `1` or `on`, trimmed: the launcher's
/// `OFF_UNLESS_ON_LEVERS` reading (`launcher/macos/src/runtime.rs`) and `msl_why`'s
/// ([`victory_shader::msl::fast_bounds_lever_on`]).
pub(super) fn on_for(value: Option<&str>) -> bool {
    victory_shader::msl::fast_bounds_lever_on(value)
}

impl FastBounds {
    /// The stages for the lever's `value` and the direct compute and fragment switches.
    pub(super) fn from_values(compute: bool, fragment: bool, value: Option<&str>) -> Self {
        let on = on_for(value);
        FastBounds { compute: compute && on, fragment: fragment && on }
    }

    fn any(self) -> bool {
        self.compute || self.fragment
    }
}

/// What identifies the row helper's own source (`msl/fast_bounds.rs`,
/// [`victory_shader::msl::FAST_BOUNDS_SOURCE`]), which the printer version leaves out.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        *blake3::Hasher::new_derive_key("victory-gpu direct MSL fast bounds version")
            .update(victory_shader::msl::FAST_BOUNDS_SOURCE.as_bytes())
            .finalize()
            .as_bytes()
    })
}

/// `key` unchanged when `on` is off; otherwise a key derived from it and the row helper's
/// [`version`], with the same first byte (shard). Applied to the compute and fragment printer
/// versions of the `.vmsl` keys and to the direct archive keys.
pub(super) fn apart(key: [u8; 32], on: bool) -> [u8; 32] {
    if !on {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL fast bounds v1");
    hash.update(version());
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// What an archive file name of a fast-bounds stage ends with: `-fb`, or nothing off.
pub(super) fn archive_suffix(on: bool) -> &'static str {
    if on { "-fb" } else { "" }
}

/// The PSO failure fingerprint takes each fast-bounds stage: a pipeline that failed without
/// the lever is built again with it. Off, nothing is hashed.
pub(super) fn hash_failed(build: &mut blake3::Hasher, fast_bounds: FastBounds) {
    if fast_bounds.any() {
        build.update(b"VICTORY_SHADER_DMSL_FAST_BOUNDS=1");
        build.update(&[u8::from(fast_bounds.compute), u8::from(fast_bounds.fragment)]);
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
            assert_eq!(FastBounds::from_values(true, true, value), FastBounds::default(), "{value:?}");
        }
        for value in ON {
            assert_eq!(FastBounds::from_values(true, true, value), FastBounds { compute: true, fragment: true });
            assert_eq!(FastBounds::from_values(false, false, value), FastBounds::default(), "{value:?}");
            assert_eq!(FastBounds::from_values(true, false, value), FastBounds { compute: true, fragment: false });
            assert_eq!(FastBounds::from_values(false, true, value), FastBounds { compute: false, fragment: true });
        }
    }

    /// Off, every key, suffix and fingerprint is as before; on, each is apart, keeps its shard,
    /// depends on the row helper's own source and never meets the lean form's.
    #[test]
    fn off_keeps_every_key_and_on_takes_them_apart() {
        use super::super::metal_direct_msl_lean as lean;
        for key in [[0u8; 32], [7u8; 32], *blake3::hash(b"direct").as_bytes()] {
            assert_eq!(apart(key, false), key);
            let on = apart(key, true);
            assert_ne!(on, key);
            assert_eq!(on[0], key[0], "same shard");
            assert_eq!(on, apart(key, true), "stable");
            // The four lean x fast-bounds keys are distinct.
            let all = [key, lean::apart(key, true), on, apart(lean::apart(key, true), true)];
            for (i, a) in all.iter().enumerate() {
                for b in &all[i + 1..] {
                    assert_ne!(a, b);
                }
            }
        }
        assert_eq!(archive_suffix(false), "");
        assert_eq!(archive_suffix(true), "-fb");
        let fingerprint = |fast_bounds: FastBounds| {
            let mut build = blake3::Hasher::new();
            build.update(b"base");
            hash_failed(&mut build, fast_bounds);
            build.finalize()
        };
        assert_eq!(fingerprint(FastBounds::default()), blake3::Hasher::new().update(b"base").finalize());
        let all = [
            FastBounds::default(),
            FastBounds { compute: true, fragment: false },
            FastBounds { compute: false, fragment: true },
            FastBounds { compute: true, fragment: true },
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(fingerprint(*a), fingerprint(*b), "{a:?} {b:?}");
            }
        }
        let expected = *blake3::Hasher::new_derive_key("victory-gpu direct MSL fast bounds version")
            .update(victory_shader::msl::FAST_BOUNDS_SOURCE.as_bytes())
            .finalize()
            .as_bytes();
        assert_eq!(version(), &expected);
        assert_ne!(version(), lean::version());
    }

    /// The row helper's source is not in the printer version: an edit of `msl/fast_bounds.rs`
    /// keeps every key with the lever off.
    #[test]
    fn the_printer_version_leaves_the_fast_bounds_source_out() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::FAST_BOUNDS_SOURCE));
        assert!(victory_shader::msl::FAST_BOUNDS_SOURCE.contains("static inline uint4 vm_crow("));
    }

    #[test]
    fn ragged_cbv_guard_counts_only_non_16_byte_sizes() {
        let before = ragged_cbv_count();
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 256, 0], handle);
        crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 16, 0], handle);
        crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 0, 0], handle);
        assert_eq!(ragged_cbv_count(), before, "aligned CBVs never increment ragged counter");
        crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 4, 0], handle);
        crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 268, 0], handle);
        assert_eq!(ragged_cbv_count(), before + 2, "ragged CBVs (size & 12 != 0) are counted");
    }
}
