//! The converter options the unix side reads from the environment
//! (`msc_opts_read` in `native/victorymetal/src/unix/msc_unix.c`), parsed
//! the same way so the pipeline caches key on what the converter was told.
//!
//! Each knob is normalized exactly as the C side does: unset, empty,
//! `default` or an unknown value all mean the default, and a synonym hashes
//! as what it means. The defaults are what every Apple GPU takes: Apple7
//! (M1/M2), no deployment target, compatibility flags `0xd` (`BoundsCheck`
//! for shortened buffer views and null descriptors, `TextureMinLODClamp`,
//! `SamplerLODBias` for ordinary `Sample`), no descriptor range flags. The
//! macOS launcher sets `VICTORY_MSC_GPU_FAMILY=apple9` and
//! `VICTORY_MSC_DEPLOY_TARGET=15.0` on an Apple9 GPU, so both sides read them
//! from the same variables. The effective options are always hashed,
//! defaults included, so unset, empty, `default` and the canonical spelling
//! of the default share one fingerprint.

/// `IRGPUFamily` names `msc_opts_read` accepts.
const GPU_FAMILIES: [&str; 5] = ["apple7", "apple8", "apple9", "apple10", "metal3"];
const GPU_FAMILY_DEFAULT: &str = "apple7";

/// `IRCompatibilityFlagBoundsCheck | TextureMinLODClamp | SamplerLODBias`.
const COMPAT_DEFAULT: u32 = 0x1 | 0x4 | 0x8;
const COMPAT_BOUNDS: u32 = 0x1;
/// `IRCompatibilityFlagBoundsCheck .. EnsureTGMemoryCoherency`.
const COMPAT_KNOWN: u64 = 0x7FF;

const DESC_DEFAULT: u32 = 0;
const DESC_DESCRIPTORS_VOLATILE: u32 = 0x1;
const DESC_DATA_VOLATILE: u32 = 0x2;
/// `IRDescriptorRangeFlagDescriptorsVolatile | DataVolatile`.
const DESC_KNOWN: u64 = 0x3;

/// `sizeof(msc_opts.deploy_target)`: the C buffer holds 15 characters.
const DEPLOY_TARGET_CAPACITY: usize = 16;

/// The effective options, as the converter gets them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ConverterOptions {
    gpu_family: &'static str,
    /// `None`: `IRCompilerSetMinimumDeploymentTarget` is not called.
    deploy_target: Option<String>,
    compat_flags: u32,
    desc_flags: u32,
}

impl Default for ConverterOptions {
    fn default() -> Self {
        Self {
            gpu_family: GPU_FAMILY_DEFAULT,
            deploy_target: None,
            compat_flags: COMPAT_DEFAULT,
            desc_flags: DESC_DEFAULT,
        }
    }
}

impl ConverterOptions {
    /// Reads the four `VICTORY_MSC_*` knobs through `var` (a value that is
    /// not UTF-8 matches no accepted spelling, as in C).
    pub(super) fn read(var: impl Fn(&str) -> Option<String>) -> Self {
        let set = |name: &str| var(name).filter(|value| !value.is_empty() && value != "default");
        let default = Self::default();
        Self {
            gpu_family: set("VICTORY_MSC_GPU_FAMILY").and_then(|v| gpu_family(&v)).unwrap_or(default.gpu_family),
            deploy_target: match set("VICTORY_MSC_DEPLOY_TARGET") {
                Some(v) if v == "none" => None,
                Some(v) if version_ok(&v) => Some(v),
                _ => default.deploy_target,
            },
            compat_flags: set("VICTORY_MSC_COMPAT_FLAGS").and_then(|v| compat_flags(&v)).unwrap_or(default.compat_flags),
            desc_flags: set("VICTORY_MSC_DESC_FLAGS").and_then(|v| desc_flags(&v)).unwrap_or(default.desc_flags),
        }
    }

    /// The compatibility flags the converter is given.
    pub(super) fn compat_flags(&self) -> u32 {
        self.compat_flags
    }

    /// These options with the compatibility flags `flags`.
    pub(super) fn with_compat_flags(&self, flags: u32) -> Self {
        Self { compat_flags: flags, ..self.clone() }
    }

    /// Whether the compatibility flags hold `IRCompatibilityFlagBoundsCheck`.
    pub(super) fn bounds_checked(&self) -> bool {
        self.compat_flags & COMPAT_BOUNDS != 0
    }

    /// Adds the effective options to `hash`. A deployment target is digits and
    /// dots, so `none` cannot be one.
    pub(super) fn hash_into(&self, hash: &mut blake3::Hasher) {
        hash.update(b"msc-opts\0");
        hash.update(b"gpu_family=");
        hash.update(self.gpu_family.as_bytes());
        hash.update(b"\0");
        hash.update(b"deploy_target=");
        hash.update(self.deploy_target.as_deref().unwrap_or("none").as_bytes());
        hash.update(b"\0");
        hash.update(b"compat_flags=");
        hash.update(&self.compat_flags.to_le_bytes());
        hash.update(b"desc_flags=");
        hash.update(&self.desc_flags.to_le_bytes());
    }
}

fn gpu_family(value: &str) -> Option<&'static str> {
    GPU_FAMILIES.iter().copied().find(|&name| name == value)
}

/// `msc_version_ok`: digits in up to three dot-separated groups, each
/// group non-empty, shorter than the C buffer.
fn version_ok(value: &str) -> bool {
    if value.is_empty() || value.len() >= DEPLOY_TARGET_CAPACITY {
        return false;
    }
    let (mut groups, mut digits) = (1, 0);
    for c in value.bytes() {
        match c {
            b'0'..=b'9' => digits += 1,
            b'.' if digits != 0 => {
                groups += 1;
                digits = 0;
            }
            _ => return false,
        }
    }
    digits != 0 && groups <= 3
}

/// `msc_mask`: `0x`/`0X` and only hex digits after it; a mask past `known`
/// (or past `unsigned long`) is refused.
fn mask(value: &str, known: u64) -> Option<u32> {
    let digits = value.strip_prefix("0x").or_else(|| value.strip_prefix("0X"))?;
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let mask = u64::from_str_radix(digits, 16).ok()?;
    (mask & !known == 0).then_some(mask as u32)
}

pub(super) fn compat_flags(value: &str) -> Option<u32> {
    match value {
        "bounds" => Some(COMPAT_BOUNDS),
        "none" => Some(0),
        _ => mask(value, COMPAT_KNOWN),
    }
}

fn desc_flags(value: &str) -> Option<u32> {
    match value {
        "data_volatile" => Some(DESC_DATA_VOLATILE),
        "descriptors_volatile" => Some(DESC_DESCRIPTORS_VOLATILE),
        "none" => Some(0),
        _ => mask(value, DESC_KNOWN),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pairs: &[(&str, &str)]) -> ConverterOptions {
        ConverterOptions::read(|name| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
    }

    fn fingerprint(pairs: &[(&str, &str)]) -> blake3::Hash {
        super::super::fingerprint_with(&read(pairs))
    }

    /// The options before `44b70aad` changed the defaults, set explicitly.
    const LEGACY: [(&str, &str); 4] = [
        ("VICTORY_MSC_GPU_FAMILY", "apple7"), ("VICTORY_MSC_DEPLOY_TARGET", "none"),
        ("VICTORY_MSC_COMPAT_FLAGS", "0xd"), ("VICTORY_MSC_DESC_FLAGS", "0x3"),
    ];

    /// The defaults, spelled out.
    const CANONICAL: [(&str, &str); 4] = [
        ("VICTORY_MSC_GPU_FAMILY", "apple7"), ("VICTORY_MSC_DEPLOY_TARGET", "none"),
        ("VICTORY_MSC_COMPAT_FLAGS", "0xd"), ("VICTORY_MSC_DESC_FLAGS", "none"),
    ];

    #[test]
    fn unset_empty_default_and_unknown_values_are_the_default() {
        let default = ConverterOptions {
            gpu_family: "apple7",
            deploy_target: None,
            compat_flags: 0xd,
            desc_flags: 0,
        };
        assert_eq!(ConverterOptions::default(), default);
        for pairs in [
            &[][..],
            &[("VICTORY_MSC_GPU_FAMILY", ""), ("VICTORY_MSC_DEPLOY_TARGET", ""),
              ("VICTORY_MSC_COMPAT_FLAGS", ""), ("VICTORY_MSC_DESC_FLAGS", "")],
            &[("VICTORY_MSC_GPU_FAMILY", "default"), ("VICTORY_MSC_DEPLOY_TARGET", "default"),
              ("VICTORY_MSC_COMPAT_FLAGS", "default"), ("VICTORY_MSC_DESC_FLAGS", "default")],
            &CANONICAL,
            &[("VICTORY_MSC_COMPAT_FLAGS", "0xD"), ("VICTORY_MSC_DESC_FLAGS", "0x0")],
            &[("VICTORY_MSC_COMPAT_FLAGS", "0x000d"), ("VICTORY_MSC_DESC_FLAGS", "0x00")],
            &[("VICTORY_MSC_GPU_FAMILY", "Apple8")],
            &[("VICTORY_MSC_GPU_FAMILY", "apple6")],
            &[("VICTORY_MSC_GPU_FAMILY", "apple11"), ("VICTORY_MSC_DEPLOY_TARGET", "15."),
              ("VICTORY_MSC_COMPAT_FLAGS", "0x800"), ("VICTORY_MSC_DESC_FLAGS", "static")],
            &[("VICTORY_MSC_DEPLOY_TARGET", "None"), ("VICTORY_MSC_DESC_FLAGS", "0x4")],
            &[("VICTORY_MSC_COMPAT_FLAGS", "0xd "), ("VICTORY_MSC_DESC_FLAGS", " none")],
        ] {
            assert_eq!(read(pairs), default, "{pairs:?}");
        }
        for value in ["0x", "0x1g", "x1", "1", " 0x1", "0x-1", "0x+1", "bounds ", "0x10000000000000000", "BOUNDS"] {
            assert_eq!(compat_flags(value), None, "{value}");
        }
        for value in ["0x4", "0x8", "0x10000", "3", "both"] {
            assert_eq!(desc_flags(value), None, "{value}");
        }
        for value in ["", ".15", "15.", "15..0", "1.2.3.4", "15.0a", "1234567890123456", "+15", " 15", "none"] {
            assert!(!version_ok(value), "{value}");
        }
        for value in ["15", "15.0", "13.0.0", "123456789012345"] {
            assert!(version_ok(value), "{value}");
        }
    }

    #[test]
    fn explicit_values_restore_the_old_options() {
        assert_eq!(read(&LEGACY), ConverterOptions {
            gpu_family: "apple7",
            deploy_target: None,
            compat_flags: 0xd,
            desc_flags: 0x3,
        });
        assert_eq!(read(&[("VICTORY_MSC_DEPLOY_TARGET", "14.2")]).deploy_target.as_deref(), Some("14.2"));
        // what the macOS launcher sets on an Apple9 GPU
        assert_eq!(read(&APPLE9_HOST), ConverterOptions {
            gpu_family: "apple9",
            deploy_target: Some("15.0".to_owned()),
            compat_flags: 0xd,
            desc_flags: 0,
        });
        // the fully unchecked msc-max set is still reachable explicitly
        assert_eq!(read(&[("VICTORY_MSC_COMPAT_FLAGS", "none")]).compat_flags, 0);
    }

    /// `launcher/macos/src/runtime.rs` `msc_host_options` on an Apple9 GPU.
    const APPLE9_HOST: [(&str, &str); 2] = [("VICTORY_MSC_GPU_FAMILY", "apple9"), ("VICTORY_MSC_DEPLOY_TARGET", "15.0")];

    #[test]
    fn synonyms_normalize_as_the_converter_does() {
        assert_eq!(compat_flags("bounds"), Some(COMPAT_BOUNDS));
        assert_eq!(compat_flags("bounds"), compat_flags("0x1"));
        assert_eq!(compat_flags("0x1"), compat_flags("0X0001"));
        assert_eq!(compat_flags("none"), Some(0));
        assert_eq!(compat_flags("none"), compat_flags("0x0"));
        assert_eq!(compat_flags("0x7FF"), Some(0x7FF));
        assert_eq!(compat_flags("0x7ff"), Some(0x7FF));
        assert_eq!(compat_flags("0xD"), Some(0xd));
        assert_eq!(desc_flags("descriptors_volatile"), Some(1));
        assert_eq!(desc_flags("descriptors_volatile"), desc_flags("0x1"));
        assert_eq!(desc_flags("data_volatile"), Some(2));
        assert_eq!(desc_flags("data_volatile"), desc_flags("0X2"));
        assert_eq!(desc_flags("none"), Some(0));
        assert_eq!(desc_flags("0x3"), Some(3));
        assert_eq!(gpu_family("apple10"), Some("apple10"));
        assert_eq!(gpu_family("metal3"), Some("metal3"));
        assert_eq!(gpu_family("apple7"), Some("apple7"));
    }

    /// The fingerprint `44b70aad` gave `VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0
    /// VICTORY_MSC_COMPAT_FLAGS=none VICTORY_MSC_DESC_FLAGS=none` (the options of the
    /// `seed-wave2-clean` warm seed), over this tree's converter sources.
    fn explicit_msc_max_fingerprint() -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(b"msc-4.0.3\0");
        hash.update(include_bytes!("../../../../native/victorymetal/src/unix/msc_unix.c"));
        hash.update(include_bytes!("../../../../native/victorymetal/src/msc.h"));
        hash.update(b"msc-opts\0gpu_family=apple9\0deploy_target=15.0\0compat_flags=\0\0\0\0desc_flags=\0\0\0\0");
        hash.finalize()
    }

    #[test]
    fn explicit_msc_max_options_hash_as_44b70aad_did() {
        let msc_max = explicit_msc_max_fingerprint();
        for pairs in [
            &[("VICTORY_MSC_GPU_FAMILY", "apple9"), ("VICTORY_MSC_DEPLOY_TARGET", "15.0"),
              ("VICTORY_MSC_COMPAT_FLAGS", "none"), ("VICTORY_MSC_DESC_FLAGS", "none")][..],
            &[("VICTORY_MSC_GPU_FAMILY", "apple9"), ("VICTORY_MSC_DEPLOY_TARGET", "15.0"),
              ("VICTORY_MSC_COMPAT_FLAGS", "0x0"), ("VICTORY_MSC_DESC_FLAGS", "default")],
        ] {
            assert_eq!(fingerprint(pairs), msc_max, "{pairs:?}");
        }
        // the defaults keep the bounds and bias checks: never the msc-max entries
        assert_ne!(fingerprint(&[]), msc_max);
        assert_ne!(fingerprint(&APPLE9_HOST), msc_max);
    }

    #[test]
    fn unset_empty_default_and_canonical_defaults_hash_alike() {
        let unset = fingerprint(&[]);
        for pairs in [
            &[("VICTORY_MSC_GPU_FAMILY", ""), ("VICTORY_MSC_DEPLOY_TARGET", ""),
              ("VICTORY_MSC_COMPAT_FLAGS", ""), ("VICTORY_MSC_DESC_FLAGS", "")][..],
            &[("VICTORY_MSC_GPU_FAMILY", "default"), ("VICTORY_MSC_DEPLOY_TARGET", "default"),
              ("VICTORY_MSC_COMPAT_FLAGS", "default"), ("VICTORY_MSC_DESC_FLAGS", "default")],
            &CANONICAL,
            &[("VICTORY_MSC_COMPAT_FLAGS", "0xd")],
            &[("VICTORY_MSC_DESC_FLAGS", "none")],
            &[("VICTORY_MSC_COMPAT_FLAGS", "0x0D"), ("VICTORY_MSC_DESC_FLAGS", "0x0")],
            // unknown spellings keep the default, as in C
            &[("VICTORY_MSC_GPU_FAMILY", "apple99"), ("VICTORY_MSC_DEPLOY_TARGET", "fifteen"),
              ("VICTORY_MSC_COMPAT_FLAGS", "0x800"), ("VICTORY_MSC_DESC_FLAGS", "bogus")],
        ] {
            assert_eq!(fingerprint(pairs), unset, "{pairs:?}");
        }
    }

    #[test]
    fn bounds_checks_follow_the_compat_flags() {
        for unset in [&[][..], &[("VICTORY_MSC_COMPAT_FLAGS", "")], &[("VICTORY_MSC_COMPAT_FLAGS", "default")]] {
            assert!(read(unset).bounds_checked(), "{unset:?}");
        }
        // A refused value (unknown word, a mask past the known flags) is the default.
        for on in ["bounds", "0x1", "0xd", "0x7ff", "bogus", "0x800"] {
            assert!(read(&[("VICTORY_MSC_COMPAT_FLAGS", on)]).bounds_checked(), "{on}");
        }
        for off in ["none", "0x0", "0xc", "0x7fe"] {
            assert!(!read(&[("VICTORY_MSC_COMPAT_FLAGS", off)]).bounds_checked(), "{off}");
        }
    }

    #[test]
    fn each_non_default_option_changes_the_fingerprint() {
        let changed: &[&[(&str, &str)]] = &[
            &LEGACY,
            &APPLE9_HOST,
            &[("VICTORY_MSC_GPU_FAMILY", "apple8")],
            &[("VICTORY_MSC_GPU_FAMILY", "apple9")],
            &[("VICTORY_MSC_GPU_FAMILY", "apple10")],
            &[("VICTORY_MSC_GPU_FAMILY", "metal3")],
            &[("VICTORY_MSC_DEPLOY_TARGET", "15.0")],
            &[("VICTORY_MSC_DEPLOY_TARGET", "15")],
            &[("VICTORY_MSC_DEPLOY_TARGET", "14.0")],
            &[("VICTORY_MSC_COMPAT_FLAGS", "bounds")],
            &[("VICTORY_MSC_COMPAT_FLAGS", "none")],
            &[("VICTORY_MSC_COMPAT_FLAGS", "0x7ff")],
            &[("VICTORY_MSC_DESC_FLAGS", "data_volatile")],
            &[("VICTORY_MSC_DESC_FLAGS", "descriptors_volatile")],
            // `0x3` alone is LEGACY: the default family, target and compat flags
        ];
        let mut seen = std::collections::HashSet::from([fingerprint(&[])]);
        for pairs in changed {
            assert!(seen.insert(fingerprint(pairs)), "{pairs:?} collides");
        }
        // Synonyms give the same fingerprint.
        let same = |a: (&str, &str), b: (&str, &str)| {
            assert_eq!(fingerprint(&[a]), fingerprint(&[b]), "{a:?} {b:?}");
        };
        same(("VICTORY_MSC_COMPAT_FLAGS", "bounds"), ("VICTORY_MSC_COMPAT_FLAGS", "0x1"));
        same(("VICTORY_MSC_COMPAT_FLAGS", "0xD"), ("VICTORY_MSC_COMPAT_FLAGS", "0x0d"));
        same(("VICTORY_MSC_COMPAT_FLAGS", "0x7FF"), ("VICTORY_MSC_COMPAT_FLAGS", "0x07ff"));
        same(("VICTORY_MSC_DESC_FLAGS", "data_volatile"), ("VICTORY_MSC_DESC_FLAGS", "0x2"));
        // "15" and "15.0" are what the converter is told verbatim: distinct.
        assert_ne!(
            fingerprint(&[("VICTORY_MSC_DEPLOY_TARGET", "15")]),
            fingerprint(&[("VICTORY_MSC_DEPLOY_TARGET", "15.0")]),
        );
    }
}
