//! `VICTORY_MSC_BOUNDS_SHADERS` (E3): the programs Metal Shader Converter converts with
//! `IRCompatibilityFlagBoundsCheck` (`0x1`) on top of the run's `VICTORY_MSC_COMPAT_FLAGS`.
//!
//! `0x20c` takes the bounds check from every program. A few of the title's programs read
//! through an index that can be `-1` ("none") without comparing it and count on D3D12's
//! zeros past a view's end (`CS_FinalGather_*`, `CS_IrradianceCache_ShadeCopy`); without the
//! check they read whatever follows the view. A listed program converts with the run's flags
//! and `0x1` through the per-compile override (`victory_metal::msc::convert_with_compat`) and
//! keys as such (`converter_fingerprint_for`): under `0x20c`, `all` converts and keys every
//! program as a `0x20d` run does, and no list (or a run whose flags hold `0x1`) changes
//! nothing. Its pipelines key apart ([`raises`], [`key_tag`]), and the compute hazard planner
//! asks the pipeline, not the run (`backend::metal::ab_bounds_checked`).
//!
//! Values: unset, empty, `0`, `off`, `none`: no program. `1`, `on`, `default`: [`BUILT_IN`].
//! `all`: every program. A file (a value with a path separator or ending in `.txt`; the
//! first word of each line, `#` comments; under Wine a Windows path such as `Z:\…`), or
//! 16-hex hashes split by commas, semicolons or spaces. A value that does not parse lists
//! nothing (WARN). Geometry-emulated vertex programs (`msc::convert_geometry_vertex`) keep
//! the run's flags.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `IRCompatibilityFlagBoundsCheck`.
const BOUNDS_CHECK: u32 = 0x1;

/// Resy's "must" list of 11.12 (`msc-bounds-must-2026-12-11.txt`, probe `bndidx` on
/// translator `92b6af52`, classes `A` and `manual`): programs that read at an unchecked
/// far constant (`-1`) through a sized view. Hashes as logged (the first 8 bytes of the
/// container's BLAKE3).
pub(crate) const BUILT_IN: [u64; 88] = [
    // Cs (28)
    0x13fe788a3c12362f, 0x1990de5f0da40d2e, 0x20b29129b7ef19a1, 0x280ca1bc1c661b09,
    0x2dc364df5d3278b8, 0x3b4f6eb5edb79848, 0x4ffbe3ba14ce55f2, 0x50d8d611c254e5ed,
    0x655606bde02cfb00, 0x6a6ba6d64dfab671, 0x6d0d87c947389c8d, 0x6f2179fb967ad15a,
    0x6f6258015564a908, 0x743d27046a4314fb, 0x940c2635dc1312f4, 0x98fef92f7a6d825e,
    0x9f1e01df5796c330, 0xa90b4f953443a7f4, 0xbff3758517ad9142, 0xc940b98b5601d7a8,
    0xcf76630573822d04, 0xd0e2a82c01b3fdf1, 0xd19c3febe49c9d35, 0xdcfecfae48dceed5,
    0xe99d19aac5b0bcb4, 0xec19b58c520add6c, 0xfbfcd5cf080a1ed0, 0xffa3a7645374474b,
    // Ps (9)
    0x0aabf9978d6c1976, 0x0e44bcc54eaebe5f, 0x316642a29f9cd8b4, 0x5257b845b0f23ebc,
    0x70f21bca39f8ad66, 0x71996c117964b3e3, 0x7e61ded8e3ae2371, 0xcf56badd6a32cc9d,
    0xcfa481f13ee33032,
    // Vs (3)
    0x6eb03b4868a95283, 0x8d977ecd40314c81, 0xa75e6cb0943032f7,
    // Ms (48)
    0x04a476614783166d, 0x12640f2cf4aad897, 0x12c1f0c692c4bd3a, 0x1375725680791e8c,
    0x1d465fb3467c048e, 0x24275b19e4ccd834, 0x244ba68d7972654b, 0x28e7e23c7ff5875d,
    0x2b5ef0b19ff1d4dc, 0x352017470627ba09, 0x3c2a9ba9910ad06f, 0x42b02542f8f07c03,
    0x47f8c10c016f4db1, 0x49c2ee5f1a758bf0, 0x4a2ebf94d9636f16, 0x51143b3b48a006c2,
    0x567da428cfc03514, 0x632920c79f26d5cc, 0x674e860f9713b8ce, 0x6948226bc3d3c0da,
    0x6a84008fd80c7e59, 0x723c0f73f234e194, 0x845e43ad8fd96abe, 0x851babd34fb468b8,
    0x86b7d1912899c047, 0x95a280f62e6feedf, 0x98c35e6a66277c07, 0x9add314e03c677f0,
    0xa62abba7a1c35478, 0xa7e6f56e963ae8d6, 0xab008fdce9f216c6, 0xac8417c1462fea2a,
    0xb296476093fcf4ae, 0xb76a0e6a2437533b, 0xc7ede3ef60c9fa72, 0xc8155d9a6952386e,
    0xc9b8ab4259d96bed, 0xc9c56f3b1649f46a, 0xce9a4098a3a8c4ee, 0xd269315ed9cbd560,
    0xdc244c81ba909a31, 0xdc2477e242987cdf, 0xddc0b79da38f31e0, 0xf18956ca7892fb77,
    0xf638b039aaebacdf, 0xf64592f3c743a85a, 0xf902351d178799de, 0xfb37acf10a35dedd,
];

/// Which programs convert with the bounds check.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum List {
    None,
    All,
    Hashes(HashSet<u64>),
}

impl List {
    /// The list a `VICTORY_MSC_BOUNDS_SHADERS` value names; `read` gives a file's text.
    pub(crate) fn parse(value: Option<&str>, read: impl FnOnce(&str) -> Option<String>) -> Result<Self, String> {
        let value = value.map(str::trim).unwrap_or_default();
        match value.to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "none" => return Ok(Self::None),
            "1" | "on" | "default" => return Ok(Self::Hashes(BUILT_IN.into_iter().collect())),
            "all" => return Ok(Self::All),
            _ => {}
        }
        if value.contains(['/', '\\']) || value.to_ascii_lowercase().ends_with(".txt") {
            let text = read(value).ok_or_else(|| format!("{value}: no such file"))?;
            let words = text
                .lines()
                .map(|line| line.split('#').next().unwrap_or_default())
                .filter_map(|line| line.split_whitespace().next());
            return Self::hashes(words, value);
        }
        Self::hashes(value.split([',', ';', ' ']).map(str::trim).filter(|w| !w.is_empty()), value)
    }

    fn hashes<'a>(words: impl Iterator<Item = &'a str>, value: &str) -> Result<Self, String> {
        let set = words
            .map(|word| hash16(word).ok_or_else(|| format!("{word} is not a 16-hex shader hash")))
            .collect::<Result<HashSet<_>, _>>()?;
        if set.is_empty() {
            return Err(format!("{value} lists no hash"));
        }
        Ok(Self::Hashes(set))
    }

    pub(crate) fn contains(&self, hash: &str) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Hashes(set) => hash16(hash).is_some_and(|h| set.contains(&h)),
        }
    }
}

fn hash16(word: &str) -> Option<u64> {
    (word.len() == 16).then(|| u64::from_str_radix(word, 16).ok()).flatten()
}

fn list() -> &'static List {
    static LIST: OnceLock<List> = OnceLock::new();
    LIST.get_or_init(|| {
        let value = victory_flags::flag_var!("VICTORY_MSC_BOUNDS_SHADERS");
        match List::parse(value.as_deref(), |path| std::fs::read_to_string(path).ok()) {
            Ok(List::None) => List::None,
            Ok(list) => {
                let programs = match &list {
                    List::Hashes(set) => set.len().to_string(),
                    _ => "all".to_owned(),
                };
                let run = run_flags();
                tracing::info!(
                    programs, run_flags = format_args!("{run:#x}"), applies = run & BOUNDS_CHECK == 0,
                    "[vm-msc-bounds] listed programs convert with the MSC bounds check (VICTORY_MSC_BOUNDS_SHADERS)"
                );
                list
            }
            Err(error) => {
                tracing::warn!(%error, "[vm-msc-bounds] VICTORY_MSC_BOUNDS_SHADERS ignored: no program is listed");
                List::None
            }
        }
    })
}

/// Whether `VICTORY_MSC_BOUNDS_SHADERS` lists program `hash` (16 hex, as logged).
pub(crate) fn listed(hash: &str) -> bool {
    list().contains(hash)
}

/// The compatibility flags a program converts with (`None`: the run's): the run's and
/// `0x1` for a `listed` one whose run lacks the check.
pub(crate) fn compat(listed: bool) -> Option<u32> {
    compat_over(listed, run_flags())
}

/// The run's compatibility flags (`VICTORY_MSC_COMPAT_FLAGS`); host tests have no converter
/// and take MSC's default `0xd`, which checks bounds.
#[cfg(windows)]
fn run_flags() -> u32 {
    victory_metal::msc::run_compat_flags()
}

#[cfg(not(windows))]
fn run_flags() -> u32 {
    0xd
}

fn compat_over(listed: bool, run: u32) -> Option<u32> {
    (listed && run & BOUNDS_CHECK == 0).then_some(run | BOUNDS_CHECK)
}

/// Whether program `hash` converts otherwise than the run ([`compat`]): its pipelines key apart.
pub(crate) fn raises(hash: &str) -> bool {
    compat(listed(hash)).is_some()
}

/// What a graphics pipeline key of programs `hashes` adds: nothing unless one of them
/// [`raises`], so every other key stays as it was.
pub(crate) fn key_tag<'a>(hashes: impl IntoIterator<Item = &'a str>) -> String {
    let raised: Vec<usize> = hashes.into_iter().enumerate().filter(|(_, h)| raises(h)).map(|(i, _)| i).collect();
    if raised.is_empty() { String::new() } else { format!(" msc-bounds{raised:?}") }
}

/// Counts a conversion with the listed flags; logs at powers of two.
pub(crate) fn note_converted(stage: impl std::fmt::Debug) {
    static CONVERTED: AtomicU64 = AtomicU64::new(0);
    let n = CONVERTED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(converted = n, ?stage, "[vm-msc-bounds] converted with the MSC bounds check");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_is_88_distinct_hashes() {
        let set: HashSet<u64> = BUILT_IN.into_iter().collect();
        assert_eq!(set.len(), 88);
        let List::Hashes(parsed) = List::parse(Some("1"), |_| None).unwrap() else { panic!() };
        assert_eq!(parsed, set);
    }

    #[test]
    fn values_name_lists() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("none")] {
            assert_eq!(List::parse(off, |_| None).unwrap(), List::None, "{off:?}");
        }
        assert_eq!(List::parse(Some("ALL"), |_| None).unwrap(), List::All);
        let list = List::parse(Some("655606BDE02CFB00, 2dc364df5d3278b8;0000000000000001"), |_| None).unwrap();
        assert!(list.contains("655606bde02cfb00") && list.contains("2dc364df5d3278b8") && list.contains("0000000000000001"));
        assert!(!list.contains("2dc364df5d3278b9") && !list.contains("2dc364df5d3278b") && !list.contains(""));
        for bad in ["2dc364df5d3278b", "xyz", "2dc364df5d3278b8,zz", ","] {
            assert!(List::parse(Some(bad), |_| None).is_err(), "{bad}");
        }
        assert!(List::All.contains("anything") && !List::None.contains("655606bde02cfb00"));
    }

    #[test]
    fn files_list_first_words() {
        let text = "# must\n655606bde02cfb00 Cs cls=manual\n\n  2dc364df5d3278b8\tCs # FinalGather\n";
        let list = List::parse(Some("Z:\\work\\must.txt"), |path| {
            assert_eq!(path, "Z:\\work\\must.txt");
            Some(text.to_owned())
        })
        .unwrap();
        assert_eq!(list, List::Hashes([0x655606bde02cfb00, 0x2dc364df5d3278b8].into_iter().collect()));
        assert!(List::parse(Some("/no/such.txt"), |_| None).is_err());
        assert!(List::parse(Some("/empty.txt"), |_| Some("# nothing\n".into())).is_err());
    }

    #[test]
    fn listed_programs_add_the_check_only_where_the_run_lacks_it() {
        assert_eq!(compat_over(true, 0x20c), Some(0x20d));
        assert_eq!(compat_over(true, 0x0), Some(0x1));
        for run in [0x20d, 0xd, 0x1] {
            assert_eq!(compat_over(true, run), None, "{run:#x}");
        }
        assert_eq!(compat_over(false, 0x20c), None);
    }

    #[test]
    fn an_unlisted_run_keeps_its_keys() {
        // No program raises without the switch (tests do not set it).
        assert!(!raises("655606bde02cfb00"));
        assert_eq!(key_tag(["655606bde02cfb00", "2dc364df5d3278b8"]), "");
    }
}
