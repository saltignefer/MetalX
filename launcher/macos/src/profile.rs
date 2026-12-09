//! Launch profiles: the console and the `VICTORY_*` switches a Warm and a Play share.
//!
//! Warm and Play apply the same `switches()` and open the same cache directory, which
//! is named by the profile, the hash of those switches and the Metal bridge
//! (`Paths::cache`). A changed switch therefore opens a fresh cache instead of mixing
//! translations made under different switches.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileId {
    #[default]
    SeriesSWave7,
    SeriesXRt,
    SeriesSWave6,
}

impl ProfileId {
    pub const ALL: [Self; 3] = [Self::SeriesSWave7, Self::SeriesXRt, Self::SeriesSWave6];

    pub fn profile(self) -> &'static Profile {
        match self {
            Self::SeriesSWave7 => &SERIES_S_WAVE7,
            Self::SeriesXRt => &SERIES_X_RT,
            Self::SeriesSWave6 => &SERIES_S_WAVE6,
        }
    }

    /// The profile whose `slug` this is, exactly as `--print-switches` and settings name it.
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.profile().slug == slug)
    }
}

pub struct Profile {
    pub id: ProfileId,
    /// Lowercase, stable: part of the cache directory name.
    pub slug: &'static str,
    pub name: &'static str,
    pub summary: &'static str,
    /// The console the title sees (`victory run --console`, `VICTORY_CONSOLE` for run-worker.sh).
    pub console: &'static str,
    /// Play only: the window size. Not part of the cache key.
    pub window: &'static str,
    env: &'static [(&'static str, &'static str)],
}

/// Applied to Warm and Play alike, under every profile; a profile may override them.
///
/// `ARCHIVE_MESH`, `TITLE_BARRIERS`, `COALESCE_CS`, `ASYNC_SUBMIT` and `OPEN_CB` are
/// read nowhere since cb637d71 made them always on, and the runtime reads
/// `FENCE_ELISION` only as `verify`, so `1` is the default. They stay because
/// `switch_hash` names the cache directory: dropping one orphans every warmed cache.
const SHARED: &[(&str, &str)] = &[
    ("VICTORY_METAL_ARCHIVE_MESH", "1"),
    ("VICTORY_METAL_TITLE_BARRIERS", "1"),
    ("VICTORY_METAL_FENCE_ELISION", "1"),
    ("VICTORY_METAL_COALESCE_CS", "1"),
    ("VICTORY_METAL_ASYNC_SUBMIT", "1"),
    ("VICTORY_METAL_OPEN_CB", "1"),
    ("VICTORY_RT", "log"),
];

/// The Wave 7 shader and runtime switches the Series S and Series X Wave 7 profiles share.
const WAVE7: &[(&str, &str)] = &[
    ("VICTORY_MSC_GPU_FAMILY", "apple9"),
    ("VICTORY_MSC_DEPLOY_TARGET", "15.0"),
    ("VICTORY_METAL_HEAPS_SUBMIT_PRIORITY", "1"),
    ("VICTORY_FLOAT_LEAN", "3"),
    ("VICTORY_SHADER_EXEC_SSA", "1"),
    ("VICTORY_SHADER_EXEC_SSA_V2", "1"),
    ("VICTORY_SHADER_REMAT", "1"),
    ("VICTORY_SHADER_REMAT_CAP", "256"),
    ("VICTORY_SHADER_FP_ZERO_TEST", "1"),
    ("VICTORY_SHADER_CONST_WINDOW", "1"),
    ("VICTORY_SHADER_VEC_RAW_LOAD", "1"),
    ("VICTORY_SHADER_SINK_D_LOADS", "1"),
    ("VICTORY_WAVE64_SLOT_DIET", "all"),
    ("VICTORY_WAVE64_PAIRED_COST", "2"),
    ("VICTORY_METAL_PURE_BATCH_WRITE", "1"),
    ("VICTORY_METAL_PURE_TEX_FAST", "1"),
    ("VICTORY_METAL_LOSSLESS_TEX", "2"),
    ("VICTORY_METAL_DEPTH_SYNC_L2", "1"),
];

const SERIES_S_WAVE7_ENV: &[(&str, &str)] = &[
    ("VICTORY_METALFX", "temporal"),
    ("VICTORY_METALFX_FG", "0"),
    ("VICTORY_NATIVE_1440P", "0"),
];

/// Native ray tracing: `victory_gpu::rt` takes `VICTORY_RT=native` only with
/// `VICTORY_METAL_NATIVE_RT=1` armed (any other value is off or logging), and the title's
/// traversals reach it only through `VICTORY_RT_LIFT=1`.
const SERIES_X_RT_ENV: &[(&str, &str)] = &[
    ("VICTORY_METALFX", "off"),
    ("VICTORY_METALFX_FG", "0"),
    ("VICTORY_RT", "native"),
    ("VICTORY_METAL_NATIVE_RT", "1"),
    ("VICTORY_RT_LIFT", "1"),
    ("VICTORY_NATIVE_1440P", "1"),
    ("VICTORY_METAL_RT_FAST_AS", "1"),
];

const SERIES_S_WAVE6_ENV: &[(&str, &str)] = &[
    ("VICTORY_METALFX", "temporal"),
    ("VICTORY_METALFX_FG", "0"),
    ("VICTORY_NATIVE_1440P", "0"),
    ("VICTORY_MSC_GPU_FAMILY", "apple9"),
    ("VICTORY_MSC_DEPLOY_TARGET", "15.0"),
    ("VICTORY_METAL_HEAPS_SUBMIT_PRIORITY", "1"),
    ("VICTORY_FLOAT_LEAN", "2"),
    ("VICTORY_SHADER_EXEC_SSA", "1"),
    ("VICTORY_SHADER_REMAT", "1"),
    ("VICTORY_WAVE64_SLOT_DIET", "all"),
    ("VICTORY_WAVE64_PAIRED_COST", "2"),
    ("VICTORY_METAL_PURE_BATCH_WRITE", "1"),
    ("VICTORY_METAL_PURE_TEX_FAST", "1"),
    ("VICTORY_METAL_LOSSLESS_TEX", "2"),
    ("VICTORY_METAL_DEPTH_SYNC_L2", "1"),
];

static SERIES_S_WAVE7: Profile = Profile {
    id: ProfileId::SeriesSWave7,
    slug: "series-s-wave7",
    name: "Series S · Wave 7 Performance",
    summary: "MetalFX temporal · Wave 7 shader pack",
    console: "series-s",
    window: "1920x1080",
    env: SERIES_S_WAVE7_ENV,
};

static SERIES_X_RT: Profile = Profile {
    id: ProfileId::SeriesXRt,
    slug: "series-x-rt",
    name: "Series X · Native RT (1440p)",
    summary: "Native 1440p · ray tracing · Wave 7 shader pack",
    console: "series-x",
    window: "1280x720",
    env: SERIES_X_RT_ENV,
};

static SERIES_S_WAVE6: Profile = Profile {
    id: ProfileId::SeriesSWave6,
    slug: "series-s-wave6",
    name: "Series S · Certified Stable",
    summary: "MetalFX temporal · Wave 6 base",
    console: "series-s",
    window: "1920x1080",
    env: SERIES_S_WAVE6_ENV,
};

pub(crate) fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl Profile {
    /// Every switch Warm and Play both set, sorted by name; the last value of a name wins.
    pub fn switches(&self) -> Vec<(&'static str, &'static str)> {
        let wave7 = if self.id == ProfileId::SeriesSWave6 {
            &[][..]
        } else {
            WAVE7
        };
        let mut merged = BTreeMap::new();
        for &(name, value) in SHARED.iter().chain(wave7).chain(self.env) {
            merged.insert(name, value);
        }
        merged.insert("VICTORY_CONSOLE", self.console);
        merged.into_iter().collect()
    }

    pub fn switch(&self, name: &str) -> Option<&'static str> {
        self.switches()
            .into_iter()
            .find_map(|(n, value)| (n == name).then_some(value))
    }

    /// FNV-1a 64 over `name=value\0` of `switches()`: stable across builds and Rust versions.
    pub fn switch_hash(&self) -> u64 {
        fnv1a(
            self.switches().into_iter().flat_map(|(name, value)| {
                name.bytes().chain(*b"=").chain(value.bytes()).chain([0])
            }),
        )
    }

    pub fn switch_hash_hex(&self) -> String {
        format!("{:016x}", self.switch_hash())
    }

    /// The profile's part of the cache directory's key: the profile and its switches.
    pub fn cache_key(&self) -> String {
        format!("{}-{}", self.slug, &self.switch_hash_hex()[..12])
    }

    /// Whether the profile pins Apple9 AIR, which only an Apple9 GPU on macOS 15+ runs.
    pub fn needs_apple9(&self) -> bool {
        self.switch("VICTORY_MSC_GPU_FAMILY") == Some("apple9")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn each_profile_sets_the_switches_it_promises() {
        let s7 = ProfileId::SeriesSWave7.profile();
        assert_eq!(s7.switch("VICTORY_CONSOLE"), Some("series-s"));
        assert_eq!(s7.switch("VICTORY_METALFX"), Some("temporal"));
        assert_eq!(s7.switch("VICTORY_FLOAT_LEAN"), Some("3"));
        assert_eq!(s7.switch("VICTORY_SHADER_EXEC_SSA_V2"), Some("1"));
        assert_eq!(s7.switch("VICTORY_SHADER_REMAT_CAP"), Some("256"));
        assert_eq!(s7.switch("VICTORY_RT"), Some("log"));
        assert_eq!(s7.switch("VICTORY_MSC_GPU_FAMILY"), Some("apple9"));

        let x = ProfileId::SeriesXRt.profile();
        assert_eq!(x.switch("VICTORY_CONSOLE"), Some("series-x"));
        assert_eq!(x.switch("VICTORY_METALFX"), Some("off"));
        assert_eq!(
            x.switch("VICTORY_RT"),
            Some("native"),
            "the profile overrides the shared RT=log; RT=1 would parse as off"
        );
        assert_eq!(x.switch("VICTORY_METAL_NATIVE_RT"), Some("1"));
        assert_eq!(x.switch("VICTORY_RT_LIFT"), Some("1"));
        assert_eq!(x.switch("VICTORY_NATIVE_1440P"), Some("1"));
        assert_eq!(x.switch("VICTORY_METAL_RT_FAST_AS"), Some("1"));
        assert_eq!(x.switch("VICTORY_METALFX"), Some("off"));
        // only the RT profile arms native RT and the lift
        for id in [ProfileId::SeriesSWave7, ProfileId::SeriesSWave6] {
            let profile = id.profile();
            assert_eq!(profile.switch("VICTORY_RT"), Some("log"), "{id:?}");
            assert_eq!(profile.switch("VICTORY_METAL_NATIVE_RT"), None, "{id:?}");
            assert_eq!(profile.switch("VICTORY_RT_LIFT"), None, "{id:?}");
        }
        for (name, value) in WAVE7 {
            assert_eq!(x.switch(name), Some(*value), "{name}");
        }

        let s6 = ProfileId::SeriesSWave6.profile();
        assert_eq!(s6.switch("VICTORY_FLOAT_LEAN"), Some("2"));
        for wave7_only in [
            "VICTORY_SHADER_EXEC_SSA_V2",
            "VICTORY_SHADER_REMAT_CAP",
            "VICTORY_SHADER_FP_ZERO_TEST",
            "VICTORY_SHADER_CONST_WINDOW",
            "VICTORY_SHADER_VEC_RAW_LOAD",
            "VICTORY_SHADER_SINK_D_LOADS",
        ] {
            assert_eq!(s6.switch(wave7_only), None, "{wave7_only}");
        }
        assert!(ProfileId::ALL.iter().all(|id| id.profile().needs_apple9()));
    }

    #[test]
    fn switches_are_sorted_unique_and_hash_deterministically() {
        for id in ProfileId::ALL {
            let profile = id.profile();
            let switches = profile.switches();
            let names: Vec<_> = switches.iter().map(|(n, _)| *n).collect();
            let mut sorted = names.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(names, sorted, "{:?}", id);
            assert!(names.iter().all(|n| n.starts_with("VICTORY_")));
            assert_eq!(profile.switch_hash(), id.profile().switch_hash());
            assert_eq!(profile.id, id);
        }
        // The published FNV-1a 64 vectors: the hash stays the same across launcher builds.
        assert_eq!(fnv1a([0u8; 0]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(*b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(*b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn profiles_have_distinct_cache_keys() {
        let keys: HashSet<_> = ProfileId::ALL.map(|id| id.profile().cache_key()).into();
        let hashes: HashSet<_> = ProfileId::ALL.map(|id| id.profile().switch_hash()).into();
        assert_eq!((keys.len(), hashes.len()), (3, 3));
        for id in ProfileId::ALL {
            let key = id.profile().cache_key();
            assert!(key.starts_with(id.profile().slug));
            assert!(
                key.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
                "{key}"
            );
        }
    }

    #[test]
    fn slugs_name_their_profiles() {
        for id in ProfileId::ALL {
            let slug = id.profile().slug;
            assert_eq!(ProfileId::from_slug(slug), Some(id));
            assert_eq!(serde_json::to_string(&id).unwrap(), format!("\"{slug}\""));
        }
        for unknown in [
            "",
            "series-s",
            "series-x",
            "SERIES-S-WAVE7",
            "series-s-wave7 ",
        ] {
            assert_eq!(ProfileId::from_slug(unknown), None, "{unknown:?}");
        }
    }

    #[test]
    fn profile_ids_round_trip_through_settings_json() {
        for id in ProfileId::ALL {
            let json = serde_json::to_string(&id).unwrap();
            assert_eq!(serde_json::from_str::<ProfileId>(&json).unwrap(), id);
        }
        assert_eq!(
            serde_json::to_string(&ProfileId::SeriesXRt).unwrap(),
            "\"series-x-rt\""
        );
    }
}
