//! The registry of `VICTORY_*` switches: one entry per switch with its
//! owner, the wave that registered it, how long it may live and its default.
//!
//! A *lever* is a temporary switch: an experiment, or the way back from a
//! change until it has proven itself. It lives at most [`MAX_LEVER_TTL`]
//! waves after the wave that registered it; then its owner removes it (keeps
//! the branch that won, deletes the other) or registers it again with a
//! reason. `expired_levers` fails the build's tests when one outlives its
//! TTL. A *setting* is a permanent part of the interface (`VICTORY_RT`,
//! paths, modes) and has no TTL.
//!
//! New code reads a switch with [`flag_var!`] / [`flag_var_os!`], which fail
//! to compile when the name is not registered. The ad-hoc
//! `std::env::var("VICTORY_…")` reads that predate the registry are the
//! ast-grep baseline (`.ast-grep/baseline.txt`, rules `victory-env-adhoc` and
//! `victory-switch-literal`); they move here one by one, and the rules stop
//! new ones. The crate has no dependencies, so the translator
//! (`victory-shader`) reads through it too; the shader cache-key tests
//! (`shader_cache_switch_tests`) see these reads.
//!
//! ```compile_fail
//! // An unregistered name is a compile error, in every profile.
//! let _ = victory_flags::flag_var!("VICTORY_NOT_REGISTERED");
//! ```
//!
//! ```
//! let _ = victory_flags::flag_var!("VICTORY_RT");
//! ```
//!
//! [`CURRENT_WAVE`] is bumped by whoever lands a wave on the integration
//! branch. A new major wave counts as more than any TTL: every lever
//! registered under the old major is due.

use std::ffi::OsString;

/// `std::env::var(name).ok()` for a registered switch; `name` must be a
/// constant. Unregistered: a compile error.
#[macro_export]
macro_rules! flag_var {
    ($name:expr) => {{
        const _: () = assert!(
            $crate::registered($name),
            "this VICTORY_* switch is not in victory_flags::FLAGS: register it"
        );
        $crate::__read_var($name)
    }};
}

/// `std::env::var_os(name)` for a registered switch; `name` must be a
/// constant. Unregistered: a compile error.
#[macro_export]
macro_rules! flag_var_os {
    ($name:expr) => {{
        const _: () = assert!(
            $crate::registered($name),
            "this VICTORY_* switch is not in victory_flags::FLAGS: register it"
        );
        $crate::__read_var_os($name)
    }};
}

/// A wave of work: `12.13` is `Wave::new(12, 13)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Wave {
    pub major: u16,
    pub minor: u16,
}

impl Wave {
    pub const fn new(major: u16, minor: u16) -> Self {
        Self { major, minor }
    }

    /// Waves from `self` to `now`; `u16::MAX` across a major wave.
    pub const fn until(self, now: Wave) -> u16 {
        if now.major != self.major {
            u16::MAX
        } else {
            now.minor.saturating_sub(self.minor)
        }
    }
}

/// The wave the integration branch is in.
pub const CURRENT_WAVE: Wave = Wave::new(12, 13);

/// The longest a lever may live, in waves.
pub const MAX_LEVER_TTL: u16 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    /// Temporary: due `ttl` waves after [`Flag::since`] (at most [`MAX_LEVER_TTL`]).
    Lever { ttl: u16 },
    /// Permanent interface.
    Setting,
}

/// What the code does with the switch unset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Default {
    /// On unless set to `0`.
    On,
    /// Off unless set (usually to `1`).
    Off,
    /// A named value (a mode, a size).
    Value(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flag {
    pub name: &'static str,
    /// Who answers for it, and removes it when it is due.
    pub owner: &'static str,
    /// The wave that registered it.
    pub since: Wave,
    pub lifetime: Lifetime,
    pub default: Default,
    /// What the off branch of an on-by-default lever is worth.
    pub off_branch: OffBranch,
}

/// The Wave 12.13 census of on-by-default levers. Checked against the
/// launcher's `CALLER_LEVERS` and the shader cache's hashed switch lists by
/// `victory-gpu`'s `flag_census_matches_launcher_and_shader_cache` test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffBranch {
    /// Not censused (settings, off-by-default levers).
    Unknown,
    /// Selected: the launcher passes the lever through (`CALLER_LEVERS`), so
    /// runs set it to `0` (gpuq set `VICTORY_METAL_OMIT_UNUSED_DS=0`).
    Live,
    /// Selected by nothing: delete the off branch and the switch
    /// (`scripts/lint/dead_flag.py`, an ast-grep codemod).
    Dead,
    /// Selected by nothing, but the name is hashed into the shader cache
    /// key (`TRANSLATION_SWITCHES`, `PER_CONTAINER_SWITCHES`,
    /// `PRESENCE_SWITCHES`): deleting it re-keys every warmed cache, so the
    /// owner decides when; the codemod refuses it.
    DeadHashed,
}

impl Flag {
    /// Whether the switch has outlived its TTL at `now`.
    pub const fn expired(&self, now: Wave) -> bool {
        match self.lifetime {
            Lifetime::Lever { ttl } => self.since.until(now) > ttl,
            Lifetime::Setting => false,
        }
    }
}

/// An on-by-default lever of the Wave 12.13 census.
const fn default_on(name: &'static str, off_branch: OffBranch) -> Flag {
    Flag {
        name,
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::On,
        off_branch,
    }
}

const fn dead(name: &'static str) -> Flag {
    default_on(name, OffBranch::Dead)
}

const fn dead_hashed(name: &'static str) -> Flag {
    default_on(name, OffBranch::DeadHashed)
}

const fn live(name: &'static str) -> Flag {
    default_on(name, OffBranch::Live)
}

const fn setting(name: &'static str, owner: &'static str, default: Default) -> Flag {
    Flag {
        name,
        owner,
        since: Wave::new(12, 13),
        lifetime: Lifetime::Setting,
        default,
        off_branch: OffBranch::Unknown,
    }
}

/// Every registered switch, sorted by name.
pub const FLAGS: &[Flag] = &[
    dead("VICTORY_ALIAS_COPY"),
    dead("VICTORY_ASK_ONCE"),
    dead_hashed("VICTORY_BUILT_BOUNDS"),
    dead_hashed("VICTORY_BVH_FENCES"),
    dead("VICTORY_CARD_BUFFERS"),
    dead("VICTORY_CUT_WAITS"),
    dead("VICTORY_DEPTH_TWINS"),
    dead("VICTORY_DIRECT_WRITES"),
    dead("VICTORY_EARLY_DEPTH"),
    dead_hashed("VICTORY_FIRST_HALF"),
    dead("VICTORY_GAMEPAD_MOUSE"),
    dead("VICTORY_GUARD_HOLES"),
    dead_hashed("VICTORY_HDR_CLAMP"),
    dead("VICTORY_HEAP_RECHECK"),
    dead("VICTORY_HEAP_TEXTURES"),
    dead("VICTORY_KEEP_VIEWS"),
    dead("VICTORY_LATE_WAIT_WRITES"),
    dead("VICTORY_LAZY_PRELUDE"),
    dead("VICTORY_LAZY_TEXTURES"),
    dead_hashed("VICTORY_LDS_START"),
    dead("VICTORY_LIBRARY_HANDLE"),
    dead("VICTORY_LIBRARY_MAP"),
    dead("VICTORY_LIBRARY_TRIM"),
    dead("VICTORY_LIST_POOL"),
    dead("VICTORY_MEMORY_MAP"),
    dead_hashed("VICTORY_MEMORY_NEAR"),
    // RAM-1: `0`, `1` (`victory-gpu` `metal_mem_census`): one `[vm-mem-census]` line every 5 s, observation only.
    Flag {
        name: "VICTORY_MEM_CENSUS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // G4: `a` (gather groups of [32, 2, 1]), `1` (and the threadgroup-tiled kernel)
    // (`victory-gpu` `metal_ambient::GatherV2`).
    Flag {
        name: "VICTORY_METAL_AMBIENT_GATHER_V2",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_ASYNC_AS_ENCODE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Value("0"),
        off_branch: OffBranch::Unknown,
    },
    // W12-165: `1`/`shadow` binding and constant window slots for compute programs without an
    // exact slot list (`victory-gpu` `metal_ccs_const_window`); registered with L8-1.
    Flag {
        name: "VICTORY_METAL_CCS_CONST_WINDOW",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // `0`, `shadow`, `1` (default): `SlotAccess::of_in` and the locked probes' `reached` by a sorted
    // index (`victory-gpu` `metal_ccs_slot_access_fast`).
    Flag {
        name: "VICTORY_METAL_CCS_SLOT_ACCESS_FAST",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::On,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_FAST_COMPUTE_PLAN",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // G2: `0`, `shadow`, `1`, `mismatch` (`1` with a forced fallback, a debug value) (`victory-gpu` `metal_hazard_xlate_batch`).
    Flag {
        name: "VICTORY_METAL_HAZARD_XLATE_BATCH",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_HEAP_FIT_PRUNE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    dead_hashed("VICTORY_METAL_HEAP_INDEX_CLAMP"),
    // L6a: `off` (the base), `shadow`, `on`, `strict`, `range` (`victory-gpu` `held_sync`).
    Flag {
        name: "VICTORY_METAL_HELD_SYNC",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Value("off"),
        off_branch: OffBranch::Unknown,
    },
    // M1b: the reuse cache and REMAP_KEEP let go under host memory pressure (`victory-gpu` `metal_host_relief`).
    Flag {
        name: "VICTORY_METAL_HOST_PRESSURE_RELIEF",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_INDIRECT_BATCH_RESCUED",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    setting("VICTORY_METAL_NATIVE_RT", "steely", Default::Off),
    setting("VICTORY_METAL_NULL_SUBMIT", "steely", Default::Value("0")),
    setting("VICTORY_METAL_NULL_SUBMIT_FROM_3D", "steely", Default::Off),
    live("VICTORY_METAL_OMIT_UNUSED_DS"),
    // L1c: `1`, `shadow` (`victory-gpu` `metal_view_same::ordinary_mode`).
    Flag {
        name: "VICTORY_METAL_ORDINARY_VIEW_SAME",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // `0`, `shadow`, `1` (default): the whole-heap depth parts patched from a journal of changed
    // slots instead of a walk of every view (`victory-gpu` `metal_part_cache_delta`).
    Flag {
        name: "VICTORY_METAL_PART_CACHE_DELTA",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::On,
        off_branch: OffBranch::Unknown,
    },
    // W12-206/215, L4-AQ: `1`, `shadow`, `shadow0`, `skip`, `skip_overlap`
    // (`victory-gpu` `metal_rt_ordered_settle`).
    Flag {
        name: "VICTORY_METAL_RT_ORDERED_SETTLE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_RT_RESOLVE_SCOPE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // `1`, `shadow` (`victory-gpu` `metal_rt_writes_memo`).
    Flag {
        name: "VICTORY_METAL_RT_WRITES_MEMO",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_STAGE_FENCE_FRAGMENT",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Value("0"),
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_STALE_SLOTS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    setting("VICTORY_METAL_SUBMIT_TRACE_FRAME", "steely", Default::Off),
    setting("VICTORY_METAL_SUBMIT_TRACE_OUT", "steely", Default::Off),
    Flag {
        name: "VICTORY_METAL_TBDR_PLANE_CENSUS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    Flag {
        name: "VICTORY_METAL_TBDR_TRIM_COLOR",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // `user-interactive` (default), `user-initiated`, `utility`; `0`/`off`/`default` set none: the
    // QoS class of our backend threads (`victory-metal` `thread_qos::own_thread_start`).
    Flag {
        name: "VICTORY_METAL_THREAD_QOS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Value("user-interactive"),
        off_branch: OffBranch::Unknown,
    },
    // `1` (default; unset and empty too), `0`/`off`/other off: a Wine thread's EPERM from
    // pthread_set_qos_class_self_np falls back to the class's Mach tiers
    // (`native/victorymetal` `_VM_ThreadQos`).
    Flag {
        name: "VICTORY_METAL_THREAD_QOS_FALLBACK",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::On,
        off_branch: OffBranch::Unknown,
    },
    dead_hashed("VICTORY_NAN_GUARD"),
    dead_hashed("VICTORY_NAN_GUARD_INF"),
    dead_hashed("VICTORY_NULL_VIEW_SIZE"),
    dead("VICTORY_PIPELINE_WAIT_SHARED"),
    dead("VICTORY_QUEUE_WAIT"),
    dead("VICTORY_RAW_VIEW_CLAMP"),
    dead("VICTORY_READ_BACK"),
    setting("VICTORY_REPLAY_PAIR_FIXTURES", "steely", Default::Off),
    dead("VICTORY_REUPLOAD_WHEN_FULL"),
    setting("VICTORY_RT", "steely", Default::Value("off")),
    // `0`, `census`, `1`: a ray-tracing structure view's address for lifted ray queries is its
    // `Location` (`census`: only the log lines for view addresses that read 0).
    Flag {
        name: "VICTORY_RT_AS_VIEW_ADDR",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // `0`, `1`: every 60 frames a GPU probe after a lifted dispatch traces each top level's slot
    // and logs `[vm-rt-gpu-probe]` (diagnostic; writes only a buffer of its own).
    Flag {
        name: "VICTORY_RT_GPU_PROBE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    setting("VICTORY_RT_LIFT", "steely", Default::Off),
    Flag {
        name: "VICTORY_RT_SCRATCH_SLOTS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Value("1"),
        off_branch: OffBranch::Unknown,
    },
    setting("VICTORY_RT_STRICT", "steely", Default::Off),
    // `0`, `1`: each compute encoder with a lifted dispatch makes every native ray-tracing
    // structure and the RT slot table resident in it (`useResource`, read), once.
    Flag {
        name: "VICTORY_RT_USE_HEAPS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    // `0`, `1`: native ray tracing reads the console builder's geometry encodings: the stride's
    // 0x8000 flag, format 16 quantized vertices and format 53 meshlet indices (decoded on the
    // CPU into staging), and checks every index against `VertexCount`.
    Flag {
        name: "VICTORY_RT_XBOX_DECODE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    dead("VICTORY_SCRATCH_POOL"),
    setting("VICTORY_SHADER_CORPUS_DIR", "steely", Default::Off),
    live("VICTORY_SHADER_DIRECT_MSL_LEAN"),
    live("VICTORY_SHADER_DMSL_BOUNDS_V2"),
    live("VICTORY_SHADER_DMSL_BOUNDS_V3"),
    live("VICTORY_SHADER_DMSL_FAST_BOUNDS"),
    dead("VICTORY_SPARSE_REFRESH"),
    dead("VICTORY_SPLIT_WAITS"),
    dead("VICTORY_STALE_TEXTURES"),
    dead("VICTORY_SWEEP"),
    dead("VICTORY_TEXTURE_CATCHUP"),
    dead("VICTORY_TEXTURE_GUARD"),
    dead("VICTORY_TEXTURE_SWEEP"),
    // `0`, `census`, `1`, `2`: title thread priorities NORMAL and up (`2`: BELOW_NORMAL and up as
    // asked) become HIGHEST, a title thread starts at HIGHEST, `metal-refresh-ahead` runs at
    // HIGHEST (`census`: only the log lines).
    Flag {
        name: "VICTORY_THREAD_PRECEDENCE",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Off,
        off_branch: OffBranch::Unknown,
    },
    dead_hashed("VICTORY_THREAD_TICKET"),
    // As `VICTORY_METAL_THREAD_QOS`, for the title's threads (`thread_qos::title_thread_start`).
    Flag {
        name: "VICTORY_TITLE_THREAD_QOS",
        owner: "steely",
        since: Wave::new(12, 13),
        lifetime: Lifetime::Lever { ttl: MAX_LEVER_TTL },
        default: Default::Value("user-interactive"),
        off_branch: OffBranch::Unknown,
    },
    dead("VICTORY_TRAIL"),
    dead("VICTORY_VIEW_EXTENT"),
    dead("VICTORY_VIEW_INLINE"),
    dead("VICTORY_WAIT_FORCE"),
    dead("VICTORY_WARM_WINDOWS"),
    dead_hashed("VICTORY_WATER_TILE_SLOTS"),
    dead_hashed("VICTORY_WAVE_DEEP_SKIPS"),
    dead_hashed("VICTORY_WAVE_LOCAL"),
    dead_hashed("VICTORY_WAVE_LOOP_SKIPS"),
    dead_hashed("VICTORY_WAVE_OWN_BITS"),
    dead_hashed("VICTORY_WAVE_WIDE"),
    dead("VICTORY_WIDE_BACK"),
    dead("VICTORY_WRITE_LOG"),
    dead("VICTORY_WRITE_SKIP"),
];

/// The registered switch `name`.
pub fn lookup(name: &str) -> Option<&'static Flag> {
    FLAGS
        .binary_search_by(|flag| flag.name.cmp(name))
        .ok()
        .map(|i| &FLAGS[i])
}

/// Whether `name` is registered; usable in constants ([`flag_var!`]).
pub const fn registered(name: &str) -> bool {
    let name = name.as_bytes();
    let mut i = 0;
    while i < FLAGS.len() {
        let flag = FLAGS[i].name.as_bytes();
        if flag.len() == name.len() {
            let mut j = 0;
            while j < name.len() && flag[j] == name[j] {
                j += 1;
            }
            if j == name.len() {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[doc(hidden)]
pub fn __read_var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

#[doc(hidden)]
pub fn __read_var_os(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lever(since: Wave, ttl: u16) -> Flag {
        Flag {
            since,
            lifetime: Lifetime::Lever { ttl },
            ..dead("VICTORY_PROBE")
        }
    }

    #[test]
    fn expired_levers() {
        let due: Vec<_> = FLAGS
            .iter()
            .filter(|flag| flag.expired(CURRENT_WAVE))
            .map(|flag| {
                format!(
                    "{} (owner {}, since {}.{})",
                    flag.name, flag.owner, flag.since.major, flag.since.minor
                )
            })
            .collect();
        assert!(
            due.is_empty(),
            "levers past their TTL at {CURRENT_WAVE:?}: remove or re-register {due:#?}"
        );
    }

    #[test]
    fn ttl_is_at_most_two_waves() {
        for flag in FLAGS {
            if let Lifetime::Lever { ttl } = flag.lifetime {
                assert!(
                    ttl <= MAX_LEVER_TTL,
                    "{}: ttl {ttl} > {MAX_LEVER_TTL}",
                    flag.name
                );
            }
        }
    }

    #[test]
    fn names_are_victory_sorted_and_unique() {
        for pair in FLAGS.windows(2) {
            assert!(
                pair[0].name < pair[1].name,
                "{} then {}: keep FLAGS sorted and unique",
                pair[0].name,
                pair[1].name
            );
        }
        for flag in FLAGS {
            assert!(flag.name.starts_with("VICTORY_"), "{}", flag.name);
            assert!(
                flag.since <= CURRENT_WAVE,
                "{} registered in a future wave",
                flag.name
            );
        }
    }

    #[test]
    fn a_lever_is_due_after_its_ttl() {
        let flag = lever(Wave::new(12, 13), 2);
        assert!(!flag.expired(Wave::new(12, 13)));
        assert!(!flag.expired(Wave::new(12, 15)));
        assert!(flag.expired(Wave::new(12, 16)));
        assert!(
            flag.expired(Wave::new(13, 0)),
            "a new major wave closes every lever"
        );
        assert!(!setting("VICTORY_RT", "x", Default::Off).expired(Wave::new(99, 0)));
    }

    #[test]
    fn registered_is_lookup_in_a_constant() {
        for flag in FLAGS {
            assert!(registered(flag.name), "{}", flag.name);
        }
        for name in [
            "",
            "VICTORY_",
            "VICTORY_R",
            "VICTORY_RTX",
            "victory_rt",
            "VICTORY_NOT_A_SWITCH",
        ] {
            assert_eq!(registered(name), lookup(name).is_some(), "{name:?}");
            assert!(!registered(name), "{name:?}");
        }
    }

    const DEAD: usize = 41;
    const DEAD_HASHED: usize = 17;
    const LIVE: usize = 5;

    #[test]
    fn the_default_on_census_is_registered() {
        let count = |kind| FLAGS.iter().filter(|flag| flag.off_branch == kind).count();
        assert_eq!(
            (
                count(OffBranch::Dead),
                count(OffBranch::DeadHashed),
                count(OffBranch::Live)
            ),
            (DEAD, DEAD_HASHED, LIVE)
        );
        assert_eq!(DEAD + DEAD_HASHED + LIVE, 63, "the census list");
        assert!(
            FLAGS
                .iter()
                .filter(|flag| flag.off_branch != OffBranch::Unknown)
                .all(|flag| flag.default == Default::On)
        );
        assert_eq!(lookup("VICTORY_NOT_A_SWITCH"), None);
    }
}
