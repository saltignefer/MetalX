use crate::cache::{BridgeFiles, FileStamp};
use crate::jobs::Kind;
use crate::profile::{Profile, ProfileId};
use serde::{Deserialize, Serialize};
use std::env;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

/// Newest first: the Wave 9 build, the Wave 8 defaults-on build (the clean Wave 8 runtime
/// pack on without switches), the Wave 8 builds, the Wave 7 builds, then the Wave 6 base. Of these only
/// `veha7-wave7-3b` and newer honour Play's `VICTORY_METAL_COMPILE_SPLASH_GATE`; the older
/// ones ignore it.
const VICTORY_BUILDS: [&str; 9] = [
    "veha9-wave9-1",
    "veha9-wave8-defaults-on",
    "veha8-wave8-1b",
    "veha8-wave8-1",
    "veha7-wave7-3b",
    "veha7-wave7-3a",
    "veha7-wave7-2",
    "veha7-wave7-1",
    "veha6-wave6-1",
];
/// The approved bridge stage of the Wave 5 consolidation, under the runtime.
const APPROVED_BRIDGE: &str =
    "perf-evidence/fhd-gpu-budget.HqHITg/ergo-wave/d-veha5-consolidate/stage";
const RUNNER_BRIDGE: &str = "native/victorymetal/build/wine-stage";
const RUNNER_VICTORY: &str = "target/x86_64-pc-windows-msvc/release/victory.exe";
const CROSSOVER_APPS: [&str; 2] = [
    "/Applications/CrossOver Preview.app",
    "/Applications/CrossOver.app",
];
const CROSSOVER_WINE: &str = "Contents/SharedSupport/CrossOver";
const GAME_INSTALLS: [&str; 2] = [
    "metalvi-runtime/game-1.0.2.1",
    "Downloads/GTA6.Xbox.v1.0.2.1",
];
pub const GAME_EXE: &str = "game_scarlett_master.exe";
/// What Warm and Play load from the bridge stage: the converter, the unix bridge and the
/// PE bridge. A Warm's cache is valid only under these same three files.
pub(crate) const BRIDGE_FILES: [&str; 3] = [
    "x86_64-unix/libvictorymsc.dylib",
    "x86_64-unix/victorymetal.so",
    "x86_64-windows/victorymetal.dll",
];
/// The split bridge's arm64 half, next to `victorymetal.so` (where its proxy starts it
/// from unless [`SPLIT_DAEMON_VAR`] names another, `Paths::bridge_daemon`): optional, but
/// when the stage has one it answers which selectors the bridge
/// carries (`VICTORY_METAL_PSO_TG_CAP`, `VICTORY_METAL_MESH_TG_CAP`), so its bytes name
/// the cache too (`cache::bridge_fingerprint`) and a daemon-only upgrade or downgrade
/// makes a warm cache stale.
pub(crate) const BRIDGE_DAEMON: &str = "victorymetal-daemon";
/// The proxy starts the daemon this names instead of [`BRIDGE_DAEMON`] (`Paths::bridge_daemon`).
pub(crate) const SPLIT_DAEMON_VAR: &str = "VICTORY_METAL_SPLIT_DAEMON";
/// The run-worker.sh worker every Play runs as, whatever the profile. run-worker.sh sets
/// `VICTORY_DATA_DIR` to `workers/<worker>/data` and `VICTORY_CACHE_DIR` to
/// `workers/<worker>/cache` without overrides, so one name keeps the player's saves in
/// one place; `Paths::prepare_play` links that `cache` to the profile's own cache.
pub const PLAY_WORKER: &str = "launcher";
/// Workers older launchers played as, one per profile: `workers/launcher-<profile>`.
const LEGACY_WORKER_PREFIX: &[u8] = b"launcher-";
/// The scene worker Play used before those.
const LEGACY_SCENE_WORKER: &str = "scene-play-xz2h9x";
/// Scripts run-worker.sh runs from `<VICTORY_REPO>`; Play's repository links them from
/// the Play stage, else from the checkout run-worker.sh falls back to itself.
const PLAY_SCRIPTS: [&str; 2] = [
    "scripts/macos/gpu-status.py",
    "scripts/macos/analyze-run.py",
];
/// That checkout, under the home folder that holds `metalvi-runtime`.
const REPO_CHECKOUT: &str = "IdeaProjects/MetalVI";
/// The title's folders under `data/<title id>`: XGameSave containers (`victory-hle`'s
/// `xgamesave.rs`), and scratch the title rewrites every session, telemetry among it.
const SAVES_DIR: &str = "saves";
const SCRATCH_DIR: &str = "temp";

/// Play only, on top of the profile's switches: run-worker.sh's window and session settings.
const PLAY_SESSION: &[(&str, &str)] = &[
    ("VICTORY_METAL_NATIVE", "1"),
    ("VICTORY_METAL_SNAP_EVERY", "18446744073709551615"),
    ("VICTORY_AUDIO_MUTE", "0"),
    ("VICTORY_EXIT_AFTER_3D_FRAMES", "0"),
    ("VICTORY_TIMEOUT_SECS", "0"),
    ("VICTORY_ALLOW_PARALLEL_GPU", "0"),
    // the first 3D frame waits behind the title's splash and a progress bar
    // until shader and pipeline compilation drains; builds without the gate ignore it
    (SPLASH_GATE, "1"),
];

/// Snapshot settings a Play takes from the caller's environment over [`PLAY_SESSION`]'s
/// "never" (`VICTORY_METAL_SNAP_EVERY`) and the `VICTORY_*` sweep of [`prepare_with`].
/// They only pick which presents `victory-gpu` reads back, so they stay out of Warm,
/// the extra variables and the cache's name.
const PLAY_CALLER_SNAPSHOTS: [&str; 4] = [
    "VICTORY_METAL_SNAP_DIR",
    "VICTORY_METAL_SNAP_EVERY",
    "VICTORY_METAL_SNAP_3D_EVERY",
    "VICTORY_METAL_SNAP_3D_BURSTS",
];

/// Every Play sets it to `1`, last ([`PLAY_SESSION`]).
const SPLASH_GATE: &str = "VICTORY_METAL_COMPILE_SPLASH_GATE";

/// Warm only, on top of the profile's switches: build Metal pipelines into archives.
/// The compile splash gate is on by default in the build; a Warm has no window, so it
/// turns the gate off explicitly. The gate never changes a shader, pipeline or stamp.
const WARM_SESSION: &[(&str, &str)] = &[
    ("VICTORY_METAL", "render"),
    ("VICTORY_METAL_ARCHIVE", "1"),
    ("VICTORY_METAL_COMPILE_SPLASH_GATE", "0"),
];

/// The first Direct MSL warm pass sets it: `.vmsl` sources are emitted and no direct
/// pipeline is built from them (`metal_direct_msl::emit_only`). The last pass never has it.
const DIRECT_MSL_EMIT_ONLY: &str = "VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY";
/// Compiles the emitted sources into `.dmsl.metallib` libraries and removes the archive
/// shards they make stale: in the app bundle's `Resources` (`package.sh`), else the Play stage
/// or the checkout ([`Paths::dmsl_compiler`]).
pub(crate) const DMSL_COMPILER: &str = "scripts/macos/compile_dmsl_air.py";
/// [`DMSL_COMPILER`]'s file name, as `package.sh` puts it in `Contents/Resources`.
const DMSL_COMPILER_FILE: &str = "compile_dmsl_air.py";
/// The Python the compiler runs under: the Command Line Tools' own, which `xcrun metal`
/// needs anyway.
const PYTHON: &str = "/usr/bin/python3";

/// One pass of a Warm, in [`Paths::warm_plan`] order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarmStage {
    /// Direct MSL only: `victory.exe warm --metal` with [`DIRECT_MSL_EMIT_ONLY`], which writes
    /// the shaders, the MSC conversions and every `.vmsl` source and builds no direct
    /// pipeline from a source library.
    EmitSources,
    /// Direct MSL only: [`DMSL_COMPILER`] `--strict` compiles every source into its
    /// `.dmsl.metallib` and removes older Direct MSL archive shards; any failure stops the Warm.
    CompileAir,
    /// `victory.exe warm --metal`: every pipeline into the archives, direct ones from the
    /// `.dmsl.metallib` libraries when Direct MSL is on.
    WarmArchives,
}

impl WarmStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::EmitSources => "emit Direct MSL sources",
            Self::CompileAir => "compile Direct MSL libraries",
            Self::WarmArchives => "warm Metal pipelines",
        }
    }

    /// Whether the stage runs `victory.exe` under the warm Wine prefix.
    pub fn runs_victory(self) -> bool {
        !matches!(self, Self::CompileAir)
    }
}

/// Which Direct MSL a run takes: compute programs (`compute`), pixel programs (`fragment`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DirectMsl {
    pub compute: bool,
    pub fragment: bool,
}

impl DirectMsl {
    pub fn any(self) -> bool {
        self.compute || self.fragment
    }

    /// What a run whose variables are `var` takes, read as `victory-gpu`'s
    /// `metal_direct_msl::enabled` and `fragment_enabled` read them: compute at
    /// `VICTORY_SHADER_DIRECT_MSL=1`, or at `rt_only` with `VICTORY_SHADER_RT_OPT=1` (without it
    /// every ray query is refused, so compute stays off); fragments at
    /// `VICTORY_SHADER_DIRECT_MSL_PS=1`. Under effective native compares (`emit::native_fcmp`:
    /// `VICTORY_SHADER_NATIVE_FCMP=1` with `VICTORY_MSC_COMPAT_FLAGS` keeping NaN compares) both
    /// are off unless `VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1` asks and the math is safe
    /// (`VICTORY_SHADER_DIRECT_MSL_FAST_MATH` not `1`).
    fn of(var: impl Fn(&str) -> Option<String>) -> Self {
        let is = |name: &str, value: &str| var(name).as_deref() == Some(value);
        let compute = match var("VICTORY_SHADER_DIRECT_MSL").as_deref() {
            Some("1") => true,
            Some("rt_only") => is("VICTORY_SHADER_RT_OPT", "1"),
            _ => false,
        };
        let native_fcmp = var("VICTORY_SHADER_NATIVE_FCMP").as_deref().map(str::trim) == Some("1")
            && msc_preserves_nan(var("VICTORY_MSC_COMPAT_FLAGS").as_deref());
        let allowed = !native_fcmp
            || (is("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP", "1") && !is("VICTORY_SHADER_DIRECT_MSL_FAST_MATH", "1"));
        Self {
            compute: compute && allowed,
            fragment: is("VICTORY_SHADER_DIRECT_MSL_PS", "1") && allowed,
        }
    }
}

/// Whether a `VICTORY_MSC_COMPAT_FLAGS` value (unset: `None`) keeps NaN compares
/// (`DisableNanInfOptimization`, `0x200`), read as `victory-shader`'s `emit::msc_preserves_nan_for`
/// reads it: unset, empty, `default` and any refused value are `0xd`; `bounds` is `0x1`, `none`
/// is `0`; otherwise `0x`/`0X` and hex digits, no bit past `0x7ff`.
fn msc_preserves_nan(compat: Option<&str>) -> bool {
    const DEFAULT: u64 = 0xd;
    let flags = match compat {
        None | Some("" | "default") => DEFAULT,
        Some("bounds") => 0x1,
        Some("none") => 0,
        Some(v) => v
            .strip_prefix("0x")
            .or_else(|| v.strip_prefix("0X"))
            .filter(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_hexdigit()))
            .and_then(|d| u64::from_str_radix(d, 16).ok())
            .filter(|mask| mask & !0x7ff == 0)
            .unwrap_or(DEFAULT),
    };
    flags & 0x200 != 0
}

/// Every variable a Warm sets from the profile: `WARM_SESSION`, then the profile's switches
/// over it, sorted by name. `metalvi-launcher --print-switches` prints exactly these, so
/// offline warms and benchmarks use the launcher's own set.
pub fn warm_switches(profile: &Profile) -> Vec<(&'static str, &'static str)> {
    let mut merged: std::collections::BTreeMap<_, _> = WARM_SESSION.iter().copied().collect();
    merged.extend(profile.switches());
    merged.into_iter().collect()
}

/// What the launcher sets itself for a Warm or a Play, apart from the profile's switches,
/// the sessions and the caller levers: paths, and the Play choices with their own controls.
const LAUNCHER_VARS: [&str; 10] = [
    "VICTORY_REPO",
    "VICTORY_BIN",
    "VICTORY_GAME_EXE_WIN",
    "VICTORY_CACHE_DIR",
    "VICTORY_DATA_DIR",
    "VICTORY_WINDOW_SIZE",
    "VICTORY_METALFX",
    "VICTORY_WINDOW_MONITOR",
    "VICTORY_AUDIO_MUTE",
    "MTL_HUD_ENABLED",
];

/// `^[A-Za-z_][A-Za-z0-9_]*$`: a name a shell and `env` take as it is.
pub fn valid_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Why `name=value` cannot be one of the app's extra variables, if it cannot. They are
/// `VICTORY_*` variables only, never one the launcher, a profile or a caller lever sets:
/// those name or key the shader cache, so Warm and Play must agree on them, and a host
/// variable (`PATH`, `DYLD_*`, `WINE*`, …) would change what runs.
pub fn extra_env_issue(name: &str, value: &str) -> Option<String> {
    if !valid_env_name(name) {
        return Some(format!(
            "{name:?} is not a variable name: letters, digits and _ only."
        ));
    }
    if !name.starts_with("VICTORY_") {
        return Some(format!(
            "{name} is not a VICTORY_* variable. Extra variables are VICTORY_* only."
        ));
    }
    if value.contains(['\0', '\n', '\r']) {
        return Some(format!("{name}'s value holds a line break or NUL."));
    }
    let profile_sets = ProfileId::ALL.iter().any(|id| {
        warm_switches(id.profile())
            .iter()
            .any(|(key, _)| *key == name)
    });
    if profile_sets {
        return Some(format!(
            "{name} is a profile switch. Choose another profile or console instead."
        ));
    }
    if CALLER_LEVERS.contains(&name) || MSC_APPLE9.iter().any(|(key, _)| *key == name) {
        return Some(format!(
            "{name} is a caller lever. Set it in the environment the launcher starts from."
        ));
    }
    if LAUNCHER_VARS.contains(&name) || PLAY_SESSION.iter().any(|(key, _)| *key == name) {
        return Some(format!(
            "The launcher sets {name} itself. Use its own setting instead."
        ));
    }
    None
}

/// The extra variables of `vars` that [`extra_env_issue`] takes, the last of a name winning.
pub fn usable_extra_env(vars: &[(String, String)]) -> Vec<(String, String)> {
    let mut kept: Vec<(String, String)> = Vec::new();
    for (key, value) in vars {
        if extra_env_issue(key, value).is_none() {
            kept.retain(|(k, _)| k != key);
            kept.push((key.clone(), value.clone()));
        }
    }
    kept
}

pub const GAME: &str = "Grand Theft Auto VI";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Field {
    Victory,
    Wine,
    WarmBridge,
    PlayStage,
    Game,
}

impl Field {
    pub const ALL: [Self; 5] = [
        Self::Victory,
        Self::Wine,
        Self::WarmBridge,
        Self::PlayStage,
        Self::Game,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Victory => "VIctory executable",
            Self::Wine => "Wine / CrossOver",
            Self::WarmBridge => "Metal bridge stage",
            Self::PlayStage => "Runner stage",
            Self::Game => "Game install",
        }
    }

    pub fn picks_file(self) -> bool {
        self == Self::Victory
    }
}

/// Saved choices. A path left unset is discovered again each time the launcher resolves.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    victory: Option<PathBuf>,
    wine: Option<PathBuf>,
    play_stage: Option<PathBuf>,
    warm_bridge: Option<PathBuf>,
    game: Option<PathBuf>,
    pub profile: ProfileId,
}

impl Settings {
    pub fn set(&mut self, field: Field, path: PathBuf) {
        *match field {
            Field::Victory => &mut self.victory,
            Field::Wine => &mut self.wine,
            Field::PlayStage => &mut self.play_stage,
            Field::WarmBridge => &mut self.warm_bridge,
            Field::Game => &mut self.game,
        } = Some(path);
    }

    /// Forgets every saved path, keeping the selected profile.
    pub fn detected(&self) -> Self {
        Self {
            profile: self.profile,
            ..Self::default()
        }
    }

    pub fn resolve(&self, home: &Path) -> Paths {
        let runtime = home.join("metalvi-runtime");
        let play_stage = self
            .play_stage
            .clone()
            .unwrap_or_else(|| runtime.join("launcher-runner"));
        Paths {
            victory: self
                .victory
                .clone()
                .unwrap_or_else(|| discover_victory(&runtime, &play_stage)),
            wine: self
                .wine
                .clone()
                .unwrap_or_else(|| discover_wine(&runtime, CROSSOVER_APPS.map(Path::new))),
            warm_bridge: self
                .warm_bridge
                .clone()
                .unwrap_or_else(|| discover_bridge(&runtime, &play_stage)),
            game: self.game.clone().unwrap_or_else(|| discover_game(home)),
            warm_prefix: runtime.join("launcher/warm-prefix"),
            profile: self.profile,
            play_env: Vec::new(),
            extra_env: Vec::new(),
            play_stage,
            runtime,
        }
    }
}

fn first_or(candidates: Vec<PathBuf>, found: impl Fn(&Path) -> bool) -> PathBuf {
    candidates
        .iter()
        .find(|path| found(path))
        .or(candidates.first())
        .cloned()
        .unwrap_or_default()
}

fn discover_victory(runtime: &Path, play_stage: &Path) -> PathBuf {
    let msvc = runtime.join("cargo-target-msvc");
    let mut candidates: Vec<_> = VICTORY_BUILDS
        .iter()
        .map(|build| msvc.join(build).join("victory.exe"))
        .collect();
    candidates.push(play_stage.join(RUNNER_VICTORY));
    // run-worker.sh refuses a victory.exe without an execute bit (`-x`)
    first_or(candidates, executable)
}

fn discover_wine<'a>(runtime: &Path, apps: impl IntoIterator<Item = &'a Path>) -> PathBuf {
    let mut candidates = vec![runtime.join("wine-audio-stage")];
    candidates.extend(apps.into_iter().map(|app| app.join(CROSSOVER_WINE)));
    first_or(candidates, |root| {
        executable(&root.join("bin/wine")) && executable(&root.join("bin/wineserver"))
    })
}

fn is_bridge(stage: &Path) -> bool {
    BRIDGE_FILES.iter().all(|part| stage.join(part).is_file())
}

/// The approved stage, then the newest complete `wine-stage-*`, then the Play stage's own.
fn discover_bridge(runtime: &Path, play_stage: &Path) -> PathBuf {
    let mut staged: Vec<_> = fs::read_dir(runtime)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .as_encoded_bytes()
                .starts_with(b"wine-stage-")
        })
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .collect();
    staged.sort_unstable_by(|a, b| b.cmp(a));
    let mut candidates = vec![runtime.join(APPROVED_BRIDGE)];
    candidates.extend(staged.into_iter().map(|(_, path)| path));
    candidates.push(play_stage.join(RUNNER_BRIDGE));
    first_or(candidates, is_bridge)
}

fn discover_game(home: &Path) -> PathBuf {
    let candidates = GAME_INSTALLS.iter().map(|dir| home.join(dir)).collect();
    first_or(candidates, |dir| dir.join(GAME_EXE).is_file())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Paths {
    pub runtime: PathBuf,
    pub victory: PathBuf,
    pub wine: PathBuf,
    pub play_stage: PathBuf,
    pub warm_bridge: PathBuf,
    warm_prefix: PathBuf,
    pub game: PathBuf,
    #[serde(default)]
    profile: ProfileId,
    /// Play only, after the profile's switches: the launcher's per-game choices (window
    /// size, MetalFX, HUD, monitor, mute). Warm never sees them, so they leave the
    /// shader cache and its readiness alone.
    #[serde(default)]
    pub play_env: Vec<(String, String)>,
    /// Warm and Play alike, after the profile's switches: the app's extra `VICTORY_*`
    /// variables ([`extra_env_issue`]). Any of them may change the shaders, so they name
    /// the cache directory ([`Self::cache_named`]) and a Play never meets a cache warmed
    /// without them.
    #[serde(default)]
    pub extra_env: Vec<(String, String)>,
}

impl Paths {
    pub fn field(&self, field: Field) -> &Path {
        match field {
            Field::Victory => &self.victory,
            Field::Wine => &self.wine,
            Field::PlayStage => &self.play_stage,
            Field::WarmBridge => &self.warm_bridge,
            Field::Game => &self.game,
        }
    }

    pub fn profile(&self) -> &'static Profile {
        self.profile.profile()
    }

    /// The same paths under another profile, for a game that overrides the console.
    pub fn set_profile(&mut self, profile: ProfileId) {
        self.profile = profile;
    }

    /// Where a Wine runtime may be: the runtime's own stage, then each CrossOver app.
    pub fn wine_candidates(&self) -> Vec<PathBuf> {
        let mut candidates = vec![self.runtime.join("wine-audio-stage")];
        candidates.extend(
            CROSSOVER_APPS
                .iter()
                .map(|app| Path::new(app).join(CROSSOVER_WINE)),
        );
        candidates
    }

    /// The VIctory builds on this Mac, newest first, as `(name, victory.exe)`: the
    /// runtime's builds that exist, then the runner stage's own.
    pub fn victory_builds(&self) -> Vec<(String, PathBuf)> {
        let msvc = self.runtime.join("cargo-target-msvc");
        let mut builds: Vec<_> = VICTORY_BUILDS
            .iter()
            .map(|build| ((*build).to_owned(), msvc.join(build).join("victory.exe")))
            .filter(|(_, path)| path.is_file())
            .collect();
        let staged = self.play_stage.join(RUNNER_VICTORY);
        if staged.is_file() {
            builds.push(("runner stage".to_owned(), staged));
        }
        builds
    }

    pub fn has_game(&self) -> bool {
        self.game_exe().is_file()
    }

    /// The title executable Warm translates and Play runs (`VICTORY_GAME_EXE_WIN`).
    pub fn game_exe(&self) -> PathBuf {
        self.game.join(GAME_EXE)
    }

    /// The bridge stage both Warm and Play load: Play reaches it through `play_repo()`.
    pub fn bridge_files(&self) -> [PathBuf; 3] {
        BRIDGE_FILES.map(|part| self.warm_bridge.join(part))
    }

    pub fn bridge_stamps(&self) -> BridgeFiles {
        self.bridge_files().map(|path| FileStamp::of(&path).ok())
    }

    /// run-worker.sh's worker directory for Play: `data` (saves) and the `cache` link.
    pub fn worker_dir(&self) -> PathBuf {
        self.runtime.join("workers").join(PLAY_WORKER)
    }

    /// The `VICTORY_REPO` Play hands run-worker.sh: it loads its bridge from
    /// `<repo>/native/victorymetal/build/wine-stage`, which links to the bridge stage.
    pub fn play_repo(&self) -> PathBuf {
        self.runtime.join("launcher/play-repo")
    }

    pub fn lock(&self) -> PathBuf {
        self.runtime.join(".gpu-worker.lock")
    }

    /// Taken by every Play before `prepare_play` and held until its runner exits.
    pub fn lock_play_stage(&self) -> Result<PlayStageLock, String> {
        PlayStageLock::acquire(&self.runtime.join("launcher/play-stage.lock"))
    }

    /// `work` (a save backup or restore) under the Play lock, so no Play of any launcher
    /// process (a second window, `--play`) runs the game over the saves meanwhile. Refused
    /// as `prepare_play` refuses while a GPU worker holds run-worker.sh's GPU lock: a Play's
    /// runner may have outlived the launcher process that held the Play lock for it.
    pub fn with_play_stage<T>(&self, work: impl FnOnce() -> io::Result<T>) -> Result<T, String> {
        let _held = self.lock_play_stage()?;
        self.refuse_gpu_lock_holder()
            .map_err(|error| error.to_string())?;
        work().map_err(|error| error.to_string())
    }

    /// Refused while a GPU worker holds run-worker.sh's GPU lock, a stale one removed
    /// (`claim_gpu_lock`).
    fn refuse_gpu_lock_holder(&self) -> io::Result<()> {
        claim_gpu_lock(&self.lock()).map_err(io::Error::other)
    }

    /// The profile's shader and Metal pipeline cache under the current bridge. Warm sets
    /// `VICTORY_CACHE_DIR` to it; Play reaches it through `workers/launcher/cache`.
    pub fn cache(&self) -> PathBuf {
        self.cache_named(&self.bridge_fingerprint())
    }

    /// `cache::bridge_fingerprint` of the bridge files and [`Self::bridge_daemon`].
    pub fn bridge_fingerprint(&self) -> String {
        crate::cache::bridge_fingerprint(&self.bridge_files(), &self.bridge_daemon())
    }

    /// The split daemon the bridge's proxy starts (`split_proxy.m`'s `sb_daemon_path`):
    /// the extra variable `VICTORY_METAL_SPLIT_DAEMON` that Warm and Play both launch
    /// with, as given (an empty one names no file), else [`BRIDGE_DAEMON`] next to
    /// `victorymetal.so`.
    pub fn bridge_daemon(&self) -> PathBuf {
        match self.usable_extra_env().into_iter().find(|(name, _)| name == SPLIT_DAEMON_VAR) {
            Some((_, path)) => PathBuf::from(path),
            None => self.bridge_files()[1].with_file_name(BRIDGE_DAEMON),
        }
    }

    /// Named by the profile, its switches and the bridge's `bridge_fingerprint`: the
    /// runtime reuses Metal libraries it finds in a cache, so a new bridge needs a fresh
    /// directory.
    pub fn cache_named(&self, bridge_fingerprint: &str) -> PathBuf {
        self.runtime.join("launcher/caches").join(format!(
            "{}-{}{}",
            self.profile().cache_key(),
            &bridge_fingerprint[..12],
            self.extra_cache_suffix()
        ))
    }

    /// The extra variables both Warm and Play launch with.
    pub fn usable_extra_env(&self) -> Vec<(String, String)> {
        usable_extra_env(&self.extra_env)
    }

    /// `-x` and FNV-1a 64 of the sorted `name=value\0` extra variables, or nothing without
    /// any: the cache of a profile without extras keeps its name.
    fn extra_cache_suffix(&self) -> String {
        let mut extra = self.usable_extra_env();
        if extra.is_empty() {
            return String::new();
        }
        extra.sort();
        let hash = crate::profile::fnv1a(extra.iter().flat_map(|(name, value)| {
            name.bytes()
                .chain(std::iter::once(b'='))
                .chain(value.bytes())
                .chain(std::iter::once(0))
        }));
        format!("-x{:012x}", hash & 0xffff_ffff_ffff)
    }

    /// Points run-worker.sh at this profile's cache and at the bridge Warm loads, before
    /// a Play, under the Play lock: `workers/launcher/cache` links to `cache()`
    /// (run-worker.sh keeps linked cache folders as they are, and seeds none of its
    /// bridge-made folders, `cache::keep_unseeded`), the Play repository's wine-stage links
    /// to the bridge and its scripts to `PLAY_SCRIPTS`, and saves from an older launcher's
    /// worker move into an empty `workers/launcher/data`. Touches nothing while a GPU
    /// worker holds run-worker.sh's GPU lock: a Play's runner may have outlived the
    /// launcher process that held the Play lock for it.
    pub fn prepare_play(&self, _held: &PlayStageLock) -> io::Result<()> {
        self.refuse_gpu_lock_holder()?;
        let cache = self.cache();
        crate::cache::keep_unseeded(&cache)?;
        adopt_legacy_saves(
            &self.runtime.join("workers"),
            &self.worker_dir().join("data"),
        )?;
        relink(&self.worker_dir().join("cache"), &cache)?;
        relink(&self.play_repo().join(RUNNER_BRIDGE), &self.warm_bridge)?;
        let checkout = self.runtime.parent().map(|home| home.join(REPO_CHECKOUT));
        for script in PLAY_SCRIPTS {
            // run-worker.sh runs them only with an execute bit, so one without never
            // shadows the checkout's
            let source = [Some(self.play_stage.clone()), checkout.clone()]
                .into_iter()
                .flatten()
                .map(|root| root.join(script))
                .find(|source| executable(source));
            if let Some(source) = source {
                relink(&self.play_repo().join(script), &source)?;
            }
        }
        Ok(())
    }

    pub fn check(&self, kind: Kind) -> Result<(), String> {
        let missing = |path: &Path, field: Field| {
            format!(
                "Missing {}. Choose a valid {} in Settings.",
                path.display(),
                field.label()
            )
        };
        if !self.victory.is_file() {
            return Err(missing(&self.victory, Field::Victory));
        }
        if !executable(&self.victory) {
            return Err(format!(
                "{} is not executable, so run-worker.sh refuses it. Run chmod +x on it or choose another {} in Settings.",
                self.victory.display(),
                Field::Victory.label()
            ));
        }
        for path in [self.wine.join("bin/wine"), self.wine.join("bin/wineserver")] {
            if !executable(&path) {
                return Err(missing(&path, Field::Wine));
            }
        }
        for part in self.bridge_files() {
            if !part.is_file() {
                return Err(missing(&part, Field::WarmBridge));
            }
        }
        if !self.has_game() {
            return Err(format!(
                "No {GAME_EXE} in {}. Choose the Game install in Settings.",
                self.game.display()
            ));
        }
        let profile = self.profile();
        if profile.needs_apple9() && !host::apple9() {
            return Err(format!(
                "{} builds Apple9 shaders, which need an M3 or later GPU on macOS 15 or later.",
                profile.name
            ));
        }
        let restore = |path: &Path| format!("Restore {} in the MetalVI runtime.", path.display());
        match kind {
            Kind::Play if !executable(&self.runtime.join("run-worker.sh")) => {
                Err(restore(&self.runtime.join("run-worker.sh")))
            }
            Kind::Warm if !executable(&self.runtime.join("bin/gpu-status")) => {
                Err(restore(&self.runtime.join("bin/gpu-status")))
            }
            Kind::Warm if !self.game.join("shaders.rpf").is_file() => {
                Err(format!("Restore shaders.rpf in {}.", self.game.display()))
            }
            Kind::Warm
                if self.warm_plan().contains(&WarmStage::CompileAir)
                    && (self.dmsl_compiler().is_none() || !executable(Path::new(PYTHON))) =>
            {
                Err(format!(
                    "Direct MSL warm-up needs {PYTHON} and {DMSL_COMPILER} in the app, the Play stage or ~/{REPO_CHECKOUT}."
                ))
            }
            _ => Ok(()),
        }?;
        ensure_outside_repo(&self.runtime)?;
        ensure_outside_repo(&self.cache().join("shaders"))?;
        ensure_outside_repo(&self.cache().join("metal"))?;
        match kind {
            Kind::Play => ensure_outside_repo(&self.worker_dir()),
            Kind::Warm => ensure_outside_repo(&self.warm_prefix),
        }
    }

    pub fn command(&self, kind: Kind) -> Command {
        self.command_in(kind, &caller_env())
    }

    /// [`Self::command`] launched from the caller environment `vars`.
    fn command_in(&self, kind: Kind, vars: &CallerEnv) -> Command {
        let profile = self.profile();
        match kind {
            Kind::Play => {
                let mut cmd = Command::new(self.runtime.join("run-worker.sh"));
                prepare_with(&mut cmd, vars);
                cmd.current_dir(&self.runtime)
                    .arg(PLAY_WORKER)
                    .arg("-1")
                    .env("WINE_ROOT", &self.wine)
                    .env("VICTORY_REPO", self.play_repo())
                    .env("VICTORY_BIN", &self.victory)
                    .env("VICTORY_GAME_EXE_WIN", wine_path(&self.game_exe()))
                    .env("VICTORY_WINDOW_SIZE", profile.window)
                    .envs(PLAY_SESSION.iter().copied())
                    .envs(profile.switches())
                    .envs(self.usable_extra_env())
                    .envs(self.play_env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
                    .envs(
                        PLAY_CALLER_SNAPSHOTS
                            .iter()
                            .filter_map(|&name| caller_var(vars, name).map(|value| (name, value))),
                    )
                    // last: the splash holds the game until shaders and pipelines are ready,
                    // whatever a Play choice says
                    .env(SPLASH_GATE, "1");
                cmd
            }
            Kind::Warm => {
                let mut cmd = self.warm_wine_in("wine", vars);
                cmd.arg(&self.victory)
                    .args(["warm", "--metal"])
                    .arg(wine_path(&self.game))
                    .env("VICTORY_CACHE_DIR", wine_path(&self.cache()))
                    .envs(warm_switches(profile))
                    .envs(self.usable_extra_env());
                cmd
            }
        }
    }

    /// The passes a Warm runs, in order: with Direct MSL on ([`direct_msl`]) emit the sources,
    /// compile them, then warm every pipeline from the libraries, so no archive is ever filled
    /// from a source library the next run would not load; otherwise the one warm pass.
    pub fn warm_plan(&self) -> Vec<WarmStage> {
        self.warm_plan_in(&caller_env())
    }

    /// The Direct MSL a Warm started now runs, and so a Play over its cache: what the Warm's
    /// own environment gives `victory-gpu` ([`DirectMsl::of`]), the caller's levers, the
    /// profile's switches and the extra variables as [`Self::command`] layers them. Whether a
    /// Warm takes the three Direct MSL stages and a ready cache must be AIR-warmed
    /// (`cache::direct_msl_air`).
    pub fn direct_msl(&self) -> DirectMsl {
        self.direct_msl_in(&caller_env())
    }

    fn direct_msl_in(&self, vars: &CallerEnv) -> DirectMsl {
        let warm = self.command_in(Kind::Warm, vars);
        DirectMsl::of(|name| {
            warm.get_envs()
                .find(|(key, _)| *key == name)
                .and_then(|(_, value)| value)
                .map(|value| value.to_string_lossy().into_owned())
        })
    }

    fn warm_plan_in(&self, vars: &CallerEnv) -> Vec<WarmStage> {
        if self.direct_msl_in(vars).any() {
            vec![WarmStage::EmitSources, WarmStage::CompileAir, WarmStage::WarmArchives]
        } else {
            vec![WarmStage::WarmArchives]
        }
    }

    /// [`DMSL_COMPILER`] from the app bundle (`<exe>/../Resources`, which `package.sh` fills),
    /// else from the Play stage, else from the checkout under the home folder.
    pub fn dmsl_compiler(&self) -> Option<PathBuf> {
        self.dmsl_compiler_beside(env::current_exe().ok().as_deref())
    }

    /// [`Self::dmsl_compiler`] for the launcher executable `exe`.
    fn dmsl_compiler_beside(&self, exe: Option<&Path>) -> Option<PathBuf> {
        let bundled = exe
            .and_then(Path::parent)
            .and_then(Path::parent)
            .map(|contents| contents.join("Resources").join(DMSL_COMPILER_FILE));
        let checkout = self.runtime.parent().map(|home| home.join(REPO_CHECKOUT));
        let sourced = [Some(self.play_stage.clone()), checkout]
            .into_iter()
            .flatten()
            .map(|root| root.join(DMSL_COMPILER));
        bundled.into_iter().chain(sourced).find(|script| script.is_file())
    }

    /// The command of Warm `stage` filling `cache` (a profile cache, `cache_named`).
    pub fn warm_stage_command(&self, stage: WarmStage, cache: &Path) -> Result<Command, String> {
        self.warm_stage_command_in(stage, cache, &caller_env())
    }

    fn warm_stage_command_in(
        &self,
        stage: WarmStage,
        cache: &Path,
        vars: &CallerEnv,
    ) -> Result<Command, String> {
        match stage {
            WarmStage::EmitSources | WarmStage::WarmArchives => {
                let mut cmd = self.command_in(Kind::Warm, vars);
                cmd.env("VICTORY_CACHE_DIR", wine_path(cache));
                if stage == WarmStage::EmitSources {
                    cmd.env(DIRECT_MSL_EMIT_ONLY, "1");
                } else {
                    // a caller's EMIT_ONLY lever would leave the archives unwarmed
                    cmd.env_remove(DIRECT_MSL_EMIT_ONLY);
                }
                Ok(cmd)
            }
            WarmStage::CompileAir => {
                let script = self.dmsl_compiler().ok_or_else(|| {
                    format!(
                        "Direct MSL warm-up needs {DMSL_COMPILER} in the app, the Play stage or ~/{REPO_CHECKOUT}."
                    )
                })?;
                let jobs = std::thread::available_parallelism().map_or(8, |n| n.get());
                let mut cmd = Command::new(PYTHON);
                prepare_with(&mut cmd, vars);
                cmd.current_dir(&self.runtime)
                    .env("PYTHONDONTWRITEBYTECODE", "1")
                    .arg("-B")
                    .arg(script)
                    .arg("--cache-dir")
                    .arg(cache.join("metal"))
                    .args(["--strict", "--jobs", &jobs.to_string()]);
                Ok(cmd)
            }
        }
    }

    /// Wine creates the launcher's warm prefix on first use; its parent must exist.
    pub fn prepare_warm_prefix(&self) -> io::Result<()> {
        match self.warm_prefix.parent() {
            Some(parent) => fs::create_dir_all(parent),
            None => Ok(()),
        }
    }

    pub fn warm_wine(&self, executable: &str) -> Command {
        self.warm_wine_in(executable, &caller_env())
    }

    fn warm_wine_in(&self, executable: &str, vars: &CallerEnv) -> Command {
        let mut cmd = Command::new(self.wine.join("bin").join(executable));
        prepare_with(&mut cmd, vars);
        cmd.current_dir(&self.runtime)
            .env("WINEPREFIX", &self.warm_prefix)
            .env("WINESERVER", self.wine.join("bin/wineserver"))
            .env("WINEARCH", "win64")
            .env("ROSETTA_ADVERTISE_AVX", "1")
            .env("WINEDEBUG", "-all")
            .env(
                "WINEDLLPATH",
                path_list([self.warm_bridge.clone(), self.wine.join("lib/wine")]),
            )
            .env(
                "DYLD_FALLBACK_LIBRARY_PATH",
                path_list([
                    self.warm_bridge.join("x86_64-unix"),
                    self.wine.join("lib"),
                    self.wine.join("lib/wine/x86_64-unix"),
                ]),
            );
        cmd
    }

    pub fn gpu_status(&self, check: Option<u64>) -> io::Result<std::process::Output> {
        let mut cmd = Command::new(self.runtime.join("bin/gpu-status"));
        prepare(&mut cmd);
        cmd.arg("--kv");
        if let Some(baseline) = check {
            cmd.args(["--check", "--max-recovery", &baseline.to_string()]);
        }
        cmd.output()
    }
}

/// Who holds run-worker.sh's GPU lock folder (`pid`, `worker` and, kept by a Warm whose
/// processes outlived it, `pgid` in it), judged for Play and Warm alike.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum GpuLockHolder {
    Free,
    /// Names the holder and the folder: anything but [`Self::Stale`].
    Busy(String),
    /// Only a folder with no `held` marker, no `pgid.tmp` and no `spawning` marker (each told
    /// by `symlink_metadata`, so a dangling link counts), whose `pid` is one number of a process
    /// that is gone (`kill(pid, 0)` answers ESRCH, nothing else), and each line of whose `pgid`,
    /// if there as anything, names a process group that is gone too (`kill(-pgid, 0)` answers
    /// ESRCH).
    Stale,
}

/// The process groups a GPU lock folder's `pgid` file names ([`GpuLockHolder`]), and its
/// `pgid.tmp` (a launcher that died while replacing `pgid`): each one a whole line of digits
/// above 1 that fits a `pid_t`. 0 and 1 are never a group of a worker's (`kill(-1, 0)` would ask
/// about every process this user may signal), so they name none. A record that cannot be read,
/// or with a line that is not a number, is an error: it may name a live group.
pub(crate) fn recorded_pgids(lock: &Path) -> Result<Vec<u32>, String> {
    let mut pgids = Vec::new();
    for name in ["pgid", "pgid.tmp"] {
        if !lock_entry(lock, name) {
            continue;
        }
        let text = fs::read_to_string(lock.join(name))
            .map_err(|error| format!("its `{name}` cannot be read: {error}"))?;
        for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
            let pgid = line
                .parse::<i64>()
                .map_err(|_| format!("its `{name}` names {line:?}, not a process group"))?;
            pgids.extend(u32::try_from(pgid).ok().filter(|&pgid| crate::jobs::valid_pgid(pgid)));
        }
    }
    pgids.sort_unstable();
    pgids.dedup();
    Ok(pgids)
}

/// [`recorded_pgids`], none for a record that cannot be read.
pub(crate) fn lock_pgids(lock: &Path) -> Vec<u32> {
    recorded_pgids(lock).unwrap_or_default()
}

/// A process ID or group the lock folder records: one whole number above 1 that fits a
/// `pid_t` ([`crate::jobs::valid_pgid`]), else nothing.
fn lock_id(text: &str) -> Option<u32> {
    text.trim().parse::<u32>().ok().filter(|&id| crate::jobs::valid_pgid(id))
}

/// Whether `name` is in the lock folder, as anything; one whose presence cannot be told is.
fn lock_entry(lock: &Path, name: &str) -> bool {
    !matches!(fs::symlink_metadata(lock.join(name)), Err(error) if error.kind() == io::ErrorKind::NotFound)
}

/// Stale only as [`GpuLockHolder::Stale`] says, Busy otherwise: a folder without a `pid` is
/// one its holder (run-worker.sh takes no [`GpuLockTurn`]) may still be writing, however old,
/// and one whose holder cannot be proven gone is kept until it is removed by hand.
pub(crate) fn gpu_lock_holder(lock: &Path) -> GpuLockHolder {
    gpu_lock_holder_with(lock, crate::jobs::kill_probe)
}

/// [`gpu_lock_holder`], each process (`pid`) and group (`-pgid`) asked about with `probe`
/// (`kill(target, 0)`; tests give one that answers what they choose). Gone only on ESRCH.
pub(crate) fn gpu_lock_holder_with(lock: &Path, probe: impl Fn(libc::pid_t) -> io::Result<()>) -> GpuLockHolder {
    let exists = |target: libc::pid_t| crate::jobs::answers_alive(probe(target));
    if !fs::symlink_metadata(lock).is_ok_and(|meta| meta.is_dir()) {
        return GpuLockHolder::Free;
    }
    let worker = fs::read_to_string(lock.join("worker"))
        .ok()
        .map(|worker| worker.trim().to_owned())
        .filter(|worker| !worker.is_empty())
        .map(|worker| format!("GPU worker {worker}"))
        .unwrap_or_else(|| "Another GPU worker".into());
    let busy = |why: String| {
        GpuLockHolder::Busy(format!(
            "{worker} ({why}; remove {} once no Wine or VIctory process of it is left)",
            lock.display()
        ))
    };
    // The owner is asked about before any marker is read: a live owner may still write
    // `spawning`, `held`, `pgid.tmp` or `pgid`, a gone one never can, so the markers read after
    // its ESRCH are final (W12-222i).
    let pid = match fs::read_to_string(lock.join("pid")) {
        Ok(text) => match lock_id(&text) {
            Some(pid) => Ok(pid),
            None if text.trim().is_empty() => Err("its `pid` is not written yet".to_owned()),
            None => Err(format!("its `pid` names {:?}, not a process", text.trim())),
        },
        Err(error) if error.kind() == io::ErrorKind::NotFound => Err("it has no `pid` yet".to_owned()),
        Err(error) => Err(format!("its `pid` cannot be read: {error}")),
    };
    if let Ok(pid) = pid
        && exists(pid as libc::pid_t)
    {
        return GpuLockHolder::Busy(format!("{worker} (pid {pid}, GPU lock at {})", lock.display()));
    }
    if lock_entry(lock, "held") {
        return busy("it was kept for processes it could not record".into());
    }
    if lock_entry(lock, "pgid.tmp") {
        return busy("its `pgid.tmp` was left mid-write".into());
    }
    if lock_entry(lock, "spawning") {
        return busy("it was left while a process group was started, before it was recorded".into());
    }
    let pid = match pid {
        Ok(pid) => pid,
        Err(why) => return busy(why),
    };
    // Read again now that its owner is gone: one that could not write `held` removes its `pid`
    // or overwrites it ([`crate::jobs`]' `mark_held`), maybe after it was read above. It must
    // still be the same regular file naming the same process (W12-222j).
    let pid_path = lock.join("pid");
    if !fs::symlink_metadata(&pid_path).is_ok_and(|meta| meta.is_file()) {
        return busy("its `pid` was removed or replaced while it was judged".into());
    }
    match fs::read_to_string(&pid_path) {
        Ok(text) if lock_id(&text) == Some(pid) => {}
        Ok(text) => return busy(format!("its `pid` changed to {:?} while it was judged", text.trim())),
        Err(error) => return busy(format!("its `pid` cannot be read again: {error}")),
    }
    // absent only when `symlink_metadata` finds nothing: a dangling link cannot be read
    let text = if lock_entry(lock, "pgid") {
        match fs::read_to_string(lock.join("pgid")) {
            Ok(text) => text,
            Err(error) => return busy(format!("its `pgid` cannot be read: {error}")),
        }
    } else {
        String::new()
    };
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let Some(pgid) = lock_id(line) else {
            return busy(format!("its `pgid` names {line:?}, not a process group"));
        };
        if exists(-(pgid as libc::pid_t)) {
            return GpuLockHolder::Busy(format!(
                "{worker} (pid {pid} exited, its process group {pgid} still running; GPU lock at {})",
                lock.display()
            ));
        }
    }
    GpuLockHolder::Stale
}

/// The launchers' turn at the GPU lock at `lock`: an exclusive `flock` on `<lock>.flock` beside
/// it, released when this drops (its file closed, also when the process dies). Every launcher
/// judges, reclaims and takes the lock only within its turn ([`claim_gpu_lock`],
/// [`take_gpu_lock`]), so no two judge the same stale lock, and none removes a lock another
/// took meanwhile.
pub(crate) struct GpuLockTurn {
    _file: fs::File,
}

impl GpuLockTurn {
    pub(crate) fn wait(lock: &Path) -> Result<Self, String> {
        let mut name = lock.file_name().unwrap_or_default().to_owned();
        name.push(".flock");
        let path = lock.with_file_name(name);
        let failed = |error: io::Error| format!("Could not take a turn at the GPU lock ({}): {error}", path.display());
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(failed)?;
        // SAFETY: `file` owns an open descriptor for the whole call.
        while unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                return Err(failed(error));
            }
        }
        Ok(Self { _file: file })
    }
}

/// Clears the way into the GPU for a Play or a Warm: refused while the GPU lock at `lock`
/// has a live holder ([`gpu_lock_holder`]), a stale one removed, within a [`GpuLockTurn`].
pub(crate) fn claim_gpu_lock(lock: &Path) -> Result<(), String> {
    let _turn = GpuLockTurn::wait(lock)?;
    reclaim_gpu_lock(lock)
}

/// Takes the GPU lock at `lock` for this process, as `worker`: [`claim_gpu_lock`], then the
/// folder made and its `pid` and `worker` written, all in one [`GpuLockTurn`], so another
/// launcher never sees it free nor half-written. Its identity (device, inode).
pub(crate) fn take_gpu_lock(lock: &Path, worker: &str) -> Result<(u64, u64), String> {
    use std::os::unix::fs::MetadataExt;
    let _turn = GpuLockTurn::wait(lock)?;
    reclaim_gpu_lock(lock)?;
    fs::create_dir(lock).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            format!("GPU lock is held at {}. Wait for the other worker to finish.", lock.display())
        } else {
            format!("Could not acquire GPU lock at {}: {error}", lock.display())
        }
    })?;
    let written = fs::write(lock.join("pid"), format!("{}\n", std::process::id()))
        .and_then(|()| fs::write(lock.join("worker"), format!("{worker}\n")))
        .and_then(|()| fs::symlink_metadata(lock));
    match written {
        Ok(meta) => Ok((meta.dev(), meta.ino())),
        Err(error) => {
            let _ = fs::remove_dir_all(lock);
            Err(format!("Could not record GPU lock owner: {error}"))
        }
    }
}

/// [`claim_gpu_lock`] within the caller's [`GpuLockTurn`]. The stale folder is renamed aside
/// and judged again there before it goes: put back if it is not the one judged stale
/// (run-worker.sh, which takes no turn, replaced it meanwhile) or if it reads busy there.
fn reclaim_gpu_lock(lock: &Path) -> Result<(), String> {
    reclaim_gpu_lock_with(lock, |_| {})
}

/// [`reclaim_gpu_lock`], `aside_hook` called with the folder renamed aside before it is judged
/// again (tests write there what a holder might meanwhile).
fn reclaim_gpu_lock_with(lock: &Path, aside_hook: impl FnOnce(&Path)) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let identity = |path: &Path| fs::symlink_metadata(path).ok().map(|meta| (meta.dev(), meta.ino()));
    let judged = identity(lock);
    match gpu_lock_holder(lock) {
        GpuLockHolder::Free => return Ok(()),
        GpuLockHolder::Busy(holder) => {
            return Err(format!(
                "{holder} holds the GPU lock at {}. Wait for it to finish.",
                lock.display()
            ));
        }
        GpuLockHolder::Stale => {}
    }
    let name = lock.file_name().unwrap_or_default().to_string_lossy();
    let aside = lock.with_file_name(format!(
        "{name}.stale-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    match fs::rename(lock, &aside) {
        Ok(()) => {}
        // run-worker.sh removed it meanwhile
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(format!(
                "Could not remove the stale GPU lock at {}: {error}",
                lock.display()
            ));
        }
    }
    // Put back where nothing took its place (a `rename` onto an empty folder would replace a
    // lock run-worker.sh just made).
    let put_back = |why: String| {
        let back = if fs::symlink_metadata(lock).is_err() {
            fs::rename(&aside, lock).is_ok()
        } else {
            false
        };
        if back {
            format!("{why} at {}. Try again.", lock.display())
        } else {
            format!("{why} at {}; it was left at {}. Try again.", lock.display(), aside.display())
        }
    };
    if identity(&aside) != judged {
        return Err(put_back("The GPU lock changed hands".into()));
    }
    aside_hook(&aside);
    if let GpuLockHolder::Busy(holder) = gpu_lock_holder(&aside) {
        return Err(put_back(format!("{holder} took the GPU lock while it was judged stale")));
    }
    let _ = writeln!(
        io::stderr(),
        "Removed the stale GPU lock at {}: its worker and process groups are gone.",
        lock.display()
    );
    fs::remove_dir_all(&aside).map_err(|error| {
        format!(
            "Could not remove the stale GPU lock at {}: {error}",
            aside.display()
        )
    })
}

/// run-worker.sh's `[ -x ]`: a regular file this process may execute under its effective
/// user and groups, so an owner without the owner's bit is refused whatever the others get.
fn executable(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path_c) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    fs::metadata(path).is_ok_and(|meta| meta.is_file())
        // SAFETY: `path_c` is a NUL-terminated path that outlives the call.
        && unsafe {
            libc::faccessat(libc::AT_FDCWD, path_c.as_ptr(), libc::X_OK, libc::AT_EACCESS)
        } == 0
}

/// One Play at a time from the first relink of `prepare_play` until its runner exits:
/// another launcher's Play would otherwise point `workers/launcher/cache` and the Play
/// bridge at its own profile before this one's run-worker.sh takes the GPU lock. An
/// `flock`, so the kernel drops it with its last holder. The launcher holds it from
/// before `prepare_play`; `runner` hands the same lock to the `/bin/sh` that waits on
/// run-worker.sh, so a runner that outlives a killed launcher keeps the Play locked
/// until it exits, and nothing else: the file names the launcher process for the
/// message a refused Play shows.
pub struct PlayStageLock {
    file: File,
}

/// The descriptor the runner's `/bin/sh` holds the Play lock on.
const RUNNER_LOCK_FD: libc::c_int = 9;

/// Waits on `@ARGV` (run-worker.sh and its arguments), which starts with fd 9 closed, so
/// neither run-worker.sh nor the Wine it leaves behind ever holds the Play lock. Uses
/// `/usr/bin/perl` with `POSIX::sigprocmask` + a 1-byte start-gate pipe:
/// - Does not alter CPU priority (unlike zsh's default `BG_NICE` which calls `nice(5)`).
/// - Blocks HUP/INT/TERM across `fork`, then unblocks in the parent before writing the
///   start byte: any Cancel arriving before or during `fork` closes the pipe without
///   writing, so the child exits before `exec` and never starts run-worker.sh.
/// - Never sends `kill` from the wrapper: once the start byte is written, Cancel's
///   process-group SIGTERM hits run-worker.sh directly exactly once, and the wrapper
///   simply waits in `waitpid` until run-worker.sh finishes cleanup and releases fd 9.
const RUNNER_WRAPPER_BIN: &str = "/usr/bin/perl";
const RUNNER_WRAPPER: &str = r#"use strict; use POSIX qw(:signal_h EINTR); my $cancel = shift @ARGV; my $sig = 0; $SIG{PIPE} = 'IGNORE'; $SIG{HUP} = sub { $sig ||= 1 }; $SIG{INT} = sub { $sig ||= 2 }; $SIG{TERM} = sub { $sig ||= 15 }; my $mask = POSIX::SigSet->new(SIGHUP, SIGINT, SIGTERM); sigprocmask(SIG_BLOCK, $mask) or exit 126; exit(128 + ($sig || 15)) if $sig || ($cancel ne '' && -e $cancel); pipe(my $r, my $w) or exit 126; my $p = fork(); defined $p or exit 126; if ($p == 0) { close $w; POSIX::close(9); $SIG{$_} = 'DEFAULT' for qw(HUP INT TERM PIPE); sigprocmask(SIG_UNBLOCK, $mask) or POSIX::_exit(126); my $buf = ''; my $n; do { $n = sysread($r, $buf, 1); } while (!defined($n) && $! == EINTR); close $r; POSIX::_exit(143) unless defined $n && $n == 1; exec { $ARGV[0] } @ARGV; POSIX::_exit(127); } close $r; sigprocmask(SIG_UNBLOCK, $mask) or exit 126; my $cancelled = 0; if ($sig || ($cancel ne '' && -e $cancel)) { $cancelled = $sig || 15; close $w; } else { my $n; do { $n = syswrite($w, 'g', 1); } while (!defined($n) && $! == EINTR); close $w; } while (1) { my $pid = waitpid($p, 0); if ($pid == $p) { exit($cancelled ? 128 + $cancelled : (($? & 127) ? (128 + ($? & 127)) : ($? >> 8))); } exit 126 if $pid < 0 && $! != EINTR; }"#;

impl PlayStageLock {
    fn acquire(path: &Path) -> Result<Self, String> {
        let failed = |error: io::Error| {
            format!(
                "Could not take the Play lock at {}: {error}",
                path.display()
            )
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(failed)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(failed)?;
        // SAFETY: `file` owns an open descriptor for the whole call.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EWOULDBLOCK) {
                return Err(failed(error));
            }
            let owner = fs::read_to_string(path).unwrap_or_default();
            let owner = owner.lines().next().unwrap_or_default().trim();
            let owner = if owner.is_empty() {
                String::new()
            } else {
                format!(" (launcher process {owner})")
            };
            return Err(format!(
                "Another Play is starting or running{owner}. Wait for it to finish."
            ));
        }
        // the owner, for the message above; the lock holds without it
        let _ = file
            .set_len(0)
            .and_then(|()| file.seek(SeekFrom::Start(0)))
            .and_then(|_| writeln!(file, "{}", std::process::id()));
        Ok(Self { file })
    }

    /// `runner` (run-worker.sh: program, arguments, environment and folder) under a
    /// `/usr/bin/perl` wrapper that holds this lock on fd 9 from before it starts until it
    /// exits (`RUNNER_WRAPPER`). Spawn it while this lock is held; the lock then lasts as
    /// long as either holder.
    pub fn runner(&self, runner: &Command, cancel_file: Option<&Path>) -> io::Result<Command> {
        // The lowest free descriptor from 9 up, close-on-exec in this process: 9 when
        // free, so the child's exec-error pipe, opened at spawn, never lands on it.
        // SAFETY: `self.file` owns an open descriptor for the whole call.
        let raw =
            unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, RUNNER_LOCK_FD) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fcntl` just opened `raw`, and nothing else owns it.
        let held = unsafe { OwnedFd::from_raw_fd(raw) };
        let mut cmd = Command::new(RUNNER_WRAPPER_BIN);
        cmd.arg("-e")
            .arg(RUNNER_WRAPPER)
            .arg("--")
            .arg(cancel_file.map_or_else(std::ffi::OsString::new, |p| p.as_os_str().to_os_string()))
            .arg(runner.get_program())
            .args(runner.get_args());
        for (key, value) in runner.get_envs() {
            match value {
                Some(value) => cmd.env(key, value),
                None => cmd.env_remove(key),
            };
        }
        if let Some(dir) = runner.get_current_dir() {
            cmd.current_dir(dir);
        }
        // SAFETY: `fcntl` and `dup2` are async-signal-safe, and the closure allocates
        // nothing; `held` stays open in the parent until the command is dropped.
        unsafe {
            cmd.pre_exec(move || {
                let fd = held.as_raw_fd();
                // both leave the shell's fd 9 open across exec
                let done = if fd == RUNNER_LOCK_FD {
                    libc::fcntl(fd, libc::F_SETFD, 0)
                } else {
                    libc::dup2(fd, RUNNER_LOCK_FD)
                };
                if done < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(())
                }
            });
        }
        Ok(cmd)
    }
}

/// Copies the legacy worker's `data` with the newest progress (`workers/launcher-*`, else
/// the scene worker; `last_saved`) into an absent or empty `data`, leaving the legacy
/// folder as it was: run-worker.sh would otherwise seed `golden-data` there and hide the
/// player's saves.
fn adopt_legacy_saves(workers: &Path, data: &Path) -> io::Result<()> {
    match fs::symlink_metadata(data) {
        Ok(meta) => {
            if !meta.is_dir() || fs::read_dir(data)?.next().is_some() {
                return Ok(());
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let newest = |dirs: Vec<PathBuf>| {
        dirs.into_iter()
            .filter_map(|dir| Some((last_saved(&dir)?, dir)))
            .max()
            .map(|(_, dir)| dir)
    };
    let launchers = fs::read_dir(workers)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .as_encoded_bytes()
                .starts_with(LEGACY_WORKER_PREFIX)
        })
        .map(|entry| entry.path().join("data"))
        .collect();
    let Some(legacy) =
        newest(launchers).or_else(|| newest(vec![workers.join(LEGACY_SCENE_WORKER).join("data")]))
    else {
        return Ok(());
    };
    let parent = data.parent().ok_or(io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(parent)?;
    let staged = tempfile::Builder::new()
        .prefix(".legacy-data.")
        .tempdir_in(parent)?;
    let copy = staged.path().join("data");
    copy_tree(&legacy, &copy)?;
    // replaces an empty `data`, and refuses one that filled meanwhile
    fs::rename(&copy, data)
}

/// When a worker's `data` last saved progress, for ranking: whether it holds game saves
/// (`<title>/saves`), then the newest of those saves, or without any the newest file
/// outside each title's scratch (`<title>/temp`, which telemetry rewrites every session).
/// A worker with saves outranks one without. Links not followed, at `<title>`,
/// `<title>/saves` or below: `copy_tree` copies a link as a link, so what one points at
/// never reaches the copy. `None` without a file.
fn last_saved(data: &Path) -> Option<(bool, SystemTime)> {
    let real_dir = |path: &Path| fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir());
    let titles: Vec<_> = fs::read_dir(data)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|title| real_dir(title))
        .collect();
    let saves = titles
        .iter()
        .map(|title| title.join(SAVES_DIR))
        .filter(|saves| real_dir(saves))
        .collect();
    if let Some(saved) = newest_file(saves, |_| true) {
        return Some((true, saved));
    }
    let scratch: Vec<_> = titles.iter().map(|title| title.join(SCRATCH_DIR)).collect();
    newest_file(vec![data.to_path_buf()], |dir| {
        !scratch.iter().any(|s| s == dir)
    })
    .map(|when| (false, when))
}

/// The newest mtime of a regular file under the `pending` folders and the folders in them
/// `enter` accepts, links not followed.
fn newest_file(mut pending: Vec<PathBuf>, enter: impl Fn(&Path) -> bool) -> Option<SystemTime> {
    let mut newest = None;
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let Ok(meta) = fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if meta.is_dir() {
                let path = entry.path();
                if enter(&path) {
                    pending.push(path);
                }
            } else if meta.is_file() {
                newest = newest.max(meta.modified().ok());
            }
        }
    }
    newest
}

/// Copies `from` into a new `to`: folders, regular files and links as links.
pub(crate) fn copy_tree(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), &target)?;
        } else if kind.is_symlink() {
            std::os::unix::fs::symlink(fs::read_link(entry.path())?, &target)?;
        }
    }
    Ok(())
}

/// Makes `link` a symbolic link to `target` with one rename, replacing an older link;
/// refuses to replace anything that is not a link.
fn relink(link: &Path, target: &Path) -> io::Result<()> {
    if fs::symlink_metadata(link).is_ok_and(|meta| !meta.file_type().is_symlink()) {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "{} is not a link the launcher made. Move it aside and try again.",
                link.display()
            ),
        ));
    }
    let (Some(parent), Some(name)) = (link.parent(), link.file_name()) else {
        return Err(io::Error::other(format!(
            "{} has no parent",
            link.display()
        )));
    };
    fs::create_dir_all(parent)?;
    let mut staged_name = std::ffi::OsString::from(".");
    staged_name.push(name);
    staged_name.push(format!(".{}", std::process::id()));
    let staged = parent.join(staged_name);
    match fs::remove_file(&staged) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    std::os::unix::fs::symlink(std::path::absolute(target)?, &staged)?;
    fs::rename(&staged, link)
}

/// The environment the launcher was started with, as (name, value) pairs.
type CallerEnv = [(OsString, OsString)];

fn caller_env() -> Vec<(OsString, OsString)> {
    env::vars_os().collect()
}

/// `name`'s value in `vars`.
fn caller_var(vars: &CallerEnv, name: &str) -> Option<OsString> {
    vars.iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.clone())
}

fn prepare(cmd: &mut Command) {
    prepare_with(cmd, &caller_env());
}

/// [`prepare`] with the caller's environment given as `vars`.
fn prepare_with(cmd: &mut Command, vars: &CallerEnv) {
    let caller = |name: &str| caller_var(vars, name);
    // the caller's own converter options and levers outlive the VICTORY_* sweep below
    let msc = msc_host_options(host::apple9, caller);
    let kept = caller_levers(caller);
    for (key, _) in vars {
        if key.as_encoded_bytes().starts_with(b"VICTORY_") {
            cmd.env_remove(key);
        }
    }
    for key in [
        "WINEPREFIX",
        "WINESERVER",
        "WINELOADER",
        "WINEDLLOVERRIDES",
        "WINEDLLPATH",
    ] {
        cmd.env_remove(key);
    }
    cmd.env(
        "PATH",
        "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    )
    .env("NO_COLOR", "1")
    .envs(msc)
    .envs(kept);
}

/// Opt-in levers a caller may set for Play and Warm alike; both sides must agree
/// because each may change the pipeline cache keys. The `VICTORY_*` sweep in
/// [`prepare_with`] keeps exactly these; unset, the launched run keeps its default.
/// A profile switch of the same name is applied after them and wins
/// (`VICTORY_METAL_LOSSLESS_TEX`: every profile pins `2`), because the profile's
/// switches name the cache directory. A build that does not read a lever ignores it.
const CALLER_LEVERS: &[&str] = &[
    // Wave 11
    "VICTORY_METAL_PARTICLE_BATCH_CONCURRENT",
    "VICTORY_METAL_CLEAR_FOLD_BARRIERS",
    "VICTORY_METAL_DEPTH_SYNC_OPT",
    "VICTORY_METAL_SAME_ATTACH_MERGE",
    "VICTORY_METAL_ENCODE_THREAD",
    "VICTORY_SHADER_LOCAL_REMAT",
    "VICTORY_SHADER_CHAINS_FREQ",
    "VICTORY_SHADER_LEGACY_MUL_OPT",
    "VICTORY_SHADER_CONST_WINDOW_BOUNDED",
    "VICTORY_SHADER_PURE_SLOT_STRIDES",
    "VICTORY_WAVE64_PAIRED_NO_LOOP_SPILL",
    "VICTORY_SHADER_DIRECT_MSL",
    "VICTORY_SHADER_DIRECT_MSL_FAST_MATH",
    "VICTORY_SHADER_DIRECT_MSL_PS",
    "VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY",
    "VICTORY_METAL_LOSSLESS_TEX",
    "VICTORY_METAL_MESH_PSO_HINTS",
    "VICTORY_METAL_OMIT_UNUSED_DS",
    "VICTORY_REMAP_BATCH",
    "VICTORY_METAL_PARTICLE_CONCURRENT",
    "VICTORY_MSC_COMPAT_FLAGS",
    "VICTORY_METAL_PROFILE_SUB_SAMPLE",
    // Wave 12
    "VICTORY_SHADER_NATIVE_FCMP",
    "VICTORY_SHADER_EXEC_SSA_V3",
    "VICTORY_SHADER_NAN_LATTICE",
    "VICTORY_SHADER_DIRECT_MSL_PS_WAVE64",
    "VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN",
    "VICTORY_SHADER_DIRECT_MSL_U32_ADDR",
    "VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP",
    "VICTORY_SHADER_APPLE9_ATOMIC64_NO_ROV",
    "VICTORY_SHADER_F16_NEAREST_NATIVE",
    "VICTORY_SHADER_RT_DYNAMIC_FLAGS",
    "VICTORY_SHADER_RT_M2_PROVE_V2",
    "VICTORY_SHADER_RT_M2_FORCE",
    "VICTORY_SHADER_RT_FIRST_HIT",
    "VICTORY_METAL_REFRESH_FAST",
    "VICTORY_METAL_BRIDGE_DIET",
    "VICTORY_METAL_BRIDGE_DIET_POOL",
    "VICTORY_METAL_BRIDGE_DIET_EVENTS",
    "VICTORY_METAL_BRIDGE_DIET_FENCES",
    "VICTORY_METAL_BRIDGE_DIET_ALLOC_SIZE",
    "VICTORY_METAL_PROVISIONAL_GEN_SKIP",
    "VICTORY_METAL_COMPUTE_WRITE_FOLD",
    "VICTORY_METAL_CCS_PRECISE_HAZARDS",
    "VICTORY_METAL_PENDING_EXACT_SKIP",
    "VICTORY_METAL_SPARE_HEAP_TRIM",
    "VICTORY_METAL_SPARE_HEAP_TRIM_FRAMES",
    "VICTORY_METAL_MESH_COMPACT_ALWAYS",
    "VICTORY_METAL_DEFERRED_PLAN_FLAT",
    "VICTORY_METAL_PURE_SLOT_FAST_GEN",
    "VICTORY_METAL_DEPTH_DIR_FLAGS",
    "VICTORY_METAL_RADIX_VA_CACHE",
    "VICTORY_METAL_DIRTY_HEAP_BOUNDARY",
    "VICTORY_METAL_OP_PLAN_FAST",
    "VICTORY_METAL_RECORD_FAST",
    "VICTORY_METAL_CBV_WRITE_THROUGH",
    "VICTORY_METAL_OFFSET_REBIND",
    "VICTORY_METAL_RT_FAST_TRACE",
    // Wave 12.2
    "VICTORY_METAL_STAMP_CARRY",
    "VICTORY_METAL_REFRESH_YIELD",
    "VICTORY_METAL_PROVISIONAL_INDEX",
    "VICTORY_METAL_DONTCARE_SKIP_DRAW",
    "VICTORY_METAL_ASYNC_COMPUTE_QUEUE",
    "VICTORY_METAL_WRAP_UNTRACKED",
    "VICTORY_METAL_CCS_EXTENDED",
    "VICTORY_METAL_VIEW_CACHE_V2",
    "VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES",
    // Wave 12.3
    "VICTORY_METAL_TEX_OFFLOCK_ALLOC",
    "VICTORY_METAL_PARALLEL_SUBMIT",
    "VICTORY_SHADER_SPILL_DIET_V2",
    "VICTORY_METAL_HOIST_WRITES_ONLY",
    "VICTORY_METAL_TEX_SHAPE_REUSE",
    "VICTORY_METAL_FAST_COMPUTE_PLAN",
    "VICTORY_METAL_4E7B_SPLIT_READS",
    "VICTORY_METAL_DEPTH_SYNC_ELIDE",
    "VICTORY_METAL_FAST_SHADER_HIT",
    "VICTORY_METAL_TEX_STAGE_SKIP_DEAD_HASH",
    "VICTORY_METAL_SKIP_EMPTY_INDIRECT",
    "VICTORY_METAL_TBDR_LOAD_ELIDE",
    "VICTORY_METAL_ASYNC_COMPUTE_AGGRESSIVE",
    "VICTORY_METAL_RESOLVE_VIEW_CACHE",
    "VICTORY_RT_EXTRA_VERTEX_FORMATS",
    "VICTORY_METAL_TARGETED_DEFER",
    "VICTORY_METAL_GPU_DETILE_MIN_KIB",
    "VICTORY_METAL_TEX_INDEX_LEAN",
    "VICTORY_METAL_RT_RESOLVE_BATCH",
    "VICTORY_METAL_TBDR_HOIST_OTHER",
    "VICTORY_RT_TYPELESS_INDEX",
    "VICTORY_METAL_CCS_HOP_HEADS",
    // Wave 12.4a
    "VICTORY_METAL_HOLE_EPOCH",
    "VICTORY_METAL_PLAN_SCRATCH_FAST",
    "VICTORY_METAL_PLAN_CENSUS",
    "VICTORY_METAL_DEFERRED_ORDINARY_FAST",
    "VICTORY_METAL_COARSER_SLICE_VIEW",
    // Wave 12.4b
    "VICTORY_METAL_JOIN_RESOLVE_FAST",
    "VICTORY_METAL_CS_TOP15_CONCURRENT",
    "VICTORY_METAL_TBDR_STORE_ELIDE",
    "VICTORY_METAL_ENCODE_REST_FAST",
    "VICTORY_METAL_NARROW_CS_BARRIER",
    // Wave 12.5
    "VICTORY_METAL_ENCODE_LOOP_FAST",
    // W12-148
    "VICTORY_METAL_MERGE_PLAN_FAST",
    // W12-149
    "VICTORY_METAL_DEFERRED_ORDINARY_V2",
    // W12-153
    "VICTORY_METAL_CCS_UNKNOWN_SHADERS",
    // W12-157
    "VICTORY_METAL_XLATE_ROLLING_SITES",
    // W12-152
    "VICTORY_SHADER_RT_OPT",
    // W12-165
    "VICTORY_METAL_CCS_CONST_WINDOW",
    // heap-index census П2 (0|1): `[vm-ccs-members]` log lines only
    "VICTORY_METAL_CCS_MEMBERS",
    // heap-index census П3 (0|1): `[vm-state-contract]` log lines only
    "VICTORY_METAL_STATE_CONTRACT",
    // E12 Part A (0|1): `[vm-barrier-access]` log lines only
    "VICTORY_METAL_BARRIER_ACCESS_CENSUS",
    // E12 Part B (0|shadow|1): hoist indirect dispatch translations protected by enhanced barriers
    "VICTORY_METAL_INDIRECT_ACCESS_HOIST",
    // E13 (0|1): pass dependency census (`[vm-deps-pass]`, `[vm-deps]`, `[vm-att-*-census]`, `[vm-unexact-census]`)
    "VICTORY_METAL_DEPS_CENSUS",
    // W12-162
    "VICTORY_METAL_BRIDGE_ENCODE_FAST",
    // W12-159
    "VICTORY_METAL_EVICTED_FAST",
    "VICTORY_METAL_AHEAD_DEMAND_YIELD",
    // W12-160b
    "VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD",
    // W12-155
    "VICTORY_SHADER_WAVE32_PROVEN",
    // W12-183
    "VICTORY_SHADER_WAVE32_PROVEN_V2",
    // W12-220: `1` or `all` (trimmed) on, every other value off; hashed only when on
    "VICTORY_SHADER_WAVE32_LDS_V2",
    // W12-219
    "VICTORY_SHADER_WAVE32_PROVEN_V3",
    // W12-161
    "VICTORY_SHADER_DIRECT_MSL_PS_U32_ADDR",
    // W12-212: read as `1` or `on` (trimmed), every other value off
    // (`crates/victory-gpu/src/backend/metal_direct_msl_ps_forms.rs` `on_for`): `OFF_UNLESS_ON_LEVERS`
    "VICTORY_SHADER_DIRECT_MSL_PS_WF",
    "VICTORY_SHADER_DIRECT_MSL_PS_COMPACT",
    // W12-167
    "VICTORY_METAL_HS_PENDING_FAST",
    // W12-171
    "VICTORY_METAL_DEPTH_BLIT_DIET",
    // W12-172
    "VICTORY_METAL_PURE_WRITE_FAST",
    // W12-174
    "VICTORY_METAL_CLOCK_DIET",
    // W12-192
    "VICTORY_METAL_RT_TARGETED_SETTLE",
    // W12-176
    "VICTORY_METAL_HAZARD_WAVE_FAST",
    // W12-182
    "VICTORY_METAL_TBDR_PASS_DIET",
    // W12-180
    "VICTORY_METAL_CCS_HEAP_RESOLVE",
    // W12-193
    "VICTORY_METAL_CCS_HEAP_RESOLVE_V2",
    // W12-204
    "VICTORY_METAL_CB_COALESCE_V2",
    // W12-263
    "VICTORY_METAL_CB_COALESCE_V3",
    // W12-198
    "VICTORY_METAL_INDIRECT_BATCH_V2",
    // W12-188
    "VICTORY_METAL_HS_PENDING_V2",
    // W12-189
    "VICTORY_METAL_HEAPS_LOCK_DIET",
    // W12-236
    "VICTORY_METAL_LOCKFREE_FACTS",
    // W12-238
    "VICTORY_METAL_LOCKFREE_HEAP_WT",
    // W12-200: MSC compute descriptors carry their threadgroup size
    "VICTORY_METAL_PSO_TG_CAP",
    // W12-206
    "VICTORY_METAL_RT_ORDERED_SETTLE",
    // W12-194
    "VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS",
    // W12-209
    "VICTORY_LOADER_INSERTQ_JUMP",
    // W12-211: MSC mesh descriptors carry their threadgroup sizes
    "VICTORY_METAL_MESH_TG_CAP",
    // W12-210
    "VICTORY_METAL_DIRECT_INDIRECT_COMPUTE",
    // W12-229
    "VICTORY_METAL_ASYNC_CB_KEEP",
    // E2: an open compute-lane buffer commits before a boundary slot-write upload
    "VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE",
    // W12-199
    "VICTORY_SHADER_MESH_ALIKE",
    // W12-195
    "VICTORY_SHADER_RT_DIET",
    // W12-170
    "VICTORY_SHADER_POISON_EXACT",
    // the six-instruction `v_cvt_u32_f32` (`emit/lower/cvt_lean.rs`; `OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_CVT_LEAN",
    // 0a5ecfee: lane bounds for EXEC-SSA's poison analysis (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_POISON_BOUNDS",
    // W12-201
    "VICTORY_SHADER_DIRECT_MSL_CS",
    "VICTORY_SHADER_DIRECT_MSL_CS_HASHES",
    // W12-227
    "VICTORY_SHADER_DIRECT_MSL_LEAN",
    // W12-243
    "VICTORY_METAL_DEFERRED_ORDINARY_V3",
    // W12-244
    "VICTORY_METAL_COMPUTE_ENCODE_V2",
    // W12-258
    "VICTORY_METAL_COMPUTE_ENCODE_V3",
    // W12-279
    "VICTORY_METAL_HAZARD_WAVE_V3",
    // W12-242
    "VICTORY_SHADER_DMSL_FAST_BOUNDS",
    // W12-241: a mode lever (`MODE_LEVERS`)
    "VICTORY_SHADER_REMAT_V2",
    // W12-247: 1-frame metal-submit binary trace capturer (runtime-only)
    "VICTORY_METAL_SUBMIT_TRACE_FRAME",
    "VICTORY_METAL_SUBMIT_TRACE_OUT",
    // W12-259 (P4-A): persistent FAST_WINDOWS/FAST_RADIX, TypedMirror, fast direct/typed writer, off-lock pre-resolution
    "VICTORY_METAL_ORDINARY_FAST_V4",
    // W12-276: 1B slot_meta, 0-LOCK submit_rev stamps, lazy PROBED SlotFactsTable
    "VICTORY_METAL_ORDINARY_FLAT_V5",
    // W12-260
    "VICTORY_METAL_PENDING_OFFLOCK_V2",
    // W12-254: runtime-only CBV write-slot resolution for dynamic image_store PS
    "VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE",
    // W12-270: Fork-Join parallel compute pre-encode on M3 Max P-cores (runtime-only)
    "VICTORY_METAL_E5_PARALLEL_COMPUTE",
    // W12-311: Coalesced lock-free V2 compute pre-encode & parallel draw pre-encode (runtime-only)
    "VICTORY_METAL_E5_COMPUTE_V2",
    "VICTORY_METAL_E5_PARALLEL_DRAW",
    // W12-280: runtime-only epoch deferred plan, PSO L1 cache, and depth batch fast paths
    "VICTORY_METAL_PLAN_PSO_DEPTH_FAST",
    // W12-286: parallel CB encoding worker pool in victorymetal-daemon (runtime-only)
    "VICTORY_METAL_DAEMON_PARALLEL_CB",
    // W12-250
    "VICTORY_SHADER_DMSL_BOUNDS_V2",
    // W12-316
    "VICTORY_SHADER_DMSL_BOUNDS_V3",
    // W12-255: a mode lever (`MODE_LEVERS`, under direct MSL stages)
    "VICTORY_SHADER_DMSL_TEX_READ_OPT",
    // W12-264: a mode lever (`MODE_LEVERS`)
    "VICTORY_SHADER_WAVE64_BARRIER_DIET",
    // W12-265: REMAT v3 (`1`/`on` + ablation submodes `remat`/`fold`)
    "VICTORY_SHADER_REMAT_V3",
    // W12-266: typed-buffer class-dispatch grouping & bounds CSE (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_TYPED_BUF_CSE",
    // W12-318: lossless typed-buffer v2 loop/LCA CSE (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_TYPED_BUF_V2",
    // 0a4e-9523: proven float min/max zero fixups left out (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_ZERO_SIGN",
    // Register-index waterfalls as each lane's own index (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_OWN_INDEX_WATERFALL",
    // W12-284: a mode lever (`MODE_LEVERS`)
    "VICTORY_SHADER_AGX_SPILL_UNIFORM",
    // W12-283: a mode lever (`MODE_LEVERS`)
    "VICTORY_SHADER_AGX_EXCHANGE_SLIM",
    // W12-291: RT submit sweep amortization & TLAS kid dedup (runtime-only)
    "VICTORY_METAL_RT_SUBMIT_FAST",
    // W12-293: a mode lever (`MODE_LEVERS`)
    "VICTORY_SHADER_AGX_FP16_SAT_OPT",
    // W12-294: a mode lever (`MODE_LEVERS`)
    "VICTORY_SHADER_AGX_VEC_BALLOT_OPT",
    // W12-298: seqlock + 64-entry (32-set x 2-way) TLS title_memory::resolve (1/on/resolve) and optional lazy SlotRanges (all/lazy/shadow) (runtime-only)
    "VICTORY_METAL_SLOTRANGES_RESOLVE_FAST",
    // W12-299: parallel subresource+row-band CPU detile worker pool (runtime-only)
    "VICTORY_METAL_PARALLEL_DETILE",
    "VICTORY_METAL_PARALLEL_DETILE_THREADS",
    // W12-307: Predictive PSO preloading MVP (manifest, post-splash throttle, bind-time lookahead; runtime-only)
    "VICTORY_METAL_PSO_MANIFEST",
    "VICTORY_METAL_PSO_THROTTLE",
    "VICTORY_METAL_PSO_LOOKAHEAD",
    // W12-310: multi-threaded parallel deferred_ordinary + hs_pending in metal-submit (runtime-only)
    "VICTORY_METAL_PARALLEL_SYNC_HEAP",
    // W12-312: inter-CB bubble elimination & wait elision (runtime-only)
    "VICTORY_METAL_CB_BUBBLE_CUT",
    // W12-313: exact draw-slot TBDR render-pass merging (runtime-only)
    "VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS",
    // W12-314: opt-in Top-30 shader capture for native macOS replay & bit-verify (runtime-only)
    "VICTORY_METAL_SHADER_CAPTURE_HASHES",
    "VICTORY_METAL_SHADER_CAPTURE_FRAME",
    "VICTORY_METAL_SHADER_CAPTURE_DIR",
    "VICTORY_METAL_SHADER_CAPTURE_MAX_MB",
    // W12-315: Front 1 lossless Wave64 emulator optimizations (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_WAVE64_OPT_V2",
    // W12-317: lossless pixel shader optimizations (`OFF_UNLESS_ON_LEVERS`)
    "VICTORY_SHADER_PS_OPT_V1",
    // #5896 V1: fail fast on an RT mode not taken as given (victory_gpu::rt)
    "VICTORY_RT_STRICT",
    // Wave 12.13 seam: switches registered in victory_flags that the sweep dropped
    // #5920 L2: RT scratch slot count (runtime, no shader or pipeline)
    "VICTORY_RT_SCRATCH_SLOTS",
    // #5904 diag: null-submit ceiling rungs and the TBDR plane census
    "VICTORY_METAL_NULL_SUBMIT",
    "VICTORY_METAL_NULL_SUBMIT_FROM_3D",
    "VICTORY_METAL_TBDR_PLANE_CENSUS",
    // #5918 L1: stale slot bits skip clean deferred refreshes (no shader or pipeline)
    "VICTORY_METAL_STALE_SLOTS",
    // #5924 L4-2: render fence waits skip pre-fragment stages (0|shadow|1, runtime-only)
    "VICTORY_METAL_STAGE_FENCE_FRAGMENT",
    // #5966 L6a: which title page mappings wait for the submit thread (`range`)
    "VICTORY_METAL_HELD_SYNC",
    // Frame pacing of our clock and the title's own rate (victory_gpu::frame,
    // victory_loader::frame_rate): `0` lifts the title's 30 fps limiter for
    // null-submit and 8 ms runs; never a shader, pipeline or cache key
    "VICTORY_FRAME_INTERVAL_MS",
    "VICTORY_FRAME_INTERVAL_US",
    // #5981 L9 C2a: fewer texture heap fit probes (1/shadow; runtime-only)
    "VICTORY_METAL_HEAP_FIT_PRUNE",
    // L8-1: INDIRECT_BATCH_V2 takes the write lists CCS_CONST_WINDOW/HEAP_RESOLVE_V2 rescue (0|shadow|1)
    "VICTORY_METAL_INDIRECT_BATCH_RESCUED",
    // #5981 L9 C2-2: sel 167 AS passes through the split ring (0|shadow|1, read by the bridge too)
    "VICTORY_METAL_ASYNC_AS_ENCODE",
    // L1c: view-same predictor in the deferred ordinary refresh (1/shadow; runtime-only)
    "VICTORY_METAL_ORDINARY_VIEW_SAME",
    // #5969 L7-A: draw passes drop color attachments no draw writes (0|shadow|1); `1` draws with
    // trimmed pipeline twins, so it is in the warm stamp (never RUNTIME_ONLY)
    "VICTORY_METAL_TBDR_TRIM_COLOR",
    // R1: the RT-resolve hazard scope by encoder content, not head hash (chain|shadow)
    "VICTORY_METAL_RT_RESOLVE_SCOPE",
    // ray-resolve write sets collected once per distinct key in a batch plan (1/shadow; runtime-only)
    "VICTORY_METAL_RT_WRITES_MEMO",
    // G4: ambient gather groups of [32, 2, 1] (`a`) and its threadgroup-tiled kernel (`1`); runtime-only
    "VICTORY_METAL_AMBIENT_GATHER_V2",
    // M1b: reuse cache and REMAP_KEEP let go under host memory pressure (0|1; runtime-only)
    "VICTORY_METAL_HOST_PRESSURE_RELIEF",
    // G2: a hazard-ordered compute encoder's indirect translations by hazard wave (0|shadow|1|mismatch; runtime-only)
    "VICTORY_METAL_HAZARD_XLATE_BATCH",
    // RAM-1: the process's memory by owner, one [vm-mem-census] line every 5 s (0|1; runtime-only)
    "VICTORY_MEM_CENSUS",
    // the compute hazard probes' slot access by a sorted index (0|shadow|1; runtime-only)
    "VICTORY_METAL_CCS_SLOT_ACCESS_FAST",
    // the whole-heap depth parts patched from a journal of changed slots (0|shadow|1; runtime-only)
    "VICTORY_METAL_PART_CACHE_DELTA",
    // the QoS class of our backend threads and of the title's threads (user-interactive by
    // default; user-initiated|utility; `0`/`off`/`default` set none; runtime-only)
    "VICTORY_METAL_THREAD_QOS",
    "VICTORY_TITLE_THREAD_QOS",
    // a Wine thread's QoS EPERM falls back to the class's Mach tiers (on by default; `0`/`off`
    // turn it off; runtime-only)
    "VICTORY_METAL_THREAD_QOS_FALLBACK",
    // title threads and metal-refresh-ahead at THREAD_PRIORITY_HIGHEST (0|census|1|2; runtime-only)
    "VICTORY_THREAD_PRECEDENCE",
    // a ray-tracing structure view's address for lifted ray queries (0|census|1; runtime-only)
    "VICTORY_RT_AS_VIEW_ADDR",
    // guest buffer copies between two dispatches stay in the compute encoder (on by default,
    // `0` keeps the blit; runtime-only)
    "VICTORY_METAL_COPY_BUFFER_IN_CS",
    // a GPU probe of the top levels after a lifted dispatch, log lines (0|1; runtime-only)
    "VICTORY_RT_GPU_PROBE",
    // every native ray-tracing structure resident in a lifted dispatch's encoder (0|1; runtime-only)
    "VICTORY_RT_USE_HEAPS",
    // poisoned used vertices of title Float3 geometry built empty for native RT (0|1; runtime-only)
    "VICTORY_RT_GUARD_BAD_VF6",
    // a GPU pass before native RT builds counts (count) or collapses (1) bad Float3 triangles into
    // a staging copy (0|count|1; runtime-only)
    "VICTORY_RT_GPU_SANITIZE_VF6",
    // bottom-level updates built afresh instead of refit for native RT (0|1|vf6; runtime-only)
    "VICTORY_RT_REFIT_AS_REBUILD",
    // the console builder's geometry encodings decoded on the CPU for native RT (0|1; runtime-only)
    "VICTORY_RT_XBOX_DECODE",
    // direct-list compute passes on a second Metal queue, a ceiling probe (off|all|heads; runtime-only)
    "VICTORY_METAL_FGRAPH_PROBE",
    // when a direct buffer waits for the probe's side buffer (free|cb; runtime-only)
    "VICTORY_METAL_FGRAPH_PROBE_JOIN",
    // which compute passes stay on the direct CB in the frame graph probe (off|default|min; runtime-only)
    "VICTORY_METAL_FGRAPH_PROBE_KEEP",
    // extra indirect-arg synchronization for the frame graph probe (off|args; runtime-only)
    "VICTORY_METAL_FGRAPH_PROBE_SYNC",
    // E1: indirect mesh records (x, 0, 0) run as (x, 1, 1) (0|1; runtime-only)
    "VICTORY_METAL_MESH_ZERO_AXIS",
    // E5-a (0|shadow|narrow|1): which pending slot writes publish a freshness stamp (runtime-only)
    "VICTORY_METAL_PENDING_STAMPS",
    // E7: how metal-refresh-ahead waits for metal-submit (yield|park|count; runtime-only)
    "VICTORY_METAL_AHEAD_WAIT",
    // E6: pure-pass miss reasons by record type and key-indexed pool buffer resolve at
    // `create_cbv` / `create_placed_*` (0|count|shadow|1; runtime-only)
    "VICTORY_METAL_POOL_WRITE_RESOLVE",
    // E3: the programs MSC converts with its bounds check on top of VICTORY_MSC_COMPAT_FLAGS
    // (1 = the built-in list|all|a file|16-hex hashes); their MSC and PSO keys change, so it is
    // in the warm stamp (never RUNTIME_ONLY; `all` is no on value, so not OFF_UNLESS_ON)
    "VICTORY_MSC_BOUNDS_SHADERS",
    // E8 Stage 3: simultaneous gamepad + keyboard/mouse routing and dynamic mouse capture (0|1; runtime-only)
    "VICTORY_INPUT_DUAL",
    // E8: active input device family tracking and prompt selection (auto|xbox|playstation|keyboard; runtime-only)
    "VICTORY_INPUT_PROMPTS",
    // E8 Stage 5b: Plane 1 UI button-prompt glyph census and external fingerprint map (runtime-only)
    "VICTORY_INPUT_PROMPTS_CENSUS",
    "VICTORY_INPUT_PROMPTS_MAP",
    // E8 Stage 4: record timestamped InputSample stream to a file outside the repo (runtime-only)
    "VICTORY_INPUT_RECORD",
    // E8 Stage 4: replay timestamped InputSample stream from a file outside the repo (runtime-only)
    "VICTORY_INPUT_REPLAY",
    // E8 Stage 5a: Plane 1 UI draw diagnostic dumper (dir outside repo + 1-based present number; runtime-only)
    "VICTORY_METAL_UI_DRAW_DUMP",
    "VICTORY_METAL_UI_DRAW_DUMP_FRAME",
    // E11: pure_pass fixed-part lap diagnostics (runtime-only)
    "VICTORY_METAL_PURE_FIXED_LAPS",
];

/// The [`CALLER_LEVERS`] that only change how a run measures or schedules itself, never a
/// shader, pipeline or cache key: forwarded like the rest, but left out of
/// [`cache_overrides`], so setting one (to any value) keeps a warm cache ready.
const RUNTIME_ONLY_LEVERS: &[&str] = &[
    // W12-174: telemetry clock reads only
    "VICTORY_METAL_CLOCK_DIET",
    // W12-192
    "VICTORY_METAL_RT_TARGETED_SETTLE",
    // W12-176
    "VICTORY_METAL_HAZARD_WAVE_FAST",
    // W12-182
    "VICTORY_METAL_TBDR_PASS_DIET",
    // W12-180
    "VICTORY_METAL_CCS_HEAP_RESOLVE",
    // W12-193: compute barrier planning and the recorded binding slots only
    "VICTORY_METAL_CCS_HEAP_RESOLVE_V2",
    // W12-204: command buffer commits only
    "VICTORY_METAL_CB_COALESCE_V2",
    // W12-263: command buffer commits, adaptive open age, and open-CB memwait mirror only
    "VICTORY_METAL_CB_COALESCE_V3",
    // W12-198: indirect translation batching in serial encoders only
    "VICTORY_METAL_INDIRECT_BATCH_V2",
    // W12-188: descriptor writes at the pending drain only
    "VICTORY_METAL_HS_PENDING_V2",
    // W12-189: where the refresh-ahead helper resolves pool slots, not what
    "VICTORY_METAL_HEAPS_LOCK_DIET",
    // W12-236: where the compute hazard planner reads slot facts, not what
    "VICTORY_METAL_LOCKFREE_FACTS",
    // W12-238: which thread publishes a carried pool slot's stamp, not what
    "VICTORY_METAL_LOCKFREE_HEAP_WT",
    // W12-206
    "VICTORY_METAL_RT_ORDERED_SETTLE",
    // W12-194: pass grouping of identical attachments only
    "VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS",
    // W12-209: patches title CPU code only
    "VICTORY_LOADER_INSERTQ_JUMP",
    // W12-210
    "VICTORY_METAL_DIRECT_INDIRECT_COMPUTE",
    // W12-229: command buffer commits of the async compute lane only
    "VICTORY_METAL_ASYNC_CB_KEEP",
    // E2: when the kept compute buffer commits around an upload only
    "VICTORY_METAL_ASYNC_CB_KEEP_UPLOAD_CLOSE",
    // W12-243: slot stamp layout and heaps lock scheduling only
    "VICTORY_METAL_DEFERRED_ORDINARY_V3",
    // W12-244: how often the compute encoder planner collects, not what
    "VICTORY_METAL_COMPUTE_ENCODE_V2",
    // W12-247: 1-frame metal-submit binary trace capturer (runtime-only)
    "VICTORY_METAL_SUBMIT_TRACE_FRAME",
    "VICTORY_METAL_SUBMIT_TRACE_OUT",
    // W12-258: single-thread compute encode planner waste cuts only
    "VICTORY_METAL_COMPUTE_ENCODE_V3",
    // W12-279: lazy single-dispatch hazard wave & fused slot scratch only
    "VICTORY_METAL_HAZARD_WAVE_V3",
    // W12-259 (P4-A): persistent window/typed caches and off-lock pre-resolution only
    "VICTORY_METAL_ORDINARY_FAST_V4",
    // W12-276: 1B slot_meta, 0-LOCK submit_rev stamps, lazy PROBED SlotFactsTable only
    "VICTORY_METAL_ORDINARY_FLAT_V5",
    // W12-260: off-lock pending texture staging, per-texture gen, no-op alias epoch elision only
    "VICTORY_METAL_PENDING_OFFLOCK_V2",
    // W12-254: runtime-only CBV write-slot resolution for dynamic image_store PS
    "VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE",
    // W12-270: Fork-Join parallel compute pre-encode on M3 Max P-cores (runtime-only)
    "VICTORY_METAL_E5_PARALLEL_COMPUTE",
    // W12-311: Coalesced lock-free V2 compute pre-encode & parallel draw pre-encode (runtime-only)
    "VICTORY_METAL_E5_COMPUTE_V2",
    "VICTORY_METAL_E5_PARALLEL_DRAW",
    // W12-280: runtime-only epoch deferred plan, PSO L1 cache, and depth batch fast paths
    "VICTORY_METAL_PLAN_PSO_DEPTH_FAST",
    // W12-286: parallel CB encoding worker pool in victorymetal-daemon (runtime-only)
    "VICTORY_METAL_DAEMON_PARALLEL_CB",
    // W12-291: RT submit sweep amortization & TLAS kid dedup (runtime-only)
    "VICTORY_METAL_RT_SUBMIT_FAST",
    // W12-298: seqlock + 64-entry (32-set x 2-way) TLS title_memory::resolve (1/on/resolve) and optional lazy SlotRanges (all/lazy/shadow) (runtime-only)
    "VICTORY_METAL_SLOTRANGES_RESOLVE_FAST",
    // W12-299: parallel subresource+row-band CPU detile worker pool (runtime-only)
    "VICTORY_METAL_PARALLEL_DETILE",
    "VICTORY_METAL_PARALLEL_DETILE_THREADS",
    // W12-307: Predictive PSO preloading MVP (runtime-only; default off)
    "VICTORY_METAL_PSO_MANIFEST",
    "VICTORY_METAL_PSO_THROTTLE",
    "VICTORY_METAL_PSO_LOOKAHEAD",
    // W12-310: multi-threaded parallel deferred_ordinary + hs_pending in metal-submit (runtime-only)
    "VICTORY_METAL_PARALLEL_SYNC_HEAP",
    // W12-312: inter-CB bubble elimination (runtime-only)
    "VICTORY_METAL_CB_BUBBLE_CUT",
    // W12-313: exact draw-slot TBDR render-pass merging (runtime-only)
    "VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS",
    // W12-314: opt-in Top-30 shader capture for native macOS replay & bit-verify (runtime-only)
    "VICTORY_METAL_SHADER_CAPTURE_HASHES",
    "VICTORY_METAL_SHADER_CAPTURE_FRAME",
    "VICTORY_METAL_SHADER_CAPTURE_DIR",
    "VICTORY_METAL_SHADER_CAPTURE_MAX_MB",
    // #5896 V1: checks the RT switches, changes no shader or pipeline
    "VICTORY_RT_STRICT",
    // Wave 12.13 seam: switches registered in victory_flags that the sweep dropped
    // #5920 L2: RT scratch slot count (runtime, no shader or pipeline)
    "VICTORY_RT_SCRATCH_SLOTS",
    // #5904 diag: null-submit ceiling rungs and the TBDR plane census
    "VICTORY_METAL_NULL_SUBMIT",
    "VICTORY_METAL_NULL_SUBMIT_FROM_3D",
    "VICTORY_METAL_TBDR_PLANE_CENSUS",
    // #5918 L1: stale slot bits skip clean deferred refreshes (no shader or pipeline)
    "VICTORY_METAL_STALE_SLOTS",
    // #5924 L4-2: which stages a render encoder's fence wait blocks, never a shader or key
    "VICTORY_METAL_STAGE_FENCE_FRAGMENT",
    // #5966 L6a: when a title page mapping waits for the submit thread, never what is encoded
    "VICTORY_METAL_HELD_SYNC",
    // Frame pacing of our clock and the title's own rate (victory_gpu::frame,
    // victory_loader::frame_rate): `0` lifts the title's 30 fps limiter for
    // null-submit and 8 ms runs; never a shader, pipeline or cache key
    "VICTORY_FRAME_INTERVAL_MS",
    "VICTORY_FRAME_INTERVAL_US",
    // #5981 L9 C2a: which texture heaps are probed, not what is made
    "VICTORY_METAL_HEAP_FIT_PRUNE",
    // L8-1: which unknown dispatch writes the encode-time translation batcher takes, never a shader or key
    "VICTORY_METAL_INDIRECT_BATCH_RESCUED",    // W12-165 (pinned with L8-1): which compute writes the hazard rules list, never a shader or key
    "VICTORY_METAL_CCS_CONST_WINDOW",
    // #5981 L9 C2-2: when sel 167's answer is read, never a shader or key
    "VICTORY_METAL_ASYNC_AS_ENCODE",
    // L1c: whether a deferred ordinary slot keeps its entry, not what it holds
    "VICTORY_METAL_ORDINARY_VIEW_SAME",
    // R1: which encoders the RT-resolve hazard planner orders, never a shader or key
    "VICTORY_METAL_RT_RESOLVE_SCOPE",
    // which ray-resolve collects a batch plan reuses, never what they list, a shader or key
    "VICTORY_METAL_RT_WRITES_MEMO",
    // G4: which kernel of the ambient helper's own runtime-compiled library gathers, in which
    // groups; that library is in no cache, never a title shader, pipeline or key
    "VICTORY_METAL_AMBIENT_GATHER_V2",
    // M1b: when retired and kept textures are let go (host memory pressure), never what a
    // shader, pipeline or cache key holds
    "VICTORY_METAL_HOST_PRESSURE_RELIEF",
    // G2 (0|shadow|1|mismatch): where a hazard-ordered encoder's translations run (the same translator kernels), never a shader or key
    "VICTORY_METAL_HAZARD_XLATE_BATCH",
    // RAM-1 (0|1): a census thread that only logs memory, never a shader or key
    "VICTORY_MEM_CENSUS",
    // (0|shadow|1): how the hazard probes look a slot's access up, never what it is, a shader or key
    "VICTORY_METAL_CCS_SLOT_ACCESS_FAST",
    // (0|shadow|1): how the whole-heap depth parts are patched, never what they are, a shader or key
    "VICTORY_METAL_PART_CACHE_DELTA",
    // (class|0): which QoS class a thread asks for, never a shader or key
    "VICTORY_METAL_THREAD_QOS",
    "VICTORY_TITLE_THREAD_QOS",
    // (1 by default|0): which thread scheduling tiers a thread gets, never a shader or key
    "VICTORY_METAL_THREAD_QOS_FALLBACK",
    // (0|census|1|2): Windows thread priorities and log lines, never a shader or key
    "VICTORY_THREAD_PRECEDENCE",
    // (0|census|1): the user-data address value a draw passes and log lines, never a shader or key
    "VICTORY_RT_AS_VIEW_ADDR",
    // which encoder carries a guest buffer copy; its helper kernel is compiled from source at
    // run time and is in no archive, never a title shader, pipeline or key
    "VICTORY_METAL_COPY_BUFFER_IN_CS",
    // which retired Metal allocation a read-only title texture takes, never a shader, pipeline or key
    "VICTORY_METAL_TEX_SHAPE_REUSE",
    // (0|1): a dispatch of a helper kernel into a buffer of its own and log lines, never a shader or key
    "VICTORY_RT_GPU_PROBE",
    // (0|1): useResource steps in an encoder and a log line, never a shader or key
    "VICTORY_RT_USE_HEAPS",
    // (0|1): which geometries an acceleration-structure build gives Metal (a poisoned one
    // empty) and a counter, never a shader, pipeline or key
    "VICTORY_RT_GUARD_BAD_VF6",
    // (0|count|1): a helper dispatch before a structure build, which vertex bytes the build reads
    // (a sanitized copy in RT staging), counters and log lines, never a shader, pipeline or key
    "VICTORY_RT_GPU_SANITIZE_VF6",
    // (0|1|vf6): whether a bottom-level update is a refit or a build and a counter, never a
    // shader, pipeline or key
    "VICTORY_RT_REFIT_AS_REBUILD",
    // (0|1): which geometry bytes an acceleration-structure build reads (CPU-decoded into RT
    // staging) and log lines, never a shader, pipeline or key
    "VICTORY_RT_XBOX_DECODE",
    // (off|all|heads, free|cb, off|default|min, off|args): which queue a direct list's compute
    // pass is encoded for, an event join, keep policy, indirect-arg sync and a log line, never a
    // shader, pipeline or key
    "VICTORY_METAL_FGRAPH_PROBE",
    "VICTORY_METAL_FGRAPH_PROBE_JOIN",
    "VICTORY_METAL_FGRAPH_PROBE_KEEP",
    "VICTORY_METAL_FGRAPH_PROBE_SYNC",
    // (0|1): `[vm-ccs-members]` log lines (programs of the planned compute encoders), never a shader or key
    "VICTORY_METAL_CCS_MEMBERS",
    // (0|1): `[vm-state-contract]` log lines (resource states against exact accesses), never a shader or key
    "VICTORY_METAL_STATE_CONTRACT",
    // E12 Part A (0|1): `[vm-barrier-access]` log lines (enhanced barrier access census), never a shader or key
    "VICTORY_METAL_BARRIER_ACCESS_CENSUS",
    // E12 Part B (0|shadow|1): indirect dispatch translation hoisting under enhanced barriers (runtime-compiled shadow kernel only), never a shader or key
    "VICTORY_METAL_INDIRECT_ACCESS_HOIST",
    // E13 (0|1): pass dependency / attachment undefined / unexact compute census log lines only, never a shader or key
    "VICTORY_METAL_DEPS_CENSUS",
    // E1 (0|1): a word of the indirect translator's options (its own runtime-compiled
    // kernel, in no cache), never a title shader, pipeline or key
    "VICTORY_METAL_MESH_ZERO_AXIS",
    // E5-a (0|shadow|narrow|1): pending-write freshness stamps only, never a shader, pipeline or key
    "VICTORY_METAL_PENDING_STAMPS",
    // W12-159 / E5-b (0|shadow|1|2): provisional-slot hole parking only, never a shader, pipeline or key
    "VICTORY_METAL_EVICTED_FAST",
    // E7 (yield|park|count): how metal-refresh-ahead waits for metal-submit and its wait counters, never a shader or key
    "VICTORY_METAL_AHEAD_WAIT",
    // E6 (0|count|shadow|1): pure-pass miss counters and key-indexed pool resolve cache, never a shader or key
    "VICTORY_METAL_POOL_WRITE_RESOLVE",
    // E8 Stage 3 (0|1): simultaneous gamepad + keyboard/mouse routing and dynamic mouse capture, never a shader or key
    "VICTORY_INPUT_DUAL",
    // E8 (auto|xbox|playstation|keyboard): active input device family tracking and prompt selection, never a shader or key
    "VICTORY_INPUT_PROMPTS",
    // E8 Stage 5b: Plane 1 UI button-prompt glyph census (0|1) and external fingerprint map (<path> outside repo), never a shader or key
    "VICTORY_INPUT_PROMPTS_CENSUS",
    "VICTORY_INPUT_PROMPTS_MAP",
    // E8 Stage 4 (<path>): input stream record/replay outside the repo, never a shader or key
    "VICTORY_INPUT_RECORD",
    "VICTORY_INPUT_REPLAY",
    // E8 Stage 5a: diagnostic Plane 1 UI draw dumper (outside-repo dir + present frame), never a shader or key
    "VICTORY_METAL_UI_DRAW_DUMP",
    "VICTORY_METAL_UI_DRAW_DUMP_FRAME",
    // E11 (0|1): `[vm-pure-fixed]` / `[vm-pure-fixed-ahead]` per-frame lap diagnostics only, never a shader or key
    "VICTORY_METAL_PURE_FIXED_LAPS",
];

/// Whether `name` is one of the [`RUNTIME_ONLY_LEVERS`].
pub(crate) fn runtime_only(name: &str) -> bool {
    RUNTIME_ONLY_LEVERS.contains(&name)
}

/// The [`CALLER_LEVERS`] that read every value but `1` and `on` (trimmed) as off,
/// unset included: an off value names the caches unset names, so [`cache_overrides`]
/// leaves it out and `=0` keeps a warm cache of unset ready, and every on value
/// stamps as `1`, so `on` keeps a warm cache of `1` ready. Forwarded as set.
///
/// An on lever the bridge cannot carry runs as off (uncapped keys, stems and
/// fingerprints) yet stamps `1`. That stays consistent: the same bridge answers the
/// same way at Play, and a bridge that answers otherwise (any of [`BRIDGE_FILES`] or
/// the daemon it starts, `Paths::bridge_daemon`, changed) has another `bridge_fingerprint`, so the
/// warm cache is stale ("Metal bridge changed") and the next Warm fills the caches the
/// new bridge uses.
const OFF_UNLESS_ON_LEVERS: &[&str] = &[
    // W12-200 (`crates/victory-gpu/src/pipeline/pso_tg_cap.rs`)
    "VICTORY_METAL_PSO_TG_CAP",
    // W12-211 (`crates/victory-gpu/src/pipeline/mesh_tg_cap.rs`)
    "VICTORY_METAL_MESH_TG_CAP",
    // W12-201 (`crates/victory-gpu/src/backend/metal_direct_msl.rs`, `cs_narrow_for`)
    "VICTORY_SHADER_DIRECT_MSL_CS",
    // W12-212 (`crates/victory-gpu/src/backend/metal_direct_msl_ps_forms.rs`, `on_for`)
    "VICTORY_SHADER_DIRECT_MSL_PS_WF",
    "VICTORY_SHADER_DIRECT_MSL_PS_COMPACT",
    // W12-227 (`crates/victory-gpu/src/backend/metal_direct_msl_lean.rs`, `on_for`)
    "VICTORY_SHADER_DIRECT_MSL_LEAN",
    // W12-242 (`crates/victory-gpu/src/backend/metal_direct_msl_fast_bounds.rs`, `on_for`)
    "VICTORY_SHADER_DMSL_FAST_BOUNDS",
    // W12-250 (`crates/victory-gpu/src/backend/metal_direct_msl_bounds_v2.rs`, `on_for`)
    "VICTORY_SHADER_DMSL_BOUNDS_V2",
    // W12-316 (`crates/victory-gpu/src/backend/metal_direct_msl_bounds_v3.rs`, `on_for`)
    "VICTORY_SHADER_DMSL_BOUNDS_V3",
    // `crates/victory-shader/src/emit/mod.rs`, `cvt_lean_for`
    "VICTORY_SHADER_CVT_LEAN",
    // W12-266 (`crates/victory-shader/src/emit/mod.rs`, `typed_buf_cse_for`)
    "VICTORY_SHADER_TYPED_BUF_CSE",
    // W12-315 (`crates/victory-shader/src/emit/mod.rs`, `wave64_opt_v2_for`)
    "VICTORY_SHADER_WAVE64_OPT_V2",
    // W12-317 (`crates/victory-shader/src/emit/mod.rs`, `ps_opt_v1_for`)
    "VICTORY_SHADER_PS_OPT_V1",
    // W12-318 (`crates/victory-shader/src/emit/mod.rs`, `typed_buf_v2_for`)
    "VICTORY_SHADER_TYPED_BUF_V2",
    // (`crates/victory-shader/src/emit/mod.rs`, `poison_bounds_for`)
    "VICTORY_SHADER_POISON_BOUNDS",
    // (`crates/victory-shader/src/emit/mod.rs`, `zero_sign_for`)
    "VICTORY_SHADER_ZERO_SIGN",
    // (`crates/victory-shader/src/emit/own_index_waterfall.rs`, `on_for`)
    "VICTORY_SHADER_OWN_INDEX_WATERFALL",
];

/// Whether `value` is on for an [`OFF_UNLESS_ON_LEVERS`] lever: `1` or `on`, trimmed.
fn lever_on(value: &std::ffi::OsStr) -> bool {
    matches!(value.to_str().map(str::trim), Some("1" | "on"))
}

/// The [`CALLER_LEVERS`] a build reads as on only when set to exactly `1`: any other value
/// builds what unset does, so it is left out of [`cache_overrides`] like unset, and a warm
/// stamp made with the lever unset stays ready for `=0`.
const ONE_ONLY_LEVERS: &[&str] = &[
    // W12-199: `victory_shader::emit::mesh_alike`
    "VICTORY_SHADER_MESH_ALIKE",
    // RT M2: `victory_shader::emit::set_rt_m2` proves V2 on `1` only
    "VICTORY_SHADER_RT_M2_PROVE_V2",
    // RT first hit: `victory_shader::emit::set_rt_first_hit` proves first hits on `1` only
    "VICTORY_SHADER_RT_FIRST_HIT",
];

/// The [`CALLER_LEVERS`] a build reads as one of a few named modes, every other value off
/// (unset included), with the mode each value names: an off value is left out of
/// [`cache_overrides`] like unset, and each mode stamps as its one spelling, so the modes
/// never share a warm stamp and `=0` keeps a warm cache of unset ready.
const MODE_LEVERS: &[(&str, fn(&std::ffi::OsStr) -> Option<&'static str>)] = &[
    // W12-241: `victory_shader::emit::remat_v2_key_for` (`wide`, `1`, `on` are `wide`; `cbuf`;
    // trimmed, any case)
    ("VICTORY_SHADER_REMAT_V2", remat_v2_mode),
    // W12-255: `victory_shader::msl::tex_read_opt_mode` (`1`, `hw`, `on` -> `hw`; `hoist` -> `hoist`)
    ("VICTORY_SHADER_DMSL_TEX_READ_OPT", tex_read_opt_mode),
    // W12-264: `victory_shader::emit::wave64_barrier_diet_key` (`1`/`on`/`all`/`sync,atomic` ->
    // `1`; `sync` -> `sync`; `atomic` -> `atomic`; trimmed, any case)
    ("VICTORY_SHADER_WAVE64_BARRIER_DIET", wave64_barrier_diet_mode),
    // W12-265: `victory_shader::emit::remat_v3_key_for` (`1`/`on` stamp `1`; `remat`; `fold`;
    // trimmed, any case)
    ("VICTORY_SHADER_REMAT_V3", remat_v3_mode),
    // W12-284: `victory_shader::emit::agx_spill_uniform_for` (`1`, `on`, `all` are `all`;
    // `spill`; `uniform`; trimmed, any case)
    ("VICTORY_SHADER_AGX_SPILL_UNIFORM", agx_spill_uniform_mode),
    // W12-283: `victory_shader::agx_exchange_slim::key_for` (`1`/`on`/`all`/`true` -> `1`;
    // `tg`/`bcast`/`bit`; trimmed, any case)
    ("VICTORY_SHADER_AGX_EXCHANGE_SLIM", agx_exchange_slim_mode),
    // W12-293: `victory_shader::emit::agx_fp16_sat_opt_key_for` (`1`, `on`, `all` are `all`;
    // `fp16`; `sat`; trimmed, any case)
    ("VICTORY_SHADER_AGX_FP16_SAT_OPT", agx_fp16_sat_mode),
    // W12-294: `victory_shader::msl::agx_vec_ballot_key_for` (`1`, `on`, `all` -> `all`; `vec`;
    // `ballot`; `atomic`; trimmed, any case)
    ("VICTORY_SHADER_AGX_VEC_BALLOT_OPT", agx_vec_ballot_mode),
    // #5969 L7-A: `victory_gpu::backend::metal_tbdr_trim_color::parse` (`1`; `shadow`; trimmed,
    // case kept)
    ("VICTORY_METAL_TBDR_TRIM_COLOR", tbdr_trim_color_mode),
];

/// `VICTORY_SHADER_DMSL_TEX_READ_OPT`'s mode as the build reads it ([`MODE_LEVERS`]).
fn tex_read_opt_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "hw" | "on" => Some("hw"),
        "hoist" => Some("hoist"),
        _ => None,
    }
}

/// `VICTORY_SHADER_REMAT_V2`'s mode as the build reads it ([`MODE_LEVERS`]).
fn remat_v2_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "wide" | "1" | "on" => Some("wide"),
        "cbuf" => Some("cbuf"),
        _ => None,
    }
}

/// `VICTORY_SHADER_WAVE64_BARRIER_DIET`'s mode as the build reads it ([`MODE_LEVERS`]).
fn wave64_barrier_diet_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    let raw = value.to_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let (mut sync, mut atomic) = (false, false);
    for part in raw.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => {}
            "1" | "on" | "all" | "true" => {
                sync = true;
                atomic = true;
            }
            "sync" => sync = true,
            "atomic" => atomic = true,
            _ => {}
        }
    }
    match (sync, atomic) {
        (false, false) => None,
        (true, true) => Some("1"),
        (true, false) => Some("sync"),
        (false, true) => Some("atomic"),
    }
}

/// `VICTORY_SHADER_REMAT_V3`'s mode as the build reads it ([`MODE_LEVERS`]).
fn remat_v3_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" => Some("1"),
        "remat" => Some("remat"),
        "fold" => Some("fold"),
        _ => None,
    }
}

/// `VICTORY_METAL_TBDR_TRIM_COLOR`'s mode as the build reads it ([`MODE_LEVERS`]).
fn tbdr_trim_color_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim() {
        "1" => Some("1"),
        "shadow" => Some("shadow"),
        _ => None,
    }
}

/// `VICTORY_SHADER_AGX_SPILL_UNIFORM`'s mode as the build reads it ([`MODE_LEVERS`]).
fn agx_spill_uniform_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "all" => Some("all"),
        "spill" => Some("spill"),
        "uniform" => Some("uniform"),
        _ => None,
    }
}

/// `VICTORY_SHADER_AGX_EXCHANGE_SLIM`'s mode as the build reads it ([`MODE_LEVERS`]).
fn agx_exchange_slim_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "all" | "true" => Some("1"),
        "tg" => Some("tg"),
        "bcast" => Some("bcast"),
        "bit" => Some("bit"),
        _ => None,
    }
}

/// `VICTORY_SHADER_AGX_FP16_SAT_OPT`'s mode as the build reads it ([`MODE_LEVERS`]).
fn agx_fp16_sat_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "all" => Some("all"),
        "fp16" => Some("fp16"),
        "sat" => Some("sat"),
        _ => None,
    }
}

/// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT`'s mode as the build reads it ([`MODE_LEVERS`]).
fn agx_vec_ballot_mode(value: &std::ffi::OsStr) -> Option<&'static str> {
    match value.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "all" => Some("all"),
        "vec" => Some("vec"),
        "ballot" => Some("ballot"),
        "atomic" => Some("atomic"),
        _ => None,
    }
}

/// The [`CALLER_LEVERS`] with custom warm-stamp normalization returning an owned stamp
/// (e.g. off spellings -> `None`, built-in aliases -> canonical token, custom values -> escaped).
const CUSTOM_STAMP_LEVERS: &[(&str, fn(&std::ffi::OsStr) -> Option<String>)] = &[
    // E3: `victory-gpu` `msc_bounds::List::parse`
    ("VICTORY_MSC_BOUNDS_SHADERS", msc_bounds_stamp),
];

/// What `value` of lever `name` puts in the warm stamp: `None` when it names the
/// caches of the lever unset (an off value of an [`OFF_UNLESS_ON_LEVERS`],
/// [`ONE_ONLY_LEVERS`], [`MODE_LEVERS`] or [`CUSTOM_STAMP_LEVERS`] lever), `1` for an on
/// value of one of the first two, the mode for one of the last, else the value as set (escaped).
fn stamp(name: &str, value: &std::ffi::OsStr) -> Option<String> {
    if let Some((_, mode)) = MODE_LEVERS.iter().find(|(lever, _)| *lever == name) {
        return mode(value).map(str::to_owned);
    }
    if let Some((_, custom)) = CUSTOM_STAMP_LEVERS.iter().find(|(lever, _)| *lever == name) {
        return custom(value);
    }
    if ONE_ONLY_LEVERS.contains(&name) {
        return (value == "1").then(|| "1".to_owned());
    }
    if !OFF_UNLESS_ON_LEVERS.contains(&name) {
        return Some(value.as_encoded_bytes().escape_ascii().to_string());
    }
    lever_on(value).then(|| "1".to_owned())
}

/// `VICTORY_MSC_BOUNDS_SHADERS` as the build reads it (`victory-gpu` `msc_bounds::List::parse`,
/// trimmed, any case): its off values build what unset does, so they stamp as unset; the
/// built-in list's spellings stamp as `1`; `all` as `all`; a file or a hash list as set.
fn msc_bounds_stamp(value: &std::ffi::OsStr) -> Option<String> {
    let Some(text) = value.to_str() else { return None };
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "none" => None,
        "1" | "on" | "default" => Some("1".to_owned()),
        "all" => Some("all".to_owned()),
        _ => Some(value.as_encoded_bytes().escape_ascii().to_string()),
    }
}

/// The [`CALLER_LEVERS`] a build reads only while an [`OFF_UNLESS_ON_LEVERS`] switch is on
/// (the list, then the switch): a comma list of program hashes, read trimmed, lower case,
/// sorted and without repeats or empty entries, an empty list being no list. A warm stamp
/// records the list so, and only with the switch on.
const LISTS_UNDER_SWITCH: &[(&str, &str)] = &[
    // W12-201: `metal_direct_msl::cs_narrow_for`
    ("VICTORY_SHADER_DIRECT_MSL_CS_HASHES", "VICTORY_SHADER_DIRECT_MSL_CS"),
];

/// The [`CALLER_LEVERS`] a build reads only with direct MSL compute on
/// (`VICTORY_SHADER_DIRECT_MSL` exactly `1` or `rt_only`, `metal_direct_msl_mode::mode_for`):
/// with it off they build what unset does, so a warm stamp leaves them out.
const UNDER_DIRECT_MSL: &[&str] = &["VICTORY_SHADER_DIRECT_MSL_CS", "VICTORY_SHADER_DIRECT_MSL_CS_HASHES"];

/// Whether a `VICTORY_SHADER_DIRECT_MSL` value turns direct MSL compute on.
fn direct_msl_on(value: &std::ffi::OsStr) -> bool {
    matches!(value.to_str(), Some("1" | "rt_only"))
}

/// The [`CALLER_LEVERS`] a build reads only while direct MSL compute or direct MSL fragments
/// actually run (W12-227, `metal_direct_msl_lean::Lean::from_values`, and W12-242,
/// `metal_direct_msl_fast_bounds::FastBounds::from_values`, of `metal_direct_msl::enabled` and
/// `fragment_enabled`, [`direct_msl_stage_on`]): with neither they build what unset does, so a
/// warm stamp leaves them out.
const UNDER_DIRECT_MSL_ANY: &[&str] = &[
    "VICTORY_SHADER_DIRECT_MSL_LEAN",
    "VICTORY_SHADER_DMSL_FAST_BOUNDS",
    "VICTORY_SHADER_DMSL_BOUNDS_V2",
    "VICTORY_SHADER_DMSL_BOUNDS_V3",
    "VICTORY_SHADER_DMSL_TEX_READ_OPT",
];

/// Whether the build runs direct MSL compute or direct MSL fragments with these switch values
/// (`value`: the profile's pin, else the caller's; a value that is not UTF-8 reads as unset, as
/// `std::env::var` does), read as [`DirectMsl::of`] reads them (`metal_direct_msl::enabled`,
/// `fragment_enabled`, `direct_msl_allowed`).
fn direct_msl_stage_on(value: impl Fn(&str) -> Option<String>) -> bool {
    DirectMsl::of(value).any()
}

/// The [`CALLER_LEVERS`] the caller (`caller`) set, with their values.
fn caller_levers(
    caller: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Vec<(&'static str, std::ffi::OsString)> {
    CALLER_LEVERS
        .iter()
        .filter_map(|&name| caller(name).map(|value| (name, value)))
        .collect()
}

/// The caller levers a Warm or Play under `profile` launches with: those this
/// launcher's caller set and the profile does not pin. Each may change the pipeline
/// cache keys while the cache directory, named by the profile's switches, stays the
/// same, so a warm stamp records them and readiness compares them
/// ([`RUNTIME_ONLY_LEVERS`] aside, [`ONE_ONLY_LEVERS`] set to anything but `1`, off values
/// of [`OFF_UNLESS_ON_LEVERS`], [`UNDER_DIRECT_MSL`] with direct MSL compute off, and
/// [`UNDER_DIRECT_MSL_ANY`] with no direct MSL stage running).
/// Values are kept byte for byte (`escape_ascii`); empty when the caller set none.
pub fn cache_overrides(profile: &Profile) -> Vec<(String, String)> {
    cache_overrides_in(profile, &caller_env())
}

fn cache_overrides_in(profile: &Profile, vars: &CallerEnv) -> Vec<(String, String)> {
    // A switch as the launched build sees it: the profile's pin, else the caller's value.
    let switch_on = |name: &str| match profile.switch(name) {
        Some(pin) => lever_on(pin.as_ref()),
        None => caller_var(vars, name).is_some_and(|v| lever_on(&v)),
    };
    let direct_msl = match profile.switch("VICTORY_SHADER_DIRECT_MSL") {
        Some(pin) => direct_msl_on(pin.as_ref()),
        None => caller_var(vars, "VICTORY_SHADER_DIRECT_MSL").is_some_and(|v| direct_msl_on(&v)),
    };
    let direct_msl_stage = direct_msl_stage_on(|name| match profile.switch(name) {
        Some(pin) => Some(pin.to_owned()),
        None => caller_var(vars, name).and_then(|v| v.into_string().ok()),
    });
    let remat_on = match profile.switch("VICTORY_SHADER_REMAT") {
        Some(pin) => matches!(pin.trim(), "" | "1"),
        None => caller_var(vars, "VICTORY_SHADER_REMAT")
            .and_then(|v| v.into_string().ok())
            .is_none_or(|v| matches!(v.trim(), "" | "1")),
    };
    caller_levers(|name| caller_var(vars, name))
        .into_iter()
        .filter(|(name, _)| profile.switch(name).is_none() && !RUNTIME_ONLY_LEVERS.contains(name))
        .filter(|(name, _)| direct_msl || !UNDER_DIRECT_MSL.contains(name))
        .filter(|(name, _)| direct_msl_stage || !UNDER_DIRECT_MSL_ANY.contains(name))
        .filter(|(name, _)| remat_on || *name != "VICTORY_SHADER_REMAT_V2")
        .filter_map(|(name, value)| {
            let value = match LISTS_UNDER_SWITCH.iter().find(|(list, _)| *list == name) {
                Some(&(_, switch)) => canonical_hash_list(&value).filter(|_| switch_on(switch))?,
                None => stamp(name, &value)?,
            };
            Some((name.to_owned(), value))
        })
        .collect()
}

/// A [`LISTS_UNDER_SWITCH`] list as the build reads it: entries trimmed, lower case, sorted,
/// without repeats or empty ones, joined by commas; `None` for an empty list or a value that
/// is not UTF-8 (which the build reads as unset).
fn canonical_hash_list(value: &std::ffi::OsStr) -> Option<String> {
    let mut hashes: Vec<String> = value
        .to_str()?
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect();
    hashes.sort();
    hashes.dedup();
    (!hashes.is_empty()).then(|| hashes.join(","))
}

/// The Metal Shader Converter options and what an Apple9 Mac sets each to when its
/// caller left it unset.
const MSC_APPLE9: [(&str, &str); 2] = [
    ("VICTORY_MSC_GPU_FAMILY", "apple9"),
    ("VICTORY_MSC_DEPLOY_TARGET", "15.0"),
];

/// The Metal Shader Converter options for this Mac. The converter's own defaults
/// (Apple7, no deployment target: `native/victorymetal/src/unix/msc_unix.c`) run on
/// every Apple GPU; an Apple9 GPU (M3 and later) on macOS 15 or later gets Apple9 AIR
/// for macOS 15.0. Each option the caller set (`caller`) keeps its value, alone of the
/// other; `apple9` is asked only for an option left unset. Both sides of the bridge
/// read these same variables, so the pipeline caches key on them
/// (`crates/victory-metal/src/msc/options.rs`).
fn msc_host_options(
    apple9: impl Fn() -> bool,
    caller: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Vec<(&'static str, std::ffi::OsString)> {
    MSC_APPLE9
        .iter()
        .filter_map(|&(name, default)| {
            let value = caller(name).or_else(|| apple9().then(|| default.into()));
            value.map(|value| (name, value))
        })
        .collect()
}

/// Whether this Mac builds Apple9 shaders: an M3 or later GPU on macOS 15 or later.
pub fn host_apple9() -> bool {
    host::apple9()
}

mod host {
    use std::ffi::{c_char, c_void};
    use std::sync::OnceLock;

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }

    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    /// Objective-C `BOOL`: `bool` (`_Bool`, `B` in method encodings) on arm64,
    /// `signed char` on x86_64.
    #[cfg(target_arch = "aarch64")]
    pub(super) type ObjcBool = bool;
    #[cfg(not(target_arch = "aarch64"))]
    pub(super) type ObjcBool = std::ffi::c_schar;

    /// `MTLGPUFamilyApple9`.
    const MTL_GPU_FAMILY_APPLE9: isize = 1009;

    /// Whether the default Metal device supports `MTLGPUFamilyApple9` and macOS is 15 or
    /// later (AIR built for a macOS 15.0 deployment target), asked once.
    pub(super) fn apple9() -> bool {
        static APPLE9: OnceLock<bool> = OnceLock::new();
        *APPLE9.get_or_init(|| macos_major() >= 15 && metal_apple9())
    }

    fn metal_apple9() -> bool {
        // SAFETY: MTLCreateSystemDefaultDevice returns an owned device or null;
        // `supportsFamily:` takes an NSInteger and returns a BOOL (`ObjcBool`, the
        // platform's own type); the device is released once with `release`.
        unsafe {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return false;
            }
            let supports = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut c_void, *mut c_void, isize) -> ObjcBool,
            >(objc_msgSend);
            let release = std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut c_void, *mut c_void),
            >(objc_msgSend);
            let on = objc_bool(supports(
                device,
                sel_registerName(c"supportsFamily:".as_ptr()),
                MTL_GPU_FAMILY_APPLE9,
            ));
            release(device, sel_registerName(c"release".as_ptr()));
            on
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn objc_bool(value: ObjcBool) -> bool {
        value
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub(super) fn objc_bool(value: ObjcBool) -> bool {
        value != 0
    }

    /// `kern.osproductversion`'s major number (0 if unreadable).
    fn macos_major() -> u32 {
        let mut buf = [0u8; 32];
        let mut len = buf.len();
        // SAFETY: `buf` holds `len` writable bytes; no new value is set.
        let rc = unsafe {
            libc::sysctlbyname(
                c"kern.osproductversion".as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return 0;
        }
        major(&buf[..len.min(buf.len())])
    }

    pub(super) fn major(version: &[u8]) -> u32 {
        let digits = version.iter().take_while(|c| c.is_ascii_digit());
        digits.fold(0u32, |n, &c| {
            n.saturating_mul(10).saturating_add(u32::from(c - b'0'))
        })
    }
}

fn path_list<const N: usize>(paths: [PathBuf; N]) -> std::ffi::OsString {
    // Wine expects ':' separators even when the launcher was opened from Finder.
    let mut list = std::ffi::OsString::new();
    for path in paths {
        if !list.is_empty() {
            list.push(":");
        }
        list.push(path);
    }
    list
}

pub(crate) fn wine_path(path: &Path) -> std::ffi::OsString {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let mut path_bytes = b"Z:".to_vec();
    path_bytes.extend(path.as_os_str().as_bytes().iter().map(|byte| match byte {
        b'/' => b'\\',
        other => *other,
    }));
    std::ffi::OsString::from_vec(path_bytes)
}

// The launcher keeps its own Cargo workspace. Use the repo marker shared by
// victory_core::ensure_outside_repo without bringing the renderer into this build.
fn ensure_outside_repo(path: &Path) -> Result<(), String> {
    if let Some(existing) = path
        .ancestors()
        .find_map(|parent| parent.canonicalize().ok())
        && existing
            .ancestors()
            .any(|ancestor| ancestor.join(".victory-root").is_file())
    {
        return Err(format!(
            "{} is inside the MetalVI repository. Choose an external path in Settings.",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn options(apple9: bool, set: &[(&str, &str)]) -> Vec<(&'static str, String)> {
        let caller = |name: &str| {
            set.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| (*v).into())
        };
        msc_host_options(|| apple9, caller)
            .into_iter()
            .map(|(name, value)| (name, value.into_string().unwrap()))
            .collect()
    }

    fn owned(pairs: &[(&'static str, &str)]) -> Vec<(&'static str, String)> {
        pairs.iter().map(|&(n, v)| (n, v.to_owned())).collect()
    }

    #[test]
    fn apple9_macs_get_apple9_air_for_macos_15_others_the_converter_defaults() {
        assert_eq!(options(true, &[]), owned(&MSC_APPLE9));
        assert!(options(false, &[]).is_empty());
        assert_eq!(host::major(b"15.0\0"), 15);
        assert_eq!(host::major(b"26.1"), 26);
        assert_eq!(host::major(b"14.7.1"), 14);
        assert_eq!(host::major(b""), 0);
    }

    #[test]
    fn explicit_converter_options_survive_each_alone() {
        const FAMILY: &str = "VICTORY_MSC_GPU_FAMILY";
        const TARGET: &str = "VICTORY_MSC_DEPLOY_TARGET";
        for apple9 in [false, true] {
            let both = [(FAMILY, "apple7"), (TARGET, "none")];
            assert_eq!(options(apple9, &both), owned(&both), "apple9={apple9}");
            // an empty value is the caller's too (the converter's default)
            let empty = [(FAMILY, ""), (TARGET, "")];
            assert_eq!(options(apple9, &empty), owned(&empty), "apple9={apple9}");
        }
        // one set, the other left to this Mac
        assert_eq!(
            options(true, &[(FAMILY, "apple7")]),
            owned(&[(FAMILY, "apple7"), (TARGET, "15.0")])
        );
        assert_eq!(
            options(true, &[(TARGET, "none")]),
            owned(&[(FAMILY, "apple9"), (TARGET, "none")])
        );
        assert_eq!(
            options(false, &[(FAMILY, "apple7")]),
            owned(&[(FAMILY, "apple7")])
        );
        assert_eq!(
            options(false, &[(TARGET, "none")]),
            owned(&[(TARGET, "none")])
        );
        // the Metal device is not asked when the caller set both
        let asked = std::cell::Cell::new(false);
        let ask = || {
            asked.set(true);
            true
        };
        let _ = msc_host_options(ask, |_| Some("apple7".into()));
        assert!(!asked.get());
    }

    #[test]
    fn caller_levers_are_forwarded_only_when_set() {
        const HINTS: &str = "VICTORY_METAL_MESH_PSO_HINTS";
        assert!(caller_levers(|_| None).is_empty());
        let set = caller_levers(|name| (name == HINTS).then(|| "1".into()));
        assert_eq!(set, [(HINTS, std::ffi::OsString::from("1"))]);
        let off = caller_levers(|name| (name == HINTS).then(|| "0".into()));
        assert_eq!(off, [(HINTS, std::ffi::OsString::from("0"))]);
        const COMPACT: &str = "VICTORY_METAL_MESH_COMPACT_ALWAYS";
        let compact = caller_levers(|name| (name == COMPACT).then(|| "depth".into()));
        assert_eq!(compact, [(COMPACT, std::ffi::OsString::from("depth"))]);
    }

    #[test]
    fn wave_12_2_levers_pass_through_and_reach_the_warm_stamp() {
        const WAVE_12_2: [&str; 6] = [
            "VICTORY_METAL_STAMP_CARRY",
            "VICTORY_METAL_REFRESH_YIELD",
            "VICTORY_METAL_PROVISIONAL_INDEX",
            "VICTORY_METAL_DONTCARE_SKIP_DRAW",
            "VICTORY_METAL_ASYNC_COMPUTE_QUEUE",
            "VICTORY_METAL_WRAP_UNTRACKED",
        ];
        let vars: Vec<(OsString, OsString)> = WAVE_12_2
            .iter()
            .map(|&name| (name.into(), format!("{name}-on").into()))
            .collect();
        let kept = caller_levers(|name| caller_var(&vars, name));
        let want: Vec<_> = WAVE_12_2
            .iter()
            .map(|&name| (name, OsString::from(format!("{name}-on"))))
            .collect();
        assert_eq!(kept, want);
        for id in ProfileId::ALL {
            let stamp = cache_overrides_in(id.profile(), &vars);
            let want: Vec<_> = WAVE_12_2
                .iter()
                .map(|&name| (name.to_owned(), format!("{name}-on")))
                .collect();
            assert_eq!(stamp, want, "{id:?}");
        }
    }

    #[test]
    fn cache_overrides_are_the_unpinned_levers_byte_for_byte() {
        for id in ProfileId::ALL {
            let profile = id.profile();
            assert!(cache_overrides_in(profile, &[]).is_empty(), "{id:?}");
            let not_levers: [(OsString, OsString); 2] = [
                ("VICTORY_NOT_A_LEVER".into(), "1".into()),
                ("VICTORY_MSC_GPU_FAMILY".into(), "apple7".into()),
            ];
            assert!(
                cache_overrides_in(profile, &not_levers).is_empty(),
                "{id:?}"
            );

            let overrides = cache_overrides_in(profile, &lever_env());
            let names: Vec<_> = overrides.iter().map(|(name, _)| name.as_str()).collect();
            // `-value` is off for an off-unless-on switch, so its list is not stamped either.
            let unpinned: Vec<_> = CALLER_LEVERS
                .iter().copied()
                .filter(|name| {
                    profile.switch(name).is_none()
                        && !RUNTIME_ONLY_LEVERS.contains(name)
                        && !OFF_UNLESS_ON_LEVERS.contains(name)
                        && !ONE_ONLY_LEVERS.contains(name)
                        && !MODE_LEVERS.iter().any(|(lever, _)| lever == name)
                        && !LISTS_UNDER_SWITCH.iter().any(|(list, _)| list == name)
                })
                .collect();
            assert_eq!(names, unpinned, "{id:?}");
            assert_eq!(overrides[0].1, "\\xff\\xfe1", "{id:?}");
            let fcmp = "VICTORY_SHADER_NATIVE_FCMP";
            assert!(overrides.contains(&(fcmp.into(), format!("{fcmp}-value"))));
        }
    }

    /// Every [`OFF_UNLESS_ON_LEVERS`] lever (`VICTORY_METAL_PSO_TG_CAP`,
    /// `VICTORY_METAL_MESH_TG_CAP`) unset, `0`, `off` or empty is one warm stamp (the
    /// lever off); `1`, `on` or ` 1 ` is another, the same for each. Every value is
    /// forwarded as set.
    #[test]
    fn an_off_value_of_an_off_unless_on_lever_stamps_as_unset() {
        assert!(OFF_UNLESS_ON_LEVERS.contains(&"VICTORY_METAL_MESH_TG_CAP"));
        for cap in OFF_UNLESS_ON_LEVERS {
            assert!(CALLER_LEVERS.contains(&cap), "{cap} is a caller lever");
            off_unless_on_lever_stamps(cap);
        }
    }

    fn off_unless_on_lever_stamps(cap: &str) {
        const HINTS: &str = "VICTORY_METAL_MESH_PSO_HINTS";
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            let mut vars = vec![(OsString::from(HINTS), OsString::from("1"))];
            if UNDER_DIRECT_MSL.contains(&cap) || UNDER_DIRECT_MSL_ANY.contains(&cap) {
                vars.push(("VICTORY_SHADER_DIRECT_MSL".into(), "1".into()));
            }
            vars.extend(value.map(|v| (OsString::from(cap), OsString::from(v))));
            vars
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            assert!(unset.contains(&(HINTS.to_owned(), "1".to_owned())), "{id:?} {unset:?}");
            assert!(!unset.iter().any(|(name, _)| name == cap), "{id:?} {unset:?}");
            for value in ["0", "off", "", " 0 ", "2"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(value))), unset, "{id:?} {cap}={value:?}");
            }
            let one = cache_overrides_in(id.profile(), &with(Some("1")));
            assert_ne!(one, unset, "{id:?} {cap}=1");
            assert!(one.contains(&(cap.to_owned(), "1".to_owned())), "{id:?} {one:?}");
            for value in ["on", " 1 ", " on", "1\n"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(value))), one, "{id:?} {cap}={value:?}");
            }
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "1", " on "] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, cap).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// `VICTORY_SHADER_DIRECT_MSL_LEAN` (W12-227) is read only with direct MSL compute or
    /// fragments on: on Series S Wave 7 with neither, `LEAN=on` (or `1`) leaves the caller levers
    /// a warm stamp records as with it unset, so a ready cache stays ready (`cache::Readiness`
    /// compares exactly these); with either on it is stamped as `1`.
    #[test]
    fn the_lean_lever_stamps_only_under_a_direct_stage() {
        // W12-242/W12-250/W12-316/W12-255: `VICTORY_SHADER_DMSL_FAST_BOUNDS`, `VICTORY_SHADER_DMSL_BOUNDS_V2`, `VICTORY_SHADER_DMSL_BOUNDS_V3`, `VICTORY_SHADER_DMSL_TEX_READ_OPT`.
        assert_eq!(
            UNDER_DIRECT_MSL_ANY,
            [
                "VICTORY_SHADER_DIRECT_MSL_LEAN",
                "VICTORY_SHADER_DMSL_FAST_BOUNDS",
                "VICTORY_SHADER_DMSL_BOUNDS_V2",
                "VICTORY_SHADER_DMSL_BOUNDS_V3",
                "VICTORY_SHADER_DMSL_TEX_READ_OPT",
            ]
        );
        for lever in UNDER_DIRECT_MSL_ANY {
            stamps_only_under_a_direct_stage(lever);
        }
    }

    #[allow(non_snake_case)]
    fn stamps_only_under_a_direct_stage(LEAN: &str) {
        const HINTS: &str = "VICTORY_METAL_MESH_PSO_HINTS";
        let is_mode = MODE_LEVERS.iter().any(|(name, _)| *name == LEAN);
        assert!(CALLER_LEVERS.contains(&LEAN) && (OFF_UNLESS_ON_LEVERS.contains(&LEAN) || is_mode));
        let expected_stamp = if is_mode { "hw" } else { "1" };
        let profile = ProfileId::SeriesSWave7.profile();
        assert!(profile.switch("VICTORY_SHADER_DIRECT_MSL").is_none());
        assert!(profile.switch("VICTORY_SHADER_DIRECT_MSL_PS").is_none());
        let vars = |pairs: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            [(HINTS, "1")].iter().chain(pairs).map(|&(n, v)| (OsString::from(n), OsString::from(v))).collect()
        };
        let unset = cache_overrides_in(profile, &vars(&[]));
        assert_eq!(unset, [(HINTS.to_owned(), "1".to_owned())]);
        for on in ["on", "1", " on "] {
            assert_eq!(cache_overrides_in(profile, &vars(&[(LEAN, on)])), unset, "{on:?}");
            // Direct switches set to values that leave both stages off.
            let off: [&[(&str, &str)]; 3] = [
                &[("VICTORY_SHADER_DIRECT_MSL", "0")],
                &[("VICTORY_SHADER_DIRECT_MSL", "on")],
                &[("VICTORY_SHADER_DIRECT_MSL_PS", "on")],
            ];
            for off in off {
                let without = cache_overrides_in(profile, &vars(off));
                let with = cache_overrides_in(profile, &vars(&[off, &[(LEAN, on)]].concat()));
                assert_eq!(with, without, "{on:?} {off:?}");
            }
            let direct: [&[(&str, &str)]; 4] = [
                &[("VICTORY_SHADER_DIRECT_MSL", "1")],
                &[("VICTORY_SHADER_DIRECT_MSL", "rt_only"), ("VICTORY_SHADER_RT_OPT", "1")],
                &[("VICTORY_SHADER_DIRECT_MSL_PS", "1")],
                // Native compares kept in safe math.
                &[("VICTORY_SHADER_DIRECT_MSL_PS", "1"), ("VICTORY_SHADER_NATIVE_FCMP", "1"), ("VICTORY_MSC_COMPAT_FLAGS", "0x20d"), ("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP", "1")],
            ];
            for direct in direct {
                let without = cache_overrides_in(profile, &vars(direct));
                let with = cache_overrides_in(profile, &vars(&[direct, &[(LEAN, on)]].concat()));
                assert_ne!(with, without, "{on:?} {direct:?}");
                assert!(with.contains(&(LEAN.to_owned(), expected_stamp.to_owned())), "{on:?} {direct:?} {with:?}");
            }
        }
    }

    /// The W12-227b review's two Series S Wave 7 cases, where a direct switch is set but the
    /// backend runs no direct stage: `DIRECT_MSL=rt_only` with `RT_OPT=0` (`enabled` off), and
    /// `DIRECT_MSL_PS=1` under native compares (`VICTORY_SHADER_NATIVE_FCMP=1`, MSC `0x20d`)
    /// without `DIRECT_MSL_NATIVE_FCMP=1`, or with it in fast math (`fragment_enabled` off).
    /// `LEAN=1` leaves the warm stamp as it is, so a ready cache still begins with `Play`.
    #[test]
    fn the_lean_lever_leaves_play_where_no_direct_stage_runs() {
        for lever in UNDER_DIRECT_MSL_ANY {
            leaves_play_where_no_direct_stage_runs(lever);
        }
    }

    #[allow(non_snake_case)]
    fn leaves_play_where_no_direct_stage_runs(LEAN: &str) {
        use crate::cache::{AirCensus, Begin, Expected, Inputs, Readiness, Stamp, begin};
        const FCMP: [(&str, &str); 2] = [("VICTORY_SHADER_NATIVE_FCMP", "1"), ("VICTORY_MSC_COMPAT_FLAGS", "0x20d")];
        let id = ProfileId::SeriesSWave7;
        let profile = id.profile();
        let vars = |pairs: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            pairs.iter().map(|&(n, v)| (OsString::from(n), OsString::from(v))).collect()
        };
        let file = FileStamp { size: 7, mtime: 1_764_000_000, mtime_nsec: 5 };
        let readiness = |warmed: &[(&str, &str)], playing: &[(&str, &str)]| {
            let inputs = Inputs {
                victory: file,
                bridge: [file; 3],
                bridge_hash: "0123456789abcdef".into(),
                game_exe: "/games/gta/game_scarlett_master.exe".into(),
                game: file,
                levers: cache_overrides_in(profile, &vars(warmed)),
            };
            let expected = Expected {
                profile: id,
                switch_hash: profile.switch_hash_hex(),
                victory: Some(file),
                bridge: inputs.bridge_files(),
                bridge_hash: inputs.bridge_hash.clone(),
                game_exe: inputs.game_exe.clone(),
                game: Some(file),
                levers: cache_overrides_in(profile, &vars(playing)),
                // W12-222j: the Direct MSL the Play runs, the profile's pin else the caller's.
                direct_msl: DirectMsl::of(|name| match profile.switch(name) {
                    Some(pin) => Some(pin.to_owned()),
                    None => playing.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()),
                }),
            };
            // A Direct MSL Warm's three stages ran (W12-222j), so only the levers decide.
            let stamp = Stamp {
                profile: id,
                switch_hash: profile.switch_hash_hex(),
                switches: Vec::new(),
                inputs,
                shaders: 41_000,
                metal_files: 12,
                metal_bytes: 3 << 30,
                finished_unix: 1,
                direct_msl_air: Some(AirCensus::default()),
            };
            Readiness::evaluate(Some(&stamp), &expected, true)
        };
        let cases: [&[(&str, &str)]; 4] = [
            &[("VICTORY_SHADER_DIRECT_MSL", "rt_only"), ("VICTORY_SHADER_RT_OPT", "0")],
            &[("VICTORY_SHADER_DIRECT_MSL_PS", "1"), FCMP[0], FCMP[1]],
            &[("VICTORY_SHADER_DIRECT_MSL_PS", "1"), FCMP[0], FCMP[1], ("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP", "1"), ("VICTORY_SHADER_DIRECT_MSL_FAST_MATH", "1")],
            &[("VICTORY_SHADER_DIRECT_MSL", "1"), FCMP[0], FCMP[1]],
        ];
        for case in cases {
            let lean = [case, &[(LEAN, "1")]].concat();
            assert_eq!(cache_overrides_in(profile, &vars(&lean)), cache_overrides_in(profile, &vars(case)), "{case:?}");
            assert!(!cache_overrides_in(profile, &vars(&lean)).iter().any(|(n, _)| n == LEAN), "{case:?}");
            assert_eq!(begin(&readiness(case, &lean)), Begin::Play, "{case:?}");
            assert_eq!(begin(&readiness(&lean, case)), Begin::Play, "{case:?}");
        }
        // The same switches with the stage running: LEAN is stamped and the cache is stale.
        let expected_stamp = if MODE_LEVERS.iter().any(|(name, _)| *name == LEAN) { "hw" } else { "1" };
        let running: [&[(&str, &str)]; 3] = [
            &[("VICTORY_SHADER_DIRECT_MSL", "rt_only"), ("VICTORY_SHADER_RT_OPT", "1")],
            &[("VICTORY_SHADER_DIRECT_MSL_PS", "1"), FCMP[0], ("VICTORY_MSC_COMPAT_FLAGS", "0xd")],
            &[("VICTORY_SHADER_DIRECT_MSL_PS", "1"), FCMP[0], FCMP[1], ("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP", "1")],
        ];
        for case in running {
            let lean = [case, &[(LEAN, "1")]].concat();
            assert!(
                cache_overrides_in(profile, &vars(&lean)).contains(&(LEAN.to_owned(), expected_stamp.to_owned())),
                "{case:?}"
            );
            assert_eq!(begin(&readiness(case, &lean)), Begin::WarmThenPlay, "{case:?}");
        }
    }

    /// `VICTORY_AB` and `VICTORY_AB_SHADER_HASHES` are extra variables, not caller levers: the
    /// sweep drops `VICTORY_AB` from the caller's environment, and the list alone does nothing.
    /// As extras both reach Warm and Play alike and name the cache directory, so a Warm fills
    /// the side translations a Play under the same pair reads.
    #[test]
    fn ab_and_its_shader_hashes_travel_as_extra_variables() {
        for (name, value) in [("VICTORY_AB", "VICTORY_SHADER_REMAT_V3::remat"), ("VICTORY_AB_SHADER_HASHES", "top:20")] {
            assert!(!CALLER_LEVERS.contains(&name), "{name}");
            assert_eq!(extra_env_issue(name, value), None, "{name}");
        }
    }

    /// W12-255: `VICTORY_SHADER_DMSL_TEX_READ_OPT` stamps `"hoist"` vs `"hw"` under a running
    /// direct MSL stage, leaves off spellings unstamped, and stays unstamped when no direct stage runs.
    #[test]
    fn tex_read_opt_stamps_hoist_and_hw_modes() {
        const LEVER: &str = "VICTORY_SHADER_DMSL_TEX_READ_OPT";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(UNDER_DIRECT_MSL_ANY.contains(&LEVER));
        let profile = ProfileId::SeriesSWave7.profile();
        let vars = |pairs: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            pairs.iter().map(|&(n, v)| (OsString::from(n), OsString::from(v))).collect()
        };
        let direct = &[("VICTORY_SHADER_DIRECT_MSL", "1")];
        let unset = cache_overrides_in(profile, &vars(direct));
        for off in ["0", "off", "", " 0 ", "2", "true", "no"] {
            let env = [direct.as_slice(), &[(LEVER, off)]].concat();
            assert_eq!(cache_overrides_in(profile, &vars(&env)), unset, "{off:?}");
        }
        let hoist = cache_overrides_in(profile, &vars(&[direct.as_slice(), &[(LEVER, "hoist")]].concat()));
        assert!(hoist.contains(&(LEVER.to_owned(), "hoist".to_owned())), "{hoist:?}");
        assert_eq!(
            cache_overrides_in(profile, &vars(&[direct.as_slice(), &[(LEVER, " HOIST\n")]].concat())),
            hoist
        );
        let hw = cache_overrides_in(profile, &vars(&[direct.as_slice(), &[(LEVER, "hw")]].concat()));
        assert!(hw.contains(&(LEVER.to_owned(), "hw".to_owned())), "{hw:?}");
        for spelling in ["1", "on", " HW "] {
            assert_eq!(
                cache_overrides_in(profile, &vars(&[direct.as_slice(), &[(LEVER, spelling)]].concat())),
                hw,
                "{spelling:?}"
            );
        }
        assert!(unset != hoist && hoist != hw && unset != hw);
        // Without a running direct stage, `hoist` is not stamped either.
        let no_direct = cache_overrides_in(profile, &vars(&[]));
        assert_eq!(cache_overrides_in(profile, &vars(&[(LEVER, "hoist")])), no_direct);
    }

    /// `VICTORY_SHADER_REMAT_V2` unset or off is one warm stamp, its `wide` spellings another and
    /// `cbuf` a third; every value is forwarded as set.
    #[test]
    fn remat_v2_stamps_its_mode() {
        const LEVER: &str = "VICTORY_SHADER_REMAT_V2";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(!RUNTIME_ONLY_LEVERS.contains(&LEVER) && !OFF_UNLESS_ON_LEVERS.contains(&LEVER));
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            value.map(|v| (OsString::from(LEVER), OsString::from(v))).into_iter().collect()
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            for off in ["0", "off", "", " 0 ", "2", "cbuf2", "no"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(off))), unset, "{id:?} {off:?}");
            }
            let wide = cache_overrides_in(id.profile(), &with(Some("wide")));
            assert!(wide.contains(&(LEVER.to_owned(), "wide".to_owned())), "{id:?} {wide:?}");
            for spelling in ["1", "on", " WIDE ", "Wide\n"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(spelling))), wide, "{id:?} {spelling:?}");
            }
            let cbuf = cache_overrides_in(id.profile(), &with(Some("cbuf")));
            assert!(cbuf.contains(&(LEVER.to_owned(), "cbuf".to_owned())), "{id:?} {cbuf:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" CBUF "))), cbuf, "{id:?}");
            assert!(unset != wide && wide != cbuf && unset != cbuf, "{id:?}");
            // With VICTORY_SHADER_REMAT=0 (when the profile does not pin REMAT on),
            // REMAT_V2 is inactive and must not split warm stamps.
            if id.profile().switch("VICTORY_SHADER_REMAT").is_none() {
                let disabled_off = vec![
                    (OsString::from("VICTORY_SHADER_REMAT"), OsString::from("0")),
                    (OsString::from(LEVER), OsString::from("off")),
                ];
                let disabled_cbuf = vec![
                    (OsString::from("VICTORY_SHADER_REMAT"), OsString::from("0")),
                    (OsString::from(LEVER), OsString::from("cbuf")),
                ];
                assert_eq!(
                    cache_overrides_in(id.profile(), &disabled_cbuf),
                    cache_overrides_in(id.profile(), &disabled_off),
                    "{id:?} REMAT=0"
                );
            }
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "wide", " cbuf "] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, LEVER).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// `VICTORY_SHADER_WAVE64_BARRIER_DIET` unset or off is one warm stamp, `1`/`on`/`all`/
    /// `sync,atomic` another, `sync` a third, and `atomic` a fourth; every value is forwarded.
    #[test]
    fn wave64_barrier_diet_stamps_its_mode() {
        const LEVER: &str = "VICTORY_SHADER_WAVE64_BARRIER_DIET";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(!RUNTIME_ONLY_LEVERS.contains(&LEVER) && !OFF_UNLESS_ON_LEVERS.contains(&LEVER));
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            value.map(|v| (OsString::from(LEVER), OsString::from(v))).into_iter().collect()
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            for off in ["0", "off", "false", "", " 0 ", "no", "2"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(off))), unset, "{id:?} {off:?}");
            }
            let both = cache_overrides_in(id.profile(), &with(Some("1")));
            assert!(both.contains(&(LEVER.to_owned(), "1".to_owned())), "{id:?} {both:?}");
            for spelling in ["on", "all", "true", "sync,atomic", " SYNC , ATOMIC "] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(spelling))), both, "{id:?} {spelling:?}");
            }
            let sync = cache_overrides_in(id.profile(), &with(Some("sync")));
            assert!(sync.contains(&(LEVER.to_owned(), "sync".to_owned())), "{id:?} {sync:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" SYNC "))), sync, "{id:?}");
            let atomic = cache_overrides_in(id.profile(), &with(Some("atomic")));
            assert!(atomic.contains(&(LEVER.to_owned(), "atomic".to_owned())), "{id:?} {atomic:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" ATOMIC "))), atomic, "{id:?}");
            assert!(
                unset != both && unset != sync && unset != atomic && both != sync && both != atomic && sync != atomic,
                "{id:?}"
            );
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "1", "sync", " atomic "] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, LEVER).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// #5969 L7-A: `VICTORY_METAL_TBDR_TRIM_COLOR=1` draws with trimmed pipeline twins that the
    /// warm run must build, so the lever is in the warm stamp (never runtime-only): unset and
    /// every off value are one stamp, `1` another and `shadow` a third; every value is
    /// forwarded as set.
    #[test]
    fn tbdr_trim_color_is_in_the_warm_stamp() {
        const LEVER: &str = "VICTORY_METAL_TBDR_TRIM_COLOR";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(!runtime_only(LEVER) && !RUNTIME_ONLY_LEVERS.contains(&LEVER));
        assert!(MODE_LEVERS.iter().any(|(lever, _)| *lever == LEVER));
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            value.map(|v| (OsString::from(LEVER), OsString::from(v))).into_iter().collect()
        };
        for id in ProfileId::ALL {
            if id.profile().switch(LEVER).is_some() {
                continue;
            }
            let unset = cache_overrides_in(id.profile(), &with(None));
            assert!(!unset.iter().any(|(name, _)| name == LEVER), "{id:?}");
            for off in ["0", "", "off", " 0 ", "on", "SHADOW", "2"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(off))), unset, "{id:?} {off:?}");
            }
            for (value, stamp) in [("1", "1"), (" 1\n", "1"), ("shadow", "shadow"), (" shadow ", "shadow")] {
                let set = cache_overrides_in(id.profile(), &with(Some(value)));
                assert!(set.contains(&(LEVER.to_owned(), stamp.to_owned())), "{id:?} {value:?} {set:?}");
                assert_ne!(set, unset, "{id:?} {value:?}");
            }
            assert_ne!(cache_overrides_in(id.profile(), &with(Some("1"))), cache_overrides_in(id.profile(), &with(Some("shadow"))));
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "1", "shadow"] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, LEVER).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// W12-265b: `VICTORY_SHADER_REMAT_V3` unset or off is one warm stamp, `1`/`on` another,
    /// `remat` a third, and `fold` a fourth; every value is forwarded as set.
    #[test]
    fn remat_v3_stamps_its_mode() {
        const LEVER: &str = "VICTORY_SHADER_REMAT_V3";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(!RUNTIME_ONLY_LEVERS.contains(&LEVER) && !OFF_UNLESS_ON_LEVERS.contains(&LEVER));
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            value.map(|v| (OsString::from(LEVER), OsString::from(v))).into_iter().collect()
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            for off in ["0", "off", "", " 0 ", "2", "remat2", "no"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(off))), unset, "{id:?} {off:?}");
            }
            let on = cache_overrides_in(id.profile(), &with(Some("1")));
            assert!(on.contains(&(LEVER.to_owned(), "1".to_owned())), "{id:?} {on:?}");
            for spelling in ["on", " ON ", " 1\n"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(spelling))), on, "{id:?} {spelling:?}");
            }
            let remat = cache_overrides_in(id.profile(), &with(Some("remat")));
            assert!(remat.contains(&(LEVER.to_owned(), "remat".to_owned())), "{id:?} {remat:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" REMAT "))), remat, "{id:?}");
            let fold = cache_overrides_in(id.profile(), &with(Some("fold")));
            assert!(fold.contains(&(LEVER.to_owned(), "fold".to_owned())), "{id:?} {fold:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" FOLD "))), fold, "{id:?}");
            assert!(
                unset != on && unset != remat && unset != fold && on != remat && on != fold && remat != fold,
                "{id:?}"
            );
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "1", "remat", " fold "] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, LEVER).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// `VICTORY_SHADER_AGX_SPILL_UNIFORM` unset/off is one warm stamp, `1`/`on`/`all` stamps as
    /// `all`, `spill` as `spill`, and `uniform` as `uniform`; every value is forwarded as set.
    #[test]
    fn agx_spill_uniform_stamps_its_mode() {
        const LEVER: &str = "VICTORY_SHADER_AGX_SPILL_UNIFORM";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(!RUNTIME_ONLY_LEVERS.contains(&LEVER) && !OFF_UNLESS_ON_LEVERS.contains(&LEVER));
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            value.map(|v| (OsString::from(LEVER), OsString::from(v))).into_iter().collect()
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            for off in ["0", "off", "", " 0 ", "2", "spills", "no"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(off))), unset, "{id:?} {off:?}");
            }
            let all = cache_overrides_in(id.profile(), &with(Some("1")));
            assert!(all.contains(&(LEVER.to_owned(), "all".to_owned())), "{id:?} {all:?}");
            for spelling in ["on", "all", " ALL ", "On\n"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(spelling))), all, "{id:?} {spelling:?}");
            }
            let spill = cache_overrides_in(id.profile(), &with(Some("spill")));
            assert!(spill.contains(&(LEVER.to_owned(), "spill".to_owned())), "{id:?} {spill:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" SPILL "))), spill, "{id:?}");
            let uniform = cache_overrides_in(id.profile(), &with(Some("uniform")));
            assert!(uniform.contains(&(LEVER.to_owned(), "uniform".to_owned())), "{id:?} {uniform:?}");
            assert_eq!(cache_overrides_in(id.profile(), &with(Some(" UNIFORM "))), uniform, "{id:?}");
            let stamps = [&unset, &all, &spill, &uniform];
            for (i, a) in stamps.iter().enumerate() {
                for b in &stamps[i + 1..] {
                    assert_ne!(a, b, "{id:?}");
                }
            }
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "1", "spill", " uniform "] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, LEVER).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// W12-294: `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` unset/off is one warm stamp, and `all`/`vec`/
    /// `ballot`/`atomic` each stamp their canonical mode and forward as set.
    #[test]
    fn agx_vec_ballot_opt_stamps_its_mode() {
        const LEVER: &str = "VICTORY_SHADER_AGX_VEC_BALLOT_OPT";
        assert!(CALLER_LEVERS.contains(&LEVER));
        assert!(!RUNTIME_ONLY_LEVERS.contains(&LEVER) && !OFF_UNLESS_ON_LEVERS.contains(&LEVER));
        let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
            value.map(|v| (OsString::from(LEVER), OsString::from(v))).into_iter().collect()
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            for off in ["0", "off", "", " 0 ", "2", "true"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(off))), unset, "{id:?} {off:?}");
            }
            let all = cache_overrides_in(id.profile(), &with(Some("all")));
            assert!(all.contains(&(LEVER.to_owned(), "all".to_owned())), "{id:?} {all:?}");
            for spelling in ["1", "on", " ALL ", "On\n"] {
                assert_eq!(cache_overrides_in(id.profile(), &with(Some(spelling))), all, "{id:?} {spelling:?}");
            }
            let vec = cache_overrides_in(id.profile(), &with(Some("vec")));
            let ballot = cache_overrides_in(id.profile(), &with(Some("ballot")));
            let atomic = cache_overrides_in(id.profile(), &with(Some("atomic")));
            assert!(vec.contains(&(LEVER.to_owned(), "vec".to_owned())));
            assert!(ballot.contains(&(LEVER.to_owned(), "ballot".to_owned())));
            assert!(atomic.contains(&(LEVER.to_owned(), "atomic".to_owned())));
            let distinct = [&unset, &all, &vec, &ballot, &atomic];
            for (i, a) in distinct.iter().enumerate() {
                for b in &distinct[i + 1..] {
                    assert_ne!(a, b, "{id:?}");
                }
            }
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for value in ["0", "1", "vec", "ballot", "atomic"] {
            let cmd = paths.command_in(Kind::Warm, &with(Some(value)));
            assert_eq!(env_of(&cmd, LEVER).as_deref(), Some(value), "forwarded as set");
        }
    }

    /// Both threadgroup cap levers on stamp as two `1`s, each apart from the other alone.
    #[test]
    fn the_two_threadgroup_cap_levers_stamp_apart() {
        let with = |pso: bool, mesh: bool| -> Vec<(OsString, OsString)> {
            let mut vars = Vec::new();
            if pso {
                vars.push((OsString::from("VICTORY_METAL_PSO_TG_CAP"), OsString::from("on")));
            }
            if mesh {
                vars.push((OsString::from("VICTORY_METAL_MESH_TG_CAP"), OsString::from(" 1 ")));
            }
            vars
        };
        for id in ProfileId::ALL {
            let stamps = [(false, false), (true, false), (false, true), (true, true)]
                .map(|(pso, mesh)| cache_overrides_in(id.profile(), &with(pso, mesh)));
            for (i, a) in stamps.iter().enumerate() {
                for b in &stamps[i + 1..] {
                    assert_ne!(a, b, "{id:?}");
                }
            }
            assert!(stamps[2].contains(&("VICTORY_METAL_MESH_TG_CAP".to_owned(), "1".to_owned())), "{id:?}");
        }
    }

    #[test]
    fn wave_12_6_levers_are_runtime_only() {
        for name in [
            "VICTORY_METAL_RT_TARGETED_SETTLE",
            "VICTORY_METAL_HAZARD_WAVE_FAST",
            "VICTORY_METAL_TBDR_PASS_DIET",
            "VICTORY_METAL_CCS_HEAP_RESOLVE",
            "VICTORY_METAL_CB_COALESCE_V2",
            "VICTORY_METAL_CB_COALESCE_V3",
            "VICTORY_METAL_INDIRECT_BATCH_V2",
            "VICTORY_METAL_CCS_HEAP_RESOLVE_V2",
            "VICTORY_METAL_HS_PENDING_V2",
            "VICTORY_METAL_HEAPS_LOCK_DIET",
            "VICTORY_METAL_LOCKFREE_FACTS",
            "VICTORY_METAL_LOCKFREE_HEAP_WT",
            "VICTORY_METAL_RT_ORDERED_SETTLE",
            "VICTORY_METAL_TBDR_UAV_BARRIER_IN_PASS",
            "VICTORY_LOADER_INSERTQ_JUMP",
            "VICTORY_METAL_DIRECT_INDIRECT_COMPUTE",
            "VICTORY_METAL_ASYNC_CB_KEEP",
            "VICTORY_METAL_DEFERRED_ORDINARY_V3",
            "VICTORY_METAL_COMPUTE_ENCODE_V2",
            "VICTORY_METAL_COMPUTE_ENCODE_V3",
            "VICTORY_METAL_HAZARD_WAVE_V3",
            "VICTORY_METAL_ORDINARY_FAST_V4",
            "VICTORY_METAL_ORDINARY_FLAT_V5",
            "VICTORY_METAL_PENDING_OFFLOCK_V2",
            "VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE",
            "VICTORY_METAL_E5_PARALLEL_COMPUTE",
            "VICTORY_METAL_PARALLEL_SYNC_HEAP",
            "VICTORY_METAL_E5_COMPUTE_V2",
            "VICTORY_METAL_E5_PARALLEL_DRAW",
            "VICTORY_METAL_SUBMIT_TRACE_FRAME",
            "VICTORY_METAL_SUBMIT_TRACE_OUT",
            "VICTORY_METAL_CB_BUBBLE_CUT",
        ] {
            assert!(runtime_only(name), "{name}");
        }
        // key the `-tgcap` compute and mesh PSO archives, so a warm stamp records them
        for name in ["VICTORY_METAL_PSO_TG_CAP", "VICTORY_METAL_MESH_TG_CAP"] {
            assert!(!runtime_only(name), "{name}");
            assert!(CALLER_LEVERS.contains(&name), "{name}");
            assert!(OFF_UNLESS_ON_LEVERS.contains(&name), "{name}");
        }
    }

    /// Each [`RUNTIME_ONLY_LEVERS`] entry unset, `0`, `1` or `shadow` is one warm
    /// stamp: it reads no shader, yet a Play and a Warm still carry it.
    /// The frame interval reaches the game (the title's 30 fps limiter is
    /// `VICTORY_FRAME_INTERVAL_MS=0`) and never re-keys a warm cache.
    #[test]
    fn frame_interval_is_a_runtime_only_lever() {
        for name in ["VICTORY_FRAME_INTERVAL_MS", "VICTORY_FRAME_INTERVAL_US"] {
            assert!(CALLER_LEVERS.contains(&name), "{name}");
            assert!(runtime_only(name), "{name}");
        }
    }

    #[test]
    fn runtime_only_levers_are_forwarded_but_never_stamped() {
        for (i, name) in RUNTIME_ONLY_LEVERS.iter().enumerate() {
            assert!(CALLER_LEVERS.contains(name), "{name} is a caller lever");
            assert!(
                !RUNTIME_ONLY_LEVERS[..i].contains(name),
                "{name} listed twice"
            );
        }
        const HINTS: &str = "VICTORY_METAL_MESH_PSO_HINTS";
        let paths = resolve(
            Path::new("/tmp/metalvi-launcher-lever-test"),
            ProfileId::ALL[0],
        );
        for lever in RUNTIME_ONLY_LEVERS {
            let with = |value: Option<&str>| -> Vec<(OsString, OsString)> {
                let mut vars = vec![(OsString::from(HINTS), OsString::from("1"))];
                vars.extend(value.map(|v| (OsString::from(lever), OsString::from(v))));
                vars
            };
            for id in ProfileId::ALL {
                let unset = cache_overrides_in(id.profile(), &with(None));
                assert_eq!(unset, [(HINTS.to_owned(), "1".to_owned())], "{id:?}");
                for value in ["0", "1", "2", "shadow"] {
                    assert_eq!(
                        cache_overrides_in(id.profile(), &with(Some(value))),
                        unset,
                        "{id:?} {lever}={value}"
                    );
                }
            }
            for kind in [Kind::Play, Kind::Warm] {
                let cmd = paths.command_in(kind, &with(Some("1")));
                assert_eq!(
                    env_of(&cmd, lever).as_deref(),
                    Some("1"),
                    "{kind:?} {lever}"
                );
            }
        }
    }

    /// `VICTORY_SHADER_MESH_ALIKE` unset, `0`, empty or `on` builds the same shaders and is
    /// one warm stamp; `1` is another.
    #[test]
    fn one_only_levers_are_stamped_only_when_on() {
        for name in ONE_ONLY_LEVERS {
            assert!(CALLER_LEVERS.contains(&name), "{name} is a caller lever");
            assert!(!RUNTIME_ONLY_LEVERS.contains(&name), "{name} changes shaders");
        }
        const ALIKE: &str = "VICTORY_SHADER_MESH_ALIKE";
        const HINTS: &str = "VICTORY_METAL_MESH_PSO_HINTS";
        let with = |alike: Option<&str>| -> Vec<(OsString, OsString)> {
            let mut vars = vec![(OsString::from(HINTS), OsString::from("1"))];
            vars.extend(alike.map(|v| (OsString::from(ALIKE), OsString::from(v))));
            vars
        };
        for id in ProfileId::ALL {
            let unset = cache_overrides_in(id.profile(), &with(None));
            assert_eq!(unset, [(HINTS.to_owned(), "1".to_owned())], "{id:?}");
            for value in ["0", "", "on", "true", "01"] {
                assert_eq!(
                    cache_overrides_in(id.profile(), &with(Some(value))),
                    unset,
                    "{id:?} {ALIKE}={value}"
                );
            }
            let mut on = unset.clone();
            on.push((ALIKE.to_owned(), "1".to_owned()));
            assert_eq!(cache_overrides_in(id.profile(), &with(Some("1"))), on, "{id:?}");
        }
    }

    /// `VICTORY_SHADER_DIRECT_MSL_CS` unset, `0`, `off` or empty (all off in the build) is one
    /// warm stamp, `1`, ` 1 ` and `on` another, and its hash list counts only with it on, read
    /// as the build reads it.
    #[test]
    fn off_unless_on_levers_stamp_as_the_build_reads_them() {
        const CS: &str = "VICTORY_SHADER_DIRECT_MSL_CS";
        const HASHES: &str = "VICTORY_SHADER_DIRECT_MSL_CS_HASHES";
        const HINTS: &str = "VICTORY_METAL_MESH_PSO_HINTS";
        for (list, switch) in LISTS_UNDER_SWITCH {
            assert!(CALLER_LEVERS.contains(&list) && OFF_UNLESS_ON_LEVERS.contains(&switch));
        }
        for name in OFF_UNLESS_ON_LEVERS {
            assert!(CALLER_LEVERS.contains(&name), "{name} is a caller lever");
            assert!(
                !RUNTIME_ONLY_LEVERS.contains(&name),
                "{name} must NOT be in RUNTIME_ONLY_LEVERS (breaks warm cache stamping)"
            );
        }
        // Direct MSL compute on: the switch and its list are read (see below for it off).
        const DIRECT_MSL: &str = "VICTORY_SHADER_DIRECT_MSL";
        let with = |cs: Option<&str>, hashes: Option<&str>| -> Vec<(OsString, OsString)> {
            let mut vars = vec![(OsString::from(HINTS), OsString::from("1")), (DIRECT_MSL.into(), "1".into())];
            vars.extend(cs.map(|v| (OsString::from(CS), OsString::from(v))));
            vars.extend(hashes.map(|v| (OsString::from(HASHES), OsString::from(v))));
            vars
        };
        let stamped = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            let mut stamp: Vec<_> =
                [(DIRECT_MSL, "1")].iter().chain(pairs).map(|&(n, v)| (n.to_owned(), v.to_owned())).collect();
            stamp.sort_by_key(|(n, _)| CALLER_LEVERS.iter().position(|lever| lever == n));
            stamp
        };
        for id in ProfileId::ALL {
            let profile = id.profile();
            let unset = cache_overrides_in(profile, &with(None, None));
            assert_eq!(unset, stamped(&[(HINTS, "1")]), "{id:?}");
            for off in ["0", "off", "", " ", "2", "yes"] {
                for hashes in [None, Some(""), Some("ffd9788b"), Some("ABC, def")] {
                    assert_eq!(cache_overrides_in(profile, &with(Some(off), hashes)), unset, "{id:?} {off:?} {hashes:?}");
                }
            }
            for on in ["1", " 1 ", "on"] {
                for hashes in [None, Some(""), Some(" , ")] {
                    let got = cache_overrides_in(profile, &with(Some(on), hashes));
                    assert_eq!(got, stamped(&[(HINTS, "1"), (CS, "1")]), "{id:?} {on:?} {hashes:?}: an empty list is every program");
                }
            }
            let a = cache_overrides_in(profile, &with(Some("on"), Some(" FFD9788B,1250dc06, ffd9788b,")));
            let b = cache_overrides_in(profile, &with(Some("1"), Some("1250DC06,ffd9788b")));
            assert_eq!(a, b, "{id:?}: order, case, spaces and repeats");
            assert_eq!(a, stamped(&[(HINTS, "1"), (CS, "1"), (HASHES, "1250dc06,ffd9788b")]), "{id:?}");
            assert_ne!(a, cache_overrides_in(profile, &with(Some("1"), Some("ffd9788b"))), "{id:?}");
            // Direct MSL compute off (unset, `0` or any value but `1` and `rt_only`): neither the
            // switch nor its list is read, so neither is stamped.
            for direct in [None, Some("0"), Some("on"), Some(" 1")] {
                let mut vars = vec![(OsString::from(HINTS), OsString::from("1"))];
                vars.extend(direct.map(|v| (OsString::from(DIRECT_MSL), OsString::from(v))));
                let off = cache_overrides_in(profile, &vars);
                vars.extend([(CS.into(), "1".into()), (HASHES.into(), "ffd9788b".into())]);
                assert_eq!(cache_overrides_in(profile, &vars), off, "{id:?} {direct:?}");
            }
            let mut rt_only = vec![(OsString::from(DIRECT_MSL), OsString::from("rt_only")), (CS.into(), "1".into())];
            assert!(cache_overrides_in(profile, &rt_only).contains(&(CS.to_owned(), "1".to_owned())), "{id:?}");
            rt_only.truncate(1);
            assert!(!cache_overrides_in(profile, &rt_only).iter().any(|(n, _)| n == CS), "{id:?}");
        }
        // Whatever the stamp, Play and Warm forward the caller's bytes.
        let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), ProfileId::ALL[0]);
        for kind in [Kind::Play, Kind::Warm] {
            let cmd = paths.command_in(kind, &with(Some("0"), Some(" ABC")));
            assert_eq!(env_of(&cmd, CS).as_deref(), Some("0"), "{kind:?}");
            assert_eq!(env_of(&cmd, HASHES).as_deref(), Some(" ABC"), "{kind:?}");
        }
    }

    #[test]
    fn ps_opt_v1_stamps_warm_cache_as_off_unless_on() {
        const PS_OPT: &str = "VICTORY_SHADER_PS_OPT_V1";
        assert!(CALLER_LEVERS.contains(&PS_OPT));
        assert!(OFF_UNLESS_ON_LEVERS.contains(&PS_OPT));
        assert!(!RUNTIME_ONLY_LEVERS.contains(&PS_OPT));
        for id in ProfileId::ALL {
            let profile = id.profile();
            let unset = cache_overrides_in(profile, &[]);
            assert!(!unset.iter().any(|(n, _)| n == PS_OPT), "{id:?}: unset must not stamp");
            for off in ["0", "off", "", " ", "2", "yes", "true"] {
                let vars = vec![(OsString::from(PS_OPT), OsString::from(off))];
                assert_eq!(
                    cache_overrides_in(profile, &vars),
                    unset,
                    "{id:?}: {off:?} must match unset warm stamp"
                );
            }
            for on in ["1", " 1 ", "on", " on "] {
                let vars = vec![(OsString::from(PS_OPT), OsString::from(on))];
                let got = cache_overrides_in(profile, &vars);
                assert!(
                    got.contains(&(PS_OPT.to_owned(), "1".to_owned())),
                    "{id:?}: {on:?} must stamp {PS_OPT}=1 in warm cache overrides: {got:?}"
                );
            }
        }
        let paths = resolve(Path::new("/tmp/metalvi-launcher-ps-opt-test"), ProfileId::ALL[0]);
        for kind in [Kind::Play, Kind::Warm] {
            let cmd = paths.command_in(kind, &[(OsString::from(PS_OPT), OsString::from("on"))]);
            assert_eq!(env_of(&cmd, PS_OPT).as_deref(), Some("on"), "{kind:?}");
        }
    }

    /// `VICTORY_RT_STRICT` (#5896 V1) reaches the launched build in Play and Warm
    /// for every profile, and keys no cache: a strict A/B arm reuses the warm cache.
    #[test]
    fn rt_strict_reaches_play_and_warm_and_keys_no_cache() {
        let caller: Vec<(OsString, OsString)> = vec![("VICTORY_RT_STRICT".into(), "1".into())];
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-rt-strict-test"), profile);
            for kind in [Kind::Play, Kind::Warm] {
                let cmd = paths.command_in(kind, &caller);
                assert_eq!(env_os(&cmd, "VICTORY_RT_STRICT"), Some(std::ffi::OsStr::new("1")), "{profile:?} {kind:?}");
            }
            assert_eq!(
                cache_overrides_in(profile.profile(), &caller),
                cache_overrides_in(profile.profile(), &[]),
                "{profile:?}"
            );
        }
    }

    #[test]
    fn every_caller_lever_survives_the_sweep_into_play_and_warm() {
        let unique: std::collections::HashSet<_> = CALLER_LEVERS.into_iter().collect();
        assert_eq!(unique.len(), CALLER_LEVERS.len(), "a lever is listed twice");
        assert!(
            CALLER_LEVERS
                .iter()
                .all(|name| name.starts_with("VICTORY_"))
        );

        // the sweep keeps every lever with the caller's value, byte for byte, and drops
        // other VICTORY_*
        let mut caller = lever_env();
        caller.push(("VICTORY_NOT_A_LEVER".into(), "1".into()));
        let mut swept = Command::new("true");
        prepare_with(&mut swept, &caller);
        for name in CALLER_LEVERS {
            let want = caller_var(&caller, name);
            assert_eq!(env_os(&swept, name), want.as_deref(), "{name}");
        }
        assert_eq!(env_os(&swept, "VICTORY_NOT_A_LEVER"), None);

        // Play and Warm set nothing over a lever after the sweep but a profile's own pin
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-lever-test"), profile);
            for kind in [Kind::Play, Kind::Warm] {
                let cmd = paths.command_in(kind, &caller);
                for name in CALLER_LEVERS {
                    let want = match profile.profile().switch(name) {
                        Some(pin) => Some(OsString::from(pin)),
                        None => caller_var(&caller, name),
                    };
                    let got = env_os(&cmd, name);
                    assert_eq!(got, want.as_deref(), "{profile:?} {kind:?} {name}");
                }
            }
        }
        let pinned: Vec<_> = CALLER_LEVERS
            .iter().copied()
            .filter(|name| {
                ProfileId::ALL
                    .iter()
                    .any(|id| id.profile().switch(name).is_some())
            })
            .collect();
        assert_eq!(pinned, ["VICTORY_METAL_LOSSLESS_TEX"]);
    }

    #[test]
    fn objc_bool_reads_the_platform_bool() {
        #[cfg(target_arch = "aarch64")]
        let (yes, no): (host::ObjcBool, host::ObjcBool) = (true, false);
        #[cfg(not(target_arch = "aarch64"))]
        let (yes, no): (host::ObjcBool, host::ObjcBool) = (1, 0);
        assert!(host::objc_bool(yes));
        assert!(!host::objc_bool(no));
    }

    /// Every caller lever set, one of them to bytes that are not UTF-8, and both
    /// converter options, so the Metal device is not asked.
    fn lever_env() -> Vec<(OsString, OsString)> {
        use std::os::unix::ffi::OsStringExt;
        let mut vars: Vec<(OsString, OsString)> = CALLER_LEVERS
            .iter()
            .map(|&name| (name.into(), format!("{name}-value").into()))
            .collect();
        vars[0].1 = OsString::from_vec(b"\xff\xfe1".to_vec());
        vars.push(("VICTORY_MSC_GPU_FAMILY".into(), "apple7".into()));
        vars.push(("VICTORY_MSC_DEPLOY_TARGET".into(), "none".into()));
        vars
    }

    fn env_os<'a>(cmd: &'a Command, key: &str) -> Option<&'a std::ffi::OsStr> {
        cmd.get_envs().find(|(k, _)| *k == key).and_then(|(_, v)| v)
    }

    fn env_of(cmd: &Command, key: &str) -> Option<String> {
        cmd.get_envs()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| v)
            .map(|v| v.to_str().unwrap().to_owned())
    }

    fn resolve(home: &Path, profile: ProfileId) -> Paths {
        Settings {
            profile,
            ..Settings::default()
        }
        .resolve(home)
    }

    #[test]
    fn launched_commands_carry_the_profiles_converter_options() {
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-msc-test"), profile);
            for kind in [Kind::Play, Kind::Warm] {
                let cmd = paths.command_in(kind, &[]);
                for (name, _) in MSC_APPLE9 {
                    let pinned = profile.profile().switch(name).map(str::to_owned);
                    assert!(pinned.is_some(), "{profile:?} pins {name}");
                    assert_eq!(env_of(&cmd, name), pinned, "{profile:?} {kind:?} {name}");
                }
            }
        }
    }

    #[test]
    fn warm_and_play_share_the_profiles_switches_and_cache() {
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-cache-test"), profile);
            let play = paths.command_in(Kind::Play, &[]);
            let warm = paths.command_in(Kind::Warm, &[]);
            assert_eq!(
                env_of(&warm, "VICTORY_CACHE_DIR"),
                Some(wine_path(&paths.cache()).into_string().unwrap())
            );
            // Play reaches the same cache through the stable worker's linked `cache`
            assert_eq!(play.get_args().next().unwrap(), PLAY_WORKER);
            assert_eq!(env_of(&play, "VICTORY_CACHE_DIR"), None);
            for (name, value) in profile.profile().switches() {
                assert_eq!(
                    env_of(&warm, name).as_deref(),
                    Some(value),
                    "{profile:?} warm {name}"
                );
                assert_eq!(
                    env_of(&play, name).as_deref(),
                    Some(value),
                    "{profile:?} play {name}"
                );
            }
            // every other VICTORY_ switch belongs to one side's session alone, but the
            // compile splash gate, which Play turns on and Warm off (see the splash test)
            let victory_env = |cmd: &Command| -> Vec<String> {
                cmd.get_envs()
                    .filter(|(_, v)| v.is_some())
                    .map(|(k, _)| k.to_str().unwrap().to_owned())
                    .filter(|k| {
                        k.starts_with("VICTORY_") && k != "VICTORY_METAL_COMPILE_SPLASH_GATE"
                    })
                    .collect()
            };
            let shared: Vec<_> = victory_env(&warm)
                .into_iter()
                .filter(|k| victory_env(&play).contains(k))
                .collect();
            let switches: Vec<_> = profile
                .profile()
                .switches()
                .iter()
                .map(|(n, _)| n.to_string())
                .collect();
            assert_eq!(shared, switches, "{profile:?}");
            assert_eq!(env_of(&warm, "VICTORY_METAL_PREWARM"), None);
            assert_eq!(
                warm.get_args().collect::<Vec<_>>(),
                [
                    paths.victory.as_os_str(),
                    "warm".as_ref(),
                    "--metal".as_ref(),
                    wine_path(&paths.game).as_os_str(),
                ]
            );
        }
    }

    #[test]
    fn play_holds_the_first_3d_frame_behind_the_compile_splash_and_warm_does_not() {
        const GATE: &str = "VICTORY_METAL_COMPILE_SPLASH_GATE";
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-splash-test"), profile);
            assert_eq!(
                env_of(&paths.command_in(Kind::Play, &[]), GATE).as_deref(),
                Some("1"),
                "{profile:?}"
            );
            assert_eq!(
                env_of(&paths.command_in(Kind::Warm, &[]), GATE).as_deref(),
                Some("0"),
                "{profile:?}"
            );
            assert!(profile.profile().switch(GATE).is_none(), "{profile:?}");
            assert!(
                !cache_overrides_in(profile.profile(), &[(GATE.into(), "0".into())])
                    .iter()
                    .any(|(name, _)| name == GATE)
            );
        }
    }

    /// W12-222: a Play choice can never lift the splash gate; it is the last variable set.
    #[test]
    fn no_play_choice_lifts_the_compile_splash_gate() {
        for profile in ProfileId::ALL {
            let mut paths = resolve(Path::new("/tmp/metalvi-launcher-splash-test"), profile);
            paths.play_env = vec![(SPLASH_GATE.into(), "0".into())];
            paths.extra_env = vec![(SPLASH_GATE.into(), "0".into())];
            let caller = [(OsString::from(SPLASH_GATE), OsString::from("0"))];
            assert_eq!(env_of(&paths.command_in(Kind::Play, &caller), SPLASH_GATE).as_deref(), Some("1"), "{profile:?}");
        }
    }

    /// R3: snapshot settings the caller sets win over the Play session's "never"; unset,
    /// the session's value stays, and a Warm never sees them.
    #[test]
    fn caller_snapshot_settings_win_over_the_play_session() {
        const EVERY: &str = "VICTORY_METAL_SNAP_EVERY";
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-snap-test"), profile);
            let plain = paths.command_in(Kind::Play, &[]);
            assert_eq!(
                env_of(&plain, EVERY).as_deref(),
                Some("18446744073709551615"),
                "{profile:?}"
            );
            for name in &PLAY_CALLER_SNAPSHOTS[..] {
                if *name != EVERY {
                    assert_eq!(env_of(&plain, name), None, "{profile:?} {name}");
                }
            }
            let caller = vars(&[
                ("VICTORY_METAL_SNAP_DIR", "/tmp/snaps"),
                (EVERY, "30"),
                ("VICTORY_METAL_SNAP_3D_EVERY", "60"),
                ("VICTORY_METAL_SNAP_3D_BURSTS", "300:16,900:16"),
            ]);
            let play = paths.command_in(Kind::Play, &caller);
            for (name, value) in &caller {
                let name = name.to_str().unwrap();
                assert_eq!(
                    env_of(&play, name).as_deref(),
                    value.to_str(),
                    "{profile:?} {name}"
                );
            }
            let warm = paths.command_in(Kind::Warm, &caller);
            for name in PLAY_CALLER_SNAPSHOTS {
                assert_eq!(env_of(&warm, name), None, "{profile:?} {name}");
            }
        }
    }

    fn vars(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs.iter().map(|&(n, v)| (OsString::from(n), OsString::from(v))).collect()
    }

    /// W12-222: Direct MSL (compute at `1` or `rt_only`, or fragments at `1`) warms in three
    /// stages: emit the sources, compile every library, then warm the archives from them. Any
    /// other value warms in the one pass of before. W12-222b: exactly when `victory-gpu` turns
    /// it on: `rt_only` only with `VICTORY_SHADER_RT_OPT=1`, and under native compares only with
    /// `VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP=1` in safe math.
    #[test]
    fn direct_msl_warms_in_three_stages_and_nothing_else_does() {
        const NFCMP: (&str, &str) = ("VICTORY_SHADER_NATIVE_FCMP", "1");
        const COMPAT: (&str, &str) = ("VICTORY_MSC_COMPAT_FLAGS", "0x20d");
        const KEEP: (&str, &str) = ("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP", "1");
        const FAST: (&str, &str) = ("VICTORY_SHADER_DIRECT_MSL_FAST_MATH", "1");
        const CS: (&str, &str) = ("VICTORY_SHADER_DIRECT_MSL", "1");
        const PS: (&str, &str) = ("VICTORY_SHADER_DIRECT_MSL_PS", "1");
        let three = [WarmStage::EmitSources, WarmStage::CompileAir, WarmStage::WarmArchives];
        let (both, compute, fragment) = (
            DirectMsl { compute: true, fragment: true },
            DirectMsl { compute: true, fragment: false },
            DirectMsl { compute: false, fragment: true },
        );
        for profile in ProfileId::ALL {
            let paths = resolve(Path::new("/tmp/metalvi-launcher-dmsl-plan"), profile);
            for (on, which) in [
                (&[CS][..], compute),
                (&[("VICTORY_SHADER_DIRECT_MSL", "rt_only"), ("VICTORY_SHADER_RT_OPT", "1")], compute),
                (&[PS], fragment),
                (&[("VICTORY_SHADER_DIRECT_MSL", "0"), PS], fragment),
                (&[CS, PS], both),
                // native compares the runtime keeps: asked for, in safe math
                (&[CS, PS, NFCMP, COMPAT, KEEP], both),
                (&[PS, NFCMP, COMPAT, KEEP, ("VICTORY_SHADER_DIRECT_MSL_FAST_MATH", "0")], fragment),
                // NATIVE_FCMP without 0x200 is not in effect: nothing to keep
                (&[CS, NFCMP], compute),
                (&[CS, NFCMP, ("VICTORY_MSC_COMPAT_FLAGS", "0xd")], compute),
                (&[PS, NFCMP, FAST], fragment),
            ] {
                assert_eq!(paths.warm_plan_in(&vars(on)), three, "{profile:?} {on:?}");
                assert_eq!(paths.direct_msl_in(&vars(on)), which, "{profile:?} {on:?}");
            }
            for off in [
                &[][..],
                &[("VICTORY_SHADER_DIRECT_MSL", "0")],
                &[("VICTORY_SHADER_DIRECT_MSL", "on")],
                &[("VICTORY_SHADER_DIRECT_MSL", "")],
                &[("VICTORY_SHADER_DIRECT_MSL_PS", "0")],
                &[("VICTORY_SHADER_DIRECT_MSL_PS", "on")],
                &[("VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY", "1")],
                // rt_only without RT_OPT=1 refuses every ray query
                &[("VICTORY_SHADER_DIRECT_MSL", "rt_only")],
                &[("VICTORY_SHADER_DIRECT_MSL", "rt_only"), ("VICTORY_SHADER_RT_OPT", "0")],
                // effective native compares turn both off without DIRECT_MSL_NATIVE_FCMP=1 ...
                &[CS, PS, NFCMP, COMPAT],
                &[CS, PS, NFCMP, COMPAT, ("VICTORY_SHADER_DIRECT_MSL_NATIVE_FCMP", "0")],
                &[CS, ("VICTORY_SHADER_NATIVE_FCMP", " 1 "), COMPAT],
                // ... and in fast math even with it
                &[CS, PS, NFCMP, COMPAT, KEEP, FAST],
                &[PS, NFCMP, ("VICTORY_MSC_COMPAT_FLAGS", "0x200"), KEEP, FAST],
            ] {
                assert_eq!(paths.warm_plan_in(&vars(off)), [WarmStage::WarmArchives], "{profile:?} {off:?}");
                assert_eq!(paths.direct_msl_in(&vars(off)), DirectMsl::default(), "{profile:?} {off:?}");
            }
        }
        assert!(msc_preserves_nan(Some("0x20d")) && msc_preserves_nan(Some("0X200")));
        for compat in [None, Some(""), Some("default"), Some("bounds"), Some("none"), Some("0xd"), Some("0x1200"), Some("20d")] {
            assert!(!msc_preserves_nan(compat), "{compat:?}");
        }
        assert!(WarmStage::EmitSources.runs_victory() && WarmStage::WarmArchives.runs_victory());
        assert!(!WarmStage::CompileAir.runs_victory());
    }

    /// W12-222: the first pass emits only (no direct pipeline from a source library), the
    /// last never does even when the caller set the lever, both fill the profile cache; the
    /// middle one runs the compiler strictly on that cache's Metal folder.
    #[test]
    fn direct_msl_stage_commands_emit_then_compile_then_warm() {
        const EMIT: &str = "VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY";
        let home = tempfile::tempdir().unwrap();
        let paths = resolve(home.path(), ProfileId::SeriesSWave7);
        let cache = paths.cache();
        let caller = vars(&[("VICTORY_SHADER_DIRECT_MSL", "1"), (EMIT, "1")]);
        let emit = paths.warm_stage_command_in(WarmStage::EmitSources, &cache, &caller).unwrap();
        let warm = paths.warm_stage_command_in(WarmStage::WarmArchives, &cache, &caller).unwrap();
        assert_eq!(env_of(&emit, EMIT).as_deref(), Some("1"));
        assert!(warm.get_envs().any(|(k, v)| k == EMIT && v.is_none()), "EMIT_ONLY removed from the last pass");
        for cmd in [&emit, &warm] {
            assert_eq!(env_of(cmd, "VICTORY_CACHE_DIR"), Some(wine_path(&cache).to_str().unwrap().to_owned()));
            assert_eq!(env_of(cmd, "VICTORY_SHADER_DIRECT_MSL").as_deref(), Some("1"));
            assert_eq!(
                cmd.get_args().skip(1).take(2).collect::<Vec<_>>(),
                ["warm", "--metal"],
                "both are victory.exe warm --metal"
            );
        }

        // no compiler anywhere: the stage, and the Warm's check, refuse
        let error = paths.warm_stage_command_in(WarmStage::CompileAir, &cache, &caller).unwrap_err();
        assert!(error.contains(DMSL_COMPILER), "{error}");
        // the checkout's, then the Play stage's over it
        let checkout = home.path().join(REPO_CHECKOUT).join(DMSL_COMPILER);
        touch(&checkout);
        assert_eq!(paths.dmsl_compiler(), Some(checkout.clone()));
        let staged = paths.play_stage.join(DMSL_COMPILER);
        touch(&staged);
        assert_eq!(paths.dmsl_compiler(), Some(staged.clone()));
        // W12-222b: a packaged app's own copy (`package.sh`: Contents/Resources) before both
        let app = home.path().join("MetalVI Launcher.app/Contents");
        let exe = app.join("MacOS/metalvi-launcher");
        assert_eq!(paths.dmsl_compiler_beside(Some(&exe)), Some(staged.clone()), "no bundled copy yet");
        let bundled = app.join("Resources").join(DMSL_COMPILER_FILE);
        touch(&bundled);
        assert_eq!(paths.dmsl_compiler_beside(Some(&exe)), Some(bundled.clone()));
        assert_eq!(paths.dmsl_compiler_beside(None), Some(staged.clone()));
        let compile = paths.warm_stage_command_in(WarmStage::CompileAir, &cache, &caller).unwrap();
        assert_eq!(compile.get_program(), PYTHON);
        let args: Vec<_> = compile.get_args().map(|a| a.to_str().unwrap().to_owned()).collect();
        assert_eq!(args[..5], ["-B".to_owned(), staged.to_str().unwrap().to_owned(), "--cache-dir".into(), cache.join("metal").to_str().unwrap().to_owned(), "--strict".into()]);
        assert_eq!(args[5], "--jobs");
        assert!(args[6].parse::<usize>().unwrap() >= 1);
        assert_eq!(env_of(&compile, "PYTHONDONTWRITEBYTECODE").as_deref(), Some("1"));
        assert_eq!(compile.get_current_dir(), Some(paths.runtime.as_path()));
    }

    fn touch(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"").unwrap();
    }

    fn touch_exe(path: &Path) {
        touch(path);
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn build_preference_is_wave9_then_wave8_then_wave7_then_wave6() {
        assert_eq!(
            VICTORY_BUILDS,
            [
                "veha9-wave9-1",
                "veha9-wave8-defaults-on",
                "veha8-wave8-1b",
                "veha8-wave8-1",
                "veha7-wave7-3b",
                "veha7-wave7-3a",
                "veha7-wave7-2",
                "veha7-wave7-1",
                "veha6-wave6-1",
            ]
        );
    }

    #[test]
    fn warm_switches_are_the_warm_command_env() {
        for id in ProfileId::ALL {
            let profile = id.profile();
            let switches = warm_switches(profile);
            let names: Vec<_> = switches.iter().map(|(n, _)| *n).collect();
            let mut sorted = names.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(names, sorted, "{id:?}");
            for &(name, value) in WARM_SESSION {
                assert!(switches.contains(&(name, value)), "{id:?} {name}");
            }
            for pair in profile.switches() {
                assert!(switches.contains(&pair), "{id:?} {}", pair.0);
            }
            assert_eq!(
                switches.len(),
                profile.switches().len() + WARM_SESSION.len(),
                "{id:?}: a profile switch shadows a Warm session variable"
            );
        }
    }

    #[test]
    fn discovery_prefers_the_newest_build_and_approved_bridge() {
        let home = tempfile::tempdir().unwrap();
        let home = home.path();
        let runtime = home.join("metalvi-runtime");
        let paths = Settings::default().resolve(home);
        // nothing on disk: the first candidates, so Settings shows where to put them
        assert_eq!(
            paths.victory,
            runtime.join("cargo-target-msvc/veha9-wave9-1/victory.exe")
        );
        assert_eq!(paths.warm_bridge, runtime.join(APPROVED_BRIDGE));
        assert_eq!(paths.game, home.join("metalvi-runtime/game-1.0.2.1"));

        touch_exe(&runtime.join("cargo-target-msvc/veha6-wave6-1/victory.exe"));
        touch_exe(&runtime.join("launcher-runner").join(RUNNER_VICTORY));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha6-wave6-1/victory.exe")
        );
        // a newer build without an execute bit is one run-worker.sh would refuse
        touch(&runtime.join("cargo-target-msvc/veha7-wave7-2/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha6-wave6-1/victory.exe")
        );
        touch_exe(&runtime.join("cargo-target-msvc/veha7-wave7-1/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha7-wave7-1/victory.exe")
        );
        touch_exe(&runtime.join("cargo-target-msvc/veha7-wave7-2/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha7-wave7-2/victory.exe")
        );
        // Wave 7.3a, then the splash-gate build 7.3b, win over Wave 7.2
        touch_exe(&runtime.join("cargo-target-msvc/veha7-wave7-3a/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha7-wave7-3a/victory.exe")
        );
        touch_exe(&runtime.join("cargo-target-msvc/veha7-wave7-3b/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha7-wave7-3b/victory.exe")
        );
        // Wave 8.1 wins over Wave 7.3b once it has an execute bit
        touch(&runtime.join("cargo-target-msvc/veha8-wave8-1/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha7-wave7-3b/victory.exe")
        );
        touch_exe(&runtime.join("cargo-target-msvc/veha8-wave8-1/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha8-wave8-1/victory.exe")
        );
        // Wave 8.1b, then the Wave 8 defaults-on build, win over Wave 8.1
        touch_exe(&runtime.join("cargo-target-msvc/veha8-wave8-1b/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha8-wave8-1b/victory.exe")
        );
        touch(&runtime.join("cargo-target-msvc/veha9-wave8-defaults-on/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha8-wave8-1b/victory.exe")
        );
        touch_exe(&runtime.join("cargo-target-msvc/veha9-wave8-defaults-on/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha9-wave8-defaults-on/victory.exe")
        );
        // the Wave 9 build wins over the Wave 8 defaults-on build
        touch(&runtime.join("cargo-target-msvc/veha9-wave9-1/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha9-wave8-defaults-on/victory.exe")
        );
        touch_exe(&runtime.join("cargo-target-msvc/veha9-wave9-1/victory.exe"));
        assert_eq!(
            Settings::default().resolve(home).victory,
            runtime.join("cargo-target-msvc/veha9-wave9-1/victory.exe")
        );

        let runner_bridge = runtime.join("launcher-runner").join(RUNNER_BRIDGE);
        let partial = runtime.join("wine-stage-partial");
        let staged = runtime.join("wine-stage-wave3b");
        for part in BRIDGE_FILES {
            touch(&runner_bridge.join(part));
            touch(&staged.join(part));
        }
        touch(&partial.join(BRIDGE_FILES[1]));
        assert_eq!(Settings::default().resolve(home).warm_bridge, staged);
        for part in BRIDGE_FILES {
            touch(&runtime.join(APPROVED_BRIDGE).join(part));
        }
        assert_eq!(
            Settings::default().resolve(home).warm_bridge,
            runtime.join(APPROVED_BRIDGE)
        );

        touch(&home.join("Downloads/GTA6.Xbox.v1.0.2.1").join(GAME_EXE));
        assert_eq!(
            Settings::default().resolve(home).game,
            home.join("Downloads/GTA6.Xbox.v1.0.2.1")
        );
        touch(&runtime.join("game-1.0.2.1").join(GAME_EXE));
        assert_eq!(
            Settings::default().resolve(home).game,
            runtime.join("game-1.0.2.1")
        );

        // a saved path always wins, and "Use detected paths" keeps the profile
        let mut settings = Settings {
            profile: ProfileId::SeriesXRt,
            ..Settings::default()
        };
        settings.set(Field::Victory, home.join("custom/victory.exe"));
        settings.set(Field::Game, home.join("custom/game"));
        let custom = settings.resolve(home);
        assert_eq!(custom.victory, home.join("custom/victory.exe"));
        assert_eq!(custom.game, home.join("custom/game"));
        let detected = settings.detected();
        assert_eq!(detected.profile, ProfileId::SeriesXRt);
        assert_eq!(
            detected.resolve(home).victory,
            runtime.join("cargo-target-msvc/veha9-wave9-1/victory.exe")
        );
    }

    #[test]
    fn wine_discovery_takes_the_runtime_stage_then_crossover() {
        let home = tempfile::tempdir().unwrap();
        let runtime = home.path().join("metalvi-runtime");
        let preview = home.path().join("CrossOver Preview.app");
        let release = home.path().join("CrossOver.app");
        let apps = || [preview.as_path(), release.as_path()];
        assert_eq!(
            discover_wine(&runtime, apps()),
            runtime.join("wine-audio-stage")
        );
        for bin in ["bin/wine", "bin/wineserver"] {
            touch_exe(&release.join(CROSSOVER_WINE).join(bin));
        }
        assert_eq!(
            discover_wine(&runtime, apps()),
            release.join(CROSSOVER_WINE)
        );
        for bin in ["bin/wine", "bin/wineserver"] {
            touch_exe(&preview.join(CROSSOVER_WINE).join(bin));
        }
        assert_eq!(
            discover_wine(&runtime, apps()),
            preview.join(CROSSOVER_WINE)
        );
        // wine alone, without wineserver, is not a Wine installation
        touch_exe(&runtime.join("wine-audio-stage/bin/wine"));
        assert_eq!(
            discover_wine(&runtime, apps()),
            preview.join(CROSSOVER_WINE)
        );
        touch_exe(&runtime.join("wine-audio-stage/bin/wineserver"));
        assert_eq!(
            discover_wine(&runtime, apps()),
            runtime.join("wine-audio-stage")
        );
    }
    fn bridge_at(stage: &Path) {
        for part in BRIDGE_FILES {
            touch(&stage.join(part));
        }
    }

    #[test]
    fn play_runs_the_selected_game_through_the_warm_bridge() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::Game, home.path().join("My Games/GTA VI"));
        settings.set(Field::WarmBridge, home.path().join("bridges/wave7"));
        let paths = settings.resolve(home.path());
        let play = paths.command_in(Kind::Play, &[]);
        let game_win = env_of(&play, "VICTORY_GAME_EXE_WIN").unwrap();
        assert_eq!(
            game_win,
            wine_path(&home.path().join("My Games/GTA VI").join(GAME_EXE))
                .into_string()
                .unwrap()
        );
        assert!(game_win.starts_with("Z:\\"), "{game_win}");
        assert!(
            game_win.ends_with("\\My Games\\GTA VI\\game_scarlett_master.exe"),
            "{game_win}"
        );
        assert_eq!(
            env_of(&play, "VICTORY_REPO").map(PathBuf::from),
            Some(paths.play_repo())
        );
        // run-worker.sh loads `<VICTORY_REPO>/native/victorymetal/build/wine-stage`
        bridge_at(&paths.warm_bridge);
        let held = paths.lock_play_stage().unwrap();
        paths.prepare_play(&held).unwrap();
        let play_stage = paths.play_repo().join(RUNNER_BRIDGE);
        assert_eq!(fs::read_link(&play_stage).unwrap(), paths.warm_bridge);
        for part in BRIDGE_FILES {
            assert!(play_stage.join(part).is_file(), "{part}");
        }
        // a later bridge choice moves the Play link with it
        let mut other = settings.clone();
        other.set(Field::WarmBridge, home.path().join("bridges/wave8"));
        let other = other.resolve(home.path());
        bridge_at(&other.warm_bridge);
        other.prepare_play(&held).unwrap();
        assert_eq!(fs::read_link(&play_stage).unwrap(), other.warm_bridge);
    }

    #[test]
    fn per_game_play_env_reaches_play_only_and_keeps_the_cache() {
        let home = tempfile::tempdir().unwrap();
        let mut paths = Settings::default().resolve(home.path());
        let cache = paths.cache();
        paths.play_env = vec![
            ("VICTORY_WINDOW_SIZE".into(), "2560x1440".into()),
            ("VICTORY_METALFX".into(), "spatial".into()),
        ];
        let play = paths.command_in(Kind::Play, &[]);
        // after the profile's switches, so the game's choice wins
        assert_eq!(
            env_of(&play, "VICTORY_WINDOW_SIZE").as_deref(),
            Some("2560x1440")
        );
        assert_eq!(env_of(&play, "VICTORY_METALFX").as_deref(), Some("spatial"));
        let warm = paths.command_in(Kind::Warm, &[]);
        assert_eq!(env_of(&warm, "VICTORY_WINDOW_SIZE"), None);
        assert_eq!(
            env_of(&warm, "VICTORY_METALFX").as_deref(),
            Some("temporal")
        );
        assert_eq!(paths.cache(), cache);
        // the run's paths.json carries them to the worker; older files read without them
        let json = serde_json::to_string(&paths).unwrap();
        let back: Paths = serde_json::from_str(&json).unwrap();
        assert_eq!(back.play_env, paths.play_env);
        let mut old: serde_json::Value = serde_json::from_str(&json).unwrap();
        old.as_object_mut().unwrap().remove("play_env");
        let old: Paths = serde_json::from_value(old).unwrap();
        assert!(old.play_env.is_empty());
        // a console override moves to that profile's cache
        paths.set_profile(ProfileId::SeriesXRt);
        assert_eq!(paths.profile().id, ProfileId::SeriesXRt);
        assert_ne!(paths.cache(), cache);
    }

    #[test]
    fn extra_variables_reach_warm_and_play_alike_and_name_the_cache() {
        let home = tempfile::tempdir().unwrap();
        let mut paths = Settings::default().resolve(home.path());
        let plain = paths.cache();
        paths.extra_env = vec![
            ("VICTORY_X".into(), "1".into()),
            // never taken, even from a hand-edited file
            ("VICTORY_FLOAT_LEAN".into(), "0".into()),
            ("VICTORY_METAL_STAMP_CARRY".into(), "1".into()),
            ("VICTORY_CACHE_DIR".into(), "C:\\x".into()),
            ("DYLD_INSERT_LIBRARIES".into(), "/tmp/x.dylib".into()),
        ];
        let play = paths.command_in(Kind::Play, &[]);
        let warm = paths.command_in(Kind::Warm, &[]);
        for cmd in [&play, &warm] {
            assert_eq!(env_of(cmd, "VICTORY_X").as_deref(), Some("1"));
            assert_eq!(env_of(cmd, "DYLD_INSERT_LIBRARIES"), None);
            assert_eq!(env_of(cmd, "VICTORY_METAL_STAMP_CARRY"), None);
            assert_eq!(
                env_of(cmd, "VICTORY_FLOAT_LEAN").as_deref(),
                paths.profile().switch("VICTORY_FLOAT_LEAN")
            );
        }
        assert_eq!(
            env_of(&warm, "VICTORY_CACHE_DIR"),
            wine_path(&paths.cache()).into_string().ok()
        );
        // a cache warmed without them is not the one a Play with them uses
        let with_x = paths.cache();
        assert_ne!(with_x, plain);
        assert!(with_x.to_string_lossy().contains("-x"));
        paths.extra_env = vec![("VICTORY_X".into(), "2".into())];
        assert_ne!(paths.cache(), with_x);
        paths.extra_env = vec![("PATH".into(), "/tmp".into())];
        assert_eq!(paths.cache(), plain);
    }

    #[test]
    fn extra_variables_are_victory_names_the_launcher_leaves_alone() {
        for name in [
            "PATH",
            "DYLD_INSERT_LIBRARIES",
            "LD_PRELOAD",
            "HOME",
            "SHELL",
            "WINEPREFIX",
            "WINE_ROOT",
            "CX_ROOT",
            "CROSSOVER_X",
            "MTL_HUD_ENABLED",
            "VICTORY_FOO=$(id)",
            "VICTORY A",
            "VICTORY_$X",
            "",
            "VICTORY_REPO",
            "VICTORY_BIN",
            "VICTORY_WINDOW_SIZE",
            "VICTORY_METALFX",
            "VICTORY_METAL",
            "VICTORY_CONSOLE",
            "VICTORY_EXIT_AFTER_3D_FRAMES",
            "VICTORY_METAL_STAMP_CARRY",
        ] {
            assert!(extra_env_issue(name, "1").is_some(), "{name:?}");
        }
        for name in CALLER_LEVERS {
            assert!(extra_env_issue(name, "1").is_some(), "{name}");
        }
        for id in ProfileId::ALL {
            for (name, _) in warm_switches(id.profile()) {
                assert!(extra_env_issue(name, "1").is_some(), "{name}");
            }
        }
        assert!(extra_env_issue("VICTORY_X", "a\nb").is_some());
        assert_eq!(extra_env_issue("VICTORY_LOG_LEVEL", "$(id) 'x'"), None);
    }

    #[test]
    fn victory_builds_list_the_existing_ones_newest_first() {
        let home = tempfile::tempdir().unwrap();
        let paths = Settings::default().resolve(home.path());
        assert!(paths.victory_builds().is_empty());
        let msvc = paths.runtime.join("cargo-target-msvc");
        for build in ["veha6-wave6-1", "veha9-wave9-1"] {
            touch(&msvc.join(build).join("victory.exe"));
        }
        touch(&paths.play_stage.join(RUNNER_VICTORY));
        let names: Vec<_> = paths.victory_builds().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["veha9-wave9-1", "veha6-wave6-1", "runner stage"]);
    }

    #[test]
    fn play_links_run_worker_scripts_from_the_stage_then_the_checkout() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        settings.set(Field::PlayStage, home.path().join("stage"));
        let paths = settings.resolve(home.path());
        bridge_at(&paths.warm_bridge);
        let held = paths.lock_play_stage().unwrap();
        // neither has them: no link, run-worker.sh falls back on its own
        paths.prepare_play(&held).unwrap();
        for script in PLAY_SCRIPTS {
            assert!(fs::symlink_metadata(paths.play_repo().join(script)).is_err());
        }
        let checkout = home.path().join(REPO_CHECKOUT);
        for script in PLAY_SCRIPTS {
            touch_exe(&checkout.join(script));
        }
        touch_exe(&paths.play_stage.join(PLAY_SCRIPTS[0]));
        paths.prepare_play(&held).unwrap();
        let linked = |script: &str| fs::read_link(paths.play_repo().join(script)).unwrap();
        assert_eq!(
            linked(PLAY_SCRIPTS[0]),
            paths.play_stage.join(PLAY_SCRIPTS[0])
        );
        assert_eq!(linked(PLAY_SCRIPTS[1]), checkout.join(PLAY_SCRIPTS[1]));
        assert!(executable(
            &paths.play_repo().join("scripts/macos/gpu-status.py")
        ));

        // a staged copy without an execute bit never shadows the checkout's
        fs::set_permissions(
            paths.play_stage.join(PLAY_SCRIPTS[0]),
            fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        touch(&paths.play_stage.join(PLAY_SCRIPTS[1]));
        paths.prepare_play(&held).unwrap();
        for script in PLAY_SCRIPTS {
            assert_eq!(linked(script), checkout.join(script), "{script}");
            assert!(executable(&paths.play_repo().join(script)), "{script}");
        }
    }

    #[test]
    fn save_work_and_play_exclude_each_other_across_launchers() {
        let home = tempfile::tempdir().unwrap();
        let settings = Settings::default();
        let gui = settings.resolve(home.path());
        let cli = settings.resolve(home.path());
        // a running Play (`--play` or another window) refuses a backup or restore
        let play = cli.lock_play_stage().unwrap();
        let mut ran = false;
        let refused = gui
            .with_play_stage(|| {
                ran = true;
                Ok(())
            })
            .err()
            .unwrap();
        assert!(refused.contains("Another Play"), "{refused}");
        assert!(!ran);
        drop(play);
        // a backup or restore in progress refuses a Play, and its error passes through
        let refused = gui
            .with_play_stage(|| {
                let play = cli.lock_play_stage().err().unwrap();
                assert!(play.contains("Another Play"), "{play}");
                Err::<(), _>(io::Error::other("copy failed"))
            })
            .err()
            .unwrap();
        assert_eq!(refused, "copy failed");
        // free again once it is done
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while let Err(error) = cli.lock_play_stage() {
            assert!(std::time::Instant::now() < deadline, "{error}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// A `launcher` runner that outlived its launcher process still holds the GPU lock
    /// after the Play lock is free: a backup or restore then leaves the saves alone.
    #[test]
    fn save_work_waits_for_a_surviving_runner_holding_the_gpu_lock() {
        let home = tempfile::tempdir().unwrap();
        let paths = Settings::default().resolve(home.path());
        let lock = paths.lock();
        fs::create_dir_all(&lock).unwrap();
        fs::write(lock.join("pid"), format!("{}\n", std::process::id())).unwrap();
        fs::write(lock.join("worker"), format!("{PLAY_WORKER}\n")).unwrap();
        let mut ran = false;
        let refused = paths
            .with_play_stage(|| {
                ran = true;
                Ok(())
            })
            .err()
            .unwrap();
        assert!(refused.contains("GPU worker launcher"), "{refused}");
        assert!(!ran);
        // the Play lock is free again for the next attempt
        drop(paths.lock_play_stage().unwrap());
        // once the runner is gone the work runs
        let mut gone = Command::new("/usr/bin/true").spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        assert_eq!(paths.with_play_stage(|| Ok(7)), Ok(7));
    }

    #[test]
    fn a_second_play_waits_for_the_first_before_touching_any_link() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let first = settings.resolve(home.path());
        bridge_at(&first.warm_bridge);
        let held = first.lock_play_stage().unwrap();
        first.prepare_play(&held).unwrap();
        let cache_link = first.worker_dir().join("cache");
        assert_eq!(fs::read_link(&cache_link).unwrap(), first.cache());

        // another launcher, another profile: refused while the first Play runs
        settings.profile = ProfileId::SeriesXRt;
        let second = settings.resolve(home.path());
        let refused = second.lock_play_stage().err().unwrap();
        assert!(refused.contains("Another Play"), "{refused}");
        assert!(
            refused.contains(&std::process::id().to_string()),
            "{refused}"
        );
        assert_eq!(fs::read_link(&cache_link).unwrap(), first.cache());

        // and free once that Play's runner has exited (briefly retry in case a
        // parallel test thread is mid-fork..execve with an O_CLOEXEC copy of fd)
        drop(held);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        let held = loop {
            match second.lock_play_stage() {
                Ok(lock) => break lock,
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(error) => panic!("lock stayed held after drop: {error}"),
            }
        };
        second.prepare_play(&held).unwrap();
        assert_eq!(fs::read_link(&cache_link).unwrap(), second.cache());
    }

    #[test]
    fn a_runner_that_outlives_its_launcher_keeps_the_play_locked() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let first = settings.resolve(home.path());
        bridge_at(&first.warm_bridge);
        let held = first.lock_play_stage().unwrap();
        first.prepare_play(&held).unwrap();
        let cache_link = first.worker_dir().join("cache");
        // the first Play's run-worker.sh under the lock's shell, in its own process
        // group as `jobs` starts it; `sleep` reports whether it inherited fd 9
        let mut sleeper = Command::new("/bin/sh");
        sleeper.args([
            "-c",
            "if (: >&9) 2>/dev/null; then echo leaked; else echo closed; fi; exec /bin/sleep 60",
        ]);
        let mut wrapper = held.runner(&sleeper, None).unwrap();
        let mut runner = wrapper
            .process_group(0)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut seen = String::new();
        std::io::BufRead::read_line(
            &mut std::io::BufReader::new(runner.stdout.take().unwrap()),
            &mut seen,
        )
        .unwrap();
        assert_eq!(seen.trim(), "closed", "run-worker.sh must not hold fd 9");
        // its launcher process is killed: every descriptor it held closes
        drop(wrapper);
        drop(held);

        settings.profile = ProfileId::SeriesXRt;
        let second = settings.resolve(home.path());
        let refused = second.lock_play_stage().err().unwrap();
        assert!(refused.contains("Another Play"), "{refused}");
        assert_eq!(fs::read_link(&cache_link).unwrap(), first.cache());

        // Cancel's SIGTERM to the group ends `sleep`; the shell outlives it, then exits
        // SAFETY: a negative pid signals the runner's own process group.
        assert_eq!(
            unsafe { libc::kill(-(runner.id() as libc::pid_t), libc::SIGTERM) },
            0
        );
        let status = runner.wait().unwrap();
        assert_eq!(status.code(), Some(128 + libc::SIGTERM), "{status}");
        let held = second.lock_play_stage().unwrap();
        second.prepare_play(&held).unwrap();
        assert_eq!(fs::read_link(&cache_link).unwrap(), second.cache());
    }

    #[test]
    fn cancel_during_runner_shell_startup_still_stops_play() {
        // Exercises the startup windows around fork:
        // 1. SIGTERM arriving before fork exits 143 without starting the child or
        //    signalling an inherited `p` env PID.
        // 2. SIGTERM arriving while blocked across fork closes the start-gate pipe
        //    so the child exits before exec without starting the worker.
        // 3. Once running, a process-group SIGTERM delivers exactly one SIGTERM to
        //    the child, and the child inherits the launcher's nice value (not nice(5)).
        let marker = tempfile::tempdir().unwrap();
        let ran = marker.path().join("ran");
        let cancel_file = marker.path().join("cancel");
        let mut bystander = Command::new("/bin/sleep").arg("60").spawn().unwrap();
        let pre_fork = RUNNER_WRAPPER.replacen(
            "exit(128 + ($sig || 15)) if",
            "kill('TERM', $$); sigprocmask(SIG_UNBLOCK, $mask); exit(128 + ($sig || 15)) if",
            1,
        );
        let status = Command::new(RUNNER_WRAPPER_BIN)
            .env("p", bystander.id().to_string())
            .args(["-e", &pre_fork, "--", "", "/usr/bin/touch"])
            .arg(&ran)
            .status()
            .unwrap();
        let bystander_alive = bystander.try_wait().unwrap().is_none();
        let _ = bystander.kill();
        let _ = bystander.wait();
        assert_eq!(status.code(), Some(128 + libc::SIGTERM), "{status}");
        assert!(
            !ran.exists(),
            "child must not start if cancelled before fork"
        );
        assert!(
            bystander_alive,
            "pre-fork cancel must not signal an inherited `p` env PID"
        );

        let during_fork = RUNNER_WRAPPER.replacen(
            "pipe(my $r, my $w)",
            "kill('TERM', $$); pipe(my $r, my $w)",
            1,
        );
        let status = Command::new(RUNNER_WRAPPER_BIN)
            .args(["-e", &during_fork, "--", "", "/usr/bin/touch"])
            .arg(&ran)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(128 + libc::SIGTERM), "{status}");
        assert!(
            !ran.exists(),
            "child must not exec if SIGTERM arrived while blocked across fork"
        );

        // XNU pg_iterate race: Cancel creates the cancel file while the wrapper
        // forks, before SIGTERM reaches the wrapper (and with the child omitted
        // from killpg's PID list). The post-fork cancel-file check must close
        // the start-gate pipe without starting the child.
        let post_fork_cancel_file = RUNNER_WRAPPER.replacen(
            "} close $r;",
            "} close $r; if (open(my $cf, '>', $cancel)) { close $cf; }",
            1,
        );
        let status = Command::new(RUNNER_WRAPPER_BIN)
            .args(["-e", &post_fork_cancel_file, "--"])
            .arg(&cancel_file)
            .arg("/usr/bin/touch")
            .arg(&ran)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(128 + libc::SIGTERM), "{status}");
        assert!(
            !ran.exists(),
            "child must not exec when cancel file appears after fork before start byte"
        );

        // Child must inherit normal priority (nice value unchanged, not nice(5)).
        let parent_nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        let child_nice_out = Command::new(RUNNER_WRAPPER_BIN)
            .args([
                "-e",
                RUNNER_WRAPPER,
                "--",
                "",
                RUNNER_WRAPPER_BIN,
                "-e",
                "print getpriority(0, 0)",
            ])
            .output()
            .unwrap();
        assert!(child_nice_out.status.success(), "{:?}", child_nice_out);
        let child_nice: i32 = String::from_utf8_lossy(&child_nice_out.stdout)
            .trim()
            .parse()
            .unwrap();
        assert_eq!(
            child_nice, parent_nice,
            "wrapper must not lower the worker's CPU nice priority"
        );

        // Once the child is running, a single process-group SIGTERM (what Cancel
        // sends) must deliver only one SIGTERM to the child so its cleanup trap
        // is not interrupted by a duplicate signal from the wrapper.
        let ready = marker.path().join("ready");
        let signals = marker.path().join("signals");
        let mut cmd = Command::new(RUNNER_WRAPPER_BIN);
        cmd.args([
            "-e",
            RUNNER_WRAPPER,
            "--",
            "",
            "/bin/sh",
            "-c",
            r#"n=0; trap 'n=$((n+1)); printf "%s\n" "$n" >> "$1"' TERM; : > "$2"; while [ "$n" -eq 0 ]; do sleep 0.02; done; sleep 0.2; exit 0"#,
            "child",
        ])
        .arg(&signals)
        .arg(&ready);
        // SAFETY: `setpgid(0, 0)` is async-signal-safe and puts the wrapper +
        // child in their own process group, matching `jobs.rs`.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut wrapper = cmd.spawn().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !ready.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "runner child never signalled ready"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // SAFETY: `wrapper.id()` is the process group leader created above.
        assert_eq!(
            unsafe { libc::killpg(wrapper.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let status = wrapper.wait().unwrap();
        assert!(status.success(), "{status}");
        assert_eq!(
            fs::read_to_string(&signals).unwrap(),
            "1\n",
            "wrapper must not send a second SIGTERM after process-group cancel"
        );
    }

    #[test]
    fn play_touches_no_link_while_a_gpu_worker_holds_the_gpu_lock() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let first = settings.resolve(home.path());
        bridge_at(&first.warm_bridge);
        let held = first.lock_play_stage().unwrap();
        first.prepare_play(&held).unwrap();
        drop(held);
        let cache_link = first.worker_dir().join("cache");

        // a surviving `launcher` runner holds run-worker.sh's GPU lock
        let lock = first.lock();
        fs::create_dir_all(&lock).unwrap();
        fs::write(lock.join("pid"), format!("{}\n", std::process::id())).unwrap();
        fs::write(lock.join("worker"), format!("{PLAY_WORKER}\n")).unwrap();
        settings.profile = ProfileId::SeriesXRt;
        let second = settings.resolve(home.path());
        let held = second.lock_play_stage().unwrap();
        let refused = second.prepare_play(&held).unwrap_err().to_string();
        assert!(refused.contains("GPU worker launcher"), "{refused}");
        assert!(
            refused.contains(&std::process::id().to_string()),
            "{refused}"
        );
        assert_eq!(fs::read_link(&cache_link).unwrap(), first.cache());

        // a fresh lock folder whose holder is still writing its pid holds it too
        fs::remove_file(lock.join("pid")).unwrap();
        assert!(second.prepare_play(&held).is_err());
        assert_eq!(fs::read_link(&cache_link).unwrap(), first.cache());

        // W12-222d: a dead holder whose Warm kept the lock for a process group that outlived
        // it holds it while the group lasts, named in the refusal
        let mut gone = Command::new("/usr/bin/true").spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        let mut survivor = Command::new("/bin/sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .unwrap();
        let pgid = survivor.id();
        fs::write(lock.join("pgid"), format!("{pgid}\n")).unwrap();
        assert_eq!(lock_pgids(&lock), [pgid]);
        let refused = second.prepare_play(&held).unwrap_err().to_string();
        assert!(
            refused.contains(&format!("process group {pgid} still running")),
            "{refused}"
        );
        assert_eq!(fs::read_link(&cache_link).unwrap(), first.cache());

        // the pid and every group gone, the lock is stale: the Play removes it and goes on
        // SAFETY: a plain signal to the group the sleeper leads.
        unsafe { libc::kill(-(pgid as libc::pid_t), libc::SIGKILL) };
        survivor.wait().unwrap();
        assert_eq!(gpu_lock_holder(&lock), GpuLockHolder::Stale);
        second.prepare_play(&held).unwrap();
        assert!(!lock.exists(), "the stale lock was removed");
        assert_eq!(gpu_lock_holder(&lock), GpuLockHolder::Free);
        assert_eq!(fs::read_link(&cache_link).unwrap(), second.cache());
    }

    /// W12-222g: a lock folder is stale only with a `pid` that names one dead process, no
    /// `pgid.tmp`, no `held` and every `pgid` group dead. run-worker.sh takes no turn and writes
    /// `pid` after its `mkdir`, so a folder without a `pid`, or with an empty or nonnumeric one,
    /// or with a `pgid.tmp` (even empty) is busy however old it is, and is never reclaimed.
    /// A folder judged stale that reads busy once renamed aside is put back.
    #[test]
    fn a_gpu_lock_without_a_dead_numeric_pid_is_never_stale() {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("gpu.lock");
        let backdate = |path: &Path| {
            File::open(path)
                .unwrap()
                .set_modified(SystemTime::now() - Duration::from_secs(3600))
                .unwrap();
        };
        let mut gone = Command::new("/usr/bin/true").spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        let busy = |why: &str| {
            backdate(&lock);
            let GpuLockHolder::Busy(holder) = gpu_lock_holder(&lock) else { panic!("{why}: stale") };
            assert!(holder.contains(&lock.display().to_string()), "{why}: {holder}");
            let refused = claim_gpu_lock(&lock).unwrap_err();
            assert!(refused.contains(&lock.display().to_string()), "{why}: {refused}");
            assert!(lock.is_dir(), "{why}: left alone");
            holder
        };
        fs::create_dir(&lock).unwrap();
        assert!(busy("no pid").contains("no `pid` yet"));
        for (text, why) in [("", "not written yet"), ("  \n", "not written yet"), ("abc\n", "not a process"),
            ("1\n", "not a process"), ("0\n", "not a process"), ("-5\n", "not a process"),
            ("2147483648\n", "not a process"), (format!("{gone_pid} {gone_pid}\n").as_str(), "not a process")]
        {
            fs::write(lock.join("pid"), text).unwrap();
            assert!(busy(text).contains(why), "{text:?}");
        }
        // an unreadable `pid` (here a folder)
        fs::remove_file(lock.join("pid")).unwrap();
        fs::create_dir(lock.join("pid")).unwrap();
        assert!(busy("unreadable pid").contains("cannot be read"));
        fs::remove_dir(lock.join("pid")).unwrap();

        // a dead numeric pid alone: stale
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        assert_eq!(gpu_lock_holder(&lock), GpuLockHolder::Stale);
        // an empty or partial `pgid.tmp`, a `held` marker, a corrupt or unreadable `pgid`: busy
        for tmp in ["", "12", "12\n"] {
            fs::write(lock.join("pgid.tmp"), tmp).unwrap();
            assert!(busy("pgid.tmp").contains("mid-write"));
        }
        fs::remove_file(lock.join("pgid.tmp")).unwrap();
        fs::write(lock.join("held"), "").unwrap();
        assert!(busy("held").contains("could not record"));
        fs::remove_file(lock.join("held")).unwrap();
        for pgid in ["12x\n", "1\n", "0\n"] {
            fs::write(lock.join("pgid"), pgid).unwrap();
            assert!(busy(pgid).contains("not a process group"), "{pgid:?}");
        }
        fs::remove_file(lock.join("pgid")).unwrap();
        fs::create_dir(lock.join("pgid")).unwrap();
        assert!(busy("unreadable pgid").contains("cannot be read"));
        fs::remove_dir(lock.join("pgid")).unwrap();
        // a live pid: busy
        fs::write(lock.join("pid"), format!("{}\n", std::process::id())).unwrap();
        busy("live pid");

        // judged stale, then a live `pid` written before it went: put back, refused
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        let refused = reclaim_gpu_lock_with(&lock, |aside| {
            fs::write(aside.join("pid"), format!("{}\n", std::process::id())).unwrap();
        })
        .unwrap_err();
        assert!(refused.contains("while it was judged stale"), "{refused}");
        assert_eq!(
            fs::read_to_string(lock.join("pid")).unwrap().trim(),
            std::process::id().to_string(),
            "the live lock is back in place"
        );
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "only the lock and its turn file");
        // its `pid` removed aside (a holder that cannot record its groups): put back too
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        let refused = reclaim_gpu_lock_with(&lock, |aside| fs::remove_file(aside.join("pid")).unwrap()).unwrap_err();
        assert!(refused.contains("while it was judged stale"), "{refused}");
        assert!(lock.is_dir());

        // a dead numeric pid with dead or no groups: reclaimed
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        fs::write(lock.join("pgid"), format!("\n{gone_pid}\n")).unwrap();
        assert_eq!(gpu_lock_holder(&lock), GpuLockHolder::Stale);
        claim_gpu_lock(&lock).unwrap();
        assert!(!lock.exists(), "reclaimed");
    }

    /// A GPU lock folder at `lock` whose `pid` names a process that is gone, nothing else in it.
    fn dead_pid_lock(lock: &Path) {
        let mut gone = Command::new("/usr/bin/true").spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        fs::create_dir(lock).unwrap();
        fs::write(lock.join("pid"), format!("{gone_pid}\n")).unwrap();
        assert_eq!(gpu_lock_holder(lock), GpuLockHolder::Stale);
    }

    /// W12-222h: a `pgid` that is there as anything is read, and one that cannot be read (a
    /// dangling link, which `read_to_string` answers NotFound) keeps the lock busy; so does a
    /// dangling link for `held`, `pgid.tmp` or `spawning`. Absent is only what
    /// `symlink_metadata` does not find.
    #[test]
    fn a_dangling_pgid_link_keeps_the_gpu_lock_busy() {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("gpu.lock");
        dead_pid_lock(&lock);
        let nowhere = dir.path().join("nowhere");
        std::os::unix::fs::symlink(&nowhere, lock.join("pgid")).unwrap();
        let GpuLockHolder::Busy(holder) = gpu_lock_holder(&lock) else { panic!("a dangling `pgid` read stale") };
        assert!(holder.contains("`pgid` cannot be read"), "{holder}");
        assert!(recorded_pgids(&lock).is_err(), "nor is it read as no group");
        assert!(claim_gpu_lock(&lock).is_err() && lock.is_dir());
        fs::remove_file(lock.join("pgid")).unwrap();
        for name in ["held", "pgid.tmp", "spawning"] {
            std::os::unix::fs::symlink(&nowhere, lock.join(name)).unwrap();
            assert!(matches!(gpu_lock_holder(&lock), GpuLockHolder::Busy(_)), "a dangling `{name}`");
            fs::remove_file(lock.join(name)).unwrap();
        }
        assert_eq!(gpu_lock_holder(&lock), GpuLockHolder::Stale);
    }

    /// W12-222h: a process or group is gone only when `kill(.., 0)` answers ESRCH; EPERM,
    /// EINVAL or any other error cannot prove it gone, so the lock reads busy.
    #[test]
    fn a_probe_error_other_than_esrch_keeps_the_gpu_lock_busy() {
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("gpu.lock");
        fs::create_dir(&lock).unwrap();
        fs::write(lock.join("pid"), "4242\n").unwrap();
        fs::write(lock.join("pgid"), "4343\n").unwrap();
        let answer = |errno: i32| move |_: libc::pid_t| Err(io::Error::from_raw_os_error(errno));
        assert_eq!(gpu_lock_holder_with(&lock, answer(libc::ESRCH)), GpuLockHolder::Stale);
        for errno in [libc::EPERM, libc::EINVAL, libc::EIO] {
            // the owner's pid
            let GpuLockHolder::Busy(holder) = gpu_lock_holder_with(&lock, answer(errno)) else { panic!("{errno}") };
            assert!(holder.contains("pid 4242"), "{holder}");
            // the owner gone, its group's probe failing otherwise
            let group = move |target: libc::pid_t| {
                Err(io::Error::from_raw_os_error(if target > 0 { libc::ESRCH } else { errno }))
            };
            let GpuLockHolder::Busy(holder) = gpu_lock_holder_with(&lock, group) else { panic!("{errno}") };
            assert!(holder.contains("process group 4343 still running"), "{holder}");
            assert!(crate::jobs::answers_alive(Err(io::Error::from_raw_os_error(errno))));
        }
        assert!(crate::jobs::answers_alive(Ok(())));
        assert!(!crate::jobs::answers_alive(Err(io::Error::from_raw_os_error(libc::ESRCH))));
    }

    /// W12-222i: the owner is asked about before the markers are read. An owner that writes
    /// `spawning`, starts a stage and exits after the reclaimer read its `pid` (a FIFO here,
    /// holding the reclaimer until then) leaves the lock busy: never renamed aside, so
    /// run-worker.sh's `mkdir` cannot take it while the unrecorded stage runs.
    #[test]
    fn an_owner_that_spawns_and_exits_mid_judgment_keeps_the_gpu_lock_busy() {
        use std::process::Stdio;
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("gpu.lock");
        let mut owner = Command::new("/bin/cat").stdin(Stdio::piped()).spawn().unwrap();
        fs::create_dir(&lock).unwrap();
        let pid_file = lock.join("pid");
        assert!(Command::new("mkfifo").arg(&pid_file).status().unwrap().success());
        let (result, renamed, admitted, alive) = std::thread::scope(|scope| {
            let lock = &lock;
            let contender = scope.spawn(move || {
                let _turn = GpuLockTurn::wait(lock).unwrap();
                let renamed = std::cell::Cell::new(false);
                let admitted = std::cell::Cell::new(false);
                let result = reclaim_gpu_lock_with(lock, |_| {
                    renamed.set(true);
                    // run-worker.sh acquires by `mkdir` and takes no turn
                    admitted.set(fs::create_dir(lock).is_ok());
                });
                (result, renamed.get(), admitted.get())
            });
            let mut gate = OpenOptions::new().write(true).open(&pid_file).unwrap();
            let owner_id = owner.id().to_string();
            fs::remove_file(&pid_file).unwrap();
            fs::write(&pid_file, &owner_id).unwrap();
            fs::write(lock.join("spawning"), "").unwrap();
            let mut stage = Command::new("/bin/sleep").arg("30").process_group(0).spawn().unwrap();
            drop(owner.stdin.take());
            owner.wait().unwrap();
            gate.write_all(owner_id.as_bytes()).unwrap();
            drop(gate);
            let (result, renamed, admitted) = contender.join().unwrap();
            let alive = stage.try_wait().unwrap().is_none();
            stage.kill().unwrap();
            stage.wait().unwrap();
            (result, renamed, admitted, alive)
        });
        assert!(alive, "the stage outlived the judgment");
        let refused = result.unwrap_err();
        assert!(refused.contains("before it was recorded"), "{refused}");
        assert!(!renamed && !admitted, "renamed aside: {renamed}, another worker admitted: {admitted}");
        assert!(lock.join("spawning").is_file(), "left in place");
    }

    /// W12-222j: an owner that cannot write `held` removes or overwrites its `pid` instead
    /// (`mark_held`), here after the reclaimer read it (a FIFO holding the reclaimer until the
    /// owner exits). The reclaimer reads `pid` again once the owner is gone and leaves the lock
    /// busy: never renamed aside for run-worker.sh's `mkdir`.
    fn an_owner_that_unrecords_its_pid_mid_judgment_keeps_the_gpu_lock_busy(fallback: impl FnOnce(&Path)) {
        use std::process::Stdio;
        let dir = tempfile::tempdir().unwrap();
        let lock = dir.path().join("gpu.lock");
        let mut owner = Command::new("/bin/cat").stdin(Stdio::piped()).spawn().unwrap();
        fs::create_dir(&lock).unwrap();
        let pid_file = lock.join("pid");
        assert!(Command::new("mkfifo").arg(&pid_file).status().unwrap().success());
        let (result, renamed) = std::thread::scope(|scope| {
            let lock = &lock;
            let contender = scope.spawn(move || {
                let _turn = GpuLockTurn::wait(lock).unwrap();
                let renamed = std::cell::Cell::new(false);
                let result = reclaim_gpu_lock_with(lock, |_| renamed.set(true));
                (result, renamed.get())
            });
            let mut gate = OpenOptions::new().write(true).open(&pid_file).unwrap();
            let owner_id = owner.id().to_string();
            fs::remove_file(&pid_file).unwrap();
            fallback(&pid_file);
            drop(owner.stdin.take());
            owner.wait().unwrap();
            gate.write_all(owner_id.as_bytes()).unwrap();
            drop(gate);
            contender.join().unwrap()
        });
        let refused = result.unwrap_err();
        assert!(refused.contains("while it was judged"), "{refused}");
        assert!(!refused.contains("while it was judged stale"), "renamed aside first: {refused}");
        assert!(!renamed && lock.is_dir(), "renamed aside: {renamed}");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "only the lock and its turn file");
    }

    #[test]
    fn an_owner_that_removes_its_pid_mid_judgment_keeps_the_gpu_lock_busy() {
        an_owner_that_unrecords_its_pid_mid_judgment_keeps_the_gpu_lock_busy(|_| {});
        an_owner_that_unrecords_its_pid_mid_judgment_keeps_the_gpu_lock_busy(|pid| {
            std::os::unix::fs::symlink(pid.with_file_name("nowhere"), pid).unwrap();
        });
    }

    #[test]
    fn an_owner_that_overwrites_its_pid_mid_judgment_keeps_the_gpu_lock_busy() {
        an_owner_that_unrecords_its_pid_mid_judgment_keeps_the_gpu_lock_busy(|pid| {
            fs::write(pid, "held\n").unwrap();
        });
    }

    #[test]
    fn legacy_saves_rank_by_game_saves_not_telemetry() {
        let home = tempfile::tempdir().unwrap();
        let workers = home.path().join("workers");
        let write = |path: &Path, body: &[u8], age: u64| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, body).unwrap();
            let when = SystemTime::now() - std::time::Duration::from_secs(age);
            File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(when)
                .unwrap();
        };
        // played last week, but its telemetry was rewritten a moment ago
        let stale = workers.join("launcher-series-s/data/7952987A");
        write(&stale.join("saves/u/c/v1/0"), b"old progress", 7 * 86_400);
        write(&stale.join("temp/telemetrycache.dat"), b"telemetry", 0);
        // saved an hour ago
        let played = workers.join("launcher-series-x/data/7952987A");
        write(&played.join("saves/u/c/v3/0"), b"new progress", 3600);
        write(&played.join("storage/settings/settings.xml"), b"s", 86_400);
        // settings changed a minute ago, no game saves at all
        let settings_only = workers.join("launcher-series-x-rt/data/7952987A");
        write(
            &settings_only.join("storage/settings/settings.xml"),
            b"s",
            60,
        );
        write(&settings_only.join("temp/telemetrycache.dat"), b"t", 0);

        let data = workers.join(PLAY_WORKER).join("data");
        adopt_legacy_saves(&workers, &data).unwrap();
        assert_eq!(
            fs::read(data.join("7952987A/saves/u/c/v3/0")).unwrap(),
            b"new progress"
        );
        assert!(!data.join("7952987A/saves/u/c/v1").exists());

        // without game saves anywhere, the newest file outside `temp` decides
        fs::remove_dir_all(&data).unwrap();
        for worker in [&stale, &played] {
            fs::remove_dir_all(worker.join("saves")).unwrap();
        }
        write(&played.join("storage/settings/settings.xml"), b"newer", 600);
        adopt_legacy_saves(&workers, &data).unwrap();
        assert_eq!(
            fs::read(data.join("7952987A/storage/settings/settings.xml")).unwrap(),
            b"s"
        );
        assert!(!data.join("7952987A/saves").exists());
    }

    #[test]
    fn linked_saves_never_outrank_real_ones() {
        let home = tempfile::tempdir().unwrap();
        let workers = home.path().join("workers");
        let write = |path: &Path, body: &[u8], age: u64| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, body).unwrap();
            let when = SystemTime::now() - std::time::Duration::from_secs(age);
            File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(when)
                .unwrap();
        };
        // fresh saves elsewhere, reached through a linked `saves` and a linked title
        let elsewhere = home.path().join("elsewhere");
        write(&elsewhere.join("T/saves/u/c/v9/0"), b"elsewhere", 0);
        let linked_saves = workers.join("launcher-series-s/data/7952987A");
        fs::create_dir_all(&linked_saves).unwrap();
        std::os::unix::fs::symlink(elsewhere.join("T/saves"), linked_saves.join("saves")).unwrap();
        let linked_title = workers.join("launcher-series-x-rt/data");
        fs::create_dir_all(&linked_title).unwrap();
        std::os::unix::fs::symlink(elsewhere.join("T"), linked_title.join("7952987A")).unwrap();
        // the only real saves, a week old
        let played = workers.join("launcher-series-x/data/7952987A");
        write(&played.join("saves/u/c/v3/0"), b"real progress", 7 * 86_400);

        let data = workers.join(PLAY_WORKER).join("data");
        adopt_legacy_saves(&workers, &data).unwrap();
        assert_eq!(
            fs::read(data.join("7952987A/saves/u/c/v3/0")).unwrap(),
            b"real progress"
        );
        assert!(
            !fs::symlink_metadata(data.join("7952987A/saves"))
                .unwrap()
                .is_symlink()
        );
    }

    #[test]
    fn play_adopts_the_newest_legacy_saves_and_keeps_the_originals() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let paths = settings.resolve(home.path());
        bridge_at(&paths.warm_bridge);
        let workers = paths.runtime.join("workers");
        let data = paths.worker_dir().join("data");
        let save = |path: &Path, body: &[u8], age: u64| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, body).unwrap();
            let when = SystemTime::now() - std::time::Duration::from_secs(age);
            File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(when)
                .unwrap();
        };
        save(
            &workers.join("scene-play-xz2h9x/data/scene.sav"),
            b"scene",
            10,
        );
        save(
            &workers.join("launcher-series-s/data/profile/old.sav"),
            b"old",
            3600,
        );
        save(&workers.join("launcher-series-x/data/new.sav"), b"new", 60);
        save(
            &workers.join("launcher-series-x/data/slot/1.sav"),
            b"one",
            120,
        );
        fs::create_dir_all(workers.join("launcher-empty/data/folder")).unwrap();
        // run-worker.sh made an empty data folder on an earlier run
        fs::create_dir_all(&data).unwrap();

        let held = paths.lock_play_stage().unwrap();
        paths.prepare_play(&held).unwrap();
        assert_eq!(fs::read(data.join("new.sav")).unwrap(), b"new");
        assert_eq!(fs::read(data.join("slot/1.sav")).unwrap(), b"one");
        assert!(!data.join("profile").exists());
        assert!(!data.join("scene.sav").exists());
        // the legacy saves stay where they were, as a backup
        assert!(workers.join("launcher-series-x/data/new.sav").is_file());
        assert!(
            workers
                .join("launcher-series-s/data/profile/old.sav")
                .is_file()
        );

        // saves in `data` are the player's: never replaced again
        fs::write(data.join("new.sav"), b"played").unwrap();
        save(&workers.join("launcher-series-s/data/newer.sav"), b"x", 0);
        paths.prepare_play(&held).unwrap();
        assert_eq!(fs::read(data.join("new.sav")).unwrap(), b"played");
        assert!(!data.join("newer.sav").exists());

        // without launcher workers, the scene worker's saves are adopted
        let scene_only = tempfile::tempdir().unwrap();
        let workers = scene_only.path().join("workers");
        save(
            &workers.join("scene-play-xz2h9x/data/scene.sav"),
            b"scene",
            5,
        );
        let data = workers.join(PLAY_WORKER).join("data");
        adopt_legacy_saves(&workers, &data).unwrap();
        assert_eq!(fs::read(data.join("scene.sav")).unwrap(), b"scene");
        // and nothing at all leaves `data` to run-worker.sh's golden-data
        let none = tempfile::tempdir().unwrap();
        adopt_legacy_saves(none.path(), &none.path().join("launcher/data")).unwrap();
        assert!(!none.path().join("launcher/data").exists());
    }

    #[test]
    fn play_keeps_the_global_cache_out_of_the_profile_cache() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let paths = settings.resolve(home.path());
        bridge_at(&paths.warm_bridge);
        let held = paths.lock_play_stage().unwrap();
        paths.prepare_play(&held).unwrap();
        // run-worker.sh seeds `<worker>/cache/<sub>` only when it is absent or empty
        for sub in ["shaders", "metal"] {
            let seen_by_worker = paths.worker_dir().join("cache").join(sub);
            assert!(seen_by_worker.is_dir(), "{sub}");
            assert!(
                fs::read_dir(&seen_by_worker).unwrap().next().is_some(),
                "{sub}"
            );
        }
        assert_eq!(
            crate::cache::Readiness::inspect(&paths),
            crate::cache::Readiness::Cold
        );
    }

    #[test]
    fn profiles_share_saves_but_not_caches() {
        let home = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let base = settings.resolve(home.path());
        bridge_at(&base.warm_bridge);
        let data = base.worker_dir().join("data");
        touch(&data.join("save.sav"));
        let held = base.lock_play_stage().unwrap();

        let mut caches = Vec::new();
        for profile in ProfileId::ALL {
            settings.profile = profile;
            let paths = settings.resolve(home.path());
            // one worker, so run-worker.sh's VICTORY_DATA_DIR never moves
            assert_eq!(paths.worker_dir(), base.worker_dir());
            let play = paths.command_in(Kind::Play, &[]);
            assert_eq!(play.get_args().next().unwrap(), PLAY_WORKER);
            assert_eq!(env_of(&play, "VICTORY_DATA_DIR"), None);
            // while the cache the worker sees is the profile's own
            paths.prepare_play(&held).unwrap();
            assert_eq!(
                fs::read_link(paths.worker_dir().join("cache")).unwrap(),
                paths.cache()
            );
            assert!(paths.cache().is_dir());
            assert!(!paths.cache().starts_with(paths.worker_dir()));
            assert!(data.join("save.sav").is_file(), "{profile:?}");
            caches.push(paths.cache());
        }
        caches.sort();
        caches.dedup();
        assert_eq!(caches.len(), ProfileId::ALL.len());

        // a rebuilt bridge file opens a fresh cache for the same profile
        let before = base.cache();
        fs::write(base.warm_bridge.join(BRIDGE_FILES[2]), b"rebuilt dll").unwrap();
        assert_ne!(base.cache(), before);

        // a real folder where the cache link goes is left alone
        let worker_cache = base.worker_dir().join("cache");
        fs::remove_file(&worker_cache).unwrap();
        touch(&worker_cache.join("keep"));
        assert!(base.prepare_play(&held).is_err());
        assert!(worker_cache.join("keep").is_file());
    }

    #[test]
    fn check_refuses_a_victory_exe_without_execute_bit() {
        let home = tempfile::tempdir().unwrap();
        let exe = home.path().join("victory.exe");
        touch(&exe);
        let mut settings = Settings::default();
        settings.set(Field::Victory, exe.clone());
        let paths = settings.resolve(home.path());
        for kind in [Kind::Play, Kind::Warm] {
            let issue = paths.check(kind).unwrap_err();
            assert!(issue.contains("not executable"), "{kind:?}: {issue}");
        }
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        for kind in [Kind::Play, Kind::Warm] {
            let issue = paths.check(kind).unwrap_err();
            assert!(!issue.contains("not executable"), "{kind:?}: {issue}");
        }
    }

    #[test]
    fn execute_access_is_run_worker_shs_test_x() {
        let home = tempfile::tempdir().unwrap();
        let exe = home.path().join("victory.exe");
        touch(&exe);
        let mode = |mode| fs::set_permissions(&exe, fs::Permissions::from_mode(mode)).unwrap();
        // the owner gets the owner's bits alone, whatever group and others may do
        // (root may execute any file with an execute bit)
        mode(0o655);
        if unsafe { libc::geteuid() } != 0 {
            assert!(!executable(&exe));
        }
        mode(0o644);
        assert!(!executable(&exe));
        for allowed in [0o755, 0o700, 0o100] {
            mode(allowed);
            assert!(executable(&exe), "{allowed:o}");
        }
        // a folder is not an executable
        assert!(!executable(home.path()));
        assert!(!executable(&home.path().join("absent")));
    }

    #[test]
    fn both_kinds_need_all_three_bridge_files() {
        let home = tempfile::tempdir().unwrap();
        let exe = home.path().join("victory.exe");
        touch_exe(&exe);
        let wine = home.path().join("wine");
        touch_exe(&wine.join("bin/wine"));
        touch_exe(&wine.join("bin/wineserver"));
        let mut settings = Settings::default();
        settings.set(Field::Victory, exe);
        settings.set(Field::Wine, wine);
        settings.set(Field::WarmBridge, home.path().join("bridge"));
        let paths = settings.resolve(home.path());
        bridge_at(&paths.warm_bridge);
        fs::remove_file(paths.warm_bridge.join(BRIDGE_FILES[0])).unwrap();
        for kind in [Kind::Play, Kind::Warm] {
            let issue = paths.check(kind).unwrap_err();
            assert!(issue.contains(BRIDGE_FILES[0]), "{kind:?}: {issue}");
        }
    }
}
